"""Half-price Claude questions in batches, with a hard spending cap and a disk cache.

Every batch is priced before it is sent (real image sizes, generous output allowance) and
refused if it could pass the cap. Batch ids are saved, so an interrupted run collects the
answers it already paid for instead of asking again.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
STORE = REPO / "outputs/claude_agents/batch"
PRICE = {"claude-haiku-5-5": (0.1, 0.5), "claude-sonnet-5-5": (2.0, 10.0), "claude-opus-5-5": (4.0, 20.0)}  # $/M tokens
SHORT = {"haiku": "claude-haiku-5-5", "sonnet": "claude-sonnet-5-5", "opus": "claude-opus-5-5"}


class CapReached(RuntimeError):
    pass


def _client():
    import anthropic
    import keyring

    # Ignore any proxy set for other tools.
    return anthropic.Anthropic(api_key=keyring.get_password("sem-fastgym", "anthropic-api-key") or None,
                               base_url="https://api.anthropic.com", max_retries=6)


def _in_tokens(content) -> float:
    n = 60.0
    for b in content:
        if b["type"] == "text":
            n += len(b["text"]) / 2.6
        else:
            w, h = b["_size"]
            n += math.ceil(w / 28) * math.ceil(h / 28) + 8
    return n


class Batch:
    def __init__(self, cap: float, log=print):
        self.cap, self.log, self.client = cap, log, _client()
        (STORE / "cache").mkdir(parents=True, exist_ok=True)
        self.ledger = STORE / "spend.jsonl"

    @property
    def spent(self) -> float:
        if not self.ledger.is_file():
            return 0.0
        return sum(json.loads(x)["usd"] for x in self.ledger.read_text(encoding="utf-8").splitlines())

    def _path(self, q):
        blob = json.dumps(q, sort_keys=True).encode()
        return STORE / "cache" / f"{hashlib.sha256(blob).hexdigest()[:32]}.json"

    def ask(self, questions, live=False, tag=""):
        """questions: [(model, effort, content, schema)]. Returns the parsed answers, None where there is none."""
        paths = [self._path(q) for q in questions]
        todo = {p: q for p, q in zip(paths, questions) if not p.is_file()}
        if todo:
            share = 1.0 if live else 0.5
            out_guess = {"low": 120, "medium": 500, "high": 1500}
            guess = sum((_in_tokens(c) * PRICE[m][0] + out_guess[e] * PRICE[m][1]) * share / 1e6 for m, e, c, _ in todo.values())
            if self.spent + guess > self.cap:
                raise CapReached(f"{len(todo)} questions could cost ${guess:.2f}; ${self.spent:.2f} of ${self.cap:.2f} is spent")
            (self._live if live else self._batch)(todo, tag)
        out = []
        for p in paths:
            out.append(json.loads(p.read_text(encoding="utf-8"))["answer"] if p.is_file() else None)
        return out

    @staticmethod
    def _params(q):
        model, effort, content, schema = q
        clean = [{k: v for k, v in b.items() if k != "_size"} for b in content]
        return dict(model=model, max_tokens=8000 if effort != "low" else 3000, messages=[{"role": "user", "content": clean}],
                    output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema}})

    def _save(self, path, q, m, share):
        pin, pout = PRICE[q[0]]
        usd = (m.usage.input_tokens * pin + m.usage.output_tokens * pout) * share / 1e6
        answer = None
        if m.stop_reason == "end_turn":
            try:
                answer = json.loads(next(b.text for b in m.content if b.type == "text"))
            except (StopIteration, ValueError):
                pass
        path.write_text(json.dumps({"answer": answer, "model": m.model, "stop": m.stop_reason, "usd": usd,
                                    "in": m.usage.input_tokens, "out": m.usage.output_tokens}), encoding="utf-8")
        return usd, m.usage.input_tokens, m.usage.output_tokens, answer is None

    def _book(self, rows, tag, seconds, kind):
        r = dict(tag=tag, kind=kind, n=len(rows), usd=sum(x[0] for x in rows), tokens_in=sum(x[1] for x in rows),
                 tokens_out=sum(x[2] for x in rows), unanswered=sum(x[3] for x in rows), seconds=round(seconds))
        with self.ledger.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(r) + "\n")
        self.log(f"[{tag}] {kind}: {r['n']} questions, ${r['usd']:.3f} (total ${self.spent:.2f}), {r['seconds']} s, {r['unanswered']} unanswered")

    def _live(self, todo, tag):
        from concurrent.futures import ThreadPoolExecutor

        t = time.time()

        def one(pq):
            try:
                return self._save(*pq, self.client.messages.create(**self._params(pq[1])), 1.0)
            except Exception as e:  # noqa: BLE001 - one failed question must not lose the others
                self.log(f"[{tag}] {type(e).__name__}: {str(e)[:160]}")
                return None

        with ThreadPoolExecutor(16) as pool:
            self._book([r for r in pool.map(one, todo.items()) if r], tag, time.time() - t, "live")

    def _batch(self, todo, tag):
        t, by_id = time.time(), {p.stem: (p, q) for p, q in todo.items()}
        ids = list(by_id)
        for k in range(0, len(ids), 1000):  # keeps each upload well under the size limit
            part = ids[k:k + 1000]
            b = self.client.messages.batches.create(requests=[{"custom_id": i, "params": self._params(by_id[i][1])} for i in part])
            with (STORE / "batches.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"id": b.id, "tag": tag, "n": len(part), "at": time.strftime("%H:%M:%S")}) + "\n")
            by_id[b.id] = part
        waiting = [i for i in by_id if i.startswith("msgbatch")]
        while waiting:
            time.sleep(8 if time.time() - t < 300 else 20)
            for i in list(waiting):
                if self.client.messages.batches.retrieve(i).processing_status != "ended":
                    continue
                rows = []
                for r in self.client.messages.batches.results(i):
                    if r.result.type == "succeeded":
                        rows.append(self._save(*by_id[r.custom_id], r.result.message, 0.5))
                    else:
                        self.log(f"[{tag}] {r.result.type}: {str(getattr(r.result, 'error', ''))[:200]}")
                self._book(rows, tag, time.time() - t, "batch")
                waiting.remove(i)
