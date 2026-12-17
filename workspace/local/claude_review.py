"""Ask Claude Opus 5.5 for an independent bug review of the overnight code.  Key from Windows Credential Manager (never printed).
    python local/claude_review.py OUT.md file1 file2 ...      cost is printed and appended to local/overnight_log.md"""
import sys, time, keyring, anthropic

PRICE_IN, PRICE_OUT = 4.0, 20.0          # $ per million tokens, claude-opus-5-5
BRIEF = """You are reviewing research code for an autofocus benchmark on scanning electron microscope images. Report only real defects that would make a reported score wrong or unfair. No style comments.

Setting.  FASTGym: 40 samples, each a recorded 3-D grid of settings (focus, stigmator x, stigmator y); the best setting is the grid centre (offset 0,0,0). Searches start off every edge, may only image recorded settings (an unrecorded one is refused and still costs an image), are limited to 25 images (going back to the sharpest one counts as an image), and must END on the best setting to count as right. DeepFocus: 47 fields of view, each with a recorded focused image (offset 0) and ~110 other recorded images at random offsets; the search picks among the recorded images and is right if it ends on the focused one. Two sharpness versions: log lmin with brightness left in ('raw') and divided out ('corrected', minus 2 log mean).

The method must not learn from or be told about the answer: no grid size, edges, distance to the best setting, sample names, or which DeepFocus image is the focused one. Check for: answer leakage; off-by-one or sign errors in coordinates (start offsets, relative positions, units); images counted wrongly (refusals, going back, the jump); the limit of 25 exceeded; arms that are supposed to share images but don't, or vice versa; scoring/averaging errors (mean over starts within a sample, then mean ± SD over samples); bootstrap mistakes; randomness that makes arms not comparable; anything that silently differs from the docstrings.

For each finding give: file and line, what is wrong, a concrete input that shows it, and how much it could move the scores. Then list things you checked and found correct. Say plainly if you find nothing serious."""


REPORT = """You are an independent, skeptical reviewer of a short research report on autofocus search for electron microscopes. The report comes first, followed by the raw score files it summarises.
Check every number in the report against the score files and list any that don't match (quote both). Then list every claim that goes further than the evidence: leads called proven when the likely range includes zero, gains on tiny test sets, comparisons across data sets that aren't comparable, choices that may have been made on test data, missing caveats. For each, suggest a corrected wording. Keep it short; no style comments. Say plainly if the report is fair."""


def main():
    global BRIEF
    out, files = sys.argv[1], sys.argv[2:]
    if files and files[0] == "--report": BRIEF = REPORT; files = files[1:]
    body = "\n\n".join(f"===== {f} =====\n{open(f, encoding='utf-8').read()}" for f in files)
    client = anthropic.Anthropic(api_key=keyring.get_password("sem-fastgym", "anthropic-api-key"))
    t = time.time(); kw = dict(model="claude-opus-5-5", max_tokens=32000, output_config={"effort": "high"}, system=BRIEF, messages=[{"role": "user", "content": body}])
    try:
        with client.beta.messages.stream(betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kw) as s: msg = s.get_final_message()
    except TypeError:                                               # SDK without the fallbacks argument
        with client.messages.stream(**kw) as s: msg = s.get_final_message()
    if msg.stop_reason == "refusal": print("declined:", getattr(msg, "stop_details", None)); return
    text = "".join(b.text for b in msg.content if b.type == "text"); u = msg.usage
    cost = u.input_tokens * PRICE_IN / 1e6 + u.output_tokens * PRICE_OUT / 1e6
    open(out, "w", encoding="utf-8").write(text)
    note = f"- {time.strftime('%H:%M')}: Claude Opus 5.5 code review of {', '.join(files)} -> {out}; {u.input_tokens} in / {u.output_tokens} out tokens, about ${cost:.2f}, {time.time()-t:.0f}s, stop {msg.stop_reason}.\n"
    open("local/overnight_log.md", "a", encoding="utf-8").write(note); print(note)


if __name__ == "__main__":
    main()
