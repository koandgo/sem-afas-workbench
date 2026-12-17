"""Autofocus playground: watch each search step to focus on a recorded SEM volume.

    python serve.py [--data FOLDER] [--port 8765] [--no-browser]

FOLDER holds vol_01, vol_02, ... The first start copies the team's code into vendor/. Serves on 127.0.0.1 only. If the port is taken, the next free one is used.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")          # models predict one row at a time; more threads only add overhead

import argparse
import json
import sys
import threading
import time
import traceback
import warnings
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

warnings.filterwarnings("ignore", message="Trying to unpickle")

from setup_code import setup

HERE = Path(__file__).resolve().parent
PAGE = HERE / "index.html"
M = None                                                # methods.py, imported by main() once the code and the data are in place


def find_data(given):
    """The dataset folder: --data, then SEM_DATA, then the usual places."""
    asked = given or os.environ.get("SEM_DATA")
    usual = [HERE.parent / "data" / "sem_fastgym_v1", HERE.parent.parent / "SEM-FASTGym" / "data" / "sem_fastgym_v1",
             Path.home() / "Downloads" / "SEM-fastgym"]
    if os.environ.get("SEM_FASTGYM_DIR"):
        usual.insert(0, Path(os.environ["SEM_FASTGYM_DIR"]) / "data" / "sem_fastgym_v1")
    places = [Path(asked).expanduser()] if asked else usual
    for p in places:
        if (p / "volumes.csv").is_file() and any(p.glob("vol_*/dataset_labels.csv")):
            return p.resolve()
    sys.exit("SEM-FASTGym images not found. Looked in:\n" + "".join(f"    {p}\n" for p in places) +
             "Point to the folder that holds volumes.csv and vol_01, vol_02, ...:\n\n    python playground/serve.py --data FOLDER\n\n"
             "Dataset: https://doi.org/10.5281/zenodo.25042491")


class BadRequest(Exception):
    pass


def volumes():
    return {"api": 3, "methods": M.METHODS, "volumes": [
        {"vol": v, "shape": [int(r["grid_size"])] * 3, "date": r["acquired_date"], "mag": r["magnification_x"]} for v, r in sorted(M.info().items())]}


def grid(v):
    vol, s = M.volume(v), M.sharpness(v)
    return {"vol": v, "shape": vol.shape, "label": vol.opt, "dac": [a.tolist() for a in (vol.zv, vol.xv, vol.yv)],
            "sharp": (s / s.max()).round(3).tolist()}


class Handler(BaseHTTPRequestHandler):
    def send(self, code, body, kind, cache="no-store"):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.end_headers()
        self.wfile.write(body)

    def json(self, data, code=200):
        self.send(code, json.dumps(data, default=lambda o: o.item()).encode(), "application/json")

    def do_GET(self):
        u = urlsplit(self.path)
        q = {k: a[0] for k, a in parse_qs(u.query).items()}
        try:
            if u.path == "/":
                self.send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif u.path == "/api/volumes":
                self.json(volumes())
            elif u.path == "/api/grid":
                self.json(grid(self.vol(q)))
            elif u.path == "/api/run":
                v, t0 = self.vol(q), time.time()
                method = q.get("method")
                if method not in M.METHODS:
                    raise BadRequest(f"method must be one of {', '.join(M.METHODS)}")
                at = self.at(v, [q.get(k) for k in "zxy"])
                self.json({**M.run(v, at, method), "seconds": round(time.time() - t0, 2)})
            elif u.path.startswith("/img/") and u.path.endswith(".png"):
                p = u.path[5:-4].split("/")
                if len(p) != 4:
                    raise BadRequest("use /img/<vol>/<z>/<x>/<y>.png")
                v = self.vol({"vol": p[0]})
                self.send(200, M.volume(v).files[self.at(v, p[1:])].read_bytes(), "image/png", "max-age=86400")
            else:
                self.json({"error": "not found"}, 404)
        except BadRequest as e:
            self.json({"error": str(e)}, 400)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:
            traceback.print_exc()
            self.json({"error": f"{type(e).__name__}: {e}"}, 500)

    @staticmethod
    def vol(q):
        if q.get("vol") not in M.info():
            raise BadRequest(f"unknown volume {q.get('vol')}")
        return q["vol"]

    @staticmethod
    def at(v, parts):
        try:
            at = tuple(int(a) for a in parts)
        except (TypeError, ValueError):
            raise BadRequest("z, x and y must be whole numbers") from None
        if not M.recorded(M.volume(v), at):
            raise BadRequest(f"{at} is outside the recorded grid {M.volume(v).shape}")
        return at

    def log_message(self, *a):
        pass


def main():
    global M
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", help="folder that holds volumes.csv and vol_01, vol_02, ...")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    os.environ["SEM_DATA"] = str(find_data(a.data))
    setup()
    import methods
    M = methods
    for port in range(a.port, a.port + 20):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
            break
        except OSError:
            continue
    else:
        sys.exit(f"No free port between {a.port} and {a.port + 19}")
    url = f"http://127.0.0.1:{port}/"
    print(f"Autofocus playground: {url}   (Ctrl+C to stop)", flush=True)
    if not a.no_browser:
        threading.Timer(0.3, webbrowser.open, [url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
