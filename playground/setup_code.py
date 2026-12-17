"""Copy the team's search code into vendor/ from pinned commits of this repo. serve.py runs this when vendor/ is missing."""
import io
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
VENDOR = HERE / "vendor"
CODE = {   # folder: (branch, commit, paths)
    "jmgerac_night-survey": ("jmgerac/night-survey", "5c5d824307680661e7607008f1c8588304a599db",
                             ["env.py", "feat.py", "configs", "tables", "v3_clean", "v4", "v4_reorder", "finish/fc02_skip.py", "night2/out/j2/final_model"]),
    "koandgo_untrained-search": ("koandgo/untrained-search", "11cb06ab57a851a3fb6891a880fdb79ba1cd27a8",
                                 ["untrained_search/code", "bayes_search/search.py", "bayes_search/tables"]),
}


def setup():
    for name, (branch, commit, paths) in CODE.items():
        if (VENDOR / name).is_dir():
            continue
        print(f"Copying code from {branch} at {commit[:7]} ...", flush=True)
        git = ["git", "-C", str(HERE)]
        if subprocess.run([*git, "cat-file", "-e", f"{commit}^{{commit}}"], capture_output=True).returncode:
            sys.exit(f"Commit {commit[:7]} is not in this clone. Run this, then try again:\n\n    git fetch origin {branch}\n")
        top = subprocess.run([*git, "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=True).stdout.strip()
        tar = subprocess.run(["git", "-C", top, "archive", commit, *paths], capture_output=True, check=True).stdout
        part = VENDOR / f"{name}.part"
        shutil.rmtree(part, ignore_errors=True)
        part.mkdir(parents=True)
        with tarfile.open(fileobj=io.BytesIO(tar)) as t:
            t.extractall(part, filter="data")
        part.rename(VENDOR / name)


if __name__ == "__main__":
    setup()
