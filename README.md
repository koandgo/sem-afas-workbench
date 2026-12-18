# Hocus Auto-Focus: SEM autofocus playground

**2026 Microscopy Hackathon, Challenge 3.25** (Kohen Goble, Kyle Hollars, Jess Gerac). Fast autofocus and autostigmation for scanning electron microscopy, on the SEM-FASTGym dataset.

## Start here: launch the interactive web page

You need Python 3.10+ and git. Everything runs locally; no GPU is needed.

1. **Get the code** (a full clone: the first launch copies team code from other branches of this repository):

```bash
git clone https://github.com/koandgo/sem-afas-workbench.git
cd sem-afas-workbench
git switch kyle/autofocus-playground
```

2. **Install the Python packages:**

```bash
pip install -r playground/requirements.txt
```

3. **Get the images.** Download SEM-FASTGym v1.0 (https://doi.org/10.5281/zenodo.25042491), or use the downloader in the benchmark's repository (`python scripts/download_dataset.py` in https://github.com/zzy-kevin/SEM-FASTGym). You need the folder that holds `volumes.csv` and `vol_01`, `vol_02`, ... The images are not in this repository.

4. **Launch:**

```bash
python playground/serve.py --data /path/to/sem_fastgym_v1
```

Your browser opens at http://127.0.0.1:8765/. Stop with Ctrl+C. If the data is in `data/sem_fastgym_v1` inside this repository, `--data` can be left out.

| Page | Address |
|---|---|
| Landing page | http://127.0.0.1:8765/ |
| Presentation (the video's slides; arrow keys, F for full screen) | http://127.0.0.1:8765/ui/present/ |
| Watch a search on any sample, with a 3D view | http://127.0.0.1:8765/ui/cube/ |
| Results tables and charts | http://127.0.0.1:8765/ui/results/ |
| How Fourier Focus works | http://127.0.0.1:8765/ui/dfd-explained/ |

The first launch also downloads the benchmark's RL agent from GitHub (about 1 MB). Precomputed scores are in `playground/reports/`, so the results pages need no long runs. More detail: [playground/README.md](playground/README.md).

## Original challenge brief


**Challenge 3.25 — Fast and robust autofocus and autostigmation for scanning electron microscopy**

How reliably can a controller reach the optimal focus and stigmation in a
small number of steps, including on unfamiliar specimens and magnifications?

In the planned experiment, the controller will see the images collected so far, relative
positions, previous actions and remaining budget. It can adjust focus (Z),
adjust either stigmator (X or Y), or stop. SEM-FASTGym supplies the images
and scores the final position against the expert optimum.

Compare exact success at the same move budgets and starting points. Report
moves, images, wrong stops, exits and remaining distance alongside success.
Keep results for unseen specimens and unseen magnifications separate.

## Repository layout

The working code is in `playground/` (see "Start here" above). The other folders are the original planning scaffold.

- [Research plan](docs/development.md) describes proposed comparisons.
- [Agent guidelines](AGENTS.md) define what can change in this phase.
- Keep local datasets and CSVs under the ignored `data/` directory.
