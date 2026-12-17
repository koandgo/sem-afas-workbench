# Full workspace: everything behind our SEM-FASTGym results (no images)

Status: 17 December 2026. Work by Kohen G with Claude Code. This is a copy of our whole SEM-FASTGym working folder: code, results, logs, trained models and paper drafts. It's here so you can read any number back to the run that made it, and rerun anything.

**The short, reviewed write-ups are elsewhere:** [`untrained_search/README.md`](../untrained_search/README.md) on this branch (also in PR #1) and `bayes_search/` on `koandgo/bayes-search`. Start there; come here for the detail.

## Where to look first

| You want | Open |
|---|---|
| Top-5 methods, with and without edge starts, against RL | [outputs/edge/results.txt](outputs/edge/results.txt) |
| Head-to-head with your `v4` under one set of rules (FASTGym, MoS2) | [outputs/h2h/RULES.md](outputs/h2h/RULES.md), [outputs/h2h/results.txt](outputs/h2h/results.txt) |
| Our search with the benchmark's simulated off-grid frames (comparison only) | [outputs/h2h/sim_results.txt](outputs/h2h/sim_results.txt) |
| Trained search + climb, and climb only (model search) | [outputs/model_search/RESULTS.md](outputs/model_search/RESULTS.md), `PLAN.md` |
| Every method rescored on non-edge starts | `outputs/claude_agents/inner_starts.json` |
| Known / New settings, both brightness versions | [outputs/two_settings/README.md](outputs/two_settings/README.md) |
| Overnight untrained search and blur-formula jump (FASTGym, DeepFocus) | `local/overnight_report.md`, `outputs/combined/` |
| MoS2 STEM series | `outputs/mos2/` |
| Audit of your jump model's features | `outputs/feature_audit/` |
| Our reviews of your work | `local/collab_review_2026-12-17.md`, `outputs/review_of_their_update_2026-12-16.md` |
| Paper outline and summary drafts | `paper/OUTLINE.md`, `paper/SUMMARY_DRAFT.md` (also `.docx`/`.pdf`) |
| The standard start sets | `outputs/fixed_starts_100.csv` (4,000 starts), `fixed_starts_inner.csv` (1,794 non-edge), `fixed_starts_50.csv` |

## Layout

The folders mirror the SEM-FASTGym repository root, so the scripts run unchanged from there.
- `baselines/`: our search methods as importable modules (`landscape_bo.py`, `sharpness_bank.py`, `fast_search.py`, the Claude agents and so on). `methods.py` is the benchmark's file with our edits.
- `local/`: one script per experiment, plus run notes. Names say what they do (`h2h_*`, `edge_*`, `ms_*` for model search, `mos2_*`, `deepfocus_*`, `probe_jump*`, `combined*`). `lab_*.py` are early scratch experiments, kept for the record.
- `scripts/`: helpers. `set_claude_key.py` stores a Claude key in the operating system's keyring; no key is in any file here.
- `outputs/`: every result, per-start run file, log and learned model. Most folders have a `.txt` table next to the `.json` it was made from.
- `paper/`: drafts and the scripts that make the figures. The figures themselves are images, so they're left out; `paper/make_figures.py` rebuilds them.
- `MANIFEST.txt`: every file copied, with its size. Its "left out" list was written before the trimming below.

## Rules behind the numbers
- Recorded images only: asking for an unrecorded setting is refused and still costs an image.
- Nothing given away: no grid size, edges, distance to the answer, sample names or dates.
- Headline starts are off every edge (`fixed_starts_inner.csv`). `outputs/edge/` adds the 2,206 edge starts.
- Every score twice: brightness left in, and divided out. On samples 14 to 40 brightness drift gives part of the answer away, so the fair figure is probably between the two.
- 25 images at most; going back to the chosen image costs one.
- Mean ± SD between samples; ranges are paired bootstraps over samples. The 30 test samples have been scored many times, so treat them as lightly used.

## How to rerun
1. Clone SEM-FASTGym and download the dataset (Zenodo DOI 10.5281/zenodo.25042491) into `data/sem_fastgym_v1/`.
2. Copy this folder's contents over the repository root.
3. Use Python 3.12 with numpy, scipy, scikit-learn, torch (GPU optional), opencv-python and joblib.
4. Run the script for the table you want, from the repository root. Each script's docstring says what it writes. For example:
   - `python local/edge_score.py` remakes `outputs/edge/results.txt` from the saved runs.
   - `python local/h2h_score.py` remakes the head-to-head table.
5. A few scripts import your code from `local/v4_run/`, a `git archive` of `jmgerac/night-survey` at 5c5d824. It's left out here because it's already on your branch.

## Left out, and how to get it back
| Left out | Why | Get it back |
|---|---|---|
| All images: dataset frames (6.6 GB of `frames_open`), figures, the MoS2 series, the demo page with embedded images | images | Dataset from Zenodo; figures from `paper/make_figures.py`; MoS2 from the collaborator who recorded it |
| Copies of your repository (`local/v3_run`, `local/v4_run`, `local/sem-afas-review`) and our package clone (`local/afas-package`) | already on GitHub | your branches; `koandgo/*` branches |
| The 7 retrained day-held-out `v4` models (147 MB) | rebuildable | `python local/v4_fair.py train DAY` |
| RL per-episode training logs (`train_episodes.csv`, 102 MB) | not needed to read results | rerun RL training; the evaluations and checkpoints are kept |
| Perturbed fields for the brightness-offset check, DeepFocus window spectra | rebuildable | `local/ms_perturb.py`, `local/deepfocus_windows.py` |
| Cached Claude replies (about 22,000 small files) | API caches | the totals and costs are in `outputs/claude_agents/*.jsonl` |
| Packaging zips and a duplicate start-set package | duplicates | `local/build_*.py` |
