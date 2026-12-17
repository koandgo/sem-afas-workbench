# Autofocus playground

Pick a recorded sample and a blurry start, then watch our searches step to focus.

## Quick start

From the top of this repo, with Python 3.12 or newer:

```bash
pip install -r playground/requirements.txt
```

```bash
python playground/serve.py --data /path/to/SEM-fastgym
```

The browser opens by itself. Stop the server with Ctrl+C.

- `--data` is the folder that holds `volumes.csv` and `vol_01`, `vol_02`, ... from [SEM-FASTGym](https://doi.org/10.5281/zenodo.25042491). You can leave it out if the data is in `data/sem_fastgym_v1` here, in a `SEM-FASTGym` checkout next to this repo, or in `~/Downloads/SEM-fastgym`.
- The first start copies Kohen's and jclmb7's code from their branches into `playground/vendor/`, and downloads the RL agent from GitHub (about 1 MB). If it says a commit is missing, run the `git fetch` line it prints.
- **Optional, for fair v4 scores:** `python playground/train_v4_heldout.py` (20 to 25 minutes on 20 threads). Until then v4 uses its model trained on all 40 samples, and the page says so.

Other options: `--port N`, `--no-browser`. Keys during playback: left and right arrows step, space plays or pauses.

## Reading the page

- **The maps show microscope settings, not places on the sample.** Every cell is the same field of view at a different focus (dZ) and stigmator (dSx, dSy) setting.
- **Black panel, what the search sees:** only the images it took and the settings it tried, counted from its start.
- **Green panel, the truth only we know:** the expert's setting, the sharpness of every recorded setting and the verdict. It opens when the search stops, or when you press "Reveal the truth".
- **Images used** follows `night/SCORING.md`: the start counts as 1, and going back to the final setting costs 1.

## The searches

| Button | Code | Limit |
|---|---|---|
| Bayesian search (Kohen) | `koandgo/untrained-search` at `11cb06a`, the `bayes` arm of `untrained_search/code/combined.py`, brightness left in | 25 images |
| Probe-jump v4 (jclmb7) | `jmgerac/night-survey` at `5c5d824`, `v4/ctrl.py` | 50 images |
| RL agent (benchmark baseline) | [`zzy-kevin/SEM-FASTGym`](https://github.com/zzy-kevin/SEM-FASTGym) at `95d5048`, `pretrained/plain47_64_64_32/policy.onnx` (PPO) | 50 images |
| Depth from defocus (kyle, experimental) | `kyle_dfd/`, a snapshot of work in progress | none |
| Bayesian search with maps, 80% stop (Kohen) | `koandgo/untrained-search` at `11cb06a`, `bayes_search/search.py` | 25 images |

The code runs unedited. `methods.py` wraps it and records each image it asks for.

## Know before you quote a result

- **v4:** once the held-out models are trained, each run uses one that never saw any sample from that recording day.
- **RL agent:** the only published model was trained on all 40 samples, so what you watch is optimistic. The green panel also shows the fair result for the same start: 3 agents the benchmark retrained without that sample's fold (scores from Kohen's `per_start.csv`). On 400 random starts the published model is exact 84.0% of the time in 22.0 images, and the retrained ones 79.1% in 23.0. Quote the second.
- **The maps search** uses maps of 32 other samples, which can include ones recorded the same day. It also doesn't repeat exactly on every machine.
- **Brightness:** Kohen's sharpness score isn't corrected for the brightness drift on samples 14 to 40, so his results there are probably flattering.
- **DfD** knows where the recorded settings end. The other searches don't.
- **Simulated frames:** v4 and the maps search may ask for settings just outside the recorded ones. They get the benchmark's simulated values from the branches' tables. The RL agent can too, and gets frames from the benchmark's own simulator. The page has no picture for those, so it shows the nearest real one, faded and labelled.

To test a running server: `python playground/check.py`.
