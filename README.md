# SEM AFAS Workbench

Test whether reusing consecutive SEM frames reduces the need for dedicated
focus probes while preserving exact focus and stigmation success.

## Start here

Run these commands from the repo root in the same Python environment as MoLab.

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
sem-afas smoke
```

The smoke command runs stop-at-start on a toy microscope. It should report
`success`, zero moves and one image.

## Use existing SEM-FASTGym data

Use your initialized SEM-FASTGym environment. This adapter targets commit
`95d5048`. For a fresh environment, install that checkout with
`python -m pip install -e /path/to/SEM-FASTGym`.

```bash
sem-afas replay /path/to/sem_fastgym_v1 --volume vol_01 --start 0 0 0
sem-afas replay /path/to/sem_fastgym_v1 --volume vol_01 --start 1 0 0
```

The path should contain `volumes.csv` and `vol_01/`. The two commands should
return `success` and `wrong_stop`, respectively. Both check the adapter with
stop-at-start. `notebooks/00_initialize.py` runs the toy smoke check in marimo.

## Module map

| Module | Responsibility |
|---|---|
| `contracts.py` | Shared observation, action and result types |
| `adapters/` | Microscope or simulator I/O |
| `data_tools/` | Dataset manifests, checks and split definitions |
| `features/` | Image and image-pair measurements |
| `models/` | Fit, predict and calibrate |
| `controllers/` | Choose STOP, correction or a probe |
| `evaluation.py` | Run episodes and count moves and images |
| `notebooks/` and `cli.py` | Call the package and display results |

See [AGENTS.md](AGENTS.md) before changing the workflow.
The initial experiment sequence is in [docs/development.md](docs/development.md).
