# SEM AFAS Workbench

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

## Current scope

This workbench is for planning and dataset review. All Python files,
including the notebook and tests, are empty placeholders. There is no
installation or execution step.

- [Research plan](docs/development.md) describes proposed comparisons.
- [Agent guidelines](AGENTS.md) define what can change in this phase.
- Keep local datasets and CSVs under the ignored `data/` directory.
