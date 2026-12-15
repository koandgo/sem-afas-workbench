# Instructions for coding agents

Keep changes inside the component that owns the behavior. Start with the
component's tests or a small fixture and make the smallest wiring change
required to expose it through the CLI or notebook. Give each new method
its own module when it can use the existing interface.

## Component boundaries

- Adapters translate simulator calls into `Observation` and `Result`.
  Controller code receives observations through `choose(history)`.
- Feature code transforms images and histories. Model code fits on supplied
  data and returns estimates. The controller turns those estimates into
  actions. Keep file access and training outside the decision loop.
- The evaluator owns budget accounting and terminal metrics. Keep notebook
  cells thin so tests, CLI runs and MoLab use the same implementation.
- Add optional dependencies with the component that needs them. Keep imports
  free of downloads, GPU initialization and training.

Change shared types, the evaluator, a split, or a saved result schema when
the task requires a capability the current interface cannot express or
when correcting a bug. In the handoff explain the reason, list affected
callers, preserve compatible behavior where possible, and add a focused
regression check. Avoid unrelated edits and preserve existing user changes.

## Evaluation rules

- Use focus Z, stigmator X, stigmator Y in that order. The default action set
  has STOP and single-axis moves of ±1 or ±2 grid increments.
- Give the policy images, episode-relative positions, past actions, and
  remaining budget. Keep expert centers, ground-truth offsets, file paths,
  specimen identifiers, future frames and simulator internals with the
  data or evaluator code.
- The initial image costs zero moves and counts as one image. Every move
  request costs one move, including a revisit or exit. Count only delivered
  frames as images. Record whether STOP came from the policy or the budget.
- Freeze starts and seeds before comparing controllers. Split by group
  before cropping, pairing or augmenting. Fit models, feature transforms
  and stopping thresholds on development groups. Use verified specimen
  IDs for unseen-specimen claims. Label acquisition-date and upstream
  volume holdouts according to their respective grouping.
- Record split, simulator revision, dataset digest, seed, boundary mode
  and motion budget with each run. Keep wrong stops and exits in results.
  Distinguish the native upstream acquisition budget when reproducing it.
- Keep raw images, weights, large caches and generated runs out of Git.
  Keep coding agents in the development workflow and numerical inference
  in the microscope control loop.

## Test and hand off

Run `python -m unittest discover -s tests -v` and `sem-afas smoke`.
Use small fixtures for preprocessing, action signs, budget limits and
split overlap. Use a small real-data run when changing the FASTGym adapter.
For each handoff list the changed module, any shared interface change,
the checks actually run, the result path, and remaining limitations.
