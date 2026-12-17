# Fast SEM autofocus and astigmatism correction
## Research and implementation plan · Revision 2 · 15 December 2026

**Research question.** Can a controller use consecutive corrective moves as measurements and learn when a separate focus probe is worth the cost? Test exact stopping at the expert setting within ten moves on unfamiliar specimens.

**First deliverable.** Run a matched comparison of single-frame, fixed-pair, recent-frame and adaptive controllers. Use a local estimator for each decision and a coding agent to develop and test variations offline. Keep the data sources and control budgets separate. The literature review, software notes and download checklist follow. Sections 1–7 cover the benchmark, experiment and delivery plan. The final section catalogs Miro resources.

**Scope.** The challenge asks for fast, robust closed-loop control. The ten-move endpoint, experimental budgets, schedule and promotion criteria below are proposed design choices. This is a source review and experiment design. No models have been trained or benchmarked for this plan.

## Evidence behind the revised plan

**Decision for the first build.** Compare a fixed symmetric focus pair with a controller that reuses the last two frames, knows what move connected them and requests a dedicated probe only when necessary. Use a common controller and common action accounting. The scientific contribution to test is whether this saves acquisitions at comparable accuracy on new specimens. Paired imaging and directional features already have strong precedents.

### Brief literature review

| Work | What was demonstrated | What to test here |
|---|---|---|
| [Nicolls, de Jager & Sewell, predictive SEM autofocus](https://www.dip.ee.uct.ac.za/~nicolls/publish/fn97-ultra.pdf) | A transfer-function model uses Fourier ratios across imaging conditions to infer defocus. | Start with differences in log spectral power by frequency and orientation. Check whether the result is less sensitive to specimen texture than raw FFT energy. |
| [Binding, Mikula & Denk, MAPFoSt, 2013](https://doi.org/10.1017/S1431927612013852) | Two defocused test images support joint inference of focus and both astigmatism components at low dose. | Compare a physics-based pair estimator with a learned one using the same observations. The published dose results cannot be recovered from FASTGym step counts. |
| [Schubert, Saxena & Kornfeld, DeepFocus, 2024](https://doi.org/10.1038/s41467-024-45042-3), Figs. 1–4, Table 2 and Methods | A CNN maps paired defocused patches to a correction vector. Patch weighting improves use of informative regions. The study reports rapid convergence within three iterations in its tested conditions. Changing instruments required recalibration in their transfer experiment. | Reproduce the example, then train in grid units. Compare fixed pairs, reuse of recent observations and explicit probes. A DeepFocus iteration can require multiple images and control changes. |
| [DeepScore in the same paper](https://doi.org/10.1038/s41467-024-45042-3), Fig. 5 and Methods | A learned scalar image-quality estimate supports numerical search and automatic generation of calibration labels. | Compare a scalar quality model with direct vector regression. Test whether the predicted aberration minimum agrees with expert centers before using it to guide search. |
| [BEACON, 2025](https://doi.org/10.1038/s41524-025-01766-4) | In HAADF-STEM a Gaussian process models normalized variance and an upper confidence bound selects the next setting. | Compare a constrained GP fallback with greedy correction. Treat the STEM result as evidence for the workflow. Its performance on these SEM grids is unknown. |

**Where transfer can fail.** DeepFocus demonstrated transfer from neural tissue to tin on carbon under setup A. Under setup B the authors adapted the last three layers using 100 samples at ten locations and 50,000 training iterations. The study used Zeiss Merlin and UltraPlus systems. FASTGym uses a Hitachi SU7000. Specimen transfer, instrument transfer and calibration with target labels answer different questions. Keep results separate. This is a targeted review, with no claim of exhaustive novelty.

### Three different software resources

| Resource | Inspect first | Recommended use |
|---|---|---|
| [Original DeepFocus](https://github.com/StructuralNeurobiologyLab/DeepFocus) · [archived release](https://zenodo.org/records/8422791) | [Inference](https://github.com/StructuralNeurobiologyLab/DeepFocus/blob/main/scripts/infer_examples.py), [loader](https://github.com/StructuralNeurobiologyLab/DeepFocus/blob/main/deepfocus/dataloader.py), [training](https://github.com/StructuralNeurobiologyLab/DeepFocus/blob/main/scripts/train_deepfocus.py) and deepfocus/deepscore.py | Reference implementation for the supplied paper. The small archive includes a model and sample frames. Start here for source-domain verification. |
| [ELEKTRONN3](https://github.com/ELEKTRONN/elektronn3) · [deepfocus branch](https://github.com/ELEKTRONN/elektronn3/tree/deepfocus) | [Conv3DLayer](https://github.com/ELEKTRONN/elektronn3/blob/deepfocus/elektronn3/models/simple.py), [specialized trainer](https://github.com/ELEKTRONN/elektronn3/blob/deepfocus/elektronn3/training/trainer_deepfocusscore.py), transforms and experiment backup | Use the paper branch for reproduction. Reuse the training design selectively. The generic segmentation U-Net and 3-D data pipeline are unnecessary for a pair-to-vector task. |
| [FASTGym DeepFocus-style baseline](https://github.com/zzy-kevin/SEM-FASTGym/blob/main/baselines/deepfocus_style.py) | build_model, _sources, samples, train_and_predict, closed_loop | Independent PyTorch implementation. Seven convolutional blocks, 384-pixel crops, L1 loss, AdamW, five crop predictions and up to three iterations. Trained from scratch per fold. Use as the main learned comparison. |

**Implementation details that change the experiment**

- The original inference script uses ordered negative and positive 5 µm focus perturbations, 512 × 512 crops, ten predictions and normalization (image − 128) / 128. The linked training example uses 384-pixel crops. Preserve each configuration when reproducing it. Do not resize FASTGym frames to 512 and interpret output as physical corrections.
- The [original environment](https://github.com/StructuralNeurobiologyLab/DeepFocus/blob/main/environment.yml) specifies Python 3.8, PyTorch 2.0, CUDA 11.8 and ELEKTRONN3 at the deepfocus branch. Keep it separate from FASTGym’s Python 3.11+ environment. Record the resolved commits. The example can select CPU. If the legacy training environment is difficult to reproduce, test a minimal TorchScript inference path against the example before porting any training code.
- The paper’s loader computes target minus current, converts working distance to µm and retains stigmator units. It expects CSV records and matching base and perturbation filenames. The training script uses a local directory glob and 12 entries per sample. Make paths configurable and validate the actual archive structure before training. Save a single explicit partition manifest.
- In the FASTGym implementation the CNN estimates correction at the **midpoint** of Z−1 and Z+1. Its native loop acquires around a reference and can apply a rounded three-axis target. A strict sequential controller ends at the **last probe**. If the midpoint prediction is (+2, −1, 0) and the last frame was at +1 Z from that midpoint, the remaining correction is (+1, −1, 0). Subtract the actual displacement, then replan after every move. Unit-test both probe orders and clamped moves.
- A 384 × 384 crop can move only four pixels in each direction on a 388 × 388 image. Even opposite corner crops share at least 97.9% of pixels. Treat their spread as a diagnostic. Calibrate STOP on held-out fields. For genuinely different regions, compare smaller tiles with a new pooling head or a compact encoder. The reference model has a fixed flattening shape.
- The upstream training recipe defaults to one million updates per fold. Run a short, labeled development pilot first. Use matched compute for architecture comparisons. Keep full recipe results separate. Verify the benchmark’s prediction cache is accessible only for the requested observation pair.

### Start with the downloaded files

The public records describe different instruments, samples and label systems. No file-level overlap check has been run. Keep raw roots separate, preserve directory structure and compare file and decoded-image hashes after extraction. Never concatenate the labels directly.

| Archive | Published MD5 | Role |
|---|---|---|
| [DeepFocus-main.zip](https://zenodo.org/records/8422791) | 88071b6a15a75727802a0f41af93700a | 8.9 MB code, example and checkpoint |
| [deepfocus_dataset_0.zip](https://zenodo.org/records/8416524) | b203da30ffe73b37e237b0588e54b89e | Source data, part 0 |
| [deepfocus_dataset_1.zip](https://zenodo.org/records/8416524) | b4e621a0a66057e1f575206db29ed6fa | Source data, part 1 |
| [deepfocus_dataset_2.zip](https://zenodo.org/records/8416524) | 1bf7b423580a1474239ab76a7d50e969 | Source data, part 2 |
| [SEM-FASTGym_v1.0.zip](https://zenodo.org/records/25042491) | 8a190321e376e09bd40f53b28a421d70 | Target benchmark |

The DeepFocus data record totals approximately 9.5 GB. Do not infer training, validation or test roles from archive suffixes. The paper reports 400 development examples (320/80 split), plus neural-tissue and tin-on-carbon test sets of 50 and 80 examples for architecture comparison. Reconcile these counts against the metadata and distinguish an aberration example from its many images.

1. Check completed ZIPs with PowerShell `Get-FileHash -Algorithm MD5 -LiteralPath .\deepfocus_dataset_0.zip` and equivalents. List members before extracting. Avoid merging unrelated directories with the same name.
2. Run `python scripts/infer_examples.py` in the original DeepFocus checkout. The authors’ example reports approximately +13.03 µm, +0.32 and −0.15 for the three corrections. Check order and scale against CSV metadata. The example comes from development data and only verifies the installation.
3. Build a crosswalk with dataset, instrument, specimen where verified, field, series, base position, probe displacement, current position, target, unit, split, filename and hash. Missing values stay unknown. Mask identifiers from model input.
4. Train FASTGym from scratch first. Then compare a frozen source encoder with a new grid head, partial fine-tuning, and random initialization at matched target-data and compute budgets. Verify compatible layer shapes and normalization. If the scripted checkpoint cannot be transferred reliably, train an equivalent encoder from the source training split. Never fit on held-out FASTGym volumes for a zero-shot claim.
5. For a separate calibration study, use a fixed small set of labeled **training** fields and vary their number. If calibrating on a new specimen, reserve disjoint fields for evaluation and label this few-shot adaptation. Report calibration image cost and any negative transfer.

## 1 · What we can build on

| Component inspected | What it provides | Design consequence |
|---|---|---|
| [Zenodo record and data card](https://zenodo.org/records/25042491) | 2.7 GB archive, 25,346 grayscale 388 × 388 PNGs from a Hitachi SU7000, 40 fields across ten specimens | Treat a field as one response surface. Adjacent images are strongly related observations. |
| [Volume manifest](https://zenodo.org/records/25042491/files/volumes.csv?download=1) | Date, grid, dimensions, DAC spacing and nominal magnification. No specimen key. | Obtain a verified grouping before claiming unseen-specimen performance. Keep date and volume ID out of model inputs. |
| Per-volume dataset_labels.csv | Filenames encode offsets. Centered grid indices, DAC offsets and absolute settings are supplied. | Use indices for training targets and retrospective scoring only. Never pass paths or absolute coordinates to the policy. |
| [Simulator](https://github.com/zzy-kevin/SEM-FASTGym/blob/main/sem_fastgym/simulator.py) | reset, image, step, move_to, acquire, stop and terminal results | Use a restricted wrapper so algorithms face identical motion limits. A zero relative position means the start, which can be far from optimal. |
| [Gymnasium and examples](https://github.com/zzy-kevin/SEM-FASTGym) | Raw images, observation and reward hooks, discrete and continuous control | Use the simulator for the main comparison. Reserve Gym for RL experiments. |
| [Benchmark helper](https://github.com/zzy-kevin/SEM-FASTGym/blob/main/sem_fastgym/benchmark.py) and [folds](https://github.com/zzy-kevin/SEM-FASTGym/blob/main/configs/folds_cv5.json) | Exhaustive or sampled starts, episode CSVs, exact and volume-average success, failure distance. Five splits of 32 training and eight held-out volumes. | Reproduce the supplied split and run a separate group holdout. |
| [Baseline runner](https://github.com/zzy-kevin/SEM-FASTGym/blob/main/scripts/run_benchmark.py) | Includes coordinate search, hill climb, quadratic search, Nelder–Mead, BEACON, GP search, MAPFoSt, DAgger and optional DeepFocus | Prioritize representative controls. Check move permissions and counting before ranking methods. |
| [Deployment script](https://github.com/zzy-kevin/SEM-FASTGym/blob/main/scripts/afas_rl_v2.py) | PPO model using a 47-dimensional observation, directional sharpness, polar FFT features and history. ONNX runtime and instrument adapter. | Use for integration checks. Bundled weights saw all 40 volumes. Retrain by split for generalization comparisons. |

The specimen collection includes catalysts, fibrous carbon, nanotubes, silver and copper surfaces. A fiber can have a strong preferred direction even at perfect focus. The hypothesis is that measuring how directional contrast changes after a known adjustment helps separate that texture from beam distortion. The repository already exploits directional information and history. Our proposed contribution is to explicitly estimate correction uncertainty, use it to choose measurements, and test whether those measurements pay for themselves.

## 2 · Data audit and validation

1. Pin the upstream commit and environment. Verify the existing FASTGym archive against the checksum above. Use the [downloader](https://github.com/zzy-kevin/SEM-FASTGym/blob/main/scripts/download_dataset.py) in local ZIP mode if extraction is required. Keep raw data read-only and log the manifest checksum.
2. Verify 13 × 343 + 25 × 729 + 2 × 1,331 = 25,346 images. Check every point is unique, every cube complete, exactly one center exists per volume, and each image decodes correctly. Check duplicate content across splits. Save a contact sheet of centers and matched offsets for training fields.
3. Work in integer grid units. Focus spacing varies from 8 to 80 DAC and stigmator spacing from 8 to 180 DAC. Report per-axis DAC errors separately. Avoid interpreting a one-step miss as a fixed physical resolution loss.
4. Request a volume-to-specimen and material-family table from the authors. Suggested message follows.

> Could you share the mapping from vol_01 through vol_40 to anonymized specimen IDs and, if available, material families and repeat acquisitions of the same field? We want to hold out all regions from each specimen together. Are there challenge-specific rules for the action set, initial frame, STOP, synthetic boundaries and step cap?

| Protocol | How to run | Claim supported |
|---|---|---|
| Repository CV5 | Use folds_cv5.json unchanged. Report all out-of-fold predictions. | Transfer to held-out fields under the repository split. |
| Primary, when IDs are verified | Hold out each of ten specimens in turn. Fit and calibrate on the other nine with grouped inner validation. Average fields within specimen, then average specimens equally. | Transfer to a new specimen. Hold out whole material families separately if claiming new chemistry. |
| Available immediately | Leave one acquisition date out. Verified date counts are Mar 29 (7), Apr 3 (6), Aug 24 (2), Aug 27 (2), Oct 8 (7), Oct 29 (7), Oct 31 (9), all 2026. | Date shift only. The same specimen may recur. |
| Magnification stress test | 33 fields have magnification. Hold out 25,000× and above (10), train below (23), exclude 7 unknowns. Also stratify ordinary predictions by magnification. | Transfer across this observed range, confounded by specimen and acquisition conditions. |

Pre-register splits and model selection rules. Never train on a pair, crop or trajectory spanning a test group. Fit feature transforms and confidence calibration within training data. For iterative agent development, isolate a development subset and reserve untouched groups for confirmation. If all groups have already informed development, label subsequent CV exploratory and seek fresh confirmation data.

## 3 · Make the budget fair

Use [the 13 actions](https://github.com/zzy-kevin/SEM-FASTGym/blob/main/sem_fastgym/actions.py) through SEMSimulator. One move changes exactly one of focus Z, stigmator X or stigmator Y by ±1 or ±2 grid steps. STOP declares the current position. Start with one image at zero moves. Every probe and return costs a move. Stop explicitly after the last allowed move. Track actual images separately, including reset. A move leaving the simulated area can terminate without a fresh frame. Test Gym and simulator counting independently before comparing them.

Success requires stopping exactly at (0,0,0) in hidden centered coordinates. Merely visiting the center is insufficient. For a start (z,x,y), the shortest possible path takes ceil(|z|/2) + ceil(|x|/2) + ceil(|y|/2) moves. Enumerating all lattice points gives these theoretical bounds for the restricted action set.

| Move cap | Reachable starts | Maximum pooled success |
|---:|---:|---:|
| 3 | 8,630 | 34.05% |
| 5 | 22,706 | 89.58% |
| 8 | 25,330 | 99.94% |
| 10, 25 or 50 | 25,346 | 100% |

These are geometry calculations, not measured results. Report all-start success first and reachable-only success as a diagnostic. Recompute bounds for any subset or weighting. Keep arbitrary multi-axis jumps in a separate acquisition-limited track. Do not compare their scores directly to single-axis control.

Use the default synthetic margin of two for repository comparison. Repeat with open_world_margin=None for clamped real frames. Log synthetic encounters and clamps in the evaluator only. Both modes offer potential shortcuts. Add a sensitivity run terminating at the first attempted exit from recorded data and report exits separately. Never filter failed trajectories out of the headline result.

## 4 · Build the controller

### Key experiment · When is a dedicated focus pair worth its cost?

From the published cube counts, a symmetric Z±1 pair is fully recorded at 19,538 of 25,346 reference positions (77.1%). A fixed +1 Z neighbor exists at 22,442 (88.5%). These are geometry counts, not success rates. For side n there are (n−2)n² valid symmetric centers and (n−1)n² valid +Z starts. There are 251,880 directed, non-clamped real transitions across all six signed unit and six signed double moves before splitting. They share many images. Use them as training examples, never as independent replicates.

| Controller | Observation and action | Question |
|---|---|---|
| A · Single | Predict from the current frame alone, re-evaluate after each move. | How well can we do without temporal evidence? |
| B · Fixed pair | Move −1 Z and then +2 Z, predict at the midpoint, correct to the current position. Charge both moves and all subsequent travel. | What is the benefit of deliberately bracketing focus? |
| C · Reuse | Take A’s corrective first move. Thereafter input the previous and current images plus the commanded move. Train directly on the correction at the current frame. | Can a productive move also be the probe? |
| D · Adaptive | Start as C. If ambiguity remains, choose a one-step probe or a corrective move using remaining budget and expected benefit. | Does buying more information help? |
| E · Matched random | Match D’s probe rate by remaining-budget bin using development estimates and randomly select when to probe. | Is the choice of when to probe doing useful work? |

**Two comparisons.** First hold the estimator family, training split and planner fixed while comparing observation strategies. Use simple spectral models for fast iteration. Then compare the winning strategy with the native FASTGym CNN and PPO. Report native and restricted action results in separate tables. For a strict CNN replay, compute predictions only from acquired frames. If a probe is clipped, do not fabricate a symmetric pair. Fall back to A and report the frequency. Use only information actually available through the chosen interface. Break out results for initially pair-eligible starts retrospectively. Keep all starts in the main analysis.

**Probe selection.** For each development state, branch the simulator offline into the best corrective move, candidate probes and STOP. Use the same frozen continuation policy and remaining budget. Label each branch by eventual exact success and charged moves. Fit a small model to predict the gain of probing from observable features, model disagreement and budget. Use cross-fitted training trajectories and a validation threshold. Prefer the corrective move when evidence is weak. Never branch at evaluation time. Compare with a simple disagreement threshold before attributing value to a learned gate.

**A decision rule for the research program.** If B beats C on common interior starts but loses on all starts, investigate boundary handling. If D fails to beat E, improve the reliability estimate or retain C. If the path often reaches the center and then leaves, prioritize STOP calibration. If all methods fail on low-texture fields, report that subgroup and test the physics-based estimator. This separates errors in observation, planning and stopping.

### Feature and label checks

On training fields, calculate three simple focus measures at every grid point. Try Tenengrad gradient energy, variance of the Laplacian and a high-to-mid-frequency power ratio. For each field, measure the distance between each score maximum and the expert center, the center's rank, and the proportion of local improving steps that reduce hidden distance. Plot Z sweeps at several stigmator settings. This establishes whether optimizing sharpness alone targets the desired position.

Generate ordered pairs from real neighboring points. Store indices to images, the signed move and the correction required **at the second image**. For a current position (z,x,y) the target is (−z,−x,−y). Sample volumes equally, then balance center, near, far and boundary states. Validate on natural frequencies. Use the exact same second frames for the single-image comparator. Also compare a move-only model, because restricting pairs to valid edges can leak direction. Evaluate closed-loop from every start to capture the actual cost of obtaining the pair.

| Feature block | Implementation | Diagnostic purpose |
|---|---|---|
| Overall focus | Robust intensity normalization, multi-scale gradient energy, Laplacian variance, saturation and contrast | Determine whether focus improved and flag unreliable texture. |
| Directional structure | Hann-windowed log FFT power in three radial bands and eight angles modulo π. Include normalized second angular harmonics and structure-tensor eigenvalues. | Represent the strength and orientation of directional blur. |
| Change after a move | Current and prior feature vectors, signed difference, log ratios with a floor, axis and step sign/magnitude | Estimate which direction improves the image while reducing dependence on static morphology. |
| Control history | Prior actions, best observed score and relative location, reversals and remaining moves | Detect oscillation and decide whether another measurement is affordable. Keep the budget in the planner. |

Start with three small tree classifiers for the signed integer corrections and a separate binary model for exact center. Use a small ensemble trained by resampling training volumes. Calibrate center probabilities on grouped out-of-fold predictions and report reliability plots, Brier score and wrong-stop frequency. Check uncertainty against actual error on held-out groups. Do not multiply marginal axis probabilities to infer exact success without testing dependence.

### Decision rule

1. At reset, estimate center probability and axis corrections from a single image. Stop immediately only when calibrated evidence warrants it. Otherwise make a useful first move. Compare a fixed +1 Z probe against a predicted corrective move that also supplies a second image.
2. With two frames, update the correction distributions. For every permitted move compute the predicted reduction in expected absolute error along its axis. For correction c and move a, average |c| − |c − a| under the predicted distribution. Penalize immediate reversals unless the previous move made the estimate worse.
3. If the best move is clear, execute it. If predictions disagree, try a one-step probe on the uncertain axis when budget allows. Compare against always exploiting. Later train a probe selector on training-only rollouts by comparing eventual success after each candidate action at the same remaining budget.
4. Re-estimate after each move. At low budget suppress exploratory probes. At a repeated location with no improvement, switch to a bounded local search over neighboring settings. Reserve enough moves to return to a preferred visited point. No free jumps or oracle lookups.
5. Stop using a threshold chosen from inner validation, with explicit STOP at the cap. Record whether the policy exited early, overshot a previously visited center, oscillated or never reached the neighborhood. Use terminal truth only for evaluation.

**Worked decision.** Suppose the model assigns 0.7 probability to needing +2 Z, 0.2 to +1 Z and 0.1 to zero. A +2 move reduces expected Z error by 1.2 steps, while +1 reduces it by 0.8. Choose +2 if no other axis scores higher and confidence is adequate. This example illustrates the rule and uses hypothetical probabilities.

### Escalate only when the diagnostics justify it

- If engineered features miss local changes, try a shared-weight CNN on corresponding patches from both frames. Aggregate patches robustly, concatenate the known move and predict the same outputs. Split before cropping. Avoid rotation or reflection augmentation until the stigmator label transformation is validated.
- If predictions are accurate but trajectories waste moves, train an action-value model on simulated training rollouts or compare imitation learning. Keep the estimator fixed for that comparison.
- If a smooth scalar objective tracks the center locally, test a Matérn GP over episode-relative positions as a fallback. Use only acquired scores, restrict candidates to affordable moves and charge travel. Compare against the repository GP baseline. Drop this branch if maximizing the score systematically misses the expert center.
- If the performance gap is mainly on synthetic edges, prioritize boundary robustness and measured-frame tests before increasing model size.

## 5 · AI coding harness and local execution

Use a small Python project alongside a pinned upstream checkout. Keep upstream code unchanged. A single coding assistant can perform the following roles sequentially. Multiple running agents are optional.

| Role | Inputs and permitted work | Required output |
|---|---|---|
| Experiment designer | Development metrics, failure summaries and current configuration | One falsifiable hypothesis, expected improvement, risk and compute limit |
| Coding assistant | Controller modules and unit tests only | A reviewable patch and test results |
| Deterministic runner | Frozen splits, evaluator, seeds and resource limits | Episode table, run manifest, timings and model checksum |
| Critic | Paired development outcomes and replay traces | Identify which cases improved or regressed and recommend retain, revise or discard |
| Researcher | Review scientific assumptions and locked evaluation | Approve the final comparison and claims |

A local language model can summarize failures or draft patches if offline operation matters. The control path only needs numerical inference. Do not put language generation between image acquisition and the next setting. Start with Python 3.11, NumPy, OpenCV, scikit-learn and the upstream dependencies. Use CPU feature caching first. Consider a GPU for the paired CNN after profiling. Export the selected model only after checking action agreement with the training implementation.

**Suggested project files and contracts**

| Path | Responsibility |
|---|---|
| data_audit.py and splits.py | Validate files, generate immutable group assignments and check overlap |
| environment.py | Expose image, prior commanded moves and remaining budget. Keep simulator internals private. |
| features.py and pairs.py | Cache per-frame measurements and create split-safe neighboring pairs |
| models.py and controller.py | Fit, calibrate, reset state and return one valid action |
| evaluate.py and tests/ | Enforce counting, compare paired starts, test leakage and reproduce runs |
| configs/ and runs/ | Store hypotheses, seeds, versions, hashes, predictions, traces and reports |
| replay.py | Display the start, probes, final frame and expert reference after the episode |

**Example assignment for a coding agent**

> Test whether signed FFT changes reduce stigmator direction errors. Modify only the feature extractor and its tests. Use the frozen development split and identical starts. Compare current-frame features against current plus previous features and signed differences. Report per-axis direction accuracy away from zero, exact success at ten moves, wrong stops, runtime and the three worst volume regressions. Do not inspect outer test groups, change the scoring code or use filename or coordinate metadata. Stop after two candidate configurations.

Run tests before any experiment. Reject changes that alter protected files, expose hidden state, exceed the run budget or omit failed cases. Keep the final evaluator and held-out data outside the assistant's writable development area. Record unsuccessful trials to expose experiment selection bias.

## 6 · Experiment sequence and acceptance criteria

| Run | Question | Comparison |
|---|---|---|
| 0 | Does the evaluator work? | Immediate STOP should succeed at exactly 40 of 25,346 exhaustive starts. A privileged shortest-path test should match the geometry table. Exclude this test from rankings. |
| 1 | How strong is a conventional controller? | Matched hill climb and coordinate search with the same score, moves and return costs. Compare upstream native methods separately if needed. |
| 2 | Does the image predict the direction? | Single-frame estimator versus move-only and paired estimator. Measure signs per axis excluding zero, center detection and closed-loop performance. |
| 3 | Is active probing worth it? | Compare A–E from Section 4 with the same starts and charged actions. Include a fixed one-sided +Z probe as a sensitivity check. |
| 4 | Which components help? | Remove angular FFT, temporal changes, calibration and fallback one at a time. Compare with fold-trained PPO and, if feasible, DeepFocus. |
| 5 | Does the winner transfer? | Freeze selection. Run grouped tests, boundary sensitivity and magnification stress tests. Add noise or small translations separately as synthetic robustness checks. |

**Primary endpoint.** Exact STOP success at ten moves averaged equally by specimen when mapped. Until then report volume-macro success and date-level results with the correct label. Run each cap independently because the controller knows the remaining budget. Use fixed paired starts, initially 32 per development field, then exhaustive evaluation of finalists. Use three seeds for stochastic training and retain per-seed results.

**Secondary diagnostics.** Report pooled success at 3, 5, 8, 10, 25 and 50 moves, all-episode mean moves, successful median moves, wrong stops, truncations, exits, final Manhattan error on failures, within-one-step rate, worst group and p50/p95 CPU decision latency. Separate inference, feature extraction and simulated I/O. Track the fraction reaching the center then leaving it. Distinguish image count from actual hardware time.

**Decision.** A proposed practical target is a gain of at least five percentage points over the strongest comparable development baseline at ten moves, or 20% fewer mean moves with success within one percentage point. Check that fast failures do not explain savings. Report paired group differences and group-bootstrap 95% intervals, resampling specimens when available. Show each group because there are few independent units. If evidence is inconclusive, report the trade-off and retain the simpler controller. These targets are internal choices.

**Required tests.** Verify axis signs with known transitions, reset clears memory, STOP at reset and after the last move, a return costs moves, out-of-range behavior, deterministic replay, all failures included, no train/test group overlap, and no dependence on hidden labels when the observation history is unchanged.

## 7 · Execution plan

Initial upstream commands, run in an isolated Python 3.11+ environment. The self-check is an installation test.

~~~bash
git clone https://github.com/zzy-kevin/SEM-FASTGym.git
cd SEM-FASTGym
git rev-parse HEAD
python -m pip install -e ".[dev]"
# Only if the existing archive still needs extraction. Replace the example path.
python scripts/download_dataset.py --local-zip "D:/data/SEM-FASTGym_v1.0.zip"
python scripts/afas_rl_v2.py --self-check
~~~

| Time estimate | Work | Exit condition |
|---|---|---|
| Hours 0–4 | Check completed downloads, run DeepFocus sample inference and FASTGym smoke tests, request grouping | Example output, counts, action signs, STOP and geometry checks pass |
| Hours 4–10 | Build adapter, metrics, score landscapes and conventional baseline | Repeatable paired starts and a failure replay |
| Hours 10–20 | Cache features and compare A, B and C on development folds | Matched results including probes, travel and failure breakdown |
| Hours 20–30 | Calibrate stopping and compare a simple D against E | Decide whether active probing improves on an equal-cost control |
| Hours 30–48 | Freeze one candidate, evaluate available groups, build demo and concise report | Demonstrate one success and one failure beside the baseline |
| Following 1–2 weeks | Finish exhaustive runs, compare fold-trained PPO and the native CNN, verify specimen mapping, pilot encoder transfer if feasible | Separate tables for matched control, native benchmarks and transfer |

If compute is scarce, finish runs 0–3 before launching the full benchmark. Profile a small sample and extrapolate before scheduling full sweeps. One exhaustive budget has 25,346 episodes per policy across all out-of-fold starts. Six budgets and three seeds give 456,228 episodes per policy before boundary variants. Cache features across episodes and parallelize by fold or volume.

### Demonstration and handoff

Show two controllers starting from the same blurred field. Replay images in lockstep with action, moves left, predicted correction and confidence. After STOP reveal the expert image and plot the paths through the three control axes. Include a case where strong sample texture misleads a sharpness metric. Show success versus move cap and paired group differences alongside the replay.

Deliver the pinned environment, split manifests, controller, model, test suite, raw episode results, summary plots and a reproducible demo command. Attribute Zhang, Howe and Hattrick-Simpers, SEM-FASTGym Dataset v1.0 (2026), [DOI 10.5281/zenodo.25042491](https://doi.org/10.5281/zenodo.25042491), CC BY 4.0. Retain the upstream MIT notice when redistributing code.

**Future integration.** In a larger defect-search workflow, call this routine after navigation or a magnification change and before defect scoring. Return a corrected frame, confidence, acquisition count and failure flag. Route low-confidence cases for human review. The offline grids characterize one instrument and finite control ranges. Live validation would separately need instrument-specific calibration, repeat imaging, settling, drift, charging and dose checks. Expert-center agreement alone does not establish absolute spatial resolution.

## Miro project notes for later use

I reviewed the [Microscopy Hackathon 3 board](https://miro.com/app/board/uXjVH5mMH78=/) and selected projects that affect this controller or the later defect-search workflow. These are proposed integrations. A project description alone does not show a working solution. The [digital twin directory](https://kaliningroup.github.io/mic_hackathon_3/digital_twins/) and [resources page](https://kaliningroup.github.io/mic_hackathon_3/resources/) are useful starting points.

| Priority and board project | Resource to revisit | Specific use and limit |
|---|---|---|
| Now · 3.19 Know when to stop | [Starter notebook](https://github.com/DL4EM/michack3-reliable-sem/blob/main/notebooks/01_getting_started.ipynb) · [evaluation](https://github.com/DL4EM/michack3-reliable-sem/blob/main/docs/evaluation.md) | Borrow recorded-view replay, grouped validation, matched-cost random upgrades and error versus coverage plots. Their target is carbide fraction. Replace it with exact center probability. An abstention counts as failure in FASTGym and can flag a later human handoff. |
| Now · 3.13 AI Skill Factory | [Skill specification](https://github.com/christophys/MLM3_Challenges/tree/main/skill_factory) | Have the coding agent produce an importable Python controller, input contract, configuration and tests. Run it on hidden seeds without LLM calls. Their scored skills target TEM. Adapt the design to SEM. |
| Now · 1.21 Agent-guided model design | [Board, card 1.21](https://miro.com/app/board/uXjVH5mMH78=/) | Compare a frozen baseline, researcher-designed changes and one coding agent under the same trial and compute caps. Record time, model calls, cost and failed trials. Only compare multiple agents if this adds useful information. |
| Now · 3.8 Autonomous TEM/STEM alignment | [Challenge and restricted interface](https://github.com/Advanced-EM/TEM-view-hackathon-2026/tree/main/challenges/02-auto-alignment) | Borrow process isolation, secret starts and stripped metadata. Keep TEM phase-error and SEM grid metrics distinct. |
| Next · 3.24 Resolution and dose | [GeminiSEM example](https://github.com/christophys/MLM3_Challenges/blob/main/sem_resolution_dose/example.ipynb) · [EDMORE](https://github.com/ben-mengz/EDMORE) | First independent simulator test. Freeze the controller, calibrate units on development seeds and evaluate unseen noise and drift. Track simulated time, probe diameter, sampling and contrast-to-noise separately. Use Python for the control loop and [MCP](https://github.com/ben-mengz/EDMORE/blob/main/docs/cookbook/2-mcp.md) for optional orchestration. |
| Next · 3.23 Rough surfaces | [Surface challenge](https://github.com/christophys/MLM3_Challenges/tree/main/sem_3d_surface) | Check whether patch-level focus estimates disagree spatially. On relief, multiple locally correct focal planes can exist. Return a map or request a focal stack instead of averaging away height differences. |
| Later · 3.2 and 3.3 Defect hunt and metrology | [Virtual SEM](https://virtual-sem-hackathon.bracara-photonics.com/) | Insert focus between navigation and measurement. Test in practice mode. Compare downstream detection and measurement errors at equal acquisition cost. Card 3.3 describes invitation access during the event. No scoring attempts needed for development. |
| Later · 3.12 GUI control and 3.22 browser TEM | [GUI challenge](https://github.com/christophys/MLM3_Challenges/tree/main/gui_agent) | Build a screenshot adapter if an API is unavailable. Verify requested setting changes and frame freshness. Keep GUI failures separate from optical errors. |
| Later · 3.14 Active novelty vs quality control | [Simulator notebook linked on the board](https://github.com/yongtaoliu/notebooks/blob/main/mexpsimu_quickstart.ipynb) | Distinguish an unfamiliar feature from an unreliable observation by repeating focus checks. The linked task concerns hyperspectral data. |
| Later · 1.16 SPARE | [Board, card 1.16](https://miro.com/app/board/uXjVH5mMH78=/) | Test downstream defect preservation under limited exposure. Score with raw frames retained. A reconstructed sharp image alone cannot establish physical focus. |

**Resource decision.** No additional large dataset is needed for the first comparison. The HCCI starter is useful as a protocol. EDMORE becomes worthwhile once the FASTGym controller passes its offline tests. The board also lists a [team API credit request](https://kaliningroup.github.io/mic_hackathon_3/api-credits/). Check current eligibility only if using a hosted coding model. No registration or submission was made.
