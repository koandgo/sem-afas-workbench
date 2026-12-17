# Hackathon paper: working outline (v0.2, 17 Dec 2026)

**Changes in v0.2** (after reading the team's SEM AFAS Workbench, `../sem-afas-workbench`): the challenge question (Challenge 3.25) now frames §1; the workbench's outcome accounting (wrong stop, exit, truncated, final distance) is added to §2; Kyle's training-free depth-from-defocus estimator joins §5 to §7 as a third physics-based method (not yet scored: R9); a new **Fig 12** (real) shows the benchmark's own controllers losing most of their success when the budget drops from 50 to 25 steps, the strongest evidence for the "under 20 images" pitch; the browser playground is listed as a demo and reproducibility item; the workbench's planned matched-cost random probe joins the random section (R10).

**Working title (pick one):**
1. *Finding focus in fewer than 20 images: an untrained Bayesian autofocus for SEM, tested against RL, learned jump models, random search and LLMs*
2. *Fast, fair autofocus and astigmatism correction for SEM: what the benchmarks reward and what a real microscope will*
3. *How many images does an SEM need to find focus? A leakage-aware comparison*

**One-sentence pitch.** Under rules that remove the shortcuts hidden in the FASTGym recordings, a probe-and-Bayes search that needs no training reaches the expert setting in about 15 images (against about 18 for the RL baseline and 17 for the best learned controller), transfers to two other datasets, and beats random search by a wide margin.

**How to read this file.** Each section has (a) *Paragraph plan*: draft paragraphs to build on, written in paper voice; (b) *Components*: bulleted topics that may or may not make it in; (c) *Figures and tables*: what goes where, with the file in `paper/figures/` and whether it holds real numbers or a placeholder. Text in `[CITE]`, `[TBD]` or `[VERIFY]` needs a source, a run, or a check before submission. Every score is mean ± SD, where the SD is the spread between per-sample averages (not a confidence interval); "A vs B" claims carry the paired difference with its 95% range.

---

## 0. Claims ledger (what we can say, and how strongly)

All numbers: 30 FASTGym test samples (none of our settings were chosen on them), 1,794 non-edge starts, at most 25 images, recorded images only, going back to the answer is charged an image. "In" = brightness left in the score; "out" = brightness divided out (the fair version, see §4).

| # | Claim | Evidence | Status |
|---|---|---|---|
| C1 | Our untrained search reaches the expert setting in **15.0 ± 2.1 images** (in) / 15.1 ± 2.6 (out); the RL baseline needs 18.2 ± 2.7. | `outputs/h2h/results.txt`, `outputs/combined/info_scores.txt` | Image saving vs v4 **proven**: −1.94 images (−2.53 to −1.25, out). Vs RL: 4.1 fewer images (planned settings, in). |
| C2 | Success: ours **89.5 ± 26.5%** (in) / **76.9 ± 40.8%** (out); RL recorded-only 71.7 ± 25.5%; v4 retrained on recorded images 74.7 ± 33.8%. | same | Ours(in) − v4: +14.8 (+1.8 to +27.9) proven. **Ours(out) − v4: +2.2 (−10.8 to +13.9), a tie.** Ours(out) − RL: +3.1 (−7.2 to +12.9) not proven; ours(in) − RL +17.2 (+9.3 to +25.6) proven but brightness left in is the leak-prone version. |
| C3 | Random is hopeless: a random draw of 15 settings succeeds at most **2.8%** (k/N bound); the benchmark's random sampling gets 8.3 ± 6.7% at 25 images and 29.0 ± 8.9% only after spending all 50. | §5, Fig 4, Fig 5 | Bound is computed, not replayed. **Run the replay (R1 below).** |
| C4 | No training needed: only a stop threshold and a step size, set on DeepFocus training fields before MoS2 arrived. v4 needs trained models; RL needs PPO training. | §7 | Proven for training. Note the **nearby-preference prior** (see §9) is a tuned element. |
| C5 | Transfer: DeepFocus (47 fields) 79.7 ± 28.3% in 12.3 images vs ≈20% random; MoS2 STEM 93.6% (in) / 92.8% (out) vs v4 38.4%. | `outputs/combined/`, `outputs/mos2/` | DeepFocus: planned settings, one step size set by hand. MoS2: one series, one specimen, ranges too narrow; the stop-threshold diagnosis used MoS2 itself. |
| C6 | Published FASTGym scores are inflated by shortcuts: simulated off-grid frames (−18.2 points when removed from the jump model's training, old recipe), recording-order brightness drift, same-day training (+5.4), start-distance assumptions. | §4, Fig 6 | Strong, multiple independent measurements (ours and the collaborator's). |
| C8 | The classical controllers are slow, not wrong: halving the budget from 50 to 25 steps takes quadratic line search 78.7 → 12.8%, hill climbing 70.9 → 9.6%, Nelder-Mead 37.2 → 8.3%, RL 78.6 → 65.7%; 61 to 80% of the classical runs run out of budget. | Fig 12, `outputs/baselines/comparison*/` | Real, benchmark rules (all grid starts, simulated frames); not comparable number-for-number with C1-C2. |
| C7 | LLMs do not help in the loop: Claude judges image pairs well (Opus 85%) but adds nothing to the search; the stop check under fair rules changed success by −1.0 and −0.4 points. | §3, Fig 7 | n = 68 pairs; 95% range roughly ±10 points, so model differences are **not** distinguishable. |

**Do not claim:** that our search beats RL once brightness is divided out (not proven); that it beats v4 under fair rules (tie in success; the saving is images); that the 86 to 90% figures hold on a real microscope (noise untested); that anything here is dose-optimal (we count images, not electrons).

---

## 1. Background and motivation

### Paragraph plan

**P1: Why an aligned image matters.** Every downstream SEM measurement assumes the beam is focused and the stigmators are cancelled. Defocus blurs edges symmetrically; residual astigmatism blurs them along one axis and turns round features into ellipses, which corrupts size, shape and spacing measurements, lowers the resolution that segmentation and defect detection can use, and misleads any model trained on sharp images [CITE: DeepFocus 2024; focus-measure review Pertuz 2013]. Focus and the two stigmator axes interact (a stigmator error changes the best focus), so they cannot be tuned one at a time with a single sharpness number without risk of settling on the wrong optimum.

**P2: Why it is not trivial.** The sharpness landscape over (focus, stigmator X, stigmator Y) is not a clean bowl: image content changes the score more than blur does (a fibre has a strong preferred direction even when perfectly focused), the same score value means different things on different specimens, there can be a second peak next to the true one (Fig 1c shows vol_14), and the labelled optimum is occasionally not the sharpest frame (vol_16, vol_17). Gradient-based search cannot start far from the optimum because the score is flat when the image is badly blurred. Noise, drift, charging and beam damage make every extra measurement costly and imperfect. The classical baselines in the benchmark illustrate this: hill climbing 37.2 ± 18.7% and Nelder-Mead 20.9 ± 14.6% at 25 images (Fig 5).

**P3: Dose and cost of looking.** Each autofocus image is a dose-bearing measurement of the very region being inspected; repeated scans cause contamination, charging and damage in sensitive samples (polymers, biological tissue, 2D materials, resists), and also cost time during which the stage drifts [CITE]. Low-dose autofocus has been a goal since at least MAPFoSt (two defocused images infer focus and both astigmatism components) [CITE: Binding 2013]. We therefore treat *images acquired* as the primary cost and report it next to every accuracy figure. We do not measure electron dose directly; that needs the instrument (§10).

**P4: Lack of transparency of vendor autofocus.** Commercial autofocus and auto-stigmation routines ship inside closed instrument software. Their algorithms, stopping rules, image counts and failure modes are generally undocumented, they are tuned for typical samples, and they cannot be benchmarked against each other or against published methods on shared data [VERIFY: collect vendor manuals / application notes for Hitachi, Zeiss, Thermo Fisher, JEOL and cite what is and is not disclosed; do not assert beyond what we can cite]. Users meet this as "autofocus works until it silently does not", and cannot diagnose why. Open benchmarks (SEM-FASTGym, DeepFocus data) are the first public way to compare methods, which is why their hidden shortcuts matter (§4).

**P5: Why automate.** Manual focus and stigmation is slow, operator dependent and breaks high-throughput and unattended work (defect search, large-area tiling, in-situ experiments, autonomous labs) [CITE: self-driving microscopy]. A controller that is fast (few images), open (no vendor lock), calibration-light (works on a new specimen without retraining) and honest about uncertainty (knows when to stop or ask a human) is what these workflows need.

**P5b: The challenge question.** The hackathon challenge (3.25, *Fast and robust autofocus and autostigmation for SEM*) asks how reliably a controller can reach the optimal focus and stigmation in a small number of steps, including on unfamiliar specimens and magnifications. We take "small number" literally: every result is reported against the number of images, and our headline budget is under 20.

**P6: What this paper does.** Contributions: (i) a leakage-aware protocol and audit of the FASTGym recordings; (ii) a no-training probe-and-Bayes search that finds the expert setting in about 15 images; (iii) a matched comparison with random, classical, RL, learned-jump and LLM-driven controllers on the same starts and rules; (iv) transfer tests on DeepFocus and an MoS2 STEM series; (v) a list of what must be measured on a real instrument.

### Components (bullets to pick from)
- Resolution loss from astigmatism vs defocus: a figure of the three real frames (Fig 1a already shows in focus / defocused / astigmatic from vol_05).
- Worked example of dose: images × dwell time × beam current for a representative low-dose case; [TBD: values from the SU7000 session metadata].
- Why 3 knobs interact; why sharpness alone is not enough.
- Why autofocus fails on fibres, low-contrast and beam-sensitive samples.
- Timeline of methods: Erasmus/Batten (focus measures) → Ong 1997 (FFT) → Rudnaya 2011 (simplex) → MAPFoSt 2013 → DeepFocus 2024 → BEACON 2025 → SEM-FASTGym 2026 [CITE each; the project plan has the DOIs].
- Vendor opacity: what we could and could not find; invitation to vendors to publish their routines on the benchmark.
- Hackathon context: Microscopy Hackathon 3 challenge text [TBD: link].

### Figures and tables
- **Fig 1** `fig1_problem.png` (real): (a) three real frames, (b) real sharpness landscape slice, (c) two real focus profiles, one single-peaked and one with a rival second peak.
- **Table 1** (text): method timeline with what each needs (images, training).

---

## 2. Problem and benchmark setup

### Paragraph plan

**P1: Task.** Three knobs (focus Z, stigmator X, stigmator Y) on a lattice of recorded settings. A start is an unknown offset from the expert-chosen best setting. The controller may ask for the image at any recorded setting (one image each), and must STOP on the best setting. Success is *exact*: stopping at (0,0,0). Cost is images acquired, start image included, and returning to the chosen setting counts as an image (the official simulator only allows stopping where the stage is; this adds 0.74 images on average and our early counts missed it).

**P2: Data and starts.** SEM-FASTGym V1.0: 40 volumes, 25,346 388×388 images (13 volumes at 7³ grid points, 25 at 9³, 2 at 11³), recorded on a Hitachi SU7000 on seven days [CITE: Zenodo 10.5281/zenodo.25042491]. We use the 1,794 starts that are off every grid edge (33 to 60 per sample), fixed in `outputs/fixed_starts_inner.csv`; 10 samples were used to choose our settings and 30 are test.

**P3: Scoring.** Exact success and mean images, averaged per sample then across samples; SD between samples; paired bootstrap ranges (20,000 draws over samples) for every comparison. Each method is run twice on the same starts, with brightness left in and divided out (§4).

**P4: Two settings.** *Known*: the method may use information learned from other samples recorded on *other days*. *New*: it may use nothing from any sample. Both: no metadata, no assumption about start distance, no sample names or dates, recorded images only, a request for an unrecorded setting costs an image and returns nothing.

**P5: Outcome accounting (shared with the team workbench).** Every episode ends in one of four ways: *success* (STOP at the expert setting), *wrong stop* (STOP elsewhere, with the remaining distance recorded), *exit* (the controller asked for a setting outside the recorded area) or *truncated* (the budget ran out; we record whether STOP came from the policy or the budget). A controller that stops at once looks cheap while failing almost every start, so images are never reported without success, and success never without wrong stops and final distance. Each run records the split, the simulator revision, the dataset digest, the seed, the boundary mode and the budget.

### Components
- Workbench evaluation rules (`sem-afas-workbench/AGENTS.md`): order Z, X, Y; the policy sees images, episode-relative positions, past actions and the remaining budget only; the start costs zero moves and one image; every request costs a move, including a revisit or an exit; only delivered frames count as images. Note: our image count also charges the return to the chosen setting.
- Moves versus images: the benchmark budgets *moves*, we budget *images*; a revisit costs a move but no new image. Say which in every table.
- Holdout labels: our split is by recording day, not by verified specimen; magnification is not held out separately. Say "unseen recording days", not "unseen specimens", unless specimen IDs are checked.
- 13 actions of the Gym/simulator (±1/±2 on three knobs + STOP) vs our free-choice "acquire any recorded setting" interface; why the free interface is closer to how an operator works (set a value, grab a frame).
- Theoretical bounds on success by move cap (3 moves 34.05%, 5 moves 89.58%, 8 moves 99.94%) from the project plan: relevant to why a 5-step start needs jumping.
- Per-start vs per-sample averaging (the collaborator averages per start; convert before comparing).
- Official-simulator agreement check: 354/400 exact live vs 352 replayed, same outcome in 396.

---

## 3. API comparison

*(Interpretation note: "API" is read here as both the interfaces a controller talks to (§3.1) and the LLM APIs we tried as guides (§3.2). Drop whichever half is not wanted.)*

### 3.1 Environment interfaces

**P1.** Four ways to interact with the same recordings: the offline Gymnasium environment (`SEMFastGym`: raw frames, discrete13 or continuous delta actions, reward hooks), the step-based `SEMSimulator` (reset, step, move_to, acquire, stop), our replay tables (per-setting measurements, any request answered by lookup), and a microscope adapter (`SEMInterface`: get/set focus and stigmation, grab image) in the pretrained agent's deployment script. We show that scores from the replay agree with the simulator (396 of 400 identical outcomes) so large comparisons can use tables.

Two more interfaces came from the team: the workbench's planned shared contract (`contracts.py`: one action and observation definition for adapters, controllers and the evaluator, so each method lives in its own module and is scored by one evaluator) and the **browser playground** (`playground/serve.py`), which runs each team member's code unedited, records every image it asks for, and shows a "what the search sees" panel next to a "truth" panel that opens only when the search stops. The playground is our demo and our reproducibility check: anyone can pick a sample and a start and watch four searches (Bayesian, Bayesian with maps, v4, depth from defocus) step to focus.

**Components:** what each interface exposes (hidden relative position, step cap, synthetic margin of 2, `open_world_margin`), who can cheat through which interface (margin frames are returned by the default simulator), counting conventions (reset image, return move, refused request), speed of each (table replays run thousands of starts in minutes).

### 3.2 LLM APIs as guides (Claude Haiku, Sonnet, Opus)

**P2: Setup.** We tested whether a language-model API can improve the search, in three roles: (i) *image judge*, pick the sharper of two frames; (ii) *stop checker*, review the search's proposed answer and say whether to continue; (iii) *driver*, choose the next setting from a text table of scores. Prompts were tuned on the 20-sample tuning half and scored on the held-out half.

**P3: Results.**
- *Image judge* (68 pairs, plain two-image prompt): Opus **85.3%**, Sonnet 80.9%, Haiku 73.5%, against **75.0%** for the sharpness formula. Richer inputs did not help Opus: swapped order 82.4%, "describe first" 83.8%, zoomed crops 77.9%, FFT image 73.5%, score table 75.0%. With n = 68 a 95% range is about ±10 points, so only Opus-plain vs Haiku is clearly separated.
- *Stop checker, old rules* (120 tuning starts): Haiku 88.3% (16.8 images), Sonnet 87.5% (16.8), Opus 86.7% (15.9); the search's own certainty stop on a different 240-start set gave 84.6% (14.6) at 80% and 87.5% (16.2) at 90%. A matched search-alone run on the same 120 starts is still to do (R2).
- *Stop checker, fair rules* (527 non-edge starts per brightness version, Sonnet, $9.61 in total, ≈ $0.009 per search): success −1.0 and −0.4 points, +0.6 and +0.4 images versus stopping at 80% certainty. Sonnet separates right from wrong answers (0.86 vs 0.62 on a 0-1 score) but is too cautious. Stopping the search itself at 50% certainty saves images with no model (78.8 ± 29.7% in 19.3 vs 80.1 in 21.9).
- *Driver:* in early tuning (old rules, 60 to 120 starts) a score-table driver beat the RL agent (Opus 85%, Sonnet 78%, Haiku 78%), but later logged runs ended "interrupted" at 18 to 40%. **[VERIFY: the driver numbers are inconsistent across logs; re-run cleanly before quoting any.]**
- A *trained* image network as grader and advisor inside the search: 75.2% vs 62.1% without (40 held-out samples, 12 starts each, 25-image cap, old rules), i.e. a small trained model beat Claude as the helper.

**P4: Reading.** Language models are good at the perceptual question and add nothing to a search that already has a calibrated sharpness score and a probability of being done; they add latency and cost and cannot sit between image acquisition and the next setting on a live instrument. They may still be useful off-line (writing and testing controllers, summarising failures), which is how the project plan uses them. The team's workbench states the same division as a rule: coding agents belong in the development workflow, numerical inference in the microscope control loop.

### Components
- Model versions and prompts in an appendix (Opus alias to confirm; Sonnet 5.5, Haiku 5.5 from file names).
- Cost and latency table per call (spend log: $11.08 over 1,275 logged calls in `spend.jsonl`; the Sonnet fair run is $9.61; overlap not checked).
- Input-format ablation (plain pair beat zoom, FFT, table, full history; history made search worse).
- Claude as code agent rather than controller (hackathon angle): agent-guided design with fixed trial and compute caps; keep failed trials.

### Figures and tables
- **Fig 7** `fig7_api_comparison.png` (real, one bar still TBD): (a) pair-judging accuracy by model and input, (b) Claude checking the stop (search-alone bar hatched until R2 is run).
- **Table 2**: interface comparison (Gym / simulator / replay / workbench contract / playground / microscope adapter): exposes, counts, who can leak.
- **Fig S1** (supplement, to capture): playground screenshot, black "what the search sees" panel beside the green "truth" panel, one search mid-run. [TBD: screenshot from `python playground/serve.py`.]

---

## 4. Dataset review and cheating / data-leakage methods

### Paragraph plan

**P1: Datasets used.**
| Dataset | Content | Role |
|---|---|---|
| SEM-FASTGym V1.0 | 40 volumes × 343 / 729 / 1,331 images, 388², Hitachi SU7000, 7 recording days, labels from an expert at each grid centre | Main benchmark |
| DeepFocus (Zenodo 8416524) | 47 fields (SEM, Zeiss), each with a focused recording, 10 random settings (tin on carbon: 40) and focus sweeps of ±0.5 to ±10 µm; stigmators at only 11 random points per field | Outside check (training fields: 40, test: neural tissue 5 + tin on carbon 2) |
| MoS2 STEM series | 343 HAADF 512², 1 nm/px, 7×7×7 grid on focus × two stigmators, one specimen, one session | Outside check |

**P2: Shortcuts hidden in FASTGym (found by us and by the collaborator's audit).** The best setting is always the lattice centre; samples 14 to 40 were recorded starting at the best setting and moving outward, so anything that drifts with time (brightness, contrast) records distance from the answer, while samples 1 to 13 were recorded in raster order; same-day volumes look alike, so the official 5 folds let a model recognise the session; the simulator returns blurred copies of the nearest edge frame for settings up to two steps outside the grid, which a learned model can detect perfectly (AUC 1.0) and use as "the optimum is the other way" (84% of starts have at least one such probe); acquisition context (DAC step, magnification) identifies the session and reveals the grid size; frames are deterministic (re-imaging returns the identical image, hiding noise); a start-distance assumption equal to the largest start distance props up the search (loosening it from 4 to 6 cut 4-step starts from about 97% to 29 to 79%); and a score level that is not centred only works by accident.

**P3: What each is worth.** (Fig 6)
| Shortcut | Measured value | Source |
|---|---|---|
| Simulated off-grid frames in the jump model's training | −18.2 points when removed (CI −24.8 to −12.3), old recipe; a jump seeing only *which* probes were synthetic lands within one step 51.6% | collaborator ledger row 9 |
| Raw vs brightness-divided sharpness | Ours Known 79.5 vs 71.7 (−7.8, range −2.3 to +18.6); collaborator's finish 92.0 vs 80.5; by group: samples 14-40 82.8 vs 63.1, samples 1-13 72.6 vs 89.6 | our update; ledger row 14 |
| Same-day volumes in training | +5.4 (old recipe); +2.2 (new) | ledger row 4 |
| Brightness / context features as inputs | +2.5 / +1.0 | ledger rows 2-3 |
| Recording order learned by the ranker | about 8 points of pair accuracy across shells | ledger row 5 |
| Permutation importance | misleading: shuffling two border-detector features drops within-1 from 90% to 20%, a retrained model without them keeps 89.4% | our feature audit |

**P4: Our protocol, in response.** Recorded images only (simulated frames set to missing); no start on a grid edge and no method told where the edge is; whole recording days held out for anything trained (Known), nothing learned for New; flat prior on start distance; every run twice (brightness left in / divided out), with the divided-out column treated as the fair one; rules written *before* the head-to-head (`outputs/h2h/RULES.md`); settings chosen on 10 design samples (or on DeepFocus training fields) and test samples scored once per method; negative results kept.

**P5: Recommended collection protocol (the "randomized grid" idea).** Future datasets should: *record the grid in randomised order* (not raster, not outward from the best), with a repeated reference image at a fixed setting every N frames so drift can be measured and removed; place the optimum at a *random* position inside a grid of randomised size, never the centre; record *two or more repeats* of a subset to expose noise; keep timestamps and brightness as separate metadata that is withheld from methods; hold out whole specimens or days as test; add several independent expert labels per volume to measure label noise (vol_14, 16, 17 disagree with their own sharpest frame); publish no synthetic margin, or flag synthetic frames in the files. [TBD: confirm with the user that this is what "randomized (collect the grid)" meant.]

### Components
- Quirks ledger summary (14 rows) as an appendix table; mark which our audit confirmed independently.
- How leaks interact: brightness drift + outward recording; margin frames + lattice centre.
- Three volumes where label and images disagree (vol_14 twin peak, vol_16, vol_17): sharpness ranks the labelled best 184th and 466th of 729.
- What a real microscope would see instead: fresh noise, drift in both directions, charging.
- Brightness-offset fragility: random contrast is harmless but a random per-image *offset* drops our trained-search winner from 83% to 29%; the winner needs the black level held fixed.
- Honest note on circularity: the same recordings were used to find shortcuts and to tune methods.

### Figures and tables
- **Fig 6** `fig6_data_leakage.png` (real): (a) success on samples 1-13 vs 14-40, raw vs divided out, ours and RL; (b) value of each shortcut.
- **Fig 8** `fig8_per_sample_heatmap.png` (real): per-sample success of eight methods; the two recording groups and the hard samples (14, 16, 17, 21) outlined.
- **Table 3**: dataset summary. **Table 4**: shortcut ledger.

---

## 5. Review of models and results

### Paragraph plan

**P1: What was compared.** Sixteen controllers from the benchmark (stop at start, random sampling, coordinate sweep, hill climbing, quadratic line search, Nelder-Mead, FFT-sector rule, GP exploit, BEACON, MAPFoSt, DeepFocus-style CNN [optional], imitation with DAgger ± augmentation, PPO agent in three seeds), the collaborator's probe-jump-ring family (v3_clean, v4), our searches (Known / New, calibrated, model-search winner), Kyle's training-free depth-from-defocus estimator (experimental, not yet scored under our rules) and the LLM variants of §3. All on the same fixed starts where possible.

**P1b: The budget is what the classical methods lack (Fig 12).** In the benchmark's own runs, halving the budget from 50 to 25 steps takes quadratic line search from 78.7% to 12.8%, hill climbing from 70.9% to 9.6%, coordinate sweep from 37.4% to 14.4% and Nelder-Mead from 37.2% to 8.3%. The classical methods are not wrong, they are slow: they reach the answer only when allowed twice the images. The reason is plain in the logs: at 25 steps, 77% of hill-climbing runs, 80% of quadratic-line-search runs and 61% of Nelder-Mead runs simply run out of budget before they stop. The RL agent degrades least among the step-by-step methods (78.6 → 65.7%, 3 seeds), with 25% of its runs truncated. Imitation barely changes (49.2 → 44.1%) because it stops early either way, and MAPFoSt and GP exploit are unchanged (6.9%, 15.5%) because they never use the budget. Our search stays at 77 to 90% while stopping after about 15 images. (Source: `outputs/baselines/comparison/` and `comparison_b25/plot_summary.json`, mean over the 40 samples with every grid point as a start: benchmark rules, edge starts and simulated off-grid frames included, so they never share a table with the fair-rules numbers.)

**P2: Results at the 25-image limit (Fig 5).** The classical controllers fail when images are scarce: hill climbing 37.2 ± 18.7%, quadratic line search 45.1 ± 20.8%, Nelder-Mead 20.9 ± 14.6%, BEACON 28.3 ± 23.2%, MAPFoSt 6.8 ± 16.8% (two images cannot fix three coupled knobs), random sampling 8.3 ± 6.7%, stop-at-start 0.0%. The published RL agent reaches 65.7% at 25 images and 78.6% at 50 (three seeds; the 50-start table: 75.0 ± 26.5% at 25), retrained on recorded images only it drops to 69.8 ± 22.9% (raw) and 56.4 ± 28.5% (corrected). Imitation (DAgger) is fast (10.7 images) but 47 to 56%. The collaborator's controllers lead the table with 88.6 to 90.6% in 16 images, but they train on simulated off-grid frames; retrained without them v4 gives 74.7 ± 33.8% (30 test samples).

**P3: Fair head-to-head (Fig 3).** On the 30 untouched samples and 1,794 non-edge starts our calibrated search scores 89.5 ± 26.5% (in) and 76.9 ± 40.8% (out) in 15.0 and 15.1 images; v4 retrained on recorded images scores 74.7 ± 33.8% in 17.1; RL recorded-only 71.7 ± 25.5% in 18.2. The success difference to v4 is a tie when brightness is divided out (+2.2, −10.8 to +13.9) but the image saving is proven (−1.94, −2.53 to −1.25). Where all six of v4's probes happen to be recorded (427 of the starts), v4 does lead our divided-out score (+8.9, 0.0 to 20.0), which is the best proxy we have for a real microscope: **a trained model with real probes can beat an untrained search on accuracy; we win on images, training cost and transfer.**

**P4: Versus random (the control the paper must show loudly).** Four random references on every dataset: (1) stop at start (0.0%); (2) the benchmark's random sampling (8.3 ± 6.7% at 25 images, 29.0 ± 8.9% at 50, which uses all 50); (3) *matched-image random pick*: draw as many settings as our search used and keep the sharpest, bounded by k/N: 2.8% at 15 images on the FASTGym test samples, 4.8% on MoS2 (16.5 images), about 20% on DeepFocus at its 25-image limit (≈115 images per field); (4) random start with our full pipeline but randomised probe positions [TBD, R1]; (5) the workbench's *matched-cost random probe*: replace each method's dedicated probe with a random setting at the same image cost, which tells whether the probe placement or just the extra image is doing the work [TBD, R10]. Our search is 5 to 30 times above random everywhere and the margin does not shrink with image budget.

| Dataset | Images used by ours | Random at the same images | Ours (in / out) | Ratio |
|---|---|---|---|---|
| FASTGym, 30 test samples | 15.0 / 15.1 | ≤ 2.8% (k/N bound) | 89.5 / 76.9% | ≈ 27-32× |
| FASTGym, benchmark random sampling | 25 (all) | 8.3 ± 6.7% (1.8% at 25 steps from every grid start, Fig 12) | (at 15 images) 89.5 / 76.9% | ≈ 9-11× with 10 fewer images |
| DeepFocus, 7 test fields | 12.3 / 13.0 | ≈ 20% [VERIFY] | 79.7 / 67.2% | ≈ 3-4× |
| MoS2 STEM | 16.5 | ≤ 4.8% (k/N bound) | 93.6 / 92.8% | ≈ 19× |

**P5: Where everyone fails.** Samples 14, 16, 17, 21 (and 24, 37 with brightness divided out) are at or near 0% for most methods; in 65% of our divided-out misses the score rated a setting above the expert's answer sharper, which points at the sharpness score or the label rather than the search.

### Components
- Full leaderboard as a supplementary table with images, SDs and rules flags (uses simulated frames? same-day training? brightness?).
- Per-group split (1-13 vs 14-40) in every table.
- Model-search winner (trained signals map for 4 images, then climb): 83.0 ± 33.4% in 15.1 (out), 86.3 ± 28.1% in 15.0 (in) on all 40 samples (25 chosen on; the gain over the older search on the 15 scoring samples is not proven, the image saving is).
- Why we report both columns, and what "between the two columns" means.
- Paired differences with bootstrap ranges in an appendix, plus "better on k of n samples".
- Success versus image budget curve (needs stored traces, R3).

### Figures and tables
- **Fig 3** `fig3_accuracy_vs_images.png` (real): accuracy against images used, with random at the bottom and the 20-image zone shaded.
- **Fig 4** `fig4_random_and_other_data.png` (real + bound): random vs methods on three datasets; v4's sensitivity to the MoS2 window.
- **Fig 5** `fig5_leaderboard.png` (real, older start set with 10% edge starts): every controller at the 25-image limit.
- **Fig 9** `fig9_success_vs_budget_PLACEHOLDER.png` (placeholder): success against image cap, dots are measured RL and random points.
- **Fig 12** `fig12_budget_halving.png` (real, benchmark rules): each benchmark controller at 50 and 25 steps, with our ≈15-image range as a shaded band.
- **Table 5b**: ours against random on every dataset (above).
- **Table 5**: headline fair-rules table (the claims ledger above, with SDs and ranges).

---

## 6. How the top models work

### Paragraph plan

**P1: Our probe-and-Bayes search (no training).** Start image plus two focus probes at ±2 steps. Every image gets a score, the log of the weakest-direction gradient energy (`lmin2`, the RL agent's own sharpness signal, which in our checks ranks the expert setting first on 39 of 40 samples when raw). A Gaussian-process / particle belief over the 3-knob landscape gives the probability that each recorded setting is the sharpest. The next image is the setting within one step of the best so far that is most likely to be sharper; the search stops when no candidate has more than 5% chance of being sharper (a half-step version for the divided-out score), or at 25 images, and returns to the best. The only learned or tuned parts are the stop threshold and the step size (calibrated on DeepFocus training fields), a broad prior over peak shapes (New) or maps from other-day samples (Known), and a preference for near settings that is halved per extra step (§9).

**P2: Collaborator's v4.** Image the start and six probes (±2 on each knob). A gradient-boosted-trees *jump model*, trained on feature differences between probe images and the start (137 spectrum features, no brightness level), predicts the optimum and the controller jumps there; then a *ring* images the six neighbours and moves only when a neighbour is sharper *and* an order-blind learned ranker agrees, with a walk limit of 3 steps; v3_clean's optional *stencil* adds a second opinion. It gets 87.5% in 16.5 images on the official folds, 85.6% with each recording day held out, 78.1% on the scoring days (their pre-registered split); its jump depends on seeing probes past the grid edge.

**P3: PPO agent (FASTGym baseline).** A 47-dimensional observation (directional sharpness, polar FFT, history) into a 64-64-32 MLP trained with PPO on simulated environments, 13 discrete actions, fold-trained in three seeds, and an ONNX deployment bundle for a microscope adapter. It improves a lot with more steps (65.7% at 25, 78.6% at 50), so it is the strongest *step-by-step* baseline but the slowest per success.

**P4: Model-search winner.** For four images a map search trained on three brightness-free signals narrows the optimum; then an untrained slope-following climb on `lmin1.5` and `hmin2` finishes. 83.0 to 86.3% in about 15 images, but it fails under random brightness offsets (29%).

**P4b: Depth from defocus (Kyle, experimental, no training).** Two frames of the same field differ, in their power spectra, by a Gaussian blur whose covariance is the *difference* of the two beam shapes. The log ratio of noise-subtracted spectra is therefore a quadratic form in spatial frequency; a weighted least-squares fit over polar (radius × angle) bins gives the change in blur covariance and a gain. The isotropic part, from three frames at one stigmator setting, gives the focus error *with its sign* (no ± ambiguity, which defeats single-image sharpness); the anisotropic part gives the astigmatism vector, mapped to stigmator settings by a 2×2 instrument matrix. Image shifts do not matter (power spectra), and brightness or contrast drift only changes the gain, so the recording-order brightness leak (§4) cannot reach the blur estimate. Status: runs in the playground; it currently knows where the recorded settings end (against our rules) and has no score under the fair protocol (R9). It is the method closest in spirit to MAPFoSt, but fitted over many frequency bins instead of two images.

**P5: What the winners share.** All the good methods *spend two or three images on information first, then commit*: probes plus a belief or jump, then a short local confirmation. The losers either move greedily from the start image (hill climbing, 37%) or try to infer everything from two images (MAPFoSt, 7%).

### Components
- Pseudocode box for our search (belief update, selection rule, stopping rule).
- Which signals: `lmin2`, normalised variance (the collaborator's feature 133 is far worse inside our search: −33 to −40 points), tenengrad, SIFT keypoint counts (weaker: Spearman 0.36 to 0.46 against 0.75 for `lmin2`).
- Why a formula jump helps DeepFocus training fields (+7.8 to +15.5) but nothing proven on FASTGym.
- Failure anatomy: v4 stops after landing off by one; ours stops early (86% of misses with brightness in).
- Probe pattern findings from the collaborator: five probes (+2 focus, ±2 stigmators) are within 0.2 points of six and 0.7 images cheaper once the stencil is in place; ±3 probes land better but leave the grid for 40 to 54% of starts.

### Figures and tables
- **Fig 2** `fig2_methods.png` (real schematic): the three flows side by side with their training needs. [TBD: add a fourth column for depth from defocus once R9 is scored.]
- **Fig 2b** (optional): DfD fit on one frame pair, the measured log spectrum ratio by angle and radius with the fitted quadratic form; shows why the sign of the focus error comes for free.
- **Box 1**: pseudocode. **Table 6**: ingredients of each method (inputs, probes, model, stop rule).

---

## 7. Speed, cost, training and tuning

### Paragraph plan

**P1: Images are the cost.** Mean images to stop: ours 15.0 ± 2.1 (in) and 15.1 ± 2.6 (out); v4 retrained 17.1 ± 1.1; RL recorded-only 18.2 ± 2.7; RL as published 19.4 to 19.6 at the 25-image cap and about 22 to 23 at 50; most classical controllers use 18 to 25 of the 25. That is 12% fewer than v4 and 18% fewer than RL, and 40% below the 25-image budget; stopping at 50% certainty instead of 80% saves another two images at no loss. Under 20 images we reach 89.5 / 76.9%; the RL agent needs 50 steps to approach its best (78.6%), and the classical controllers lose most of their success when held to 25 (Fig 12).

**P2: What has to be trained or tuned.**
| Method | Training | Tuned or fixed by hand | Cost to set up |
|---|---|---|---|
| Ours (New) | none | stop threshold, step size, near-setting preference, peak-shape prior (fixed beforehand) | minutes on a laptop; replaying 1,794 starts is minutes |
| Ours (Known) | score maps from other-day samples (no model fitting) | same | seconds to build |
| Model-search winner | map search on 3 signals, other days held out | climb score fixed | [TBD] |
| v4 (and v3_clean) | boosted-tree jump, ranker, direction model, 32 to 40 volumes | probe size, walk limit, ranker threshold | one tree fit ≈ 115 s per split on this laptop, the full 5-fold replay ≈ 12 min; learning curve 68% (2 volumes) → 80% (8) → 85% (32) |
| RL PPO agent | 5 folds × 3 seeds, simulated environment | reward, observation, step cap | [TBD: wall-clock; CPU training, GPU optional] |
| Imitation (DAgger) | expert demonstrations + aggregation | | [TBD] |
| Depth from defocus (Kyle) | none | blur gain k and best focus z0 fitted per field from three frames; 2×2 stigmator matrix M is an instrument constant (fitted once per instrument and magnification) | numpy only; [TBD: per-decision time] |
| Claude | none | prompt, effort, stop threshold | ≈ $0.009 per search for a Sonnet check; seconds of latency per call |

**P3: Transfer cost.** The collaborator's DeepFocus paper reports that moving instruments required re-adapting layers with 100 samples at ten locations [CITE]; our search changed only two numbers between FASTGym and DeepFocus (stop threshold and step), chosen on DeepFocus training fields, and used the same settings unchanged on MoS2. v4 trained on all 40 FASTGym samples gets 38% on MoS2 (31% averaged over five windows).

**P4: Decision latency.** [TBD: p50/p95 CPU time per decision for each method; the search's belief update is a small matrix operation. Needed before any real-time claim.]

### Components
- Robustness of speed claim to the stop rule (stop at 5% vs 10% vs 50%): later stopping buys 1 to 2 points for about 0.8 more images.
- Hardware time per image on the instrument (dwell, settle, stage move) [TBD from SU7000 metadata]; convert images to seconds.
- Sample-efficiency angle for the paper's title: "accuracy under 20 images".
- Compute footprint: laptop i7-1065G7, GTX 1650 only used for the CNN baseline.
- What a lab would need to deploy each (software, labelled data, expert time).

### Figures and tables
- **Fig 10** `fig10_training_needed_PLACEHOLDER.png` (placeholder, mixed rules): learning curve of v3_clean vs the no-training search.
- **Table 7**: training and tuning requirements (above), with wall-clock filled in.

---

## 8. Testing the method on other data

### Paragraph plan

**P1: DeepFocus (outside SEM instrument and specimens).** 47 fields of view, 530 starts, picking among about 111 to 121 recorded images with a 25-image limit. Our search, planned settings, nothing tuned: 79.7 ± 28.3% in 12.3 images (raw), 67.2 ± 35.6% in 13.0 (divided out); random picking 20%. Calibrating the step and stop on the 40 training fields and applying them once to the 7 test fields gave 100% / 97.1% in 14.2 / 14.0 images (planned: 96.8 / 89.6%), small sample. A blur-formula jump after six images helped on training fields (+7.8 to +15.5 points) and, on 388-pixel windows with brightness divided out, on test windows (+7.5 to +11.8), but nothing is proven on the test fields. Brightness cannot leak here: acquisition order is unrelated to distance from the answer.

**P2: MoS2 STEM (different modality).** One series (343 HAADF images), 125 non-edge starts, settings fixed before the data arrived: 93.6% (in) / 92.8% (out) in 16.5 images; all 343 starts 97.1% / 94.8% in 19.6 / 19.5. v4 trained on FASTGym: 38.4% (125 starts), 28.9% (343), and the answer depends on the crop (0% in two windows, 80% in the window the v4 team selected after seeing the label). Our score ranks the labelled best 1st to 7th in every window.

**P3: Reading.** An untrained method with a physics-motivated score carries across instruments and modalities; a model trained on one instrument's recordings does not. The picture of v4 shows why trained models need recalibration on new instruments (DeepFocus paper says the same).

### Components
- A small table of what changes between datasets (image size, grid, step, noise, modality, brightness behaviour).
- Honest caveats: DeepFocus "right" is easier (≈110 images spread over a large space, so ending near focus is usually the focused image); MoS2 is one specimen so ranges resample starts; the MoS2 stop-threshold diagnosis was done on MoS2 (5% stop alone 97.6%, half step alone 75.2%).
- The collaborator's STEM finish alone: 72 to 88% from a crop chosen on the answer; our fixed-rule crop is the full frame.
- DeepFocus windows analysis needs averaging per original field before bootstrapping.
- Future outside checks: Virtual SEM from the hackathon board, EDMORE digital twin, rough surfaces.

### Figures and tables
- **Fig 4a/b** (shared with §5): methods across datasets; v4's window sensitivity.
- **Table 8**: DeepFocus and MoS2 results with SDs, ranges and what was tuned.

---

## 9. Limitations

### Paragraph plan

**P1: Replay, not a microscope.** Every result is a replay over recorded frames: re-imaging returns the identical image (no noise), drift and charging are absent, a setting that was not recorded cannot be tried, and the best setting is an expert label rather than a physically verified optimum. The collaborator's controller loses 7 to 15 points to realistic image noise (2 to 5%); we have not tested ours.

**P2: Dependence on small design choices.** Our headline depends on a preference for near settings (value halved per step from an imaged setting), added after looking at 30 searches: without it Known drops from 80.4% to 54.9% and New from 68.2% to 14.6%. It mostly compensates for small, centred grids; it must be described wherever the score is quoted. The calibrated stop threshold is the main lever on MoS2.

**P3: Brightness.** Dividing by mean brightness squared over-corrects (real black levels are around 50 grey levels), loses 7.8 points on average and fails on samples where the label and sharpest frame disagree; a random brightness offset breaks the model-search winner. No brightness-invariant score we tried holds up (variance, ring power, noise power).

**P4: Statistics.** Few independent units (40 samples, 7 days; 7 DeepFocus test fields; one MoS2 series). The 30 FASTGym test samples were scored many times over two days, so they are no longer untouched. SD between samples is large (26 to 41 points) because outcomes are close to all-or-nothing per sample.

**P4b: What "unfamiliar" means here.** The challenge asks about unfamiliar specimens *and* magnifications. Our held-out unit is the recording day; specimen identity is not verified and magnification is not varied independently of specimen, so we cannot separate the two. DeepFocus and MoS2 are the only true new-instrument tests.

**P5: Things we did not do.** No electron-dose measurement; no timing on hardware; no comparison with a vendor autofocus; one instrument for FASTGym; no continuous-tracking test; the Claude driver runs were never cleanly completed; RL retrained on recorded-only images is weaker than the published agent, so beating the retrained one is not enough.

### Components
- Failure samples (14, 16, 17, 21, 24, 37) and what would fix them (label review, better score, jump retraining).
- Edge cases: start distance 5 (vol_14, 15), twin peaks, low-texture fields.
- Dependence on the grid being a regular lattice of recorded values.
- Ethical / reproducibility notes: data CC BY 4.0, code MIT, seeds, hashes.

---

## 10. Next steps

### Paragraph plan

**P1: Put it on a microscope, with continuous operation.** Replace the replay by the microscope adapter (set focus and stigmator, wait, grab, return the image), start at the instrument's autofocus result or a random offset, and measure what the replay hides: noise from a fresh frame each time, settling after each move, drift, charging, and cost in seconds and dose. Then move from *one-shot* autofocus to *continuous* tracking: run the controller between tiles or at set intervals, warm-start the belief from the last solution, and spend a probe image only when the uncertainty has grown (the same stop rule, inverted). Safeguards: parameter limits, a dose budget, and hand-off to a human when the belief stays diffuse.

**P2: Close the evaluation gaps.** Run R1 to R6 below; add noise and drift to the replay (simulate noise from measured frames); retest on a new recording with *randomised* grid order and a reference frame (§4); add expert-label repeats; and evaluate on the Virtual SEM and a digital twin before touching hardware.

**P3: Improve the method.** A brightness-robust score (or a measured black level); fixing the failing volumes by reviewing the labels; fold in a trained pair ranker where all probes are real; a calibrated "ask for help" output; and uncertainty-aware stopping to trade accuracy for dose.

**P4: One harness for the team.** Move every method into the workbench's shared evaluator (one contract, one module per method, frozen starts and seeds, regression tests that stopping at the optimum succeeds and one step away fails), so that the next round of comparisons cannot drift apart in their counting rules the way this round's did (moves vs images, per start vs per sample, return image charged or not). Physics-based estimates such as depth from defocus also give the continuous-tracking mode its cheapest signal: one extra frame tells the sign and size of the drift, so a tracking loop may need only one or two images per check.

### Components
- Workbench optional experiment: single-frame controller vs dedicated probe vs reusing the previous frame, at matched cost (R10); directly relevant to continuous tracking, where the previous frame is free.
- Open run list (also in Appendix B).
- Instrument-specific calibration: step sizes in DAC units per magnification; an autoconfiguration step using a few probe images (DeepFocus-style calibration with 100 samples is too many).
- Integration into larger workflows: defect search, tiling, in-situ; call the routine after navigation or magnification change and before analysis; return image, confidence, image count, failure flag.
- Open data: publish our non-edge starts, per-search traces and scoring scripts; invite other teams to submit under the same rules.
- Vendor engagement: ask for a documented API for focus/stigmator and for the vendor routine to be scored on the benchmark.

### Figures and tables
- **Fig 11** `fig11_closed_loop_PLACEHOLDER.png` (schematic placeholder): instrument ↔ controller ↔ safeguards, and the quantities to measure.

---

## 11. Conclusion (3 sentences, to write last)
A calibrated Bayesian search finds the expert setting in about 15 images with no training, matches a trained jump model on fair rules while using about two fewer images, is many times better than random, and transfers to other data; the benchmark's shortcuts, not the search, were the biggest source of inflated scores; the next step is to test it on a live instrument with noise and continuous operation.

---

## Appendix A: figure and table inventory

| ID | File | Data | Status |
|---|---|---|---|
| Fig 1 | `fig1_problem.png` | real frames, landscape, profiles (vol_05, vol_14) | real |
| Fig 2 | `fig2_methods.png` | schematic | real |
| Fig 3 | `fig3_accuracy_vs_images.png` | `outputs/h2h/results.txt`; random is a bound | real |
| Fig 4 | `fig4_random_and_other_data.png` | FASTGym, DeepFocus, MoS2 results | real, DeepFocus random from notes |
| Fig 5 | `fig5_leaderboard.png` | `outputs/starts50/baseline_table.md` (older start set) | real, to rerun on 1,794 starts |
| Fig 6 | `fig6_data_leakage.png` | `outputs/update_2026-12-16.md` §2.1, collaborator `CHEATS.md` | real (mixed recipes) |
| Fig 7 | `fig7_api_comparison.png` | `outputs/claude_agents/` | real, one bar TBD |
| Fig 8 | `fig8_per_sample_heatmap.png` | `outputs/starts50/per_sample_scores.csv` | real |
| Fig 9 | `fig9_success_vs_budget_PLACEHOLDER.png` | illustrative curves, measured dots | **placeholder** |
| Fig 10 | `fig10_training_needed_PLACEHOLDER.png` | mixed-rule anchors | **placeholder** |
| Fig 11 | `fig11_closed_loop_PLACEHOLDER.png` | schematic | **placeholder** |
| Fig 12 | `fig12_budget_halving.png` | `outputs/baselines/comparison{,_b25}/plot_summary.json` (benchmark rules, all grid starts) | real |
| Fig S1 | playground screenshot | `sem-afas-workbench/playground` | to capture |

Regenerate with `.venv\Scripts\python.exe -I paper\make_figures.py` (vector PDFs are written next to the PNGs; sizes are single column 3.4 in and double column 7 in).

## Appendix B: runs still needed (ranked)

| ID | Run | Why |
|---|---|---|
| R1 | Matched random baselines under the fair rules: random pick of k settings; random probes + our belief + stop rule; same 1,794 starts, three seeds | Replace the k/N bound and the benchmark's random sampling with a proper control |
| R2 | Search alone on the same 120 tuning starts as the Haiku/Sonnet/Opus stop-check runs | Fill the TBD bar in Fig 7b |
| R3 | Success versus image cap (3 to 50) for ours, v4, RL from stored traces | Replace Fig 9 placeholder |
| R4 | One leaderboard on the 1,794 non-edge starts for every method, with ours calibrated | Replace Fig 5 (older start set with 10% edge starts) |
| R5 | Noise robustness: add 2 / 5% noise to frames; ours and v4 | Biggest open risk for hardware |
| R6 | Wall-clock training and decision latency for each method | §7 table |
| R7 | Clean Claude-as-driver run | Resolve the inconsistent logs |
| R8 | Learning curve for v4 under the fair rules and an untrained line on the same starts | Replace Fig 10 |
| R9 | Depth from defocus under the fair rules (no grid-edge knowledge, recorded images only, 1,794 starts), in and out columns | Kyle's method has no comparable score yet; it is brightness-proof by construction, so it is our best candidate for the "out" column |
| R10 | Workbench matched-cost random probe, and single frame vs dedicated probe vs previous frame | Shows whether probe placement matters; feeds continuous tracking |

## Appendix C: numbers to verify before they go in the text
- The driver results (Opus 85 / Sonnet 78 / Haiku 78 vs 18 to 40% interrupted runs).
- Opus alias (which model version produced the "Opus" bars).
- "Random ≈ 20% on DeepFocus": taken from notes; recompute as 25 / number of recorded images per field.
- The 75.0 ± 26.5% (RL as published, 25 images, 50-start table with 10% edge starts) vs 71.7 ± 25.5% (30 test samples, non-edge, recorded-only retrain): different start sets, do not mix in one table.
- Whether the model-search winner (all 40 samples) can be rescored on the 30 test samples only.
- Spend totals across logs.
- Whether the collaborator's authorship and affiliations are agreed for the byline. Contributors seen in the workbench history: Kohen (koandgo), jclmb7 (branches `jmgerac/*`, v4), Kyle (depth from defocus, playground branch `kyle/autofocus-playground`; commit author 12buntu). Confirm names and that 12buntu is Kyle.
- Fig 12 vs Fig 5 for the same controller at 25 (hill climbing 9.6% vs 37.2 ± 18.7%): Fig 12 uses every grid point as a start (many far from the answer), Fig 5 the 50-start table. Both are real; state the start set in each caption and check the budget unit (steps vs images) in `outputs/baselines/comparison*/`.

## Appendix D: sources inside the project
- Fair-rules results and rules: `outputs/h2h/RULES.md`, `outputs/h2h/results.txt`, `outputs/combined/*.txt`, `local/overnight_report.md`.
- Leak audit and ledger: `outputs/update_2026-12-16.md`, `local/sem-afas-review/night/CHEATS.md`, `QUIRKS.md`, `SYNTHESIS.md`, `local/collab_review_2026-12-17.md`.
- Models: `baselines/landscape_bo.py`, `local/ms_*.py`, `local/probe_jump*.py`, `outputs/model_search/RESULTS.md`.
- Other data: `outputs/mos2/`, `outputs/deepfocus_probe/`, `outputs/deepfocus_jump/`.
- Claude: `outputs/claude_agents/` (formats, runs, spend), `local/claude_review_report*.md`.
- Team workbench (`../sem-afas-workbench`): challenge text and plan (`README.md`, `docs/development.md`), evaluation rules (`AGENTS.md`), playground and method wrappers (`playground/`), depth from defocus (`playground/kyle_dfd/dfd.py`, `bench.py`), a copy of the benchmark scores at two budgets (`tests/molab_scores.json`, `tests/summary.csv`; originals in our `outputs/baselines/comparison*/`).
- Literature (from the project plan): Nicolls et al. 1997; Binding et al. 2013 (MAPFoSt); Schubert et al. 2024 (DeepFocus); BEACON 2025; Pertuz et al. 2013; SEM-FASTGym dataset DOI 10.5281/zenodo.25042491.
