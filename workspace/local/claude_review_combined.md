# Review: combined.py / combined_score.py and supporting files

## Bottom line

I found **no defect that clearly makes a reported score wrong or unfair** in the combined search or its scoring.

There is one cross-method inconsistency in image counting (finding 1). There are also three silent assumptions that would be serious if false (findings 2–4), each checkable with a one-line assert. Everything else I traced looks correct; see the list at the end.

---

## Findings

### 1. Going back after a refused image is counted differently from the earlier search and RL

**Where.** `combined.py`, `Play.image`. It runs `s.last = x` *before* checking whether `x` was recorded. `probe_jump.Search.look` and `probe_jump_bayes.finish` only set `last` on a recorded image.

**Effect.** In combined, if the last image taken was refused, `finish` adds +1 for going back to the best image. The older code does not.

**Concrete input.** A FASTGym search whose last Bayesian step hits an unrecorded neighbour of the best setting:
- combined reports `s.n + 1`;
- `probe_jump_bayes.finish` reports `n` for the same trail.

**Impact.**
- Between the four combined arms: none. All arms use the same `Play`.
- In the "bayes / jump_top minus RL" image differences: combined is penalised by up to 1 image, only on searches that end on a refusal. Expect a few hundredths to about 0.1 image on the means. It biases *against* combined, so it cannot create a spurious win.
- Which convention is "right" is a rule question. Combined's is arguably the stricter reading of "a refused image still costs an image". Pick one and use it for both methods.

### 2. FASTGym start offsets use the focus half-width for all three knobs

**Where.** `combined.py`, `starts()`:
```python
h = max(o[0] for o in e["D"][v][0])
… int(r[k]) - h for k in ("iz","ix","iy")
```
`probe_jump.main` does the same.

**When it breaks.** If a sample's recorded grid has a different half-width in stigmator x or y than in focus, every start's stigmator offset is shifted. Then `right` (`st + b == (0,0,0)`) checks against the wrong centre. Similarly if the CSV indices refer to an extended (simulated) grid rather than the recorded one. `pack` filters with `abs(o) <= z["half"]`, and `half` may be per-axis.

**Concrete input.** Recorded offsets focus −4..4 but stig −3..3. A CSV row with `ix = 3` (the centre) becomes offset −1. The search can then never be scored right in x.

**Impact if it happens.** Catastrophic for that sample, close to 0% right. All arms and the earlier search share the convention, so relative comparisons survive but absolute scores do not.

**Check.**
```python
assert all(max(o[k] for o in look) == -min(o[k] for o in look) == h for k in range(3))
```
for every sample.

### 3. DeepFocus: exactly one focused image per series is assumed

**Where.** `combined.py`, `Play.__init__`:
```python
s.foc = int(np.flatnonzero(e["kind"][u] == 1)[0])
```
`deepfocus_spectra.py` builds the series key from two path components.

**When it breaks.** If two series names collide across the three zips, or a series has two `_focused.png` files:
- the extra one is silently ignored;
- choosing it is scored wrong;
- images from different fields are mixed into one candidate set with different zero points.

**Check.** `(kind == 1)` count per series must be exactly 1, and the number of series must be 47.

### 4. Comparison against RL relies on implicit alignment

**Where.** `combined_score.py`, `rl[ix]`.

**What is assumed.**
- The rows of `finish_scores.json["RL agent, recorded images only"]` are samples 1..40 in order, matching the sorted `keys`.
- The columns are `[% right, images]`.
- RL was run on the same `fixed_starts_inner.csv` starts with the same image accounting (see finding 1).

**If misordered.** The "minus RL" numbers and their intervals are meaningless. The code would not error as long as there are 40 rows.

**Check.** Assert the sample ids stored with the RL scores match `keys`.

---

## Caveats that are not code defects

- **DeepFocus counts as right more readily than FASTGym.**
  - The jump arm snaps to the nearest recorded image. About 110 images spread over a ±8-step cube means roughly 3–4 steps between images.
  - So a formula guess within about 1.5–2 steps of focus lands on the focused image and counts as exact.
  - This follows the stated DeepFocus rule. But DeepFocus "% right" is not comparable to FASTGym "% right", and should not be presented as if it were.
- **Batch-dependent randomness in the formula.**
  - Each search's jump target depends on its batch partners. `update` keeps running extra resample/move stages until *every* search in the batch has reached the final stage.
  - It also depends on the batch seed `1+i`. So `--per` or reordering changes individual targets.
  - This does not favour any arm, since `jump` and `jump_top` share one cloud.

---

## Checked and found correct

**Coordinates and signs**
- FASTGym probes are (±2,0,0) in start-relative steps. Lookups use `st + x`. Right means `st + b == 0`.
- DeepFocus positions are `(def + pert, astx, asty) / U`, relative to the start image (pert 0).
  - The ±5000 pert images are the ±2-step focus probes, with the same sign as FASTGym.
  - The focused image is at absolute 0, so `far` is measured from focus.
- The formula's `th[..., :3]` and `med`/`top` are in the same start-relative frame as `pos`. The DeepFocus target is converted back with `q.zero + target`.
- Global-to-local index mapping (`where`, `s.u`) is consistent between `rows()` and `Play`.
- `focused_after` (kind 2) is correctly excluded; otherwise it would be a second, unscored image at the answer.

**Image counting and the limit**
- The loop guard `n + 2 <= 25` keeps a spare image for going back. The final count `n + (b != last)` is ≤ 25 in every path.
- The prefix (6 images) plus the jump (7) cannot exceed the limit.
- Refusals cost an image, are excluded as candidates, and never enter `seen` or the formula.
- The jump is skipped, as documented, if the target was already imaged or refused.

**Sharing between arms**
- `bayes` is an independent `Play`. It is deterministic, so its images 4–6 equal the prefix unless it stops early, as documented.
- `bayes6`, `jump` and `jump_top` are deep copies of the same 6-image `Play`.
- `jump` and `jump_top` come from the same formula cloud.
- Results stay aligned with `S`: `pool.map` and `np.concatenate(G)` both preserve order.

**No leakage**
- No arm uses grid size, edges, distance to the answer, sample ids, or the focused index.
- The formula sees only spectra of imaged settings.
- The candidate sets are 26 neighbours (FASTGym) and all recorded images (DeepFocus), as documented.

**Sharpness signals**
- Corrected sharpness is `log lmin − 2·log mean`. Raw leaves brightness in.
- The `−log 255` brightness offset and any constant shift are irrelevant both to the GP (y is standardised) and to the formula (the specimen spectrum is integrated out).
- DeepFocus uses the "scaled" framing for both lmin and spectra.

**Evidence and stepping**
- Evidence is padded correctly when images are added one by one.
- Unused slots have V = 1e9, which gives them zero weight.
- `beat` returns a weighted Φ(z) against the best value so far; standardisation and evidence weights are consistent.

**Scoring**
- Scores are the mean over starts within a sample, then mean ± SD (ddof=1) over samples.
- The bootstrap is paired, resamples samples (20000 draws), and takes 2.5/97.5 percentiles per column.
- The 30-sample test mask excludes exactly the 10 design samples. Sample keys are sorted consistently.
- JSON serialisation works for the numpy str/float types used.