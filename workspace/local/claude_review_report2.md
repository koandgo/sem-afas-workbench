# Review of the overnight report (17 Dec 2026)

**Verdict:** Every table cell matches the score files. The report is mostly fair and already flags the FASTGym test reuse and the small DeepFocus test set. Some summary ranges are wrong or leave out cases, one in-sample claim is wrong, and the DeepFocus test-window headline is stated more firmly than 7 fields allow.

## 1. Numbers that don't match the files

| Report says | Files say | Fix |
|---|---|---|
| "The jump lands exactly on the answer only 7 to 11% of the time" | Middle jump 4.7% / 4.3%, most likely 6.9% / 7.1%, info-seeking 9.2% / 11.3% | "4 to 11%" |
| On the 7 original DeepFocus test fields "the jump adds 0 to +5 points" | Info-seeking jump, left in: −0.4 (−1.1 to +0.0) | "−0.4 to +5.0 points" |
| Training fields: jump "adds +7.8 to +15.5 points" | Most-likely jump: 81.0 − 76.8 = +4.2 left in, 69.0 − 63.2 = +5.8 divided out | "+4.2 to +15.5, depending on jump type" |
| FASTGym jump "costs about a quarter of an image more" | True only for most-likely (+0.24). Middle +0.41 / +0.47, info-seeking +0.64 / +0.68 | "a quarter to two-thirds of an image more" |
| "A gain shows only with brightness divided out" (test windows) | Left in: most likely +1.4 (+0.4 to +2.5), middle +0.9 (+0.4 to +1.3); both clear zero | "Large gains (+7.5 to +11.8) only with brightness divided out; with it left in, gains of about 1 point" |
| Design samples, left in: "none of the jump versions beat Bayesian only" | Middle jump 97.8% vs Bayesian 97.6% | "none clearly beat" |
| RL ranges +9.3 to +25.6 and −7.2 to +12.9 | Same as `info_scores.txt`, but `fastgym_robust.txt` gives +9.2 to +25.5 and −7.1 to +13.0 | Bootstrap noise; say which file is quoted |

**Image counting:** the report says FASTGym scores "use the earlier counting." The files print "recounted: … change by one image" above those very scores, so I can't tell which counting they use. The 69 to 138 figures are out of 7,176 or 8,970 searches pooled over all methods.

**Not in any file, so unverified:** 380 windowed fields and 4,520 starts; 8 starts sitting on the answer; RL about 73% under the original rules; the stop rule being written into the code before results came in; the spend.

## 2. Claims that go beyond the evidence

1. **"The jump's gain over Bayesian only isn't [in-sample]."** The jump recipe and the calibrated settings were both developed on these 40 training fields.
   - Suggested: "Also in-sample: the jump was designed, and calibration chosen, on these fields."
   - The bottom-line heading "the jump helps on the training fields" should say "on the development data."

2. **DeepFocus test-window headline (+7.5 to +11.8, "clear of zero").**
   - It rests on 7 fields, and the windows within a field aren't independent.
   - It is the best of 12 test comparisons (4 cells × 3 methods). Only this cell shows a large gain.
   - The DeepFocus test fields aren't untouched either: the earlier step check and the all-47-field runs included them.
   - Suggested: "On windows of the 7 test fields, with brightness divided out, the jump scored +7.5 to +11.8. That is suggestive given 7 fields and several comparisons, and needs fresh data to confirm."

3. **FASTGym "stopping later adds 1 to 2 points."**
   - Divided out, the gain is +2.2 (−0.1 to +5.6), which is not proven.
   - The divided-out pick also halved the step, and on the design samples it beat full step by only 0.2 points (86.4 vs 86.2).
   - Suggested: "With brightness left in, +1.3 (+0.3 to +2.6) for 0.86 more images. Divided out, +2.2, not proven, using a step size picked by a 0.2-point margin."

4. **"Calibrating the step helped … +7.5 and +6.4."** These figures are for Bayesian only.
   - Info-seeking then jump, original fields divided out: +1.1 (−3.2 to +6.4).
   - Left-in ranges start at +0.0.
   - Suggested: add "for Bayesian only; smaller and unproven for info-seeking."

5. **"Always with fewer images"** (calibrated, training fields): the middle jump, divided out, is −0.30 (−0.66 to +0.06), a range that includes zero. Suggested: "fewer images on average."

6. **Training windows, left in, "+1 to +4"**: the middle jump's +1.1 has a range of −0.3 to +2.7. Suggested: "+1 to +4, the middle-jump gain not proven."

7. **Misses analysis.**
   - "Sample 35 is at 0% because one recorded setting scores sharper" states a cause the files don't show. Suggested: "probably because."
   - "Concentrated in samples 16 and 17": the files give no per-sample miss counts, and samples 24 and 37 are also at 0% right. Suggested: "Samples 16 and 17 have the most such settings (65 and 120)."

8. **"+1.2 (+0.0 to +3.0) on all 40 samples"**: this includes the 10 design samples. On the 30 test samples alone it is +1.3 (−0.1 to +3.5). Suggest quoting the test figure alongside.