# Review of the 17 Dec 2026 overnight report

## 1. Numbers that don't match the score files

All table cells match the files: FASTGym test, DeepFocus originals, windows, the calibration rows shown, and miss counts. So do the quoted differences (+10.8, +15.5, 0.0, +11.8, +17.2, +3.1) and the recount range (69 to 138). The mismatches are in summaries:

| Report says | Files say |
|---|---|
| DeepFocus jump: "about +7 to +12 points … on the training fields, the test fields and their windows" | Divided out, versus Bayesian only: training originals info_jump **+15.5**, jump_top **+5.8** (69.0 − 63.2). Test originals info_jump **+5.0 (+0.0 to +11.4)**, jump_top **+0.8** (90.4 − 89.6). Training windows +7.6 / +7.1. Test windows +10.4 / +11.8. Only the windows fall in "+7 to +12". |
| "slightly fewer images" | Training windows, divided out: jump_top **+0.02 images**. |
| RL, brightness divided out: "not run" (table) | The divided-out section has an RL row (71.7 ± 25.5, identical to left in), and the bottom line quotes "+3.1 (−7.2 to +12.9)" against it. |
| "The design samples showed the same thing, with no gain from either jump" | Design, divided out: jump_top 85.2 vs 84.2 (+1.0); info_jump **+3.4 (−0.5 to +8.9)**. |
| Misses "mostly in samples 13, 14 and 21" | misses.txt doesn't break misses down by sample. It lists samples under 60% right as {13: 56, 14: 6, 21: 45, **35: 0**}. Sample 35 is omitted. |

These claims don't appear in the score files and can't be checked:
- the 4,520 window starts
- "1 to 3 steps away on a dense grid"
- "8 starts sit on the answer"
- drift in samples 14 to 40
- the $0.56 spend

## 2. Claims that go further than the evidence

**1. DeepFocus bottom line ("the jump helps … on the test fields").** On the 7 original test fields:
- With brightness left in, both jump versions are flat or negative versus Bayesian only: info_jump −0.4 (−1.1 to +0.0); jump_top +1.1.
- Divided out, info_jump's range reaches zero: +5.0 (+0.0 to +11.4).
- On the test windows with brightness left in, info_jump is 0.0.

The only test-set gain that clears zero is windows with brightness divided out, and it rests on 7 fields.

*Suggested:* "On the DeepFocus training fields the jump helps (+10.8 left in, +15.5 divided out, ~0.8 fewer images). On the 7 test fields a gain shows only with brightness divided out: +11.8 (+5.1 to +18.7) on windows and +5.0 (range touches zero) on originals. With brightness left in there is no gain."

**2. Recommended recipe ("calibrated step, information-seeking images, jump").** Calibration.txt shows that after calibration, the jump versions add nothing on the original test fields:
- jump_top minus Bayesian only: +0.0 left in, +0.4 divided out
- info_jump minus Bayesian only: −0.4 left in, −1.4 divided out

Info-seeking only helps on windows with brightness divided out: +8.1 (+0.7 to +16.1), and jump_top does as well there (+8.8). The info-seeking row is missing from the report's calibration table, and it is the weakest after calibration: 95.7 vs 97.1 originals divided out, 81.9 vs 82.6 windows divided out.

*Suggested:* Add the info-seeking row. Say "With calibrated settings, the jump adds nothing on the 7 original test fields. It adds about +8 points only on their windows with brightness divided out, and info-seeking is no better than the plain jump there."

**3. "Calibrate first … raised the test fields by up to 7.5 points."** This is the best cell, chosen after the fact.
- Elsewhere the change is +0.8 to −0.3 on windows with brightness left in, and +1.1 (−3.2 to +6.4) for info_jump divided out.
- Left-in gains on the original fields have ranges starting at +0.0 and are capped by a 100% ceiling.
- Every calibrated arm on the original fields costs +0.5 to +1.9 more images. The report omits this.

*Suggested:* "On 7 test fields, calibration raised Bayesian-only by +7.5 (+2.1 to +13.9) with brightness divided out, at about +1 image. Other gains are smaller, unproven, or at ceiling."

**4. Choice of the "most likely" jump may have been informed by test data.**
- On the design data, the middle jump is as good or better: FASTGym design 97.8 vs 97.1 (left in) and 85.5 vs 85.2 (divided out); DeepFocus training 84.5 vs 81.0 and 74.2 vs 69.0.
- Most-likely only wins on the FASTGym test samples (89.0 vs 88.6; 76.0 vs 74.7) and on the "all 40" block, which includes those test samples.

*Suggested:* State how the jump target was chosen. If it wasn't chosen on design or training data, say so, and report the middle jump on DeepFocus too.

**5. RL comparison.**
- The table says "not run", yet the bottom line quotes a divided-out RL comparison. If RL doesn't use the sharpness score, the same RL run is a valid comparator for both columns, but the table should say so.
- The 30 test samples are not untouched (the report's own caveat). That caveat belongs next to the +17.2 headline.
- RL ran on recorded images only, which may handicap it.

*Suggested:* "+17.2 (+9.3 to +25.6) on 30 FASTGym test samples that have been reused across many versions. RL was limited to recorded images."

**6. FASTGym "made no proven difference".** This is fair for the test samples. On all 40 samples, though, jump_top divided out is +1.2 (+0.0 to +3.0), borderline. The report should say "a possible +1 point with brightness divided out, at +0.25 images."

**7. "65% are the sharpness score's fault, because the answer isn't the sharpest recorded setting … a better sharpness score would help more than a better search."** The 65% is the 34% + 31% miss categories.
- Only 8 samples have any recorded setting scoring sharper than the answer, concentrated in 16 and 17.
- The conclusion is an inference from how misses split up, not something tested.

*Suggested:* "65% of misses ended on or chose an image the score rated sharper than the answer, concentrated in samples 16 and 17. This suggests the score, not the search, limits accuracy there."

**8. Small test sets and correlated windows.** The windows-test result (+11.8) is presented without the 7-field caveat, which calibration.txt itself attaches ("few, so rough"). Also, win_by_series.txt says "bootstrap over the 47 fields", but test ranges can only come from 7.

**9. DeepFocus step size "set by hand".** The report doesn't say whether this was done before looking at the test fields. It should.

## 3. Overall

The tables are transcribed accurately. The FASTGym conclusion (plain Bayesian search; the jump adds images for no proven gain) is fair. The DeepFocus bottom line, the calibration headline and the recommended recipe overstate the evidence:
- The test-set gains are confined to windows with brightness divided out, on 7 fields.
- The jump's advantage disappears after calibration on the original fields.
- The info-seeking arm, which looks weak after calibration, is left out of the calibration table.
- The choice of jump target may have been influenced by test results.