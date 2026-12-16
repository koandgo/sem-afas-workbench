<!-- theme: 1 -->
### Acquisition-order control: do the comparisons read recording order? (J19)

**Question.** In vol_14 to vol_40 the frames were recorded from the optimum outward, so "recorded earlier" usually means "closer". Does any learned comparison use that instead of the image content? **Test.** Take every adjacent pair of recorded frames whose first frame is within 2 steps of the optimum. Split the pairs by whether the closer frame was recorded earlier (order agrees with distance) or later (order disagrees). A comparison that reads acquisition order would score far below 50% on the pairs where the order disagrees. A comparison that reads focus scores about the same on both. The last two columns repeat this within one acquisition shell (both frames equally far on their worst knob), where the recording order carries no distance information by construction.

| Volumes | Pairs | Share where the closer frame was recorded earlier | Share of pairs within one shell | Same-shell pairs, order agrees | Same-shell pairs, order disagrees |
|---|---|---|---|---|---|
| Raster-ordered (vol_01 to vol_13) | 9750 | 50.0% | 64.0% | 3120 | 3120 |
| Shell-ordered (vol_14 to vol_40) | 20250 | 66.9% | 64.0% | 6264 | 6696 |

| Volumes | Comparison | Volumes with a table | Same shell: correct when the closer frame was recorded EARLIER | Same shell: correct when the closer frame was recorded LATER | Different shells: correct |
|---|---|---|---|---|---|
| Raster-ordered (vol_01 to vol_13) | Sharpness (normalised variance), no training | 13 | 77.5% | 76.0% | 93.9% |
| Raster-ordered (vol_01 to vol_13) | Feature ranker (sees the anchor image), 5 folds | 13 | 94.8% | 94.9% | 99.2% |
| Raster-ordered (vol_01 to vol_13) | Feature ranker (sees the anchor image), day held out | 13 | 92.2% | 92.7% | 98.2% |
| Raster-ordered (vol_01 to vol_13) | Feature ranker (sees the anchor image), trained on the other protocol | 13 | 91.8% | 91.6% | 98.3% |
| Raster-ordered (vol_01 to vol_13) | Feature ranker, difference-only, 5 folds | 13 | 94.2% | 94.7% | 98.7% |
| Raster-ordered (vol_01 to vol_13) | Feature ranker, difference-only, day held out | 13 | 91.7% | 91.6% | 97.2% |
| Raster-ordered (vol_01 to vol_13) | Feature ranker, difference-only, trained on the other protocol | 13 | 90.2% | 91.0% | 97.4% |
| Raster-ordered (vol_01 to vol_13) | Feature ranker (sees the anchor image), ORDER-BLIND training, 5 folds | 13 | 94.8% | 95.5% | 99.1% |
| Raster-ordered (vol_01 to vol_13) | Feature ranker (sees the anchor image), ORDER-BLIND training, day held out | 13 | 93.8% | 93.0% | 97.5% |
| Raster-ordered (vol_01 to vol_13) | Pixel network, 5 folds | 13 | 92.3% | 92.0% | 98.2% |
| Raster-ordered (vol_01 to vol_13) | Pixel network, ORDER-BLIND training, 5 folds | 4 | 96.5% | 95.0% | 99.5% |
| Shell-ordered (vol_14 to vol_40) | Sharpness (normalised variance), no training | 27 | 68.0% | 72.6% | 71.2% |
| Shell-ordered (vol_14 to vol_40) | Feature ranker (sees the anchor image), 5 folds | 27 | 90.6% | 90.3% | 97.7% |
| Shell-ordered (vol_14 to vol_40) | Feature ranker (sees the anchor image), day held out | 27 | 89.4% | 89.8% | 97.0% |
| Shell-ordered (vol_14 to vol_40) | Feature ranker (sees the anchor image), trained on the other protocol | 27 | 82.8% | 84.0% | 74.3% |
| Shell-ordered (vol_14 to vol_40) | Feature ranker, difference-only, 5 folds | 27 | 90.1% | 90.5% | 96.8% |
| Shell-ordered (vol_14 to vol_40) | Feature ranker, difference-only, day held out | 27 | 89.4% | 90.2% | 95.5% |
| Shell-ordered (vol_14 to vol_40) | Feature ranker, difference-only, trained on the other protocol | 27 | 83.5% | 85.5% | 77.5% |
| Shell-ordered (vol_14 to vol_40) | Feature ranker (sees the anchor image), ORDER-BLIND training, 5 folds | 27 | 90.3% | 90.9% | 90.1% |
| Shell-ordered (vol_14 to vol_40) | Feature ranker (sees the anchor image), ORDER-BLIND training, day held out | 27 | 88.7% | 89.0% | 89.7% |
| Shell-ordered (vol_14 to vol_40) | Pixel network, 5 folds | 27 | 90.8% | 88.6% | 98.3% |
| Shell-ordered (vol_14 to vol_40) | Pixel network, day held out | 27 | 89.3% | 87.5% | 97.0% |
| Shell-ordered (vol_14 to vol_40) | Pixel network, trained on the other protocol | 27 | 84.2% | 84.1% | 91.8% |
| Shell-ordered (vol_14 to vol_40) | Pixel network, ORDER-BLIND training, day held out | 4 | 79.4% | 80.1% | 98.9% |
| Shell-ordered (vol_14 to vol_40) | Pixel network, ORDER-BLIND training, 5 folds | 4 | 85.7% | 80.8% | 96.9% |

**How to read it.** Within one shell the recording order says nothing about distance, and a rule "recorded earlier = closer" would score 100% in the first accuracy column and 0% in the second. Rows whose two same-shell columns are equal do not use recording order there. The last column is the part that cannot be tested in the shell-ordered volumes: for pairs in different shells the closer frame was always recorded earlier, so a model trained on such volumes can gain there either by reading focus better or by recognising what drifts with time. Compare each ranker trained on shell-ordered data with the same ranker trained on the other protocol (raster-ordered volumes only), which cannot know the order: a large gap in the last column, and a small one in the same-shell columns, is what partial use of recording order would look like. It is also what a real effect of drift on the images, learned and corrected by the model, would look like; the data cannot tell the two apart. Sharpness is not learned, but drift changes it, which is why it is low in the shell-ordered volumes. This test covers the comparisons only; the jump model has no pairwise equivalent.

