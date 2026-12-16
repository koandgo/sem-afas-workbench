<!-- theme: 1 -->
### Can recording order be read from the difference features? (J27)

**Question.** Can the order in which two neighbouring frames were recorded be read from the feature differences the stencil and ranker are given? A model sees first-frame minus second-frame features (the pair is presented in a random order) and predicts whether the first was recorded earlier. 50% is chance. Frames within 3 steps of the optimum on every knob; a volume is never scored by a model that trained on its day. Training sets are built so that "earlier" cannot be learned as "closer": raster pairs, or shell-ordered pairs with both frames in one shell.

**Accuracy at saying which frame was recorded first** (pooled, with the lowest and highest volume):

| Trained on | Features | Raster pairs | Shell-ordered, both frames in one shell | Shell-ordered, frames in two shells |
|---|---|---|---|---|
| raster | Everything the stencil sees (134 differences) | 49.2% (42% to 55% over 13 volumes) | 49.1% (32% to 63% over 27 volumes) | 49.2% (3% to 93% over 27 volumes) |
| raster | Radial spectrum bands (0 to 19) | 51.6% (43% to 57% over 13 volumes) | 50.0% (36% to 61% over 27 volumes) | 53.3% (6% to 90% over 27 volumes) |
| raster | Polar sectors (20 to 115) | 49.6% (46% to 51% over 13 volumes) | 49.9% (41% to 58% over 27 volumes) | 47.9% (16% to 81% over 27 volumes) |
| raster | Elongation harmonics (116 to 131) | 51.3% (48% to 56% over 13 volumes) | 49.3% (43% to 55% over 27 volumes) | 50.7% (30% to 76% over 27 volumes) |
| raster | Feature 132 (kc) | 49.4% (47% to 51% over 13 volumes) | 50.5% (46% to 54% over 27 volumes) | 53.6% (46% to 63% over 27 volumes) |
| raster | Log normalised variance (133) | 47.5% (43% to 50% over 13 volumes) | 49.8% (46% to 55% over 27 volumes) | 54.4% (28% to 81% over 27 volumes) |
| raster | Brightness only (134, 136): reference, not given to any new model | 70.1% (36% to 84% over 13 volumes) | 67.5% (23% to 91% over 27 volumes) | 79.9% (5% to 100% over 27 volumes) |
| one-shell | Everything the stencil sees (134 differences) | 49.8% (46% to 53% over 13 volumes) | 54.5% (48% to 63% over 27 volumes) | 56.6% (12% to 91% over 27 volumes) |
| one-shell | Radial spectrum bands (0 to 19) | 50.8% (48% to 54% over 13 volumes) | 49.0% (39% to 54% over 27 volumes) | 52.1% (6% to 95% over 27 volumes) |
| one-shell | Polar sectors (20 to 115) | 50.0% (47% to 52% over 13 volumes) | 52.3% (47% to 60% over 27 volumes) | 50.9% (7% to 92% over 27 volumes) |
| one-shell | Elongation harmonics (116 to 131) | 49.9% (48% to 52% over 13 volumes) | 52.7% (48% to 58% over 27 volumes) | 45.4% (14% to 75% over 27 volumes) |
| one-shell | Feature 132 (kc) | 49.9% (48% to 52% over 13 volumes) | 51.2% (47% to 56% over 27 volumes) | 47.1% (42% to 54% over 27 volumes) |
| one-shell | Log normalised variance (133) | 48.9% (38% to 55% over 13 volumes) | 50.4% (41% to 62% over 27 volumes) | 38.2% (4% to 83% over 27 volumes) |
| one-shell | Brightness only (134, 136): reference, not given to any new model | 71.6% (32% to 88% over 13 volumes) | 66.9% (15% to 89% over 27 volumes) | 73.8% (0% to 100% over 27 volumes) |

**All 134 differences, split by whether the earlier frame is the closer one, and by how many frames apart the two were recorded** (accuracy, pairs):

| Trained on | Test pairs | Earlier frame is closer | Earlier frame is further | Recorded 1 frame apart | 2 to 10 apart | More than 10 apart | Focus pairs | Stigmator x pairs | Stigmator y pairs |
|---|---|---|---|---|---|---|---|---|---|
| raster | Raster pairs | 52.0% (5,733) | 46.4% (5,733) | 48.9% (4,368) | 50.1% (2,730) | 49.1% (4,368) | 48.5% (3,822) | 50.2% (3,822) | 48.9% (3,822) |
| raster | Shell-ordered, both frames in one shell | 48.8% (8,829) | 49.3% (9,315) | 50.0% (8,910) | 49.2% (3,753) | 47.5% (5,481) | 48.0% (6,048) | 49.5% (6,048) | 49.8% (6,048) |
| raster | Shell-ordered, frames in two shells | 49.2% (5,670) | - | - | 53.7% (108) | 49.1% (5,562) | 54.3% (1,890) | 47.6% (1,890) | 45.7% (1,890) |
| one-shell | Raster pairs | 54.6% (5,733) | 45.0% (5,733) | 50.2% (4,368) | 50.5% (2,730) | 49.0% (4,368) | 48.9% (3,822) | 50.3% (3,822) | 50.2% (3,822) |
| one-shell | Shell-ordered, both frames in one shell | 52.6% (8,829) | 56.3% (9,315) | 52.3% (8,910) | 55.0% (3,753) | 57.8% (5,481) | 52.2% (6,048) | 52.1% (6,048) | 59.2% (6,048) |
| one-shell | Shell-ordered, frames in two shells | 56.6% (5,670) | - | - | 56.5% (108) | 56.6% (5,562) | 61.9% (1,890) | 54.2% (1,890) | 53.7% (1,890) |

**How to read it.** A row well above 50% means the feature group carries recording time. The column for frames in two shells is the stencil's situation: a model that learned only "which was recorded first", from data where that says nothing about distance, also picks out the closer frame there.

