<!-- theme: 4 -->
### Tracking every image's relative score: comparison-graph finish (J09)

This finish answers the question "can we track every image's relative score instead of comparing only with the current best?". After the jump, each new image is compared with every finish image one step or one diagonal away, using the learned clean ranker; each comparison adds to one image's score and subtracts from the other's. The controller treats the highest-scoring position as its best, images that position's missing neighbours, and stops when all six are imaged. "Sharpness vote" adds a fixed bonus to whichever image of a pair has the higher normalised variance. The reference row is the simpler rule from the grid (move to a neighbour when it is sharper AND the ranker agrees). Exploratory sweep.

| Finish rule | Exact success | Exact, days held out | Weak 8 | Other 32 | Mean images | Exact at 25-image budget | Change vs the sharper-AND-ranker ring, points | Images change |
|---|---|---|---|---|---|---|---|---|
| Ring: sharper AND ranker agrees above 0.2 (from the grid) | 83.9% | 79.1% | 44.7% | 97.2% | 17.51 | 83.3% | reference | +0.00 |
| Comparison graph, sharpness vote weight 0.0 | 68.3% | 58.4% | 31.6% | 80.8% | 16.68 | 68.2% | -15.5 (-25.8 to -6.5) | -0.83 |
| Comparison graph, sharpness vote weight 0.0, then best 1 diagonal(s) | 72.8% | 66.7% | 36.2% | 85.2% | 17.95 | 72.0% | -11.1 (-20.7 to -2.6) | +0.44 |
| Comparison graph, sharpness vote weight 0.0, then best 2 diagonal(s) | 74.8% | 70.1% | 38.8% | 87.0% | 19.08 | 73.6% | -9.1 (-18.8 to -0.5) | +1.57 |
| Comparison graph, sharpness vote weight 0.5 | 69.2% | 59.7% | 32.1% | 81.9% | 16.72 | 69.1% | -14.6 (-24.8 to -5.7) | -0.79 |
| Comparison graph, sharpness vote weight 0.5, then best 1 diagonal(s) | 73.5% | 67.7% | 36.5% | 86.1% | 17.97 | 72.7% | -10.4 (-19.8 to -2.1) | +0.46 |
| Comparison graph, sharpness vote weight 0.5, then best 2 diagonal(s) | 75.2% | 71.2% | 38.7% | 87.6% | 19.10 | 74.0% | -8.7 (-18.2 to -0.3) | +1.59 |
| Comparison graph, sharpness vote weight 1.0 | 70.9% | 60.8% | 32.8% | 83.8% | 16.77 | 70.7% | -13.0 (-23.0 to -4.5) | -0.74 |
| Comparison graph, sharpness vote weight 1.0, then best 1 diagonal(s) | 75.1% | 68.8% | 37.1% | 88.0% | 18.03 | 74.3% | -8.8 (-17.7 to -0.9) | +0.52 |
| Comparison graph, sharpness vote weight 1.0, then best 2 diagonal(s) | 76.8% | 72.2% | 39.1% | 89.6% | 19.16 | 75.5% | -7.1 (-15.9 to +0.7) | +1.65 |
| Comparison graph, sharpness vote weight 2.0 | 71.2% | 60.9% | 33.9% | 83.9% | 16.81 | 71.1% | -12.6 (-22.2 to -4.6) | -0.70 |
| Comparison graph, sharpness vote weight 2.0, then best 1 diagonal(s) | 75.1% | 68.4% | 37.5% | 87.9% | 18.09 | 74.4% | -8.7 (-17.4 to -1.1) | +0.58 |
| Comparison graph, sharpness vote weight 2.0, then best 2 diagonal(s) | 76.7% | 71.7% | 39.2% | 89.4% | 19.24 | 75.4% | -7.2 (-15.7 to +0.3) | +1.73 |
| Comparison graph, sharpness vote weight 4.0 | 73.3% | 60.9% | 35.6% | 86.1% | 16.78 | 73.2% | -10.6 (-18.0 to -4.9) | -0.73 |
| Comparison graph, sharpness vote weight 4.0, then best 1 diagonal(s) | 76.6% | 67.5% | 34.1% | 91.0% | 18.16 | 75.9% | -7.3 (-13.7 to -1.7) | +0.65 |
| Comparison graph, sharpness vote weight 4.0, then best 2 diagonal(s) | 77.2% | 70.9% | 36.6% | 91.0% | 19.40 | 75.9% | -6.7 (-13.6 to -0.4) | +1.89 |

If no graph row beats the ring row at similar images, pooling all pairwise comparisons adds nothing beyond comparing with the current best, and the simpler rule should be kept. Not tested: using the stage-1 probe images in the graph (they are two steps apart, outside the offsets the ranker was tabulated for).

