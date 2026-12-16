### How much the synthetic margin frames give away (J03)

A jump model that sees no image content at all, only which of the six probes landed on a synthetic frame, compared with the clean image-based jump:

| Jump model input | Lands exactly | Within 1 step | Within 2 steps | Mean error per axis (steps) |
|---|---|---|---|---|
| Only the six 'probe is synthetic' flags | 4.0% | 51.6% | 95.2% | 0.92 / 0.92 / 0.92 |
| Clean image features (in use) | 29.2% | 86.2% | 96.9% | 0.46 / 0.46 / 0.46 |
| No information (always predict the centre of mass) |  |  |  | 2.19 / 2.19 / 2.19 |

The flags are real information in this benchmark (the optimum is the lattice centre, so knowing an edge is near gives the direction). A model trained on all starts can pick this up from the frames themselves. It is not something a real microscope offers. The margin-free table in theme 2 shows what remains without it.

