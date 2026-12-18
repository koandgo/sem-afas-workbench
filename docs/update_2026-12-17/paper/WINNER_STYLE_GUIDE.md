# How the winning hackathon write-ups were written, and how to copy it

Based on the write-ups of the 18 award winners (of 20) with public write-ups from the 2024 and 2025 Microscopy Hackathons (in `related_work/prior_hackathons/`), read 17 Dec 2026.

## 1. What this year asks for (deadline 17 Dec 2026, 11:59 PM EST)
- A **1–2 page project summary**.
- A **~2-minute video** explaining approach and results.
- A **public code link** (a specific GitHub commit, ZIP or notebook) **with a README**. Code that is not public may be ineligible for awards.
- One form per team per challenge; several solutions go into one submission and earn no extra credit.
- Judging in 2024 weighed teamwork, coding quality, originality and publication readiness (2024 summary paper).

## 2. How long and how deep they were

| Write-up | Award | Pages | Words | Figures | Refs |
|---|---|---|---|---|---|
| H-051 Digital twins for STEM aberration correction | 2025 overall winner | 5 | 1,206 | 2 | 4 |
| H-065 Latent-space microscope control | 2025 2nd overall | (behind sign-in) | – | – | – |
| H-068 TwinSpec | 2025 2nd place | 3 | 904 | 2 | 0 |
| H-064 RONIN, aberrations from Ronchigrams | 2025 3rd place | 2 | 488 | 0 | 3 |
| H-035 Ferroelectric domain walls | 2025 best AFM/SPM | 2 | 1,263 | 3 | 4 |
| T05 GANder | 2024 1st place | 3 | 1,037 | 3 | 4 |
| T13 AutoScriptCopilot | 2024 2nd place | 1 | 405 | 1 | 1 |
| T20 Image-to-graph structure discovery | 2024 3rd place | 2 | 378 | 1 | 1 |
| All 18 with write-ups | | 1–5 | 224–1,263 (typical 500–1,000) | 0–3 (11 in one collage) | 0–5 |

**In short:** about **500 to 1,200 words**, **1 to 3 figures**, **3 to 5 references**, two pages. The overall 2025 winner quotes **no numbers at all** ("initial results demonstrate reduced correction steps"); RONIN, 3rd place, quotes two (93% and 72% accuracy, R² ≈ 0.91). Depth comes from a clear problem, a named method with a few components, one convincing figure, and an honest outlook, not from tables or statistics.

## 3. Structure they share
1. **Title** naming the method and the instrument task, often with an acronym (RONIN, TwinSpec, GANder, ANCHOR). Then authors with affiliations (full superscript style in the overall winner).
2. **Abstract, 100–250 words, one paragraph**, always the same arc: why the task matters (resolution, throughput), why it is hard today (slow, operator dependent, coupled parameters), what we built (listed as (i), (ii), (iii) with figure pointers), what it showed, and "a step toward autonomous microscopy".
3. **Introduction / Background, 1–3 short paragraphs**: the physics first (what aberration, defocus or domain is), then the gap.
4. **Methodology as numbered, bold-led components**, one paragraph each ("1. Trajectory extraction… 2. Symbolic regression… 3. Simulator… 4. RL agent… 5. Evaluation"). Each says what it is, why, and which figure panel shows it.
5. **Results: short**, 1–2 paragraphs or 2–4 bullets with one or two key numbers, tied to figures; one "good example" and one "less ideal example" is common (GANder).
6. **Conclusion / Outlook**: 3–5 sentences; what is next (real instrument, more data, closed loop).
7. **References**: 3–5 classic citations (method origin, nearest prior work).
8. Optional **transparency line** (TwinSpec): what was built during the hackathon, what existed before, and which AI tools helped write code.

## 4. Figures
- **Figure 1: one schematic of the whole pipeline**, ideally closed loop with the microscope (overall winner: "operating in a closed loop with the physical microscope"). Wide, at the top of page 2.
- **Figure 2: one multi-panel results figure (a–c)** combining model output, an interface screenshot, and a convergence or accuracy curve.
- **Long, self-contained captions** (3–6 lines) that state the take-away ("The high correlation demonstrates that…").
- Single-column text with figures placed after the text in Google Docs exports; two-column is rare.

## 5. Tone and framing
- First person plural, plain academic voice, few hedges: "we develop a proof-of-concept framework", "demonstrates the feasibility".
- **Proof of concept** is the expected maturity: judges rewarded working pipelines and clear direction over full validation.
- Top 2025 prizes went to **closing the loop on the instrument**: aberration correction (1st and 3rd), latent-space microscope control (2nd overall), digital twins (2nd place). Autonomy, digital twins and interpretability are the winning themes.
- Limits are stated briefly and turned into future work (GANder: "could suggest overfitting… a larger training dataset could mitigate").

## 6. What this means for our write-up
- **Cut to 2 pages, about 1,000–1,200 words.** The full outline (`paper/OUTLINE.md`) is the long paper for later; the distilled outline (`paper/OUTLINE_distilled.md`) is still about twice too long.
- **Headline three numbers only:** about **15 images** to the expert setting; **89.5% / 76.9%** success (brightness left in / divided out) against **72%** for the retrained RL agent in 18 images; random at the same images **≤ 2.8%**. Everything else goes to the README.
- **Use two figures:** Fig 1 = the methods schematic (`fig2_methods.png`), redrawn as a closed loop with the SEM; Fig 2 = a two-panel results figure: (a) accuracy against images used (`fig3_accuracy_vs_images.png`) and (b) the budget-halving figure (`fig12_budget_halving.png`) or the transfer bars from `fig4`.
- **Name the method** (an acronym helps) and present it as numbered components: (1) leakage-aware benchmark protocol, (2) untrained probe-and-Bayes search, (3) matched comparison with random, classical, RL, trained-jump and Claude-guided controllers, (4) transfer to DeepFocus and MoS2 STEM.
- **One sentence on the leakage audit** in Methods ("we removed four shortcuts in the recordings…") and one in Results (how much they inflated scores). It is our most original point and none of the winners did anything like it.
- **Frame the outlook as closed-loop autofocus on a live SEM**, with continuous tracking, matching what won in 2025.
- **Add the transparency line**: what was built during the hackathon, collaborator code used (v4, depth from defocus), and that Claude helped write code.
- **Code link:** a public repo at a fixed commit with a README that holds the run commands and the full results table.

## Suggested 2-page skeleton (word budgets)
1. Title, team, affiliations (≈30)
2. Abstract (≈180): aligned image matters → three coupled knobs, each image costs dose → we built an untrained search plus a fair protocol → 15 images, beats RL and random, transfers → step toward autonomous SEM.
3. Background (≈150): focus and astigmatism, why it is hard, closed vendor autofocus.
4. Methods, four numbered components (≈330), pointing to Fig 1.
5. Results (≈250): the three headline numbers, shortcut inflation, transfer, Fig 2a–b.
6. Limitations and outlook (≈120): replay not instrument; next, live SEM with continuous tracking.
7. Transparency line (≈40) and 4–5 references (Binding 2013 MAPFoSt, Schubert 2024 DeepFocus, BEACON 2025, the SEM-FASTGym dataset DOI, Pertuz 2013).
