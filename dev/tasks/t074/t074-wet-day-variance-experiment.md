---
title: Test GCM-informed changes in wet-day rainfall variability
type: todo-item
sequence: 74
status: backlog
queue:
created: 2026-12-28
updated: 2026-12-28
area: science
---

> [!note] Overview
> **Problem** — The supplied stress tests keep the variability of wet-day rainfall proportional to its mean (`variance` fixed at 1.0). How much this assumption changes simulated floods and low flows has not been tested.

## Scope and acceptance

**Question.** How sensitive are flood and low-flow indicators to a change in wet-day rainfall variability, compared with the same grid point at `variance` 1.0?

**What the factor means.** With `scale_var_with_mean: true`, the variance level is the variance ratio divided by the squared mean ratio, which equals (future CV / reference CV)² for wet days. It therefore describes the change in variability that the change in mean does not explain. A 20% higher mean with 60% higher variance gives 1.60 / 1.44 = 1.11.

**Proposed design**

- Estimate the factor from daily CMIP6 precipitation, per model and calendar month, using wet days only and the same wet-day threshold in both periods.
- Take a low and a high level from the spread across models, widened if a stress test beyond the projections is wanted.
- Run those two levels at one or two points of the temperature and mean-precipitation grid, with enough realizations to separate the effect from sampling noise.
- Overlay the models as mean factor against variance factor, to show which combinations are plausible.
- Consider a full third axis only if the indicators respond clearly. Three levels would turn a 20-point grid into 60 points.

**Points to watch**

- Projection analysis uses monthly data. Its precipitation CV describes variability between years and cannot supply this factor.
- Climate models tend to simulate rain too often and too lightly, and average it over large cells. Ratios reduce this problem but do not remove it.
- Short windows give noisy variance estimates.
- Wet-day frequency also changes in the projections, while the mean factor changes only wet-day amounts.

Done when: the change in each indicator is reported against realization spread, with a recommendation to keep `variance` at 1.0, document it as a sensitivity test, or add it as an axis.

## References

- [Variance control](../../../docs/technical-manual/weather-generation.md#variance-control) — how the variance level is applied.
- [Interannual variability in projection analysis](../../../docs/technical-manual/workflow-analyze-projections.md) — the existing CV, which is a different quantity.
- Bennett et al. (2021), https://doi.org/10.1016/j.envsoft.2021.104999 — tests rainfall attributes one at a time, with ranges informed by projections, before choosing the stress-test axes.
- t072 — how many realizations separate a real flow change from sampling.
