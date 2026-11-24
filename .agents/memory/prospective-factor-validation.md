---
name: Prospective validation regimes
description: Keep future evidence comparable when changing scientific scoring definitions.
---

Changes to raw-input definitions, directional preferences, percentile calibration,
fixed weights or score eligibility require a new method identity. Keep prior
snapshots intact but do not pool their validation evidence with the new regime.

**Why:** Mixing scoring regimes produces an IC for no single deployed scoring
method and can make a new formula appear to have prospective evidence it never
earned. The user explicitly requires forward-only validation, not historical
reconstructed scores.

**How to apply:** Start the new regime with genuinely observed scores and new
cohorts; do not recompute past scores under a new formula. Statistical summaries
must remain clear about which regime produced their inputs.

Keep data receipt, source observation, and score persistence times distinct.
Re-fetching unchanged source inputs or recalibrating against a larger cohort is
not a new observation, even if it changes a displayed score.

**Why:** Background retries and weekend refreshes can otherwise add duplicate
validation samples without new market evidence.

**How to apply:** Keep per-input evidence across partial failures. Never let a
cached display row, a newer receipt time alone, or a missing field returning
unchanged create a new prospective score.
