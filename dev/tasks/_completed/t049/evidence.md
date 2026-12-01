# t049 evidence: cost of identity hashing

Checkout `session-3`, branch `chore/t049` (= `main` at 195d2743). `chore/t044` was read with `git log`/`git show` only. Helper scripts are in `.tmp/job/t049/work/` (`commits.py`, `pins.py`, `pinreasons.py`, `schemas.py`). They produce the raw outputs in that folder.

## 0. Range caveat

```text
git log --format='%ad %h %s' --date=short main | tail -5     -> first commit 2021-12-21
git show --stat f9b197f3                                     -> 2026-11-03 "Shared content update" (history-migration squash)
git log --no-merges --oneline f9b197f3..main | wc -l         -> 436 non-merge commits, 2026-11-03..2026-11-29
```

The commit-level evidence covers **26 days** (2026-11-03 to 2026-11-29) plus the t044 branch. The identity system was introduced before the squash: CHANGELOG v0.3.0 (2026-10-01), v0.4.0 (2026-10-10) and v0.4.1 (2026-10-12), and the r12 design (September 2026). Cost from before 2026-11-03 is taken from the CHANGELOG and `dev/records/`, not from commits.

## 1. Method-revision pins (t038 guard, introduced 2026-11-16)

```text
python .tmp/job/t049/work/pins.py          # walks every version of method_revisions.json on chore/t044
pin commits (incl. creation): 38           # 25 on main (2026-11-16..11-29) + 13 on t044
producer re-records: 64  {stochastic-collection: 18, indicator-set: 16, wf4-simulation: 13, historical-extraction: 11, delta-collection: 6}
kinds: {no-numerical-change: 63, bump: 1}
```

- Revision state on `main`: all four producers are at revision 1, so t038 produced **zero bumps**. The only bump is t044's new `historical-extraction` producer (revision 1 to 2). That bump was a designed footprint change (t044 design §3), not something the guard discovered.
- Closure sizes on t044: stochastic 24 files, delta 11, simulation 38, indicators 63, historical extraction 15.
- Reasons, from `pinreasons.py` (full list in `work/pinreasons.txt`):

| Count | Reason |
|---:|---|
| 9 | t037 configuration renames and path plumbing |
| 4 | "Report WF3 R dependency probe failures directly" (a console message) |
| 3 | Delta diagnostics moved to their CLI |
| 4 | Catalog-identity plumbing |
| 14 | t044 opt-in routes, each re-recorded across 3–5 producers |

- Example of a cross-producer re-record: the delta `factors_path` route re-recorded `indicator-set` (63-file closure).

## 2. Commits attributable to identity, visible range on main

`commits.py` keyword classifier (subject regex plus identity module/test paths):

```text
python .tmp/job/t049/work/commits.py f9b197f3..main
 touches pin file: 25 | touches identity modules/tests: 71 | keyword in subject: 45 | keyword AND identity files: 18 | any: 98
```

The classifier is noisy, so the numbers in the assessment are **hand-verified** from the keyword list:

- 3 of the 18 "core" hits are scientific refusals, not identity: `25ce1609` return levels, `114f1de9` dry-month factors, and borderline `2a4499e3`.
- The 45 subject hits include `e3ce1b76 ci: action pins`, `b1b14aef` (MKL runtime test) and `2171210f` (stale doc paths).

Hand-verified identity-attributable commits (32):

| Kind | Commits |
|---|---|
| t038 regime change (8) | e59f3c7f, 437ac1ef, 90295888, c61fba83, 191a19ed, d75b118b, a4b30944, b94af849 |
| Fixes to identity, reuse or reservation behaviour (12) | 58c62ebd catalog identity without mirror; 2ec2a485 resolved catalog readers for reuse; f72e956f keep bound bindings for skipped producers; ed92021d admit GCM delta reservations; 9cb7b5bc console tier out of runner import closure; 8598f828 match reused stores on extraction code and start labels; 67eb0870 CRLF in map identities; a2919b92 single catalog path in anomaly input hashing; 13d47f6a retain forcing bindings in model identity; 037abcb7 align recipe identity; 846a6b4e freshness-check test decoding; 5929e999 import sort |
| Reservation field classification (2) | b7f2e404, 665e60da |
| Identity or reuse features (6) | 1d424d63, 4a8d49a5, d08c40b8 (D19 rebuild refusal), c747f134, 3b7b5ceb, f7ad1bb5 |
| Docs (4) | 67cd2e83, 69168453, 0808e455, d09f818e |

A further **15 commits** touched identity only by re-recording pins. Examples: 93ba6407 E-OBS catalogs, 179dfdb2 E-OBS scenario forcing, 9560b855 mixed recipes, f1453e22 R probe message, ce9d330b template path, 1612a57d/e4d7d2a7/1e08a6a2/144d04d2/22571102/7eede334/d24a3618 t037 config, ff2d55d4 baseline indicators, 0cf09e4c delta console.

**Total: 47 of 436 non-merge commits (11 %) in 26 days.** About 32 are substantive identity work and about 15 are re-record overhead.

t044 (permissive data reuse, 25 commits, all identity or reuse scope):

```text
python .tmp/job/t049/work/commits.py main..chore/t044
 touches pin file: 13 | touches identity modules/tests: 13 | keyword AND files: 6 | any: 17
git diff --stat main...chore/t044 -> 76 files changed, 6456 insertions(+), 771 deletions(-)
```

Board: t044 spawned follow-ups t045, t046, t047 and t048. t048 is the WF1 cascade, which is mtime-driven, not hash-driven (see §5).

## 3. Schema versions of deciding records

`schemas.py` takes the highest `"<family>/<n>"` literal in `blueearth_cst/`+`scripts/` at f9b197f3, main and t044. Only families that feed a reuse, refusal, seed or naming decision are listed. Format-only families such as `climate-index-table`, `recipe-daily` and `reviewed-*-daily` are excluded.

| Family | 11-03 | main | t044 |
|---|---:|---:|---:|
| scenario-collection-intent / -identity | 3 | 4 | 4 |
| delta-scenario-intent | – | 4 | 4 |
| generation-seed-material | 2 | 3 | 3 |
| generation-request | 2 | 3 | 3 |
| generation-sources-identity | 3 | 3 | 4 |
| simulation-intent / simulation-identity | 2 | 3 | 3 |
| indicator-request | 5 | 6 | 6 |
| indicator-set-identity | 5 | 6 | 6 |
| experiment-request | 2 | 3 | 3 |
| reservation-generation-request | 1 | 2 | 2 |
| forcing-preparation-identity | 2 | 3 | 3 |
| response-inventory-identity | 1 | 3 | 3 |
| netcdf-content | 1 | 1 | 2 |
| climate-store-record | – | 2 | 3 |

That is 13 version increments of pre-existing deciding families on main in 26 days, three more on t044, and two families created since (delta intent with four retained versions, climate-store record).

Earlier versions are kept readable and their reuse is refused. Readers still carry the legacy branches: `content_identity.py:531-535`, `simulation_record.py:47-48`, `reservation.py:454-511`.

## 4. Before the squash: CHANGELOG and design records

CHANGELOG (`CHANGELOG.md`):

- v0.3.0 (2026-10-01), l.482/496: "Durable scenario collections with generation-code identity"; "Scenario identity follows generation code".
- v0.4.0 (2026-10-10), l.371-388: "incompatible experiment identities … Scenario-collection, simulation and metric-set ids all change. Each identity hashes the repository code its stage imports … none is reused by a fresh run … Re-simulating an existing experiment is refused".
- v0.4.1 (2026-10-12), l.331: "Generation, simulation and metric identities track imported code. These changes can invalidate reuse".
- v0.5.0 (2026-11-19), the t038 regime: earlier schemas "are never matched for reuse; continuing such an experiment is refused with the `--new-experiment` advice" (run-identity reference l.42-45).
- Unreleased, l.60-75: "its path is part of the generation request, so a standalone simulate_system run is refused until generate_scenarios reruns"; "WF4 indicator sets republish once because the layout module is part of their identity".
- l.197: "existing preparations require one regeneration after this identity change" (CRLF fix).

Design effort (`dev/records/milestones/`):

```text
r12/wf3-simulation-identity-review: 29 files, ~180 k words; design v1..v6; started 2026-09-06, G2 2026-09-10; 18 agent dispatches (status.md)
r12/wf3-simulation-identity-design.md 21 k words; simulation-identity-intake.md 6 k words
post-r12/output-schema/review: 24 files, ~72 k words; design v1..v3; 2026-09-21; 9 dispatches (identity is a principal topic, not the only one)
t044 design: revision 2 after an external "redesign" verdict (.tmp/job/t049/t044-design.md)
```

Hashing also missed changes: `roadmap.md` (around l.1000) lists "Four cache defects shared one signature: the change is right, the tests pass, and the artifacts silently do not move". The four were unlisted `REDUCER_KERNEL` callees, stamping outside the hashed kernel, stage B without a hashed kernel, and `kernel_hash` being non-reproducible across processes for closures.

## 5. Costs not caused by hashing

The t044 Phase 5 audit (`.tmp/job/t049/t044-phase5-audit.md`) found that Snakemake 9.6.2 reschedules WF1 1.09 and 1.13 after any store-job rerun, even when the job keeps byte-identical `update()` outputs, and that checkout-path params (`data_catalog`, `driver`) rerun WF1 from another checkout.

The measured cost is about 39 s (1.09) plus 167 s (1.13) per forcing set on `test_local`. It is one fixture-scale benchmark, not a repeated trial, and the Wflow share grows with basin size and run length. This is mtime and path cost, and t048 owns it.

## 6. Size of the identity machinery

```text
wc -l content_identity method_revisions simulation_reuse reservation reservation_request reservation_context
      reservation_generation reservation_freeze collection_index catalog_identity simulation_code allocate
      series_identity data_reuse model_digest record_method_pins           -> 6 033 lines
16 identity/reservation/reuse/freshness test files                         -> 5 945 lines (of 86 944 test lines)
rg -l "hashlib|sha256|digest" blueearth_cst scripts --type py | wc -l      -> 102 files
```

These counts exclude the identity code embedded in `generation_plan.py`, `simulation_record.py`, `indicator_plan.py` and `delta_scenarios.py`.

## 7. Retained records hold values (decides the migration cost of option B)

No retained run outputs exist in either checkout's `test_case/test_local`, which has `config/` only. The check was therefore made on the writers:

- Simulation intent: `simulation_record.py:292-308` stores `documents` (settings, response request, model reference, environment) and `identity_projections` (settings, response request, preparation, method revision, key packages) as **values**, with `identity_digests` beside them.
- Collection intent: `generation_plan.py:560-603` stores `documents` and `identity_projections` (generation config with resolved seed, source inventory, key packages) as values.
- The source inventory holds data-content digests (`netcdf-content`), which are data identity, not settings.

Field-wise comparison of existing current-schema records therefore needs no rerun. Legacy `/2`/`/3` records also hold values but lack a method revision.
