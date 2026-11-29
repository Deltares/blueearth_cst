# t049 assessment: abandon the hash-based identity system?

Status: assessment for an owner decision, 2026-11-29. Read-only; nothing was changed in code, tests or configuration. The evidence and commands are in [evidence.md](evidence.md).

## Summary

1. **Keep hashing where it is cheap and ordinary; stop letting hashes decide.** Keep data-file checksums for integrity and the deterministic WF3 `auto` seed. Replace the opaque deciding digests (`collection_id`, `simulation_id`, `indicator_set_id`) with field-by-field comparison of the values the records already store. Demote the blocking method-revision pin guard to an advisory report.
2. **Cost evidence.** There were three identity regimes in about 9 weeks: code-inventory (v0.3/v0.4), method-revision pins (t038) and value-only keys (t044). The first two re-keys refused existing experiments; t044 re-keys stores and collections once. In the 26-day visible history, 47 of 436 commits (11 %) went to identity. There were 64 pin re-records with 63 "no numerical change" and one deliberate bump. The r12 identity design review ran to about 180 k words, and identity was one principal topic of a further 72 k-word review.
3. **Benefit evidence.** The guarantees users rely on are real: experiments never mix generator or model versions, continuation is safe, indicator sets are immutable, and caches are correct. None of them requires a digest to be the decision key, because the intents already carry the compared values.
4. **Not every cost is a hash cost.** Part of the trouble is Snakemake's mtime cascade and checkout-path params in WF1 (t044 audit, t048). No identity option removes that; option C would widen it.
5. **Smallest first step.** Make every reuse refusal name the differing field, using the walker that `compare_request` already has. This involves no schema change and no re-key, and it is disjoint from the t044 landing.

## 1. Inventory

Classes:

- **D** — deciding (reuse, refusal or naming).
- **S** — seed derivation.
- **I** — integrity (detects corruption, partial writes or mid-run change).
- **P** — provenance only.

Line anchors are to `main` unless marked t044.

| # | Hash / record | Computed at | Covers | Decides | Consumers | Class |
|---|---|---|---|---|---|---|
| 1 | Stochastic `collection_id` (`scenario-collection-intent/4`) | `content_identity.py:571`, `generation_plan.py:603` | Scenario spec and semantics, method revision, run-ID capacity, generation config incl. resolved seed, source inventory (#13), key packages | Reuse a ready set or create one (`generation_plan.py:755-778`). A near miss silently creates `<name>-2` (`collection_index.py:95`). Names the `_engine` segment. | WF3, #4, reservations | D |
| 2 | Delta `collection_id` | `delta_scenarios.py:1188`, `:1264` | Intent without provenance: settings, input file hashes, factor values, revision, packages | As #1 | WF3 delta, #4 | D |
| 3 | Automatic seed (`generation-seed-material/3`) | `content_identity.py:479`, `:564` | Realizations, window, perturbations, water year, revision, source content (#13), generator projection | Realization values when `seed: auto` (the starter template's default; test seeds are literal `123`) | WF3 | S |
| 4 | `simulation_id` (`simulation-intent/3`) | `simulation_record.py:103` | Collection id and revision, run IDs, model digest (#8), simulator, settings, response request, preparation, revision, key packages | Continuation refusal (`simulation_reuse.py:11-16`, `simulation_record.py:629`, `:636`), with **no field named**. Also the creator-archive key (`simulation_id[:12]`). | WF4 | D |
| 5 | `indicator_set_id` (`indicator-set-identity/6`) | `indicator_plan.py:670`, `:866` | Simulation id, response identity, declarations and revision, key packages, groups, references | New immutable set versus reuse; folder `_engine/indicator_sets/<id>` | WF4 indicators, named views | D |
| 6 | Method-revision pin (closure digest) | `method_revisions.py:127`; `method_revisions.json` | Static import closure of each producer: 24, 11, 38, 63 and 15 files (t044) | Start-up refusal (`MethodPinMismatch`) and test failure (`tests/test_method_pins.py`) | WF3, WF4, store jobs (t044) | D |
| 7 | Experiment request (`experiment-request/3`) | `reservation.py:451` | Field-wise canonical comparison of catalog bindings, generation and simulation requests; closed field classification (`reservation_request.py:313`, `:371`) | Refuses the **first differing field, named** | WF3/WF4 admission | D (already a manifest) |
| 8 | Model digest | `model_digest.py:168` | TOML plus every file it points at | Input to #4; refuses a changed live model | WF4 | D |
| 9 | WF1 rebuild record (D19) | `build_wflow_model.py:475` | Build-step values plus digests of spatial maps and registry | Refuses a rebuild with changed settings, naming the steps | WF1 | D (field-wise) |
| 10 | Historical-store extraction record | `data_reuse.py:46` | main: code-closure digest and polygon hash. t044: revision and bindings (`data_reuse.py:53`). | Cross-project and sibling store reuse | WF0/1/3 | D |
| 11 | WF2 raw/series digests, `kernel_hash` | `series_identity.py:793`, `:836`, `:369`, `:897`, `:1044` | Entry identity, polygon (raw on main; dropped in t044), reducer bytecode, **`pixi.lock`** (`:456`) | Cache hit; consumer refusal on mismatch | WF2, delta | D |
| 12 | WF0 map preparation identity | `map_preparation.py:401-475` | main: code bytes (`:474`), environment and locks (`:267`), catalog file bytes. t044: bindings and key packages. | Re-preparation; read gating | WF0/WF1 maps | D |
| 13 | `netcdf_content_sha256` | `content_identity.py:415` | Arrays and attributes; `/1` includes region labels, `/2` (t044) excludes them | Feeds #1 and #3 | WF3 | D (indirect) |
| 14 | Snakemake rerun triggers | Snakemake | mtime, params, input set, `shell:` code, software env; `script:` by mtime only; metadata per working directory | Rerun (never refusal) | All rules | D (engine) |
| 15 | `collection_revision_v2` | `content_identity.py:610` | Bytes of the published lookups, series and date products | Integrity of the published set; also an input to #4 | WF4 | I |
| 16 | Response inventory, batch staging, shared orography, indicator artifacts | `response_inventory.py:222`, `batch_staging.py:16`, `shared_orography.py:54`, `indicator_artifacts.py:245-258` | File hashes, sizes, coverage | Readiness, retry reuse of staged runs, corruption detection | WF4 | I |
| 17 | Config archives, result bundles, `generation_inputs/<hash>/`, `historical_forcing.json`, `historical_runs.execution_inputs` (`historical_runs.py:49`) | `workflow_config_snapshot.py:37`, `result_bundle.py:66` | Source bytes | Integrity; content-addressed copies; comparison gating | All | I |
| 18 | Code inventories, full stage environment, `toolbox_identity`, invocation records | `content_identity.py:84`, `:152`; `provenance.py` | Code bytes, locks, commit | Nothing (since t038 and t044) | Readers, audit | P |

The deciding layer is #1–#13. Of these, #7 and #9 already compare named fields. #1, #2, #4, #5, #10, #11 and #12 compare digests of fields whose values are stored beside them, so the digest adds no information, only opacity.

## 2. Cost evidence

**Range.** Commit history before 2026-11-03 is one squash commit (`f9b197f3`). The commit counts below cover 26 days. Earlier cost comes from the CHANGELOG and the design records.

**Three regimes, each a breaking re-key.**

| Regime | When | What it keyed on | Effect on retained work |
|---|---|---|---|
| Code inventory | v0.3.0 2026-10-01; v0.4.0 10-10; v0.4.1 10-12 | Every repository file each stage imports, plus the full environment | "ids all change … none is reused … Re-simulating an existing experiment is refused" (`CHANGELOG.md:382-388`) |
| Method-revision pins (t038) | 2026-11-16/17, 8 commits | Hand-bumped revision guarded by a closure pin, plus key packages | Earlier schemas "never matched for reuse; continuing … is refused" (`toolbox-run-identity.md:42-45`) |
| Value-only keys (t044) | 2026-11-29, 25 commits on the branch | Resolved bindings, revision, coverage; labels and polygons as provenance | `netcdf-content/2`, `generation-sources-identity/4` and `climate-store-record/3` re-key stores and collections once; follow-ups t045–t048 |

**Design effort.**

- r12 simulation identity (2026-09-06 to 09-10): six design versions, 29 review files, about 180 k words, 18 agent dispatches.
- Output-schema contract (2026-09-21): three versions, about 72 k words, with identity as a principal topic.
- t044: two revisions after an external "redesign" verdict.

**Visible-range counts** (evidence §1–3):

- 47 of 436 non-merge commits on main (11 %) are hand-verified identity work: 32 substantive and 15 that only re-recorded pins.
- 38 pin commits and 64 producer re-records: 63 `no-numerical-change` and 1 `bump`. The bump was t044's deliberate footprint change, so the four t038 producers were never bumped.
- Re-record causes were configuration renames (t037), console messages, catalog plumbing and opt-in routes. For example, a delta route re-recorded the 63-file indicator closure.
- 13 version increments of deciding schema families on main in 26 days, three more on t044. Legacy read branches persist (`reservation.py:454-511`, `content_identity.py:531-535`).

**Representative failures.**

| Kind | Examples |
|---|---|
| False invalidation | Line endings (`67eb0870`; "existing preparations require one regeneration", `CHANGELOG.md:197`); a layout module in the indicator identity ("indicator sets republish once", `CHANGELOG.md:75`); a renamed defaults file refusing WF4 (`CHANGELOG.md:67`); a newly existing catalog root refusing an experiment (`catalog_identity.py:36-44`); the import-closure leak `9cb7b5bc` |
| Over-strict reuse | `8598f828`, `2ec2a485`, `f72e956f`, `58c62ebd` |
| Missed changes | Four WF2 cache defects where "the tests pass, and the artifacts silently do not move", including `kernel_hash` being non-reproducible across processes (`dev/records/milestones/roadmap.md:1001-1004`). Hashing code does not by itself guarantee freshness. |
| Opacity | `check_simulation_reuse` says only "simulation inputs changed" (`simulation_reuse.py:15`). A collection that differs in one field silently becomes `<name>-2`. |

**Maintenance surface.** About 6.0 k lines of identity-specific modules and 5.9 k lines in 16 test files. This excludes identity code embedded in `generation_plan.py`, `simulation_record.py`, `indicator_plan.py` and `delta_scenarios.py`.

**Mechanism behind the churn.** A hash forces a *policy correction* into a *re-key*. Moving one field from "decides" to "provenance" changes every digest, so it needs a new schema version, a legacy reader branch and the refusal of retained work. The three regimes are three such corrections, and t044's own policy (keys are what can change values) is still being applied piecemeal.

**Not hash cost.** The t044 audit attributes the WF1 1.09/1.13 rerun cascade to Snakemake mtime propagation and checkout-path params: about 39 s + 167 s per forcing set on `test_local`, a single fixture-scale benchmark whose Wflow share grows with basin size. t048 owns it and no option below removes it.

## 3. Benefit evidence

| Guarantee | Delivered today by | Relied on by | Simpler mechanism? |
|---|---|---|---|
| WF3 `auto` seed: same inputs give the same realizations, changed data give new ones | #3 | Starter template (`seed: auto`) | Keep. Deriving a seed by hashing is ordinary and established; its trouble was its inputs (labels in `netcdf-content/1`), fixed by t044 phase 3. |
| No mixing of generator or model versions in one experiment | #4 via `collection_id` and model digest; #7 carries the generator revision | WF4 results, response surfaces | Yes. A named-field comparison of the recorded collection name, collection revision, model digest and method revisions. #7 already does this for requests. |
| Safe WF4 continuation | #7 (named) **and** #4 (opaque): a double guard | `--new-experiment` workflow | Yes. The values are stored (`simulation_record.py:292-308`). Compare `identity_projections` field-wise and drop the equality on `simulation_id`. |
| Immutable indicator sets | Write-once publication, ready markers and #16 hashes; #5 only names the folder | Named views, comparisons | Yes. Immutability does not come from #5. Keep the folder key and decide reuse by comparing the request. |
| Cache correctness (stores, WF2) | #10, #11, #12 | Every run | Content keys on *value-affecting* inputs are established practice. The remaining defect is keying on non-value inputs (`pixi.lock` in #11 on main; code and locks in #12 on main). |
| Code edits do not silently change retained results | #6 blocking guard | Developers | Partly. Authors recorded 63 of 64 records as value-neutral; one diff was spot-checked (`9560b855`, a value-neutral refactor) and the rest were not audited. Its benefit, forcing a decision on every edit, cannot be observed from the history. An advisory report keeps the prompt without the stop. |
| Integrity of retained files | #15–#17 | Readers, retries, bundles | Keep. Checksums are established practice and cheap. |

What Snakemake itself guarantees: within one working directory, reruns are driven by mtime, params, input set, `shell:` code and software environment. It does not reuse across projects, it does not refuse (it reruns and overwrites), and its `.snakemake` metadata does not travel with a copied project. It cannot by itself keep an experiment from mixing settings.

## 4. Alternatives

| | A. Identities plus t044 policy everywhere | B. Explicit manifests and named folders | C. No computed identity | **D. Manifest decisions, hashes for integrity (recommended)** |
|---|---|---|---|---|
| Keeps | All digests, the pin guard | Values compared field-wise; method revision; data digests | User names, Snakemake freshness, data contracts | Values compared field-wise (closed classification, unclassified refused, as #7); method revision as data; #3 seed; #13, #15–#17 hashes; digest folder keys under `_engine/` |
| Drops | Non-value inputs (`pixi.lock` in #11, code and locks in #12) | Digest-named folders | All enforcement; provenance only | Equality on `collection_id`, `simulation_id`, `indicator_set_id` and the #10–#12 digests as decisions; the blocking pin guard (now advisory) |
| WF3 seed | Unchanged | Unchanged (hash of the manifest) | Literal seed only, or `auto` from settings without data content | Unchanged |
| Continuation | Opaque refusal | Named refusal | Snakemake reruns; silent mixing possible | Named refusal; one guard instead of two |
| Reservations | Unchanged | Unchanged (already field-wise) | Become plain names | Unchanged; later merge #7 with the WF4 manifest |
| WF2 caches | Re-key once (drop `pixi.lock`) | Field-compare components | Snakemake within the project; cross-project only via contracts | As A, with the decision on stored components |
| Existing projects | One more re-key refuses current experiments unless dual-read | Comparison of current records works without a rerun; the folder layout migration is cost without benefit | Readable; continuation semantics change | Current `/3`/`/4` records stay continuable (values stored); legacy `/2`/`/3` stay refused (no revision) |
| Migration cost | About 1 day | About 3–4 days, including the layout migration | About 3 days plus re-documenting the guarantees | About 2.5 days (§6) |
| Risk | Low; churn continues (pins, re-keys) | Medium (layout) | **High**: silent mixed experiments; contradicts "never combine simulations" (`saved-results.md`) | Medium-low: a missed revision bump or a misclassified field (mitigated below) |

Option B's folder renames buy nothing. The digest-named folders already sit under machine-only `_engine/`, and user-facing names already exist: collection names, `<base>_NN` experiments and named indicator views (`toolbox-architecture.md`, "Store each file once"). D is B without that migration, plus A's cache cleanup.

## 5. Recommendation

Adopt **D**, in stages, after t044 lands.

**Reasons.**

1. It ends the re-key cycle. Reclassifying a field becomes an edit to a table, not a schema bump that refuses retained work. This is the mechanism behind all three regimes. There is one exception: under `seed: auto`, membership of the seed material changes the realizations by construction. That projection must stay frozen and versioned.
2. It follows the owner's rules. It is permissive where a difference cannot change results, admission is by features and values, it is the simpler option (it removes the double guard and the digest-of-digests layering in `identity_digests`), and it adds no dependency.
3. It keeps every guarantee in §3, and refusals name the cause, as #7 and D19 already do.
4. It is cheap to migrate, because current records already store the values.

**Practice labels.**

| Label | What it covers |
|---|---|
| Established | Integrity checksums; seed derivation by hashing; caches keyed on value-affecting inputs; provenance recorded beside outputs |
| Common | Field-wise manifest comparison with named differences (configuration diffing) |
| Local invention (no external evidence assessed) | Import-closure pins and the bytecode `kernel_hash` |
| Speculative | The size of future churn reduction, and how often a missed bump would occur without a blocking guard |

**Mitigations for D's risks.**

- Keep `record_method_pins.py --check` as a non-blocking report in tests or CI that lists each changed closure file.
- State bump-or-not in the commit message.
- Keep the closed field classification, so a new field refuses until it is classified.

**What would overturn this.**

- Evidence, from pre-squash history or private notes, that the blocking guard caught real unintended value changes. In that case keep it blocking (decision 2b).
- A requirement to verify identity without trusting stored values. Hash consistency already does not prove authenticity (`saved-results.md`), so this seems unlikely.

## Owner decisions

1. **Direction:** D (recommended), A or C. What a user would see under D:

   ```text
   today: SimulationFrozenError: simulation inputs changed; use a new experiment name
   D:     simulation differs at preparation.forcing.recipe: 'era5' -> 'eobs';
          use the retained inputs or --new-experiment
   ```

   The message names the first compared field that differs, in the same form as `compare_request` (`reservation.py:523`). The field path is illustrative.

2. **Pin guard:** (a) remove; (b) advisory (recommended); (c) keep blocking.
   - Under (b), the `--check` closure report is printed in the landing-gate output, and each commit that edits a closure states "bump" or "no numerical change" in its message. `method_revision()` stops refusing to start.
   - In a solo repository, (b) converges on (a) if nobody reads the report. Choose (c) if that is the expected outcome.
3. **Folder keys:** keep digest segments under `_engine/` (recommended), or rename to names (B's layout migration).

   ```text
   D (unchanged layout)                            B (renamed)
   scenarios/stochastic-1991-2020/                 scenarios/stochastic-1991-2020/
     _engine/collection.json  (id recorded)          _engine/collection.json
   experiments/ruhr_01/_engine/                    experiments/ruhr_01/_engine/
     indicator_sets/3f9c1a…/   <- machine key        indicator_sets/ruhr_01-set-02/
   experiments/ruhr_01/results/indicator_sets/     (same)
     default/                  <- user-facing name
   ```
4. **Legacy records** (`/2`, `/3` without a revision): keep refused (recommended), or admit when every value field matches.
5. **WF2 series key:** replace `pixi.lock` with key packages. This causes a one-time local re-reduction and no download.
6. **Independent review before stage 2.** design-exploration's independent-challenge condition applies, because this is expensive to reverse. It was not done here, since the brief forbids further agents.

## 6. Staged plan

Durations are rough agent-time estimates for one implementation writer.

| Stage | Commits | Lands | Duration | Collides with t044? |
|---|---|---|---|---|
| 1 | 2 | A shared named-field diff, the `compare_request` walker lifted into a small helper. Used in `check_simulation_reuse` and the `freeze_simulation_v2` refusals. Messages only; no schema change. | 2–3 h | No (`simulation_reuse.py`, `simulation_record.py`, `reservation.py` are untouched by t044) |
| 2 | 3–4 | WF4 continuation, collection reuse and indicator reuse decided by comparing `identity_projections` against a per-product compared/provenance table. Ids stay recorded and keep naming `_engine` folders. A collection near miss reports its differing fields before creating `-2`. | 1–1.5 d | After t044 (`generation_plan.py`) |
| 3 | 1–2 | Pin guard advisory: `method_revision()` stops raising; `--check` reports; run-identity reference updated | 2–3 h | After t044 (`method_revisions.py`) |
| 4 | 2 | Caches on the value-key policy: WF2 series use key packages instead of `pixi.lock`; the #10–#12 decisions on stored components | 0.5 d | After t044 (`series_identity.py`, `map_preparation.py`) |
| 5 | 1 | Docs: `toolbox-run-identity.md`, `saved-results.md`, CHANGELOG migration note | 2 h | — |

The WF1 cascade (t048) stays separate.

## Limitations

- Commit evidence covers 26 days. Earlier cost is inferred from the CHANGELOG and records.
- Classifier counts are hand-verified, but the boundary between "identity work" and "feature work that touched identity" is a judgement.
- No retained run outputs were available, so the claim that records store values rests on the writers' code, not on inspected files.
- The cascade timings are one fixture benchmark.
- Skill references read: `workflow-contract.md`, `reproducibility.md`, `fingerprint-policy.md`, `incident-evidence.md`, `performance-diagnosis.md`, `rule-design.md`.
- Skill references not read (their conditions did not apply): snakemake `layout-config.md`, `deployment-runners.md` and `testing-review.md`; design-exploration `decision-log.md`.
- design-exploration `independent-challenge.md` was triggered and read. Its procedure has the owner agree the framing (the selected option and the smallest alternative) before one independent reviewer pass. That pass was not performed, because no further agents are allowed, and this self-review is not an independent challenge. See decision 6.
