---
title: "Permissive data reuse: admit data by checks, not hashes"
type: todo-item
sequence: 44
status: active
area: pipeline
queue:
created: 2026-11-29
updated: 2026-11-29
---

> [!note] Overview
> **Problem** — Historical climate stores and CMIP6 slices are keyed on exact polygon and code-closure hashes, so a Wflow resolution change or a plumbing edit re-extracts (3.5 h for the Ruhr case) and user-processed data cannot be admitted.
>
> **Outcome** — Reuse and admission decide on what can change values (source entry, method revision, key packages, settings) plus spatial/temporal coverage and data-contract checks; resolution changes re-extract nothing; user data enter through catalog entries and the same checks.
>
> **Size and unknowns** — Large; slice-equals-fresh guarantee per recipe and Snakemake rerun-trigger change are the main unknowns

## Progress

- [ ] Phase 0: policy and contracts in toolbox-run-identity.md and configuration.md; external review
- [ ] Phase 1: historical stores (revision, snapped-box coverage, mask rule, eobs_rain edge fix, catalog-route user data)
- [ ] Phase 2: CMIP6 raw slices and series keys
- [ ] Phase 3: WF3 content hash and map reference keys
- [ ] Phase 4: Snakemake rerun triggers without code
- [ ] Phase 5: delta-change factor contract and audit
