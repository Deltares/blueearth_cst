---
title: Finalize the results catalogue viewer
type: todo-item
sequence: 70
status: backlog
area: figures
waiting_on: owner
waiting_for: review the new catalogue layout and approve landing
queue:
created: 2026-12-08
updated: 2026-12-25
---

> [!note] Overview
> **Problem** — The t024 catalogue (chapter tabs, Overview, Data/Workflows/Models pages, embedded response explorer) landed in c81f44db without a visual browser review; its guides may lag the final layout, and the Markdown unwrap was skipped.
>
> **Outcome** — The catalogue is reviewed on a representative run, its rendering and navigation work, and the user guide matches it.
>
> **Effort** — Medium. A browser review, the fixes it finds, and matching guides.
>
> **Risk** — Low. It changes layout and documentation, not results. Unknown: how many layout fixes the first browser review finds.

## Progress

- [ ] S1 Review the rendered Gabon-Ntoum catalogue (outputs/reports/catalogue.html) in a browser
- [ ] S2 Fix the layout and navigation issues found
- [ ] S3 Align docs/guide/outputs.md and the results guide with the final layout
- [ ] S4 Decide whether to redo the skipped Markdown unwrap
