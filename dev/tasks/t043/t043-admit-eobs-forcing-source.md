---
title: Admit E-OBS as a precipitation and temperature/PET forcing source
type: todo-item
sequence: 43
status: backlog
area: climate
queue:
created: 2026-11-27
updated: 2026-11-27
branch: feat/t043
---

> [!note] Overview
> **Problem** — E-OBS is in the catalog but excluded since P3-2a, so European cases cannot select it for precipitation or for temperature and PET.
>
> **Outcome** — Any supported precipitation source can be combined with ERA5 or E-OBS temperature and PET through climate.forcings, end to end from WF0 to WF4.
>
> **Size and unknowns** — Medium-large. Unknown whether every non-default precipitation/companion combination already works beyond the controlled fixtures.

## Progress

Next: Read [brief.md](brief.md) and write the design checkpoint note.

- [ ] Confirm the design checkpoint in the brief.
- [ ] Implement, verify and land per the brief.

## Work location

- Session: `session-3`, branch `feat/t043` from `main` at `ea652324`.
- Next action: write `design.md` beside the brief and stop for acceptance.
