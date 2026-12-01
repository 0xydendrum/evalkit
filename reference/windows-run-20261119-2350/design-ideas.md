# Eval Lab: design ideas

Started 2026-11-19. Sources: an `/impeccable critique` of the 5-model report (two independent assessments: a design
review and the Impeccable detector plus a browser check) and the eval-lab metrics page. This file collects ideas; it is
not a spec. Pick from it, then build.

Palette data is in `palettes/`: Sanzo Wada's 159 colours / 348 combinations (`wada_colors.json`), the validated 5- and
6-model chart palettes, and `wada-combinations.html` to browse every combination (outlined = in use).

---

## Where the report stands (critique, 2026-11-19)
**Score: 17/40 (Poor)** on Nielsen's 10 heuristics. The page is honest about uncertainty (Wilson whiskers, McNemar, a
table view for each chart), but it reads like a generic dashboard and buries the answer.

Fixed the same day:
- **(P0)** The by-source table repeated every source under every category (120 rows of duplicated numbers). It now
  lists each category's own sources.
- **(P1)** "No errors." could show while errors existed, because only the last model decided it.

Still open, by priority:
1. **(P1) The headline overclaims.** "Top model 69.4%" crowns a model the stats can't separate from the next two
   (p = 0.56, 0.86). Replace it with significance tiers, and apply Holm correction to the pairwise table.
2. **(P2) Phone layout.** SVG text in an 800-unit viewBox shrinks to about 4-5 px at 390 px wide. The detector flags
   11px chart text, prose lines of about 154 characters (needs a ~70ch cap), and cramped table cells (5-7px padding;
   minor).
3. **(P2) Tooltips and accessibility.** The tooltip is positioned from clientX/Y but is `absolute`, so it drifts after
   scrolling. Bars have no aria-labels, the SVGs have no titles, and a model's colour changes between light and dark.
4. **No answer first.** Every section has the same weight; 4 of 8 cognitive-load checks fail.

## Ideas for v2 (16 categories × 6 models)
1. **A verdict sentence and tier strip at the top**, generated from Holm-adjusted McNemar results, e.g. "No clear
   winner overall: 12B, 35B-A3B and 26B-A4B are statistically tied; E2B trails every model." The page's first job is
   the answer it can actually defend.
2. **A Cleveland dot plot instead of 96 grouped bars.** One row per category, 6 Wada-coloured dots with CI lines on one
   shared 0-100% axis. Sort rows by how well the category separates the models, and grey out saturated categories
   (uses M4 benchmark health).
3. **A "Is the gap real?" marker per category:** leader vs runner-up McNemar, filled dot = significant, hollow = not.
4. **A Pareto chart of accuracy vs cost** (tokens per correct, or seconds per correct) with CI crosshairs and the
   frontier line. It merges two bar charts into the decision you actually make: which model is worth running.
5. **A 6×6 triangle matrix for the 15 model pairs.** The difference in each cell, a neutral ramp by adjusted p (not
   series colours), and clicking a cell lists the questions where the two models disagreed.
6. **Linked highlighting.** Hovering or focusing a legend chip dims every other model in every chart.
7. **One "eval dossier" page** merging the report and metrics pages, with a sticky section nav: Results / Is it real?
   / Cost / Calibration / Contamination / Benchmark health. Use the metrics page's question-style headings everywhere,
   show the category blurbs inline, and end with a reproducibility footer (commit, preregistration, run id, seeds).
   That makes each run one .html.
8. **Editorial type that nods to the 1933 book.** A serif display face for headings, tabular mono for numbers, and the
   Wada combinations actually used shown as swatches in a colophon. Add a print / PDF mode for portfolio use.

## Ideas for the game-style puzzle categories (coming next)
- A **board strip** per game in the report: an inline mini-render of one puzzle (grid maze, Sokoban room, Nim heaps),
  with each model's answer drawn over it. A chart can't show *how* a model failed; the board can.
- A **colour per game family** taken from one Wada combination not used by the model palette, so games stay visually
  separate from model identity.

## Palette rules to keep
- Every chart colour traces to a numbered Wada combination; check with `evalkit/palette.py` (vendored data-viz
  validator: lightness band, chroma, colour-blind separation, contrast). Light and dark are searched separately.
- **Open question from the critique:** a model's hue changes between themes (slot 2 is Blue Violet in light, Aconite
  Violet in dark). Option: search for one hue per slot that passes in both modes, even at a little less separation.
- Magnitude ramps (heatmaps, solve counts) use one neutral ink ramp, never a model colour; signed values use two
  hues around a neutral middle.

## Decisions (2026-11-19, after the critique)
- **Priority: answer first.** A verdict sentence, significance tiers, Holm-corrected pairs and a "gap real?" marker per
  category come before anything else.
- **Audience: both, layered.** The decision on top for running the lab; the rigour below for reviewers (tests,
  preregistration, reproducibility footer, Wada colophon).
- **Scope: the full dossier redesign.** One merged .html per run (report + metrics), linked highlighting, editorial
  type, print mode, phone layout, accessibility fixes, one hue per model in both themes. Built through
  `/impeccable` (product context first, then the new visual world).

Action order:
1. `/impeccable clarify`: verdict + tiers + Holm + Diff labelled "A − B" + inline definitions.
2. `/impeccable shape`, then new work: the merged dossier layout (sticky nav, question-style sections, dot plot,
   Pareto chart, pair matrix, board strips for the game puzzles).
3. `/impeccable typeset` + `/impeccable colorize`: editorial serif and mono, Wada colophon, one hue per model.
4. `/impeccable adapt`: phone layout.
5. `/impeccable harden` + `/impeccable audit`: error drill-down, aria-labels, tooltip positioning, print mode.
6. `/impeccable polish`.

## Open questions
1. Who is the first screen for: you deciding what to run tomorrow, or a hiring manager judging rigour?
2. With about ±20-point CIs at 20 items per category, should the page lead with per-category accuracy at all, or only
   with what it can actually tell apart?
3. Should the dossier keep a dark-first look (the machine default) or lead with the printed-page light theme?
