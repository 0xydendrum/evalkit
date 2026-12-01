# Eval Kit report rule book: graphs

Rules for every Eval Kit HTML report (`evalkit/report.py`). A report that breaks a **MUST** rule is not done.
Section 9 is the checklist to sign off against.

Page order, top to bottom:

1. Header + run summary (the existing stat tiles)
2. **Overview radar**: every model, every category (section 3)
3. **Highlights**: exceptional finds, one line each (section 6)
4. **One section per category**, in run order (section 4)
5. Existing cross-cutting tables (overall, tokens per correct, throughput, model vs model, errors)
6. **Source index**: verifiable data, always last (section 7)

---

## 1. Library: Chart.js 4.6.2

- MUST use Chart.js **4.6.2** (release: https://github.com/chartjs/Chart.js/releases/tag/v4.6.2,
  npm `chart.js@4.6.2`). Pin that exact version; never a range or `latest`.
- MUST vendor the UMD build as `evalkit/vendor/chart.umd.min.js`, from `chart.js-4.6.2.tgz` → `package/dist/chart.umd.min.js`.
  Record its sha256 in `evalkit/vendor/CHARTJS.txt`.
- MUST inline that file into `report.html`, so a report opens offline from the Desktop folder. No CDN `<script src>`.
- Chart types: `radar` (overview), `bar` (category sections). Error bars come from a small inline plugin
  (draws the Wilson interval whisker per bar). No extra chart plugins or dependencies.
- MUST keep the existing "Table view" `<details>` under every chart. A canvas chart is invisible to screen readers.

## 2. Colour

### 2.1 Source: Wada combinations, cool families only

- Colours MUST come from Sanzo Wada, *A Dictionary of Color Combinations* (1933), already downloaded at
  `evalkit/data/wada_colors.json` (mattdesl/dictionary-of-colour-combinations, MIT).
- MUST use only combinations whose **every** colour falls in one of these families (OKLCH hue H, lightness L,
  chroma C, computed with `evalkit/vendor/validate_palette.py`):

  | Family | Rule |
  |---|---|
  | Green | C ≥ 0.03 and 130° ≤ H < 200° |
  | Blue | C ≥ 0.03 and 200° ≤ H < 268° |
  | Purple | C ≥ 0.03 and 268° ≤ H < 330° |
  | Pink | C ≥ 0.03 and (H ≥ 330° or H < 30°) and L ≥ 0.62 |

  Reds (pink-hue but L < 0.62), oranges, browns, yellows and neutrals (C < 0.03) are out. A combination with any
  one of those colours is out entirely.
- Qualifying combinations (24 of 348, computed 2026-11-25):
  **5, 15, 17, 20, 38, 43, 44, 49, 54, 64, 67, 74, 75, 77, 90, 92, 101, 105, 106, 116, 119, 128, 134, 227.**
  #17, #77 and #92 contain coral pinks (#da525d, #f58e84) right at the pink/red edge. They pass the rule; prefer
  other pinks when the validator allows.
- `evalkit/palette.py` MUST apply this filter before its search. It keeps its existing rules: validator checks per
  mode, light and dark selected separately, and slot *i* = the same model in both modes and in every chart.

### 2.2 Light gradients only

- Every filled mark (bar, radar area) MUST use a **light gradient**: one slot colour fading to a lighter tint of
  *the same colour*. Bars go from full colour at the value end to the colour mixed 40% toward the surface at
  the baseline. Radar areas use the colour at 0.18 alpha fading to 0.04.
- MUST NOT use multi-hue gradients, rainbow scales, or dark/heavy gradients. Lines, outlines and text stay solid.

### 2.3 Telling up to 8 models apart (measured limit)

These four families give only **4** colours (light mode) or **3** (dark mode) that stay distinct under the
validator's floor (normal-vision ΔE ≥ 15). Pinks and greens also collapse for protan/deutan readers (CVD ΔE 0.6).
So colour can never be the only cue. Every model MUST carry all four of:

1. **Slot colour**: 4 families × 2 tones. Slots 1-4 use the deep tone of pink, blue, green, purple (in that
   order); slots 5-8 the light tone of the same families, with a 1.5px outline in that family's deep tone.
   Lightness survives colour blindness, so deep vs light is the reliable split. Default table:

   | Slot | Family / tone | Light mode | Dark mode | Wada combo |
   |---|---|---|---|---|
   | 1 | Pink deep | #da525d | #da525d | 17 |
   | 2 | Blue deep | #0093a5 | #0093a5 | 227 |
   | 3 | Green deep | #1a7444 | #1a7444 | 38 |
   | 4 | Purple deep | #6450a1 | #a36aa5 | 116 / 64 |
   | 5 | Pink light | #f8b6ba | #f8b6ba | 43 |
   | 6 | Blue light | #a7d4e4 | #a7d4e4 | 49 |
   | 7 | Green light | #b5decc | #b5decc | 74 |
   | 8 | Purple light | #b5b1d8 | #b5b1d8 | 15 |

   Slots 1-4 pass `validate_palette.validate()` in both modes (checked 2026-11-25). Pink MUST sit next to blue
   only: pink beside green drops to CVD ΔE 3.6, pink beside dark-mode purple to normal ΔE 13.7. Light tones
   (5-8) are only 5.2 ΔE apart from each other; telling them apart depends on cues 2-4 below. That is expected,
   not a defect.
2. **Slot number** badge (①-⑧) next to the model name everywhere: legend, bars, boxes, index.
3. **Direct label**: model name on or beside the mark. No legend-only identification.
4. **Pattern**: radar lines get a distinct dash + point style per slot (solid/circle, dashed/triangle,
   dotted/rect, dash-dot/rectRot, repeated for 5-8 with hollow points). Light-tone bars (slots 5-8) get a
   diagonal hatch over the gradient.

## 3. Overview radar (top of report)

- One large radar: full content width, square, at least 560px tall on desktop.
- Axes = every category in the run, in run order. Value = accuracy % (correct / scored items).
- Scale MUST be fixed 0-100 with rings at 25/50/75. Never auto-scale; it exaggerates small gaps.
- Each model: slot-colour line, its dash + point style, light-gradient fill (2.2). Legend toggles models.
- Tooltip: `Model · Category · k/n (acc%) · 95% CI lo-hi`.
- Caption under it (fixed text): "Radar area is not a score. Compare models along each axis; each category's
  section below shows what the number is made of."
- Fewer than 3 categories: replace the radar with a grouped vertical bar chart (a radar needs ≥ 3 axes).

## 4. Category sections

One section per category, each a **long horizontal band**: full content width, its own card, stacked down the page.

### 4.1 Band header

Category label, the category's `blurb` from `run.json`, items per model, grader `version`, and the category leader
with its margin ("Leader: ③ Qwen3.8 27B, 12/15, +2 items over ①, p = 0.04").

### 4.2 Vertical bar chart

- One vertical bar per model, in **slot order** (never sorted by score, so a model is always in the same column).
  A rank badge on each bar shows its place.
- y = accuracy %, fixed 0-100. Wilson 95% whisker on every bar. Value label on top: `k/n`.
- Bars use the light gradient (2.2) and slot patterns (2.3).
- Clicking a bar opens the source index filtered to that model + category (7.4).

### 4.3 Model breakdown boxes: inside the bar's column

- Directly under the chart, one breakdown box per model, **in the same column as that model's bar**. The bar and
  its box form one vertical unit with a slot-colour top stripe.
- Layout: CSS grid `repeat(N, 1fr)` where N = models in this run (1-8). The chart and the box row share the same
  left gutter (the y-axis lives in a fixed-width gutter outside the columns), so every box sits under its bar.
- Room for 8: the grid is built for N ≤ 8. With fewer models each box takes `1fr` of the band, so **missing
  slots enlarge the boxes that are there** (4 models → each box twice the width it has at 8). Never leave
  empty placeholder slots.
- Under 720px wide, column alignment drops and boxes stack in slot order, each with its slot stripe and badge.

Box content, fixed order (omit a line only if its data does not exist, and say so):

1. **Score**: `k/n · acc% · 95% CI lo-hi · rank r of N`.
2. **Did well**: up to 3 sources/sub-skills where this model beat the field average by ≥ 10 points. Each shows
   `k/n` and links to its index items.
3. **Struggled**: up to 3 where it trailed the field average by ≥ 10 points. Same format.
4. **How it failed**: a small stacked bar of its non-correct items: wrong answer / unparseable or bad format /
   hit token limit / error / timeout, with counts.
5. **Cost**: output tokens per correct answer, mean seconds per item.
6. **Unique**: items only this model solved, and items only this model missed (counts, linked).

### 4.4 Writing the descriptions

- Text MUST be generated from the data by templates, never free-written. Every claim carries its number
  ("solved 5/5 AIME items; the field averaged 1.4/5").
- No adjective without a number behind it. No "strong"/"weak" without k/n.
- Sources with fewer than 5 items: write "too few items to judge (k/n)" instead of a strength or weakness.
- Every claim links to the source-index items it rests on (7.4).

### 4.5 Same score, different meaning

Two 10/15s can come from different items. When two models in a category have equal scores, **or** overlapping
Wilson intervals with McNemar p ≥ 0.05 on their shared items, the section MUST show a **"Same score, different
items"** strip for that pair:

- both right / only A right / only B right / both wrong (counts, each linked to the index), and
- the sources where they differ most (the per-source k/n of each).

This needs a per-category McNemar test; `summarize()` computes pairwise only over all items today.

## 5. Shared chart rules

- Fixed slot order and slot styling in every chart and table.
- Accuracy axes always 0-100. No dual axes, no 3D, no pie charts.
- Every number shown with its n. Errored items stay out of scores (current rule) and are counted in "How it failed".
- Theme: keep the report's light/dark tokens. Chart.js colours are read from the CSS variables at draw time and
  redrawn on theme toggle.
- Works at 400px: charts resize (`responsive: true`, `maintainAspectRatio: false` inside a sized box); the page
  body never scrolls sideways.

## 6. Exceptional finds

A find is exceptional only if it meets a trigger below (thresholds are constants in `report.py`). Each one gets:

- a callout inside its category section, marked with a ★ icon and the word "Notable" (never colour alone), and
- one line in the **Highlights** strip under the radar, linking to that callout.

Every find links to the source-index items that prove it.

| Trigger | Rule |
|---|---|
| Significant lead | Category leader beats the runner-up with McNemar p < 0.05 on shared items |
| Upset | A model ranks 1st in a category while ranking in the bottom half overall, or the reverse |
| Clean sweep / wipeout | 100% or 0% on a source with n ≥ 5 |
| Lone solver | An item exactly one model solved |
| Lone miss | An item every other model solved and this one missed |
| Efficiency outlier | Tokens per correct ≤ 0.5× the field median while accuracy is within the leader's CI |
| Reliability flag | Errors + timeouts ≥ 5% of a model's items in a category, or any retried item |
| Answer bias | On multiple choice (n_choices ≥ 4), one letter is > 50% of a model's answers |

Lone solver/miss items group per model ("① lone-solved 3 items") so 8 models don't flood the page.

## 7. Source index (bottom of the report)

An eval means nothing if a reader can't check it. The index MUST let anyone trace any number to the exact item,
prompt, answer and grader verdict.

### 7.1 Provenance card (first thing in the index)

Run id and start time; evalkit git sha (+ "dirty" if uncommitted changes); grader `version` per category;
dataset source and revision per source; per model: label, GGUF path, file size, **sha256**, quant, KV type,
server args, reasoning on/off; seed; Wada combination numbers used; Chart.js version + sha256; sha256 and row
count of `results.jsonl`; a copyable command that re-renders the report from the run folder.

### 7.2 Item ids and layout

- Stable id per item: `category/source/sample_id`, slugged for anchors (`#src-coding-humaneval-HumanEval-122`).
- Grouped category → source → item, each group collapsible with its counts.
- Collapsed row (one line): id, then one glyph per model in slot order: ✓ correct, ✗ wrong, ! error, ⏱ timeout
  (glyphs, not just colour).
- Expanded row: full prompt, full target, each model's full answer, verdict, grader reason, output/input
  tokens, seconds, retry flag.

### 7.3 Effortless to go through

- Sticky filter bar: text search (id, prompt, answer), model, outcome (all / disagreements / all wrong / errors /
  lone solver), category jump links. Counts update as filters change. Plain JS, no library.
- Index data is embedded once as `<script type="application/json">` and rows render on expand, so a big run
  stays fast.
- Back-to-top and back-to-section links on every group.

### 7.4 Everything links in

Every bar, box claim, "same score" count, and exceptional find links to the index pre-filtered to its items.
Every index row links back to its category section.

### 7.5 Raw data stays with the report

`run.json` and `results.jsonl` sit beside `report.html` in the run folder. The provenance card shows their sha256
and how to check them (`sha256sum results.jsonl`).

### 7.6 Known gap: fix before the index can pass

`evalkit/run.py:350-351` cuts `answer` and `target` to 120 characters and never saves the prompt. The run MUST
save the full prompt, answer and target, plus the grader's reason. Write them to a sidecar `items.jsonl` if that
keeps `results.jsonl` small. Until then, 7.2's "full" fields cannot be met.

## 8. What not to build

No chart-type picker, no export buttons, no custom colour themes, no animation beyond Chart.js defaults
(animation off under `prefers-reduced-motion`).

## 9. Sign-off checklist

- [ ] Chart.js 4.6.2 vendored, inlined, sha256 recorded; report opens with the network off
- [ ] Every series colour is from a qualifying cool-family Wada combination (2.1); `palette.py` validator passes
- [ ] All fills are same-hue light gradients
- [ ] Each model has slot colour + number badge + direct label + pattern, the same in every chart
- [ ] Radar first, 0-100 fixed, all models and categories
- [ ] One full-width band per category: vertical bars in slot order with CI whiskers; boxes in each bar's column
- [ ] With N < 8 models the boxes widen to fill the band; no empty slots
- [ ] Every box has score, did well, struggled, how it failed, cost, unique; every claim has k/n and an index link
- [ ] "Same score, different items" strip appears wherever its trigger fires
- [ ] Exceptional finds marked ★ Notable in their section and listed in Highlights, each linked to items
- [ ] Source index last: provenance card, stable ids, glyph rows, full prompt/answer/target, filters, links both ways
- [ ] Table view under every chart; works at 400px and in both themes
