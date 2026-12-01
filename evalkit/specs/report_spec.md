# Spec: `evalkit/report.py` — eval results -> one self-contained HTML report with SVG charts

Pure Python standard library only (json, math, html, pathlib, itertools, datetime). No third-party packages.
The HTML must make NO external requests: no CDN scripts, no web fonts, no images by URL. Inline CSS + inline SVG + one small inline `<script>`.

## Public API
- `wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]` — Wilson score 95% interval for k successes of n, as fractions 0..1. `n == 0` -> `(0.0, 0.0)`.
- `mcnemar_p(b: int, c: int) -> float` — exact two-sided McNemar p from discordant counts b, c: `n=b+c; if n==0: 1.0; p = min(1, 2*sum(comb(n,i) for i in range(min(b,c)+1)) / 2**n)`.
- `load(run_dir) -> (run: dict, rows: list[dict])` — reads `run_dir/run.json` and `run_dir/results.jsonl`.
- `summarize(run, rows) -> dict` — all numbers the page shows (see Metrics). Must be deterministic.
- `render(run_dir) -> pathlib.Path` — writes `run_dir/report.html` and returns its path.
- `if __name__ == "__main__":` render `sys.argv[1]` and print the path.

## Inputs
`results.jsonl`, one JSON object per line (one per question asked):
```
{"model": "gemma-12b", "category": "coding", "source": "humaneval", "sample_id": "HumanEval/3",
 "correct": true, "output_tokens": 212, "input_tokens": 140, "time_s": 3.1, "error": null}
```
`correct` is `true`/`false`, or `null` when the sample errored (then `error` is a string). Such rows count as errors, not as wrong answers, and are excluded from accuracy.

`run.json`:
```
{"run_id": "20261119-0130", "started": "...", "finished": "...", "length": "quick", "reasoning": "direct",
 "items_per_category": 20,
 "models": [{"key": "gemma-12b", "label": "Gemma 4 12B Q4_K_M", "wall_s": 412.0}, ...],      # display order = this order
 "categories": [{"key": "coding", "label": "Coding", "blurb": "..."}, ...],                    # display order = this order
 "sources": {"humaneval": "HumanEval", ...},                                                     # source key -> label
 "palette": {"light": {"surface": "#fcfcfb", "colors": ["#006eb8", ...], "names": ["Blue", ...], "wada_combinations": [257, 322]},
             "dark":  {"surface": "#1a1a19", "colors": [...], "names": [...], "wada_combinations": [...]}}}
```
Model i (in `run["models"]` order) uses `palette.light.colors[i]` in light mode and `palette.dark.colors[i]` in dark mode. Never pick colours any other way.

## Metrics (`summarize`)
For each model and category: n (scored rows), k (correct), accuracy k/n, Wilson low/high, errors (rows with correct null).
Per model overall: pooled k/n over all its scored rows + Wilson interval; total output tokens; mean output tokens per item;
output tokens per correct answer (total output tokens / k, or None if k == 0); throughput = total output tokens / wall_s (None if wall_s missing or 0).
Per model and source: n, k, accuracy.
Pairwise, for every pair of models (in display order): items both answered (same category+source+sample_id, both correct not null);
b = items only model A got right, c = only model B got right; accuracy difference A minus B on those shared items, in points; `mcnemar_p(b, c)`.

## Page structure (in this order)
1. `<h1>` "Eval report" + a muted line: run id, finished time, length tier, reasoning mode, items per category.
2. Stat tiles row (4 tiles, label above value): "Top model" (label of the model with the highest overall accuracy, value = its accuracy %), "Questions asked" (total rows), "Output tokens" (sum, compact: 12.9K), "Wall time" (sum of wall_s as e.g. "1 h 05 min" or "7 min").
3. Legend row (always present when 2+ models): a 12x12 rounded swatch (fill = model colour var) + model label in normal text colour, for each model.
4. Chart "Accuracy by category" — grouped vertical bars. x = categories in display order; within each category one bar per model in display order. y = 0..100 %, gridlines at 0/25/50/75/100 with tick labels. Each bar: width min(24px, available), 2px gap between adjacent bars in a group, top corners rounded 4px, bottom square, grows from the 0 baseline. A 1px whisker line (muted ink colour) from Wilson low to high, with 6px caps. Category labels under each group. Each bar is focusable (`tabindex="0"`) and carries `data-tip` text: "<model> · <category>: <k>/<n> correct (<acc>%, 95% CI <lo>–<hi>%)".
5. Chart "Overall accuracy" — horizontal bars, one per model (display order), label left, value % at the bar tip in text colour, whisker for the Wilson interval.
6. Chart "Output tokens per correct answer (lower is better)" — horizontal bars per model, value at tip.
7. Chart "Throughput (output tokens/sec)" — horizontal bars per model, value at tip; omit models with None and say "not measured".
8. Under EVERY chart: `<details><summary>Table view</summary><table>...</table></details>` with the same numbers.
9. Section "By source": table rows = sources (category, source label), columns = models, cells "k/n (acc%)".
10. Section "Model vs model": table of pairs: A, B, shared items, A-only right (b), B-only right (c), difference in points, McNemar p (3 significant digits). Note under it: "p < 0.05 means the difference is unlikely to be chance on these items."
11. Section "Errors": count per model and category; if none, the text "No errors."
12. Footer "Method": how accuracy and intervals are computed (Wilson 95%), that errors are excluded, that every model got identical items, and the palette note: "Series colours: Sanzo Wada, A Dictionary of Color Combinations (1933), combinations #<light combos> (light) and #<dark combos> (dark): <names>. Checked for colour-blind separation, lightness and contrast."

## Chart and style rules (mandatory)
- SVG uses `viewBox` and `width="100%"` so it scales; no fixed pixel width on the page. Container sizes include the x-axis labels (no clipping, no inner scrollbars).
- Gridlines and axes: 1px solid, a grid colour one step off the surface; never dashed.
- Marks use the series colour via CSS variables: in CSS define `--s0 .. --sN` per theme, and SVG marks use `fill="var(--s0)"` etc. Text (labels, values, legend, ticks) NEVER uses a series colour: use `--ink` (primary), `--ink2` (secondary), `--muted`.
- Themes: `:root` holds light tokens (surface from palette.light.surface, ink #1d1d1b, ink2 #4a4a46, muted #6b6b66, grid #e6e6e1, card #ffffff). Dark tokens (surface palette.dark.surface, ink #ececea, ink2 #c9c9c4, muted #a3a39d, grid #34342f, card #222220) apply under `@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {...} }` AND under `:root[data-theme="dark"] {...}`. `body` gets an explicit background (var(--surface)) and colour (var(--ink)).
- A small toggle button top-right cycles theme auto -> light -> dark by setting `document.documentElement.dataset.theme` (remove the attribute for auto).
- Font: `system-ui, -apple-system, "Segoe UI", sans-serif`. Page max-width 1100px, 16px side padding, works at 375px wide (charts scale, tables scroll horizontally inside their own wrapper).
- Numbers in tables use `font-variant-numeric: tabular-nums`; stat-tile values do not.
- Tooltip: one absolutely positioned `<div id="tip">` (card background, 1px grid border, 6px radius, small shadow), shown on `mouseover`/`focusin` of any element with `data-tip`, positioned near the pointer/element, hidden on `mouseout`/`focusout`. Values must never be reachable ONLY through the tooltip (the table views carry them).
- Escape every piece of text inserted into HTML with `html.escape`.
- Percentages shown with 1 decimal place.
