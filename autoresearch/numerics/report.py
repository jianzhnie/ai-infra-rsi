# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# docs/skill-catalog.md file.

"""Render an offline, self-contained activation comparison report."""

import html
import math
from collections import Counter
from collections.abc import Iterator

from .logs import STAT_FIELDS
from .matching import DIFF_THRESHOLD


def _diff_style(error: float | None) -> str:
    if error is None or error <= DIFF_THRESHOLD:
        return ""
    intensity = min(
        1.0, math.log10(error / DIFF_THRESHOLD) / math.log10(0.1 / DIFF_THRESHOLD)
    )
    red = int(220 + 28 * intensity)
    other = int(220 - 140 * intensity)
    return (
        f' style="color: rgb({red},{other},{other});'
        f' background: rgba(248,80,80,{intensity * 0.15:.2f}); font-weight: bold"'
    )


def _format_hash_values(val_str: str, prod_str: str) -> str:
    if not val_str:
        return ""
    vals = [v.strip() for v in val_str.split(",")]
    prods = [p.strip() for p in prod_str.split(";")] if prod_str else []
    parts: list[str] = []
    for i, v in enumerate(vals):
        prod = prods[i] if i < len(prods) else ""
        if prod:
            # Both the CSS tooltip (data-tooltip via ::after)
            # and native title are emitted — title is the
            # universal fallback if CSS gets stripped by the
            # host environment.
            tip = html.escape(f"produced by {prod}")
            parts.append(
                f'<span class="prod-link"'
                f' data-tooltip="{tip}"'
                f' title="{tip}">'
                f"{html.escape(v)}</span>"
            )
        else:
            parts.append(html.escape(v))
    return ", ".join(parts)


def _hash_cell(error, e_val, t_val, e_prod="", t_prod=""):
    def cell(values, producers):
        inner = _format_hash_values(values, producers)
        if inner:
            inner = (
                f'<div class="ih-cell collapsed" onclick="toggleIH(this)">{inner}</div>'
            )
        return f"<td{style}>{inner}</td>"

    style = _diff_style(error)
    return cell(e_val, e_prod), cell(t_val, t_prod)


def generate_html(
    results,
    eager_path,
    traced_path,
    name1: str = "run1",
    name2: str = "run2",
    skipped1: set[str] | None = None,
    skipped2: set[str] | None = None,
) -> str:
    """Render matching results as a self-contained interactive HTML page.

    The output has:

    * A summary bar with match / diff / only-side counts.
    * Filter checkboxes to hide each row category.
    * Two collapsible sections — Forward and Backward — each rendering
      a table with one row per (run1, run2) pair. Each row shows both
      sides' stats stacked, with diff cells colored on a white-to-red
      log scale, and the source ``Location`` for click-to-navigate
      context.
    * Hover-highlighting that tints both halves of a row pair together.

    The page is fully self-contained (inline CSS + JS, no external
    assets).

    Args:
        results: Output of :func:`match_entries`.
        eager_path: Path of the first log (currently unused in output;
            kept so callers can pass it for future provenance display).
        traced_path: Path of the second log.
        name1: Display name for the first log (defaults to ``"run1"``).
            Used in the page title, row-side label, and filter
            checkbox.
        name2: Display name for the second log (defaults to ``"run2"``).
        skipped1: Op names that dispatched in run 1 but were dropped by
            ``_EXCLUDED_OPS`` (from the log's ``Excluded ops
            dispatched:`` header). Rendered as a small chip list under
            the summary so the user sees which always-skipped ops the
            model actually exercises.
        skipped2: Same for run 2.

    Returns:
        Complete HTML document as a string.
    """
    return "".join(
        iter_html(results, eager_path, traced_path, name1, name2, skipped1, skipped2)
    )


def iter_html(
    results,
    eager_path,
    traced_path,
    name1: str = "run1",
    name2: str = "run2",
    skipped1: set[str] | None = None,
    skipped2: set[str] | None = None,
) -> Iterator[str]:
    """Emit the document in row-sized pieces for large CLI reports."""
    # HTML-escape user-provided names since they go into the document
    # body and attribute values.
    name1_safe = html.escape(name1)
    name2_safe = html.escape(name2)

    def _skipped_block(label: str, ops: set[str] | None) -> str:
        if not ops:
            chips = '<span class="skipped-none">(none)</span>'
        else:
            chips = "".join(
                f'<span class="skipped-chip">{html.escape(op)}</span>'
                for op in sorted(ops)
            )
        return (
            f'<div class="skipped-row">'
            f'<span class="skipped-label">{html.escape(label)}:</span> {chips}'
            f"</div>"
        )

    skipped_section = (
        f'<div class="skipped-section">'
        f'<div class="skipped-title">Excluded ops dispatched '
        f'<span class="skipped-help">(present at runtime but filtered '
        f"by <code>_EXCLUDED_OPS</code>)</span></div>"
        f"{_skipped_block(name1, skipped1)}"
        f"{_skipped_block(name2, skipped2)}"
        f"</div>"
    )

    fwd, bwd = [], []
    counts = Counter()
    legacy_l1 = False
    for row in results:
        left, right = row[:2]
        (fwd if (left or right).phase == "forward" else bwd).append(row)
        counts[row[2]] += 1
        legacy_l1 |= any(
            entry is not None and "L1 norm" in entry.stats for entry in (left, right)
        )
    fields = [field for field in STAT_FIELDS if legacy_l1 or field != "L1 norm"]
    headers = [
        "Op",
        "Match method",
        "Side",
        "Output L1 norm",
        "Input L1 norm",
        "Location",
        "Shape",
        "Phase",
    ]
    headers.extend(
        "Logged L1 norm" if field == "L1 norm" else f"Output {field}"
        for field in fields[1:]
    )
    table_header = "".join(f"<th>{label}</th>" for label in headers)

    def make_table(entries, section_id):
        for idx, (e, t, status, diffs, strategy) in enumerate(entries):
            row_id = f"{section_id}_{idx}"

            if status == "eager_only":
                cls = "eager-only"
            elif status == "traced_only":
                cls = "traced-only"
            elif status == "unverified":
                cls = "unverified"
            elif status == "diff":
                cls = "has-diff"
            else:
                cls = "all-match"

            # Show both keys when they differ (fuzzy match)
            e_key = html.escape(e.key) if e else ""
            t_key = html.escape(t.key) if t else ""
            if e and t and e.key == t.key:
                key_html = e_key
            elif e and t:
                key_html = (
                    f'<span class="key-eager">{e_key}</span>'
                    f'<br><span class="key-traced">{t_key}</span>'
                )
            else:
                key_html = e_key or t_key

            # Build stat cells with intensity-based diff coloring.
            # Relative diff is mapped to opacity: tiny diffs are faint
            # red, large diffs and non-numeric mismatches (Shape) are
            # full red.
            eager_cells: list[str] = []
            traced_cells: list[str] = []
            for stat in fields:
                ev = e.stats.get(stat, "") if e else ""
                tv = t.stats.get(stat, "") if t else ""
                style = _diff_style(diffs.get(stat))
                # Shape is rendered as ``torch.Size([...]), Dtype: ...``
                # which can be long for high-rank tensors; wrap in the
                # same collapsible cell used by the L1-norm columns.
                if stat == "Shape":
                    ev_inner = (
                        f'<div class="ih-cell collapsed" onclick="toggleIH(this)">'
                        f"{html.escape(ev)}</div>"
                        if ev
                        else ""
                    )
                    tv_inner = (
                        f'<div class="ih-cell collapsed" onclick="toggleIH(this)">'
                        f"{html.escape(tv)}</div>"
                        if tv
                        else ""
                    )
                else:
                    ev_inner = html.escape(ev)
                    tv_inner = html.escape(tv)
                eager_cells.append(f"<td{style}>{ev_inner}</td>")
                traced_cells.append(f"<td{style}>{tv_inner}</td>")

            e_loc = html.escape(e.location) if e else ""
            t_loc = html.escape(t.location) if t else ""
            e_phase = html.escape(e.phase) if e else ""
            t_phase = html.escape(t.phase) if t else ""

            # Hash cells: input and output norm hashes from
            # log_tensor_hashes.  Comma-separated lists of floats — we
            # compare element-wise with the same log-scale relative-
            # diff intensity used for the L1/L2/Min/Max columns, so a
            # last-ULP drift (~1e-7) renders as nearly invisible faint
            # pink and a true divergence (~1e-1) renders as full red.
            # A structural mismatch (different list length) renders as
            # full red — that genuinely means the op signatures differ.
            #
            # For input hashes we additionally wrap each individual
            # value in a <span title="..."> when a producer key is
            # available — hovering shows "produced by <op key>".
            e_oh = e.output_hash if e else ""
            t_oh = t.output_hash if t else ""
            e_oh_cell, t_oh_cell = _hash_cell(diffs.get("Output hash"), e_oh, t_oh)
            e_ih = e.input_hashes if e else ""
            t_ih = t.input_hashes if t else ""
            e_ip = e.input_producers if e else ""
            t_ip = t.input_producers if t else ""
            e_ih_cell, t_ih_cell = _hash_cell(
                diffs.get("Input hashes"), e_ih, t_ih, e_ip, t_ip
            )

            strategy_label = {
                "override": "manual override",
                "exact": "same op key",
                "fuzzy": "fuzzy op key",
                "stats": "stats",
            }.get(strategy, "")
            if status == "unverified":
                strategy_label += " · unverified"
            strategy_html = (
                f'<span class="strategy strategy-{strategy}">{strategy_label}</span>'
                if strategy
                else ""
            )

            yield f"""
            <tr class="op-row {cls}" data-row-id="{row_id}"
                onmouseenter="highlight('{row_id}')"
                onmouseleave="unhighlight('{row_id}')">
              <td class="key-cell" rowspan="2">{key_html}</td>
              <td class="match-cell" rowspan="2">{strategy_html}</td>
              <td class="side-label">{name1_safe}</td>
              {e_oh_cell}
              {e_ih_cell}
              <td>{e_loc}</td>
              {eager_cells[0]}
              <td>{e_phase}</td>
              {"".join(eager_cells[1:])}
            </tr>
            <tr class="op-row {cls}" data-row-id="{row_id}"
                onmouseenter="highlight('{row_id}')"
                onmouseleave="unhighlight('{row_id}')">
              <td class="side-label">{name2_safe}</td>
              {t_oh_cell}
              {t_ih_cell}
              <td>{t_loc}</td>
              {traced_cells[0]}
              <td>{t_phase}</td>
              {"".join(traced_cells[1:])}
            </tr>"""

    yield f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Numerics Comparison</title>
<style>
  body {{ font-family: 'SF Mono', 'Menlo', monospace; font-size: 12px; margin: 20px; background: #1a1a2e; color: #e0e0e0; }}
  h1 {{ color: #00d4ff; font-size: 18px; }}
  h2 {{ color: #7ec8e3; font-size: 15px; margin-top: 30px; cursor: pointer; }}
  h2:hover {{ color: #00d4ff; }}
  .summary {{ background: #16213e; padding: 12px 18px; border-radius: 8px; margin-bottom: 20px; display: inline-block; }}
  .summary span {{ margin-right: 20px; }}
  .match-count {{ color: #4ade80; }}
  .unverified .match-cell {{ color: #fbbf24; }}
  .diff-count {{ color: #f87171; }}
  .only-count {{ color: #fbbf24; }}
  table {{ border-collapse: collapse; width: 100%; margin-bottom: 20px; }}
  th {{ background: #0f3460; color: #e0e0e0; padding: 6px 10px; text-align: left; position: sticky; top: 0; z-index: 1; }}
  td {{ padding: 4px 10px; border-bottom: 1px solid #1a1a3e; white-space: nowrap; }}
  .key-cell {{
    font-weight: bold; color: #7ec8e3;
    vertical-align: top; border-right: 2px solid #0f3460;
    max-width: 400px; overflow: hidden;
    text-overflow: ellipsis; line-height: 1.6;
  }}
  .key-eager {{ color: #c4b5fd; font-size: 11px; }}
  .key-traced {{ color: #67e8f9; font-size: 11px; }}
  .side-label {{ color: #888; font-size: 11px; width: 50px; }}
  .prod-link {{
    cursor: help;
    border-bottom: 1px dotted #58a6ff;
    position: relative;
  }}
  .prod-link:hover {{ background: rgba(88,166,255,0.18); }}
  /* CSS tooltip via ::after — the browser's native title attribute is
     unreliable inside iframes (Pixelcloud) and has a multi-second
     reveal delay.  We render the producer key as a styled bubble that
     appears instantly. */
  .prod-link::after {{
    content: attr(data-tooltip);
    position: absolute;
    bottom: calc(100% + 4px);
    left: 0;
    background: #0f3460;
    color: #c4b5fd;
    border: 1px solid #58a6ff;
    padding: 4px 8px;
    border-radius: 4px;
    font-size: 11px;
    font-weight: normal;
    white-space: nowrap;
    z-index: 100;
    pointer-events: none;
    box-shadow: 0 2px 8px rgba(0,0,0,0.4);
    opacity: 0;
    transition: opacity 0.08s ease-in;
  }}
  .prod-link:hover::after {{ opacity: 1; }}
  /* Collapsible input-hashes cell.  Default state shows ~3 lines and
     clips the rest; clicking expands.  word-break: break-all lets long
     comma-separated lists wrap mid-token so the column stays narrow. */
  .ih-cell {{
    /* Min-width fits ~2 hashes per line (each value is ~13 chars in
       12px mono ~ 90px + ", " separator).  Max-width caps growth so a
       295-entry _fused_adamw_ row doesn't push the rest of the table
       off-screen.  overflow-wrap: anywhere lets long lists wrap at
       commas naturally but still break a single oversized token if it
       would otherwise overflow. */
    min-width: 280px;
    max-width: 520px;
    white-space: normal;
    word-break: normal;
    overflow-wrap: anywhere;
    line-height: 1.5;
    cursor: pointer;
  }}
  .ih-cell.collapsed {{ max-height: 3em; overflow: hidden; position: relative; }}
  .ih-cell.collapsed::after {{
    content: '▾ click to expand';
    position: absolute;
    bottom: 0; right: 0;
    font-size: 10px;
    color: #58a6ff;
    background: rgba(15,22,41,0.92);
    padding: 0 4px;
    border-radius: 3px;
  }}
  .ih-cell.expanded::after {{
    content: '▴ click to collapse';
    display: inline-block;
    margin-top: 4px;
    font-size: 10px;
    color: #58a6ff;
  }}
  .match-cell {{ vertical-align: middle; border-right: 2px solid #0f3460; }}
  .strategy {{ font-size: 11px; padding: 2px 6px; border-radius: 4px; font-weight: bold; }}
  .strategy-exact {{ color: #4ade80; background: rgba(74,222,128,0.15); }}
  .strategy-fuzzy {{ color: #fbbf24; background: rgba(251,191,36,0.15); }}
  .strategy-stats {{ color: #a78bfa; background: rgba(167,139,250,0.15); }}
  .strategy-override {{ color: #fb7185; background: rgba(251,113,133,0.18); }}
  .op-row:nth-of-type(4n+1), .op-row:nth-of-type(4n+2) {{ background: #0f1629; }}
  .op-row:nth-of-type(4n+3), .op-row:nth-of-type(4n+4) {{ background: #1a1a2e; }}
  .op-row.highlighted {{ background: #1e3a5f !important; }}
  .section {{ margin-bottom: 30px; }}
  .section-content {{ display: block; }}
  .section-content.collapsed {{ display: none; }}
  .toggle {{ font-size: 12px; color: #888; }}
  .skipped-section {{ background: #16213e; padding: 10px 15px; border-radius: 8px; margin-bottom: 20px; }}
  .skipped-title {{ color: #7ec8e3; font-weight: bold; margin-bottom: 6px; }}
  .skipped-help {{ color: #888; font-weight: normal; font-size: 11px; }}
  .skipped-row {{ margin-bottom: 4px; }}
  .skipped-label {{ color: #aaa; margin-right: 6px; }}
  .skipped-chip {{
    display: inline-block; background: rgba(167,139,250,0.15);
    color: #a78bfa; font-size: 11px; padding: 2px 6px;
    border-radius: 4px; margin-right: 4px;
  }}
  .skipped-none {{ color: #666; font-style: italic; font-size: 11px; }}
  .filter-bar {{ margin-bottom: 15px; }}
  .filter-bar label {{ margin-right: 15px; color: #aaa; cursor: pointer; }}
  .filter-bar input {{ margin-right: 4px; }}
  .op-filter-input {{
    margin-left: 18px;
    padding: 4px 8px;
    width: 340px;
    background: #0d1117;
    border: 1px solid #30363d;
    color: #d4d6dc;
    border-radius: 4px;
    font-family: inherit;
    font-size: 11px;
  }}
</style>
</head>
<body>
<h1>Numerics Comparison: {name1_safe} vs {name2_safe}</h1>
<p>Diagnostic statistics only. Matched norms do not prove tensor equality or numerical correctness.
Unverified pairs have missing or invalid readings. Matching is heuristic; inspect unmatched and excluded operations. Exit code reports tool execution, not parity.</p>
<div class="summary">
  <span class="match-count">✓ {counts["match"]} matched</span>
  <span class="only-count">? {counts["unverified"]} unverified</span>
  <span class="diff-count">✗ {counts["diff"]} diffs</span>
  <span class="only-count">← {counts["eager_only"]} {name1_safe} only</span>
  <span class="only-count">→ {counts["traced_only"]} {name2_safe} only</span>
</div>

{skipped_section}

<div class="filter-bar">
  <label><input type="checkbox" checked onchange="toggleClass('all-match', this.checked)"> Show matched</label>
  <label><input type="checkbox" checked onchange="toggleClass('unverified', this.checked)"> Show unverified</label>
  <label><input type="checkbox" checked onchange="toggleClass('has-diff', this.checked)"> Show diffs</label>
  <label><input type="checkbox" checked onchange="toggleClass('eager-only', this.checked)"> Show {name1_safe}-only</label>
  <label><input type="checkbox" checked onchange="toggleClass('traced-only', this.checked)"> Show {name2_safe}-only</label>
  <input
    type="text"
    id="op-filter"
    class="op-filter-input"
    placeholder="filter ops by regex (e.g. layers\\.0.*mul) — empty = show all"
    oninput="applyOpFilter(this.value)"
  >
  <span id="op-filter-status" style="color:#888; font-size:11px; margin-left:8px;"></span>
</div>

<div class="section">
  <h2 onclick="toggleSection('fwd')">Forward ({len(fwd)} ops) <span class="toggle" id="fwd-toggle">▼</span></h2>
  <div class="section-content" id="fwd">
    <table>
      <tr>
        {table_header}
      </tr>
      """
    yield from make_table(fwd, "fwd")
    yield f"""
    </table>
  </div>
</div>

<div class="section">
  <h2 onclick="toggleSection('bwd')">Backward ({len(bwd)} ops) <span class="toggle" id="bwd-toggle">▼</span></h2>
  <div class="section-content" id="bwd">
    <table>
      <tr>
        {table_header}
      </tr>
      """
    yield from make_table(bwd, "bwd")
    yield """
    </table>
  </div>
</div>


<script>
function highlight(rowId) {
  document.querySelectorAll('[data-row-id="' + rowId + '"]').forEach(
    el => el.classList.add('highlighted'));
}
function unhighlight(rowId) {
  document.querySelectorAll('[data-row-id="' + rowId + '"]').forEach(
    el => el.classList.remove('highlighted'));
}
function toggleSection(id) {
  const el = document.getElementById(id);
  const toggle = document.getElementById(id + '-toggle');
  if (el.classList.contains('collapsed')) {
    el.classList.remove('collapsed');
    toggle.textContent = '▼';
  } else {
    el.classList.add('collapsed');
    toggle.textContent = '▶';
  }
}
// Two independent filters can hide a row: the category checkboxes
// (toggleClass) and the regex op-filter (applyOpFilter).  Each
// maintains its own ``data-hidden-by-*`` attribute; a row is shown
// only when neither flag is set.
function _setHide(el, key, hide) {
  if (hide) {
    el.dataset['hideBy' + key] = '1';
  } else {
    delete el.dataset['hideBy' + key];
  }
  const hidden = el.dataset.hideByCategory || el.dataset.hideByOpFilter;
  el.style.display = hidden ? 'none' : '';
}
function toggleClass(cls, show) {
  document.querySelectorAll('.op-row.' + cls).forEach(el => {
    _setHide(el, 'Category', !show);
  });
}
// Compile ``pattern`` as a regex and hide any row whose ``op`` key
// (eager or traced, since paired-rows share both) doesn't match.
// Paired rows are two ``<tr>``s sharing the same ``data-row-id``;
// we hide both members together by row id.
let _opFilterTimer = null;
function applyOpFilter(pattern) {
  // Debounce so typing isn't laggy on large tables.
  if (_opFilterTimer) clearTimeout(_opFilterTimer);
  _opFilterTimer = setTimeout(() => _applyOpFilterNow(pattern), 60);
}
function _applyOpFilterNow(pattern) {
  const status = document.getElementById('op-filter-status');
  const pat = (pattern || '').trim();
  let re = null;
  if (pat) {
    try {
      re = new RegExp(pat, 'i');
      status.textContent = '';
      status.style.color = '#888';
    } catch (err) {
      status.textContent = 'invalid regex: ' + err.message;
      status.style.color = '#f87171';
      return;
    }
  } else {
    status.textContent = '';
  }
  // Group rows by data-row-id so paired ``<tr>``s hide together.
  const groups = new Map();
  document.querySelectorAll('.op-row').forEach(el => {
    const id = el.dataset.rowId;
    if (!groups.has(id)) groups.set(id, []);
    groups.get(id).push(el);
  });
  let kept = 0, total = 0;
  for (const [id, els] of groups) {
    total += 1;
    // Pull the key text from whichever row has the key-cell (rowspan=2).
    let keyText = '';
    for (const el of els) {
      const kc = el.querySelector('.key-cell');
      if (kc) { keyText = kc.textContent || ''; break; }
    }
    const hide = re ? !re.test(keyText) : false;
    if (!hide) kept += 1;
    for (const el of els) _setHide(el, 'OpFilter', hide);
  }
  if (re) {
    status.textContent = kept + ' / ' + total + ' rows match';
  }
}
function toggleIH(el) {
  el.classList.toggle('collapsed');
  el.classList.toggle('expanded');
}
</script>
</body>
</html>"""
