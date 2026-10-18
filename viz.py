"""
viz.py — HTML/CSS chart components for the Streamlit dashboard
================================================================
Pure-HTML replacements for the matplotlib PNGs:
  * confusion_matrix_html()  -> heatmap (colour = share of each ACTUAL class)
  * metric_bars_html()       -> grouped horizontal bars, 5 metrics x N models
  * class_table_html()       -> per-class precision / recall / F1 / support

Each function returns (html_string, height_px) so app.py can do:
    components.html(html, height=height)

Everything is drawn from numbers (model_results.json) — no images needed.
Light and dark are both supported; pass mode="light" or "dark".
"""

import html as _html

# ---------------------------------------------------------------------
# PALETTE (validated categorical order + one-hue sequential ramp)
# ---------------------------------------------------------------------
SERIES = {  # slot -> (light, dark)
    1: ("#2a78d6", "#3987e5"),  # blue
    2: ("#eb6834", "#d95926"),  # orange
    3: ("#1baf7a", "#199e70"),  # aqua
    4: ("#eda100", "#c98500"),  # yellow
}

# Sequential blue, step 100 -> 700
RAMP_LIGHT = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7",
              "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
# On dark surfaces "near zero" recedes toward the surface -> darkest = lowest
RAMP_DARK = ["#0d366b", "#104281", "#184f95", "#1c5cab", "#256abf", "#2a78d6",
             "#3987e5", "#5598e7", "#6da7ec", "#86b6ef"]

SURFACE = {"light": "#fcfcfb", "dark": "#1a1a19"}
INK = {"light": "#0b0b0b", "dark": "#f0efec"}

METRIC_ORDER = ["Accuracy", "Precision (Weighted)", "Recall (Weighted)",
                "F1 (Macro)", "F1 (Weighted)"]


# ---------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------
def _e(s):
    return _html.escape(str(s), quote=True)


def _tip(text):
    """Escape tooltip text for a data-tip attribute; real newlines -> &#10;."""
    return _e(text).replace("\n", "&#10;")


def _rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def _hex(rgb):
    return "#%02x%02x%02x" % tuple(int(round(v)) for v in rgb)


def _ramp_color(t, ramp):
    t = max(0.0, min(1.0, t))
    pos = t * (len(ramp) - 1)
    i = int(pos)
    if i >= len(ramp) - 1:
        return ramp[-1]
    f = pos - i
    a, b = _rgb(ramp[i]), _rgb(ramp[i + 1])
    return _hex([a[k] + (b[k] - a[k]) * f for k in range(3)])


def _lum(h):
    def ch(v):
        v /= 255
        return v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4
    r, g, b = _rgb(h)
    return 0.2126 * ch(r) + 0.7152 * ch(g) + 0.0722 * ch(b)


def _text_on(bg):
    """Pick black or white text, whichever contrasts more with bg."""
    L = _lum(bg)
    c_black = (L + 0.05) / (0.0 + 0.05)
    c_white = (1.05) / (L + 0.05)
    return "#0b0b0b" if c_black >= c_white else "#ffffff"


def _page(body, mode):
    s = SURFACE[mode]
    css = f"""
    :root {{ color-scheme: {mode}; }}
    .vz {{
      --surface: {s};
      --surface-2: {'#f3f2ef' if mode == 'light' else '#242423'};
      --ink: {INK[mode]};
      --ink-2: {'#52514e' if mode == 'light' else '#c3c2b7'};
      --ink-3: {'#7a7973' if mode == 'light' else '#9a998f'};
      --border: {'#e4e3de' if mode == 'light' else '#33332f'};
      --grid: {'#ebeae6' if mode == 'light' else '#2c2c2a'};
      --s1: {SERIES[1][mode == 'dark']};
      --s2: {SERIES[2][mode == 'dark']};
      --s3: {SERIES[3][mode == 'dark']};
      --s4: {SERIES[4][mode == 'dark']};
      font-family: "Source Sans Pro","Source Sans 3",system-ui,-apple-system,"Segoe UI",sans-serif;
      color: var(--ink); background: var(--surface);
      border: 1px solid var(--border); border-radius: 14px;
      padding: 18px 20px 16px; box-sizing: border-box;
    }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; background: transparent; }}
    .vz h3 {{ margin: 0; font-size: 15px; font-weight: 600; letter-spacing: .1px; }}
    .vz .sub {{ margin: 3px 0 14px; font-size: 12.5px; color: var(--ink-2); }}
    .vz .note {{ margin-top: 12px; font-size: 12.5px; color: var(--ink-2); line-height: 1.45; }}
    .vz .note b {{ color: var(--ink); font-weight: 600; }}
    .tip-host {{ position: relative; }}
    .tip-host::after {{
      content: attr(data-tip); white-space: pre; position: absolute; z-index: 9;
      left: 50%; transform: translateX(-50%); bottom: calc(100% + 6px);
      background: {'#0b0b0b' if mode == 'light' else '#f0efec'};
      color: {'#fff' if mode == 'light' else '#0b0b0b'};
      font-size: 12px; line-height: 1.4; padding: 6px 9px; border-radius: 6px;
      opacity: 0; pointer-events: none; transition: opacity .12s;
    }}
    .tip-host:hover::after, .tip-host:focus::after {{ opacity: 1; }}
    .tip-host.tip-r::after {{ left: auto; right: 0; transform: none; }}
    .tip-host.tip-l::after {{ left: 0; transform: none; }}
    .tip-host.tip-below::after {{ bottom: auto; top: calc(100% + 6px); }}
    """
    return (f"<!doctype html><html><head><meta charset='utf-8'>"
            f"<meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<style>{css}</style></head><body>{body}</body></html>")


# ---------------------------------------------------------------------
# 1. CONFUSION MATRIX
# ---------------------------------------------------------------------
def confusion_matrix_html(cm, labels, title, subtitle="", mode="light"):
    """cm[i][j] = count of actual class i predicted as class j."""
    ramp = RAMP_LIGHT if mode == "light" else RAMP_DARK
    n = len(labels)
    row_tot = [sum(r) for r in cm]
    total = sum(row_tot)
    correct = sum(cm[i][i] for i in range(n))

    # largest off-diagonal confusion (for the caption)
    worst = (0, None, None)
    for i in range(n):
        for j in range(n):
            if i != j and cm[i][j] > worst[0]:
                worst = (cm[i][j], i, j)

    head = "".join(
        f"<div class='ch'>{_e(l)}</div>" for l in labels
    )
    rows = []
    for i in range(n):
        cells = []
        for j in range(n):
            v = cm[i][j]
            share = v / row_tot[i] if row_tot[i] else 0
            if v == 0:
                bg, fg = "var(--surface-2)", "var(--ink-3)"
            else:
                bg = _ramp_color(share, ramp)
                fg = _text_on(bg)
            cls = "cell tip-host" + (" diag" if i == j else "")
            if j == n - 1:
                cls += " tip-r"
            if i == 0:
                cls += " tip-below"
            tip = _tip(f"Actual: {labels[i]}\nPredicted: {labels[j]}\n"
                       f"{v:,} posts · {share*100:.1f}% of actual")
            cells.append(
                f"<div class='{cls}' tabindex='0' style='background:{bg};color:{fg}' "
                f"data-tip='{tip}'>"
                f"<span class='n'>{v:,}</span><span class='p'>{share*100:.1f}%</span></div>"
            )
        rows.append(f"<div class='rh'>{_e(labels[i])}</div>" + "".join(cells))

    legend_stops = ", ".join(_ramp_color(k / 10, ramp) for k in range(11))
    caption = ""
    if worst[1] is not None:
        pct = worst[0] / row_tot[worst[1]] * 100
        caption = (f"<div class='note'><b>Largest confusion:</b> "
                   f"{_e(labels[worst[1]])} → predicted as {_e(labels[worst[2]])} "
                   f"({worst[0]:,} posts, {pct:.1f}% of that class). "
                   f"Overall {correct:,} of {total:,} correct ({correct/total*100:.1f}%).</div>")

    css = f"""
    .cm {{ display: grid; grid-template-columns: 150px repeat({n}, minmax(0,1fr)); gap: 2px; }}
    .corner {{ font-size: 11px; color: var(--ink-3); align-self: end; padding: 0 6px 6px 0; line-height: 1.3; }}
    .ch {{ font-size: 12px; color: var(--ink-2); text-align: center; padding: 0 4px 6px; align-self: end; line-height: 1.25; }}
    .rh {{ font-size: 12.5px; color: var(--ink-2); display: flex; align-items: center; padding-right: 10px; line-height: 1.25; }}
    .cell {{ min-height: 62px; border-radius: 4px; display: flex; flex-direction: column;
             align-items: center; justify-content: center; outline: none; cursor: default; }}
    .cell .n {{ font-size: 18px; font-weight: 600; font-variant-numeric: tabular-nums; }}
    .cell .p {{ font-size: 11px; opacity: .85; font-variant-numeric: tabular-nums; }}
    .cell:hover, .cell:focus {{ box-shadow: 0 0 0 2px var(--ink); z-index: 2; }}
    .axis {{ display:flex; justify-content:space-between; font-size: 11.5px; color: var(--ink-3); margin: 0 0 4px 152px; }}
    .legend {{ display:flex; align-items:center; gap:8px; margin-top: 14px; font-size: 11.5px; color: var(--ink-3); }}
    .legend .bar {{ height: 8px; width: 160px; border-radius: 4px; background: linear-gradient(to right, {legend_stops}); }}
    @media (max-width: 560px) {{ .cm {{ grid-template-columns: 108px repeat({n}, minmax(0,1fr)); }}
      .rh {{ font-size: 11px; overflow-wrap: anywhere; }} .ch {{ font-size: 11px; overflow-wrap: anywhere; }}
      .cell .n {{ font-size: 15px; }} .axis {{ margin-left: 110px; }} }}
    """
    body = f"""
    <style>{css}</style>
    <div class='vz'>
      <h3>{_e(title)}</h3>
      <p class='sub'>{_e(subtitle)}</p>
      <div class='axis'><span>Predicted cause →</span></div>
      <div class='cm'>
        <div class='corner'>Actual cause ↓</div>{head}
        {''.join(rows)}
      </div>
      <div class='legend'><span>0%</span><div class='bar'></div><span>100% of the actual class</span></div>
      {caption}
    </div>"""
    height = 64 * n + 290
    return _page(body, mode), height


# ---------------------------------------------------------------------
# 2. METRIC BARS (grouped, horizontal)
# ---------------------------------------------------------------------
def metric_bars_html(models, title="Model comparison", subtitle="", mode="light"):
    """
    models: list of dicts {name, tag, slot, metrics:{metric: pct}}
    Colour follows the model (slot), never its rank, so filtering the list
    does not repaint the survivors.
    """
    legend = "".join(
        f"<span class='lg'><i style='background:var(--s{m['slot']})'></i>{_e(m['name'])}"
        + (f"<em>{_e(m['tag'])}</em>" if m.get("tag") else "") + "</span>"
        for m in models
    )
    groups = []
    for metric in METRIC_ORDER:
        bars = []
        for m in models:
            v = m["metrics"].get(metric)
            if v is None:
                continue
            tip = _tip(f"{m['name']}\n{metric}: {v:.2f}%")
            bars.append(
                f"<div class='br'><div class='track tip-host tip-l' tabindex='0' "
                f"data-tip='{tip}'>"
                f"<div class='fill' style='width:{v:.2f}%;background:var(--s{m['slot']})'></div></div>"
                f"<span class='val'>{v:.1f}%</span></div>"
            )
        groups.append(
            f"<div class='grp'><div class='gl'>{_e(metric)}</div><div class='gb'>{''.join(bars)}</div></div>"
        )

    css = """
    .legendrow { display:flex; flex-wrap:wrap; gap: 6px 18px; margin-bottom: 14px; font-size: 12.5px; color: var(--ink-2); }
    .lg { display:inline-flex; align-items:center; gap:7px; }
    .lg i { width: 11px; height: 11px; border-radius: 3px; display:inline-block; }
    .lg em { font-style: normal; font-size: 11px; color: var(--ink-3); margin-left: 2px; }
    .grp { display:grid; grid-template-columns: 140px 1fr; gap: 10px; padding: 9px 0; border-top: 1px solid var(--grid); }
    .grp:first-of-type { border-top: 0; }
    .gl { font-size: 12.5px; color: var(--ink-2); padding-top: 1px; }
    .gb { display:flex; flex-direction:column; gap: 2px; }
    .br { display:flex; align-items:center; gap: 8px; }
    .track { position:relative; flex:1; height: 11px; outline: none;
             background-image: linear-gradient(to right, var(--grid) 1px, transparent 1px);
             background-size: 25% 100%; }
    .fill { height: 100%; border-radius: 0 4px 4px 0; }
    .val { width: 46px; font-size: 12px; color: var(--ink); font-variant-numeric: tabular-nums; text-align:right; }
    .ticks { display:grid; grid-template-columns: 140px 1fr; gap: 10px; }
    .ticks .t { display:flex; justify-content:space-between; font-size: 10.5px; color: var(--ink-3); margin-right: 54px; }
    @media (max-width: 560px) { .grp, .ticks { grid-template-columns: 90px 1fr; } }
    """
    body = f"""
    <style>{css}</style>
    <div class='vz'>
      <h3>{_e(title)}</h3>
      <p class='sub'>{_e(subtitle)}</p>
      <div class='legendrow'>{legend}</div>
      {''.join(groups)}
      <div class='ticks'><div></div><div class='t'><span>0</span><span>25</span><span>50</span><span>75</span><span>100%</span></div></div>
    </div>"""
    k = max(len(models), 1)
    height = 190 + len(METRIC_ORDER) * (k * 19 + 20)
    return _page(body, mode), height


# ---------------------------------------------------------------------
# 3. PER-CLASS TABLE
# ---------------------------------------------------------------------
def class_table_html(report, labels, title="Per-class results", subtitle="", mode="light"):
    """report[label] = {precision, recall, f1, support}  (0-1 fractions)."""
    total = sum(report[l]["support"] for l in labels)
    rows = []

    def cell(v):
        return (f"<td><div class='mb'><div class='mt'><div class='mf' style='width:{v*100:.0f}%'></div></div>"
                f"<span>{v:.2f}</span></div></td>")

    for l in labels:
        r = report[l]
        low = r["support"] < 0.02 * total
        chip = "<span class='chip'>small sample</span>" if low else ""
        rows.append(
            f"<tr><th scope='row'>{_e(l)}{chip}</th>{cell(r['precision'])}{cell(r['recall'])}{cell(r['f1'])}"
            f"<td class='sup'>{r['support']:,}</td></tr>"
        )
    css = """
    table.ct { width:100%; border-collapse: collapse; font-size: 13px; }
    .ct th, .ct td { padding: 9px 8px; border-top: 1px solid var(--grid); text-align:left; }
    .ct thead th { border-top: 0; font-size: 11.5px; font-weight: 600; color: var(--ink-3); text-transform: uppercase; letter-spacing: .4px; }
    .ct tbody th { font-weight: 500; color: var(--ink); }
    .mb { display:flex; align-items:center; gap: 8px; }
    .mt { width: 64px; height: 7px; background: var(--grid); border-radius: 4px; overflow:hidden; }
    .mf { height: 100%; background: var(--s1); border-radius: 0 4px 4px 0; }
    .mb span { font-variant-numeric: tabular-nums; color: var(--ink); width: 34px; }
    .sup { color: var(--ink-2); font-variant-numeric: tabular-nums; }
    .chip { margin-left: 8px; font-size: 10.5px; font-weight: 600; padding: 2px 7px; border-radius: 999px;
            background: var(--surface-2); color: var(--ink-2); border: 1px solid var(--border); }
    @media (max-width: 560px) { .mt { display:none; } }
    """
    body = f"""
    <style>{css}</style>
    <div class='vz'>
      <h3>{_e(title)}</h3>
      <p class='sub'>{_e(subtitle)}</p>
      <table class='ct'>
        <thead><tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1-score</th><th>Support</th></tr></thead>
        <tbody>{''.join(rows)}</tbody>
      </table>
    </div>"""
    height = 150 + 44 * len(labels)
    return _page(body, mode), height
