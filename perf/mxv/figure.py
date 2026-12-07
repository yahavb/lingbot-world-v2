"""Paper figure for docs/perf/MXFP8_VISION.md: MXFP8 speedup over bf16 per layer type and model (left panel) and
device memory saved per rank (right panel). Stdlib only; writes a vector SVG.

  python3 perf/mxv/figure.py docs/perf/mxv/figure_data.json docs/perf/mxv/mxfp8_vision.svg

Data file: {"speedup": [{"group", "label", "model", "value", "note"?}], "memory": [{"label", "model", "bf16_gib",
"mx_gib"}]}. value null = not measured yet (drawn as "pending"). Two panels, not a dual axis: the two measures have
different units and scales, so each gets its own x axis.
"""
import json
import math
import sys

# validated categorical slots 1-3 (dataviz reference palette, all-pairs PASS in light mode); text in text inks
MODEL_COLOR = {"LingBot-World v2": "#257de0", "Odyssey O3": "#f47230", "LTX-2.5": "#00b894"}
INK, INK2, GRID, SURF = "#191919", "#666666", "#e3e3e3", "#ffffff"
FONT = "font-family='Helvetica, Arial, sans-serif'"


def esc(t):
    return str(t).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def bar(x0, x1, y, h, color):
    """Bar from x0 to x1 with 4px rounding at the data end only (the baseline end stays square)."""
    r = min(4, abs(x1 - x0) / 2, h / 2)
    if x1 >= x0:
        d = (f"M{x0},{y} H{x1 - r} Q{x1},{y} {x1},{y + r} V{y + h - r} Q{x1},{y + h} {x1 - r},{y + h} "
             f"H{x0} Z")
    else:
        d = (f"M{x0},{y} H{x1 + r} Q{x1},{y} {x1},{y + r} V{y + h - r} Q{x1},{y + h} {x1 + r},{y + h} "
             f"H{x0} Z")
    return f"<path d='{d}' fill='{color}'/>"


def main(src, dst):
    data = json.load(open(src))
    sp, mem = data["speedup"], data["memory"]
    row_h, bar_h, gap_grp = 22, 14, 18
    left_lbl, pw1, pw2, mid, top = 250, 330, 230, 150, 70
    # left panel rows, grouped by layer type
    y, rows, groups = top, [], []
    for r in sp:
        if not groups or groups[-1][0] != r["group"]:
            if groups:
                y += gap_grp
            groups.append([r["group"], y])
            y += row_h
        rows.append((y, r))
        y += row_h
    h1 = y
    vmax = 3.5
    xs = lambda v: left_lbl + math.log(v / 0.5) / math.log(vmax / 0.5) * pw1   # log scale, 0.5x .. 3.5x
    x2o = left_lbl + pw1 + mid
    gmax = 8.0
    x2s = lambda v: x2o + v / gmax * pw2
    H = max(h1, top + len(mem) * row_h * 1.6) + 70
    W = x2o + pw2 + 110
    o = [f"<svg xmlns='http://www.w3.org/2000/svg' width='{W}' height='{H}' viewBox='0 0 {W} {H}' {FONT}>",
         f"<rect width='{W}' height='{H}' fill='{SURF}'/>",
         f"<text x='20' y='26' font-size='16' font-weight='bold' fill='{INK}'>MXFP8 vs bf16 on trn3 (LNC2): "
         f"speedup by layer type, and device memory saved</text>",
         f"<text x='20' y='46' font-size='11' fill='{INK2}'>Per-layer rows: one logical core, in-graph; end-to-end "
         f"rows: DiT generation, warm, accuracy gate passed. Same build, flags and chips per pair.</text>"]
    # left panel grid + axis
    for v in (0.5, 1, 1.5, 2, 3):
        x = xs(v)
        o.append(f"<line x1='{x}' y1='{top - 6}' x2='{x}' y2='{h1}' stroke='{GRID if v != 1 else INK2}' "
                 f"stroke-width='{1 if v != 1 else 1.5}'{'' if v != 1 else ' stroke-dasharray=\"4 3\"'}/>")
        o.append(f"<text x='{x}' y='{h1 + 16}' font-size='11' fill='{INK2}' text-anchor='middle'>{v:g}x</text>")
    o.append(f"<text x='{left_lbl + pw1 / 2}' y='{h1 + 34}' font-size='12' fill='{INK}' text-anchor='middle'>"
             f"Speedup over bf16 (log scale; right of the dashed line = MX faster)</text>")
    for g, gy in groups:
        o.append(f"<text x='20' y='{gy + 15}' font-size='12' font-weight='bold' fill='{INK}'>{esc(g)}</text>")
    for ry, r in rows:
        o.append(f"<text x='{left_lbl - 8}' y='{ry + 15}' font-size='11' fill='{INK}' text-anchor='end'>"
                 f"{esc(r['label'])}</text>")
        v = r.get("value")
        if v is None:
            o.append(f"<text x='{xs(1) + 6}' y='{ry + 15}' font-size='11' fill='{INK2}' font-style='italic'>"
                     f"pending</text>")
            continue
        x0, x1 = xs(1), xs(max(0.5, min(vmax, v)))
        o.append(bar(x0, x1, ry + (row_h - bar_h) / 2, bar_h, MODEL_COLOR[r["model"]]))
        tx = x1 + 6 if v >= 1 else x1 - 6
        o.append(f"<text x='{tx}' y='{ry + 15}' font-size='11' fill='{INK}' text-anchor='{'start' if v >= 1 else 'end'}'>"
                 f"{v:.2f}x{(' ' + esc(r['note'])) if r.get('note') else ''}</text>")
    # right panel: memory saved per rank
    o.append(f"<text x='{x2o}' y='{top - 14}' font-size='12' font-weight='bold' fill='{INK}'>"
             f"Device memory saved per rank (GiB)</text>")
    for v in (0, 2, 4, 6, 8):
        x = x2s(v)
        o.append(f"<line x1='{x}' y1='{top - 6}' x2='{x}' y2='{top + len(mem) * row_h * 1.6}' stroke='{GRID}'/>")
        o.append(f"<text x='{x}' y='{top + len(mem) * row_h * 1.6 + 16}' font-size='11' fill='{INK2}' "
                 f"text-anchor='middle'>{v:g}</text>")
    for i, m in enumerate(mem):
        my = top + i * row_h * 1.6
        o.append(f"<text x='{x2o - 8}' y='{my + 15}' font-size='11' fill='{INK}' text-anchor='end'>"
                 f"{esc(m['label'])}</text>")
        if m.get("bf16_gib") is None or m.get("mx_gib") is None:
            o.append(f"<text x='{x2o + 6}' y='{my + 15}' font-size='11' fill='{INK2}' font-style='italic'>pending</text>")
            continue
        sv = m["bf16_gib"] - m["mx_gib"]
        o.append(bar(x2o, x2s(sv), my + (row_h - bar_h) / 2, bar_h, MODEL_COLOR[m["model"]]))
        o.append(f"<text x='{x2s(sv) + 6}' y='{my + 15}' font-size='11' fill='{INK}'>{sv:.1f} (-{100 * sv / m['bf16_gib']:.0f}%)</text>")
    # legend (identity never by color alone: the row labels name the model too)
    lx, ly = x2o, top + len(mem) * row_h * 1.6 + 50
    for i, (name, c) in enumerate(MODEL_COLOR.items()):
        o.append(f"<rect x='{lx}' y='{ly + i * 18}' width='12' height='12' rx='2' fill='{c}'/>")
        o.append(f"<text x='{lx + 18}' y='{ly + i * 18 + 10}' font-size='11' fill='{INK}'>{name}</text>")
    o.append("</svg>")
    open(dst, "w").write("\n".join(o))
    print("wrote", dst)


if __name__ == "__main__":
    main(*sys.argv[1:3])
