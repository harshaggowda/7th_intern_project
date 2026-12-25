"""Figure: RNA's accuracy gain over the cancer-type-only baseline, as a
function of how balanced each tumour type's Nutlin-3a response is.

Reads the committed per-type result files and writes
figures/rna_gain_vs_balance.svg (vector, scales cleanly on a projector).

Uses only pandas + the standard library, so it adds no dependency to the
environment the web app runs from. Run with:

    .venv/Scripts/python.exe make_figure.py
"""
from pathlib import Path
from xml.sax.saxutils import escape

import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "figures" / "rna_gain_vs_balance.svg"

# --- validated palette ------------------------------------------------------
SERIES = "#257de0"
RAMP = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]   # ordinal, light -> dark
INK, INK2 = "#191919", "#666666"
GRID, BASELINE, SURFACE = "#e7e7e7", "#c2c2c2", "#ffffff"
FONT = "system-ui,-apple-system,'Segoe UI',sans-serif"

W, H = 1280, 650
BASE = "Cancer type only"

# panel plot areas: (x0, x1, y0_top, y1_bottom)
PA = (100, 762, 175, 548)
PB = (884, 1238, 175, 548)


def load():
    acc = pd.read_csv(DATA / "accuracy_by_cancer_type.csv")
    held = pd.read_csv(DATA / "held_out_cases.csv")

    piv = acc.pivot_table(index="cancer_type", columns="method", values="correct")
    n = acc.pivot_table(index="cancer_type", columns="method", values="n")["Soft vote"]
    rna_methods = [m for m in acc.method.unique() if m != BASE]
    majority = held.groupby("cancer_type").actual.agg(lambda s: max(s.mean(), 1 - s.mean()))

    t = pd.DataFrame({
        "n": n,
        "minority": (1 - majority) * 100,
        "base": piv[BASE] / n * 100,
        "rna": piv[rna_methods].max(axis=1) / n * 100,
    }).dropna()
    t["gain"] = t.rna - t.base
    return t


def txt(x, y, s, size=11, fill=INK2, anchor="start", weight="400", extra=""):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}" '
            f'fill="{fill}" text-anchor="{anchor}" font-weight="{weight}"{extra}>'
            f'{escape(s)}</text>')


def scatter_panel(t):
    x0, x1, yt, yb = PA
    xmin, xmax = 0.0, 52.0
    ymin, ymax = -12.0, 108.0
    sx = lambda v: x0 + (v - xmin) / (xmax - xmin) * (x1 - x0)
    sy = lambda v: yb - (v - ymin) / (ymax - ymin) * (yb - yt)

    o = [txt(x0, yt - 34, "Every tumour type", 14, INK, weight="600"),
         txt(x0, yt - 14, "uniform response  \u2192  balanced response", 10.5, INK2)]

    for g in (0, 25, 50, 75, 100):
        y = sy(g)
        o.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}" '
                 f'stroke="{GRID}" stroke-width="1"/>')
        o.append(txt(x0 - 12, y + 4, f"{g:+d}" if g else "0", 10.5, INK2, "end"))

    yz = sy(0)
    o.append(f'<line x1="{x0}" y1="{yz:.1f}" x2="{x1}" y2="{yz:.1f}" '
             f'stroke="{BASELINE}" stroke-width="1.5"/>')
    o.append(f'<line x1="{x0}" y1="{yt}" x2="{x0}" y2="{yb}" '
             f'stroke="{BASELINE}" stroke-width="1"/>')

    for v in (0, 10, 20, 30, 40, 50):
        o.append(txt(sx(v), yb + 22, str(v), 10.5, INK2, "middle"))
    o.append(txt((x0 + x1) / 2, yb + 50,
                 "Share of cell lines in the minority response class  (%)",
                 11.5, INK2, "middle"))
    o.append(f'<text transform="translate({x0 - 56},{(yt + yb) / 2}) rotate(-90)" '
             f'font-family="{FONT}" font-size="11.5" fill="{INK2}" '
             f'text-anchor="middle">RNA accuracy gain over tissue-only (points)</text>')

    # least-squares trend, labelled with r so the fit is not read as data
    xs, ys = t.minority, t.gain
    mx, my = xs.mean(), ys.mean()
    m = ((xs - mx) * (ys - my)).sum() / ((xs - mx) ** 2).sum()
    b = my - m * mx
    r = ((xs - mx) * (ys - my)).sum() / (((xs - mx) ** 2).sum() * ((ys - my) ** 2).sum()) ** 0.5
    o.append(f'<line x1="{sx(0):.1f}" y1="{sy(b):.1f}" x2="{sx(50):.1f}" '
             f'y2="{sy(m * 50 + b):.1f}" stroke="{INK2}" stroke-width="2" '
             f'stroke-dasharray="6 4"/>')
    o.append(txt(x1, yb - 10, f"linear fit   r = {r:+.2f}", 11, INK2, "end"))

    for ct, row in t.sort_values("n", ascending=False).iterrows():
        rad = max(3.0, (row.n ** 0.5) * 1.75)
        o.append(f'<circle cx="{sx(row.minority):.1f}" cy="{sy(row.gain):.1f}" '
                 f'r="{rad:.1f}" fill="{SERIES}" fill-opacity="0.5" '
                 f'stroke="{SURFACE}" stroke-width="2"/>')

    # selective direct labels only - the extremes, the largest type, and the
    # two cases the write-up turns on (Breast ties, Pancreatic slightly loses)
    labels = {
        "Chondrosarcoma": (18, -6),
        "Prostate Carcinoma": (-18, 20),
        "Small Cell Lung Carcinoma": (-20, 26),
        "Non-Small Cell Lung Carcinoma": (-22, -34),
        "Breast Carcinoma": (20, 26),
        "Pancreatic Carcinoma": (20, 16),
    }
    for ct, (dx, dy) in labels.items():
        if ct not in t.index:
            continue
        px, py = sx(t.minority[ct]), sy(t.gain[ct])
        rad = max(3.0, (t.n[ct] ** 0.5) * 1.75)
        ax_, ay = px + dx, py + dy
        gap = rad + 3
        ux = dx / (dx * dx + dy * dy) ** 0.5
        uy = dy / (dx * dx + dy * dy) ** 0.5
        o.append(f'<line x1="{px + ux * gap:.1f}" y1="{py + uy * gap:.1f}" '
                 f'x2="{ax_ - ux * 3:.1f}" y2="{ay - uy * 3:.1f}" '
                 f'stroke="{BASELINE}" stroke-width="1"/>')
        o.append(txt(ax_, ay + 4, ct, 10.5, INK,
                     "start" if dx > 0 else "end"))

    # bubble size key
    kx, ky = x0 + 16, yt + 24
    o.append(txt(kx, ky - 10, "cell lines in type", 10, INK2))
    off = 0
    for nn in (10, 40, 80):
        rad = (nn ** 0.5) * 1.75
        o.append(f'<circle cx="{kx + 16:.1f}" cy="{ky + off + rad:.1f}" r="{rad:.1f}" '
                 f'fill="{SERIES}" fill-opacity="0.5" stroke="{SURFACE}" stroke-width="2"/>')
        o.append(txt(kx + 40, ky + off + rad + 4, str(nn), 10, INK2))
        off += rad * 2 + 8
    return "\n".join(o)


def bins_panel(t):
    x0, x1, yt, yb = PB
    maj = 100 - t.minority
    spec = [(0, 60, "<60%"), (60, 80, "60\u201380%"),
            (80, 95, "80\u201395%"), (95, 101, "\u226595%")][::-1]
    rows = []
    for lo, hi, lab in spec:
        s = t[(maj >= lo) & (maj < hi)]
        rows.append((lab, s.gain.mean(), int(s.n.sum()), len(s)))

    ymin, ymax = -10.0, 52.0
    sy = lambda v: yb - (v - ymin) / (ymax - ymin) * (yb - yt)
    step = (x1 - x0) / len(rows)
    bw = step * 0.56

    o = [txt(x0, yt - 34, "Grouped by how one-sided the type is", 14, INK, weight="600"),
         txt(x0, yt - 14, "same 42 types, pooled", 10.5, INK2)]

    for g in (0, 10, 20, 30, 40, 50):
        y = sy(g)
        o.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}" '
                 f'stroke="{GRID}" stroke-width="1"/>')
        o.append(txt(x0 - 12, y + 4, f"{g:+d}" if g else "0", 10.5, INK2, "end"))

    for i, ((lab, v, lines, k), col) in enumerate(zip(rows, RAMP)):
        cx = x0 + step * (i + 0.5)
        top, zero = sy(max(v, 0)), sy(0)
        h = abs(sy(v) - zero)
        o.append(f'<rect x="{cx - bw / 2:.1f}" y="{(top if v >= 0 else zero):.1f}" '
                 f'width="{bw:.1f}" height="{max(h, 1.2):.1f}" rx="3" fill="{col}"/>')
        ly = (top - 10) if v >= 0 else (zero + h + 18)
        o.append(txt(cx, ly, f"{v:+.1f}", 14, INK, "middle", weight="700"))
        o.append(txt(cx, yb + 22, lab, 11, INK2, "middle"))
        o.append(txt(cx, yb + 40, f"{k} types", 9.5, INK2, "middle"))
        o.append(txt(cx, yb + 53, f"{lines} lines", 9.5, INK2, "middle"))

    o.append(f'<line x1="{x0}" y1="{sy(0):.1f}" x2="{x1}" y2="{sy(0):.1f}" '
             f'stroke="{BASELINE}" stroke-width="1.5"/>')
    o.append(txt((x0 + x1) / 2, yb + 82, "Share of cell lines in the majority class",
                 11.5, INK2, "middle"))
    o.append(f'<text transform="translate({x0 - 56},{(yt + yb) / 2}) rotate(-90)" '
             f'font-family="{FONT}" font-size="11.5" fill="{INK2}" '
             f'text-anchor="middle">Mean RNA gain (points)</text>')
    return "\n".join(o)


def main():
    t = load()
    body = "\n".join([
        f'<rect width="{W}" height="{H}" fill="{SURFACE}"/>',
        txt(56, 54, "RNA expression earns its keep where tissue identity runs out",
            23, INK, weight="700"),
        txt(56, 84, "Nutlin-3a response, 943 GDSC2 cell lines across 42 tumour types.  "
                    "Gain = best RNA model minus the cancer-type-only baseline.", 12.5, INK2),
        txt(56, 104, "Positive = RNA beats tissue identity alone.", 12.5, INK2),
        scatter_panel(t),
        bins_panel(t),
    ])
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" '
           f'width="{W}" height="{H}">\n{body}\n</svg>\n')
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(svg, encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}  ({len(svg)} bytes)")


if __name__ == "__main__":
    main()
