"""Common style of the journal figures.

Usage (at the top of a figure script):
    import q1_style as U
    U.apply_style()                      # fonts, axes, frame, colour cycle
    fig, ax = plt.subplots(figsize=(U.W1, 2.4))
    ...
    U.end_labels(ax)                     # series names at the line ends instead of a legend
    U.panel_letter(ax, "a)")             # bold panel letter, upper left
    U.save_figure(fig, "figure.png")     # 600 dpi PNG + vector PDF

Colours, fonts and sizes are set in one place at the top of this file.
"""
import os

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# ---- size: one journal column ~85 mm, two columns up to 160 mm
MM = 1 / 25.4
W1 = 85 * MM          # one column
W2 = 160 * MM         # two columns (up to 175 mm where the journal allows it)
DPI = 600             # line art; a vector PDF is saved as well

# ---- colours (palette checked for colour-vision deficiency)
BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"
CATEGORICAL = [BLUE, ORANGE, GREEN]                          # up to 3 categorical groups, fixed order
SEQUENTIAL = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#0d366b"]   # ordered: light = small
DIV = ["#1c5cab", "#86b6ef", "#f0efec", "#ec9a9a", "#d03b3b"]     # positive/negative: zero is grey
TEXT, TEXT2, AXIS, GREY, GRID, BACKGROUND = "#0b0b0b", "#52514e", "#3a3a38", "#898781", "#e1e0d9", "#f0f4fa"
LINE_STYLES = ["-", "--", ":"]          # colour never carries meaning alone: the line style differs too
MARKERS3 = ["o", "s", "^"]

# ---- reference style of multi-series plots.
# Each series: its own colour (Okabe-Ito) + line style + marker; every second marker is hollow.
# Yellow (#F0E442) comes last: weak on white, used only from the 8th series on.
OKABE_ITO = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#0072B2",
             "#D55E00", "#CC79A7", "#F0E442"]
LINESTYLES = ["-", "--", ":", "-.", (0, (5, 1, 1, 1, 1, 1)),
              (0, (3, 1, 1, 1)), (0, (1, 1)), (0, (8, 2))]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "<"]


def series_style(i):
    """Colour + line style + marker of series i; every second marker is hollow.
    Multi-series plots take their styles only from this function (no hand-written colours)."""
    c = OKABE_ITO[i % len(OKABE_ITO)]
    return dict(color=c, ls=LINESTYLES[i % len(LINESTYLES)],
                marker=MARKERS[i % len(MARKERS)], ms=4, lw=1.3,
                mec=c, mfc="white" if i % 2 else c)


def grey_copy(png):
    """Greyscale copy of a PNG (<name>_grey.png), to check that series stay apart in black-and-white print."""
    from PIL import Image
    stem, ext = os.path.splitext(png)
    out = stem + "_grey" + ext
    Image.open(png).convert("L").save(out, dpi=(DPI, DPI))
    return out


# colour maps for filled fields (instead of rainbow/jet)
CMAP_SEQ = LinearSegmentedColormap.from_list("q1_seq", [BACKGROUND] + SEQUENTIAL)
CMAP_DIV = LinearSegmentedColormap.from_list("q1_div", DIV)
for _c in (CMAP_SEQ, CMAP_DIV):
    try:
        mpl.colormaps.register(_c)
    except ValueError:
        pass


def sequential_colors(n):
    """n ordered colours (light to dark); for n <= 5 taken from the palette itself."""
    if n <= 1:
        return [BLUE]
    if n == 2:
        return [SEQUENTIAL[1], SEQUENTIAL[4]]
    if n == 3:
        return [SEQUENTIAL[0], SEQUENTIAL[2], SEQUENTIAL[4]]
    if n == 4:
        return [SEQUENTIAL[0], SEQUENTIAL[2], SEQUENTIAL[3], SEQUENTIAL[4]]
    if n == 5:
        return list(SEQUENTIAL)
    return [CMAP_SEQ(v) for v in np.linspace(0.25, 1, n)]


def apply_style():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "sans", "mathtext.it": "sans:italic", "mathtext.bf": "sans:bold",
        "mathtext.sf": "sans", "mathtext.cal": "sans", "mathtext.default": "it",
        "font.size": 8,
        "axes.labelsize": 9, "axes.titlesize": 9, "axes.titleweight": "normal",
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "text.color": TEXT, "axes.labelcolor": TEXT,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": TEXT, "ytick.labelcolor": TEXT,
        "xtick.major.width": 0.8, "ytick.major.width": 0.8, "xtick.minor.width": 0.5, "ytick.minor.width": 0.5,
        "xtick.direction": "out", "ytick.direction": "out",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.5, "grid.alpha": 1.0,
        "axes.prop_cycle": mpl.cycler(color=CATEGORICAL),
        "lines.linewidth": 1.3, "lines.markersize": 3.5,
        "legend.frameon": False, "legend.handlelength": 2.2,
        "image.cmap": "q1_seq",
        "figure.dpi": 150, "savefig.dpi": DPI,
        "figure.constrained_layout.use": True,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    })


def panel_letter(ax, s, x=-0.02, y=1.02, ha="right"):
    """Panel letter: upper left, bold, 10 pt."""
    ax.text(x, y, s, transform=ax.transAxes, ha=ha, va="bottom", fontsize=10, fontweight="bold", color=TEXT)


def end_labels(ax, lines=None, texts=None, spacing=9.5, dx=3, fontsize=8):
    """Instead of a legend, the name of each line at its right end, in black text with a small coloured
    marker. Labels are shifted vertically so that they do not overlap."""
    if lines is None:
        lines = [l for l in ax.get_lines() if not l.get_label().startswith("_")]
    if texts is None:
        texts = [l.get_label() for l in lines]
    fig = ax.figure
    fig.canvas.draw()
    T = ax.transData
    P = []
    for l, m in zip(lines, texts):
        x, y = np.asarray(l.get_xdata(), float), np.asarray(l.get_ydata(), float)
        ok = np.isfinite(x) & np.isfinite(y)
        x0, x1 = ax.get_xlim(); y0, y1 = sorted(ax.get_ylim())
        ok &= (x >= min(x0, x1)) & (x <= max(x0, x1)) & (y >= y0) & (y <= y1)
        if not ok.any():
            continue
        k = np.where(ok)[0][-1]
        px, py = T.transform((x[k], y[k]))
        P.append([py, px, x[k], y[k], m, l.get_color()])
    if not P:
        return
    P.sort(key=lambda p: p[0])
    d = spacing * fig.dpi / 72
    yy = [p[0] for p in P]
    for i in range(1, len(yy)):
        yy[i] = max(yy[i], yy[i - 1] + d)
    # labels pushed above the axes are moved back down
    top = ax.get_window_extent().y1 + d
    if yy[-1] > top:
        yy[-1] = top
        for i in range(len(yy) - 2, -1, -1):
            yy[i] = min(yy[i], yy[i + 1] - d)
    for p, y in zip(P, yy):
        ax.annotate(p[4], xy=(p[2], p[3]), xycoords="data",
                    xytext=(dx, (y - p[0]) * 72 / fig.dpi), textcoords="offset points",
                    ha="left", va="center", fontsize=fontsize, color=TEXT, annotation_clip=False)


def empty_area(ax):
    """Area without computed values: light grey hatching, distinct from the lightest colour."""
    import matplotlib.patches as mp
    ax.add_patch(mp.Rectangle((0, 0), 1, 1, transform=ax.transAxes, facecolor="white", edgecolor=GRID,
                              hatch="////", lw=0, zorder=-10))


def contour_labels(ax, cl, fmt, fontsize=7.5):
    """Contour line labels on a white background (readable over dark and light colours)."""
    tx = ax.clabel(cl, fmt=fmt, fontsize=fontsize, inline=True, inline_spacing=3)
    for t in list(tx):
        x, y = ax.transAxes.inverted().transform(ax.transData.transform(t.get_position()))
        if not (0.05 < x < 0.95 and 0.05 < y < 0.95):   # labels clipped at the edge are removed
            t.remove(); tx.remove(t); continue
        t.set_color(TEXT)
        t.set_bbox(dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
    return tx


def contour_labels_placed(ax, cset, fmt, target_y, avoid=(), placed=None, fontsize=7, gap=0.10, margin=0.035):
    """One label per contour level, at a point of the computed contour line (inside the axes), close to
    the height target_y (axes fraction, 0..1) and at least gap (axes fraction) away from the lines in
    avoid (for example the eps = 0 contour) and from labels already placed. The label does not cut the
    line (inline=False) and has a white background. The contour itself is not changed. placed is filled."""
    to_axes = ax.transData + ax.transAxes.inverted()
    avoid_pts = [np.empty((0, 2))]
    for cs in avoid:
        for p in cs.get_paths():
            if len(p.vertices):
                avoid_pts.append(to_axes.transform(p.vertices))
    avoid_pts = np.vstack(avoid_pts)
    placed = placed if placed is not None else []
    spots, labels_fmt = [], {}
    for level, path in zip(cset.levels, cset.get_paths()):
        v = path.vertices
        if level not in fmt or len(v) == 0:
            continue
        a = to_axes.transform(v)
        inside = (a[:, 0] > margin) & (a[:, 0] < 1 - margin) & (a[:, 1] > margin) & (a[:, 1] < 1 - margin)
        if not inside.any():
            continue
        def nearest(pts):
            if len(pts) == 0:
                return np.full(len(a), 1.0)
            return np.min(np.hypot(a[:, None, 0] - pts[None, :, 0], a[:, None, 1] - pts[None, :, 1]), axis=1)
        # labels already placed weigh more than the eps = 0 line: where all lines run together (sign change
        # band), labels are spread along the band instead of stacking
        score = (np.minimum(nearest(avoid_pts), gap) + 2.0 * np.minimum(nearest(np.asarray(placed).reshape(-1, 2)), 2.2 * gap)
                 - 0.5 * np.abs(a[:, 1] - target_y))
        score[~inside] = -np.inf
        k = int(np.argmax(score))
        spots.append(tuple(v[k]))
        placed.append(tuple(a[k]))
        labels_fmt[level] = fmt[level]
    if not spots:
        return []
    # one clabel call per level: with manual positions clabel attaches a label to the nearest line of the
    # given levels, so close lines of different levels must not compete
    for (level, text), spot in zip(labels_fmt.items(), spots):
        ax.clabel(cset, levels=[level], fmt={level: text}, fontsize=fontsize, inline=False, manual=[spot])
    texts = list(cset.labelTexts)
    for t in texts:
        t.set_color(TEXT)
        t.set_bbox(dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.9))
    return texts


def prime_text(s):
    """Replace the apostrophe inside mathtext ($K'$, $c'_0$, $Pe'$) by the prime sign U+2032:
    with the custom sans mathtext the apostrophe is small and set apart from the letter, U+2032 is not.
    Apostrophes outside $...$ are not touched."""
    if "$" not in s or "'" not in s:
        return s
    parts = s.split("$")
    for i in range(1, len(parts), 2):
        parts[i] = parts[i].replace("'", "′")
    return "$".join(parts)


def fix_primes(fig):
    """Apply prime_text to every text of the figure (axis labels, titles, legends, annotations)."""
    from matplotlib.text import Text
    for t in fig.findobj(Text):
        s = t.get_text()
        n = prime_text(s)
        if n != s:
            t.set_text(n)


def _git_state(folder, files):
    """(commit, changed): HEAD at drawing time and which of the given files (figure script, q1_style.py,
    source result files) differ from HEAD or are not tracked by git."""
    import subprocess
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=folder, capture_output=True, text=True,
                              check=True).stdout.strip()
        out = subprocess.run(["git", "status", "--porcelain", "--"] + list(files), cwd=folder,
                             capture_output=True, text=True, check=True).stdout
        changed = sorted(line[3:].strip().strip('"') for line in out.splitlines() if line.strip())
        return head, changed
    except (OSError, subprocess.CalledProcessError):
        return None, None


def write_source_record(path, sources, key_numbers=None, script=None):
    """<figure>_source.json: the result files the figure was drawn from (name, SHA-256), the git commit
    and the key numbers quoted in the caption (the script computes them from the same sources)."""
    import hashlib
    import json
    stem, _ = os.path.splitext(path)
    folder = os.path.dirname(os.path.abspath(path))
    root = os.path.abspath(os.path.join(folder, "..", ".."))
    records = []
    for m in sources:
        m = os.path.abspath(str(m))
        with open(m, "rb") as f:
            sha = hashlib.sha256(f.read()).hexdigest()
        records.append({"file": os.path.relpath(m, root).replace("\\", "/"), "sha256": sha})
    checked = [y["file"] for y in records] + ["tools/q1_style.py"]
    if script:
        checked.append(script.split()[0])
    commit, changed = _git_state(root, checked)
    data = {
        "figure": os.path.relpath(os.path.abspath(path), root).replace("\\", "/"),
        "script": script,
        "sources": records,
        "git_commit": commit,
        "changed_since_commit": changed,
        "key_numbers": key_numbers or {},
    }
    with open(stem + "_source.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")
    return stem + "_source.json"


def save_figure(fig, path, pdf=True, grey=True, sources=None, key_numbers=None, script=None):
    """600 dpi PNG and vector PDF; no software name in the file metadata.
    grey=True: also a greyscale copy of the PNG (<name>_grey.png, black-and-white print check).
    sources: JSON/CSV files the figure was drawn from -> <name>_source.json (SHA-256, commit, key numbers).
    Mathtext primes are fixed before saving (fix_primes)."""
    fix_primes(fig)
    if sources:
        write_source_record(path, sources, key_numbers, script)
    stem, ext = os.path.splitext(path)
    fig.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0.03, metadata={"Software": None})
    if pdf:
        fig.savefig(stem + ".pdf", bbox_inches="tight", pad_inches=0.03,
                    metadata={"Creator": None, "Producer": None, "CreationDate": None})
    plt.close(fig)
    if grey:
        grey_copy(path)
