# =============================================================================
# R3 graphical abstract (Reviewer 1, Comments 1-2)
# Values are copied from the manuscript tables / analysis outputs:
#   REHAB24-6 person-weighted balanced accuracy: exercise prevalence 0.538, HistGBC V0 0.688 (Table 5)
#   gain .149, 95% CI [.084, .237], 10 subjects (Table 4)
#   HistGBC pooled balanced accuracy by exercise (REHAB_ERROR_BY_EXERCISE.csv; Suppl. Table S8):
#   E1 .686, E2 .591, E3 .776, E4 .790, E5 .485, E6 .569
#   MobiPhysio MAE: exercise median 9.55, best pose model 9.55; difference -0.02 [-0.30, 0.24], 24 participants (Tables 3-4)
# Output: graphical_abstract_R3.png (600 dpi) and .pdf; fails loudly on text overlap,
#         text outside the canvas, or any font below 7.5 pt.
# =============================================================================
import sys, os, itertools
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, Polygon
from matplotlib import font_manager

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
FONT = "Inter" if any("Inter" in f.name for f in font_manager.fontManager.ttflist) else "DejaVu Sans"
plt.rcParams.update({"font.family": FONT, "svg.fonttype": "none", "pdf.fonttype": 42})

NAVY, GREY, LIGHT = "#173A5E", "#A9B4C2", "#F3F6F9"
GREEN, ORANGE, SKY, YEL = "#009E73", "#D55E00", "#56B4E9", "#E69F00"   # Okabe-Ito
TXT, MUTED = "#1F2A37", "#4B5563"

W, H = 16, 9
fig = plt.figure(figsize=(W, H), dpi=100, facecolor=LIGHT)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
texts = []
def T(x, y, s, size, **kw):
    kw.setdefault("color", TXT)
    t = ax.text(x, y, s, fontsize=size, **kw); texts.append(t); return t
def card(x, y, w, h, top=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12",
                                fc="white", ec="#D5DCE4", lw=1.2))
    if top: ax.add_patch(Rectangle((x, y + h - 0.09), w, 0.09, fc=top, ec="none"))

# ---- title ------------------------------------------------------------------
T(0.55, 8.42, "Pose descriptors from video separated instructed exercise errors,", 25, weight="bold", color=NAVY, va="center")
T(0.55, 7.88, "but did not predict expert scores beyond knowing the exercise", 25, weight="bold", color=NAVY, va="center")
T(0.55, 7.38, "Two public datasets without patients, analysed separately because their outcomes differ; "
              "every person was left out of training and tested as new", 13.5, color=MUTED, va="center")

# ---- How card -----------------------------------------------------------------
card(0.55, 1.62, 3.3, 5.35)
T(2.2, 6.55, "How", 18, weight="bold", ha="center", va="center")
# camera icon
ax.add_patch(FancyBboxPatch((1.0, 5.55), 0.95, 0.55, boxstyle="round,pad=0,rounding_size=0.06", fc=NAVY, ec="none"))
ax.add_patch(Polygon([[1.95, 5.83], [2.25, 6.03], [2.25, 5.62]], fc=NAVY, ec="none"))
ax.add_patch(Circle((1.38, 5.825), 0.15, fc=SKY, ec="white", lw=1.5))
T(2.55, 5.83, "RGB video", 14, va="center")
ax.annotate("", xy=(1.45, 5.05), xytext=(1.45, 5.42), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.4))
# stick figure
pts = [(1.45, 4.62), (1.40, 4.25), (1.30, 3.95), (1.55, 3.70), (1.42, 3.40)]
ax.plot([p[0] for p in pts], [p[1] for p in pts], color="#0072B2", lw=3, solid_capstyle="round", zorder=2)
ax.add_patch(Circle((1.45, 4.75), 0.12, fc="white", ec="#0072B2", lw=2.5, zorder=3))
for p in pts[1:]: ax.add_patch(Circle(p, 0.045, fc=YEL, ec="none", zorder=4))
ax.plot([1.40, 1.72], [4.25, 4.18], color="#0072B2", lw=3, zorder=2)
ax.add_patch(Circle((1.72, 4.18), 0.045, fc=YEL, ec="none", zorder=4))
T(2.55, 4.20, "147 pose\ndescriptors", 14, va="center", linespacing=1.15)
ax.annotate("", xy=(1.45, 2.98), xytext=(1.45, 3.30), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.4))
for i, c in enumerate([GREY, GREY, GREY, YEL]):
    x0 = 0.98 + i * 0.30
    ax.add_patch(Circle((x0, 2.72), 0.075, fc=c, ec="none"))
    ax.add_patch(FancyBboxPatch((x0 - 0.11, 2.45), 0.22, 0.16, boxstyle="round,pad=0,rounding_size=0.06", fc=c, ec="none"))
T(2.55, 2.58, "New person", 14, va="center")
T(2.2, 1.98, "Benchmark: a prediction\nfrom the exercise alone", 12.5, color=MUTED, ha="center", va="center", linespacing=1.2)

# ---- REHAB24-6 card -------------------------------------------------------------
cx, cw = 4.15, 5.9
card(cx, 1.62, cw, 5.35, top=GREEN)
T(cx + 0.3, 6.52, "REHAB24-6", 14, weight="bold", color=GREEN, va="center")
T(cx + 1.62, 6.52, "10 healthy volunteers; correct vs instructed error", 12, color=MUTED, va="center")
T(cx + 0.3, 6.08, "Separated instructed errors in new people", 17, weight="bold", color=GREEN, va="center")
T(cx + 0.3, 5.62, "Balanced accuracy per subject", 12.5, color=MUTED, va="center")
bx0, bscale = cx + 1.75, 3.2          # bars start at 0; 1.0 maps to 3.2 units
def bxa(v): return bx0 + v * bscale
for lab, v, col, y in [("Exercise only", 0.538, GREY, 5.12), ("Pose model", 0.688, GREEN, 4.58)]:
    T(cx + 0.3, y, lab, 13, va="center")
    ax.add_patch(Rectangle((bx0, y - 0.17), bxa(v) - bx0, 0.34, fc=col, ec="none"))
    T(bxa(v) + 0.1, y, f"{v:.2f}", 14, weight="bold", color=(GREEN if col == GREEN else MUTED), va="center")
ax.plot([bxa(0.5)] * 2, [4.30, 5.38], ls=(0, (3, 2)), color=TXT, lw=1.1)
T(bxa(0.5), 4.16, "chance", 10.5, color=MUTED, ha="center", va="center")
# per-exercise strip
T(cx + 0.3, 3.62, "By exercise (pose model)", 12.5, color=MUTED, va="center")
sx0, sx1, sy = cx + 0.45, cx + cw - 0.45, 2.98
def sxa(v): return sx0 + (v - 0.40) / 0.45 * (sx1 - sx0)      # 0.40 .. 0.85
ax.plot([sx0, sx1], [sy, sy], color="#D5DCE4", lw=6, solid_capstyle="round", zorder=1)
ax.plot([sxa(0.5)] * 2, [sy - 0.22, sy + 0.22], ls=(0, (3, 2)), color=TXT, lw=1.1, zorder=2)
per_ex = {"E1": .686, "E2": .591, "E3": .776, "E4": .790, "E5": .485, "E6": .569}
for k, v in per_ex.items():
    ax.add_patch(Circle((sxa(v), sy), 0.085, fc=GREEN if v >= .6 else YEL, ec="white", lw=1.2, zorder=3))
for v, lab in [(0.485, ".485"), (0.790, ".790")]:
    T(sxa(v), sy - 0.36, lab, 11.5, ha="center", va="center", weight="bold")
T(sxa(0.5), sy + 0.36, "chance", 10.5, color=MUTED, ha="center", va="center")
T(cx + 0.3, 2.30, "Accuracy differed widely; three of six (yellow) were below .60", 12, color=TXT, va="center")
T(cx + 0.3, 1.80, "Gain over exercise only +0.15 (95% CI 0.08 to 0.24); 10 subjects", 11.5, color=MUTED, va="center")

# ---- MobiPhysio card --------------------------------------------------------------
mx, mw = 10.35, 5.1
card(mx, 1.62, mw, 5.35, top=ORANGE)
T(mx + 0.3, 6.52, "MobiPhysio", 14, weight="bold", color=ORANGE, va="center")
T(mx + 1.6, 6.52, "24 physiotherapy students", 12, color=MUTED, va="center")
T(mx + 0.3, 6.08, "No better than knowing the exercise", 17, weight="bold", color=ORANGE, va="center")
T(mx + 0.3, 5.62, "Error vs expert score, 0–100 (lower is better)", 12.5, color=MUTED, va="center")
for lab, v, col, y in [("Exercise only", 9.55, GREY, 5.12), ("Pose model", 9.55, ORANGE, 4.58)]:
    T(mx + 0.3, y, lab, 13, va="center")
    x0 = mx + 1.75; w = v / 12 * 2.3
    ax.add_patch(Rectangle((x0, y - 0.17), w, 0.34, fc=col, ec="none"))
    T(x0 + w + 0.1, y, f"{v:.2f}", 14, weight="bold", color=(ORANGE if col == ORANGE else MUTED), va="center")
T(mx + 0.3, 3.85, "Within exercises, predicted and expert", 12.5, va="center")
T(mx + 0.3, 3.50, "scores were nearly uncorrelated", 12.5, va="center")
T(mx + 0.3, 2.95, "Raters agreed closely (ICC = .915),", 12.5, va="center")
T(mx + 0.3, 2.60, "so the gap is information the", 12.5, va="center")
T(mx + 0.3, 2.25, "descriptors did not capture", 12.5, va="center")
T(mx + 0.3, 1.80, "Difference −0.02 (95% CI −0.30 to 0.24); 24 people", 11.5, color=MUTED, va="center")

# ---- banner -----------------------------------------------------------------------
ax.add_patch(FancyBboxPatch((0.55, 0.30), 14.9, 0.95, boxstyle="round,pad=0,rounding_size=0.15", fc=NAVY, ec="none"))
T(8.0, 0.92, "Applies to the descriptors and models tested in these two non-patient datasets", 15.5,
  weight="bold", color="white", ha="center", va="center")
T(8.0, 0.55, "Not evidence about markerless pose estimation in general, and not suitable for autonomous clinical scoring",
  13, color="white", ha="center", va="center")

# ---- QA gates -----------------------------------------------------------------------
fig.canvas.draw(); rend = fig.canvas.get_renderer()
bbs = [(t.get_text()[:30], t.get_window_extent(rend)) for t in texts]
fw, fh = fig.bbox.width, fig.bbox.height
for n, b in bbs:
    assert b.x0 >= 0 and b.y0 >= 0 and b.x1 <= fw and b.y1 <= fh, f"text outside canvas: {n}"
for (n1, b1), (n2, b2) in itertools.combinations(bbs, 2):
    assert not b1.overlaps(b2), f"text overlap: {n1!r} / {n2!r}"
assert min(t.get_fontsize() for t in texts) >= 7.5, "font below 7.5 pt"
# card bounds: text inside cards must not cross card right edges
for t, (n, b) in zip(texts, bbs):
    x1 = ax.transData.inverted().transform((b.x1, b.y1))[0]
    assert x1 <= 15.45 + 1e-6, f"text beyond right card edge: {n}"
os.makedirs(OUT, exist_ok=True)
fig.savefig(os.path.join(OUT, "graphical_abstract_R3.png"), dpi=600, facecolor=LIGHT)
fig.savefig(os.path.join(OUT, "graphical_abstract_R3.pdf"), facecolor=LIGHT)
print("=== QA SUMMARY ===")
print(f"font={FONT}; texts={len(texts)}; min font={min(t.get_fontsize() for t in texts)} pt; overlaps=0; outside=0")
print("saved:", os.path.join(OUT, "graphical_abstract_R3.png"), "(600 dpi) and .pdf")
