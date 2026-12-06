#!/usr/bin/env python
"""Pipeline flowchart for the paper (figures/pipeline_flowchart.pdf and .png).
Counts are read from the analysis outputs, not typed in."""
import json
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]; D = ROOT / "data/m31"
s = json.loads((D / "stage1_summary_corr.json").read_text())
cn = json.loads((D / "corrected_numbers.json").read_text())
vet = pd.read_csv(D / "stage1_vetting.csv")
n_agn = int(vet.classification.str.contains("AGN").sum())
lo = min(cn["drift_offset_range"]["W1"][0], cn["drift_offset_range"]["W2"][0])
hi = max(cn["drift_offset_range"]["W1"][1], cn["drift_offset_range"]["W2"][1])

PURPLE, TEAL, GRAY = ("#EEEDFE", "#534AB7", "#3C3489"), ("#E1F5EE", "#0F6E56", "#085041"), ("#F1EFE8", "#5F5E5A", "#444441")
fig, ax = plt.subplots(figsize=(3.5, 5.6))
ax.set_xlim(0, 100); ax.set_ylim(0, 160); ax.axis("off")

def box(xc, yc, w, h, title, sub, col):
    fill, edge, txt = col
    ax.add_patch(FancyBboxPatch((xc - w / 2, yc - h / 2), w, h, boxstyle="round,pad=0,rounding_size=2",
                                fc=fill, ec=edge, lw=0.6))
    ax.text(xc, yc + 2.6, title, ha="center", va="center", fontsize=7.5, color=txt, weight="bold")
    ax.text(xc, yc - 3.0, sub, ha="center", va="center", fontsize=6.3, color=edge)

def arrow(x1, y1, x2, y2):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", lw=0.6, color="0.35", mutation_scale=7))

steps = [
    ("Archive data", "NEOWISE-R, AllWISE, unTimely, ZTF, Gaia DR3", PURPLE),
    ("Visit light curves", f"{s['n_detections']:,} detections, {s['n_sources_with_lc']:,} sources", PURPLE),
    ("Drift correction", f"stable-star ensemble, {lo:+.2f} to {hi:+.2f} mag", PURPLE),
    ("Slow-riser selection", f"{s['n_sources_w1w2_min_visits']:,} sources tested, cuts fixed", PURPLE),
    ("Survivors", f"{s['n_candidates']} sources", TEAL),
]
ys = [148, 124, 100, 76, 52]
for (t, sub, c), y in zip(steps, ys):
    box(50, y, 86, 15, t, sub, c)
for y1, y2 in zip(ys[:-1], ys[1:]):
    arrow(50, y1 - 7.5, 50, y2 + 7.5)
xs = [17, 50, 83]
for x in xs:
    ax.plot([50, 50, x], [44.5, 36, 36], color="0.35", lw=0.6) if x != 50 else None
    arrow(x, 36 if x != 50 else 44.5, x, 27.5)
box(17, 20, 31, 15, "AT 2025abao", "recovered blind", TEAL)
box(50, 20, 31, 15, f"{n_agn} AGN", "Gaia, X-ray", GRAY)
box(83, 20, 31, 15, "RSG J0046", "new candidate", TEAL)
fig.tight_layout(pad=0.2)
for ext in ("pdf", "png"):
    fig.savefig(ROOT / f"figures/pipeline_flowchart.{ext}", dpi=300)
print("saved figures/pipeline_flowchart.pdf/.png")
