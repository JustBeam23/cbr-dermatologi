# -*- coding: utf-8 -*-
"""
make_cbr_diagram.py
====================
Membuat diagram siklus CBR (Case-Based Reasoning Cycle) bergaya Aamodt &
Plaza (1994): New Case -> Retrieve -> Reuse -> Revise -> Retain -> Case Base,
untuk dilampirkan pada bagian Metodologi artikel dan slide presentasi.
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Circle, FancyBboxPatch
from matplotlib.path import Path

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")

fig, ax = plt.subplots(figsize=(8, 8))
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
ax.axis("off")

center = (5, 5)
radius = 3.0

stages = [
    {"name": "RETRIEVE", "sub": "Mengambil k kasus\nmirip (similarity)", "angle": 90, "color": "#065A82"},
    {"name": "REUSE", "sub": "Voting mayoritas\nberbobot similarity", "angle": 18, "color": "#1C7293"},
    {"name": "REVISE", "sub": "Validasi solusi oleh\npakar / ground truth", "angle": -54, "color": "#21295C"},
    {"name": "RETAIN", "sub": "Simpan kasus baru\nke case base", "angle": -126, "color": "#F96167"},
]

import math

positions = {}
for s in stages:
    rad = math.radians(s["angle"])
    x = center[0] + radius * math.cos(rad)
    y = center[1] + radius * math.sin(rad)
    positions[s["name"]] = (x, y)

# Lingkaran tengah: Case Base
case_base_circle = Circle(center, 1.15, facecolor="#E7E8D1", edgecolor="#36454F", linewidth=1.8, zorder=3)
ax.add_patch(case_base_circle)
ax.text(center[0], center[1] + 0.18, "CASE BASE", ha="center", va="center",
        fontsize=11, fontweight="bold", color="#36454F", zorder=4)
ax.text(center[0], center[1] - 0.28, "(420 kasus\nterdiagnosis)", ha="center", va="center",
        fontsize=8, color="#36454F", zorder=4)

# Kasus baru (New Problem) - di atas, terpisah
new_case_pos = (center[0], center[1] + radius + 1.6)
new_case_box = FancyBboxPatch((new_case_pos[0] - 1.05, new_case_pos[1] - 0.4), 2.1, 0.8,
                               boxstyle="round,pad=0.08,rounding_size=0.12",
                               facecolor="#FFFFFF", edgecolor="#36454F", linewidth=1.6, zorder=3)
ax.add_patch(new_case_box)
ax.text(new_case_pos[0], new_case_pos[1], "Kasus Baru\n(Gejala Pasien)", ha="center", va="center",
        fontsize=9.5, fontweight="bold", color="#36454F", zorder=4)

# Panah dari kasus baru ke RETRIEVE
arrow0 = FancyArrowPatch(new_case_pos, positions["RETRIEVE"],
                          connectionstyle="arc3,rad=0.0",
                          arrowstyle="-|>", mutation_scale=18,
                          color="#36454F", linewidth=1.8, zorder=2,
                          shrinkA=22, shrinkB=42)
ax.add_patch(arrow0)

# Boks tiap tahap (mengelilingi case base, searah jarum jam)
order = ["RETRIEVE", "REUSE", "REVISE", "RETAIN"]
box_w, box_h = 2.5, 1.15
for name in order:
    x, y = positions[name]
    s = next(st for st in stages if st["name"] == name)
    box = FancyBboxPatch((x - box_w / 2, y - box_h / 2), box_w, box_h,
                          boxstyle="round,pad=0.08,rounding_size=0.14",
                          facecolor=s["color"], edgecolor="none", zorder=3)
    ax.add_patch(box)
    ax.text(x, y + 0.22, s["name"], ha="center", va="center",
            fontsize=12, fontweight="bold", color="white", zorder=4)
    ax.text(x, y - 0.3, s["sub"], ha="center", va="center",
            fontsize=7.6, color="white", zorder=4)

# Panah antar tahap (mengelilingi lingkaran, searah jarum jam) menggunakan arc
def curved_arrow(p1, p2, rad=0.25):
    arrow = FancyArrowPatch(p1, p2, connectionstyle=f"arc3,rad={rad}",
                             arrowstyle="-|>", mutation_scale=16,
                             color="#888888", linewidth=1.6, zorder=1,
                             shrinkA=38, shrinkB=38)
    ax.add_patch(arrow)

curved_arrow(positions["RETRIEVE"], positions["REUSE"], rad=-0.3)
curved_arrow(positions["REUSE"], positions["REVISE"], rad=-0.3)
curved_arrow(positions["REVISE"], positions["RETAIN"], rad=-0.3)
curved_arrow(positions["RETAIN"], positions["RETRIEVE"], rad=-0.3)

# Panah dari RETAIN -> Case Base (menyimpan)
arrow_retain = FancyArrowPatch(positions["RETAIN"], center,
                                connectionstyle="arc3,rad=0.15",
                                arrowstyle="-|>", mutation_scale=14,
                                color="#F96167", linewidth=1.4, zorder=2,
                                linestyle="--", shrinkA=35, shrinkB=22)
ax.add_patch(arrow_retain)

ax.set_title("Siklus Case-Based Reasoning (CBR) untuk Diagnosis Penyakit Kulit",
             fontsize=13, fontweight="bold", pad=14)

fig.tight_layout()
out = os.path.join(RESULTS_DIR, "cbr_cycle_diagram.png")
fig.savefig(out, dpi=200, bbox_inches="tight")
plt.close(fig)
print(f"Tersimpan: {out}")
