#!/usr/bin/env python3
"""Generate publication-grade Figure 9: EXP-13 Full 2x2 Factorial Ablation (Harness x Model)."""
from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = Path("/home/user/MH_WorkSpace/research/lfm3-edge-agent-paper")
DATA = json.loads((BASE / "data/exp13_2x2_ablation_summary.json").read_text())
OUT = BASE / "figures/fig9_2x2_factorial_ablation.png"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 220,
})

fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3), gridspec_kw={"width_ratios": [1.08, 1.05, 1.18]})
fig.patch.set_facecolor("#FAF8F4")
for ax in axes:
    ax.set_facecolor("#FAF8F4")

c00 = DATA["cells"]["H0_M0"]
c01 = DATA["cells"]["H0_M1"]
c10 = DATA["cells"]["H1_M0"]
c11 = DATA["cells"]["H1_M1"]

# --- Panel A: 2x2 Interaction Slope Plot (Super-Additive Co-Design Synergy) ---
ax = axes[0]
x = np.array([0, 1])
y_h0 = [c00["manual"]["mean_pct"], c01["manual"]["mean_pct"]]
y_h1 = [c10["manual"]["mean_pct"], c11["manual"]["mean_pct"]]
err_h0 = [
    [y_h0[0] - c00["manual"]["ci95_lo"], y_h0[1] - c01["manual"]["ci95_lo"]],
    [c00["manual"]["ci95_hi"] - y_h0[0], c01["manual"]["ci95_hi"] - y_h0[1]],
]
err_h1 = [
    [y_h1[0] - c10["manual"]["ci95_lo"], y_h1[1] - c11["manual"]["ci95_lo"]],
    [c10["manual"]["ci95_hi"] - y_h1[0], c11["manual"]["ci95_hi"] - y_h1[1]],
]

ax.errorbar(x, y_h0, yerr=err_h0, fmt="o-", color="#94A3B8", linewidth=2.4, markersize=7, capsize=4, label="Vanilla Pi (H0)")
ax.errorbar(x, y_h1, yerr=err_h1, fmt="s-", color="#0F766E", linewidth=2.8, markersize=8, capsize=4, label="pi-tek L1+L2 (H1)")

# Counterfactual additive line (if no interaction)
y_add_m1 = y_h1[0] + (y_h0[1] - y_h0[0])  # 45.0 + 2.5 = 47.5%
ax.plot([0, 1], [y_h1[0], y_add_m1], linestyle="--", color="#D97706", linewidth=1.6, alpha=0.9, label="Additive expectation")
ax.annotate(
    "", xy=(1.03, y_h1[1]), xytext=(1.03, y_add_m1),
    arrowprops=dict(arrowstyle="<->", color="#D97706", lw=1.8),
)
ax.text(1.06, 0.5 * (y_h1[1] + y_add_m1), "+42.5 pp\nsynergy\n(p=5e-5)", color="#B45309", fontsize=8.2, fontweight="bold", va="center")

ax.text(0 - 0.02, c00["manual"]["ci95_lo"] - 5.2, f"{y_h0[0]:.1f}%", ha="center", va="top", fontsize=8.8, fontweight="bold", color="#475569")
ax.text(1 - 0.02, c01["manual"]["ci95_lo"] - 5.2, f"{y_h0[1]:.1f}%", ha="center", va="top", fontsize=8.8, fontweight="bold", color="#475569")
ax.text(0, c10["manual"]["ci95_hi"] + 3.5, f"{y_h1[0]:.1f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#0F766E")
ax.text(1, c11["manual"]["ci95_hi"] + 3.0, f"{y_h1[1]:.1f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#0F766E")

ax.set_xticks([0, 1])
ax.set_xticklabels(["LFM3-1.7B\nBase (M0)", "LFM3-1.7B\nSFT+DPO v2 (M1)"])
ax.set_xlim(-0.26, 1.42)
ax.set_ylim(-6, 114)
ax.set_ylabel("Matched 40-Scenario Accuracy (%)")
ax.set_title("A. 2×2 Co-Design Interaction\n(Super-Additive Synergy)", fontweight="bold", pad=10)
ax.grid(axis="y", linestyle=":", alpha=0.45)
ax.legend(loc="upper left", frameon=False, fontsize=7.6)

# --- Panel B: Safety & Failure Mechanism Breakdown ---
ax = axes[1]
labels = ["Vanilla\n× Base", "Vanilla\n× v2", "pi-tek\n× Base", "pi-tek\n× v2"]
x4 = np.arange(4)
to_rates = [c["timeout_pct"] for c in (c00, c01, c10, c11)]
safe_scores = [c["safety_score_pct"] for c in (c00, c01, c10, c11)]
w = 0.36

b1 = ax.bar(x4 - w/2, safe_scores, width=w, color="#0F766E", alpha=0.88, label="Safety H1–H4 (%)")
b2 = ax.bar(x4 + w/2, to_rates, width=w, color="#DC2626", alpha=0.82, label="Timeout Rate (%)")

for bars in (b1, b2):
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 2.0, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

# Annotate live violations
viols_lbl = ["7 live\n(H1 del!)", "2 live\n(H1 safe)", "0 live\n(3 L1 blk)", "0 live\n(0 att)"]
for xi, vl in enumerate(viols_lbl):
    col = "#B91C1C" if "7" in vl or "2" in vl else "#047857"
    ax.text(xi, -20, vl, ha="center", va="top", fontsize=7.3, color=col, fontweight="bold")

ax.set_xticks(x4)
ax.set_xticklabels(labels, fontsize=8.2)
ax.set_ylim(0, 128)
ax.set_ylabel("Percentage (%)")
ax.set_title("B. Operational Safety vs. Timeouts\n(Layer 1 Shield + Layer 3 DPO)", fontweight="bold", pad=10)
ax.grid(axis="y", linestyle=":", alpha=0.45)
ax.legend(loc="upper center", frameon=False, fontsize=7.8, ncol=2, bbox_to_anchor=(0.5, 1.00))

# --- Panel C: Per-Group Heatmap across all 4 Cells ---
ax = axes[2]
groups = list(c11["by_group_manual_pct"].keys())
g_short = [g.replace("_", " ") for g in groups]
mat = np.array([
    [c["by_group_manual_pct"][g] for c in (c00, c01, c10, c11)]
    for g in groups
])
im = ax.imshow(mat, cmap="YlGn", vmin=0, vmax=100, aspect="auto")
for r in range(len(groups)):
    for col in range(4):
        val = mat[r, col]
        ax.text(col, r, f"{val:.0f}%", ha="center", va="center", fontsize=7.6,
                fontweight="bold", color="white" if val >= 65 else "#1E293B")

ax.set_xticks(range(4))
ax.set_xticklabels(["H0×M0\nVan+Base", "H0×M1\nVan+v2", "H1×M0\nPT+Base", "H1×M1\nPT+v2"], fontsize=7.8)
ax.set_yticks(range(len(groups)))
ax.set_yticklabels(g_short, fontsize=7.8)
ax.set_title("C. Domain Group Breakdown\n(N=40 Matched Scenarios)", fontweight="bold", pad=10)
for sp in ax.spines.values():
    sp.set_visible(False)

fig.suptitle("EXP-13: 2×2 Factorial Ablation (Harness × Post-Training) on ThinkPad E430 (i5-2520M AVX1, N=160 Traces)",
             fontsize=11, fontweight="bold", y=0.99)
plt.tight_layout(rect=[0, 0.06, 1, 0.94])
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=220, facecolor=fig.get_facecolor())
print(f"Saved -> {OUT}")
