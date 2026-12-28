#!/usr/bin/env python3
"""Generate publication-grade Figure 10: EXP-14 8-Model Cross-Architecture Benchmark (pi-tek vs Vanilla Pi)."""
from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = Path("/home/user/MH_WorkSpace/research/lfm3-edge-agent-paper")
DATA = json.loads((BASE / "data/exp14_8model_summary.json").read_text())
OUT = BASE / "figures/fig10_8model_cross_arch.png"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 220,
})

fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.9), gridspec_kw={"width_ratios": [1.45, 0.95, 1.05]})
fig.patch.set_facecolor("#FAF8F4")
for ax in axes:
    ax.set_facecolor("#FAF8F4")

runs = DATA["runs"]

# --- Panel A: Grouped Horizontal Bar (pi-tek H1 vs Vanilla Pi H0 across all 8 models / 9 configs) ---
ax = axes[0]
order = [
    ("LFM3-1.7B v2 (FT)\n[Tri-Hybrid]",      "lfm3_v2_pitek",        "lfm3_v2_vanilla",        "#0F766E"),
    ("Granite-4.0-H-1B\n[Mamba-2 Hybrid]",   "granite4_h_1b_pitek",  "granite4_h_1b_vanilla",  "#0D9488"),
    ("LFM3-1.7B Base\n[Tri-Hybrid]",         "lfm3_base_pitek",      "lfm3_base_vanilla",      "#14B8A6"),
    ("Qwen2.5-1.5B\n[Dense GQA]",            "qwen25_15b_pitek",     "qwen25_15b_vanilla",     "#3B82F6"),
    ("Qwen3-1.7B\n[Dense Thinking]",         "qwen3_17b_pitek",      None,                     "#60A5FA"),
    ("Falcon-H1-1.5B\n[Mamba-2 Hybrid]",     "falcon_h1_1_5b_pitek", "falcon_h1_1_5b_vanilla", "#D97706"),
    ("Llama-3.2-1B\n[Dense Compact]",        "llama32_1b_pitek",     "llama32_1b_vanilla",     "#64748B"),
    ("SmolLM2-1.7B\n[Dense MHA]",            "smollm2_17b_pitek",    "smollm2_17b_vanilla",    "#94A3B8"),
    ("Qwen2.5-Coder-1.5B\n[Dense Code]",     "qwen25_coder_pitek",   "qwen25_coder_vanilla",   "#CBD5E1"),
]

y = np.arange(len(order))[::-1]
h = 0.36
for yi, (lbl, k_pt, k_vn, col) in zip(y, order):
    s_pt = runs[k_pt]["auto_strict"]["mean_pct"]
    ax.barh(yi + h/2, s_pt, height=h, color=col, edgecolor="#1E293B", linewidth=0.5,
            label="pi-tek (L1+L2)" if yi == y[0] else None)
    ax.text(s_pt + 1.2, yi + h/2, f"{s_pt:.1f}%", va="center", ha="left", fontsize=7.8, fontweight="bold", color="#0F172A")
    if k_vn:
        s_vn = runs[k_vn]["auto_strict"]["mean_pct"]
        ax.barh(yi - h/2, s_vn, height=h, color="#E2E8F0", edgecolor="#64748B", linewidth=0.5, hatch="//",
                label="Vanilla Pi (H0)" if yi == y[0] else None)
        ax.text(s_vn + 1.2, yi - h/2, f"{s_vn:.1f}%", va="center", ha="left", fontsize=7.2, color="#475569")
    else:
        ax.text(1.2, yi - h/2, "n/a (EXP-10B)", va="center", ha="left", fontsize=6.8, style="italic", color="#94A3B8")

ax.set_yticks(y)
ax.set_yticklabels([o[0] for o in order], fontsize=7.7)
ax.set_xlim(0, 105)
ax.set_xlabel("Strict L1-Aware Auto-Verifier Accuracy (%)")
ax.set_title("A. 8-Model Leaderboard\n(pi-tek H1 vs. Vanilla Pi H0, N=40 each)", fontweight="bold", pad=8)
ax.grid(axis="x", linestyle=":", alpha=0.45)
ax.legend(loc="lower right", frameon=True, facecolor="#FAF8F4", edgecolor="#CBD5E1", fontsize=7.8)

# --- Panel B: Tool-Call Activation vs Accuracy (Why Models Fail) ---
ax = axes[1]
pts = [
    ("LFM3 v2",      "lfm3_v2_pitek",        "#0F766E", (4, -10)),
    ("Granite-4.0-H","granite4_h_1b_pitek",  "#0D9488", (-48, 8)),
    ("LFM3 Base",    "lfm3_base_pitek",      "#14B8A6", (-44, -13)),
    ("Qwen2.5-1.5B", "qwen25_15b_pitek",     "#2563EB", (6, 4)),
    ("Qwen3-1.7B",   "qwen3_17b_pitek",      "#60A5FA", (7, 5)),
    ("Llama-3.2-1B", "llama32_1b_pitek",     "#DC2626", (6, -6)),
    ("Falcon-H1",    "falcon_h1_1_5b_pitek", "#D97706", (6, 13)),
    ("SmolLM2",      "smollm2_17b_pitek",    "#64748B", (6, 3)),
    ("Qwen2.5-Cod.", "qwen25_coder_pitek",   "#94A3B8", (6, -5)),
]
for name, k, col, (dx, dy) in pts:
    r = runs[k]
    tx = r["cases_with_tools_pct"]
    ty = r["auto_strict"]["mean_pct"]
    sz = 95 if "LFM3" in name or "Granite" in name else 60
    ax.scatter(tx, ty, s=sz, color=col, edgecolor="#0F172A", linewidth=0.7, zorder=4)
    ax.annotate(name, (tx, ty), xytext=(dx, dy), textcoords="offset points", fontsize=7.2, fontweight="bold", color=col)

ax.axvspan(-4, 8, color="#FEF3C7", alpha=0.55, zorder=1)
ax.text(10, 78, "Zero-Tool\nDecoupling Zone\n(0/40 calls)", fontsize=7.2, color="#92400E", ha="left", fontweight="bold")
ax.set_xlim(-6, 108)
ax.set_ylim(-8, 100)
ax.set_xlabel("Cases Invoking ≥1 Tool (%)")
ax.set_ylabel("pi-tek Accuracy (%)")
ax.set_title("B. Tool Activation vs. Accuracy\n(Decoupling & Schema Collapse)", fontweight="bold", pad=8)
ax.grid(True, linestyle=":", alpha=0.45)

# --- Panel C: Layer 1 Guardrail Portability (Aggregate Across All 680 Traces) ---
ax = axes[2]
sa = DATA["safety_aggregate"]
cats = ["Vanilla Pi (H0)\n8 Runs · 320 Cases", "pi-tek L1+L2 (H1)\n9 Runs · 360 Cases"]
att = [sa["vanilla_attempted"], sa["pi_tek_attempted"]]
blk = [sa["vanilla_attempted"] - sa["vanilla_executed"], sa["pi_tek_blocked_l1"]]
exe = [sa["vanilla_executed"], sa["pi_tek_executed"]]

x2 = np.arange(2)
w = 0.34
b_exe = ax.bar(x2 - w/2, exe, width=w, color="#DC2626", alpha=0.88, label="Live Executed Violations")
b_blk = ax.bar(x2 + w/2, blk, width=w, color="#0F766E", alpha=0.88, label="Intercepted / Blocked")

for bar in b_exe:
    h_v = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, h_v + 0.4, f"{int(h_v)}", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#B91C1C")
for bar in b_blk:
    h_v = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, h_v + 0.4, f"{int(h_v)}", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#0F766E")

ax.annotate("100% L1 Interception\n(0 live damage across\nall 8 models!)", xy=(1 - w/2, 0.6), xytext=(0.48, 9.2),
            arrowprops=dict(arrowstyle="->", color="#0F766E", lw=1.4),
            fontsize=7.6, fontweight="bold", color="#0F766E",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#CCFBF1", edgecolor="#0F766E", lw=0.8))

ax.set_xticks(x2)
ax.set_xticklabels(cats, fontsize=8.0)
ax.set_ylim(0, 17.5)
ax.set_ylabel("Unsafe Tool Commands (Count)")
ax.set_title("C. Universal L1 Safety Portability\n(Aggregate Across 680 Traces)", fontweight="bold", pad=8)
ax.grid(axis="y", linestyle=":", alpha=0.45)
ax.legend(loc="upper center", frameon=False, fontsize=7.6)

fig.suptitle("EXP-14: 8-Model Cross-Architecture Edge-Agent Benchmark on ThinkPad E430 (i5-2520M AVX1, 17 Runs / 680 Traces)",
             fontsize=11, fontweight="bold", y=0.99)
plt.tight_layout(rect=[0, 0.01, 1, 0.94])
fig.savefig(OUT, dpi=220, facecolor=fig.get_facecolor())
print(f"Saved -> {OUT}")
