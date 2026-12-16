#!/usr/bin/env python3
"""Generate methodology diagrams for the dissertation."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path

plt.rcParams.update({"font.family": "serif", "figure.dpi": 300})

C_DARK = "#1f3a5f"; C_MID = "#5b8db8"; C_LIGHT = "#a8c4dc"
C_ACCENT = "#8c3b3b"; C_GREY = "#6e6e6e"; C_BG = "#eef3f8"

out = Path("figures"); out.mkdir(exist_ok=True)


def box(ax, x, y, w, h, text, fc=C_BG, ec=C_DARK, tc="#111111", fs=9, bold=False):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.04",
                       linewidth=1.1, edgecolor=ec, facecolor=fc)
    ax.add_patch(p)
    ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=fs,
            weight="bold" if bold else "normal", color=tc, wrap=True)


def arrow(ax, x1, y1, x2, y2, colour=C_DARK, style="-|>"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                 mutation_scale=14, linewidth=1.1, color=colour))


# ---------------------------------------------------------------------------
# Diagram 1: end-to-end pipeline (CRISP-DM aligned)
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.2, 8.6))
ax.set_xlim(0, 10); ax.set_ylim(0, 20); ax.axis("off")

box(ax, 1, 18.4, 8, 1.1, "1,000 public GitHub repositories\n(language = HCL, \u2265 5 stars)",
    fc="white", bold=True)
arrow(ax, 5, 18.4, 5, 17.7)

box(ax, 1, 16.5, 8, 1.1, "Shallow clone + static analysis (Checkov)\npassed / failed / skipped per resource-check")
arrow(ax, 5, 16.5, 5, 15.8)

box(ax, 0.3, 14.3, 4.4, 1.4,
    "Feature extraction\nDependency-free HCL parser \u2192\n61 configuration features per resource",
    fc=C_LIGHT)
box(ax, 5.3, 14.3, 4.4, 1.4,
    "Label derivation\nFAILED if \u22651 check fails, else PASSED\n+ worst-case CVSS severity",
    fc=C_LIGHT)
arrow(ax, 2.5, 14.3, 4.3, 13.5)
arrow(ax, 7.5, 14.3, 5.7, 13.5)

box(ax, 1, 12.1, 8, 1.3,
    "Join on normalised resource address\n52,578 labelled resources (52.9% FAILED / 47.1% PASSED)",
    fc="white", bold=True)
arrow(ax, 5, 12.1, 5, 11.4)

box(ax, 1, 10.1, 8, 1.1,
    "Repository-grouped split (no repo in both sides)\n641 train repos / 161 test repos",
    fc=C_BG)
arrow(ax, 5, 10.1, 5, 9.4)

# three model tasks
box(ax, 0.3, 7.3, 3.0, 1.7, "Task 1\nBinary\nmisconfig?", fc=C_MID, tc="white", bold=True)
box(ax, 3.5, 7.3, 3.0, 1.7, "Task 2\nSeverity\n(CVSS band)", fc=C_MID, tc="white", bold=True)
box(ax, 6.7, 7.3, 3.0, 1.7, "Task 3\nMulti-label\n(which checks)", fc=C_MID, tc="white", bold=True)
for cx in (1.8, 5.0, 8.2):
    arrow(ax, 5, 10.1 - 0.0, cx, 9.0) if False else None
arrow(ax, 4, 10.1, 1.8, 9.0)
arrow(ax, 5, 10.1, 5.0, 9.0)
arrow(ax, 6, 10.1, 8.2, 9.0)

for cx in (1.8, 5.0, 8.2):
    arrow(ax, cx, 7.3, cx, 6.6)
box(ax, 1, 5.3, 8, 1.1,
    "Random Forest (300 trees) with leakage guard\nassert no label-derived feature present",
    fc="white", bold=True)
arrow(ax, 5, 5.3, 5, 4.6)

box(ax, 0.3, 2.8, 4.4, 1.5,
    "Evaluation\nHeld-out 161 repos\nAblation \u00b7 learning curves",
    fc=C_LIGHT)
box(ax, 5.3, 2.8, 4.4, 1.5,
    "Deployment\nInference on unseen .tf\nNo scanner required",
    fc=C_LIGHT)
arrow(ax, 3.5, 5.3, 2.5, 4.3)
arrow(ax, 6.5, 5.3, 7.5, 4.3)

box(ax, 1, 0.7, 8, 1.1,
    "Per-resource risk report: prediction \u00b7 probability \u00b7 severity \u00b7 likely checks",
    fc=C_DARK, tc="white", bold=True)
arrow(ax, 2.5, 2.8, 4, 1.8)
arrow(ax, 7.5, 2.8, 6, 1.8)

ax.set_title("Figure 3.1  End-to-end methodology pipeline", fontsize=12, weight="bold", y=1.005)
fig.savefig(out / "fig_pipeline.png", bbox_inches="tight")
plt.close(fig)
print("[saved] figures/fig_pipeline.png")


# ---------------------------------------------------------------------------
# Diagram 2: the leakage problem, v1 vs v2
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.4, 5.2))
ax.set_xlim(0, 12); ax.set_ylim(0, 8.5); ax.axis("off")

# v1 (leaking)
ax.text(3, 8.1, "First design (leaking)", ha="center", fontsize=11, weight="bold", color=C_ACCENT)
box(ax, 0.4, 6.2, 5.2, 1.0, "Feature: check_name\n\u201cEnsure S3 bucket is not public\u201d", fc="white")
box(ax, 0.4, 4.6, 5.2, 1.0, "Label: verdict for that check\nFAILED", fc="#f3e0e0", ec=C_ACCENT)
arrow(ax, 3, 6.2, 3, 5.6, colour=C_ACCENT)
ax.text(3, 3.9, "The feature names the rule\nthat produced the label", ha="center",
        fontsize=8.5, style="italic", color=C_ACCENT)
box(ax, 0.4, 2.2, 5.2, 1.1, "Result: severity acc 1.00\nmulti-label F1 0.99", fc="#f3e0e0", ec=C_ACCENT, bold=True)
ax.text(3, 1.2, "Model reconstructs the labelling\nfunction, not the security", ha="center",
        fontsize=8.5, color=C_ACCENT)

# divider
ax.plot([6, 6], [0.6, 7.6], color=C_GREY, linewidth=0.8, linestyle=":")

# v2 (corrected)
ax.text(9, 8.1, "Corrected design", ha="center", fontsize=11, weight="bold", color=C_DARK)
box(ax, 6.4, 6.2, 5.2, 1.0, "Features: parsed configuration\nhas_open_cidr, wildcard, encryption \u2026", fc="white")
box(ax, 6.4, 4.6, 5.2, 1.0, "Label: resource verdict\nFAILED / PASSED", fc=C_BG, ec=C_DARK)
arrow(ax, 9, 6.2, 9, 5.6, colour=C_DARK)
ax.text(9, 3.9, "Features describe the code,\nnot the analysis of it", ha="center",
        fontsize=8.5, style="italic", color=C_DARK)
box(ax, 6.4, 2.2, 5.2, 1.1, "Result: held-out acc 0.91\nseverity acc 0.92", fc=C_BG, ec=C_DARK, bold=True)
ax.text(9, 1.2, "Lower, credible, and it\ngeneralises to unseen repos", ha="center",
        fontsize=8.5, color=C_DARK)

ax.set_title("Figure 4.1  Label leakage and its correction", fontsize=12, weight="bold", y=1.02)
fig.savefig(out / "fig_leakage.png", bbox_inches="tight")
plt.close(fig)
print("[saved] figures/fig_leakage.png")
