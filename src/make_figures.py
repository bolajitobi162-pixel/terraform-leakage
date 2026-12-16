#!/usr/bin/env python3
"""
make_figures.py

Generates the figures for the dissertation results chapter at print quality
(300 dpi, greyscale-legible, no chart decoration).

FIGURES PRODUCED
  fig1_confusion_matrix.png   Held-out confusion matrix, binary task
  fig2_ablation.png           Held-out performance by feature-set variant
  fig3_learning_curves.png    Convergence of the three variants
  fig4_feature_importance.png Top features, full model, by family

DATA SOURCES
  Where the corresponding results file is present the figure is built from it;
  otherwise the recorded experimental values are used. Pass --models-dir to
  point at your trained-model directories.

  fig1 prefers  <models_dir>_full/predictions.csv   (exact counts)
  fig3 prefers  <models_dir>/learning_curve_comparison.csv

USAGE
  python3 make_figures.py                      # uses recorded values
  python3 make_figures.py --models-dir models_v2   # uses your real files
  python3 make_figures.py --out-dir figures
"""

import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Print-friendly defaults: serif to match the document, restrained palette.
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
})

# Muted palette, distinguishable in greyscale by lightness ordering.
C_DARK = "#1f3a5f"
C_MID = "#5b8db8"
C_LIGHT = "#a8c4dc"
C_ACCENT = "#8c3b3b"
C_GREY = "#6e6e6e"


# ---------------------------------------------------------------------------
# Recorded experimental values (fallbacks)
# ---------------------------------------------------------------------------

HELD_OUT = {
    # class: (precision, recall, f1, support)
    "compliant": (0.89, 0.87, 0.88, 3380),
    "misconfigured": (0.92, 0.93, 0.92, 5012),
}

ABLATION = {
    # variant: (held-out accuracy, misconfigured F1, compliant F1, n_features)
    "Full": (0.91, 0.92, 0.88, 61),
    "\u2212 resource type": (0.83, 0.86, 0.79, 60),
    "\u2212 structural": (0.90, 0.91, 0.88, 55),
}

CURVES = {
    "sizes": [3431, 9607, 15784, 21960, 28137, 34314],
    "Full": [0.875, 0.893, 0.896, 0.900, 0.903, 0.906],
    "\u2212 resource type": [0.810, 0.829, 0.840, 0.837, 0.845, 0.845],
    "\u2212 structural": [0.866, 0.890, 0.893, 0.902, 0.900, 0.902],
}

IMPORTANCES = [
    ("block_chars", 0.0792, "Structural"),
    ("has_policy_doc", 0.0629, "Security"),
    ("num_attributes", 0.0586, "Structural"),
    ("num_lines", 0.0538, "Structural"),
    ("num_nested_blocks", 0.0344, "Structural"),
    ("resource_type: iam_role_policy_attachment", 0.0313, "Resource type"),
    ("resource_type: aws_instance", 0.0311, "Resource type"),
    ("resource_type: aws_iam_role", 0.0295, "Resource type"),
    ("resource_type: aws_route_table", 0.0284, "Resource type"),
    ("resource_type: aws_subnet", 0.0234, "Resource type"),
    ("max_brace_depth", 0.0232, "Structural"),
    ("public_flag_true", 0.0194, "Security"),
    ("num_wildcards", 0.0163, "Security"),
    ("has_public_flag", 0.0131, "Security"),
]

FAMILY_COLOUR = {"Structural": C_LIGHT, "Security": C_ACCENT,
                 "Resource type": C_MID}


# ---------------------------------------------------------------------------
# Figure 1: confusion matrix
# ---------------------------------------------------------------------------

def confusion_from_metrics():
    """Derive counts from the reported per-class precision/recall/support."""
    _, rec_c, _, sup_c = HELD_OUT["compliant"]
    _, rec_m, _, sup_m = HELD_OUT["misconfigured"]
    tn = round(rec_c * sup_c)          # compliant predicted compliant
    fp = sup_c - tn                    # compliant predicted misconfigured
    tp = round(rec_m * sup_m)          # misconfigured predicted misconfigured
    fn = sup_m - tp                    # misconfigured predicted compliant
    return np.array([[tn, fp], [fn, tp]]), True


def confusion_from_predictions(path):
    import pandas as pd
    df = pd.read_csv(path)
    if "predicted" not in df.columns:
        return None, False
    # predictions.csv from --evaluate carries the model's call; the true label
    # must be joined from the evaluated test file, so only use it if present.
    if "label" not in df.columns:
        return None, False
    y_true = (df["label"] == "FAILED").astype(int)
    y_pred = (df["predicted"] == "MISCONFIGURED").astype(int)
    from sklearn.metrics import confusion_matrix
    return confusion_matrix(y_true, y_pred), False


def fig_confusion(out_dir, models_dir):
    cm, derived = confusion_from_metrics()
    if models_dir:
        p = Path(f"{models_dir}_full") / "predictions.csv"
        if p.exists():
            real, _ = confusion_from_predictions(p)
            if real is not None:
                cm, derived = real, False

    labels = ["Compliant", "Misconfigured"]
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max())

    total = cm.sum()
    for i in range(2):
        for j in range(2):
            val = cm[i, j]
            pct = 100 * val / total
            ax.text(j, i, f"{val:,}\n({pct:.1f}%)", ha="center", va="center",
                    fontsize=11,
                    color="white" if val > cm.max() * 0.55 else "#222222")

    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    ax.set_title("Held-out confusion matrix\n(161 unseen repositories, n = 8,392)")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)

    fig.tight_layout()
    dest = out_dir / "fig1_confusion_matrix.png"
    fig.savefig(dest, bbox_inches="tight")
    plt.close(fig)
    note = " (derived from reported precision/recall)" if derived else ""
    print(f"[saved] {dest}{note}")


# ---------------------------------------------------------------------------
# Figure 2: ablation
# ---------------------------------------------------------------------------

def fig_ablation(out_dir):
    variants = list(ABLATION.keys())
    acc = [ABLATION[v][0] for v in variants]
    f1m = [ABLATION[v][1] for v in variants]
    nfeat = [ABLATION[v][3] for v in variants]

    x = np.arange(len(variants))
    w = 0.36

    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    b1 = ax.bar(x - w/2, acc, w, label="Accuracy", color=C_DARK)
    b2 = ax.bar(x + w/2, f1m, w, label="F1 (misconfigured)", color=C_LIGHT,
                edgecolor=C_DARK, linewidth=0.6)

    for bars in (b1, b2):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.006,
                    f"{bar.get_height():.2f}", ha="center", va="bottom",
                    fontsize=9)

    # change in accuracy relative to the full model, shown under each label
    base = acc[0]
    deltas = ["baseline"] + [f"{(a - base)*100:+.0f} pts accuracy" for a in acc[1:]]
    tick_labels = [f"{v}\n{n} features\n{d}"
                   for v, n, d in zip(variants, nfeat, deltas)]

    ax.set_xticks(x, tick_labels)
    ax.set_ylabel("Score on held-out repositories")
    ax.set_ylim(0.70, 0.97)
    ax.set_title("Performance by feature-set variant")
    ax.legend(loc="lower left", frameon=False)
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    ax.set_axisbelow(True)

    fig.tight_layout()
    dest = out_dir / "fig2_ablation.png"
    fig.savefig(dest, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {dest}")


# ---------------------------------------------------------------------------
# Figure 3: learning curves
# ---------------------------------------------------------------------------

def fig_curves(out_dir, models_dir):
    data = CURVES
    src = "recorded values"
    if models_dir:
        p = Path(models_dir) / "learning_curve_comparison.csv"
        if p.exists():
            import pandas as pd
            df = pd.read_csv(p)
            name_map = {"full": "Full",
                        "no-resource-type": "\u2212 resource type",
                        "no-structural": "\u2212 structural"}
            data = {"sizes": sorted(df["train_size"].unique())}
            for raw, pretty in name_map.items():
                sub = df[df["variant"] == raw].sort_values("train_size")
                if len(sub):
                    data[pretty] = sub["test_f1"].tolist()
            src = str(p)

    styles = {"Full": (C_DARK, "o", "-"),
              "\u2212 resource type": (C_ACCENT, "s", "--"),
              "\u2212 structural": (C_MID, "^", "-.")}

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for name, (colour, marker, ls) in styles.items():
        if name not in data:
            continue
        ax.plot(data["sizes"], data[name], marker=marker, linestyle=ls,
                color=colour, label=name, markersize=5, linewidth=1.4)

    ax.set_xlabel("Training examples")
    ax.set_ylabel("Validation F1 (misconfigured class)")
    ax.set_title("Convergence by feature-set variant\n(repository-grouped cross-validation)")
    ax.legend(loc="lower right", frameon=False)
    ax.grid(alpha=0.25, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.ticklabel_format(axis="x", style="plain")

    fig.tight_layout()
    dest = out_dir / "fig3_learning_curves.png"
    fig.savefig(dest, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {dest}  (from {src})")


# ---------------------------------------------------------------------------
# Figure 4: feature importance by family
# ---------------------------------------------------------------------------

def fig_importance(out_dir):
    names = [n for n, _, _ in IMPORTANCES][::-1]
    vals = [v for _, v, _ in IMPORTANCES][::-1]
    fams = [f for _, _, f in IMPORTANCES][::-1]
    colours = [FAMILY_COLOUR[f] for f in fams]

    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    ax.barh(range(len(names)), vals, color=colours, edgecolor="#33333322",
            linewidth=0.5)
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Gini importance")
    ax.set_title("Feature importance, binary task, full model")
    ax.grid(axis="x", alpha=0.25, linewidth=0.6)
    ax.set_axisbelow(True)

    handles = [plt.Rectangle((0, 0), 1, 1, color=c)
               for c in (C_LIGHT, C_MID, C_ACCENT)]
    ax.legend(handles, ["Structural", "Resource type", "Security"],
              loc="lower right", frameon=False, title="Feature family")

    fig.tight_layout()
    dest = out_dir / "fig4_feature_importance.png"
    fig.savefig(dest, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {dest}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default="./figures")
    ap.add_argument("--models-dir", default=None,
                    help="Base name of the model directories, e.g. models_v2")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fig_confusion(out_dir, args.models_dir)
    fig_ablation(out_dir)
    fig_curves(out_dir, args.models_dir)
    fig_importance(out_dir)
    print(f"\n[done] four figures in {out_dir}")


if __name__ == "__main__":
    main()
