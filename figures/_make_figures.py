"""Generate 4 publication-quality figures comparing scGPT vs BetwiXT on HLCA,
plus a T-cell reproduction equivalence plot."""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

# ---------------------------------------------------------------------------
# Style setup
# ---------------------------------------------------------------------------
plt.style.use("default")
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Liberation Sans"],
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.labelweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 1.0,
    "xtick.color": "#333333",
    "ytick.color": "#333333",
    "legend.frameon": False,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})

C_BETWIXT = "#2E86AB"        # BetwiXT primary blue
C_BETWIXT_DARK = "#1B4D6D"   # Dark blue for joint FT
C_BETWIXT_LIGHT = "#A8DADC"  # frozen-head light blue
C_SCGPT = "#E63946"          # scGPT red

OUT_DIR = "/home/shiying/03-tcat/BetwiXT/figures"
os.makedirs(OUT_DIR, exist_ok=True)


def annotate_bars(ax, bars, fmt="{:.3f}", fontsize=9, dy=0.005):
    for bar in bars:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + dy,
            fmt.format(h),
            ha="center", va="bottom",
            fontsize=fontsize, fontweight="bold",
            color="#222222",
        )


# ---------------------------------------------------------------------------
# Figure 1 — Level-3 three-way bar chart
# ---------------------------------------------------------------------------
def fig1_joint_ft_effect(out_path):
    methods = ["BetwiXT\nfrozen-head", "scGPT\n(10ep FT)", "BetwiXT\njoint FT"]
    accuracy    = [0.9273, 0.9354, 0.9459]
    macro_f1    = [0.7817, 0.7687, 0.8567]
    weighted_f1 = [0.9293, 0.9343, 0.9469]

    metric_names = ["Accuracy", "Macro-F1", "Weighted-F1"]
    data = np.array([accuracy, macro_f1, weighted_f1])  # 3 metrics x 3 methods

    n_metrics, n_methods = data.shape
    x = np.arange(n_metrics)
    width = 0.25

    method_colors = [C_BETWIXT_LIGHT, C_SCGPT, C_BETWIXT_DARK]
    method_hatch  = [None, None, "//"]

    fig, ax = plt.subplots(figsize=(9, 5.5))

    for i, (mname, color, hatch) in enumerate(zip(methods, method_colors, method_hatch)):
        offset = (i - 1) * width
        bars = ax.bar(
            x + offset, data[:, i],
            width=width, label=mname,
            color=color, edgecolor="#1B1B1B", linewidth=1.0,
            hatch=hatch,
        )
        annotate_bars(ax, bars, fontsize=9, dy=0.004)

    ax.set_xticks(x)
    ax.set_xticklabels(metric_names, fontweight="bold")
    ax.set_ylabel("Score")
    ax.set_ylim(0.70, 1.00)
    ax.set_yticks(np.arange(0.70, 1.01, 0.05))
    ax.yaxis.grid(True, linestyle=":", linewidth=0.6, alpha=0.6)
    ax.set_axisbelow(True)
    ax.set_title("HLCA Level-3 annotation on held-out donor A47", pad=14)

    leg = ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.12),
        ncol=3, fontsize=10, handlelength=2.0, columnspacing=1.8,
    )
    for txt in leg.get_texts():
        txt.set_fontweight("bold")

    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2 — Multi-level BetwiXT vs scGPT
# ---------------------------------------------------------------------------
def fig2_multilevel_comparison(out_path):
    levels = ["Level 3\n(23 classes)", "Level 4\n(37 classes)", "Level 5\n(14 classes)"]
    betwixt = {
        "accuracy":    [0.9418, 0.8704, 0.8716],
        "macro_f1":    [0.8420, 0.6965, 0.6522],
        "weighted_f1": [0.9428, 0.8681, 0.8680],
    }
    scgpt = {
        "accuracy":    [0.9355, 0.8590, 0.8938],
        "macro_f1":    [0.8106, 0.6085, 0.6989],
        "weighted_f1": [0.9355, 0.8589, 0.8903],
    }

    metric_keys = ["accuracy", "macro_f1", "weighted_f1"]
    metric_titles = ["Accuracy", "Macro-F1", "Weighted-F1"]

    fig, axes = plt.subplots(1, 3, figsize=(14, 5.2), sharey=True)

    x = np.arange(len(levels))
    width = 0.36

    for ax, key, title in zip(axes, metric_keys, metric_titles):
        b_vals = np.array(betwixt[key])
        s_vals = np.array(scgpt[key])

        bars_b = ax.bar(
            x - width / 2, b_vals, width=width, label="BetwiXT",
            color=C_BETWIXT, edgecolor="#1B1B1B", linewidth=1.0,
        )
        bars_s = ax.bar(
            x + width / 2, s_vals, width=width, label="scGPT",
            color=C_SCGPT, edgecolor="#1B1B1B", linewidth=1.0,
        )
        annotate_bars(ax, bars_b, fontsize=8.5, dy=0.005)
        annotate_bars(ax, bars_s, fontsize=8.5, dy=0.005)

        # Winner marker: gold star above whichever group's higher bar
        for i in range(len(levels)):
            if b_vals[i] > s_vals[i]:
                xpos = x[i] - width / 2
                ypos = b_vals[i]
                color = C_BETWIXT
            else:
                xpos = x[i] + width / 2
                ypos = s_vals[i]
                color = C_SCGPT
            ax.scatter(
                xpos, ypos + 0.045, marker="*",
                s=160, color=color, edgecolor="#1B1B1B",
                linewidth=0.8, zorder=5,
            )

        ax.set_xticks(x)
        ax.set_xticklabels(levels, fontweight="bold")
        ax.set_ylim(0.55, 1.00)
        ax.set_yticks(np.arange(0.55, 1.01, 0.05))
        ax.yaxis.grid(True, linestyle=":", linewidth=0.6, alpha=0.6)
        ax.set_axisbelow(True)
        ax.set_title(title)

    axes[0].set_ylabel("Score")

    handles, labels = axes[0].get_legend_handles_labels()
    leg = fig.legend(
        handles, labels,
        loc="upper center", bbox_to_anchor=(0.5, 0.02),
        ncol=2, fontsize=11, handlelength=2.0,
    )
    for txt in leg.get_texts():
        txt.set_fontweight("bold")

    fig.suptitle(
        "Multi-level annotation on A47 — pretraining at Level 3, evaluation at L3 / L4 / L5",
        fontsize=13, fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3 — Level-4 per-class scatter
# ---------------------------------------------------------------------------
def fig3_level4_per_class_scatter(out_path):
    bx_csv = "/home/shiying/03-tcat/Hlca_case/results/11_betwixt_multilevel_no_A47/level4_classification_report.csv"
    sg_csv = "/home/shiying/03-tcat/Hlca_case/results/12_scgpt_multilevel_no_A47/level4_classification_report.csv"

    bx = pd.read_csv(bx_csv, index_col=0)
    sg = pd.read_csv(sg_csv, index_col=0)
    drop_rows = ["accuracy", "macro avg", "weighted avg"]
    bx = bx.drop(index=[r for r in drop_rows if r in bx.index])
    sg = sg.drop(index=[r for r in drop_rows if r in sg.index])

    df = bx[["f1-score", "support"]].rename(columns={"f1-score": "f1_betwixt"}).join(
        sg[["f1-score"]].rename(columns={"f1-score": "f1_scgpt"}), how="inner"
    )
    df = df[df["support"] > 0].copy()

    df["delta"] = df["f1_betwixt"] - df["f1_scgpt"]
    above = df[df["delta"] > 0]
    below = df[df["delta"] < 0]
    eq = df[df["delta"] == 0]

    sizes = np.sqrt(df["support"].values) * 8.0 + 20

    fig, ax = plt.subplots(figsize=(11, 11))

    # Diagonal
    ax.plot([0, 1], [0, 1], color="#888888", linestyle="--", linewidth=1.2, zorder=1)

    # Points
    ax.scatter(
        eq["f1_scgpt"], eq["f1_betwixt"],
        s=np.sqrt(eq["support"].values) * 8.0 + 20,
        color="#BBBBBB", edgecolor="#333333", linewidth=0.6,
        alpha=0.85, zorder=2, label="tie",
    )
    ax.scatter(
        above["f1_scgpt"], above["f1_betwixt"],
        s=np.sqrt(above["support"].values) * 8.0 + 20,
        color="#2A9D8F", edgecolor="#1B4D45", linewidth=0.6,
        alpha=0.85, zorder=3, label="BetwiXT wins",
    )
    ax.scatter(
        below["f1_scgpt"], below["f1_betwixt"],
        s=np.sqrt(below["support"].values) * 8.0 + 20,
        color="#E63946", edgecolor="#7A1620", linewidth=0.6,
        alpha=0.85, zorder=3, label="scGPT wins",
    )

    # Labelled classes
    label_classes = [
        "DC1", "Subpleural fibroblasts", "SMG mucous", "Goblet",
        "Basal resting", "Suprabasal", "Alveolar fibroblasts",
        "T cells proliferating",
    ]
    # Absolute label positions (in data coords). Each is (xytext_x, xytext_y).
    label_positions = {
        "DC1":                   (0.20, 0.70),
        "Subpleural fibroblasts":(0.05, 0.62),
        "SMG mucous":            (0.55, 1.03),
        "Goblet":                (0.55, 0.55),
        "Basal resting":         (0.78, 1.03),
        "Suprabasal":            (0.85, 0.42),
        "Alveolar fibroblasts":  (0.55, 0.30),
        "T cells proliferating": (0.10, 0.10),
    }
    for cls in label_classes:
        if cls not in df.index:
            continue
        x = df.loc[cls, "f1_scgpt"]
        y = df.loc[cls, "f1_betwixt"]
        tx, ty = label_positions.get(cls, (x + 0.02, y + 0.02))
        ax.annotate(
            cls, xy=(x, y), xytext=(tx, ty),
            fontsize=9.5, fontweight="bold", color="#1B1B1B",
            ha="center",
            arrowprops=dict(arrowstyle="-", color="#666666", lw=0.7),
            bbox=dict(
                boxstyle="round,pad=0.2",
                facecolor="white", edgecolor="none", alpha=0.85,
            ),
        )

    ax.set_xlim(-0.03, 1.05)
    ax.set_ylim(-0.03, 1.05)
    ax.set_xlabel("scGPT  F1")
    ax.set_ylabel("BetwiXT  F1")
    ax.yaxis.grid(True, linestyle=":", linewidth=0.5, alpha=0.5)
    ax.xaxis.grid(True, linestyle=":", linewidth=0.5, alpha=0.5)
    ax.set_axisbelow(True)
    ax.set_aspect("equal")
    ax.set_title(
        "Per-class F1 at Level 4 — BetwiXT (above diagonal) vs scGPT (below)",
        pad=14,
    )

    leg = ax.legend(loc="upper left", fontsize=10)
    for txt in leg.get_texts():
        txt.set_fontweight("bold")

    # Top wins annotation box
    top_betwixt = df.sort_values("delta", ascending=False).head(5)
    top_scgpt   = df.sort_values("delta", ascending=True).head(5)

    def _fmt(rows):
        return "\n".join(
            f"  {idx}:  +{abs(r.delta):.2f}" for idx, r in rows.iterrows()
        )

    box_text = (
        "Top BetwiXT wins (Δ F1):\n" + _fmt(top_betwixt) +
        "\n\nTop scGPT wins (Δ F1):\n" + _fmt(top_scgpt)
    )
    ax.text(
        0.98, 0.04, box_text,
        transform=ax.transAxes, va="bottom", ha="right",
        fontsize=9.5, family="monospace",
        bbox=dict(
            boxstyle="round,pad=0.5",
            facecolor="white", edgecolor="#888888", linewidth=0.8, alpha=0.95,
        ),
    )

    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4 — T-cell reproduction parity
# ---------------------------------------------------------------------------
def fig4_tcell_reproduction(out_path):
    metrics = ["ARI\n(z_a_pre)", "ARI\n(z_b_pre)", "ARI\n(z_fused)",
               "AMI\n(z_fused)", "STCAT\naccuracy"]
    original = [0.5829, 0.5461, 0.6048, 0.6577, 0.7950]
    repro    = [0.5784, 0.5399, 0.5970, 0.6486, 0.7784]

    x = np.arange(len(metrics))
    width = 0.38

    fig, ax = plt.subplots(figsize=(9.5, 5.2))

    bars_o = ax.bar(
        x - width / 2, original, width=width,
        label="original `script/17.01b`",
        color="#A8DADC", edgecolor="#1B1B1B", linewidth=1.0,
    )
    bars_r = ax.bar(
        x + width / 2, repro, width=width, label="BetwiXT package",
        color=C_BETWIXT, edgecolor="#1B1B1B", linewidth=1.0,
    )
    annotate_bars(ax, bars_o, fontsize=9, dy=0.005)
    annotate_bars(ax, bars_r, fontsize=9, dy=0.005)

    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontweight="bold")
    ax.set_ylabel("Score")
    ax.set_ylim(0.50, 0.85)
    ax.set_yticks(np.arange(0.50, 0.86, 0.05))
    ax.yaxis.grid(True, linestyle=":", linewidth=0.6, alpha=0.6)
    ax.set_axisbelow(True)
    ax.set_title(
        "T-cell Combined_Healthy reproduction — BetwiXT vs original `script/17.01b`\n"
        + r"$\mathit{All\ metrics\ within\ \sim 0.01-0.017\ of\ original\ (stochastic\ seed\ variation).}$",
        pad=14, fontsize=12,
    )

    leg = ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.18),
        ncol=2, fontsize=10, handlelength=2.0,
    )
    for txt in leg.get_texts():
        txt.set_fontweight("bold")

    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Run all
# ---------------------------------------------------------------------------
def main():
    paths = {
        "fig1": os.path.join(OUT_DIR, "fig1_joint_ft_effect.png"),
        "fig2": os.path.join(OUT_DIR, "fig2_multilevel_comparison.png"),
        "fig3": os.path.join(OUT_DIR, "fig3_level4_per_class_scatter.png"),
        "fig4": os.path.join(OUT_DIR, "fig4_tcell_reproduction.png"),
    }

    fig1_joint_ft_effect(paths["fig1"])
    fig2_multilevel_comparison(paths["fig2"])
    fig3_level4_per_class_scatter(paths["fig3"])
    fig4_tcell_reproduction(paths["fig4"])

    print("\n=== Saved figures ===")
    for k, p in paths.items():
        ok = os.path.exists(p)
        size = os.path.getsize(p) if ok else 0
        print(f"[{'OK' if ok else 'MISSING'}] {p}  ({size} bytes)")


if __name__ == "__main__":
    main()
