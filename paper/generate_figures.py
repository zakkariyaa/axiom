"""Generate publication-grade vector PDF & 300-DPI PNG figures for the Axiom paper.

Reads exact measured numbers directly from ../real_bench/real_multigb_results.csv
and embeds the verified dimensionality ablation and thread-scaling measurements.
"""
from __future__ import annotations

import csv
import os
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig_axiom")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

PAPER_DIR = Path(__file__).resolve().parent
FIG_DIR = PAPER_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
CSV_PATH = PAPER_DIR.parent / "benchmarks" / "real_multigb_results.csv"

# Clean academic typography (VLDB / SIGMOD / IEEE style)
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "pdf.fonttype": 42,   # TrueType editable text in vector PDF
    "ps.fonttype": 42,
})

# Colorblind-safe Okabe-Ito inspired palette
COLORS = {
    "Axiom-Balanced": "#005AB5",  # deep blue (hero)
    "Axiom-Fast":     "#1E88E5",  # bright blue
    "Axiom-Ultra":    "#00ACC1",  # cyan-teal
    "Pcodec":         "#E69F00",  # amber-orange
    "FPZIP (LLNL)":   "#D55E00",  # vermilion
    "ZFP (LLNL)":     "#CC79A7",  # magenta-rose
    "ALP (cwida)":    "#009E73",  # emerald green
    "Blosc-Zstd-5":   "#6B7280",  # slate gray
    "Blosc-LZ4-1":    "#9CA3AF",  # light gray
}


def load_csv_aggregates():
    rows = list(csv.DictReader(open(CSV_PATH)))
    # Rename Axiom-* -> Axiom-* for display
    def norm(c: str) -> str:
        return c.replace("Axiom-", "Axiom-")

    # 8T per-domain and float-only (153 files)
    dom = defaultdict(lambda: defaultdict(lambda: [0, 0, 0.0, 0.0, 0]))
    by_f8 = defaultdict(dict)
    for r in rows:
        if int(r["threads"]) != 8:
            continue
        c = norm(r["codec"])
        raw = int(r["raw_bytes"])
        comp = int(r["comp_bytes"])
        te = (raw / 1e6) / float(r["enc_mbs"])
        td = (raw / 1e6) / float(r["dec_mbs"])
        s = dom[r["domain"]][c]
        s[0] += raw; s[1] += comp; s[2] += te; s[3] += td; s[4] += 1
        by_f8[(r["domain"], r["dataset"])][c] = (raw, comp, te, td)

    fp_agg = defaultdict(lambda: [0, 0, 0.0, 0.0, 0])
    all_agg = defaultdict(lambda: [0, 0, 0.0, 0.0, 0])
    for fkey, cmap in by_f8.items():
        for c, (raw, comp, te, td) in cmap.items():
            s = all_agg[c]
            s[0] += raw; s[1] += comp; s[2] += te; s[3] += td; s[4] += 1
        if "ALP (cwida)" in cmap and "FPZIP (LLNL)" in cmap:
            for c, (raw, comp, te, td) in cmap.items():
                s = fp_agg[c]
                s[0] += raw; s[1] += comp; s[2] += te; s[3] += td; s[4] += 1

    return dom, all_agg, fp_agg


def make_fig0_architecture():
    """Clean vector architecture pipeline diagram of Axiom (Axiom v1)."""
    fig, ax = plt.subplots(figsize=(8.6, 3.15))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 38)
    ax.axis("off")

    def box(x, y, w, h, title, sub, fc="#F8FAFC", ec="#334155", lw=1.2, tc="#0F172A", subc="#475569", tsize=8.6):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.35,rounding_size=1.2",
            facecolor=fc, edgecolor=ec, linewidth=lw,
        )
        ax.add_patch(p)
        ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center",
                fontsize=tsize, fontweight="bold", color=tc)
        if sub:
            ax.text(x + w / 2, y + h * 0.27, sub, ha="center", va="center",
                    fontsize=7.2, color=subc, linespacing=1.22)

    def arrow(x1, y1, x2, y2, color="#475569"):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.32",
                            color=color, lw=1.25),
        )

    # Stage 1: Input
    box(1.0, 12.0, 13.5, 14.0, "N-D Array",
        "1D–8D, 10 dtypes\nf64/f32/i8..u64\nNaN / ±Inf / -0.0",
        fc="#EFF6FF", ec="#1D4ED8", tc="#1E3A8A")

    # Stage 2: Non-Finite Overlay & Deterministic Chunker
    box(17.5, 12.0, 15.5, 14.0, "PIPE_ND & Chunker",
        "Exact NaN/Inf overlay\nDeterministic K chunks\nO(slice) seek table",
        fc="#F0FDF4", ec="#15803D", tc="#14532D")
    arrow(14.8, 19.0, 17.2, 19.0)

    # Stage 3: 3 Parallel Regime Pipelines (stacked vertically)
    box(36.5, 26.2, 23.5, 9.6, "Exact Lattice + IntMult",
        "Global / Col+Q10 / Viterbi Row\nCentered quasi-divisor (tag 254)",
        fc="#FFFBEB", ec="#B45309", tc="#78350F", tsize=8.2)
    box(36.5, 14.2, 23.5, 9.6, "2-D & 3-D Predictor Bank",
        "15× 2D (MED, Lorenzo, Q10 lift)\n6× 3D (3D-Lorenzo, T1-MED, lift)",
        fc="#EFF6FF", ec="#005AB5", tc="#003D7A", tsize=8.2)
    box(36.5, 2.2, 23.5, 9.6, "Native IEEE-754 Float Pred",
        "Binary64 PDE / Lorenzo / Regress\nFP_CONTRACT OFF -> ULP delta",
        fc="#FDF2F8", ec="#BE185D", tc="#831843", tsize=8.2)

    for y_t in (31.0, 19.0, 7.0):
        arrow(33.3, 19.0, 36.2, y_t, color="#64748B")

    # Stage 4: Residual Coders (Balanced/Fast vs Ultra)
    box(63.8, 19.5, 19.5, 13.5, "Quarter-Octave rANS",
        "Zero-header 256-sym bijection\n4-way 32-bit rANS + raw offsets\n(Balanced / Fast / Max)",
        fc="#EFF6FF", ec="#005AB5", lw=1.5, tc="#003D7A", tsize=8.3)
    box(63.8, 4.5, 19.5, 12.2, "SIMD-BP128 Fast Path",
        "4-lane NEON/AVX2 bit-pack\nNative 32-bit blocks (tag 40..44)\nSparse outliers (Ultra mode)",
        fc="#ECFEFF", ec="#0E7490", lw=1.4, tc="#155E75", tsize=8.3)

    for y_s in (31.0, 19.0, 7.0):
        arrow(60.3, y_s, 63.5, 26.2, color="#64748B")
    arrow(60.3, 19.0, 63.5, 10.6, color="#0E7490")
    arrow(60.3, 31.0, 63.5, 10.6, color="#0E7490")

    # Stage 5: Output .ax Frame
    box(86.5, 11.8, 12.5, 14.4, ".ax Frame",
        "Axiom v1 header\nSelf-describing\nXXH64 verified\nCross-ISA exact",
        fc="#F1F5F9", ec="#0F172A", lw=1.5, tc="#0F172A", tsize=8.5)
    arrow(83.6, 26.2, 86.2, 20.5, color="#005AB5")
    arrow(83.6, 10.6, 86.2, 17.5, color="#0E7490")

    # Stage headers at top
    headers = [
        (7.7, "1. Input"),
        (25.2, "2. Safety & Parallelism"),
        (48.2, "3. Reversible Transform Regimes"),
        (73.5, "4. Entropy / SIMD Packing"),
        (92.7, "5. Archive"),
    ]
    for hx, hl in headers:
        ax.text(hx, 37.2, hl, ha="center", va="center", fontsize=8.0,
                fontweight="bold", color="#334155")

    fig.tight_layout(pad=0.25)
    fig.savefig(FIG_DIR / "fig0_architecture.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig0_architecture.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig1_pareto(fp_agg):
    """Pareto Frontier: Compression Ratio vs Decode Speed (153 Float Arrays, 6.37 GB, 8T)."""
    fig, ax = plt.subplots(figsize=(6.4, 3.9))

    order = [
        "Axiom-Balanced", "Axiom-Fast", "Axiom-Ultra",
        "Pcodec", "FPZIP (LLNL)", "ZFP (LLNL)",
        "ALP (cwida)", "Blosc-Zstd-5", "Blosc-LZ4-1",
    ]
    markers = {
        "Axiom-Balanced": ("*", 190),
        "Axiom-Fast":     ("D", 72),
        "Axiom-Ultra":    ("^", 85),
        "Pcodec":         ("o", 72),
        "FPZIP (LLNL)":   ("s", 68),
        "ZFP (LLNL)":     ("P", 76),
        "ALP (cwida)":    ("v", 76),
        "Blosc-Zstd-5":   ("X", 74),
        "Blosc-LZ4-1":    ("h", 74),
    }

    pts = {}
    for c in order:
        raw, comp, te, td, n = fp_agg[c]
        rat = raw / comp
        dec_gbs = (raw / 1e9) / td
        pts[c] = (dec_gbs, rat)

    # Connect Axiom preset curve
    ax_xs = [pts[c][0] for c in ("Axiom-Balanced", "Axiom-Fast", "Axiom-Ultra")]
    ax_ys = [pts[c][1] for c in ("Axiom-Balanced", "Axiom-Fast", "Axiom-Ultra")]
    ax.plot(ax_xs, ax_ys, color="#005AB5", lw=1.6, ls="-", alpha=0.55, zorder=2)

    # Plot each codec
    for c in order:
        x, y = pts[c]
        mk, sz = markers[c]
        edge = "#0F172A" if c.startswith("Axiom") else "white"
        ax.scatter(x, y, s=sz, marker=mk, color=COLORS[c], edgecolors=edge,
                   linewidths=0.9, zorder=4)

    # Custom carefully-tuned label offsets (zero overlaps!)
    offsets = {
        "Axiom-Balanced": (-14, 10, "right"),
        "Axiom-Fast":     (-14, -10, "right"),
        "Axiom-Ultra":    (-12, -13, "right"),
        "Pcodec":         (10, 5, "left"),
        "FPZIP (LLNL)":   (9, 2, "left"),
        "ZFP (LLNL)":     (0, -18, "center"),
        "ALP (cwida)":    (-4, 17, "center"),
        "Blosc-Zstd-5":   (9, 5, "left"),
        "Blosc-LZ4-1":    (-10, -4, "right"),
    }
    for c in order:
        x, y = pts[c]
        dx, dy, ha = offsets[c]
        label = c if c != "ZFP (LLNL)" else "ZFP (finite*)"
        weight = "bold" if c.startswith("Axiom") else "normal"
        col = "#003D7A" if c.startswith("Axiom") else "#1E293B"
        ax.annotate(
            f"{label}\n({y:.2f}×, {x:.1f} GB/s)",
            xy=(x, y), xytext=(dx, dy),
            textcoords="offset points", ha=ha, va="center",
            fontsize=7.6, fontweight=weight, color=col,
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.6) if abs(dx) > 10 or abs(dy) > 11 else None,
        )

    ax.set_xscale("log")
    ax.set_xlim(0.35, 36.0)
    ax.set_ylim(1.36, 2.45)
    ax.set_xticks([0.5, 1, 2, 5, 10, 20, 30])
    ax.set_xticklabels(["0.5", "1", "2", "5", "10", "20", "30"])
    ax.set_xlabel("Decode Throughput (GB/s, 8 threads, log scale)  →  Faster")
    ax.set_ylabel("Compression Ratio (Raw / Compressed)  →  Smaller")
    ax.set_title("Pareto Frontier: 153 Real Float32/Float64 Arrays (6.37 GB, 8 Threads)")

    # "Better" directional hint in top-right
    ax.text(0.98, 0.96, "↑ Higher ratio, faster decode →", transform=ax.transAxes,
            ha="right", va="top", fontsize=7.8, style="italic", color="#475569",
            bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec="#CBD5E1", lw=0.7))

    fig.tight_layout(pad=0.4)
    fig.savefig(FIG_DIR / "fig1_pareto.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig1_pareto.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig2_domains(dom):
    """2x3 Small-Multiples Domain Ratio Comparison (zero scale distortion)."""
    panels = [
        ("SDRBench Hurricane-ISABEL (3-D f32)", "Hurricane-ISABEL\n(13× 3-D f32, 1.30 GB)"),
        ("SDRBench CESM-ATM (2-D f32)",         "CESM-ATM Climate\n(77× 2-D f32, 2.00 GB)"),
        ("SDRBench Miranda (3-D f64)",          "Miranda Turbulence\n(7× 3-D f64, 2.11 GB)"),
        ("NYC Taxi Q1-2024 Parquet (1-D f64+NaN)", "NYC Taxi Parquet\n(36× 1-D f64+NaN, 917 MB)"),
        ("Multi-Domain Public (10 real datasets)", "Multi-Domain Public\n(10 mixed dtypes, 20.7 MB)"),
        ("Sealed Scientific Holdouts (12 arrays)", "Sealed Scientific Holdouts\n(12 unseen arrays, 27.6 MB)"),
    ]
    codecs = ["Axiom-Balanced", "Axiom-Fast", "Pcodec", "FPZIP (LLNL)", "ZFP (LLNL)", "ALP (cwida)", "Blosc-Zstd-5"]
    short = ["Ax-B", "Ax-F", "Pcod", "FPZ", "ZFP", "ALP", "Zstd"]

    fig, axes = plt.subplots(2, 3, figsize=(8.6, 4.7))
    axes = axes.ravel()

    for ax, (dkey, title) in zip(axes, panels):
        dmap = dom[dkey]
        vals = []
        cols = []
        for c in codecs:
            raw, comp, _, _, cnt = dmap[c]
            vals.append((raw / comp) if cnt > 0 else 0.0)
            cols.append(COLORS[c])

        x = np.arange(len(codecs))
        bars = ax.bar(x, vals, width=0.68, color=cols, edgecolor="#1E293B", linewidth=0.5, zorder=3)
        # Highlight Axiom-Balanced bar with slightly thicker dark outline
        bars[0].set_linewidth(1.1)

        ymax = max(vals) * 1.24
        ax.set_ylim(0, ymax)
        ax.set_xticks(x)
        ax.set_xticklabels(short, fontsize=7.5, rotation=20, ha="right")
        ax.set_title(title, fontsize=8.6, pad=5)
        ax.grid(axis="x", visible=False)

        for bar, v in zip(bars, vals):
            if v > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, v + ymax * 0.025,
                        f"{v:.2f}×" if v < 10 else f"{v:.1f}×",
                        ha="center", va="bottom", fontsize=6.9,
                        fontweight="bold" if bar is bars[0] else "normal",
                        color="#0F172A")

    axes[0].set_ylabel("Compression Ratio (×)")
    axes[3].set_ylabel("Compression Ratio (×)")
    fig.suptitle("Domain-by-Domain Compression Ratio Across All 6 Real Workloads (8 Threads)",
                 fontsize=10.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.96], h_pad=1.0, w_pad=0.6)
    fig.savefig(FIG_DIR / "fig2_domains.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig2_domains.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig3_ablation_scaling():
    """Two-panel engineering figure: (a) 1D vs 2D vs 3D ablation; (b) 1T..8T decode scaling."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.35))

    # Panel (a): Dimensionality Ablation on Hurricane-ISABEL (100 MB each, Axiom-Balanced 8T)
    fields = ["Pf48\n(Pressure)", "TCf48\n(Temp.)", "Uf48\n(Wind U)"]
    mb_1d = [59.33, 52.43, 64.48]
    mb_2d = [57.82, 50.56, 62.86]
    mb_3d = [41.67, 41.40, 54.03]
    mb_pc = [59.92, 52.68, 64.87]

    x = np.arange(len(fields))
    w = 0.20
    b_pc = ax1.bar(x - 1.5 * w, mb_pc, w, label="Pcodec (1-D)", color=COLORS["Pcodec"], edgecolor="#1E293B", lw=0.5, zorder=3)
    b_1d = ax1.bar(x - 0.5 * w, mb_1d, w, label="Axiom (1-D flat)", color="#94A3B8", edgecolor="#1E293B", lw=0.5, zorder=3)
    b_2d = ax1.bar(x + 0.5 * w, mb_2d, w, label="Axiom (2-D fold)", color="#60A5FA", edgecolor="#1E293B", lw=0.5, zorder=3)
    b_3d = ax1.bar(x + 1.5 * w, mb_3d, w, label="Axiom (Native 3-D)", color=COLORS["Axiom-Balanced"], edgecolor="#0F172A", lw=0.9, zorder=3)

    savings = ["-29.8%", "-21.0%", "-16.2%"]
    for i, (bar, sav) in enumerate(zip(b_3d, savings)):
        ax1.text(bar.get_x() + bar.get_width() / 2 + 0.03, bar.get_height() + 1.8,
                 sav, ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#003D7A",
                 bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.85))

    ax1.set_xticks(x)
    ax1.set_xticklabels(fields)
    ax1.set_ylim(0, 78)
    ax1.set_ylabel("Compressed Size (MB, out of 100 MB)  ↓ Better")
    ax1.set_title("(a) 3-D Geometry Ablation (Hurricane-ISABEL)")
    ax1.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.92, fontsize=7.3)
    ax1.grid(axis="x", visible=False)

    # Panel (b): Multi-Core Decode Scaling (1T -> 8T) on 189.74 MB finite NYC Taxi 2-D matrix
    threads = [1, 2, 4, 8]
    dec_bal = [1.305, 3.095, 5.981, 9.809]
    dec_fst = [1.885, 3.665, 6.757, 10.272]
    dec_ult = [3.237, 6.365, 8.377, 14.342]

    ax2.plot(threads, dec_ult, "-^", color=COLORS["Axiom-Ultra"], lw=2.0, ms=6.5, label="Axiom-Ultra (6.92×)")
    ax2.plot(threads, dec_fst, "-D", color=COLORS["Axiom-Fast"], lw=2.0, ms=5.8, label="Axiom-Fast (9.44×)")
    ax2.plot(threads, dec_bal, "-*", color=COLORS["Axiom-Balanced"], lw=2.1, ms=8.5, label="Axiom-Balanced (9.48×)")

    # End-point annotations
    ax2.annotate("14.3 GB/s", (8, 14.342), xytext=(-6, 7), textcoords="offset points",
                 ha="right", fontsize=7.6, fontweight="bold", color="#0E7490")
    ax2.annotate("10.3 GB/s", (8, 10.272), xytext=(-6, 7), textcoords="offset points",
                 ha="right", fontsize=7.5, fontweight="bold", color="#1E88E5")
    ax2.annotate("9.8 GB/s", (8, 9.809), xytext=(4, -14), textcoords="offset points",
                 ha="right", fontsize=7.5, fontweight="bold", color="#003D7A")

    # Random-access callout box in open bottom-right space
    ax2.text(
        0.96, 0.07,
        "O(slice) Random Access:\n10k / 2.96M rows in 3.69 ms\n(31.2× faster than full 1T)",
        transform=ax2.transAxes, ha="right", va="bottom", fontsize=7.2, color="#1E293B",
        bbox=dict(boxstyle="round,pad=0.35", fc="#F8FAFC", ec="#94A3B8", lw=0.8),
    )

    ax2.set_xticks(threads)
    ax2.set_xticklabels(["1T", "2T", "4T", "8T"])
    ax2.set_xlim(0.7, 8.6)
    ax2.set_ylim(0, 16.5)
    ax2.set_xlabel("Worker Threads (Deterministic Chunking)")
    ax2.set_ylabel("Decode Throughput (GB/s)  ↑ Faster")
    ax2.set_title("(b) Thread Scaling (189.7 MB NYC Taxi Matrix)")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.5)

    fig.tight_layout(pad=0.5, w_pad=1.2)
    fig.savefig(FIG_DIR / "fig3_ablation_scaling.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig3_ablation_scaling.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    dom, all_agg, fp_agg = load_csv_aggregates()
    make_fig0_architecture()
    make_fig1_pareto(fp_agg)
    make_fig2_domains(dom)
    make_fig3_ablation_scaling()
    for p in sorted(FIG_DIR.glob("*")):
        print(f"Generated {p.name:30s} ({p.stat().st_size:7d} B)")


if __name__ == "__main__":
    main()
