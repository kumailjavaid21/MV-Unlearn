"""Draw the data figures of the MV-Unlearn TKDE paper from the released CSV files.

Usage (from the repository root):
    python paper_figures/make_paper_figures.py

Inputs:  results/final/*.csv (the frozen v8.1 data package) and
         results/v9/{E_privacy,C_scaling_requests}.csv (keyed anchors, SELF-PREP).
Outputs: paper_figures/output/fig3_privacy.pdf, fig4_efficiency.pdf,
         fig5_reservoir.pdf, figS1_utility_decomposition.pdf,
         figS2_locality.pdf, figS3_stream_drift.pdf

Needs numpy, pandas, scipy and matplotlib.
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "final"
V9 = ROOT / "results" / "v9"
OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(parents=True, exist_ok=True)

# MATLAB default colour order
ML = ["#0072BD", "#D95319", "#EDB120", "#7E2F8E", "#77AC30", "#4DBEEE", "#A2142F"]


def matlab_style():
    """Boxed axes, inward ticks, light grid, 8/7/7 pt text, Arial-like font."""
    mpl.rcdefaults()
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.titlelocation": "left", "axes.titleweight": "normal",
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "lines.linewidth": 1.0,
        "axes.grid": True, "grid.color": "#D9D9D9", "grid.linewidth": 0.4,
        "axes.axisbelow": True, "legend.frameon": False,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })


def letter(ax, text):
    ax.text(-0.18, 1.02, text, transform=ax.transAxes, fontsize=9,
            fontweight="bold", ha="left", va="bottom")


def fmt_plain(axis):
    axis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}"))


def fig3_privacy():
    # Methods:
    # 1. Excess AUC = AUC of the selected LiRA attack on the released model minus the AUC on the
    #    same method's own freshly retrained model.
    # 2. Panel a: one point per dataset x deletion rate x preprocessing cell; filled = unlearned,
    #    open = left in place; black tick = median. The last group is RESERVOIR with SELF-PREP (v9).
    # 3. Panel b: non-private pipeline without unlearning, one point per dataset x anchor budget cell.
    matlab_style()
    f01 = pd.read_csv(DATA / "F01_audit_teaser.csv", low_memory=False)
    e = f01[f01.metric == "excess_auc"]
    e9 = pd.read_csv(V9 / "E_privacy.csv")
    e9 = pd.DataFrame({"strategy": "SELF", "method": e9.method.replace({"UNLEARNED": "R-DELETE"}), "mean": e9.excess_auc})
    e = pd.concat([e[["strategy", "method", "mean"]], e9])
    f02 = pd.read_csv(DATA / "F02_capacity_law.csv")
    rho, _ = spearmanr(f02.samples_per_anchor, f02["mean"])
    groups = [("NONPRIVATE", "NO-UNLEARN"), ("NONPRIVATE", "GRAPH-DOWNDATE"),
              ("NONPRIVATE", "ANCHOR-DOWNDATE"), ("PUBLIC", "NO-UNLEARN"), ("PUBLIC", "ROW-DELETE"),
              ("RANDOM", "NO-UNLEARN"), ("RANDOM", "R-DELETE"),
              ("RESERVOIR", "NO-UNLEARN"), ("RESERVOIR", "R-DELETE"),
              ("SELF", "NO-UNLEARN"), ("SELF", "R-DELETE")]
    short = ["none", "graph", "anchor"] + ["none", "delete"] * 4
    col = {"NONPRIVATE": "#6B6B6B", "PUBLIC": ML[0], "RANDOM": ML[1], "RESERVOIR": ML[3], "SELF": "#4E8020"}
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.16, 2.6), gridspec_kw={"width_ratios": [2.1, 1]})
    rng = np.random.default_rng(7)
    for i, (s, mth) in enumerate(groups):
        v = e[(e.strategy == s) & (e.method == mth)]["mean"].values
        unlearned = mth not in ("NO-UNLEARN", "GRAPH-DOWNDATE")
        a.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=9,
                  facecolors=col[s] if unlearned else "white", edgecolors=col[s], linewidths=0.6, zorder=3)
        a.plot([i - 0.28, i + 0.28], [np.median(v)] * 2, color="k", lw=1.2, zorder=4)
    a.axhline(0, color="k", lw=0.6, zorder=2)
    a.set_xticks(range(len(groups)))
    a.set_xticklabels(short)
    a.tick_params(axis="x", which="both", top=False, length=0)
    a.set_ylabel("Excess AUC over own fresh model")
    a.set_xlim(-0.6, len(groups) - 0.4)
    a.margins(y=0.06)
    for xs in (2.5, 4.5, 6.5, 8.5):
        a.axvline(xs, color="#BFBFBF", lw=0.5, zorder=1)
    blend = mpl.transforms.blended_transform_factory(a.transData, a.transAxes)
    for xc, name, s in [(1, "Non-private", "NONPRIVATE"), (3.5, "PUBLIC", "PUBLIC"),
                        (5.5, "RANDOM", "RANDOM"), (7.5, "RESERVOIR", "RESERVOIR"),
                        (9.5, "RESERVOIR\n(SELF-PREP)", "SELF")]:
        a.text(xc, -0.13, name, transform=blend, ha="center", va="top", fontsize=7,
               color=col[s] if s != "NONPRIVATE" else "#4D4D4D")
    a.set_title("Unlearning removes the excess membership signal")
    b.scatter(f02.samples_per_anchor, f02["mean"], s=10, facecolors="white",
              edgecolors="#6B6B6B", linewidths=0.6, zorder=3)
    b.set_xscale("log")
    fmt_plain(b.xaxis)
    b.set_xlabel("Training records per anchor ($n'/m$)")
    b.set_ylabel("Excess AUC, no unlearning")
    b.set_title("Fewer records per anchor, more leakage")
    b.text(0.97, 0.95, f"Spearman $\\rho$ = {rho:.2f}\n{len(f02)} cells", transform=b.transAxes,
           ha="right", va="top", fontsize=7)
    b.margins(0.05)
    letter(a, "a")
    letter(b, "b")
    fig.tight_layout(w_pad=1.2)
    fig.savefig(OUT / "fig3_privacy.pdf")
    plt.close(fig)


def fig4_efficiency():
    # Methods:
    # 1. Panel a: YouTubeFace subsets of 7.5k to 60.9k training records, fixed anchor budget;
    #    mean UPDATE time per single deletion over 3 seeds, bars = one SD over seeds.
    #    PUBLIC and RESERVOIR+DI: v8 session (F03); KEYED and RESERVOIR+SELF: v9 session.
    # 2. Reference points are the full-size costs (5 seeds) from T11_large_scale.csv.
    # 3. Panel b: ratio of mean times with public preprocessing; best Ginart adapter = faster of
    #    the fast DC and Q adapters; ORACLE-LB = the tighter of the two oracle references.
    matlab_style()
    f03 = pd.read_csv(DATA / "F03_scaling.csv", low_memory=False)
    y = f03[f03.dataset.str.startswith("YouTube")]
    t11 = pd.read_csv(DATA / "T11_large_scale.csv", low_memory=False)
    single = t11[(t11.method == "PUBLIC") & (t11.prep == "PUBLIC") & (t11.request_type == "single")]
    ref = {m: float(single[single.metric == m]["mean"].iloc[0])
           for m in ("fresh_seconds", "matched_seconds", "own_refit_seconds")}
    t08 = pd.read_csv(DATA / "T08_baselines.csv", low_memory=False)
    piv = (t08[t08.method.isin(["DC", "Q"])]
           .pivot_table(index=["dataset", "prep", "request_type", "method", "adapter"],
                        columns="metric", values="mean").reset_index())
    pp = piv[piv.prep == "PUBLIC"]
    rows = []
    for (ds, rt), sub in pp.groupby(["dataset", "request_type"]):
        pub = sub.public_seconds.mean()
        rows.append(dict(dataset=ds, rt=rt, s_oracle=sub.oracle_seconds.min() / pub,
                         s_gfast=sub[sub.adapter == "fast"].update_seconds.min() / pub))
    sp = pd.DataFrame(rows)

    fig, (a, b) = plt.subplots(1, 2, figsize=(7.16, 2.6), gridspec_kw={"width_ratios": [1, 1.15]})
    q = pd.read_csv(V9 / "C_scaling_requests.csv")
    q = q.groupby(["method", "n_train", "seed"]).update_seconds.mean().groupby(["method", "n_train"]).agg(["mean", "std"])
    q = q.rename(columns={"std": "sd"}).reset_index()
    series = [("PUBLIC", "PUBLIC", ML[0], "o", ML[0], 5, "PUBLIC"),
              ("KEYED-RANDOM+DI", None, ML[1], "s", "white", 4, "KEYED (DI-PREP)"),
              ("RESERVOIR", "DI", ML[3], "^", ML[3], 4, "RESERVOIR (DI-PREP)"),
              ("RESERVOIR+SELF", None, "#4E8020", "D", "white", 3.5, "RESERVOIR (SELF-PREP)")]
    for mth, prep, c, mk, mfc, ms, lab in series:
        s = (q[q.method == mth] if prep is None else y[(y.method == mth) & (y.prep == prep)]).sort_values("n_train")
        a.errorbar(s.n_train, s["mean"], yerr=s["sd"], color=c, marker=mk, ms=ms, mfc=mfc, mec=c,
                   lw=1.0, capsize=2, elinewidth=0.6, label=lab)
    xr = 60899
    for key, lab, mk in [("fresh_seconds", "Fresh retrain", "D"), ("matched_seconds", "Matched retrain", "v"),
                         ("own_refit_seconds", "Own refit", "x")]:
        a.plot([xr], [ref[key]], marker=mk, color="k", ms=4, mfc="white" if mk != "x" else "k", lw=0)
        a.text(xr * 1.12, ref[key], lab, ha="left", va="center", fontsize=7)
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlim(5500, 4.2e5)
    a.set_ylim(0.04, 6e4)
    a.set_xticks([7500, 15000, 30000, 60899])
    a.set_xticklabels(["7.5k", "15k", "30k", "60.9k"])
    a.minorticks_off()
    fmt_plain(a.yaxis)
    a.set_xlabel("Training records $n'$ (YouTubeFace)")
    a.set_ylabel("Time per deletion (s)")
    a.set_title("Update time does not grow with $n'$")
    a.set_yticks([0.1, 1, 10, 100])
    a.legend(loc="upper left", handlelength=1.6, borderaxespad=0.3)

    dsets = ["Handwritten", "MNIST-10k", "Reuters", "NUS-WIDE-OBJ"]
    off = {"single": -0.13, "batch_5pct": 0.13}
    for j, ds in enumerate(dsets):
        for rt in ("single", "batch_5pct"):
            r = sp[(sp.dataset == ds) & (sp.rt == rt)].iloc[0]
            fill = rt == "single"
            b.plot(j + off[rt], r.s_gfast, marker="o", ms=5, color=ML[0], mfc=ML[0] if fill else "white", lw=0)
            b.plot(j + off[rt], r.s_oracle, marker="s", ms=5, color=ML[1], mfc=ML[1] if fill else "white", lw=0)
    b.axhline(1, color="k", lw=0.6)
    b.set_yscale("log")
    b.set_ylim(0.8, 2500)
    fmt_plain(b.yaxis)
    b.set_xticks(range(4))
    b.set_xticklabels(["Handwritten", "MNIST", "Reuters", "NUS-OBJ"])
    b.tick_params(axis="x", top=False, length=0)
    b.set_xlim(-0.5, 3.5)
    b.set_ylabel("Speed-up of PUBLIC (×)")
    b.set_title("PUBLIC beats both references on every dataset")
    handles = [Line2D([], [], marker="o", color=ML[0], lw=0, ms=5, label="vs best Ginart adapter"),
               Line2D([], [], marker="s", color=ML[1], lw=0, ms=5, label="vs ORACLE-LB"),
               Line2D([], [], marker="o", color="#6B6B6B", lw=0, ms=5, label="single request"),
               Line2D([], [], marker="o", color="#6B6B6B", mfc="white", lw=0, ms=5, label="5% batch")]
    b.legend(handles=handles, loc="upper left", ncol=2, handletextpad=0.2, columnspacing=0.8, borderaxespad=0.3)
    letter(a, "a")
    letter(b, "b")
    fig.tight_layout(w_pad=1.5)
    fig.savefig(OUT / "fig4_efficiency.pdf")
    plt.close(fig)


def fig5_reservoir():
    # Methods:
    # 1. Panel a: DI-PREP pipelines; open marker = RANDOM, then RESERVOIR with r = m, 2m, 5m, 10m.
    #    x = mean single-deletion time / matched retrain time; y = ACC minus the RANDOM ACC (10 seeds).
    # 2. Panel b: Theorem 4 prediction from the measured hit fraction against measured latency.
    matlab_style()
    f07 = pd.read_csv(DATA / "F07_reservoir_frontier.csv", low_memory=False)
    f08 = pd.read_csv(DATA / "F08_cost_model.csv")
    dcol = {"Handwritten": ML[0], "MNIST-10k": ML[1], "OutdoorScene": ML[4], "Reuters": ML[3]}
    dmk = {"Handwritten": "o", "MNIST-10k": "s", "OutdoorScene": "^", "Reuters": "D"}
    dlab = {"Handwritten": "Handwritten", "MNIST-10k": "MNIST", "OutdoorScene": "OutdoorScene", "Reuters": "Reuters"}
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.16, 2.6), gridspec_kw={"width_ratios": [1.2, 1]})
    for ds in dcol:
        s = (f07[(f07.dataset == ds) & (f07.prep == "DI") & f07.strategy.isin(["RANDOM", "RESERVOIR"])]
             .sort_values("r_multiple"))
        base = s[s.strategy == "RANDOM"].acc_mean.iloc[0]
        x = s.mean_update_ms / s.matched_retrain_ms
        yv = 100 * (s.acc_mean - base)
        a.plot(x, yv, color=dcol[ds], marker=dmk[ds], ms=4, lw=1.0, label=dlab[ds])
        a.plot(x.iloc[0], yv.iloc[0], marker=dmk[ds], ms=4, color=dcol[ds], mfc="white")
    a.axvline(1, color="k", lw=0.6, ls="--")
    a.text(1.12, 0.62, "matched\nretrain", transform=mpl.transforms.blended_transform_factory(a.transData, a.transAxes),
           fontsize=7, va="bottom")
    a.axhline(0, color="k", lw=0.6)
    a.set_xscale("log")
    fmt_plain(a.xaxis)
    a.set_xlabel("Deletion time / matched retrain time")
    a.set_ylabel("ACC gain over RANDOM (points)")
    a.set_title("Reservoirs help most where random anchors fail")
    a.legend(loc="upper left", handlelength=1.6, borderaxespad=0.3)
    a.margins(0.06)
    for ds in dcol:
        s = f08[f08.dataset == ds]
        for prep, mf in (("DI", dcol[ds]), ("PUBLIC", "white")):
            q = s[s.prep == prep]
            b.plot(q.predicted_ms, q.measured_ms, marker=dmk[ds], color=dcol[ds], mfc=mf, ms=4, lw=0)
    lo, hi = 5, 3000
    b.plot([lo, hi], [lo, hi], color="k", lw=0.6)
    b.set_xscale("log")
    b.set_yscale("log")
    b.set_xlim(lo, hi)
    b.set_ylim(lo, hi)
    fmt_plain(b.xaxis)
    fmt_plain(b.yaxis)
    b.set_xlabel("Predicted by Theorem 4 (ms)")
    b.set_ylabel("Measured (ms)")
    b.set_title("The cost model tracks measured time")
    err = f08.relative_error.abs()
    b.text(0.97, 0.05, f"median |error| {100 * err.median():.1f}%\nmax |error| {100 * err.max():.1f}%\n{len(f08)} cells",
           transform=b.transAxes, ha="right", va="bottom", fontsize=7)
    letter(a, "a")
    letter(b, "b")
    fig.tight_layout(w_pad=1.5)
    fig.savefig(OUT / "fig5_reservoir.pdf")
    plt.close(fig)


def figS1_decomposition():
    # Methods: paired ACC differences over 10 split seeds; points = Hodges-Lehmann estimates,
    # bars = 95% CI; filled = Holm-corrected exact Wilcoxon p < 0.05.
    matlab_style()
    f13 = pd.read_csv(DATA / "F13_utility_decomposition.csv")
    qa = f13[f13.metric == "acc"]
    order = ["Handwritten", "Caltech101-7", "OutdoorScene", "NUS-WIDE", "MNIST-10k", "ALOI", "Reuters", "NUS-WIDE-OBJ"]
    names = ["Handwritten", "Caltech101-7", "OutdoorScene", "NUS-WIDE", "MNIST", "ALOI", "Reuters", "NUS-WIDE-OBJ"]
    comps = [("NONPRIVATE+DI minus NONPRIVATE+PUBLIC", "Preprocessing effect\n(DI-PREP minus PUBLIC-PREP)", ML[0]),
             ("RANDOM+DI minus NONPRIVATE+DI", "Anchor effect of RANDOM\n(RANDOM minus $k$-means, DI-PREP)", ML[1])]
    fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.7), sharey=True)
    for ax, (cmp_, lab, c) in zip(axs, comps):
        for i, ds in enumerate(order):
            r = qa[(qa.dataset == ds) & (qa.comparison == cmp_)].iloc[0]
            sig = bool(r.holm_p < 0.05)
            ax.errorbar(100 * r.hl_difference, i,
                        xerr=[[100 * (r.hl_difference - r.hl_ci_low)], [100 * (r.hl_ci_high - r.hl_difference)]],
                        fmt="o", color=c, mfc=c if sig else "white", ms=4, capsize=2, elinewidth=0.7)
        ax.axvline(0, color="k", lw=0.6)
        ax.set_xlabel("ACC difference (points, HL estimate)")
        ax.set_title(lab)
        ax.margins(x=0.08)
        ax.tick_params(axis="y", right=False)
    axs[0].set_yticks(range(len(order)))
    axs[0].set_yticklabels(names)
    axs[0].invert_yaxis()
    axs[0].text(-0.38, 1.02, "a", transform=axs[0].transAxes, fontsize=9, fontweight="bold")
    axs[1].text(-0.06, 1.02, "b", transform=axs[1].transAxes, fontsize=9, fontweight="bold")
    fig.tight_layout(w_pad=1.0)
    fig.savefig(OUT / "figS1_utility_decomposition.pdf")
    plt.close(fig)


def figS2_locality():
    # Methods: k-means anchors with anchor-downdate deletion of 1%, 5% or 10% of training records;
    # one point per dataset x seed x view; curve = (1 - f)^(k+1), k = 5.
    matlab_style()
    f06 = pd.read_csv(DATA / "F06_locality.csv", low_memory=False)
    below = int((f06.observed_unchanged <= f06.predicted_unchanged + 1e-12).sum())
    rc = {"0.01": ML[0], "0.05": ML[1], "0.1": ML[3]}
    rm = {"0.01": "o", "0.05": "s", "0.1": "^"}
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.16, 2.6))
    for rt in rc:
        s = f06[f06.rate.astype(str) == rt]
        a.scatter(s.fraction_anchors_moved, s.observed_unchanged, s=8, marker=rm[rt], facecolors="white",
                  edgecolors=rc[rt], linewidths=0.6, label=f"{float(rt) * 100:g}% deleted")
        b.scatter(s.predicted_unchanged, s.observed_unchanged, s=8, marker=rm[rt], facecolors="white",
                  edgecolors=rc[rt], linewidths=0.6)
    ff = np.linspace(0, 1, 200)
    a.plot(ff, (1 - ff) ** 6, color="k", lw=0.8, label="$(1-f)^{k+1}$, $k=5$")
    a.set_xlabel("Fraction of slots moved in a view ($f$)")
    a.set_ylabel("Fraction of rows unchanged")
    a.set_title("Moved anchors touch almost every row")
    a.legend(loc="upper right")
    a.margins(0.04)
    b.plot([0, 0.8], [0, 0.8], color="k", lw=0.6)
    b.set_xlabel("Independence value $(1-f)^{k+1}$")
    b.set_ylabel("Observed fraction unchanged")
    b.set_title(f"{below} of {len(f06)} cells at or below it")
    b.margins(0.04)
    letter(a, "a")
    letter(b, "b")
    fig.tight_layout(w_pad=1.5)
    fig.savefig(OUT / "figS2_locality.pdf")
    plt.close(fig)


def figS3_stream():
    # Methods: RANDOM regime, 2,000 sequential single-record deletions per stream, 3 seeds per dataset;
    # change = mean anchor-hit latency in the last quarter of the stream relative to the first quarter.
    # Values are the stream summaries of results/v8 (v7 and v8 caches) and results/v8_2 (v8.2 cache).
    matlab_style()
    drift = {"NUS-WIDE-OBJ": {"v7": 87.7, "v8": 23.4, "v8.2": -2.5},
             "Reuters": {"v7": 81.6, "v8": 85.4, "v8.2": -4.7}}
    impl = [("v7", "Initial row cache (v7)", ML[1], "///"),
            ("v8", "Compaction every 64 hits (v8)", ML[2], "..."),
            ("v8.2", "Rent-or-buy compaction (v8.2)", ML[0], "")]
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    w = 0.25
    for k, (key, lab, c, hatch) in enumerate(impl):
        vals = [drift[d][key] for d in drift]
        xs = np.arange(2) + (k - 1) * w
        ax.bar(xs, vals, w * 0.92, color=c, edgecolor="k", linewidth=0.4, hatch=hatch, label=lab)
        for xx, v in zip(xs, vals):
            ax.text(xx, v + (3 if v >= 0 else -3), f"{v:+.1f}", ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=7)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(range(2))
    ax.set_xticklabels(list(drift))
    ax.tick_params(axis="x", top=False, length=0)
    ax.set_ylabel("Hit latency change (%)")
    ax.set_ylim(-20, 175)
    ax.set_title("Compaction stops latency drift")
    ax.legend(loc="upper center")
    fig.tight_layout()
    fig.savefig(OUT / "figS3_stream_drift.pdf")
    plt.close(fig)


if __name__ == "__main__":
    for make in (fig3_privacy, fig4_efficiency, fig5_reservoir, figS1_decomposition, figS2_locality, figS3_stream):
        make()
        print("wrote", make.__name__)
    print("figures in", OUT)
