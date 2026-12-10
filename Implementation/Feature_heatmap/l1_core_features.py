'''
Core features for L1 identification: which features are important across ALL corpora and ALL L1s?

For every feature we count in how many of the 16 corpus x L1 columns (L2/NN/TR1/TR2 x de/es/fr/it) it is in
the top --top of the consensus ranking (mean of the ANOVA, RF and MLP ranks, see l1_overlap.py).
16/16 = the feature helps to identify every L1 in every corpus.

Figure (one row per feature, sorted by that count, ties by mean consensus rank):
  left    stacked bar: number of the 16 columns where the feature is top-k, split by corpus
  middle  consensus rank in each of the 16 columns (dark = high rank; number shown when in the top-k)
  right   the same count for each method on its own (0-16), to check that the result does not hinge on one method

Outputs (in --output):
  plots/overlap/core_features.png
  csv/overlap/core_features.csv   per feature: counts (consensus, ANOVA, RF, MLP), per corpus, per L1, mean rank
  (with --method RF/ANOVA/MLP the count and ranks use that method: core_features_<method>.png/.csv)

Run:  python l1_core_features.py
      python l1_core_features.py --top 8
      python l1_core_features.py --method RF
'''
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from l1_overlap import CORPORA, LANGUAGES, METHOD_TITLE, METHODS, load_scores

SCRIPT_DIR = Path(__file__).resolve().parent
CORPUS_COLORS = {"L2": "#257de0", "NN": "#f47230", "TR1": "#00b894", "TR2": "#f2a600"}   # dataviz slots 1-4
COLS = [f"{c}_{l}" for c in CORPORA for l in LANGUAGES]


def core_table(scores, k, method="consensus"):
    ranks = {m: t.rank(ascending=False, method="min") for m, t in scores.items()}
    top = {m: r <= k for m, r in ranks.items()}
    cons = top[method]
    out = pd.DataFrame({"n_top": cons.sum(axis=1)})
    for m in ("ANOVA", "RF", "MLP"):
        out[f"n_{m}"] = top[m].sum(axis=1)
    for c in CORPORA:
        out[f"n_{c}"] = cons[[f"{c}_{l}" for l in LANGUAGES]].sum(axis=1)
    for l in LANGUAGES:
        out[f"n_{l}"] = cons[[f"{c}_{l}" for c in CORPORA]].sum(axis=1)
    out["corpora_covered"] = (out[[f"n_{c}" for c in CORPORA]] > 0).sum(axis=1)
    out["L1s_covered"] = (out[[f"n_{l}" for l in LANGUAGES]] > 0).sum(axis=1)
    out["mean_rank"] = ranks[method].mean(axis=1)
    out["sd_rank"] = ranks[method].std(axis=1)
    out = out[ranks[method].notna().all(axis=1)]           # constant in some corpus -> no full ranking
    out = out.sort_values(["n_top", "mean_rank"], ascending=[False, True])
    return out, ranks[method].loc[out.index, COLS]


def figure(core, rank, k, path, method="consensus"):
    name = METHOD_TITLE[method]
    feats = list(core.index)
    n = len(feats)
    fig, axes = plt.subplots(1, 3, figsize=(15, 0.26 * n + 2.4),
                             gridspec_kw={"width_ratios": [1.3, 2.4, 0.75], "wspace": 0.06})
    y = np.arange(n) + 0.5

    # left: stacked bar by corpus
    ax = axes[0]
    left = np.zeros(n)
    for c in CORPORA:
        v = core[f"n_{c}"].to_numpy(float)
        ax.barh(y, v, left=left, height=0.72, color=CORPUS_COLORS[c], edgecolor="white", linewidth=1.5,
                label=c, zorder=2)
        left += v
    for yi, tot in zip(y, left):
        if tot:
            ax.text(tot + 0.2, yi, f"{int(tot)}", va="center", fontsize=7.5, color="#333333")
    ax.set_xlim(0, 17); ax.set_ylim(n, 0)
    ax.set_xticks([0, 4, 8, 12, 16])
    ax.axvline(16, color="#bdbdbd", linewidth=0.8, linestyle=":")
    ax.set_yticks(y); ax.set_yticklabels(feats, fontsize=8)
    ax.grid(axis="x", color="#ececec", linewidth=0.8, zorder=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#bdbdbd")
    ax.tick_params(length=0, colors="#444444")
    ax.set_xlabel(f"columns (of 16) where the feature is {name} top {k}", fontsize=8.5)
    ax.set_title("how often top-k, split by corpus", fontsize=10, pad=26)
    ax.legend(ncol=4, frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0),
              handlelength=1, columnspacing=1)

    # middle: rank grid
    ax = axes[1]
    arr = rank.to_numpy(float)
    cmap = plt.get_cmap("Blues_r")
    vmax = len(rank) * 0.6
    ax.pcolormesh(np.ma.masked_invalid(arr), cmap=cmap, vmin=1, vmax=vmax, edgecolors="white", linewidth=0.8)
    for i in range(n):
        for j in range(len(COLS)):
            v = arr[i, j]
            if not np.isnan(v) and v <= k:
                ax.text(j + 0.5, i + 0.5, f"{int(v)}", ha="center", va="center", fontsize=6.5,
                        color="white" if v <= k * 0.7 else "#222222", fontweight="bold")
    for b in range(1, len(CORPORA)):
        ax.axvline(b * len(LANGUAGES), color="#555555", linewidth=1.2)
    ax.set_xlim(0, len(COLS)); ax.set_ylim(n, 0)
    ax.xaxis.tick_top()
    ax.set_xticks(np.arange(len(COLS)) + 0.5)
    ax.set_xticklabels([l.upper() for c in CORPORA for l in LANGUAGES], fontsize=7)
    for b, c in enumerate(CORPORA):
        ax.text(b * len(LANGUAGES) + 2, -1.25, c, ha="center", va="bottom", fontsize=9.5, fontweight="bold",
                color=CORPUS_COLORS[c])
    ax.set_yticks([])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(f"{name} rank per corpus × L1 (number = rank, shown when ≤ {k})", fontsize=10, pad=48)

    # right: robustness per method
    ax = axes[2]
    meth = core[["n_ANOVA", "n_RF", "n_MLP"]].to_numpy(float)
    ax.pcolormesh(meth, cmap="Greys", vmin=0, vmax=22, edgecolors="white", linewidth=0.8)
    for i in range(n):
        for j in range(3):
            v = int(meth[i, j])
            if v:
                ax.text(j + 0.5, i + 0.5, str(v), ha="center", va="center", fontsize=7,
                        color="white" if v >= 11 else "#222222")
    ax.set_xlim(0, 3); ax.set_ylim(n, 0)
    ax.xaxis.tick_top()
    ax.set_xticks(np.arange(3) + 0.5); ax.set_xticklabels(["ANOVA", "RF", "MLP"], fontsize=8)
    ax.set_yticks([])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(f"count per method\n(of 16, top {k})", fontsize=10, pad=26)

    fig.suptitle(f"Which features identify the L1 across all corpora and all L1s? [{name}] "
                 f"(rows sorted by the number of corpus × L1 columns with the feature in the top {k})",
                 fontsize=12, y=1.0)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--top", type=int, default=10, help="size of the top-k set")
    parser.add_argument("--method", choices=METHODS, default="consensus",
                        help="ranking used for the count (default: consensus of ANOVA/RF/MLP)")
    parser.add_argument("--output", default=str(SCRIPT_DIR / "results"))
    args = parser.parse_args()

    out = Path(args.output)
    (out / "plots" / "overlap").mkdir(parents=True, exist_ok=True)
    (out / "csv" / "overlap").mkdir(parents=True, exist_ok=True)

    core, rank = core_table(load_scores(out / "csv"), args.top, args.method)
    suffix = "" if args.method == "consensus" else f"_{args.method}"
    core.rename_axis("feature").to_csv(out / "csv" / "overlap" / f"core_features{suffix}.csv", float_format="%.2f")
    figure(core, rank, args.top, out / "plots" / "overlap" / f"core_features{suffix}.png", args.method)
    print(core[core["n_top"] > 0][["n_top", "corpora_covered", "L1s_covered", "n_ANOVA", "n_RF",
                                         "n_MLP", "mean_rank"]].round(1).to_string())


if __name__ == "__main__":
    main()
