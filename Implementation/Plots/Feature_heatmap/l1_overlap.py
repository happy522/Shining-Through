'''
Overlap of feature importance in two directions:
  by corpus    within one corpus, how similar are the important features of the four L1s (de/es/fr/it)?
  by language  within one L1, how similar are the important features across the four corpora (L2/NN/TR1/TR2)?

Importance measures (from l1_feature_importance.py / l1_feature_mlp.py): ANOVA F, random forest, MLP
permutation, and "consensus" = the mean of the three ranks (1 = most important).

Overlap between two columns (e.g. NN_de vs NN_fr, or L2_fr vs TR1_fr):
  shared top-k   number of features that are in the top --top of both columns (0..k)
  Spearman rho   rank correlation of the full importance ranking (all features); 1 = same order

Outputs (in --output):
  plots/overlap/overlap_by_corpus.png       L1 x L1 matrices per corpus (rows = methods; left: shared top-k, right: rho)
  plots/overlap/overlap_by_language.png     corpus x corpus matrices per L1 (same layout)
  plots/overlap/membership_by_corpus.png    per corpus: features x L1, number of methods (0-3) putting it in the top-k
  plots/overlap/membership_by_language.png  per L1: features x corpus, same
  plots/overlap/overlap_summary.png         all pairs: within-corpus (L1 pairs) vs within-language (corpus pairs)
  plots/overlap/overlap_bars_sorted.png     sorted bars: mean overlap per corpus and per L1, per method
  csv/overlap/overlap_pairs.csv             every pair, every method: shared_topk, jaccard, spearman
  csv/overlap/overlap_sets.csv              per corpus / L1: consensus top-k features and in which groups they are top-k

Run:  python l1_overlap.py
      python l1_overlap.py --top 8
'''
import argparse
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
CORPORA = ["L2", "NN", "TR1", "TR2"]
LANGUAGES = ["de", "es", "fr", "it"]
METHODS = ["ANOVA", "RF", "MLP", "consensus"]
METHOD_TITLE = {"ANOVA": "ANOVA F", "RF": "random forest", "MLP": "MLP permutation", "consensus": "consensus"}
WITHIN_CORPUS, WITHIN_LANG = "#257de0", "#f47230"      # categorical slots 1 and 2 of the dataviz palette
VIEWS = {  # view -> (groups, members, column name)
    "corpus": (CORPORA, LANGUAGES, lambda g, m: f"{g}_{m}"),
    "language": (LANGUAGES, CORPORA, lambda g, m: f"{m}_{g}"),
}


def load_scores(csvs):
    '''method -> DataFrame (rows = features, cols = corpus_L1), higher = more important.'''
    s = {"ANOVA": pd.read_csv(csvs / "importance_anova.csv", header=[0, 1], index_col=0)["F"],
         "RF": pd.read_csv(csvs / "importance_rf.csv", index_col=0),
         "MLP": pd.read_csv(csvs / "importance_mlp.csv", index_col=0)}
    cols = [f"{c}_{l}" for c in CORPORA for l in LANGUAGES]
    s = {m: t.loc[s["RF"].index, cols] for m, t in s.items()}
    mean_rank = pd.concat([t.rank(ascending=False) for t in s.values()]).groupby(level=0).mean()
    s["consensus"] = -mean_rank.loc[s["RF"].index]                      # lower mean rank = more important
    return s


def top_sets(scores, k):
    return {m: t.rank(ascending=False, method="first") <= k for m, t in scores.items()}


def pair_table(scores, tops, k):
    rows = []
    for view, (groups, members, col) in VIEWS.items():
        for g in groups:
            for a, b in combinations(members, 2):
                ca, cb = col(g, a), col(g, b)
                for m in METHODS:
                    ta, tb = tops[m][ca], tops[m][cb]
                    inter, union = int((ta & tb).sum()), int((ta | tb).sum())
                    rho = scores[m][ca].corr(scores[m][cb], method="spearman")
                    rows.append({"view": f"within_{view}", "group": g, "a": a, "b": b, "method": m,
                                 "shared_topk": inter, "jaccard": inter / union if union else np.nan,
                                 "spearman": rho})
    return pd.DataFrame(rows)


def style_axes(ax):
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)


def draw_matrix(ax, mat, labels, cmap, vmin, vmax, fmt):
    n = len(labels)
    arr = np.ma.masked_invalid(mat)
    ax.pcolormesh(arr, cmap=cmap, vmin=vmin, vmax=vmax, edgecolors="white", linewidth=1.5)
    cm = plt.get_cmap(cmap)
    for i in range(n):
        for j in range(n):
            v = mat[i, j]
            if np.isnan(v):
                continue
            dark = np.dot(cm((v - vmin) / (vmax - vmin))[:3], [0.299, 0.587, 0.114]) < 0.5
            ax.text(j + 0.5, i + 0.5, fmt(v), ha="center", va="center", fontsize=7.5,
                    color="white" if dark else "#222222")
    ax.set_xlim(0, n); ax.set_ylim(n, 0)
    ax.xaxis.tick_top()
    ax.set_xticks(np.arange(n) + 0.5); ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_yticks(np.arange(n) + 0.5); ax.set_yticklabels(labels, fontsize=7.5)
    style_axes(ax)


def matrix_figure(pairs, view, k, path):
    groups, members, _ = VIEWS[view]
    sub = pairs[pairs["view"] == f"within_{view}"]
    labels = [x.upper() if view == "corpus" else x for x in members]
    fig, axes = plt.subplots(len(METHODS), 2 * len(groups) + 1, figsize=(19, 10.5),
                             gridspec_kw={"width_ratios": [1] * len(groups) + [0.25] + [1] * len(groups),
                                          "wspace": 0.35, "hspace": 0.45})
    for r, m in enumerate(METHODS):
        axes[r, len(groups)].axis("off")
        for gi, g in enumerate(groups):
            s = sub[(sub["group"] == g) & (sub["method"] == m)]
            for block, (metric, cmap, vmin, vmax, fmt) in enumerate(
                    [("shared_topk", "Blues", 0, k, lambda v: f"{v:.0f}"),
                     ("spearman", "Oranges", 0, 1, lambda v: f"{v:.2f}")]):
                mat = np.full((len(members), len(members)), np.nan)
                for _, p in s.iterrows():
                    i, j = members.index(p["a"]), members.index(p["b"])
                    mat[i, j] = mat[j, i] = p[metric]
                ax = axes[r, gi + block * (len(groups) + 1)]
                draw_matrix(ax, mat, labels, cmap, vmin, vmax, fmt)
                if r == 0:
                    name = g if view == "corpus" else g.upper()
                    ax.set_title(name, fontsize=11, fontweight="bold", pad=18)
                if gi == 0:
                    ax.set_ylabel(METHOD_TITLE[m], fontsize=10, fontweight="bold")
    what = "L1 pairs inside each corpus" if view == "corpus" else "corpus pairs inside each L1"
    fig.text(0.31, 0.955, f"shared top-{k} features (0–{k})", ha="center", fontsize=11, color="#1757ac")
    fig.text(0.73, 0.955, "Spearman ρ of the full ranking", ha="center", fontsize=11, color="#a8461a")
    fig.suptitle(f"Importance overlap between {what}", fontsize=13, y=1.0)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def membership_figure(tops, view, k, path):
    '''Per group: features x members, cell = number of ANOVA/RF/MLP putting the feature in the top-k.'''
    groups, members, col = VIEWS[view]
    n_methods = {g: pd.DataFrame({mem: sum(tops[m][col(g, mem)].astype(int) for m in ("ANOVA", "RF", "MLP"))
                                  for mem in members}) for g in groups}
    agree = {g: (t >= 2).sum(axis=1) for g, t in n_methods.items()}           # members where >= 2 methods agree
    total = sum(agree.values())
    keep = total[sum(t.sum(axis=1) for t in n_methods.values()) > 0].index
    order = sorted(keep, key=lambda f: (-total[f], -sum(n_methods[g].loc[f].sum() for g in groups)))
    labels = [x.upper() if view == "corpus" else x for x in members]
    cmap = plt.get_cmap("Blues", 4)
    fig, axes = plt.subplots(1, len(groups), figsize=(3.2 * len(groups), 0.24 * len(order) + 2.2),
                             gridspec_kw={"wspace": 0.28})
    for ax, g in zip(axes, groups):
        t = n_methods[g].loc[order]
        mesh = ax.pcolormesh(t.to_numpy(float), cmap=cmap, vmin=-0.5, vmax=3.5, edgecolors="white", linewidth=1)
        for i, f in enumerate(order):
            for j in range(len(members)):
                v = int(t.iat[i, j])
                if v:
                    ax.text(j + 0.5, i + 0.5, str(v), ha="center", va="center", fontsize=6.5,
                            fontweight="bold" if v >= 2 else "normal", color="white" if v >= 2 else "#222222")
            a = int(agree[g][f])
            if a:
                ax.text(len(members) + 0.12, i + 0.5, f"{a}/{len(members)}", ha="left", va="center", fontsize=6.5,
                        fontweight="bold" if a == len(members) else "normal", color="#1757ac")
        ax.set_xlim(0, len(members)); ax.set_ylim(len(order), 0)
        ax.xaxis.tick_top()
        ax.set_xticks(np.arange(len(members)) + 0.5); ax.set_xticklabels(labels, fontsize=8, fontweight="bold")
        ax.set_yticks(np.arange(len(order)) + 0.5)
        ax.set_yticklabels(order if g == groups[0] else [], fontsize=7.5)
        style_axes(ax)
        ax.set_title(g if view == "corpus" else g.upper(), fontsize=11, fontweight="bold", pad=22)
    cbar = fig.colorbar(mesh, ax=axes, ticks=range(4), shrink=0.35, pad=0.04)
    cbar.set_label(f"methods (ANOVA / RF / MLP) with the feature in their top {k}")
    who = "L1s" if view == "corpus" else "corpora"
    fig.suptitle(f"Which features are top {k} for which {'L1 inside each corpus' if view == 'corpus' else 'corpus inside each L1'}"
                 f"\n(n/{len(members)} right of each panel = {who} where ≥ 2 of the 3 methods agree; "
                 "rows sorted by that count over all panels)",
                 fontsize=11, y=1.0)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def summary_figure(pairs, k, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"wspace": 0.22})
    rng = np.random.default_rng(0)
    views = [("within_corpus", "same corpus, different L1", WITHIN_CORPUS),
             ("within_language", "same L1, different corpus", WITHIN_LANG)]
    for ax, (metric, ylab, ylim) in zip(axes, [("shared_topk", f"shared top-{k} features", (-0.3, k + 1.2)),
                                               ("spearman", "Spearman ρ of the full ranking", (-0.45, 1.12))]):
        for mi, m in enumerate(METHODS):
            for vi, (v, _, color) in enumerate(views):
                y = pairs[(pairs["view"] == v) & (pairs["method"] == m)][metric].to_numpy()
                x = mi + (vi - 0.5) * 0.36
                ax.scatter(x + rng.uniform(-0.09, 0.09, len(y)), y, s=16, color=color, alpha=0.55,
                           edgecolors="white", linewidths=0.5, zorder=2)
                ax.hlines(np.mean(y), x - 0.13, x + 0.13, color="#222222", linewidth=2, zorder=3)
                ax.text(x, ylim[1], f"{np.mean(y):.2f}" if metric == "spearman"
                        else f"{np.mean(y):.1f}", ha="center", va="top", fontsize=7.5, color="#444444")
        ax.set_xticks(range(len(METHODS))); ax.set_xticklabels([METHOD_TITLE[m] for m in METHODS], fontsize=9)
        ax.set_ylabel(ylab, fontsize=9.5)
        ax.set_ylim(*ylim)
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.8, zorder=0)
        ax.axhline(0, color="#bdbdbd", linewidth=0.8, zorder=1)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.spines["left"].set_color("#bdbdbd"); ax.spines["bottom"].set_color("#bdbdbd")
        ax.tick_params(colors="#444444", length=0)
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=c, label=f"{lab}  (n = 24 pairs)")
               for _, lab, c in views]
    handles.append(plt.Line2D([], [], color="#222222", linewidth=2, label="mean"))
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Is feature importance more alike within a corpus or within an L1?", fontsize=12, y=1.09)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def bar_figure(pairs, k, path):
    '''Mean overlap per corpus (over its 6 L1 pairs) and per L1 (over its 6 corpus pairs), sorted, per method.'''
    metrics = [("shared_topk", f"mean shared top-{k} features", k), ("spearman", "mean Spearman ρ", 1)]
    fig, axes = plt.subplots(len(METHODS), 2, figsize=(11, 2.3 * len(METHODS) + 1),
                             gridspec_kw={"wspace": 0.3, "hspace": 0.55})
    for r, m in enumerate(METHODS):
        sub = pairs[pairs["method"] == m]
        for c, (metric, xlab, xmax) in enumerate(metrics):
            g = sub.groupby(["view", "group"])[metric].agg(["mean", "std"]).reset_index()
            g = g.sort_values("mean", ascending=True)                       # barh: largest on top
            colors = [WITHIN_CORPUS if v == "within_corpus" else WITHIN_LANG for v in g["view"]]
            labels = [x if v == "within_corpus" else x.upper() for v, x in zip(g["view"], g["group"])]
            ax = axes[r, c]
            y = np.arange(len(g))
            ax.barh(y, g["mean"], height=0.7, color=colors, edgecolor="white", linewidth=2, zorder=2)
            ax.errorbar(g["mean"], y, xerr=g["std"], fmt="none", ecolor="#9e9e9e", elinewidth=1, capsize=2, zorder=3)
            lo = min(0, (g["mean"] - g["std"]).min())
            hi = max(xmax * 0.5, (g["mean"] + g["std"]).max())
            for yi, v, s in zip(y, g["mean"], g["std"]):
                ax.text(max(v, 0) + (0 if np.isnan(s) else s) + 0.02 * (hi - lo), yi,
                        f"{v:.2f}" if metric == "spearman" else f"{v:.1f}",
                        va="center", fontsize=7.5, color="#333333")
            ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=8.5)
            ax.set_xlim(lo - 0.02 * (hi - lo), hi * 1.15)
            ax.axvline(0, color="#bdbdbd", linewidth=0.8, zorder=1)
            ax.grid(axis="x", color="#ececec", linewidth=0.8, zorder=0)
            for s in ("top", "right", "left"):
                ax.spines[s].set_visible(False)
            ax.spines["bottom"].set_color("#bdbdbd")
            ax.tick_params(length=0, colors="#444444")
            ax.set_title(f"{METHOD_TITLE[m]} — {xlab}", fontsize=9.5, loc="left")
    handles = [plt.Rectangle((0, 0), 1, 1, color=WITHIN_CORPUS, label="corpus (mean over its 6 L1 pairs)"),
               plt.Rectangle((0, 0), 1, 1, color=WITHIN_LANG, label="L1 (mean over its 6 corpus pairs)"),
               plt.Line2D([], [], color="#9e9e9e", label="± 1 SD")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle("Mean importance overlap per corpus and per L1, sorted (higher = more alike)", fontsize=12, y=1.02)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def set_table(scores, tops, k):
    '''Consensus top-k of every group member and the other members where the same feature is top-k.'''
    rows = []
    for view, (groups, members, col) in VIEWS.items():
        for g in groups:
            top = pd.DataFrame({mem: tops["consensus"][col(g, mem)] for mem in members})
            for f in top.index[top.any(axis=1)]:
                ins = [mem for mem in members if top.at[f, mem]]
                rows.append({"view": f"within_{view}", "group": g, "feature": f, "n_top": len(ins),
                             "top_in": ", ".join(ins),
                             "type": "shared by all" if len(ins) == len(members) else
                                     "unique" if len(ins) == 1 else "partly shared"})
    return pd.DataFrame(rows).sort_values(["view", "group", "n_top", "feature"], ascending=[True, True, False, True])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--top", type=int, default=10, help="size of the top-k set")
    parser.add_argument("--output", default=str(SCRIPT_DIR / "results"))
    args = parser.parse_args()

    out = Path(args.output)
    plots, csvs = out / "plots" / "overlap", out / "csv" / "overlap"
    plots.mkdir(parents=True, exist_ok=True)
    csvs.mkdir(parents=True, exist_ok=True)

    scores = load_scores(out / "csv")
    tops = top_sets(scores, args.top)
    pairs = pair_table(scores, tops, args.top)
    pairs.to_csv(csvs / "overlap_pairs.csv", index=False, float_format="%.4f")
    sets = set_table(scores, tops, args.top)
    sets.to_csv(csvs / "overlap_sets.csv", index=False)

    for view in VIEWS:
        matrix_figure(pairs, view, args.top, plots / f"overlap_by_{view}.png")
        membership_figure(tops, view, args.top, plots / f"membership_by_{view}.png")
    summary_figure(pairs, args.top, plots / "overlap_summary.png")
    bar_figure(pairs, args.top, plots / "overlap_bars_sorted.png")

    print("Mean overlap (shared top-k / Spearman rho) per method:")
    print(pairs.groupby(["method", "view"])[["shared_topk", "jaccard", "spearman"]].mean().round(3).to_string())
    print("\nMean per group:")
    print(pairs[pairs["method"] == "consensus"].groupby(["view", "group"])[["shared_topk", "spearman"]]
          .mean().round(3).to_string())
    for view in ("within_corpus", "within_language"):
        s = sets[(sets["view"] == view) & (sets["type"] == "shared by all")]
        print(f"\nConsensus top-{args.top} shared by all members ({view}):")
        for g, t in s.groupby("group"):
            print(f"  {g}: {', '.join(t['feature'])}")
    print(f"\nWritten to {plots} and {csvs}")


if __name__ == "__main__":
    main()
