'''
Per-L1 view of the feature heatmaps: one figure per source language (de/es/fr/it) that shows how that L1
differs across the four corpora (L2, NN, TR1, TR2), using every measure of this folder side by side.

Panels (rows = the 45 features, same order in every panel; 4 columns = corpora):
  mean       average value of the feature for this L1 (number in the box; colour = low -> high across the 4 corpora
             of this L1, because features have different scales)
  Cohen's d  this L1 vs the other three L1s of the corpus (signed, red = L1 uses it more)
  ANOVA F    SelectKBest(f_classif) score, this L1 vs the rest
  RF         random forest importance
  MLP        permutation importance (drop in F1 of this L1)
The top --top features of every column in the importance panels (ANOVA/RF/MLP) and the |d| top --top of every
column in the d panel get a black frame and bold text.

Rows are sorted by the mean rank of the feature over ANOVA, RF and MLP in the 4 corpora of this L1
(most important on top), so features that matter for this L1 in every corpus are together at the top.

Reads the csv files written by l1_feature_heatmap.py, l1_feature_importance.py and l1_feature_mlp.py
(run those first).

Outputs (in --output): plots/by_language/l1_<lang>_across_corpora.png, csv/by_language/l1_<lang>_summary.csv,
  csv/by_language/top_count_across_corpora.csv: per L1 and feature, in how many of the 4 corpora it is top-k
  plots/by_language/top_count_heatmap.png: the same counts as features x L1 heatmaps
  (n_ANOVA, n_RF, n_MLP, n_d; n_corpora_2of3 = corpora where >= 2 of ANOVA/RF/MLP agree)

Run:  python l1_language_view.py
      python l1_language_view.py --lang de --top 8
'''
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
CORPORA = ["L2", "NN", "TR1", "TR2"]
LANGUAGES = ["de", "es", "fr", "it"]


def load(csvs):
    anova = pd.read_csv(csvs / "importance_anova.csv", header=[0, 1], index_col=0)["F"]
    return {"mean": pd.read_csv(csvs / "feature_means.csv", index_col=0),
            "d": pd.read_csv(csvs / "cohens_d.csv", index_col=0),
            "ANOVA": anova,
            "RF": pd.read_csv(csvs / "importance_rf.csv", index_col=0),
            "MLP": pd.read_csv(csvs / "importance_mlp.csv", index_col=0)}


def short(v):
    return "" if pd.isna(v) else np.format_float_positional(v, precision=3, unique=False, fractional=False, trim="-")


def panel(ax, vals, fmt, cmap, vmin, vmax, frame, title, show_labels):
    '''vals: DataFrame rows=features, cols=corpora. frame: bool DataFrame of boxes to frame.'''
    n_rows, n_cols = vals.shape
    arr = np.ma.masked_invalid(vals.to_numpy(float))
    ax.pcolormesh(arr, cmap=cmap, vmin=vmin, vmax=vmax, edgecolors="#d9d9d9", linewidth=0.4)
    ax.set_xlim(0, n_cols); ax.set_ylim(n_rows, 0)
    rgba = plt.get_cmap(cmap) if isinstance(cmap, str) else cmap
    for i in range(n_rows):
        for j in range(n_cols):
            v = vals.iat[i, j]
            if pd.isna(v):
                continue
            dark = np.dot(rgba((v - vmin) / (vmax - vmin) if vmax > vmin else 0)[:3], [0.299, 0.587, 0.114]) < 0.5
            strong = bool(frame.iat[i, j])
            ax.text(j + 0.5, i + 0.5, fmt(v), ha="center", va="center", fontsize=6 if strong else 5.5,
                    fontweight="bold" if strong else "normal", color="white" if dark else "#222222")
    for i, j in zip(*np.nonzero(frame.to_numpy(bool))):
        ax.add_patch(plt.Rectangle((j + 0.06, i + 0.08), 0.88, 0.84, fill=False, edgecolor="black",
                                   linewidth=1.3, zorder=3))
    ax.xaxis.tick_top()
    ax.set_xticks(np.arange(n_cols) + 0.5)
    ax.set_xticklabels(vals.columns, fontsize=8, fontweight="bold")
    ax.set_yticks(np.arange(n_rows) + 0.5)
    ax.set_yticklabels(vals.index if show_labels else [], fontsize=8)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, fontsize=10, pad=26)


def quantile_limits(v):
    v = v.to_numpy(float)
    v = v[~np.isnan(v)]
    return np.quantile(v, 0.02), np.quantile(v, 0.95)      # skewed scores: clip the top so colours stay readable


def top_count(lang, tables, top):
    '''Per feature: in how many of the 4 corpora it is in the top `top` of the column, for this L1.'''
    cols = [f"{c}_{lang}" for c in CORPORA]
    in_top = {m: (tables[m][cols].abs() if m == "d" else tables[m][cols]).rank(ascending=False) <= top
              for m in ("ANOVA", "RF", "MLP", "d")}
    out = pd.DataFrame({f"n_{m}": t.sum(axis=1) for m, t in in_top.items()})
    out["n_total_3methods"] = out[["n_ANOVA", "n_RF", "n_MLP"]].sum(axis=1)            # 0-12
    # corpora in which at least 2 of ANOVA / RF / MLP agree that the feature is top-k
    out["n_corpora_2of3"] = sum(((in_top["ANOVA"][k].astype(int) + in_top["RF"][k].astype(int) + in_top["MLP"][k].astype(int)) >= 2).astype(int)
                                for k in cols)
    out["corpora"] = [", ".join(c for c, k in zip(CORPORA, cols)
                                if int(in_top["ANOVA"].at[f, k]) + int(in_top["RF"].at[f, k]) + int(in_top["MLP"].at[f, k]) >= 2)
                      for f in out.index]
    out.insert(0, "L1", lang)
    return out.sort_values(["n_corpora_2of3", "n_total_3methods", "n_d"], ascending=False)


def language_figure(lang, tables, top, path_png, path_csv):
    cols = {c: f"{c}_{lang}" for c in CORPORA}
    sel = {k: t[list(cols.values())].set_axis(CORPORA, axis=1) for k, t in tables.items()}

    ranks = pd.concat([sel[m].rank(ascending=False) for m in ("ANOVA", "RF", "MLP")], axis=1)
    order = ranks.mean(axis=1).sort_values().index
    sel = {k: t.loc[order] for k, t in sel.items()}

    # summary table for this L1
    summary = pd.concat({k: t for k, t in sel.items()}, axis=1)
    summary[("mean_rank", "ANOVA+RF+MLP")] = ranks.mean(axis=1).loc[order]
    summary.to_csv(path_csv, float_format="%.5g")

    fig, axes = plt.subplots(1, 5, figsize=(17, 0.27 * len(order) + 2.6), gridspec_kw={"wspace": 0.12})
    mean = sel["mean"]
    span = (mean.max(axis=1) - mean.min(axis=1)).where(lambda s: s > 0)
    rel = mean.sub(mean.min(axis=1), axis=0).div(span, axis=0)
    none = pd.DataFrame(False, index=order, columns=CORPORA)
    panel(axes[0], rel.mask(rel.isna()), short, "YlGnBu", 0, 1, none, "mean\n(colour: low→high across corpora)", True)
    # print the real mean, colour from rel
    for t in list(axes[0].texts):
        t.remove()
    cmap0 = plt.get_cmap("YlGnBu")
    for i in range(len(order)):
        for j in range(4):
            r, v = rel.iat[i, j], mean.iat[i, j]
            if pd.isna(v):
                continue
            dark = (not pd.isna(r)) and np.dot(cmap0(r)[:3], [0.299, 0.587, 0.114]) < 0.5
            axes[0].text(j + 0.5, i + 0.5, short(v), ha="center", va="center", fontsize=5.5,
                         color="white" if dark else "#222222")

    d = sel["d"]
    d_top = d.abs().rank(ascending=False) <= top
    lim = max(1.0, np.ceil(d.abs().to_numpy()[~np.isnan(d.abs().to_numpy())].max() * 10) / 10)
    panel(axes[1], d, lambda v: f"{v:+.2f}", "RdBu_r", -lim, lim, d_top,
          "Cohen's d\n(red = this L1 uses it more)", False)

    for ax, (m, fmt) in zip(axes[2:], [("ANOVA", lambda v: f"{v:.1f}"), ("RF", lambda v: f"{v:.3f}"),
                                       ("MLP", lambda v: f"{v:.3f}")]):
        t = sel[m]
        vmin, vmax = quantile_limits(t)
        panel(ax, t, fmt, "YlGnBu", vmin, vmax, t.rank(ascending=False) <= top,
              {"ANOVA": "ANOVA F", "RF": "random forest", "MLP": "MLP permutation\n(drop in F1)"}[m], False)

    fig.suptitle(f"L1 = {lang.upper()}: how the L1 differs across the four corpora "
                 f"(rows sorted by mean importance rank; framed = top {top} of the column)", fontsize=12, y=0.995)
    fig.savefig(path_png, dpi=200, bbox_inches="tight")
    plt.close(fig)


def count_heatmap(allc, top, path):
    '''Features x L1 heatmaps of the top-k counts (0-4 corpora): ANOVA, RF, MLP and the 2-of-3 agreement.'''
    langs = list(allc["L1"].unique())
    wide = {m: allc.pivot(index="feature", columns="L1", values=m)[langs]
            for m in ("n_ANOVA", "n_RF", "n_MLP", "n_corpora_2of3")}
    tot = allc.pivot(index="feature", columns="L1", values="n_total_3methods")[langs].sum(axis=1)
    order = sorted(tot.index, key=lambda f: (-wide["n_corpora_2of3"].loc[f].sum(), -tot[f]))
    cmap = plt.get_cmap("YlGnBu", 5)
    titles = {"n_ANOVA": "ANOVA F", "n_RF": "random forest", "n_MLP": "MLP permutation",
              "n_corpora_2of3": "agreement\n(>= 2 of the 3 methods)"}
    fig, axes = plt.subplots(1, 4, figsize=(11, 0.27 * len(order) + 2.4), gridspec_kw={"wspace": 0.15})
    for ax, (m, t) in zip(axes, wide.items()):
        t = t.loc[order]
        mesh = ax.pcolormesh(t.to_numpy(float), cmap=cmap, vmin=-0.5, vmax=4.5, edgecolors="#d9d9d9", linewidth=0.4)
        ax.set_xlim(0, len(langs)); ax.set_ylim(len(order), 0)
        for i in range(len(order)):
            for j in range(len(langs)):
                v = int(t.iat[i, j])
                if v:
                    ax.text(j + 0.5, i + 0.5, str(v), ha="center", va="center", fontsize=7,
                            fontweight="bold" if v >= 3 else "normal", color="white" if v >= 3 else "#222222")
        ax.xaxis.tick_top()
        ax.set_xticks(np.arange(len(langs)) + 0.5)
        ax.set_xticklabels([l.upper() for l in langs], fontsize=9, fontweight="bold")
        ax.set_yticks(np.arange(len(order)) + 0.5)
        ax.set_yticklabels(order if m == "n_ANOVA" else [], fontsize=8)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(titles[m], fontsize=10, pad=26)
    cbar = fig.colorbar(mesh, ax=axes, ticks=range(5), shrink=0.4, pad=0.02)
    cbar.set_label(f"corpora (of 4) where the feature is in the top {top} for this L1")
    fig.suptitle(f"In how many of the 4 corpora is the feature top {top} for each L1 "
                 "(rows sorted by the agreement count summed over L1s)", fontsize=11, y=0.995)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lang", choices=LANGUAGES, help="only this L1 (default: all four)")
    parser.add_argument("--top", type=int, default=10, help="boxes framed per column")
    parser.add_argument("--output", default=str(SCRIPT_DIR / "results"))
    args = parser.parse_args()

    out = Path(args.output)
    plots, csvs = out / "plots" / "by_language", out / "csv" / "by_language"
    plots.mkdir(parents=True, exist_ok=True)
    csvs.mkdir(parents=True, exist_ok=True)
    tables = load(out / "csv")
    counts = []
    for lang in [args.lang] if args.lang else LANGUAGES:
        language_figure(lang, tables, args.top, plots / f"l1_{lang}_across_corpora.png",
                        csvs / f"l1_{lang}_summary.csv")
        counts.append(top_count(lang, tables, args.top).rename_axis("feature").reset_index())
        print(f"{lang}: written")
    allc = pd.concat(counts)
    allc.to_csv(csvs / "top_count_across_corpora.csv", index=False)
    count_heatmap(allc, args.top, plots / "top_count_heatmap.png")
    for lang in allc["L1"].unique():
        print(f"\n{lang.upper()}: features in the top {args.top} (ANOVA/RF/MLP) in >= 2 corpora, "
              f"n_corpora_2of3 = corpora where >= 2 of the 3 methods agree")
        print(allc[(allc["L1"] == lang) & (allc["n_corpora_2of3"] >= 2)].drop(columns="L1").to_string(index=False))
    print(f"\nWritten to {plots} and {csvs}")


if __name__ == "__main__":
    main()
