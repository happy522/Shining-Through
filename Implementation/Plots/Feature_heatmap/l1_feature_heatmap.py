'''
Feature x (corpus, L1) heatmap of shining-through effect sizes for the 45 handcrafted features.

For every corpus (L2, NN, TR1, TR2), every L1 (de/es/fr/it) and every feature:
  Cohen's d = (mean of this L1 - mean of the other three L1s) / pooled SD, within that corpus.
|d| says how strongly the feature marks that L1 in that corpus (0.2 small, 0.5 medium, 0.8 large);
the sign says whether the L1 uses the feature more (+) or less (-) than the other L1s.

Outputs (in --output: figures in plots/, tables in csv/):
  l1_feature_heatmap_abs.png     |d|, binned colour scale, cells below --min-d left blank
  l1_feature_heatmap_signed.png  signed d, same row/column order (shows whether directions agree)
  l1_feature_means.png           simple average per corpus_L1 (value written in the cell; colour = low -> high
                                 within the feature's row, because the features have different scales)
  cohens_d.csv                   all values (feature x corpus_L1)
  feature_means.csv              all averages (feature x corpus_L1)
  shared_effects.csv             features with |d| >= --shared-d and the same sign for one L1 in >= 3 corpora

Rows are grouped by hierarchical clustering of their |d| profiles (horizontal lines between groups).

Run:  python l1_feature_heatmap.py
      python l1_feature_heatmap.py --groups 8 --min-d 0.2
'''
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap
from scipy.cluster.hierarchy import fcluster, linkage, leaves_list

# ---------- CONFIG ----------
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_FILE = SCRIPT_DIR.parent / "all_corpora_520.csv"
NAMES = {"L2": "L2", "Non-native Europarl": "NN", "TR": "TR1", "Europarl": "TR2"}
CORPORA = ["L2", "NN", "TR1", "TR2"]
LANGUAGES = ["de", "es", "fr", "it"]
META = ["corpus", "language", "afile", "group"]
EXCLUDE = ["sentlength"]      # dropped from every calculation (treated like META)
# ----------------------------


def cohens_d(data, feature_cols):
    '''One column per corpus_L1: d of that L1 against the other three L1s of the same corpus.'''
    cols = {}
    for c in CORPORA:
        df = data[data["corpus"] == c]
        for lang in LANGUAGES:
            a = df.loc[df["language"] == lang, feature_cols]
            b = df.loc[df["language"] != lang, feature_cols]
            pooled = np.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(a) + len(b) - 2))
            cols[f"{c}_{lang}"] = (a.mean() - b.mean()) / pooled.where(pooled > 0)   # constant feature -> NaN
    return pd.DataFrame(cols)


def order_rows(absd, n_groups):
    '''Ward clustering of the |d| profiles; groups ordered by their mean |d|, rows inside a group too.'''
    x = absd.fillna(0).to_numpy()
    groups = fcluster(linkage(x, "ward"), n_groups, "maxclust")
    leaf_pos = {i: p for p, i in enumerate(leaves_list(linkage(x, "ward")))}
    frame = pd.DataFrame({"group": groups, "mean": x.mean(1), "leaf": [leaf_pos[i] for i in range(len(x))]},
                         index=absd.index)
    group_mean = frame.groupby("group")["mean"].mean()
    frame["group_rank"] = frame["group"].map(group_mean.rank(ascending=False))
    frame = frame.sort_values(["group_rank", "mean"], ascending=[True, False])
    breaks = np.flatnonzero(np.diff(frame["group_rank"].to_numpy())) + 1
    return list(frame.index), breaks


def feature_means(data, feature_cols):
    '''Simple average of every feature per corpus_L1 (one column per corpus_L1).'''
    return pd.DataFrame({f"{c}_{lang}": data.loc[(data["corpus"] == c) & (data["language"] == lang),
                                                 feature_cols].mean()
                         for c in CORPORA for lang in LANGUAGES})


def short(v):
    # 3 significant digits without scientific notation (0.00434, 0.153, 23.4)
    return "" if pd.isna(v) else np.format_float_positional(v, precision=3, unique=False, fractional=False, trim="-")


def output_dirs(out):
    '''results/plots for the figures, results/csv for the tables.'''
    plots, csvs = Path(out) / "plots", Path(out) / "csv"
    plots.mkdir(parents=True, exist_ok=True)
    csvs.mkdir(parents=True, exist_ok=True)
    return plots, csvs


def draw(matrix, breaks, cmap, norm, cbar_ticks, cbar_label, title, path, annot=None, cbar_ticklabels=None,
         block=4, fmt=".2f", highlight=None):
    '''matrix sets the colours; annot (same shape, strings) is written into the cells.
    block = columns per corpus (4 = one per L1 with the corpus name above, 1 = one column per corpus).
    highlight (same shape, bool): cells drawn with a thick black frame and bold text.'''
    n_rows, n_cols = matrix.shape
    fig, ax = plt.subplots(figsize=((0.7 if block > 1 else 1.0) * n_cols + 3, 0.26 * n_rows + 1.8))
    mesh = ax.pcolormesh(np.ma.masked_invalid(matrix.to_numpy()), cmap=cmap, norm=norm,
                         edgecolors="#d9d9d9", linewidth=0.4)
    ax.set_xlim(0, n_cols); ax.set_ylim(n_rows, 0)
    if annot is not None:
        values = matrix.to_numpy()
        for i in range(n_rows):
            for j in range(n_cols):
                text = annot.iat[i, j]
                if not text:
                    continue
                dark = not np.isnan(values[i, j]) and \
                    np.dot(cmap(norm(values[i, j]))[:3], [0.299, 0.587, 0.114]) < 0.5
                strong = highlight is not None and bool(highlight.iat[i, j])
                ax.text(j + 0.5, i + 0.5, text, ha="center", va="center", fontsize=6 if strong else 5.5,
                        fontweight="bold" if strong else "normal", color="white" if dark else "#222222")
    if highlight is not None:
        for i, j in zip(*np.nonzero(highlight.to_numpy(bool))):
            ax.add_patch(plt.Rectangle((j + 0.06, i + 0.08), 0.88, 0.84, fill=False, edgecolor="black",
                                       linewidth=1.4, zorder=3))

    # columns: L1 ticks at the top, corpus names above them, a dark line between corpora
    ax.xaxis.tick_top()
    ax.set_xticks(np.arange(n_cols) + 0.5)
    if block > 1:
        ax.set_xticklabels([c.split("_")[1] for c in matrix.columns], fontsize=8)
        for i, c in enumerate(CORPORA):
            ax.text(block * i + block / 2, -1.6, c, ha="center", va="bottom", fontsize=10, fontweight="bold")
    else:
        ax.set_xticklabels(matrix.columns, fontsize=10, fontweight="bold")
    for i in range(1, n_cols // block):
        ax.axvline(block * i, color="black", lw=1.2)
    # rows: feature names, a dark line between clusters
    ax.set_yticks(np.arange(n_rows) + 0.5)
    ax.set_yticklabels(matrix.index, fontsize=8)
    for b in breaks:
        ax.axhline(b, color="black", lw=1.0)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)

    cbar = fig.colorbar(mesh, ax=ax, ticks=cbar_ticks, shrink=0.6, pad=0.03)
    cbar.ax.set_yticklabels(cbar_ticklabels or [format(t, fmt) for t in cbar_ticks], fontsize=8)
    cbar.set_label(cbar_label)
    ax.set_title(title, fontsize=11, pad=48)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-file", default=str(DATA_FILE))
    parser.add_argument("--min-d", type=float, default=0.10, help="|d| below this is left blank")
    parser.add_argument("--shared-d", type=float, default=0.3,
                        help="|d| threshold for shared_effects.csv (same sign for one L1 in >= 3 corpora)")
    parser.add_argument("--groups", type=int, default=6, help="number of feature clusters (horizontal lines)")
    parser.add_argument("--output", default=str(SCRIPT_DIR / "results"))
    args = parser.parse_args()

    plots, csvs = output_dirs(args.output)
    data = pd.read_csv(args.data_file)
    data["corpus"] = data["corpus"].map(NAMES)
    feature_cols = [c for c in data.columns if c not in META + EXCLUDE]
    print(f"{len(data)} chunks, {len(feature_cols)} features")

    d = cohens_d(data, feature_cols)
    d.to_csv(csvs / "cohens_d.csv", float_format="%.4f")
    constant = list(d.index[d.isna().all(axis=1)])
    if constant:
        print(f"constant in every corpus (blank row): {constant}")

    absd = d.abs()
    rows, breaks = order_rows(absd, args.groups)

    # |d|: 6 equal bins from min-d to the top (at least 1.2, as in the reference figure), blank below min-d
    top = max(1.2, np.ceil(np.nanmax(absd.to_numpy()) * 10) / 10)
    bounds = np.linspace(args.min_d, top, 7)
    cmap = ListedColormap(plt.get_cmap("YlGnBu")(np.linspace(0.05, 1, 6)))
    shown = absd.loc[rows].where(absd.loc[rows] >= args.min_d)
    draw(shown, breaks, cmap, BoundaryNorm(bounds, 6), bounds,
         "|Cohen's d|  (L1 vs other three L1s)",
         f"Shining-through per feature: |d| of each L1 in each corpus (blank = |d| < {args.min_d:g})",
         plots / "l1_feature_heatmap_abs.png", annot=shown.map(lambda v: "" if pd.isna(v) else f"{v:.2f}"))

    # signed d: diverging, neutral around 0, same bins mirrored
    sbounds = np.r_[-bounds[::-1], bounds]
    scmap = ListedColormap(plt.get_cmap("RdBu_r")(np.r_[np.linspace(0, 0.42, 6), 0.5, np.linspace(0.58, 1, 6)]))
    draw(d.loc[rows].clip(-top, top), breaks, scmap, BoundaryNorm(sbounds, 13), sbounds,
         "Cohen's d  (+ = L1 uses the feature more)",
         "Direction of each effect (red = more than the other L1s, blue = less; white = |d| < "
         f"{args.min_d:g})", plots / "l1_feature_heatmap_signed.png",
         annot=d.loc[rows].map(lambda v: "" if pd.isna(v) or abs(v) < args.min_d else f"{v:+.2f}"))

    # simple averages: the value is written in the cell; colour = position between the lowest (0) and
    # highest (1) average of that feature over the 16 corpus_L1 columns (features have different scales)
    means = feature_means(data, feature_cols)
    means.to_csv(csvs / "feature_means.csv", float_format="%.6g")
    m = means.loc[rows]
    span = (m.max(axis=1) - m.min(axis=1))
    rel = m.sub(m.min(axis=1), axis=0).div(span.where(span > 0), axis=0)
    mbounds = np.linspace(0, 1, 7)
    draw(rel, breaks, cmap, BoundaryNorm(mbounds, 6), mbounds, "position within the feature's row",
         "Average value of each feature per L1 and corpus (number = mean; colour = low → high within the row)",
         plots / "l1_feature_means.png", annot=m.map(short),
         cbar_ticklabels=["lowest"] + [""] * 5 + ["highest"])

    # features with |d| >= shared-d and the same sign for one L1 in at least 3 of the 4 corpora
    rows_out = []
    for lang in LANGUAGES:
        sub = d[[f"{c}_{lang}" for c in CORPORA]]
        for feat in d.index:
            pos, neg = (sub.loc[feat] >= args.shared_d).sum(), (sub.loc[feat] <= -args.shared_d).sum()
            if max(pos, neg) >= 3:
                rows_out.append({"L1": lang, "feature": feat, "direction": "+" if pos >= neg else "-",
                                 "n_corpora": int(max(pos, neg)),
                                 **{c: round(sub.loc[feat, f"{c}_{lang}"], 2) for c in CORPORA}})
    shared = pd.DataFrame(rows_out)
    shared.to_csv(csvs / "shared_effects.csv", index=False)
    print(f"\nfeatures with |d| >= {args.shared_d:g} and the same sign for one L1 in >= 3 of 4 corpora: "
          f"{len(shared)}")
    if len(shared):
        print(shared.to_string(index=False))
    print(f"\nWritten to {plots} and {csvs}")


if __name__ == "__main__":
    main()
