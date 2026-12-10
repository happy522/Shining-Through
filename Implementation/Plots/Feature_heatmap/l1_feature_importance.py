'''
Feature importance of the 45 handcrafted features for every corpus and every L1, with the two methods
already used in this repository:

  ANOVA  SelectKBest(f_classif) F score (Ref_Shining_Through_4_Corpora_520.ipynb, RQ5;
         Shining_Through_4_Corpora_520.ipynb, RQ5)
  RF     RandomForestClassifier(n_estimators=200).feature_importances_
         (TR1 and L2/Analysis_Implemntation.ipynb, top_10_feature_New_Shining_through.ipynb)

For every corpus (L2, NN, TR1, TR2) and every L1 (de/es/fr/it) the target is "this L1 vs the other three
L1s" of that corpus, so there is one importance value per feature and corpus_L1 column. Every feature's
value is written in its box; the top --top of every column (SelectKBest k = 10) get a black frame and
bold text (--only-top shows only those boxes);
the colour bins are quantiles of all values because the scores are very skewed.

Rows are grouped by the number of corpora in which the feature is in the top --top for at least one L1
(4, 3, 2, 1, 0 corpora), and sorted inside a group by their mean rank.

Outputs (in --output: figures in plots/, tables in csv/):
  importance_anova.png, importance_rf.png    heatmaps (rows = features, columns = corpus x L1)
  importance_anova.csv, importance_rf.csv    all values (feature x corpus_L1); ANOVA also with p values
  importance_top.csv                         the top --top features per corpus_L1 and method

Run:  python l1_feature_importance.py
      python l1_feature_importance.py --top 15 --trees 500
'''
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import f_classif

from l1_feature_heatmap import CORPORA, DATA_FILE, EXCLUDE, LANGUAGES, META, NAMES, draw, output_dirs

# ---------- CONFIG ----------
SCRIPT_DIR = Path(__file__).resolve().parent
RANDOM_SEED = 42
# ----------------------------


def importance(data, feature_cols, trees):
    '''ANOVA F, p and random forest importance per corpus_L1 (this L1 vs the other three).'''
    F, P, RF = {}, {}, {}
    for c in CORPORA:
        df = data[data["corpus"] == c]
        cols = [f for f in feature_cols if df[f].nunique() > 1]          # constant features have no score
        for lang in LANGUAGES:
            y = (df["language"] == lang).astype(int).to_numpy()
            f, p = f_classif(df[cols], y)
            rf = RandomForestClassifier(n_estimators=trees, random_state=RANDOM_SEED, n_jobs=-1).fit(df[cols], y)
            key = f"{c}_{lang}"
            F[key], P[key] = pd.Series(f, cols), pd.Series(p, cols)
            RF[key] = pd.Series(rf.feature_importances_, cols)
    frame = lambda d: pd.DataFrame(d).reindex(feature_cols)
    return frame(F), frame(P), frame(RF)


def order_rows(values, top):
    '''Rows grouped by the number of corpora where the feature is top-k for at least one L1.'''
    ranks = values.rank(ascending=False)
    in_top = ranks <= top
    n_corpora = sum(in_top[[f"{c}_{l}" for l in LANGUAGES]].any(axis=1).astype(int) for c in CORPORA)
    frame = pd.DataFrame({"n": n_corpora, "mean_rank": ranks.mean(axis=1)}) \
              .sort_values(["n", "mean_rank"], ascending=[False, True])
    breaks = np.flatnonzero(np.diff(frame["n"].to_numpy())) + 1
    return list(frame.index), breaks, frame["n"]


def plot(values, top, only_top, label, fmt, path):
    rows, _, n = order_rows(values, top)
    in_top = (values.rank(ascending=False) <= top).loc[rows]          # top-k of every column (per corpus_L1)
    shown = (values.where(values.rank(ascending=False) <= top) if only_top else values).loc[rows]
    # colour bins at quantiles of all shown values: the scores are very skewed (few large, many small),
    # equal-width bins would make almost every box the same colour
    v = shown.to_numpy()[~np.isnan(shown.to_numpy())]
    bounds = np.unique(np.quantile(v, [0, 0.2, 0.4, 0.6, 0.8, 0.95, 1]))
    cmap = ListedColormap(plt.get_cmap("YlGnBu")(np.linspace(0.05, 1, len(bounds) - 1)))
    draw(shown, [], cmap, BoundaryNorm(bounds, len(bounds) - 1), bounds,
         f"{label}\n(colour bins = quantiles; framed bold boxes = top {top} of the column)", "", path,
         annot=shown.map(lambda x: "" if pd.isna(x) else format(x, fmt)), fmt=fmt, highlight=in_top)
    return rows, n


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-file", default=str(DATA_FILE))
    parser.add_argument("--top", type=int, default=10, help="top-k used for the row groups (SelectKBest k)")
    parser.add_argument("--only-top", action="store_true", help="show only the top-k boxes of every column")
    parser.add_argument("--trees", type=int, default=200, help="random forest n_estimators")
    parser.add_argument("--output", default=str(SCRIPT_DIR / "results"))
    args = parser.parse_args()

    plots, csvs = output_dirs(args.output)
    data = pd.read_csv(args.data_file)
    data["corpus"] = data["corpus"].map(NAMES)
    feature_cols = [c for c in data.columns if c not in META + EXCLUDE]
    print(f"{len(data)} chunks, {len(feature_cols)} features")

    F, P, RF = importance(data, feature_cols, args.trees)
    pd.concat({"F": F, "p": P}, axis=1).to_csv(csvs / "importance_anova.csv", float_format="%.6g")
    RF.to_csv(csvs / "importance_rf.csv", float_format="%.6g")

    top_rows = []
    for method, values in [("ANOVA", F), ("RF", RF)]:
        for col in values.columns:
            best = values[col].sort_values(ascending=False).head(args.top)
            top_rows += [{"method": method, "corpus": col.split("_")[0], "L1": col.split("_")[1], "rank": r,
                          "feature": f, "value": v} for r, (f, v) in enumerate(best.items(), 1)]
    pd.DataFrame(top_rows).to_csv(csvs / "importance_top.csv", index=False)

    for method, values, label, fmt, path in [
            ("ANOVA", F, "ANOVA F (this L1 vs the other three)", ".1f", plots / "importance_anova.png"),
            ("RF", RF, "random forest feature importance (MDI, sums to 1 per column)", ".3f",
             plots / "importance_rf.png")]:
        rows, n = plot(values, args.top, args.only_top, label, fmt, path)
        print(f"\n{method}: top {args.top} for some L1 in all 4 corpora: {', '.join(n.index[n == 4]) or 'none'}")
        print(f"{method}: in 3 corpora: {', '.join(n.index[n == 3]) or 'none'}")

    a = F.rank(ascending=False) <= args.top
    b = RF.rank(ascending=False) <= args.top
    print(f"\nagreement of the two top-{args.top} lists, per corpus_L1 (shared features out of {args.top}):")
    print((a & b).sum().to_frame("shared").T.to_string())
    print(f"\nWritten to {plots} and {csvs}")


if __name__ == "__main__":
    main()
