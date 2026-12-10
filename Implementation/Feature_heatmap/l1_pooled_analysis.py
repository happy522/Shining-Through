'''
Whole-data analysis (all four corpora together), two questions, features (EXCLUDE removed; features constant in a corpus dropped):

A) Pooled L1 importance: which features identify the L1 over ALL corpora?
   Every feature is z-scored inside its corpus first, so differences between corpora (different genres,
   different scale) cannot fake an L1 effect. Then, per L1 (this L1 vs the other three, 8320 chunks):
     Cohen's d, ANOVA F, random forest importance (RF), and
     sign agreement = in how many of the 4 corpora the d of the pooled direction is >= 0.1 in the same direction.
B) Corpus importance inside each L1: which features separate the four corpora within one L1
   (4-class corpus model per L1; ANOVA F, RF importance, 5-fold grouped-CV accuracy of the RF).
   Large = the feature is a marker of the corpus (genre / text type), not of the L1.
   Compare with A: features high in A and low in B are the cleanest L1 markers.

Outputs (in --output): csv/pooled_l1_importance.csv, csv/corpus_importance_per_l1.csv,
  csv/corpus_model_accuracy.csv, plots/pooled_l1_vs_corpus.png

Run:  python l1_pooled_analysis.py --data-file path\\to\\all_corpora_520.csv
'''
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import f_classif
from sklearn.model_selection import GroupKFold, cross_val_score

from l1_feature_heatmap import CORPORA, DATA_FILE, EXCLUDE, LANGUAGES, META, NAMES, output_dirs

SCRIPT_DIR = Path(__file__).resolve().parent
SEED = 42


def d_of(a, b):
    pooled = np.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(a) + len(b) - 2))
    return (a.mean() - b.mean()) / pooled.where(pooled > 0)


def rf(trees):
    return RandomForestClassifier(n_estimators=trees, random_state=SEED, n_jobs=-1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-file", default=str(DATA_FILE))
    ap.add_argument("--trees", type=int, default=300)
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--output", default=str(SCRIPT_DIR / "results"))
    a = ap.parse_args()

    plots, csvs = output_dirs(a.output)
    data = pd.read_csv(a.data_file)
    data["corpus"] = data["corpus"].map(NAMES)
    feats = [c for c in data.columns if c not in META + EXCLUDE]
    feats = [f for f in feats if data.groupby("corpus")[f].std().min() > 0]       # constant in some corpus (correl, mquantif) -> drop
    z = data.copy()
    z[feats] = data.groupby("corpus")[feats].transform(lambda s: (s - s.mean()) / s.std())
    print(f"{len(z)} chunks, {len(feats)} features (z-scored within corpus)")

    # ---- A: pooled L1 importance
    rows = {}
    for lang in LANGUAGES:
        y = (z["language"] == lang).astype(int).to_numpy()
        d = d_of(z.loc[y == 1, feats], z.loc[y == 0, feats])
        F, p = f_classif(z[feats], y)
        imp = rf(a.trees).fit(z[feats], y).feature_importances_
        agree = pd.Series(0, index=feats)
        for c in CORPORA:
            m = z["corpus"] == c
            dc = d_of(z.loc[m & (z["language"] == lang), feats], z.loc[m & (z["language"] != lang), feats])
            agree += ((np.sign(dc) == np.sign(d)) & (dc.abs() >= 0.1)).astype(int)
        for name, v in [("d", d), ("F", pd.Series(F, feats)), ("p", pd.Series(p, feats)),
                        ("RF", pd.Series(imp, feats)), ("corpora_same_sign", agree)]:
            rows[(lang, name)] = v
    A = pd.DataFrame(rows)
    A.to_csv(csvs / "pooled_l1_importance.csv", float_format="%.5g")

    # ---- B: corpus importance inside each L1
    B, acc = {}, []
    for lang in LANGUAGES:
        df = data[data["language"] == lang]
        y = df["corpus"].map(CORPORA.index).to_numpy()
        F, _ = f_classif(df[feats], y)
        model = rf(a.trees).fit(df[feats], y)
        B[(lang, "F")] = pd.Series(F, feats)
        B[(lang, "RF")] = pd.Series(model.feature_importances_, feats)
        cv = cross_val_score(rf(100), df[feats], y, groups=df["group"], cv=GroupKFold(5))
        acc.append({"L1": lang, "corpus_accuracy": cv.mean(), "chance": 0.25})
        print(f"{lang}: corpus accuracy from the {len(feats)} features {cv.mean():.3f} (chance 0.25)")
    B = pd.DataFrame(B)
    B.to_csv(csvs / "corpus_importance_per_l1.csv", float_format="%.5g")
    pd.DataFrame(acc).to_csv(csvs / "corpus_model_accuracy.csv", index=False, float_format="%.4f")

    # ---- console summary
    for lang in LANGUAGES:
        top = A[(lang, "RF")].rank(ascending=False) <= a.top
        topF = A[(lang, "F")].rank(ascending=False) <= a.top
        both = A.index[top & topF]
        print(f"\n{lang.upper()} pooled: top-{a.top} in both ANOVA and RF: "
              + ", ".join(f"{f}({A.at[f, (lang, 'd')]:+.2f}, {int(A.at[f, (lang, 'corpora_same_sign')])}/4)"
                          for f in sorted(both, key=lambda f: -A.at[f, (lang, 'F')])))

    # ---- figure: pooled L1 RF rank vs corpus-marker strength (RF mean over L1)
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.6), sharey=True)
    corpus_rf = B.xs("RF", axis=1, level=1).mean(axis=1)
    for ax, lang in zip(axes, LANGUAGES):
        x, yv = A[(lang, "RF")], corpus_rf
        ax.scatter(x, yv, s=18, c=A[(lang, "corpora_same_sign")], cmap="YlGnBu", vmin=0, vmax=4,
                   edgecolors="#555", linewidths=0.4)
        for f in x.sort_values(ascending=False).index[:8]:
            ax.annotate(f, (x[f], yv[f]), fontsize=7, xytext=(3, 3), textcoords="offset points")
        ax.set_title(f"L1 = {lang.upper()}")
        ax.set_xlabel("pooled L1 importance (RF)")
    axes[0].set_ylabel("corpus-marker strength (RF, mean over L1)")
    fig.suptitle("Right and low = clean L1 markers; high up = features that mostly mark the corpus "
                 "(colour = corpora where the L1 direction agrees)", fontsize=10)
    fig.savefig(plots / "pooled_l1_vs_corpus.png", dpi=200, bbox_inches="tight")
    print(f"\nWritten to {plots} and {csvs}")


if __name__ == "__main__":
    main()
