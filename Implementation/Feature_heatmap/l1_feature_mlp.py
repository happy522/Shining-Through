'''
Feature importance of the 45 handcrafted features for every corpus and L1 from the MLP, in the same
layout as l1_feature_importance.py (rows = features, columns = corpus x L1).

MLP (the classifier of the notebooks: StandardScaler + MLPClassifier(64, 32), early stopping)
  4-class L1 model per corpus, 5 grouped folds (speaker / document never in train and test).
  Permutation importance on the held-out chunks: one feature is shuffled (--repeats times) and the
  drop in F1 of every L1 is measured, then averaged over the folds.
  = how much the MLP's recognition of that L1 depends on the feature. Values near 0 or below 0 mean
  the MLP does not need the feature (a correlated feature can carry the same information).
The top --top features of every column get a black frame and bold text.

Outputs (in --output: figures in plots/, tables in csv/):
  importance_mlp.png, importance_mlp.csv, mlp_performance.csv (F1 of the MLP per corpus and L1)

Run:  python l1_feature_mlp.py
      python l1_feature_mlp.py --repeats 10
'''
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from l1_feature_heatmap import CORPORA, DATA_FILE, EXCLUDE, LANGUAGES, META, NAMES, output_dirs
from l1_feature_importance import plot

# ---------- CONFIG ----------
SCRIPT_DIR = Path(__file__).resolve().parent
N_FOLDS = 5
RANDOM_SEED = 42
# ----------------------------


def mlp(seed):
    return make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300,
                                                         early_stopping=True, random_state=seed))


def per_l1_f1(y, pred):
    return f1_score(y, pred, labels=range(len(LANGUAGES)), average=None, zero_division=0)


def mlp_importance(df, cols, repeats):
    '''Drop in the F1 of every L1 when one feature is shuffled in the held-out fold (mean over folds).'''
    X, y = df[cols].to_numpy(float), df["language"].map(LANGUAGES.index).to_numpy()
    rng = np.random.default_rng(RANDOM_SEED)
    drops, base_f1 = [], []
    folds = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=RANDOM_SEED).split(X, y, df["group"])
    for k, (tr, te) in enumerate(folds):
        model = mlp(RANDOM_SEED + k).fit(X[tr], y[tr])
        base = per_l1_f1(y[te], model.predict(X[te]))
        base_f1.append(base)
        fold = np.zeros((len(cols), len(LANGUAGES)))
        for j in range(len(cols)):
            for _ in range(repeats):
                Xp = X[te].copy()
                Xp[:, j] = rng.permutation(Xp[:, j])
                fold[j] += base - per_l1_f1(y[te], model.predict(Xp))
        drops.append(fold / repeats)
    return pd.DataFrame(np.mean(drops, axis=0), index=cols, columns=LANGUAGES), np.mean(base_f1, axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-file", default=str(DATA_FILE))
    parser.add_argument("--repeats", type=int, default=5, help="shuffles per feature and fold")
    parser.add_argument("--top", type=int, default=10, help="features framed per column")
    parser.add_argument("--output", default=str(SCRIPT_DIR / "results"))
    args = parser.parse_args()

    plots, csvs = output_dirs(args.output)
    data = pd.read_csv(args.data_file)
    data["corpus"] = data["corpus"].map(NAMES)
    feature_cols = [c for c in data.columns if c not in META + EXCLUDE]

    mlp_cols, perf = {}, {}
    for c in CORPORA:
        df = data[data["corpus"] == c].reset_index(drop=True)
        cols = [f for f in feature_cols if df[f].nunique() > 1]
        imp, base = mlp_importance(df, cols, args.repeats)
        for lang in LANGUAGES:
            mlp_cols[f"{c}_{lang}"] = imp[lang]
        perf[c] = {"macro_f1": base.mean(), **{f"f1_{l}": v for l, v in zip(LANGUAGES, base)}}
        print(f"{c}: MLP macro-F1 {base.mean():.3f} (" + ", ".join(f"{l} {v:.2f}" for l, v in zip(LANGUAGES, base))
              + ")")

    MLP = pd.DataFrame(mlp_cols).reindex(feature_cols)
    MLP.to_csv(csvs / "importance_mlp.csv", float_format="%.5f")
    pd.DataFrame(perf).T.to_csv(csvs / "mlp_performance.csv", float_format="%.4f")
    plot(MLP, args.top, False, "drop in F1 of the L1 when the feature is shuffled", ".3f",
         plots / "importance_mlp.png")
    print(f"\nWritten to {plots} and {csvs}")


if __name__ == "__main__":
    main()
