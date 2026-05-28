"""
FILE 2 OF 5: Model Training & Hyperparameter Tuning

Algorithms:
  1. Logistic Regression
  2. Decision Tree
  3. Naive Bayes
  4. K-Nearest Neighbours (KNN)
  5. Support Vector Machine (SVM)
  6. Random Forest

Method: GridSearchCV with 5-fold Stratified Cross-Validation
Metric: Weighted F1-Score (handles class imbalance fairly)
"""

import os, pickle, time, warnings
import numpy as np
import pandas as pd
import time
_start = time.time()

from sklearn.linear_model    import LogisticRegression
from sklearn.tree            import DecisionTreeClassifier
from sklearn.naive_bayes     import GaussianNB
from sklearn.neighbors       import KNeighborsClassifier
from sklearn.svm             import SVC
from sklearn.ensemble        import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics         import make_scorer, f1_score

warnings.filterwarnings('ignore')
os.makedirs("outputs/models", exist_ok=True)

# ──────────────────────────────────────────────────────────────────────
# LOAD SMOTE-BALANCED TRAINING DATA (produced by file1_preprocessing.py)
# ──────────────────────────────────────────────────────────────────────
print("=" * 60)
print("FILE 2: MODEL TRAINING & HYPERPARAMETER TUNING")
print("=" * 60)

X_train = np.load("outputs/X_train_smote.npy")
y_train = np.load("outputs/y_train_smote.npy")

print(f"\nTraining data loaded:")
print(f"  Shape : {X_train.shape}")
print(f"  Classes: {dict(zip(['Dropout','Enrolled','Graduate'], np.bincount(y_train.astype(int))))}")

# ──────────────────────────────────────────────────────────────────────
# MODEL DEFINITIONS + HYPERPARAMETER GRIDS
# ──────────────────────────────────────────────────────────────────────
MODELS = {

    "Logistic_Regression": {
        "estimator": LogisticRegression(
            solver='lbfgs',
            max_iter=2000, random_state=42
        ),
        "params": {
            "C":       [0.01, 0.1, 1.0, 10.0, 100.0],
            "penalty": ["l2"],
        },
    },

    "Decision_Tree": {
        "estimator": DecisionTreeClassifier(random_state=42),
        "params": {
            "max_depth":         [5, 10, 15, 20, None],
            "min_samples_split": [2, 5, 10],
            "criterion":         ["gini", "entropy"],
        },
    },

    "Naive_Bayes": {
        "estimator": GaussianNB(),
        "params": {
            "var_smoothing": np.logspace(-12, -6, 7),
        },
    },

    "KNN": {
        "estimator": KNeighborsClassifier(n_jobs=-1),
        "params": {
            "n_neighbors": [3, 5, 7, 11, 15],
            "weights":     ["uniform", "distance"],
            "metric":      ["euclidean", "manhattan"],
        },
    },

    "SVM": {
        "estimator": SVC(probability=True, random_state=42, cache_size=500),
        "params": {
            "C":      [0.1, 1.0, 10.0],
            "kernel": ["rbf", "linear"],
            "gamma":  ["scale", "auto"],
        },
    },

    "Random_Forest": {
        "estimator": RandomForestClassifier(random_state=42, n_jobs=-1),
        "params": {
            "n_estimators":      [100, 200, 300],
            "max_depth":         [10, 20, None],
            "min_samples_split": [2, 5],
            "max_features":      ["sqrt", "log2"],
        },
    },
}

# ──────────────────────────────────────────────────────────────────────
# GRIDSEARCHCV — 5-FOLD STRATIFIED CROSS-VALIDATION
# ──────────────────────────────────────────────────────────────────────
CV      = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
SCORER  = make_scorer(f1_score, average='weighted')

results = []

print(f"\nRunning GridSearchCV (5-fold, F1-weighted scoring) ...\n")
print(f"  {'Model':<22} {'Best CV F1':<12} {'Time':>8}")
print(f"  {'-'*50}")

for name, cfg in MODELS.items():
    t0 = time.time()

    gs = GridSearchCV(
        estimator  = cfg["estimator"],
        param_grid = cfg["params"],
        cv         = CV,
        scoring    = SCORER,
        refit      = True,      # refit best model on full X_train after search
        n_jobs     = -1,
        verbose    = 0,
    )
    gs.fit(X_train, y_train)

    elapsed = time.time() - t0

    # Save best model
    with open(f"outputs/models/{name}.pkl", "wb") as f:
        pickle.dump(gs.best_estimator_, f)

    print(f"  {name:<22} {gs.best_score_:.4f}       {elapsed:>6.1f}s")

    results.append({
        "Model":       name,
        "Best_CV_F1":  round(gs.best_score_, 4),
        "Best_Params": str(gs.best_params_),
        "Time_s":      round(elapsed, 1),
    })

# ──────────────────────────────────────────────────────────────────────
# SAVE RESULTS
# ──────────────────────────────────────────────────────────────────────
df = pd.DataFrame(results).sort_values("Best_CV_F1", ascending=False)
df.to_csv("outputs/cv_results.csv", index=False)

# Best parameters text report
lines = [
    "BEST HYPERPARAMETERS — COM748 SPPS",
    "GridSearchCV | 5-fold Stratified CV | Scoring: F1-weighted",
    "=" * 60,
    ""
]
for _, row in df.iterrows():
    lines.append(f"Model : {row['Model']}")
    lines.append(f"  CV F1     : {row['Best_CV_F1']}")
    lines.append(f"  Params    : {row['Best_Params']}")
    lines.append(f"  Search time: {row['Time_s']}s")
    lines.append("")

with open("outputs/best_params.txt", "w") as f:
    f.write("\n".join(lines))

print(f"\nResults (sorted by CV F1):")
print(df[["Model","Best_CV_F1","Time_s"]].to_string(index=False))
print(f"\nSaved:")
print(f"  outputs/models/       <- 6 trained model .pkl files")
print(f"  outputs/cv_results.csv")
print(f"  outputs/best_params.txt")
print("\n✓ File 2 complete — run file3_evaluation.py next")
print(f"\n✓ Module runtime: {(time.time()-_start)/60:.1f} minutes")
