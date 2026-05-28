"""
FILE 3 OF 5: Evaluation & Results

Produces all results tables and figures for Section IV of the paper:
  - Accuracy, Precision, Recall, F1 (weighted + macro + per-class)
  - Confusion matrices for all 6 models
  - ROC curves (One-vs-Rest, per class)
  - Model comparison bar chart
  - SMOTE impact analysis (with vs without)
"""

import os, pickle, copy, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import time
_start = time.time()
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
    roc_curve, auc
)
from sklearn.preprocessing import label_binarize

warnings.filterwarnings('ignore')
os.makedirs("outputs/figures", exist_ok=True)

print("=" * 60)
print("FILE 3: EVALUATION & RESULTS")
print("=" * 60)

# -----------------------------------------------------------------------
# 1. LOAD DATA AND MODELS
# -----------------------------------------------------------------------
X_test        = np.load("outputs/X_test_processed.npy")
y_test        = np.load("outputs/y_test.npy")
X_train_smote = np.load("outputs/X_train_smote.npy")
y_train_smote = np.load("outputs/y_train_smote.npy")
X_train_raw   = np.load("outputs/X_train_processed.npy")
y_train_raw   = np.load("outputs/y_train.npy")

CLASS_NAMES = ['Dropout', 'Enrolled', 'Graduate']
MODEL_NAMES = [
    "Logistic_Regression", "Decision_Tree", "Naive_Bayes",
    "KNN", "SVM", "Random_Forest"
]
MODEL_LABELS = [
    "Logistic\nRegression", "Decision\nTree", "Naive\nBayes",
    "KNN", "SVM", "Random\nForest"
]
COLOURS = ['#E74C3C', '#F39C12', '#27AE60']
MODEL_COLS = ['#2E75B6', '#E67E22', '#8E44AD', '#16A085', '#C0392B', '#27AE60']

models = {}
for name in MODEL_NAMES:
    with open(f"outputs/models/{name}.pkl", "rb") as f:
        models[name] = pickle.load(f)

print(f"\nLoaded {len(models)} models | Test set: {X_test.shape}")

# -----------------------------------------------------------------------
# 2. COMPUTE ALL METRICS ON TEST SET
# -----------------------------------------------------------------------
results = []

for name, model in models.items():
    y_pred = model.predict(X_test)

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    rec  = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1w  = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    f1m  = f1_score(y_test, y_pred, average='macro', zero_division=0)
    f1_per = f1_score(y_test, y_pred, average=None, zero_division=0)

    label = name.replace("_", " ")
    results.append({
        "Model":         label,
        "Accuracy":      round(acc,  4),
        "Precision (W)": round(prec, 4),
        "Recall (W)":    round(rec,  4),
        "F1 Weighted":   round(f1w,  4),
        "F1 Macro":      round(f1m,  4),
        "F1 Dropout":    round(f1_per[0], 4),
        "F1 Enrolled":   round(f1_per[1], 4),
        "F1 Graduate":   round(f1_per[2], 4),
    })

results_df = pd.DataFrame(results).sort_values("F1 Weighted", ascending=False)
results_df.to_csv("outputs/results_table.csv", index=False)

print("\nTest Set Results (sorted by F1 Weighted):")
print(results_df.to_string(index=False))

# -----------------------------------------------------------------------
# 3. FIGURE 1 -- CONFUSION MATRICES (2x3 grid)
# -----------------------------------------------------------------------
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle(
    "Confusion Matrices -- All Six Classifiers\n"
    "Test Set (885 samples) | After SMOTE Balancing",
    fontsize=14, fontweight='bold'
)
axes_flat = axes.flatten()

for ax, name in zip(axes_flat, MODEL_NAMES):
    model  = models[name]
    y_pred = model.predict(X_test)
    cm     = confusion_matrix(y_test, y_pred)
    cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    sns.heatmap(
        cm, annot=True, fmt='d', ax=ax,
        cmap='Blues', cbar=False,
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        linewidths=0.5, linecolor='white'
    )
    # Overlay row percentages
    for i in range(3):
        for j in range(3):
            ax.text(
                j + 0.5, i + 0.78,
                f"({cm_pct[i,j]:.0%})",
                ha='center', va='center', fontsize=8,
                color='white' if cm_pct[i, j] > 0.55 else 'dimgray'
            )

    f1  = f1_score(y_test, y_pred, average='weighted')
    acc = accuracy_score(y_test, y_pred)
    ax.set_title(
        f"{name.replace('_',' ')}\nAcc={acc:.3f}  |  F1={f1:.3f}",
        fontsize=10, fontweight='bold'
    )
    ax.set_xlabel("Predicted Label", fontsize=9)
    ax.set_ylabel("True Label", fontsize=9)
    ax.tick_params(labelsize=9)

plt.tight_layout()
plt.savefig("outputs/figures/fig_confusion_matrices.png", dpi=150, bbox_inches='tight')
plt.close()
print("\nSaved: outputs/figures/fig_confusion_matrices.png")

# -----------------------------------------------------------------------
# 4. FIGURE 2 -- ROC CURVES (One-vs-Rest, per class)
# -----------------------------------------------------------------------
y_test_bin = label_binarize(y_test, classes=[0, 1, 2])

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle(
    "ROC Curves -- One-vs-Rest Multi-Class AUC\n"
    "Test Set | After SMOTE Balancing",
    fontsize=14, fontweight='bold'
)
axes_flat = axes.flatten()

cls_colours = ['#E74C3C', '#F39C12', '#27AE60']

for ax, name in zip(axes_flat, MODEL_NAMES):
    model = models[name]

    if hasattr(model, 'predict_proba'):
        y_score = model.predict_proba(X_test)
    else:
        from sklearn.calibration import CalibratedClassifierCV
        cal = CalibratedClassifierCV(model, cv=3)
        cal.fit(X_train_smote, y_train_smote)
        y_score = cal.predict_proba(X_test)

    auc_scores = []
    for i, cls_name in enumerate(CLASS_NAMES):
        fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_score[:, i])
        roc_auc = auc(fpr, tpr)
        auc_scores.append(roc_auc)
        ax.plot(fpr, tpr, color=cls_colours[i], linewidth=2,
                label=f"{cls_name} (AUC={roc_auc:.3f})")

    ax.plot([0, 1], [0, 1], 'k--', alpha=0.35, linewidth=1, label='Random')
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])
    ax.set_xlabel("False Positive Rate", fontsize=9)
    ax.set_ylabel("True Positive Rate", fontsize=9)
    ax.set_title(
        f"{name.replace('_',' ')}\nmacro-AUC = {np.mean(auc_scores):.3f}",
        fontsize=10, fontweight='bold'
    )
    ax.legend(fontsize=8, loc='lower right')
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(alpha=0.25, linestyle='--')

plt.tight_layout()
plt.savefig("outputs/figures/fig_roc_curves.png", dpi=150, bbox_inches='tight')
plt.close()
print("Saved: outputs/figures/fig_roc_curves.png")

# -----------------------------------------------------------------------
# 5. FIGURE 3 -- MODEL COMPARISON BAR CHART
# -----------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle(
    "Model Performance Comparison -- Test Set (After SMOTE)",
    fontsize=14, fontweight='bold'
)

x = np.arange(len(MODEL_NAMES))
w = 0.26

# --- Left: Overall metrics ---
metrics_left  = ["Accuracy", "F1 Weighted", "F1 Macro"]
metric_colours = ['#2E75B6', '#27AE60', '#E74C3C']

for i, (metric, col) in enumerate(zip(metrics_left, metric_colours)):
    vals = [
        results_df[results_df["Model"] == n.replace("_", " ")][metric].values[0]
        for n in MODEL_NAMES
    ]
    offset = (i - 1) * w
    bars = axes[0].bar(x + offset, vals, w, label=metric,
                       color=col, edgecolor='white', alpha=0.88)
    for bar, v in zip(bars, vals):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.003,
            f'{v:.3f}', ha='center', va='bottom',
            fontsize=7, fontweight='bold', rotation=90
        )

axes[0].set_xticks(x)
axes[0].set_xticklabels(MODEL_LABELS, fontsize=9)
axes[0].set_ylim(0, 1.12)
axes[0].set_ylabel("Score", fontsize=11)
axes[0].set_title("Overall Metrics", fontsize=11, fontweight='bold')
axes[0].legend(fontsize=10)
axes[0].spines[['top', 'right']].set_visible(False)
axes[0].grid(axis='y', alpha=0.3, linestyle='--')
axes[0].axhline(0.85, color='grey', linestyle=':', alpha=0.5, linewidth=1.5)
axes[0].text(len(MODEL_NAMES) - 0.4, 0.855, 'Target 85%',
             fontsize=8, color='grey', va='bottom')

# --- Right: Per-class F1 ---
per_class = ["F1 Dropout", "F1 Enrolled", "F1 Graduate"]
cls_cols  = ['#E74C3C', '#F39C12', '#27AE60']

for i, (metric, col) in enumerate(zip(per_class, cls_cols)):
    vals = [
        results_df[results_df["Model"] == n.replace("_", " ")][metric].values[0]
        for n in MODEL_NAMES
    ]
    offset = (i - 1) * w
    bars = axes[1].bar(x + offset, vals, w,
                       label=metric.replace("F1 ", ""),
                       color=col, edgecolor='white', alpha=0.88)
    for bar, v in zip(bars, vals):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.003,
            f'{v:.3f}', ha='center', va='bottom',
            fontsize=7, fontweight='bold', rotation=90
        )

axes[1].set_xticks(x)
axes[1].set_xticklabels(MODEL_LABELS, fontsize=9)
axes[1].set_ylim(0, 1.12)
axes[1].set_ylabel("F1 Score", fontsize=11)
axes[1].set_title("Per-Class F1 Score\n(Key metric for imbalance assessment)",
                  fontsize=11, fontweight='bold')
axes[1].legend(fontsize=10, title="Class")
axes[1].spines[['top', 'right']].set_visible(False)
axes[1].grid(axis='y', alpha=0.3, linestyle='--')

plt.tight_layout()
plt.savefig("outputs/figures/fig_metrics_comparison.png", dpi=150, bbox_inches='tight')
plt.close()
print("Saved: outputs/figures/fig_metrics_comparison.png")

# -----------------------------------------------------------------------
# 6. FIGURE 4 -- SMOTE IMPACT (best model: with vs without SMOTE)
# -----------------------------------------------------------------------
best_name = results_df.iloc[0]["Model"].replace(" ", "_")
print(f"\nSMOTE impact analysis using best model: {best_name}")

with open(f"outputs/models/{best_name}.pkl", "rb") as f:
    model_with = pickle.load(f)

model_without = copy.deepcopy(model_with)
model_without.fit(X_train_raw, y_train_raw)

y_pred_with    = model_with.predict(X_test)
y_pred_without = model_without.predict(X_test)

f1_with    = f1_score(y_test, y_pred_with,    average=None, zero_division=0)
f1_without = f1_score(y_test, y_pred_without, average=None, zero_division=0)
rec_with    = recall_score(y_test, y_pred_with,    average=None, zero_division=0)
rec_without = recall_score(y_test, y_pred_without, average=None, zero_division=0)

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle(
    f"SMOTE Impact Analysis -- {best_name.replace('_',' ')}\n"
    "Same model & hyperparameters; only training data differs",
    fontsize=13, fontweight='bold'
)

x = np.arange(3)
w = 0.35
cls_base = ['#E74C3C', '#F39C12', '#27AE60']
cls_fade = ['#F1948A', '#FAD7A0', '#A9DFBF']

# F1 comparison
axes[0].bar(x - w/2, f1_without, w, label='Without SMOTE',
            color=cls_fade, edgecolor='white', linewidth=1.2)
axes[0].bar(x + w/2, f1_with,    w, label='With SMOTE',
            color=cls_base, edgecolor='white', linewidth=1.2)
axes[0].set_xticks(x)
axes[0].set_xticklabels(CLASS_NAMES, fontsize=11)
axes[0].set_ylim(0, 1.12)
axes[0].set_ylabel("F1 Score", fontsize=11)
axes[0].set_title("Per-Class F1 Score", fontsize=11, fontweight='bold')
axes[0].legend(fontsize=10)
axes[0].spines[['top', 'right']].set_visible(False)
axes[0].grid(axis='y', alpha=0.3, linestyle='--')
for i, (v1, v2) in enumerate(zip(f1_without, f1_with)):
    axes[0].text(i - w/2, v1 + 0.01, f'{v1:.3f}',
                 ha='center', fontsize=9, fontweight='bold')
    axes[0].text(i + w/2, v2 + 0.01, f'{v2:.3f}',
                 ha='center', fontsize=9, fontweight='bold')

# Recall comparison
axes[1].bar(x - w/2, rec_without, w, label='Without SMOTE',
            color=cls_fade, edgecolor='white', linewidth=1.2)
axes[1].bar(x + w/2, rec_with,    w, label='With SMOTE',
            color=cls_base, edgecolor='white', linewidth=1.2)
axes[1].set_xticks(x)
axes[1].set_xticklabels(CLASS_NAMES, fontsize=11)
axes[1].set_ylim(0, 1.12)
axes[1].set_ylabel("Recall", fontsize=11)
axes[1].set_title("Per-Class Recall\n(Critical for minority class equity)",
                  fontsize=11, fontweight='bold')
axes[1].legend(fontsize=10)
axes[1].spines[['top', 'right']].set_visible(False)
axes[1].grid(axis='y', alpha=0.3, linestyle='--')
for i, (v1, v2) in enumerate(zip(rec_without, rec_with)):
    axes[1].text(i - w/2, v1 + 0.01, f'{v1:.3f}',
                 ha='center', fontsize=9, fontweight='bold')
    axes[1].text(i + w/2, v2 + 0.01, f'{v2:.3f}',
                 ha='center', fontsize=9, fontweight='bold')

# Annotate Enrolled improvement
enrolled_gain = rec_with[1] - rec_without[1]
if enrolled_gain > 0:
    axes[1].annotate(
        f"Enrolled recall\n+{enrolled_gain:.3f} with SMOTE",
        xy=(1 + w/2, rec_with[1]),
        xytext=(1.8, rec_with[1] - 0.12),
        arrowprops=dict(arrowstyle='->', color='#F39C12', lw=2),
        fontsize=10, color='#F39C12', fontweight='bold'
    )

plt.tight_layout()
plt.savefig("outputs/figures/fig_smote_impact.png", dpi=150, bbox_inches='tight')
plt.close()
print("Saved: outputs/figures/fig_smote_impact.png")

# -----------------------------------------------------------------------
# 7. SAVE FULL TEXT EVALUATION REPORT
# -----------------------------------------------------------------------
report_lines = [
    "SPPS EVALUATION REPORT",
    "Realinho et al. (2022) -- COM748 MSc Research Project",
    "=" * 60,
    f"Test set: {len(y_test)} samples | Original class distribution",
    f"Dropout={sum(y_test==0)} | Enrolled={sum(y_test==1)} | Graduate={sum(y_test==2)}",
    "",
    "RESULTS TABLE (sorted by F1 Weighted):",
    results_df.to_string(index=False),
    "",
    "=" * 60,
    "FULL CLASSIFICATION REPORTS:",
    "=" * 60,
]
for name, model in models.items():
    y_pred = model.predict(X_test)
    report_lines.append(f"\n{name.replace('_',' ')}:")
    report_lines.append(
        classification_report(y_test, y_pred,
                              target_names=CLASS_NAMES,
                              zero_division=0)
    )

report_lines += [
    "=" * 60,
    f"SMOTE IMPACT ({best_name.replace('_',' ')}):",
    f"  Enrolled F1  -- Without SMOTE: {f1_without[1]:.4f}  |  With SMOTE: {f1_with[1]:.4f}",
    f"  Enrolled Recall -- Without: {rec_without[1]:.4f}  |  With: {rec_with[1]:.4f}",
    f"  Improvement in Enrolled Recall: +{enrolled_gain:.4f}",
]

with open("outputs/evaluation_report.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(report_lines))

print("\nSaved: outputs/evaluation_report.txt")
print("\n[OK] File 3 complete -- run spps_shap.py next")
print(f"\n✓ Module runtime: {(time.time()-_start)/60:.1f} minutes")
