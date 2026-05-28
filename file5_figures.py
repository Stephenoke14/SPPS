"""
FILE 5 OF 5: Chart and Graph Generation

REQUIRES: Run all 4 previous files first (preprocessing, models, evaluation, shap)

HOW TO RUN:
  python spps_figures.py
"""

import os, pickle, warnings, copy
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import shap
import time
_start = time.time()
from collections import Counter
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, roc_curve, auc, classification_report
)
from sklearn.preprocessing import label_binarize

warnings.filterwarnings('ignore')

os.makedirs("outputs/paper_figures",   exist_ok=True)
os.makedirs("outputs/support_figures", exist_ok=True)

print("=" * 60)
print("FILE 5: CHART AND GRAPH GENERATION")
print("=" * 60)

# -----------------------------------------------------------------------
# LOAD ALL DATA AND MODELS
# -----------------------------------------------------------------------
df            = pd.read_csv("data.csv", sep=";")
df.columns    = df.columns.str.strip()

X_test        = np.load("outputs/X_test_processed.npy")
y_test        = np.load("outputs/y_test.npy")
X_train_smote = np.load("outputs/X_train_smote.npy")
y_train_smote = np.load("outputs/y_train_smote.npy")
X_train_raw   = np.load("outputs/X_train_processed.npy")
y_train_raw   = np.load("outputs/y_train.npy")
feature_names = np.load("outputs/feature_names.npy", allow_pickle=True).tolist()

MODEL_NAMES  = ["Logistic_Regression","Decision_Tree","Naive_Bayes",
                "KNN","SVM","Random_Forest"]
MODEL_LABELS = ["Logistic\nRegression","Decision\nTree","Naive\nBayes",
                "KNN","SVM","Random\nForest"]
CLASS_NAMES  = ["Dropout","Enrolled","Graduate"]
CLS_COLS     = ["#E74C3C","#F39C12","#27AE60"]
CLS_FADE     = ["#F1948A","#FAD7A0","#A9DFBF"]

models = {}
for name in MODEL_NAMES:
    with open(f"outputs/models/{name}.pkl","rb") as f:
        models[name] = pickle.load(f)

print(f"Loaded {len(models)} models | Test set: {X_test.shape}")

# -----------------------------------------------------------------------
# STYLE SETTINGS -- clean, IEEE-friendly
# -----------------------------------------------------------------------
plt.rcParams.update({
    "font.family":     "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid":       True,
    "grid.alpha":      0.3,
    "grid.linestyle":  "--",
    "figure.dpi":      120,
})

def save(fig, path, name):
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {name}")

# 
#   PAPER FIGURES
# 
print("\n--- PAPER FIGURES ---")

# -----------------------------------------------------------------------
# P1: Class Distribution
# -----------------------------------------------------------------------
counts = df["Target"].value_counts()[CLASS_NAMES]
pcts   = counts / counts.sum() * 100

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Fig. 1: Dataset Class Distribution (Realinho et al., 2022)\n"
             "n=4,424 students | Higher Education Institution, Portugal",
             fontsize=12, fontweight="bold")

wedges, texts, autotexts = axes[0].pie(
    counts, labels=CLASS_NAMES, colors=CLS_COLS,
    explode=[0.04, 0.08, 0.04],
    autopct="%1.1f%%", startangle=140,
    wedgeprops={"edgecolor":"white","linewidth":2},
    textprops={"fontsize":11}
)
for at in autotexts: at.set_fontweight("bold")
axes[0].set_title("Proportional Distribution", fontsize=11, fontweight="bold")

bars = axes[1].bar(CLASS_NAMES, counts, color=CLS_COLS,
                   edgecolor="white", linewidth=1.5, width=0.55)
for bar, count, pct in zip(bars, counts, pcts):
    axes[1].text(bar.get_x()+bar.get_width()/2, bar.get_height()+30,
                 f"{count:,}\n({pct:.1f}%)",
                 ha="center", va="bottom", fontsize=11, fontweight="bold")
axes[1].set_xlabel("Student Outcome Class", fontsize=11)
axes[1].set_ylabel("Number of Students",    fontsize=11)
axes[1].set_title("Absolute Counts", fontsize=11, fontweight="bold")
axes[1].set_ylim(0, 2700)

ratio = counts["Graduate"] / counts["Enrolled"]
axes[1].annotate(
    f"Imbalance\nGraduate:Enrolled\n= {ratio:.1f}:1",
    xy=(1, 794), xytext=(1.6, 1500),
    arrowprops=dict(arrowstyle="->", color="#E74C3C", lw=1.5),
    fontsize=9, color="#E74C3C", fontweight="bold"
)
plt.tight_layout()
save(fig, "outputs/paper_figures/fig_p1_class_distribution.png",
     "fig_p1_class_distribution.png")

# -----------------------------------------------------------------------
# P2: SMOTE Before vs After
# -----------------------------------------------------------------------
before = [1137, 635, 1767]
after  = [1767, 1767, 1767]

fig, axes = plt.subplots(1, 3, figsize=(14, 5))
fig.suptitle("Fig. 2: SMOTE Class Balancing\n"
             "Applied to Training Set ONLY (n=3,539) -- Test Set Untouched",
             fontsize=12, fontweight="bold")

x = np.arange(3); w = 0.35
b1 = axes[0].bar(x-w/2, before, w, color=CLS_COLS, alpha=0.6,
                 edgecolor="white", hatch="//", label="Before SMOTE")
b2 = axes[0].bar(x+w/2, after,  w, color=CLS_COLS, alpha=1.0,
                 edgecolor="white", label="After SMOTE")
axes[0].set_xticks(x); axes[0].set_xticklabels(CLASS_NAMES, fontsize=10)
axes[0].set_ylabel("Sample Count"); axes[0].set_title("Absolute Counts", fontweight="bold")
axes[0].legend(fontsize=9)
for bar, v in zip(list(b1)+list(b2), before+after):
    axes[0].text(bar.get_x()+bar.get_width()/2, bar.get_height()+15,
                 f"{v:,}", ha="center", fontsize=8, fontweight="bold")

axes[1].pie(before, labels=CLASS_NAMES, colors=CLS_COLS,
            autopct="%1.1f%%", startangle=140,
            wedgeprops={"edgecolor":"white","linewidth":2},
            textprops={"fontsize":10})
axes[1].set_title("Before SMOTE\n(Imbalanced)", fontweight="bold")

axes[2].pie(after, labels=CLASS_NAMES, colors=CLS_COLS,
            autopct="%1.1f%%", startangle=140,
            wedgeprops={"edgecolor":"white","linewidth":2},
            textprops={"fontsize":10})
axes[2].set_title("After SMOTE\n(Balanced 33.3% each)", fontweight="bold")

plt.tight_layout()
save(fig, "outputs/paper_figures/fig_p2_smote_balance.png",
     "fig_p2_smote_balance.png")

# -----------------------------------------------------------------------
# P3: Model Comparison (main results figure)
# -----------------------------------------------------------------------
metrics = {n.replace("_"," "): {
    "Accuracy":    accuracy_score(y_test, m.predict(X_test)),
    "F1 Weighted": f1_score(y_test, m.predict(X_test), average="weighted", zero_division=0),
    "F1 Macro":    f1_score(y_test, m.predict(X_test), average="macro",    zero_division=0),
    "F1 Dropout":  f1_score(y_test, m.predict(X_test), average=None, zero_division=0)[0],
    "F1 Enrolled": f1_score(y_test, m.predict(X_test), average=None, zero_division=0)[1],
    "F1 Graduate": f1_score(y_test, m.predict(X_test), average=None, zero_division=0)[2],
} for n, m in models.items()}

fig, axes = plt.subplots(1, 2, figsize=(15, 6))
fig.suptitle("Fig. 3: Model Performance Comparison -- Test Set (n=885)\n"
             "After SMOTE Balancing | 5-Fold Stratified Cross-Validation Tuning",
             fontsize=12, fontweight="bold")

x = np.arange(6); w = 0.26
met_cols = ["#2E75B6","#27AE60","#E74C3C"]

for i, (met, col) in enumerate(zip(["Accuracy","F1 Weighted","F1 Macro"], met_cols)):
    vals = [metrics[n.replace("_"," ")][met] for n in MODEL_NAMES]
    bars = axes[0].bar(x+(i-1)*w, vals, w, label=met, color=col,
                       edgecolor="white", alpha=0.88)
    for bar, v in zip(bars, vals):
        axes[0].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.003,
                     f"{v:.3f}", ha="center", va="bottom",
                     fontsize=7, fontweight="bold", rotation=90)

axes[0].set_xticks(x); axes[0].set_xticklabels(MODEL_LABELS, fontsize=9)
axes[0].set_ylim(0, 1.12); axes[0].set_ylabel("Score", fontsize=11)
axes[0].set_title("Overall Metrics", fontsize=11, fontweight="bold")
axes[0].legend(fontsize=9)
axes[0].axhline(0.75, color="grey", linestyle=":", alpha=0.5, linewidth=1.5)
axes[0].text(5.5, 0.755, "0.75", fontsize=8, color="grey")

for i, (met, col) in enumerate(zip(["F1 Dropout","F1 Enrolled","F1 Graduate"], CLS_COLS)):
    vals = [metrics[n.replace("_"," ")][met] for n in MODEL_NAMES]
    bars = axes[1].bar(x+(i-1)*w, vals, w,
                       label=met.replace("F1 ",""), color=col,
                       edgecolor="white", alpha=0.88)
    for bar, v in zip(bars, vals):
        axes[1].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.003,
                     f"{v:.3f}", ha="center", va="bottom",
                     fontsize=7, fontweight="bold", rotation=90)

axes[1].set_xticks(x); axes[1].set_xticklabels(MODEL_LABELS, fontsize=9)
axes[1].set_ylim(0, 1.12); axes[1].set_ylabel("F1 Score", fontsize=11)
axes[1].set_title("Per-Class F1 Score", fontsize=11, fontweight="bold")
axes[1].legend(fontsize=9, title="Class")

plt.tight_layout()
save(fig, "outputs/paper_figures/fig_p3_model_comparison.png",
     "fig_p3_model_comparison.png")

# -----------------------------------------------------------------------
# P4: Best Model Confusion Matrix (SVM)
# -----------------------------------------------------------------------
y_pred_svm = models["SVM"].predict(X_test)
cm     = confusion_matrix(y_test, y_pred_svm)
cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True)

fig, ax = plt.subplots(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt="d", ax=ax, cmap="Blues", cbar=True,
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
            linewidths=1, linecolor="white", annot_kws={"size":14,"weight":"bold"})
for i in range(3):
    for j in range(3):
        ax.text(j+0.5, i+0.78, f"({cm_pct[i,j]:.0%})",
                ha="center", va="center", fontsize=10,
                color="white" if cm_pct[i,j]>0.55 else "dimgray")

acc = accuracy_score(y_test, y_pred_svm)
f1  = f1_score(y_test, y_pred_svm, average="weighted")
ax.set_title(f"Fig. 4: Confusion Matrix -- SVM (Best Model)\n"
             f"Accuracy = {acc:.4f}  |  F1 Weighted = {f1:.4f}",
             fontsize=12, fontweight="bold", pad=15)
ax.set_xlabel("Predicted Label", fontsize=12, labelpad=8)
ax.set_ylabel("True Label",      fontsize=12, labelpad=8)
ax.tick_params(labelsize=11)
plt.tight_layout()
save(fig, "outputs/paper_figures/fig_p4_best_confusion_matrix.png",
     "fig_p4_best_confusion_matrix.png")

# -----------------------------------------------------------------------
# P5: ROC Curves -- Best Two Models (SVM + Random Forest)
# -----------------------------------------------------------------------
y_test_bin = label_binarize(y_test, classes=[0,1,2])
fig, axes  = plt.subplots(1, 2, figsize=(13, 6))
fig.suptitle("Fig. 5: ROC Curves -- One-vs-Rest Multi-Class AUC\n"
             "Top Two Models: SVM and Random Forest",
             fontsize=12, fontweight="bold")

for ax, name in zip(axes, ["SVM","Random_Forest"]):
    model   = models[name]
    y_score = model.predict_proba(X_test)
    auc_scores = []
    for i, cls_name in enumerate(CLASS_NAMES):
        fpr, tpr, _ = roc_curve(y_test_bin[:,i], y_score[:,i])
        ra = auc(fpr, tpr)
        auc_scores.append(ra)
        ax.plot(fpr, tpr, color=CLS_COLS[i], linewidth=2.5,
                label=f"{cls_name} (AUC={ra:.3f})")
    ax.plot([0,1],[0,1],"k--", alpha=0.35, linewidth=1)
    ax.fill_between([0,1],[0,1], alpha=0.03, color="grey")
    ax.set_xlim([0,1]); ax.set_ylim([0,1.02])
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate",  fontsize=11)
    ax.set_title(f"{name.replace('_',' ')}\nmacro-AUC = {np.mean(auc_scores):.3f}",
                 fontsize=11, fontweight="bold")
    ax.legend(fontsize=10, loc="lower right")

plt.tight_layout()
save(fig, "outputs/paper_figures/fig_p5_roc_best_two.png",
     "fig_p5_roc_best_two.png")

# -----------------------------------------------------------------------
# P6: SHAP Bar Chart (Global Feature Importance)
# -----------------------------------------------------------------------
print("  Computing SHAP values for paper figure (this takes ~1 min)...")
rf = models["Random_Forest"]
N  = min(300, len(X_test))
rng = np.random.default_rng(42)
idx = rng.choice(len(X_test), N, replace=False)
X_shap = X_test[idx]

explainer   = shap.TreeExplainer(rf)
sv_raw      = explainer.shap_values(X_shap)
if isinstance(sv_raw, np.ndarray) and sv_raw.ndim == 3:
    sv = [sv_raw[:,:,i] for i in range(sv_raw.shape[2])]
else:
    sv = sv_raw

mean_abs = np.mean([np.abs(s).mean(axis=0) for s in sv], axis=0)
imp_df   = pd.DataFrame({
    "Feature":  feature_names,
    "Overall":  mean_abs,
    "Dropout":  np.abs(sv[0]).mean(axis=0),
    "Enrolled": np.abs(sv[1]).mean(axis=0),
    "Graduate": np.abs(sv[2]).mean(axis=0),
}).sort_values("Overall", ascending=False).head(15).iloc[::-1]

fig, ax = plt.subplots(figsize=(11, 7))
y_pos = np.arange(len(imp_df)); w = 0.26

for i, (cls_name, col) in enumerate(zip(CLASS_NAMES, CLS_COLS)):
    ax.barh(y_pos+(i-1)*w, imp_df[cls_name], w,
            label=cls_name, color=col, edgecolor="white", alpha=0.9)

ax.set_yticks(y_pos)
ax.set_yticklabels([f[:50] for f in imp_df["Feature"]], fontsize=9)
ax.set_xlabel("Mean |SHAP Value| (average impact on model output)", fontsize=11)
ax.set_title("Fig. 6: Global Feature Importance -- Mean |SHAP| by Class\n"
             "Random Forest | Top 15 Features",
             fontsize=12, fontweight="bold")
ax.legend(fontsize=11, title="Student Outcome")
plt.tight_layout()
save(fig, "outputs/paper_figures/fig_p6_shap_bar.png",
     "fig_p6_shap_bar.png")

# 
#   SUPPORTING DOCUMENT FIGURES
# 
print("\n--- SUPPORTING DOCUMENT FIGURES ---")

# -----------------------------------------------------------------------
# S1: All 6 Confusion Matrices
# -----------------------------------------------------------------------
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle("Fig. S1: Confusion Matrices -- All Six Classifiers\n"
             "Test Set (n=885) | After SMOTE | Numbers = count, (%) = row proportion",
             fontsize=13, fontweight="bold")

for ax, name in zip(axes.flatten(), MODEL_NAMES):
    y_pred = models[name].predict(X_test)
    cm     = confusion_matrix(y_test, y_pred)
    cm_pct = cm.astype(float)/cm.sum(axis=1,keepdims=True)
    sns.heatmap(cm, annot=True, fmt="d", ax=ax, cmap="Blues", cbar=False,
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                linewidths=0.5, linecolor="white")
    for i in range(3):
        for j in range(3):
            ax.text(j+0.5, i+0.78, f"({cm_pct[i,j]:.0%})",
                    ha="center", va="center", fontsize=8,
                    color="white" if cm_pct[i,j]>0.55 else "dimgray")
    f1  = f1_score(y_test, y_pred, average="weighted")
    acc = accuracy_score(y_test, y_pred)
    ax.set_title(f"{name.replace('_',' ')}\nAcc={acc:.3f} | F1={f1:.3f}",
                 fontsize=10, fontweight="bold")
    ax.set_xlabel("Predicted", fontsize=9)
    ax.set_ylabel("Actual",    fontsize=9)

plt.tight_layout()
save(fig, "outputs/support_figures/fig_s1_all_confusion_matrices.png",
     "fig_s1_all_confusion_matrices.png")

# -----------------------------------------------------------------------
# S2: All 6 ROC Curves
# -----------------------------------------------------------------------
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle("Fig. S2: ROC Curves -- All Six Classifiers\n"
             "One-vs-Rest | Per-class AUC shown in legend",
             fontsize=13, fontweight="bold")

for ax, name in zip(axes.flatten(), MODEL_NAMES):
    model   = models[name]
    y_score = model.predict_proba(X_test)
    auc_all = []
    for i, cls_name in enumerate(CLASS_NAMES):
        fpr, tpr, _ = roc_curve(y_test_bin[:,i], y_score[:,i])
        ra = auc(fpr, tpr); auc_all.append(ra)
        ax.plot(fpr, tpr, color=CLS_COLS[i], linewidth=2,
                label=f"{cls_name} ({ra:.3f})")
    ax.plot([0,1],[0,1],"k--", alpha=0.3, linewidth=1)
    ax.set_xlim([0,1]); ax.set_ylim([0,1.02])
    ax.set_xlabel("FPR", fontsize=9); ax.set_ylabel("TPR", fontsize=9)
    ax.set_title(f"{name.replace('_',' ')}\nmacro-AUC={np.mean(auc_all):.3f}",
                 fontsize=10, fontweight="bold")
    ax.legend(fontsize=7, loc="lower right")

plt.tight_layout()
save(fig, "outputs/support_figures/fig_s2_all_roc_curves.png",
     "fig_s2_all_roc_curves.png")

# -----------------------------------------------------------------------
# S3: SMOTE Impact (best model: with vs without)
# -----------------------------------------------------------------------
best_name = "SVM"
model_with    = models[best_name]
model_without = copy.deepcopy(model_with)
model_without.fit(X_train_raw, y_train_raw)

f1_with    = f1_score(y_test, model_with.predict(X_test),    average=None, zero_division=0)
f1_without = f1_score(y_test, model_without.predict(X_test), average=None, zero_division=0)
rec_with    = recall_score(y_test, model_with.predict(X_test),    average=None, zero_division=0)
rec_without = recall_score(y_test, model_without.predict(X_test), average=None, zero_division=0)

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("Fig. S3: SMOTE Impact Analysis -- SVM\n"
             "Same hyperparameters; only training data differs",
             fontsize=13, fontweight="bold")

x = np.arange(3); w = 0.35
for vals_no, vals_sm, ax, ylabel, title in [
    (f1_without,  f1_with,  axes[0], "F1 Score",  "Per-Class F1 Score"),
    (rec_without, rec_with, axes[1], "Recall",    "Per-Class Recall"),
]:
    ax.bar(x-w/2, vals_no, w, label="Without SMOTE",
           color=CLS_FADE, edgecolor="white")
    ax.bar(x+w/2, vals_sm, w, label="With SMOTE",
           color=CLS_COLS, edgecolor="white")
    ax.set_xticks(x); ax.set_xticklabels(CLASS_NAMES, fontsize=11)
    ax.set_ylim(0,1.12); ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.legend(fontsize=10)
    for i,(v1,v2) in enumerate(zip(vals_no,vals_sm)):
        ax.text(i-w/2, v1+0.01, f"{v1:.3f}", ha="center", fontsize=9, fontweight="bold")
        ax.text(i+w/2, v2+0.01, f"{v2:.3f}", ha="center", fontsize=9, fontweight="bold")

plt.tight_layout()
save(fig, "outputs/support_figures/fig_s3_smote_impact.png",
     "fig_s3_smote_impact.png")

# -----------------------------------------------------------------------
# S4: Feature Correlation Heatmap (key continuous features)
# -----------------------------------------------------------------------
key_cols = [
    "Curricular units 1st sem (approved)", "Curricular units 1st sem (grade)",
    "Curricular units 2nd sem (approved)", "Curricular units 2nd sem (grade)",
    "Curricular units 1st sem (enrolled)", "Curricular units 2nd sem (enrolled)",
    "Age at enrollment", "Admission grade", "Previous qualification (grade)",
    "Unemployment rate", "Inflation rate", "GDP",
    "Scholarship holder", "Tuition fees up to date", "Debtor", "Gender",
]
corr = df[key_cols].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))

fig, ax = plt.subplots(figsize=(13, 11))
sns.heatmap(corr, mask=mask, ax=ax, cmap="RdYlGn", center=0,
            vmin=-1, vmax=1, annot=True, fmt=".2f",
            annot_kws={"size":8}, linewidths=0.5, square=True,
            cbar_kws={"shrink":0.8})
ax.set_title("Fig. S4: Feature Inter-Correlation Matrix\n"
             "(Key continuous and binary features)",
             fontsize=12, fontweight="bold", pad=15)
ax.tick_params(axis="x", rotation=45, labelsize=8)
ax.tick_params(axis="y", rotation=0,  labelsize=8)
plt.tight_layout()
save(fig, "outputs/support_figures/fig_s4_feature_correlation.png",
     "fig_s4_feature_correlation.png")

# -----------------------------------------------------------------------
# S5: Age Distribution by Class
# -----------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Fig. S5: Age at Enrolment by Student Outcome",
             fontsize=12, fontweight="bold")

for cls_name, col in zip(CLASS_NAMES, CLS_COLS):
    df[df["Target"]==cls_name]["Age at enrollment"].plot.kde(
        ax=axes[0], color=col, linewidth=2.5, label=cls_name)
axes[0].set_xlabel("Age at Enrolment", fontsize=11)
axes[0].set_ylabel("Density",          fontsize=11)
axes[0].set_title("Density Distribution", fontsize=11, fontweight="bold")
axes[0].legend(fontsize=10); axes[0].set_xlim(15, 65)

data_age = [df[df["Target"]==c]["Age at enrollment"].values for c in CLASS_NAMES]
bp = axes[1].boxplot(data_age, patch_artist=True, labels=CLASS_NAMES,
                     medianprops=dict(color="white", linewidth=2.5))
for patch, col in zip(bp["boxes"], CLS_COLS):
    patch.set_facecolor(col); patch.set_alpha(0.85)
for i, cls_name in enumerate(CLASS_NAMES, 1):
    m = df[df["Target"]==cls_name]["Age at enrollment"].mean()
    axes[1].text(i, m+0.8, f"mean={m:.1f}",
                 ha="center", fontsize=9, fontweight="bold")
axes[1].set_ylabel("Age", fontsize=11)
axes[1].set_title("Boxplot by Class", fontsize=11, fontweight="bold")
plt.tight_layout()
save(fig, "outputs/support_figures/fig_s5_age_distribution.png",
     "fig_s5_age_distribution.png")

# -----------------------------------------------------------------------
# S6: Academic Performance Boxplots (4 key features)
# -----------------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Fig. S6: First-Year Academic Performance by Student Outcome\n"
             "(Strongest predictors identified by SHAP analysis)",
             fontsize=12, fontweight="bold")

perf_feats = [
    ("Curricular units 1st sem (approved)", "Sem 1 Units Approved", axes[0,0]),
    ("Curricular units 1st sem (grade)",    "Sem 1 Average Grade",  axes[0,1]),
    ("Curricular units 2nd sem (approved)", "Sem 2 Units Approved", axes[1,0]),
    ("Curricular units 2nd sem (grade)",    "Sem 2 Average Grade",  axes[1,1]),
]
for feat, title, ax in perf_feats:
    data = [df[df["Target"]==c][feat].values for c in CLASS_NAMES]
    bp   = ax.boxplot(data, patch_artist=True, labels=CLASS_NAMES,
                      medianprops=dict(color="white",linewidth=2.5),
                      flierprops=dict(marker="o",markerfacecolor="grey",
                                      markersize=3,alpha=0.4))
    for patch, col in zip(bp["boxes"], CLS_COLS):
        patch.set_facecolor(col); patch.set_alpha(0.85)
    for i, cls_name in enumerate(CLASS_NAMES, 1):
        m = df[df["Target"]==cls_name][feat].mean()
        ax.scatter(i, m, color="white", zorder=5, s=60,
                   edgecolors=CLS_COLS[i-1], linewidth=2)
        ax.text(i, m+0.2, f"mu={m:.1f}",
                ha="center", fontsize=8, fontweight="bold")
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_ylabel("Value", fontsize=10)
plt.tight_layout()
save(fig, "outputs/support_figures/fig_s6_academic_performance.png",
     "fig_s6_academic_performance.png")

# -----------------------------------------------------------------------
# S7: Socioeconomic Features (Tuition, Scholarship, Debtor)
# -----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15, 5.5))
fig.suptitle("Fig. S7: Socioeconomic Features by Student Outcome\n"
             "(Tuition fees r=0.41 | Scholarship r=0.30 | Debtor r=-0.24)",
             fontsize=12, fontweight="bold")

socio = [
    ("Tuition fees up to date", ["Fees Overdue","Fees Current"], axes[0]),
    ("Scholarship holder",      ["No Scholarship","Scholarship"],  axes[1]),
    ("Debtor",                  ["Not Debtor","Is Debtor"],        axes[2]),
]
for col_name, xlabels, ax in socio:
    ct  = pd.crosstab(df[col_name], df["Target"])[CLASS_NAMES]
    pct = ct.div(ct.sum(axis=1), axis=0)*100
    pct.index = xlabels
    bottom = np.zeros(len(pct))
    for cls_name, col in zip(CLASS_NAMES, CLS_COLS):
        bars = ax.bar(pct.index, pct[cls_name], bottom=bottom,
                      color=col, label=cls_name, edgecolor="white")
        for i,(v,b) in enumerate(zip(pct[cls_name], bottom)):
            if v > 6:
                ax.text(i, b+v/2, f"{v:.0f}%",
                        ha="center", va="center",
                        fontsize=10, color="white", fontweight="bold")
        bottom += pct[cls_name].values
    ax.set_ylim(0,105)
    ax.set_ylabel("Proportion (%)", fontsize=10)
    ax.set_title(col_name, fontsize=11, fontweight="bold")
    ax.legend(fontsize=9, loc="lower right")
    for i,lbl in enumerate(xlabels):
        n_val = ct.iloc[i].sum()
        ax.text(i, 102, f"n={n_val:,}", ha="center", fontsize=8)

plt.tight_layout()
save(fig, "outputs/support_figures/fig_s7_socioeconomic.png",
     "fig_s7_socioeconomic.png")

# -----------------------------------------------------------------------
# S8 & S9: SHAP Beeswarm (Dropout and Graduate)
# -----------------------------------------------------------------------
top15_feats = pd.DataFrame({"Feature":feature_names,"SHAP":mean_abs})\
              .sort_values("SHAP",ascending=False)["Feature"].head(15).tolist()
top15_idx   = [feature_names.index(f) for f in top15_feats]

for cls_i, cls_name, fname in [(0,"Dropout","fig_s8_shap_beeswarm_dropout.png"),
                                (2,"Graduate","fig_s9_shap_beeswarm_graduate.png")]:
    fig, ax = plt.subplots(figsize=(10, 8))
    shap.summary_plot(sv[cls_i][:,top15_idx], X_shap[:,top15_idx],
                      feature_names=[f[:45] for f in top15_feats],
                      plot_type="dot", max_display=15,
                      show=False, color_bar=True)
    plt.title(f"Fig. S{8 if cls_i==0 else 9}: SHAP Beeswarm -- {cls_name} Class\n"
              "Each dot = one student | Colour = feature value (red=high, blue=low)\n"
              "x-axis = SHAP value (positive = pushes toward this class)",
              fontsize=10, fontweight="bold")
    plt.tight_layout()
    save(fig, f"outputs/support_figures/{fname}", fname)

# -----------------------------------------------------------------------
# S10: SHAP Waterfall (local explanation -- one Dropout student)
# -----------------------------------------------------------------------
y_shap      = y_test[idx]
dropout_mask= (y_shap==0) & (rf.predict(X_shap)==0)
if dropout_mask.sum()==0: dropout_mask=(y_shap==0)
s_i         = np.where(dropout_mask)[0][0]

explanation = shap.Explanation(
    values       = sv[0][s_i],
    base_values  = explainer.expected_value[0],
    data         = X_shap[s_i],
    feature_names= feature_names
)
fig, ax = plt.subplots(figsize=(10, 8))
shap.waterfall_plot(explanation, max_display=15, show=False)
plt.title("Fig. S10: SHAP Waterfall -- Local Explanation for Predicted Dropout Student\n"
          "How each feature moved the prediction from baseline E[f(x)] to final f(x)",
          fontsize=10, fontweight="bold")
plt.tight_layout()
save(fig, "outputs/support_figures/fig_s10_shap_waterfall.png",
     "fig_s10_shap_waterfall.png")

# -----------------------------------------------------------------------
# S11: SHAP Dependence Plots (top 4 features, Graduate class)
# -----------------------------------------------------------------------
top4_feats = pd.DataFrame({"Feature":feature_names,"SHAP":mean_abs})\
             .sort_values("SHAP",ascending=False)["Feature"].head(4).tolist()
top4_idx   = [feature_names.index(f) for f in top4_feats]

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Fig. S11: SHAP Dependence Plots -- Top 4 Features (Graduate Class)\n"
             "x-axis: feature value | y-axis: SHAP contribution | colour: interaction feature",
             fontsize=12, fontweight="bold")
for ax, feat, fi in zip(axes.flatten(), top4_feats, top4_idx):
    shap.dependence_plot(fi, sv[2], X_shap,
                         feature_names=feature_names,
                         ax=ax, show=False, alpha=0.6, dot_size=20)
    ax.set_title(feat[:50], fontsize=9, fontweight="bold")
plt.tight_layout()
save(fig, "outputs/support_figures/fig_s11_shap_dependence.png",
     "fig_s11_shap_dependence.png")

# -----------------------------------------------------------------------
# S12: Metrics Heatmap (all models, all metrics at a glance)
# -----------------------------------------------------------------------
heat_data = []
for name in MODEL_NAMES:
    y_pred  = models[name].predict(X_test)
    f1_per  = f1_score(y_test,y_pred,average=None,zero_division=0)
    heat_data.append([
        accuracy_score(y_test,y_pred),
        f1_score(y_test,y_pred,average="weighted",zero_division=0),
        f1_score(y_test,y_pred,average="macro",   zero_division=0),
        precision_score(y_test,y_pred,average="weighted",zero_division=0),
        recall_score(y_test,y_pred,average="weighted",zero_division=0),
        f1_per[0], f1_per[1], f1_per[2],
    ])

heat_df = pd.DataFrame(heat_data,
    index=[n.replace("_"," ") for n in MODEL_NAMES],
    columns=["Accuracy","F1-W","F1-Macro","Precision-W","Recall-W",
             "F1-Dropout","F1-Enrolled","F1-Graduate"]
)

fig, ax = plt.subplots(figsize=(13, 5))
sns.heatmap(heat_df, annot=True, fmt=".3f", cmap="RdYlGn",
            vmin=0.1, vmax=1.0, ax=ax,
            linewidths=0.5, cbar_kws={"shrink":0.8},
            annot_kws={"size":10,"weight":"bold"})
ax.set_title("Fig. S12: Complete Metrics Heatmap -- All Models, All Metrics\n"
             "Green = better performance | Red = weaker performance",
             fontsize=12, fontweight="bold", pad=15)
ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha="right", fontsize=10)
ax.set_yticklabels(ax.get_yticklabels(), rotation=0,  fontsize=10)
plt.tight_layout()
save(fig, "outputs/support_figures/fig_s12_metrics_heatmap.png",
     "fig_s12_metrics_heatmap.png")

# -----------------------------------------------------------------------
# SUMMARY
# -----------------------------------------------------------------------
print("\n" + "="*60)
print("ALL FIGURES GENERATED SUCCESSFULLY")
print("="*60)
print("\nPAPER FIGURES (outputs/paper_figures/) -- 6 figures:")
for i,n in enumerate(["fig_p1_class_distribution.png",
                       "fig_p2_smote_balance.png",
                       "fig_p3_model_comparison.png",
                       "fig_p4_best_confusion_matrix.png",
                       "fig_p5_roc_best_two.png",
                       "fig_p6_shap_bar.png"], 1):
    print(f"  P{i}. {n}")

print("\nSUPPORTING FIGURES (outputs/support_figures/) -- 12 figures:")
for i,n in enumerate(["fig_s1_all_confusion_matrices.png",
                       "fig_s2_all_roc_curves.png",
                       "fig_s3_smote_impact.png",
                       "fig_s4_feature_correlation.png",
                       "fig_s5_age_distribution.png",
                       "fig_s6_academic_performance.png",
                       "fig_s7_socioeconomic.png",
                       "fig_s8_shap_beeswarm_dropout.png",
                       "fig_s9_shap_beeswarm_graduate.png",
                       "fig_s10_shap_waterfall.png",
                       "fig_s11_shap_dependence.png",
                       "fig_s12_metrics_heatmap.png"], 1):
    print(f"  S{i}. {n}")

print("\n[OK] File 5 complete.")
print(f"\n✓ Module runtime: {(time.time()-_start)/60:.1f} minutes")
