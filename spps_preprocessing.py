"""
FILE 1 OF 5: Data Preprocessing Pipeline

Outputs:
  - X_train_raw.npy, X_test_raw.npy     (before SMOTE, for reference)
  - y_train.npy, y_test.npy
  - X_train_processed.npy               (encoded + scaled, before SMOTE)
  - feature_names.npy                   (after one-hot encoding)
  - preprocessor.pkl                    (fitted ColumnTransformer -- reuse in later milestones)
  - label_encoder.pkl                   (fitted LabelEncoder)
  - preprocessing_report.txt            (summary for paper Methodology section)
"""

import os, pickle, warnings
import numpy as np
import pandas as pd
import time
_start = time.time()
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

warnings.filterwarnings('ignore')
os.makedirs("outputs", exist_ok=True)

# ----------------------------------------------------------------------
# 1. LOAD DATA
# ----------------------------------------------------------------------
print("=" * 65)
print("MILESTONE 2: PREPROCESSING PIPELINE")
print("=" * 65)

DATA_PATH = "data.csv"   # <-- update path if needed
df = pd.read_csv(DATA_PATH, sep=";")
df.columns = df.columns.str.strip()          # remove whitespace/tab artefacts

print(f"\n[1] Raw dataset loaded: {df.shape[0]} rows x {df.shape[1]} columns")
print(f"    Missing values: {df.isnull().sum().sum()}")

# ----------------------------------------------------------------------
# 2. FEATURE CLASSIFICATION
# ----------------------------------------------------------------------
TARGET_COL = "Target"

#  Categorical nominal -- will be one-hot encoded
CATEGORICAL_COLS = [
    "Marital status",
    "Application mode",
    "Course",
    "Previous qualification",
    "Nacionality",
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation",
]

#  Binary (already 0/1) -- pass through as-is
BINARY_COLS = [
    "Daytime/evening attendance",
    "Displaced",
    "Educational special needs",
    "Debtor",
    "Tuition fees up to date",
    "Gender",
    "Scholarship holder",
    "International",
]

#  Ordinal integer -- pass through as numeric
ORDINAL_COLS = [
    "Application order",
]

#  Continuous -- will be StandardScaled
CONTINUOUS_COLS = [
    "Previous qualification (grade)",
    "Admission grade",
    "Age at enrollment",
    "Curricular units 1st sem (credited)",
    "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (evaluations)",
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
    "Curricular units 1st sem (without evaluations)",
    "Curricular units 2nd sem (credited)",
    "Curricular units 2nd sem (enrolled)",
    "Curricular units 2nd sem (evaluations)",
    "Curricular units 2nd sem (approved)",
    "Curricular units 2nd sem (grade)",
    "Curricular units 2nd sem (without evaluations)",
    "Unemployment rate",
    "Inflation rate",
    "GDP",
]

NUMERIC_COLS = BINARY_COLS + ORDINAL_COLS + CONTINUOUS_COLS

print(f"\n[2] Feature classification:")
print(f"    Categorical (OHE): {len(CATEGORICAL_COLS)} features")
print(f"    Binary (passthrough): {len(BINARY_COLS)} features")
print(f"    Continuous (scaled): {len(CONTINUOUS_COLS)} features")
print(f"    Ordinal (passthrough): {len(ORDINAL_COLS)} features")

# ----------------------------------------------------------------------
# 3. ENCODE TARGET
# ----------------------------------------------------------------------
le = LabelEncoder()
# Fix class order: Dropout=0, Enrolled=1, Graduate=2
le.classes_ = np.array(['Dropout', 'Enrolled', 'Graduate'])

y = df[TARGET_COL].map({'Dropout': 0, 'Enrolled': 1, 'Graduate': 2}).values

print(f"\n[3] Target encoding:")
print(f"    Dropout  -> 0  (n={np.sum(y==0):,})")
print(f"    Enrolled -> 1  (n={np.sum(y==1):,})")
print(f"    Graduate -> 2  (n={np.sum(y==2):,})")

# Save label encoder
with open("outputs/label_encoder.pkl", "wb") as f:
    pickle.dump(le, f)

# ----------------------------------------------------------------------
# 4. STRATIFIED TRAIN / TEST SPLIT  (80 / 20)
# ----------------------------------------------------------------------
X = df.drop(columns=[TARGET_COL])

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y          # preserve class proportions
)

print(f"\n[4] Stratified 80/20 split:")
print(f"    Train: {X_train.shape[0]:,} samples | "
      f"Dropout={np.sum(y_train==0):,}, Enrolled={np.sum(y_train==1):,}, Graduate={np.sum(y_train==2):,}")
print(f"    Test:  {X_test.shape[0]:,} samples  | "
      f"Dropout={np.sum(y_test==0):,},  Enrolled={np.sum(y_test==1):,},  Graduate={np.sum(y_test==2):,}")

# Save raw splits (for reference)
np.save("outputs/X_train_raw.npy", X_train.values)
np.save("outputs/X_test_raw.npy",  X_test.values)
np.save("outputs/y_train.npy",     y_train)
np.save("outputs/y_test.npy",      y_test)
np.save("outputs/col_names_raw.npy", np.array(X.columns.tolist()))

# ----------------------------------------------------------------------
# 5. BUILD PREPROCESSING PIPELINE (ColumnTransformer)
# ----------------------------------------------------------------------
ohe = OneHotEncoder(
    handle_unknown='ignore',   # unseen categories -> zero vector (safe for test set)
    sparse_output=False,
    drop=None
)

scaler = StandardScaler()

preprocessor = ColumnTransformer(transformers=[
    ("ohe",    ohe,    CATEGORICAL_COLS),
    ("scaler", scaler, CONTINUOUS_COLS),
    ("pass",   "passthrough", BINARY_COLS + ORDINAL_COLS),
], remainder='drop')

# ----------------------------------------------------------------------
# 6. FIT ON TRAIN, TRANSFORM BOTH SETS
#    (CRITICAL: fit only on X_train -- no data leakage)
# ----------------------------------------------------------------------
X_train_proc = preprocessor.fit_transform(X_train)
X_test_proc  = preprocessor.transform(X_test)

# Recover feature names after OHE
ohe_feature_names = preprocessor.named_transformers_['ohe'] \
    .get_feature_names_out(CATEGORICAL_COLS)
all_feature_names = (
    list(ohe_feature_names) +
    CONTINUOUS_COLS +
    BINARY_COLS +
    ORDINAL_COLS
)

print(f"\n[5] Preprocessing applied (fit on train only):")
print(f"    Features before encoding: {X_train.shape[1]}")
print(f"    Features after OHE:       {X_train_proc.shape[1]}")
print(f"    OHE expanded {len(CATEGORICAL_COLS)} categorical columns -> {len(ohe_feature_names)} binary columns")

# Save processed arrays and artefacts
np.save("outputs/X_train_processed.npy", X_train_proc)
np.save("outputs/X_test_processed.npy",  X_test_proc)
np.save("outputs/feature_names.npy",     np.array(all_feature_names))

with open("outputs/preprocessor.pkl", "wb") as f:
    pickle.dump(preprocessor, f)

# ----------------------------------------------------------------------
# 7. PREPROCESSING REPORT
# ----------------------------------------------------------------------
report = f"""
SPPS PREPROCESSING REPORT
Realinho et al. (2022) -- 4,424 students x 37 features
Generated for COM748 MSc Research Project
{'='*60}

DATASET OVERVIEW
  Total instances     : 4,424
  Features (raw)      : 36 input + 1 target
  Missing values      : 0 (no imputation required)
  Target classes      : Dropout=0, Enrolled=1, Graduate=2

FEATURE ENGINEERING
  Categorical (OHE)   : {len(CATEGORICAL_COLS)} features -> {len(ohe_feature_names)} binary columns
    {chr(10).join("    - " + c for c in CATEGORICAL_COLS)}
  Continuous (scaled) : {len(CONTINUOUS_COLS)} features (StandardScaler: mean=0, std=1)
  Binary (passthrough): {len(BINARY_COLS)} features (already 0/1 encoded)
  Ordinal (passthrough): {len(ORDINAL_COLS)} features

  Total features post-processing: {X_train_proc.shape[1]}

TRAIN / TEST SPLIT
  Strategy  : Stratified 80/20 split (random_state=42)
  Train set : {X_train.shape[0]:,} samples
              Dropout={np.sum(y_train==0):,} ({np.sum(y_train==0)/len(y_train)*100:.1f}%)
              Enrolled={np.sum(y_train==1):,} ({np.sum(y_train==1)/len(y_train)*100:.1f}%)
              Graduate={np.sum(y_train==2):,} ({np.sum(y_train==2)/len(y_train)*100:.1f}%)
  Test set  : {X_test.shape[0]:,} samples (held out -- never seen during training)
              Dropout={np.sum(y_test==0):,} ({np.sum(y_test==0)/len(y_test)*100:.1f}%)
              Enrolled={np.sum(y_test==1):,} ({np.sum(y_test==1)/len(y_test)*100:.1f}%)
              Graduate={np.sum(y_test==2):,} ({np.sum(y_test==2)/len(y_test)*100:.1f}%)

DATA LEAKAGE PREVENTION
  Preprocessor (StandardScaler + OneHotEncoder) fitted on X_TRAIN only.
  X_test transformed using training-set statistics -- no test data influenced
  the fitted parameters. SMOTE (Milestone 3) applied to training set only.

SAVED ARTEFACTS
  outputs/X_train_processed.npy  -- processed training features (pre-SMOTE)
  outputs/X_test_processed.npy   -- processed test features
  outputs/y_train.npy            -- training labels
  outputs/y_test.npy             -- test labels
  outputs/feature_names.npy      -- column names after OHE
  outputs/preprocessor.pkl       -- fitted ColumnTransformer
  outputs/label_encoder.pkl      -- fitted LabelEncoder
"""

with open("outputs/preprocessing_report.txt", "w", encoding="utf-8") as f:
    f.write(report)

print(report)
print("[OK] Milestone 2 complete. All artefacts saved to outputs/")

# ==========================================================================
# MILESTONE 3: SMOTE -- CLASS IMBALANCE HANDLING
# Applied to training set ONLY (test set untouched -- no data leakage)
# ==========================================================================
print("\n" + "=" * 60)
print("MILESTONE 3: SMOTE -- CLASS IMBALANCE HANDLING")
print("=" * 60)

from imblearn.over_sampling import SMOTE
from collections import Counter

dist_before = Counter(y_train)
print(f"\nClass distribution BEFORE SMOTE (training set only):")
print(f"  Dropout  (0): {dist_before[0]:,}  ({dist_before[0]/len(y_train)*100:.1f}%)")
print(f"  Enrolled (1): {dist_before[1]:,}   ({dist_before[1]/len(y_train)*100:.1f}%)")
print(f"  Graduate (2): {dist_before[2]:,}  ({dist_before[2]/len(y_train)*100:.1f}%)")
print(f"  Imbalance ratio (Graduate:Enrolled) = {dist_before[2]/dist_before[1]:.2f}:1")

smote = SMOTE(
    sampling_strategy='auto',   # oversample all minority to match majority
    k_neighbors=5,              # standard default (Chawla et al. 2002)
    random_state=42             # reproducibility
)

X_train_smote, y_train_smote = smote.fit_resample(X_train_proc, y_train)

dist_after = Counter(y_train_smote)
print(f"\nClass distribution AFTER SMOTE:")
print(f"  Dropout  (0): {dist_before[0]:,} -> {dist_after[0]:,}  (+{dist_after[0]-dist_before[0]:,} synthetic)")
print(f"  Enrolled (1): {dist_before[1]:,}  -> {dist_after[1]:,}  (+{dist_after[1]-dist_before[1]:,} synthetic)")
print(f"  Graduate (2): {dist_before[2]:,} -> {dist_after[2]:,}  (+{dist_after[2]-dist_before[2]:,} synthetic)")
print(f"  Total: {len(y_train):,} -> {len(y_train_smote):,} samples")
print(f"  Imbalance ratio after SMOTE: 1.00:1 (perfectly balanced)")

# Save balanced arrays
np.save("outputs/X_train_smote.npy", X_train_smote)
np.save("outputs/y_train_smote.npy", y_train_smote)

print(f"\nSaved:")
print(f"  outputs/X_train_smote.npy  {X_train_smote.shape}")
print(f"  outputs/y_train_smote.npy  {y_train_smote.shape}")
print("\n[OK] Milestone 3 complete -- run spps_models.py next")
print(f"\n✓ Module runtime: {(time.time()-_start)/60:.1f} minutes")
