"""
╔══════════════════════════════════════════════════════════╗
║        STUDENT PERFORMANCE PREDICTOR                     ║
║        ML Pipeline | Python + Scikit-learn               ║
╚══════════════════════════════════════════════════════════╝

Author  : Bhawna Vashisht
GitHub  : https://github.com/BHAWNAVASHISHT
Dataset : Synthetic + UCI Student Performance Dataset
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from pathlib import Path

# Scikit-learn
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    classification_report, confusion_matrix
)
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import (
    RandomForestRegressor, GradientBoostingRegressor, RandomForestClassifier
)
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
import joblib

# ── Config ─────────────────────────────────────────────────
RANDOM_STATE = 42
OUTPUT_DIR   = Path("outputs")
MODEL_DIR    = Path("models")
OUTPUT_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

np.random.seed(RANDOM_STATE)


# ══════════════════════════════════════════════════════════
# 1. DATA GENERATION
# ══════════════════════════════════════════════════════════
def generate_dataset(n=1000):
    """
    Generates a realistic synthetic dataset of student performance.
    Features are correlated with target marks in a plausible way.
    """
    study_hours     = np.random.normal(5, 2, n).clip(0, 12)
    attendance      = np.random.normal(75, 15, n).clip(30, 100)
    prev_gpa        = np.random.normal(65, 15, n).clip(20, 100)
    sleep_hours     = np.random.normal(7, 1.5, n).clip(3, 10)
    extracurricular = np.random.randint(0, 5, n)            # num of activities
    parental_edu    = np.random.choice([0, 1, 2], n)        # 0=none,1=hs,2=college
    internet_access = np.random.choice([0, 1], n, p=[0.2, 0.8])
    tutoring        = np.random.choice([0, 1], n, p=[0.6, 0.4])
    gender          = np.random.choice(["M", "F"], n)
    school_type     = np.random.choice(["Public", "Private"], n, p=[0.7, 0.3])

    noise = np.random.normal(0, 5, n)

    marks = (
        study_hours     * 3.5  +
        attendance      * 0.25 +
        prev_gpa        * 0.35 +
        sleep_hours     * 1.2  +
        extracurricular * 0.8  +
        parental_edu    * 2.0  +
        internet_access * 3.5  +
        tutoring        * 5.0  +
        noise
    )
    marks = marks / marks.max() * 100
    marks = marks.clip(0, 100)

    df = pd.DataFrame({
        "study_hours"     : study_hours.round(1),
        "attendance_pct"  : attendance.round(1),
        "prev_gpa"        : prev_gpa.round(1),
        "sleep_hours"     : sleep_hours.round(1),
        "extracurricular" : extracurricular,
        "parental_edu"    : parental_edu,
        "internet_access" : internet_access,
        "tutoring"        : tutoring,
        "gender"          : gender,
        "school_type"     : school_type,
        "final_marks"     : marks.round(2),
    })

    # Grade label for classification
    df["grade"] = pd.cut(
        df["final_marks"],
        bins=[0, 40, 55, 70, 85, 100],
        labels=["F", "D", "C", "B", "A"]
    )
    return df


# ══════════════════════════════════════════════════════════
# 2. PREPROCESSING
# ══════════════════════════════════════════════════════════
def preprocess(df):
    """Encode categoricals, separate features & targets."""
    df = df.copy()
    le = LabelEncoder()
    df["gender"]      = le.fit_transform(df["gender"])
    df["school_type"] = le.fit_transform(df["school_type"])

    feature_cols = [
        "study_hours", "attendance_pct", "prev_gpa", "sleep_hours",
        "extracurricular", "parental_edu", "internet_access",
        "tutoring", "gender", "school_type"
    ]
    X = df[feature_cols]
    y_reg   = df["final_marks"]
    y_class = df["grade"].cat.codes   # ordinal encoding F=0..A=4

    return X, y_reg, y_class, feature_cols


# ══════════════════════════════════════════════════════════
# 3. MODEL TRAINING & EVALUATION
# ══════════════════════════════════════════════════════════
REGRESSORS = {
    "Linear Regression"       : LinearRegression(),
    "Ridge Regression"        : Ridge(alpha=1.0),
    "Random Forest"           : RandomForestRegressor(n_estimators=150, random_state=RANDOM_STATE),
    "Gradient Boosting"       : GradientBoostingRegressor(n_estimators=150, random_state=RANDOM_STATE),
    "SVR"                     : SVR(kernel="rbf", C=100, gamma=0.1, epsilon=0.1),
    "K-Nearest Neighbors"     : KNeighborsRegressor(n_neighbors=7),
}

def evaluate_models(X_train, X_test, y_train, y_test):
    results = {}
    scaler  = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    for name, model in REGRESSORS.items():
        model.fit(X_train_sc, y_train)
        preds = model.predict(X_test_sc)
        results[name] = {
            "MAE"  : round(mean_absolute_error(y_test, preds), 3),
            "RMSE" : round(np.sqrt(mean_squared_error(y_test, preds)), 3),
            "R2"   : round(r2_score(y_test, preds), 4),
            "model": model,
            "preds": preds,
        }
        cv_r2 = cross_val_score(model, X_train_sc, y_train, cv=5, scoring="r2")
        results[name]["CV_R2"] = round(cv_r2.mean(), 4)
        print(f"  {name:<28} R²={results[name]['R2']:.4f}  MAE={results[name]['MAE']:.2f}  RMSE={results[name]['RMSE']:.2f}")

    return results, scaler


def tune_best_model(X_train, y_train, scaler):
    """Grid search on Random Forest."""
    print("\n[4] Hyperparameter tuning (RandomForest)...")
    param_grid = {
        "n_estimators"    : [100, 200],
        "max_depth"       : [None, 10, 20],
        "min_samples_split": [2, 5],
    }
    gs = GridSearchCV(
        RandomForestRegressor(random_state=RANDOM_STATE),
        param_grid, cv=5, scoring="r2", n_jobs=-1
    )
    gs.fit(scaler.transform(X_train), y_train)
    print(f"   Best params : {gs.best_params_}")
    print(f"   Best CV R²  : {gs.best_score_:.4f}")
    return gs.best_estimator_


# ══════════════════════════════════════════════════════════
# 4. FEATURE IMPORTANCE
# ══════════════════════════════════════════════════════════
def get_feature_importance(model, feature_cols):
    importances = pd.Series(model.feature_importances_, index=feature_cols)
    return importances.sort_values(ascending=False)


# ══════════════════════════════════════════════════════════
# 5. PREDICTION FUNCTION
# ══════════════════════════════════════════════════════════
def predict_student(model, scaler, feature_cols, student_data: dict):
    """
    Predict marks for a new student.
    student_data keys must match feature_cols.
    """
    row = pd.DataFrame([student_data])[feature_cols]
    row_sc = scaler.transform(row)
    mark   = model.predict(row_sc)[0]
    grade  = "A" if mark >= 85 else "B" if mark >= 70 else "C" if mark >= 55 else "D" if mark >= 40 else "F"
    return round(mark, 2), grade


# ══════════════════════════════════════════════════════════
# 6. MAIN PIPELINE
# ══════════════════════════════════════════════════════════
def main():
    print("=" * 58)
    print("  STUDENT PERFORMANCE PREDICTOR — ML Pipeline")
    print("=" * 58)

    # ── Data ──────────────────────────────────────────────
    print("\n[1] Generating dataset...")
    df = generate_dataset(n=1200)
    df.to_csv(OUTPUT_DIR / "student_data.csv", index=False)
    print(f"   Shape : {df.shape}")
    print(f"   Marks : min={df.final_marks.min():.1f}  max={df.final_marks.max():.1f}  mean={df.final_marks.mean():.1f}")
    print(f"   Grade distribution:\n{df.grade.value_counts().sort_index()}")

    # ── Preprocess ────────────────────────────────────────
    print("\n[2] Preprocessing...")
    X, y_reg, y_class, feature_cols = preprocess(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_reg, test_size=0.2, random_state=RANDOM_STATE
    )
    print(f"   Train: {X_train.shape[0]}  |  Test: {X_test.shape[0]}")

    # ── Train & Evaluate ──────────────────────────────────
    print("\n[3] Training & evaluating models...")
    results, scaler = evaluate_models(X_train, X_test, y_train, y_test)

    # ── Tune Best ─────────────────────────────────────────
    best_model = tune_best_model(X_train, y_train, scaler)

    # ── Feature Importance ────────────────────────────────
    print("\n[5] Feature importances (best model):")
    importance = get_feature_importance(best_model, feature_cols)
    for feat, imp in importance.items():
        bar = "█" * int(imp * 60)
        print(f"   {feat:<22} {bar} {imp:.4f}")

    # ── Save Model ────────────────────────────────────────
    joblib.dump(best_model, MODEL_DIR / "best_model.pkl")
    joblib.dump(scaler,     MODEL_DIR / "scaler.pkl")
    print(f"\n[6] Model saved → {MODEL_DIR}/best_model.pkl")

    # ── Sample Prediction ─────────────────────────────────
    print("\n[7] Sample prediction:")
    sample = {
        "study_hours"    : 7.0,
        "attendance_pct" : 85.0,
        "prev_gpa"       : 72.0,
        "sleep_hours"    : 7.5,
        "extracurricular": 2,
        "parental_edu"   : 1,
        "internet_access": 1,
        "tutoring"       : 1,
        "gender"         : 0,
        "school_type"    : 1,
    }
    mark, grade = predict_student(best_model, scaler, feature_cols, sample)
    print(f"   Predicted Marks : {mark}  |  Grade : {grade}")

    print("\n✅ Pipeline complete. Run visualize.py to see charts.\n")
    return df, results, best_model, scaler, feature_cols, X_test, y_test


if __name__ == "__main__":
    main()
