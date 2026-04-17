"""
visualize.py — Advanced Visualization Dashboard
Run AFTER main.py
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

# ───────────────────────────────────────
# Paths
# ───────────────────────────────────────
MODEL_PATH = Path("models/best_model.pkl")
SCALER_PATH = Path("models/scaler.pkl")
DATA_PATH = Path("student_data.csv")   # 🔥 change if needed

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

# ───────────────────────────────────────
# Load Data
# ───────────────────────────────────────
def load_data():
    try:
        df = pd.read_csv(DATA_PATH)
        print("✅ Data loaded")
        return df
    except:
        print("⚠️ Dataset not found, using dummy data")
        return pd.DataFrame({
            "study_hours": np.random.randint(1, 10, 200),
            "attendance_pct": np.random.randint(50, 100, 200),
            "prev_gpa": np.random.uniform(5, 10, 200),
            "sleep_hours": np.random.randint(4, 9, 200),
            "internet_access": np.random.randint(0, 2, 200),
            "tutoring": np.random.randint(0, 2, 200),
            "final_marks": np.random.randint(40, 100, 200),
        })


# ───────────────────────────────────────
# Load Model
# ───────────────────────────────────────
def load_model():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    print("✅ Model loaded")
    return model, scaler


# ───────────────────────────────────────
# Prepare Data
# ───────────────────────────────────────
FEATURE_COLS = [
    "study_hours", "attendance_pct", "prev_gpa", "sleep_hours",
    "extracurricular", "parental_edu", "internet_access",
    "tutoring", "gender", "school_type"
]

def prepare_data(df):

    # 👉 Add missing columns
    for col in FEATURE_COLS:
        if col not in df.columns:
            print(f"⚠️ Adding missing column: {col}")
            df[col] = 0   # default value

    # 👉 Ensure correct order
    X = df[FEATURE_COLS]
    y = df["final_marks"]

    from sklearn.model_selection import train_test_split
    return train_test_split(X, y, test_size=0.2, random_state=42)


# ───────────────────────────────────────
# Plot 1: Marks Distribution
# ───────────────────────────────────────
def plot_distribution(df):
    plt.figure(figsize=(8,5))
    plt.hist(df["final_marks"], bins=25)

    plt.title("Distribution of Student Marks")
    plt.xlabel("Marks")
    plt.ylabel("Count")

    plt.savefig(OUTPUT_DIR / "marks_distribution.png")
    plt.show()


# ───────────────────────────────────────
# Plot 2: Study Hours vs Marks
# ───────────────────────────────────────
def plot_study_vs_marks(df):
    plt.figure(figsize=(8,5))
    plt.scatter(df["study_hours"], df["final_marks"])

    plt.title("Study Hours vs Marks")
    plt.xlabel("Study Hours")
    plt.ylabel("Marks")

    plt.savefig(OUTPUT_DIR / "study_vs_marks.png")
    plt.show()


# ───────────────────────────────────────
# Plot 3: Actual vs Predicted
# ───────────────────────────────────────
def plot_predictions(y_test, preds):
    plt.figure(figsize=(6,6))
    plt.scatter(y_test, preds)

    plt.xlabel("Actual Marks")
    plt.ylabel("Predicted Marks")
    plt.title("Actual vs Predicted")

    # perfect line
    plt.plot([40,100],[40,100])

    plt.savefig(OUTPUT_DIR / "actual_vs_predicted.png")
    plt.show()


# ───────────────────────────────────────
# Plot 4: Residual Plot
# ───────────────────────────────────────
def plot_residuals(y_test, preds):
    residuals = y_test - preds

    plt.figure(figsize=(8,5))
    plt.scatter(preds, residuals)

    plt.axhline(0)
    plt.title("Residual Plot")
    plt.xlabel("Predicted")
    plt.ylabel("Error")

    plt.savefig(OUTPUT_DIR / "residuals.png")
    plt.show()


# ───────────────────────────────────────
# Plot 5: Feature Importance (if available)
# ───────────────────────────────────────
def plot_feature_importance(model, columns):
    if hasattr(model, "feature_importances_"):
        imp = model.feature_importances_

        plt.figure(figsize=(8,5))
        plt.barh(columns, imp)

        plt.title("Feature Importance")
        plt.xlabel("Importance")

        plt.savefig(OUTPUT_DIR / "feature_importance.png")
        plt.show()
    else:
        print("⚠️ Model does not support feature importance")


# ───────────────────────────────────────
# MAIN
# ───────────────────────────────────────
if __name__ == "__main__":

    print("🚀 Running Visualization Dashboard...")

    df = load_data()
    model, scaler = load_model()

    X_train, X_test, y_train, y_test = prepare_data(df)

    # Scale
    X_test_scaled = scaler.transform(X_test)

    # Predict
    preds = model.predict(X_test_scaled)

    # Metrics
    print("\n📊 Model Performance:")
    print("R2 Score:", round(r2_score(y_test, preds), 3))
    print("MAE:", round(mean_absolute_error(y_test, preds), 2))

    # Plots
    plot_distribution(df)
    plot_study_vs_marks(df)
    plot_predictions(y_test, preds)
    plot_residuals(y_test, preds)
    plot_feature_importance(model, X_test.columns)

    print("\n✅ All charts generated in /outputs folder")