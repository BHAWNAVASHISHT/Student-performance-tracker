from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

# Load model
model = joblib.load("models/best_model.pkl")
scaler = joblib.load("models/scaler.pkl")

FEATURE_COLS = [
    "study_hours", "attendance_pct", "prev_gpa", "sleep_hours",
    "extracurricular", "parental_edu", "internet_access",
    "tutoring", "gender", "school_type"
]

# ─────────────────────────────
# Home Page
# ─────────────────────────────
@app.route("/")
def home():
    return render_template("index.html")


# ─────────────────────────────
# Prediction
# ─────────────────────────────
@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.form

        features = [
            float(data.get(col, 0)) for col in FEATURE_COLS
        ]

        features = np.array(features).reshape(1, -1)
        features_scaled = scaler.transform(features)

        prediction = model.predict(features_scaled)[0]

        return render_template("index.html",
                               prediction=round(prediction, 2))

    except Exception as e:
        return render_template("index.html",
                               prediction=f"Error: {str(e)}")


# ─────────────────────────────
# Run
# ─────────────────────────────
if __name__ == "__main__":
    app.run(debug=True)