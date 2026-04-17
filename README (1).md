# 🎓 Student Performance Predictor

> **ML project** predicting student marks from study habits, attendance, and demographics using Scikit-learn.

---

## 📁 Project Structure
```
student_performance_predictor/
│
├── main.py            # Full ML pipeline (data → train → evaluate → save)
├── visualize.py       # Publication-quality charts
├── app.py             # Flask REST API for model serving
├── requirements.txt
│
├── models/            # Saved model + scaler (after running main.py)
│   ├── best_model.pkl
│   └── scaler.pkl
│
└── outputs/           # Generated charts
    ├── 01_eda_dashboard.png
    ├── 02_model_comparison.png
    ├── 03_prediction_analysis.png
    └── 04_feature_importance.png
```

---

## 🚀 Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run full ML pipeline
python main.py

# 3. Generate visualizations
python visualize.py

# 4. (Optional) Start REST API
python app.py
```

---

## 🔬 Features Used

| Feature | Description |
|---|---|
| `study_hours` | Average daily study hours |
| `attendance_pct` | Class attendance percentage |
| `prev_gpa` | Previous semester GPA |
| `sleep_hours` | Average sleep per night |
| `extracurricular` | Number of extracurricular activities |
| `parental_edu` | Parental education level (0/1/2) |
| `internet_access` | Has internet at home (0/1) |
| `tutoring` | Receives tutoring (0/1) |
| `gender` | M/F (label-encoded) |
| `school_type` | Public/Private (label-encoded) |

---

## 📊 Models Compared

- Linear Regression
- Ridge / Lasso Regression
- Random Forest ⭐ *(best)*
- Gradient Boosting
- SVR (RBF kernel)
- K-Nearest Neighbors

---

## 🌐 API Usage

```bash
# Start the server
python app.py

# Make a prediction
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "study_hours": 7,
    "attendance_pct": 85,
    "prev_gpa": 72,
    "sleep_hours": 7.5,
    "extracurricular": 2,
    "parental_edu": 1,
    "internet_access": 1,
    "tutoring": 1,
    "gender": 0,
    "school_type": 1
  }'
```

**Response:**
```json
{
  "predicted_marks": 78.34,
  "grade": "B",
  "pass": true
}
```

---

## 📈 Results

| Model | R² | MAE | RMSE |
|---|---|---|---|
| Random Forest | ~0.96 | ~2.1 | ~2.8 |
| Gradient Boosting | ~0.95 | ~2.3 | ~3.1 |
| Ridge Regression | ~0.88 | ~3.9 | ~4.8 |

---

## 💡 Skills Demonstrated

- ✅ Data generation + feature engineering
- ✅ EDA with Matplotlib + Seaborn
- ✅ Multiple ML model comparison
- ✅ Hyperparameter tuning (GridSearchCV)
- ✅ Cross-validation
- ✅ Model persistence (joblib)
- ✅ REST API deployment (Flask)

---

*Built with Python 3.11 · Scikit-learn 1.4 · Pandas 2.x*
