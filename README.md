# CodeAlpha_DiseasePrediction

> **CodeAlpha ML Internship — Task 4: Disease Prediction from Medical Data**

## 📌 Objective
Predict the likelihood of heart disease based on patient medical data using multiple classification algorithms.

## 🧠 Models Used
| Model | Description |
|-------|-------------|
| Logistic Regression | Baseline linear classifier |
| SVM (RBF) | Effective in high-dimensional feature spaces |
| Random Forest | Ensemble, provides feature importance |
| XGBoost | Gradient boosted trees — typically best performer |

## 📊 Features Used
| Feature | Description |
|---------|-------------|
| age | Patient age |
| sex | Gender (0=Female, 1=Male) |
| chest_pain_type | Type of chest pain (0–3) |
| resting_bp | Resting blood pressure |
| cholesterol | Serum cholesterol (mg/dl) |
| fasting_blood_sugar | Fasting blood sugar > 120 mg/dl |
| resting_ecg | Resting ECG result (0–2) |
| max_heart_rate | Maximum heart rate achieved |
| exercise_angina | Exercise induced angina |
| oldpeak | ST depression induced by exercise |
| st_slope | Slope of peak exercise ST segment |

## 🗂️ Dataset
Synthetic dataset (1200 samples) modeled after **UCI Heart Disease dataset**.

**To use the real UCI dataset:**
```python
import pandas as pd
df = pd.read_csv('https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data',
                 header=None)
```
Other supported datasets: **Pima Indians Diabetes**, **Breast Cancer Wisconsin** (UCI ML Repository)

## 🚀 How to Run
```bash
pip install scikit-learn pandas numpy matplotlib seaborn xgboost
python disease_prediction.py
```

## 📈 Evaluation Metrics
- Precision, Recall, F1-Score
- ROC-AUC Score
- 5-Fold Cross-Validation AUC
- Confusion Matrix

## 📁 Files
```
├── disease_prediction.py    # Main script
├── medical_data.csv         # Medical dataset
├── eda.png                  # Exploratory data analysis plots
├── model_results.png        # Performance dashboard
└── README.md
```

---
*CodeAlpha Machine Learning Internship*
