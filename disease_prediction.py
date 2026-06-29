"""
CodeAlpha ML Internship - Task 4: Disease Prediction from Medical Data
Predicts heart disease using UCI Heart Disease dataset features.
Algorithms: Logistic Regression, SVM, Random Forest, XGBoost.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, roc_auc_score, roc_curve,
                             confusion_matrix, ConfusionMatrixDisplay, accuracy_score)
import xgboost as xgb

# ─────────────────────────────────────────────
# 1. Generate Medical Dataset
#    (mirrors UCI Heart Disease / Pima Diabetes structure)
# ─────────────────────────────────────────────
print("=" * 55)
print("DISEASE PREDICTION FROM MEDICAL DATA — CodeAlpha")
print("=" * 55)

np.random.seed(42)
N = 1200

age             = np.random.randint(29, 80, N)
sex             = np.random.randint(0, 2, N)           # 0=F, 1=M
chest_pain_type = np.random.randint(0, 4, N)           # 0-3
resting_bp      = np.random.randint(90, 200, N)
cholesterol     = np.random.randint(150, 400, N)
fasting_bs      = np.random.randint(0, 2, N)           # fasting blood sugar >120
resting_ecg     = np.random.randint(0, 3, N)
max_hr          = np.random.randint(70, 202, N)
exercise_angina = np.random.randint(0, 2, N)
oldpeak         = np.round(np.random.uniform(0, 6, N), 1)
st_slope        = np.random.randint(0, 3, N)

# Realistic risk score
risk = (
    (age - 29) / 51 * 25
    + sex * 8
    + chest_pain_type * 5
    + (resting_bp - 90) / 110 * 10
    + (cholesterol - 150) / 250 * 8
    + fasting_bs * 6
    + (202 - max_hr) / 132 * 12
    + exercise_angina * 10
    + oldpeak / 6 * 10
    + st_slope * 3
)
disease = (risk + np.random.normal(0, 8, N) > 50).astype(int)

df = pd.DataFrame({
    'age': age, 'sex': sex, 'chest_pain_type': chest_pain_type,
    'resting_bp': resting_bp, 'cholesterol': cholesterol,
    'fasting_blood_sugar': fasting_bs, 'resting_ecg': resting_ecg,
    'max_heart_rate': max_hr, 'exercise_angina': exercise_angina,
    'oldpeak': oldpeak, 'st_slope': st_slope, 'heart_disease': disease
})

df.to_csv('medical_data.csv', index=False)
print(f"\nDataset shape : {df.shape}")
print(f"Disease rate  : {df['heart_disease'].mean():.1%}")
print(f"\nFirst 5 rows:\n{df.head()}")

# ─────────────────────────────────────────────
# 2. EDA Visualisation
# ─────────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle("Disease Prediction — Exploratory Data Analysis", fontsize=13, fontweight='bold')

# Age distribution by disease
for grp, label, color in [(0,'No Disease','steelblue'), (1,'Heart Disease','tomato')]:
    axes[0][0].hist(df[df['heart_disease']==grp]['age'], bins=20,
                    alpha=0.6, color=color, label=label)
axes[0][0].set_title('Age Distribution by Disease')
axes[0][0].legend()

# Cholesterol vs Max HR
scatter = axes[0][1].scatter(df['cholesterol'], df['max_heart_rate'],
                              c=df['heart_disease'], cmap='RdYlGn_r', alpha=0.4, s=15)
plt.colorbar(scatter, ax=axes[0][1])
axes[0][1].set_title('Cholesterol vs Max Heart Rate')
axes[0][1].set_xlabel('Cholesterol'); axes[0][1].set_ylabel('Max HR')

# Correlation heatmap
corr = df.corr()
sns.heatmap(corr, annot=False, cmap='coolwarm', center=0, ax=axes[0][2])
axes[0][2].set_title('Feature Correlation Heatmap')

# Class balance
counts = df['heart_disease'].value_counts()
axes[1][0].pie(counts, labels=['No Disease','Heart Disease'],
               autopct='%1.1f%%', colors=['#55A868','#C44E52'])
axes[1][0].set_title('Class Distribution')

# Chest pain type vs disease
chest_disease = df.groupby(['chest_pain_type','heart_disease']).size().unstack()
chest_disease.plot(kind='bar', ax=axes[1][1], color=['#55A868','#C44E52'], rot=0)
axes[1][1].set_title('Chest Pain Type vs Disease')
axes[1][1].set_xlabel('Chest Pain Type')
axes[1][1].legend(['No Disease','Heart Disease'])

# Oldpeak boxplot
df.boxplot(column='oldpeak', by='heart_disease', ax=axes[1][2])
axes[1][2].set_title('Oldpeak (ST Depression) by Disease')
axes[1][2].set_xlabel('Heart Disease (0=No, 1=Yes)')
plt.suptitle("")
plt.tight_layout()
plt.savefig('eda.png', dpi=150, bbox_inches='tight')
print("\n[✓] Saved eda.png")

# ─────────────────────────────────────────────
# 3. Prepare Data
# ─────────────────────────────────────────────
X = df.drop('heart_disease', axis=1)
y = df['heart_disease']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# ─────────────────────────────────────────────
# 4. Train Models
# ─────────────────────────────────────────────
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "SVM":                 SVC(kernel='rbf', probability=True, C=10, random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=200, random_state=42),
    "XGBoost":             xgb.XGBClassifier(n_estimators=200, learning_rate=0.1,
                                              use_label_encoder=False,
                                              eval_metric='logloss', random_state=42),
}

results = {}
print("\n" + "=" * 55)
print("MODEL EVALUATION RESULTS")
print("=" * 55)

for name, model in models.items():
    model.fit(X_train_sc, y_train)
    y_pred = model.predict(X_test_sc)
    y_prob = model.predict_proba(X_test_sc)[:, 1]
    auc  = roc_auc_score(y_test, y_prob)
    acc  = accuracy_score(y_test, y_pred)
    cv   = cross_val_score(model, X_train_sc, y_train, cv=5, scoring='roc_auc').mean()
    results[name] = {'y_pred': y_pred, 'y_prob': y_prob, 'auc': auc, 'acc': acc, 'cv': cv}
    print(f"\n── {name} ──")
    print(classification_report(y_test, y_pred, target_names=['No Disease','Heart Disease']))
    print(f"Accuracy: {acc:.4f}  |  ROC-AUC: {auc:.4f}  |  CV AUC: {cv:.4f}")

# ─────────────────────────────────────────────
# 5. Performance Visualisations
# ─────────────────────────────────────────────
fig2, axes2 = plt.subplots(2, 3, figsize=(18, 11))
fig2.suptitle("Disease Prediction — Model Performance Dashboard",
              fontsize=14, fontweight='bold')

# Confusion matrices (first 3 models)
cmaps = ['Blues','Greens','Oranges']
for idx, (name, res) in enumerate(list(results.items())[:3]):
    cm = confusion_matrix(y_test, res['y_pred'])
    disp = ConfusionMatrixDisplay(cm, display_labels=['No Dis.','Heart Dis.'])
    disp.plot(ax=axes2[0][idx], cmap=cmaps[idx], colorbar=False)
    axes2[0][idx].set_title(f"{name}\nAUC={res['auc']:.3f}")

# ROC Curves
for name, res in results.items():
    fpr, tpr, _ = roc_curve(y_test, res['y_prob'])
    axes2[1][0].plot(fpr, tpr, label=f"{name} ({res['auc']:.3f})")
axes2[1][0].plot([0,1],[0,1],'k--')
axes2[1][0].set_title('ROC Curves — All Models')
axes2[1][0].set_xlabel('False Positive Rate')
axes2[1][0].set_ylabel('True Positive Rate')
axes2[1][0].legend(fontsize=8)

# Feature Importance (Random Forest)
rf = models['Random Forest']
fi = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=True)
fi.plot(kind='barh', ax=axes2[1][1], color='steelblue')
axes2[1][1].set_title('Feature Importance (Random Forest)')
axes2[1][1].set_xlabel('Importance')

# AUC Bar Chart
names_l = list(results.keys())
aucs = [results[n]['auc'] for n in names_l]
bars = axes2[1][2].bar(names_l, aucs, color=['#4C72B0','#55A868','#C44E52','#8172B2'])
axes2[1][2].set_ylim(0.5, 1.0); axes2[1][2].set_ylabel('ROC-AUC')
axes2[1][2].set_title('AUC Comparison')
axes2[1][2].tick_params(axis='x', rotation=15)
for bar, auc in zip(bars, aucs):
    axes2[1][2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                     f'{auc:.3f}', ha='center', fontweight='bold', fontsize=9)

plt.tight_layout()
plt.savefig('model_results.png', dpi=150, bbox_inches='tight')
print("[✓] Saved model_results.png")

best = max(results, key=lambda n: results[n]['auc'])
print("\n" + "=" * 55)
print(f"BEST MODEL: {best}")
print(f"AUC       : {results[best]['auc']:.4f}")
print(f"Accuracy  : {results[best]['acc']:.4f}")
print("=" * 55)
print("\nDone ✓")
