
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns

data = pd.read_csv("credit_data.csv")

print("🔹 First 5 rows of data:")
print(data.head())

label_enc = LabelEncoder()
data['Payment_History'] = label_enc.fit_transform(data['Payment_History'])
data['Creditworthy'] = label_enc.fit_transform(data['Creditworthy'])  # Good=1, Bad=0

X = data.drop("Creditworthy", axis=1)
y = data["Creditworthy"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
\
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
\
log_model = LogisticRegression()
log_model.fit(X_train_scaled, y_train)
y_pred_log = log_model.predict(X_test_scaled)

print("\n🔹 Logistic Regression Results:")
print(classification_report(y_test, y_pred_log))

rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
y_pred_rf = rf_model.predict(X_test)

print("\n🔹 Random Forest Results:")
print(classification_report(y_test, y_pred_rf))

cm = confusion_matrix(y_test, y_pred_rf)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Bad","Good"], yticklabels=["Bad","Good"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix - Random Forest")
plt.show()

rf_prob = rf_model.predict_proba(X_test)[:,1]
print("\n🔹 ROC-AUC Score (Random Forest):", roc_auc_score(y_test, rf_prob))

new_applicant = pd.DataFrame([[65000, 12000, label_enc.transform(["Good"])[0], 36, 9, 15000, 0.4]],
                             columns=X.columns)
new_applicant_scaled = scaler.transform(new_applicant)

print("\n🔹 New Applicant Prediction (Logistic Regression):", "Good" if log_model.predict(new_applicant_scaled)[0] == 1 else "Bad")
print("🔹 New Applicant Prediction (Random Forest):", "Good" if rf_model.predict(new_applicant)[0] == 1 else "Bad")
