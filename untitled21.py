# ==============================
# Decision Tree Classification
# Student Pass/Fail Prediction
# ==============================

# 1️⃣ Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 2️⃣ Create Dataset (Realistic Scenario)
data = {
    "Study_Hours": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "Attendance": [50, 55, 60, 65, 70, 75, 80, 85, 90, 95],
    "Previous_Score": [30, 35, 40, 45, 50, 60, 65, 70, 80, 90],
    "Result": ["Fail", "Fail", "Fail", "Fail", "Pass", "Pass", "Pass", "Pass", "Pass", "Pass"]
}

df = pd.DataFrame(data)

# 3️⃣ Encode Target Variable
df["Result"] = df["Result"].map({"Fail": 0, "Pass": 1})

# 4️⃣ Feature & Target Split
X = df[["Study_Hours", "Attendance", "Previous_Score"]]
y = df["Result"]

# 5️⃣ Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 6️⃣ Decision Tree Model
model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=3,
    random_state=42
)

# 7️⃣ Train Model
model.fit(X_train, y_train)

# 8️⃣ Predictions
y_pred = model.predict(X_test)

# 9️⃣ Model Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# 🔟 Visualize Decision Tree
plt.figure(figsize=(14, 8))
plot_tree(
    model,
    feature_names=X.columns,
    class_names=["Fail", "Pass"],
    filled=True
)
plt.title("Decision Tree - Student Pass Prediction")
plt.show()

# 1️⃣1️⃣ Test with New Student Data
new_student = [[6, 78, 62]]  # Study Hours, Attendance, Previous Score
prediction = model.predict(new_student)

if prediction[0] == 1:
    print("Prediction: Student will PASS")
else:
    print("Prediction: Student will FAIL")
