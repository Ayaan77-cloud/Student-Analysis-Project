# -----------------------------
#   STUDENT PERFORMANCE ML MODEL
#   Works with student_performance_300.csv
# -----------------------------

# -------------------------------------------------------
#  Student Performance Prediction - Training Model
# -------------------------------------------------------

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
import pickle

# -------------------------------------------------------
# 1. Load Dataset
# -------------------------------------------------------

df = pd.read_csv("C:/Users/M____H/Downloads/student_performance_300.csv")

print("Dataset Loaded Successfully!")
print("Columns:", df.columns.tolist())
print(df.head())

# -------------------------------------------------------
# 2. Basic Cleaning (if needed)
# -------------------------------------------------------

df = df.dropna()             # remove missing rows
df = df.drop_duplicates()     # remove duplicate rows

# -------------------------------------------------------
# 3. Rename columns to match your UI
# -------------------------------------------------------
# (Only do this if your dataset uses different names)

df = df.rename(columns={
    "StudyHours": "Hours_Studied",
    "Previous_Score": "Past_Marks",
    "SleepHours": "Sleep_Hours",
    "Assignment_Submitted": "Assignment_Submitted"
})

# -------------------------------------------------------
# 4. Encode Categorical Columns
# -------------------------------------------------------

df["Assignment_Submitted"] = df["Assignment_Submitted"].map({"Yes": 1, "No": 0})

# -------------------------------------------------------
# 5. Define Features & Target
# -------------------------------------------------------

X = df[["Hours_Studied", "Attendance", "Past_Marks", "Sleep_Hours", "Assignment_Submitted"]]
y = df["Final_Marks"]

print("Training Columns:", X.columns.tolist())

# -------------------------------------------------------
# 6. Split Data
# -------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------------------------------
# 7. Scale Features
# -------------------------------------------------------

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# -------------------------------------------------------
# 8. Train the Model
# -------------------------------------------------------

model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X_train_scaled, y_train)

print("Model Training Completed!")

# -------------------------------------------------------
# 9. Save Model and Scaler
# -------------------------------------------------------

with open("C:/Users/M____H/student_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("C:/Users/M____H/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print("🎉 Model Saved Successfully!")
print("📌 Files created:")
print(" → student_model.pkl")
print(" → scaler.pkl")


