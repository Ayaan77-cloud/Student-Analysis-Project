import gradio as gr
import pandas as pd
import pickle
import numpy as np

# -----------------------------
# Load trained model & scaler
# -----------------------------
model = pickle.load(open(r"C:\Users\M____H\student_model.pkl", "rb"))
scaler = pickle.load(open(r"C:\Users\M____H\scaler.pkl", "rb"))

# -----------------------------
# Prediction function
# -----------------------------
def predict_score(attendance, study_hours, assignments, past_mark, sleep):

    # Convert assignment "Yes/No" to 1/0
    assignments = 1 if assignments == "Yes" else 0

    # Create input DataFrame exactly matching training columns
    df = pd.DataFrame({
        "Hours_Studied": [study_hours],
        "Attendance": [attendance],
        "Past_Marks": [past_mark],
        "Sleep_Hours": [sleep],
        "Assignment_Submitted": [assignments]
    })

    # Scale input
    df_scaled = scaler.transform(df)

    # Predict
    prediction = model.predict(df_scaled)[0]

    # Return formatted score
    return f"Predicted Final Score: {prediction:.2f} / 100"


# -----------------------------
# Gradio Interface
# -----------------------------
ui = gr.Interface(
    fn=predict_score,
    inputs=[
        gr.Slider(0, 100, value=75, label="Attendance (%)"),
        gr.Number(label="Study Hours Per Day"),
        gr.Radio(["Yes", "No"], label="Assignment Submitted"),
        gr.Slider(0, 100, value=60, label="Past Mark Score"),
        gr.Number(label="Sleep Hours")
    ],
    outputs="text",
    title="Student Performance Predictor",
    description="Enter student details to predict final exam marks.",
)

ui.launch()

