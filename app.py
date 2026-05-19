import streamlit as st
import numpy as np
import tensorflow as tf
import pickle

# -----------------------------
# Load Model and Scaler
# -----------------------------
model = tf.keras.models.load_model("iris_ann_model.keras")

with open("scaler.pkl", "rb") as file:
    scaler = pickle.load(file)

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(
    page_title="Iris Flower Predictor",
    page_icon="🌸",
    layout="centered"
)

# -----------------------------
# Title
# -----------------------------
#st.markdown(
 #   "<h1 style='text-align:center; color:#4CAF50;'>🌸 Iris Flower Prediction App</h1>",
   # unsafe_allow_html=True
#)
# Background Color
st.markdown(
    """
    <style>

    .stApp {
        background-color: #f0f8ff;
    }

    h1 {
        color: #4B0082 !important;
        text-align: center;
        font-size: 45px;
    }

    p {
        color: black !important;
        font-size: 18px;
    }

    label {
        color: black !important;
        font-weight: bold;
    }

    .stButton>button {
        background-color: #4CAF50;
        color: white;
        border-radius: 10px;
        height: 3em;
        width: 100%;
        font-size: 18px;
        font-weight: bold;
    }

    </style>
    """,
    unsafe_allow_html=True
)

# -----------------------------------
# Title
# -----------------------------------
st.markdown(
    "<h1>🌸 Iris Flower Prediction App</h1>",
    unsafe_allow_html=True)

# Center Image
# -----------------------------------
col1, col2, col3 = st.columns([1,2,1])

with col2:
    st.image("iris_image.jpg", width=300)


st.write("Enter flower measurements below:")

# -----------------------------
# Input Fields
# -----------------------------
sepal_length = st.number_input(
    "Sepal Length (cm)",
    min_value=0.0,
    step=0.1
)

sepal_width = st.number_input(
    "Sepal Width (cm)",
    min_value=0.0,
    step=0.1
)

petal_length = st.number_input(
    "Petal Length (cm)",
    min_value=0.0,
    step=0.1
)

petal_width = st.number_input(
    "Petal Width (cm)",
    min_value=0.0,
    step=0.1
)

# -----------------------------
# Prediction Button
# -----------------------------
if st.button("Predict Flower"):

    # Create Input Array
    data = np.array([
        [
            sepal_length,
            sepal_width,
            petal_length,
            petal_width
        ]
    ])

    # Scale Input
    scaled_data = scaler.transform(data)

    # Predict
    prediction = model.predict(scaled_data)

    predicted_class = np.argmax(prediction)

    flower_names = [
        "Setosa",
        "Versicolor",
        "Virginica"
    ]

    # Result
    st.success(
        f"Predicted Flower: {flower_names[predicted_class]}"
    )

    # Probability Scores
    st.subheader("Prediction Probability")

    st.write({
        "Setosa": float(prediction[0][0]),
        "Versicolor": float(prediction[0][1]),
        "Virginica": float(prediction[0][2])
    })

    # Bar Chart
    st.bar_chart(prediction[0])