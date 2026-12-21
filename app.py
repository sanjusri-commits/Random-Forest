

import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

st.set_page_config(
    page_title="Mobile Price Prediction",
    page_icon="📱",
    layout="wide"
)

st.title("📱 Mobile Price Range Prediction")
st.write("Random Forest Classification Model")

st.markdown("---")

# Upload Dataset
st.header("Upload Mobile Dataset")

uploaded_file = st.file_uploader(
    "Upload your CSV dataset",
    type=["csv"]
)

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.success("Dataset uploaded successfully!")

    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    st.subheader("Dataset Information")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Total Rows", df.shape[0])

    with col2:
        st.metric("Total Columns", df.shape[1])

    # Required columns
    features = [
        'Battery_Power',
        'RAM',
        'Internal_Memory',
        'Screen_Height',
        'Screen_Width',
        'Camera',
        'Processor_Speed',
        '4G',
        '5G'
    ]

    target = 'Price_Range'

    required_columns = features + [target]

    if not all(col in df.columns for col in required_columns):

        st.error("Dataset does not contain all required columns.")

    else:

        # Data cleaning
        df = df[required_columns].copy()

        df = df.drop_duplicates()

        df = df.fillna(df.mean(numeric_only=True))

        if df.isnull().sum().sum() > 0:
            st.error("Dataset contains missing values that could not be filled.")
            st.stop()

        # Separate features and target
        x = df[features]
        y = df[target]

        if y.nunique() < 2:
            st.error("At least two price categories are required.")
            st.stop()

        # Train Test Split
        try:
            X_train, X_test, y_train, y_test = train_test_split(
                x,
                y,
                test_size=0.2,
                random_state=42,
                stratify=y
            )
        except ValueError as e:
            st.error(f"Unable to split dataset: {e}")
            st.stop()

        # Random Forest Model
        model = RandomForestClassifier(
            n_estimators=100,
            random_state=42
        )

        model.fit(X_train, y_train)

        # Predictions
        y_pred = model.predict(X_test)

        # Model Evaluation
        st.markdown("---")
        st.header("Model Performance")

        accuracy = accuracy_score(y_test, y_pred)

        precision = precision_score(
            y_test, y_pred,
            average='weighted',
            zero_division=0
        )

        recall = recall_score(
            y_test, y_pred,
            average='weighted',
            zero_division=0
        )

        f1 = f1_score(
            y_test, y_pred,
            average='weighted',
            zero_division=0
        )

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Accuracy", f"{accuracy:.2%}")
        c2.metric("Precision", f"{precision:.2%}")
        c3.metric("Recall", f"{recall:.2%}")
        c4.metric("F1 Score", f"{f1:.2%}")

        st.subheader("Confusion Matrix")

        cm = confusion_matrix(
            y_test,
            y_pred,
            labels=model.classes_
        )

        st.dataframe(
            pd.DataFrame(
                cm,
                index=model.classes_,
                columns=model.classes_
            )
        )

        # Mobile Prediction
        st.markdown("---")
        st.header("Predict Mobile Price Range")

        st.write("Enter the mobile phone specifications below.")

        with st.form("prediction_form"):

            col1, col2 = st.columns(2)

            with col1:

                battery = st.number_input(
                    "Battery Power",
                    min_value=1,
                    value=int(df['Battery_Power'].median())
                )

                ram = st.number_input(
                    "RAM (MB)",
                    min_value=1,
                    value=int(df['RAM'].median())
                )

                memory = st.number_input(
                    "Internal Memory (GB)",
                    min_value=1,
                    value=int(df['Internal_Memory'].median())
                )

                screen_height = st.number_input(
                    "Screen Height",
                    min_value=1,
                    value=int(df['Screen_Height'].median())
                )

                screen_width = st.number_input(
                    "Screen Width",
                    min_value=1,
                    value=int(df['Screen_Width'].median())
                )

            with col2:

                camera = st.number_input(
                    "Camera (MP)",
                    min_value=1,
                    value=int(df['Camera'].median())
                )

                processor = st.number_input(
                    "Processor Speed",
                    min_value=0.1,
                    value=float(df['Processor_Speed'].median()),
                    step=0.1
                )

                four_g = st.selectbox(
                    "4G Support",
                    [0, 1],
                    format_func=lambda x: "Yes" if x == 1 else "No"
                )

                five_g = st.selectbox(
                    "5G Support",
                    [0, 1],
                    format_func=lambda x: "Yes" if x == 1 else "No"
                )

            submit = st.form_submit_button(
                "Predict Price Range"
            )

        if submit:

            input_data = pd.DataFrame(
                [[
                    battery,
                    ram,
                    memory,
                    screen_height,
                    screen_width,
                    camera,
                    processor,
                    four_g,
                    five_g
                ]],
                columns=features
            )

            prediction = model.predict(input_data)[0]

            price_categories = {
                0: "Low",
                1: "Medium",
                2: "High",
                3: "Very High"
            }

            st.success(
                f"Predicted Mobile Price Range: "
                f"{price_categories.get(int(prediction), str(prediction))}"
            )

else:

    st.info("Please upload your mobile price CSV dataset to get started.")

    st.write(
        "The application will train a Random Forest model, "
        "evaluate its performance and predict mobile price ranges."
    )
