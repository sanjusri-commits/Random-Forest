


import streamlit as st

st.title("Mobile Price Range Prediction")

st.write("Random Forest Classification Model")

st.subheader("Upload your dataset")

uploaded_file = st.file_uploader(
    "Choose a CSV file",
    type=["csv"]
)

if uploaded_file is not None:
    import pandas as pd

    df = pd.read_csv(uploaded_file)

    st.success("File uploaded successfully!")
    st.write("Dataset Preview")
    st.dataframe(df)

