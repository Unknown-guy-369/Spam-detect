import streamlit as st
import joblib

model = joblib.load("svm_model.pkl")
cv = joblib.load("vectorizer.pkl")


st.title("SPAM DETECTION ML MODEL")

usr_input=st.text_area(label="Enter the Email content to detect")

if st.button("Check"):
    inp = cv.transform([usr_input]) 
    predict = model.predict(inp)
    if predict[0] == "ham":
        st.success("The email is Legitimate")
    else:
        st.warning("The email is spam")

st.info("Model prediction may wrong")