import streamlit as st 
import pandas as pd 
import joblib 
 
# Page configuration 
st.set_page_config( 
    page_title="Heart Disease Detection", 
    page_icon="❤", 
    layout="centered" 
) 
 
# Application title 
st.title("❤Heart Disease Detection System") 
 
st.write( "Enter the patient's medical details to predict " "the possibility of heart disease." 
) 
 
# Load saved model and scaler 
@st.cache_resource 
def load_model(): 
    model = joblib.load("heart_disease_model.pkl") 
    scaler = joblib.load("scaler.pkl") 
    return model, scaler 
 
try: 
    model, scaler = load_model() 
except Exception as e: 
    st.error(f"Model loading error: {e}") 
    st.stop() 
 
 
# Patient input form 
st.subheader("Enter Patient Details") 
 
with st.form("heart_form"): 
 
    col1, col2 = st.columns(2) 
 
    with col1: 
        age = st.number_input("Age", 1, 120, 45) 
 
        sex = st.selectbox("Sex", [0, 1]) 
 
        cp = st.selectbox( 
            "Chest Pain Type", [0, 1, 2, 3] 
        ) 
 
        trestbps = st.number_input( 
            "Resting BP", 50, 250, 130 
        ) 
 
        chol = st.number_input( 
            "Cholesterol", 50, 600, 230 
        ) 
 
        fbs = st.selectbox( 
            "Fasting Blood Sugar", [0, 1] 
        ) 
 
        restecg = st.selectbox( 
            "Resting ECG", [0, 1, 2] 
        ) 
 
    with col2: 
        thalach = st.number_input( 
            "Maximum Heart Rate", 50, 250, 150 
        ) 
 
        exang = st.selectbox( 
            "Exercise Induced Angina", [0, 1] 
        ) 
 
        oldpeak = st.number_input( 
            "Oldpeak", 0.0, 10.0, 1.5 
        ) 
 
        slope = st.selectbox( 
            "Slope", [0, 1, 2] 
        ) 
 
        ca = st.selectbox( 
            "Major Vessels (ca)", [0, 1, 2, 3, 4] 
        ) 
 
        thal = st.selectbox( 
            "Thalassemia", [0, 1, 2, 3] 
        ) 
 
    submit = st.form_submit_button( 
        "Predict Heart Disease", 
        use_container_width=True 
    ) 
 
 
# Prediction 
if submit: 
 
    # Feature names in training order 
    features = [ 
        'age', 'sex', 'cp', 'trestbps', 'chol', 
        'fbs', 'restecg', 'thalach', 'exang', 
        'oldpeak', 'slope', 'ca', 'thal' 
    ] 
 
    # Create patient DataFrame 
    new_patient = pd.DataFrame([[ 
        age, sex, cp, trestbps, chol, 
        fbs, restecg, thalach, exang, 
        oldpeak, slope, ca, thal 
    ]], columns=features) 
 
    try: 
        # Scale input data 
        scaled_data = scaler.transform(new_patient) 
 
        # Predict heart disease 
        prediction = model.predict(scaled_data) 
 
        st.divider() 
        st.subheader("Prediction Result") 
 
        # Display prediction 
        st.write("Model prediction:", prediction[0]) 
 
        if prediction[0] == 1: 
            st.error( "❤YES - Heart Disease Detected" ) 
 
        elif prediction[0] == 0: 
            st.success( "NO - Heart Disease Not Detected" 
            ) 
 
        else: 
            st.warning( 
                "Unexpected prediction value. " 
                "Check your target encoding." 
            ) 
 
    except Exception as e: 
        st.error(f"Prediction Error: {e}") 
# Footer 
st.divider() 
st.caption( 
"Heart Disease Detection | Machine Learning Project" 
) 
st.caption( 
"For educational purposes only. " 
"This system is not a medical diagnosis." 
)  
