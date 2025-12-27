import streamlit as st
import pandas as pd
import numpy as np
import joblib

# --- Load Models & Preprocessing Objects ---
try:
    # Load the best model (Gradient Boosting)
    model_gb = joblib.load('churn_model_gb.joblib')
    
    # Load the other models for comparison
    model_dt = joblib.load('churn_model_dt.joblib')
    model_rf = joblib.load('churn_model_rf.joblib')
    
    # Load the saved column list
    model_columns = joblib.load('model_columns.joblib')
except FileNotFoundError:
    st.error("Error: Model or column file not found. Please run the Jupyter notebook to export 'churn_model_gb.joblib' and 'model_columns.joblib'.")
    st.stop()
except Exception as e:
    st.error(f"An error occurred while loading files: {e}")
    st.stop()

# --- Page Configuration ---
st.set_page_config(
    page_title="Telco Churn Predictor",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Dark Theme CSS ---
st.markdown("""
<style>
/* Main app background */
[data-testid="stAppViewContainer"] > .main {
    background-color: #0E1117; /* Streamlit dark bg */
}
/* Main content area */
[data-testid="stBlockContainer"] {
    background-color: #1a1a1a; /* Darker card background */
    border-radius: 10px;
    padding: 2rem;
}
/* Text color */
.stApp, .stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp label, .stMarkdown {
    color: #FAFAFA; /* Off-white text */
}
/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #1a1a1a;
    border-right: 1px solid #262730;
}
/* Title */
h1 {
    color: #4CAF50; /* Green accent */
    text-align: center;
}
/* Button */
div.stButton > button:first-child {
    background: linear-gradient(to right, #4CAF50, #2E7D32);
    color: white;
    font-size: 1.1rem;
    font-weight: bold;
    border-radius: 8px;
    padding: 12px 0;
    width: 100%;
    border: none;
    transition: all 0.3s ease;
}
div.stButton > button:first-child:hover {
    filter: brightness(1.2);
    box-shadow: 0 4px 15px rgba(76, 175, 80, 0.4);
}
/* Result Boxes */
.result-box {
    padding: 20px;
    border-radius: 10px;
    text-align: center;
    margin-top: 20px;
    border-width: 2px;
    border-style: solid;
}
.result-churn {
    background-color: #3e2723; /* Dark red bg */
    border-color: #ef5350; /* Red border */
    color: #ef5350; /* Red text */
}
.result-no-churn {
    background-color: #1b5e20; /* Dark green bg */
    border-color: #66bb6a; /* Green border */
    color: #66bb6a; /* Green text */
}
.result-box h2 {
    font-size: 2rem;
    font-weight: bold;
    margin-bottom: 10px;
    color: white; /* Override for result box */
}
.result-box p {
    font-size: 1.2rem;
    color: #FAFAFA; /* Override for result box */
}
</style>
""", unsafe_allow_html=True)

# --- App Title ---
st.title("📞 Telco Customer Churn Predictor")

# --- Model Selection in Sidebar ---
st.sidebar.header("Configuration")
model_choice = st.sidebar.selectbox(
    "Choose a Prediction Model:",
    ("Gradient Boosting", "Random Forest", "Decision Tree")
)

model_map = {
    "Gradient Boosting": model_gb,
    "Random Forest": model_rf,
    "Decision Tree": model_dt
}
model = model_map[model_choice]

# --- Input Features ---
st.sidebar.header("Customer Details")
st.sidebar.markdown("Enter the customer's information below.")

# Create columns for inputs
col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("Demographics")
    gender = st.selectbox("Gender", ("Male", "Female"))
    SeniorCitizen = st.selectbox("Senior Citizen", (0, 1), format_func=lambda x: "Yes" if x == 1 else "No")
    Partner = st.selectbox("Has Partner", ("Yes", "No"))
    Dependents = st.selectbox("Has Dependents", ("Yes", "No"))

with col2:
    st.subheader("Account Details")
    tenure = st.slider("Tenure (Months)", 0, 72, 12)
    Contract = st.selectbox("Contract", ("Month-to-month", "One year", "Two year"))
    PaperlessBilling = st.selectbox("Paperless Billing", ("Yes", "No"))
    PaymentMethod = st.selectbox("Payment Method", ("Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"))
    MonthlyCharges = st.slider("Monthly Charges ($)", 18.0, 120.0, 70.0, 0.05)
    TotalCharges = st.number_input("Total Charges ($)", min_value=0.0, value=1500.0, step=50.0)

with col3:
    st.subheader("Subscribed Services")
    PhoneService = st.selectbox("Phone Service", ("Yes", "No"))
    MultipleLines = st.selectbox("Multiple Lines", ("Yes", "No", "No phone service"))
    InternetService = st.selectbox("Internet Service", ("DSL", "Fiber optic", "No"))
    OnlineSecurity = st.selectbox("Online Security", ("Yes", "No", "No internet service"))
    OnlineBackup = st.selectbox("Online Backup", ("Yes", "No", "No internet service"))
    DeviceProtection = st.selectbox("Device Protection", ("Yes", "No", "No internet service"))
    TechSupport = st.selectbox("Tech Support", ("Yes", "No", "No internet service"))
    StreamingTV = st.selectbox("Streaming TV", ("Yes", "No", "No internet service"))
    StreamingMovies = st.selectbox("Streaming Movies", ("Yes", "No", "No internet service"))

# --- Preprocessing and Prediction Logic ---

def preprocess_input(data):
    """
    Converts raw user input into a processed DataFrame
    that matches the model's training data.
    """
    # Create a DataFrame from the single dictionary
    df = pd.DataFrame([data])

    # Convert binary 'Yes'/'No' to 1/0
    # Note: SeniorCitizen is already 0/1
    binary_cols = ['Partner', 'Dependents', 'PhoneService', 'PaperlessBilling']
    for col in binary_cols:
        df[col] = df[col].map({'Yes': 1, 'No': 0})

    # Convert gender
    df['gender'] = df['gender'].map({'Male': 1, 'Female': 0})

    # Perform one-hot encoding
    df = pd.get_dummies(df) 
    
    # Reindex the DataFrame to match the model's training columns
    # This is the most critical step!
    # 'model_columns' was loaded from the joblib file
    # It adds any missing columns (with 0) and drops any new ones.
    df = df.reindex(columns=model_columns, fill_value=0)
    
    return df

# --- Prediction Button ---
st.markdown("---")
if st.button("Predict Churn"):
    
    # 1. Collect all inputs into a dictionary
    raw_input_data = {
        'gender': gender,
        'SeniorCitizen': SeniorCitizen,
        'Partner': Partner,
        'Dependents': Dependents,
        'tenure': tenure,
        'PhoneService': PhoneService,
        'MultipleLines': MultipleLines,
        'InternetService': InternetService,
        'OnlineSecurity': OnlineSecurity,
        'OnlineBackup': OnlineBackup,
        'DeviceProtection': DeviceProtection,
        'TechSupport': TechSupport,
        'StreamingTV': StreamingTV,
        'StreamingMovies': StreamingMovies,
        'Contract': Contract,
        'PaperlessBilling': PaperlessBilling,
        'PaymentMethod': PaymentMethod,
        'MonthlyCharges': MonthlyCharges,
        'TotalCharges': TotalCharges
    }
    
    # 2. Preprocess the data
    processed_input = preprocess_input(raw_input_data)
    
    # 3. Make prediction
    prediction = model.predict(processed_input)
    probability = model.predict_proba(processed_input)
    
    # 4. Display result
    churn_prob = probability[0][1] * 100
    no_churn_prob = probability[0][0] * 100
    
    if prediction[0] == 1:
        st.markdown(f"""
        <div class="result-box result-churn">
            <h2>Prediction: <span style="color: #ef5350;">CHURN</span></h2>
            <p>There is a <strong>{churn_prob:.2f}%</strong> probability this customer will churn.</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="result-box result-no-churn">
            <h2>Prediction: <span style="color: #66bb6a;">STAY</span></h2>
            <p>There is a <strong>{no_churn_prob:.2f}%</strong> probability this customer will stay.</p>
        </div>
        """, unsafe_allow_html=True)
