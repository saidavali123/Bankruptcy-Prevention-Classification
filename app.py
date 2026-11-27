
import streamlit as st
import pandas as pd
import joblib
import os

# ------------------------------------------------
# PAGE CONFIGURATION
# ------------------------------------------------

st.set_page_config(
    page_title="Bankruptcy Prevention System",
    page_icon="📊",
    layout="wide"
)

# ------------------------------------------------
# LOAD MODEL
# ------------------------------------------------

MODEL_PATH = "bankruptcy_model.pkl"

if not os.path.exists(MODEL_PATH):
    st.error("Model file not found. Please save the trained model first.")
    st.stop()

model = joblib.load(MODEL_PATH)

# ------------------------------------------------
# CUSTOM DESIGN
# ------------------------------------------------

st.markdown("""
<style>

.main {
    background-color: #f7f9fc;
}

.block-container {
    padding-top: 2rem;
}

h1, h2, h3 {
    color: #17365d;
}

div[data-testid="stMetric"] {
    background-color: #ffffff;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #e5eaf1;
}

</style>
""", unsafe_allow_html=True)

# ------------------------------------------------
# SIDEBAR NAVIGATION
# ------------------------------------------------

st.sidebar.title("🏢 Bankruptcy Prevention")

st.sidebar.write("Machine Learning Classification System")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Prediction",
        "Model Performance",
        "About Project",
        "How It Works"
    ]
)

st.sidebar.divider()

st.sidebar.caption(
    "Bankruptcy Prevention Classification Project"
)

# ------------------------------------------------
# HOME PAGE
# ------------------------------------------------

if page == "Home":

    st.title("Bankruptcy Prevention System")

    st.subheader(
        "Machine Learning Based Company Risk Prediction"
    )

    st.write(
        "An intelligent classification application that analyzes "
        "business-related risk factors and predicts whether a company "
        "is classified as bankrupt or non-bankrupt."
    )

    st.divider()

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Dataset Records", "250")

    with col2:
        st.metric("Input Features", "6")

    with col3:
        st.metric("ML Algorithms", "5")

    st.divider()

    st.header("Project Overview")

    st.write("""
    This project uses machine learning classification algorithms
    to identify bankruptcy risk based on six business factors.

    The system compares multiple classification algorithms,
    evaluates their performance, and uses the selected model
    to generate predictions.
    """)

    st.subheader("Main Features")

    col1, col2 = st.columns(2)

    with col1:
        st.info("📊 Model Performance Analysis")
        st.info("🔍 Company Risk Prediction")

    with col2:
        st.info("📈 Classification Metrics")
        st.info("🤖 Random Forest Model")

    if st.button("Go to Prediction"):
        st.session_state["navigation_page"] = "Prediction"
        st.rerun()

# ------------------------------------------------
# PREDICTION PAGE
# ------------------------------------------------

elif page == "Prediction":

    st.title("Company Bankruptcy Prediction")

    st.write(
        "Enter the company's business risk values "
        "to generate a prediction."
    )

    st.divider()

    st.subheader("Enter Company Risk Information")

    col1, col2 = st.columns(2)

    with col1:

        industrial_risk = st.select_slider(
            "Industrial Risk",
            options=[0.0, 0.5, 1.0],
            value=0.5
        )

        management_risk = st.select_slider(
            "Management Risk",
            options=[0.0, 0.5, 1.0],
            value=0.5
        )

        financial_flexibility = st.select_slider(
            "Financial Flexibility",
            options=[0.0, 0.5, 1.0],
            value=0.5
        )

    with col2:

        credibility = st.select_slider(
            "Credibility",
            options=[0.0, 0.5, 1.0],
            value=0.5
        )

        competitiveness = st.select_slider(
            "Competitiveness",
            options=[0.0, 0.5, 1.0],
            value=0.5
        )

        operating_risk = st.select_slider(
            "Operating Risk",
            options=[0.0, 0.5, 1.0],
            value=0.5
        )

    st.caption(
        "Use the dataset scale: 0 = Low, 0.5 = Medium, 1 = High."
    )

    st.divider()

    if st.button("Predict Company Status", type="primary"):

        input_data = pd.DataFrame([{
            "industrial_risk": industrial_risk,
            "management_risk": management_risk,
            "financial_flexibility": financial_flexibility,
            "credibility": credibility,
            "competitiveness": competitiveness,
            "operating_risk": operating_risk
        }])

        prediction = model.predict(input_data)[0]

        st.subheader("Prediction Result")

        if prediction == "bankruptcy":
            st.error("⚠️ Predicted Status: Bankruptcy")
        else:
            st.success("✅ Predicted Status: Non-Bankruptcy")

        st.subheader("Submitted Company Information")

        st.dataframe(
            input_data,
            use_container_width=True
        )

        if hasattr(model, "predict_proba"):

            try:
                probabilities = model.predict_proba(input_data)[0]

                probability_df = pd.DataFrame({
                    "Company Status": model.classes_,
                    "Probability": probabilities
                })

                st.subheader("Prediction Probability")

                st.bar_chart(
                    probability_df.set_index("Company Status")
                )

                st.dataframe(
                    probability_df.style.format({
                        "Probability": "{:.2%}"
                    }),
                    use_container_width=True
                )

            except (AttributeError, ValueError):
                st.info("Probability estimates are unavailable.")

        st.caption(
            "This is a machine learning prediction, not a guarantee "
            "of a company's actual financial condition."
        )

# ------------------------------------------------
# MODEL PERFORMANCE PAGE
# ------------------------------------------------

elif page == "Model Performance":

    st.title("Model Performance Dashboard")

    st.write(
        "Compare the five classification algorithms "
        "using testing and cross-validation results."
    )

    st.divider()

    if os.path.exists("model_performance.csv"):

        performance = pd.read_csv("model_performance.csv")

        best_accuracy = performance["Accuracy"].max()

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Highest Test Accuracy",
                f"{best_accuracy * 100:.2f}%"
            )

        with col2:
            st.metric(
                "Models Compared",
                len(performance)
            )

        with col3:
            st.metric(
                "Selected Model",
                type(model).__name__
            )

        st.subheader("Testing Performance")

        st.dataframe(
            performance.style.format({
                "Accuracy": "{:.2%}",
                "Precision": "{:.2%}",
                "Recall": "{:.2%}",
                "F1 Score": "{:.2%}"
            }),
            use_container_width=True
        )

        st.subheader("Accuracy Comparison")

        st.bar_chart(
            performance.set_index("Model")[["Accuracy"]]
        )

        st.subheader("All Evaluation Metrics")

        st.bar_chart(
            performance.set_index("Model")[
                ["Accuracy", "Precision", "Recall", "F1 Score"]
            ]
        )

    else:
        st.warning(
            "model_performance.csv not found. "
            "Run Jupyter Cell 47 first."
        )

    st.divider()

    if os.path.exists("cross_validation_results.csv"):

        cv_results = pd.read_csv(
            "cross_validation_results.csv"
        )

        st.subheader("Five-Fold Cross-Validation Results")

        st.dataframe(
            cv_results.style.format({
                "CV Accuracy": "{:.2%}",
                "CV Precision": "{:.2%}",
                "CV Recall": "{:.2%}",
                "CV F1 Score": "{:.2%}"
            }),
            use_container_width=True
        )

        st.subheader("Cross-Validation F1 Score")

        st.bar_chart(
            cv_results.set_index("Model")[["CV F1 Score"]]
        )

    else:
        st.warning("Cross-validation results file not found.")

# ------------------------------------------------
# ABOUT PROJECT PAGE
# ------------------------------------------------

elif page == "About Project":

    st.title("About the Project")

    st.subheader(
        "Bankruptcy Prevention Classification Using Machine Learning"
    )

    st.write("""
    The Bankruptcy Prevention Classification project aims to predict
    whether a company is likely to be classified as bankrupt or
    non-bankrupt by analyzing important business-related factors.

    The dataset contains 250 company records and six input features.
    Five machine learning classification algorithms are implemented
    and compared using different evaluation metrics.

    The selected model is integrated into a Streamlit application
    to provide an interactive company bankruptcy prediction system.
    """)

    st.divider()

    st.header("Project Objective")

    st.write("""
    To develop a machine learning classification system that
    identifies bankruptcy-related patterns using business risk factors.
    """)

    st.header("Dataset Information")

    dataset_info = pd.DataFrame({
        "Feature": [
            "Industrial Risk",
            "Management Risk",
            "Financial Flexibility",
            "Credibility",
            "Competitiveness",
            "Operating Risk"
        ],
        "Description": [
            "Risk related to the industry",
            "Risk related to management",
            "Company financial flexibility",
            "Company credibility",
            "Company competitiveness",
            "Risk related to business operations"
        ]
    })

    st.dataframe(
        dataset_info,
        use_container_width=True,
        hide_index=True
    )

    st.write(
        "**Target Variable:** class "
        "(bankruptcy / non-bankruptcy)"
    )

    st.divider()

    st.header("Machine Learning Algorithms")

    st.write("""
    1. Logistic Regression
    2. Decision Tree
    3. Random Forest
    4. Support Vector Machine
    5. Gaussian Naive Bayes
    """)

    st.header("Technologies Used")

    st.write("""
    - Python
    - Pandas and NumPy
    - Matplotlib and Seaborn
    - Scikit-learn
    - Joblib
    - Jupyter Notebook
    - Streamlit
    """)

# ------------------------------------------------
# HOW IT WORKS PAGE
# ------------------------------------------------

elif page == "How It Works":

    st.title("How the System Works")

    st.write(
        "The application follows these steps to generate "
        "a company bankruptcy prediction."
    )

    st.divider()

    st.subheader("Step 1 – Input Collection")

    st.write(
        "The user enters six business-related risk factors."
    )

    st.subheader("Step 2 – Data Processing")

    st.write(
        "The input values are organized into a Pandas DataFrame "
        "using the same feature names used during model training."
    )

    st.subheader("Step 3 – Model Prediction")

    st.write(
        "The saved Random Forest model processes the input "
        "and predicts the company status."
    )

    st.subheader("Step 4 – Result Display")

    st.write(
        "The application displays the predicted class and "
        "estimated class probabilities when supported by the model."
    )

    st.subheader("Step 5 – Model Evaluation")

    st.write(
        "The model's performance is presented through accuracy, "
        "precision, recall, F1 score, and cross-validation results."
    )

    st.divider()

    st.info(
        "The application is designed as a machine learning "
        "demonstration and should not replace professional "
        "financial assessment."
    )

# ------------------------------------------------
# FOOTER
# ------------------------------------------------

st.sidebar.divider()

st.sidebar.caption(
    "Bankruptcy Prevention Classification | Python + Machine Learning"
)
