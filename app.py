import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================
st.set_page_config(
    page_title="AgriSense | Smart Agriculture",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "crop_model.pkl"

DEFAULT_FEATURES = [
    "N", "P", "K", "temperature", "humidity", "ph", "rainfall"
]

# =========================================================
# 2. CUSTOM DESIGN
#    Native Streamlit components are used for content cards,
#    so HTML tags will not accidentally appear as page text.
# =========================================================
st.markdown("""
<style>
.stApp {
    background-color: #F5F4E9;
    color: #26372C;
}
.block-container {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}
h1, h2, h3, h4 {
    color: #123D2A;
    font-weight: 800;
}
p, label, li {
    color: #26372C;
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #123D2A, #0B2C1D);
}
[data-testid="stSidebar"] * {
    color: #FFFFFF;
}
.hero {
    background: linear-gradient(120deg, #123D2A, #247548);
    padding: 34px 38px;
    border-radius: 20px;
    margin-bottom: 25px;
    box-shadow: 0 8px 25px rgba(18,61,42,0.12);
}
.hero h1 {
    color: #FFFFFF !important;
    font-size: 36px !important;
    margin-bottom: 8px;
}
.hero p {
    color: #E8F3E9 !important;
    font-size: 16px;
    margin-bottom: 0;
}
.section-heading {
    background: #E6EFDF;
    border-left: 5px solid #279653;
    padding: 13px 17px;
    border-radius: 8px;
    color: #123D2A;
    font-weight: 800;
    font-size: 18px;
    margin: 22px 0 16px 0;
}
div[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E0E9D9;
    border-radius: 14px;
    padding: 16px;
}
[data-testid="stMetricLabel"] {
    color: #607467 !important;
}
[data-testid="stMetricValue"] {
    color: #176B3A !important;
    font-weight: 800;
}
div[data-baseweb="input"] {
    background: #FFFFFF;
    border-radius: 9px;
}
div[data-baseweb="input"] input {
    color: #123D2A;
    font-size: 16px;
    font-weight: 600;
}
[data-testid="stWidgetLabel"] p {
    color: #123D2A;
    font-weight: 700;
}
.stButton > button {
    background: linear-gradient(90deg, #176B3A, #279653);
    color: #FFFFFF;
    border: 0;
    border-radius: 11px;
    min-height: 48px;
    font-weight: 800;
}
.stButton > button:hover {
    background: #123D2A;
    color: #FFFFFF;
}
[data-testid="stDataFrame"] {
    border: 1px solid #DCE8D8;
    border-radius: 12px;
}
[data-testid="stExpander"] {
    background: #FFFFFF;
    border: 1px solid #E0E9D9;
    border-radius: 12px;
}
.footer {
    text-align: center;
    padding: 15px;
    color: #607467;
    font-size: 13px;
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. LOAD TRAINED MODEL
# =========================================================
@st.cache_resource
def load_model(model_path_string):
    model_path = Path(model_path_string)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path.name}. "
            "Keep crop_model.pkl in the same folder as app.py."
        )

    saved_data = joblib.load(model_path)

    if isinstance(saved_data, dict):
        if "model" not in saved_data:
            raise KeyError(
                "The saved dictionary must contain a 'model' key."
            )

        loaded_model = saved_data["model"]
        loaded_name = saved_data.get(
            "model_name", type(loaded_model).__name__
        )
        loaded_features = saved_data.get("features")

    else:
        loaded_model = saved_data
        loaded_name = type(loaded_model).__name__
        loaded_features = None

    # Prefer the feature order recorded by the estimator.
    if loaded_features is None:
        loaded_features = getattr(
            loaded_model, "feature_names_in_", DEFAULT_FEATURES
        )

    return loaded_model, str(loaded_name), list(loaded_features)


try:
    model, model_name, features = load_model(str(MODEL_PATH))
    model_error = None
except Exception as exc:
    model = None
    model_name = "Unavailable"
    features = DEFAULT_FEATURES.copy()
    model_error = str(exc)


# =========================================================
# 4. SIDEBAR
# =========================================================
with st.sidebar:
    st.markdown("# 🌿 AgriSense")
    st.caption("SMART AGRICULTURE PLATFORM")
    st.divider()

    page = st.radio(
        "MAIN MENU",
        ["Dashboard", "Crop Prediction", "About Project"]
    )

    st.divider()
    st.markdown("### ⚙️ System Status")

    if model is not None:
        st.success("Model Connected")
    else:
        st.error("Model Not Connected")

    st.markdown("### 🧠 Technologies")
    st.markdown(
        "- Python\n"
        "- Streamlit\n"
        "- Pandas\n"
        "- Scikit-learn\n"
        "- Machine Learning"
    )
    st.divider()
    st.caption("AgriSense v1.0")


# =========================================================
# 5. DASHBOARD
# =========================================================
if page == "Dashboard":
    st.markdown("""
    <div class="hero">
        <h1>🌿 Welcome to AgriSense</h1>
        <p>
            Intelligent Crop Recommendation System.
            Discover suitable crops using soil and climate data
            with the power of Machine Learning.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Platform Overview")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Input Parameters", "07")
    with col2:
        st.metric("Prediction Engine", "ML Based")
    with col3:
        st.metric(
            "Model Status",
            "Active" if model is not None else "Offline"
        )

    st.markdown(
        '<div class="section-heading">🌱 About the Platform</div>',
        unsafe_allow_html=True
    )

    with st.container(border=True):
        st.subheader("🌱 Smart Decisions for Better Agriculture")
        st.write(
            "AgriSense helps users identify suitable crops based on "
            "soil nutrient values and environmental conditions."
        )
        st.markdown("**What you can do:**")
        left, right = st.columns(2)
        with left:
            st.write("🌱 Analyse soil nutrients")
            st.write("🌦️ Evaluate weather conditions")
        with right:
            st.write("🌾 Predict a suitable crop")
            st.write("📊 View prediction details")

    st.info("Select **Crop Prediction** from the sidebar to begin.")

    if model_error:
        st.error(f"Model Error: {model_error}")


# =========================================================
# 6. CROP PREDICTION
# =========================================================
elif page == "Crop Prediction":
    st.markdown("""
    <div class="hero">
        <h1>🌾 Crop Recommendation</h1>
        <p>
            Enter your soil and environmental values
            to generate a machine learning prediction.
        </p>
    </div>
    """, unsafe_allow_html=True)

    if model is None:
        st.error(f"Model loading failed: {model_error}")
        st.info(
            "Place the trained crop_model.pkl file in the same folder "
            "as app.py, then restart the application."
        )
        st.stop()

    st.markdown(
        '<div class="section-heading">01 | Soil Nutrients</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        nitrogen = st.number_input(
            "Nitrogen (N)", 0.0, 200.0, 90.0, 1.0,
            key="nitrogen", help="Nitrogen content in soil."
        )
    with c2:
        phosphorus = st.number_input(
            "Phosphorus (P)", 0.0, 200.0, 42.0, 1.0,
            key="phosphorus", help="Phosphorus content in soil."
        )
    with c3:
        potassium = st.number_input(
            "Potassium (K)", 0.0, 250.0, 43.0, 1.0,
            key="potassium", help="Potassium content in soil."
        )

    st.markdown(
        '<div class="section-heading">02 | Environmental Conditions</div>',
        unsafe_allow_html=True
    )

    c4, c5 = st.columns(2)
    with c4:
        temperature = st.number_input(
            "Temperature (°C)", 0.0, 60.0, 25.0, 0.1,
            key="temperature"
        )
        humidity = st.number_input(
            "Humidity (%)", 0.0, 100.0, 80.0, 0.1,
            key="humidity"
        )
    with c5:
        ph = st.number_input(
            "Soil pH", 0.0, 14.0, 6.5, 0.1,
            key="ph"
        )
        rainfall = st.number_input(
            "Rainfall (mm)", 0.0, 500.0, 100.0, 0.1,
            key="rainfall"
        )

    st.divider()

    if st.button(
        "🌱 GENERATE CROP RECOMMENDATION",
        use_container_width=True
    ):
        entered_values = {
            "n": nitrogen,
            "p": phosphorus,
            "k": potassium,
            "temperature": temperature,
            "humidity": humidity,
            "ph": ph,
            "rainfall": rainfall
        }

        try:
            # Preserve the exact feature names and order expected by model.
            row = {}
            for feature in features:
                feature_key = str(feature).strip().lower()
                if feature_key not in entered_values:
                    raise ValueError(
                        f"Unsupported model feature: {feature}. "
                        "Expected N, P, K, temperature, humidity, ph, rainfall."
                    )
                row[feature] = entered_values[feature_key]

            input_df = pd.DataFrame([row], columns=features)

            prediction = model.predict(input_df)[0]
            crop_name = str(prediction).replace("_", " ").title()

            st.markdown(
                '<div class="section-heading">03 | Prediction Result</div>',
                unsafe_allow_html=True
            )

            with st.container(border=True):
                st.markdown(
                    "<h1 style='text-align:center;'>🌾</h1>",
                    unsafe_allow_html=True
                )
                st.markdown(
                    "<p style='text-align:center; color:#607467; "
                    "font-weight:700;'>YOUR RECOMMENDED CROP</p>",
                    unsafe_allow_html=True
                )
                st.markdown(
                    f"<h2 style='text-align:center; color:#176B3A;'>"
                    f"{crop_name}</h2>",
                    unsafe_allow_html=True
                )
                st.caption(
                    "Generated by your trained machine learning model."
                )

            result1, result2 = st.columns(2)
            with result1:
                st.metric("Recommended Crop", crop_name)

            with result2:
                if hasattr(model, "predict_proba"):
                    probabilities = model.predict_proba(input_df)[0]
                    confidence = float(max(probabilities)) * 100
                    st.metric(
                        "Prediction Confidence",
                        f"{confidence:.2f}%"
                    )
                    st.progress(min(max(confidence / 100, 0.0), 1.0))
                else:
                    st.metric("Prediction Confidence", "Not available")

            with st.expander("📊 View Input Parameters"):
                st.dataframe(
                    input_df,
                    use_container_width=True,
                    hide_index=True
                )

            st.caption(
                "Note: Model confidence is not a guarantee of crop success. "
                "Actual suitability also depends on local conditions, "
                "season and farming practices."
            )

        except Exception as exc:
            st.error(f"Prediction Error: {exc}")
            st.info(
                "Check that the model was trained with the seven expected "
                "input features and that its preprocessing is included "
                "in the saved model pipeline."
            )


# =========================================================
# 7. ABOUT PROJECT
# =========================================================
elif page == "About Project":
    st.markdown("""
    <div class="hero">
        <h1>About AgriSense</h1>
        <p>Technology-driven solutions for smarter farming.</p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Project Objective")
    st.write(
        "AgriSense is a Machine Learning based Crop Recommendation System. "
        "It uses soil nutrient information and environmental parameters "
        "to predict a suitable crop."
    )

    st.subheader("Input Parameters")
    parameter_data = pd.DataFrame({
        "Parameter": [
            "Nitrogen", "Phosphorus", "Potassium", "Temperature",
            "Humidity", "Soil pH", "Rainfall"
        ],
        "Description": [
            "Nitrogen content in soil",
            "Phosphorus content in soil",
            "Potassium content in soil",
            "Environmental temperature",
            "Atmospheric humidity",
            "Soil acidity or alkalinity",
            "Rainfall amount"
        ]
    })
    st.dataframe(
        parameter_data,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Model Information")
    st.write(f"**Model:** {model_name}")
    st.write(
        "The system uses a trained machine learning model "
        "to generate crop recommendations."
    )

    if model_error:
        st.error(f"Model loading issue: {model_error}")

    st.warning(
        "Predictions are based on training data. Actual crop suitability "
        "also depends on local conditions, season and farming practices."
    )


# =========================================================
# 8. FOOTER
# =========================================================
st.divider()
st.markdown(
    "<div class='footer'>🌿 AgriSense | Smart Crop Recommendation System"
    "<br>Built with Python, Streamlit and Machine Learning</div>",
    unsafe_allow_html=True
)
