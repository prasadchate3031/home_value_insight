from pathlib import Path
import pickle
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Embedded CSS Styling (Cards, Shadows, Hover Effects) ---
st.markdown(
    """
    <style>
        .stApp {
            background: linear-gradient(160deg, #f4f7fb 0%, #e9eff8 100%);
        }

        .hero-card {
            background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
            color: #ffffff;
            padding: 1.75rem 2rem;
            border-radius: 18px;
            box-shadow: 0 14px 30px rgba(15, 23, 42, 0.18);
            margin-bottom: 1.5rem;
            transition: transform 0.2s ease, box-shadow 0.2s ease;
        }
        .hero-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 18px 36px rgba(15, 23, 42, 0.24);
        }
        .hero-card h1 {
            margin: 0 0 0.4rem 0;
            font-size: 2rem;
            font-weight: 700;
            color: #ffffff;
        }
        .hero-card p {
            margin: 0;
            color: #dbeafe;
            font-size: 1rem;
        }

        .panel-card {
            background: #ffffff;
            padding: 1.5rem 1.75rem;
            border-radius: 16px;
            border: 1px solid rgba(15, 23, 42, 0.06);
            box-shadow: 0 10px 25px rgba(15, 23, 42, 0.08);
            transition: box-shadow 0.2s ease;
            margin-bottom: 1.25rem;
        }
        .panel-card:hover {
            box-shadow: 0 14px 32px rgba(15, 23, 42, 0.12);
        }

        .result-card {
            background: #ffffff;
            padding: 1.75rem;
            border-radius: 18px;
            border-left: 6px solid #2563eb;
            box-shadow: 0 14px 32px rgba(37, 99, 235, 0.14);
            transition: transform 0.2s ease, box-shadow 0.2s ease;
        }
        .result-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 18px 38px rgba(37, 99, 235, 0.20);
        }
        .result-label {
            font-size: 0.9rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #64748b;
            font-weight: 600;
            margin-bottom: 0.35rem;
        }
        .result-value {
            font-size: 2.35rem;
            font-weight: 800;
            color: #0f172a;
            line-height: 1.15;
        }
        .result-sub {
            margin-top: 0.5rem;
            color: #475569;
            font-size: 0.95rem;
        }

        div.stButton > button {
            width: 100%;
            background: linear-gradient(135deg, #2563eb 0%, #1d4ed8 100%);
            color: #ffffff;
            border: none;
            border-radius: 12px;
            padding: 0.75rem 1.25rem;
            font-size: 1rem;
            font-weight: 600;
            box-shadow: 0 8px 20px rgba(37, 99, 235, 0.28);
            transition: transform 0.15s ease, box-shadow 0.15s ease;
        }
        div.stButton > button:hover {
            transform: translateY(-1px);
            box-shadow: 0 12px 24px rgba(37, 99, 235, 0.36);
            color: #ffffff;
        }

        [data-testid="stSidebar"] {
            background: #ffffff;
            box-shadow: 4px 0 20px rgba(15, 23, 42, 0.06);
        }
    </style>
    """,
    unsafe_allow_html=True,
)

MODEL_PATH = Path(__file__).parent / "Linear.pkl"

FEATURE_NAMES = [
    "Square_Footage",
    "Num_Bedrooms",
    "Num_Bathrooms",
    "Year_Built",
    "Lot_Size",
    "Garage_Size",
    "Neighborhood_Quality",
]


@st.cache_resource
def load_model(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)


# --- Header ---
st.markdown(
    """
    <div class="hero-card">
        <h1>🏠 Linear House Price Predictor</h1>
        <p>Enter property attributes to estimate value using your deployed <code>Linear.pkl</code> regression model.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Sidebar ---
with st.sidebar:
    st.markdown("### Model Info")
    st.write("**File:** `Linear.pkl`")
    st.write("**Algorithm:** Linear Regression")
    st.write("**Features:** 7")
    currency_symbol = st.selectbox("Display Currency", ["$", "₹", "€", "£"], index=0)
    st.caption("Note: Linear regression outputs raw model units unless your training target was scaled.")

# --- Load Model ---
if not MODEL_PATH.exists():
    st.error(f"Could not find `{MODEL_PATH.name}` in `{MODEL_PATH.parent}`. Place `Linear.pkl` next to `app.py`.")
    st.stop()

try:
    model = load_model(MODEL_PATH)
except Exception as exc:
    st.error(f"Failed to load `Linear.pkl`: {exc}")
    st.stop()

# --- Main Layout ---
left_col, right_col = st.columns([1.35, 1], gap="large")

with left_col:
    st.markdown('<div class="panel-card">', unsafe_allow_html=True)
    st.subheader("Property Specifications")

    r1_c1, r1_c2 = st.columns(2)
    with r1_c1:
        square_footage = st.number_input(
            "Square Footage", min_value=200.0, max_value=25000.0, value=2100.0, step=50.0
        )
        num_bedrooms = st.number_input(
            "Number of Bedrooms", min_value=0, max_value=20, value=3, step=1
        )
        num_bathrooms = st.number_input(
            "Number of Bathrooms", min_value=0.0, max_value=15.0, value=2.0, step=0.5
        )
        year_built = st.number_input(
            "Year Built", min_value=1800, max_value=2026, value=2005, step=1
        )

    with r1_c2:
        lot_size = st.number_input(
            "Lot Size (acres / units)", min_value=0.0, max_value=100.0, value=0.35, step=0.05
        )
        garage_size = st.number_input(
            "Garage Size (cars)", min_value=0, max_value=10, value=2, step=1
        )
        neighborhood_quality = st.slider(
            "Neighborhood Quality (1–10)", min_value=1, max_value=10, value=7
        )

    predict_clicked = st.button("Predict Property Value")
    st.markdown("</div>", unsafe_allow_html=True)

input_df = pd.DataFrame(
    [
        {
            "Square_Footage": square_footage,
            "Num_Bedrooms": num_bedrooms,
            "Num_Bathrooms": num_bathrooms,
            "Year_Built": year_built,
            "Lot_Size": lot_size,
            "Garage_Size": garage_size,
            "Neighborhood_Quality": neighborhood_quality,
        }
    ],
    columns=getattr(model, "feature_names_in_", FEATURE_NAMES),
)

with right_col:
    if predict_clicked:
        prediction = float(model.predict(input_df)[0])
        st.markdown(
            f"""
            <div class="result-card">
                <div class="result-label">Estimated Value</div>
                <div class="result-value">{currency_symbol}{prediction:,.2f}</div>
                <div class="result-sub">Generated from 7 input features using <code>Linear.pkl</code>.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div class="result-card">
                <div class="result-label">Ready to Predict</div>
                <div class="result-value">—</div>
                <div class="result-sub">Adjust the inputs on the left and click <strong>Predict Property Value</strong>.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with st.expander("View Feature Snapshot & Model Coefficients"):
        st.dataframe(input_df, use_container_width=True, hide_index=True)
        if hasattr(model, "coef_"):
            coef_df = pd.DataFrame(
                {
                    "Feature": getattr(model, "feature_names_in_", FEATURE_NAMES),
                    "Coefficient": np.ravel(model.coef_),
                }
            )
            st.dataframe(coef_df, use_container_width=True, hide_index=True)
