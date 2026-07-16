"""
Customer Segmentation Tool
--------------------------------
A Streamlit app for marketers: enter a customer's profile, and the app
predicts which behavioral segment they belong to (via a pre-trained
KMeans model), then shows where they land on a 2D map of the existing
customer base.

Run with:  streamlit run app3.py

Required files in the same folder:
    kmeans_model3.pkl          -> trained KMeans model
    scaler3.pkl                -> fitted StandardScaler
    pca3.pkl                   -> fitted PCA (2 components)
    feature_columns3.pkl       -> ordered list of feature names used in training
    train_pca_points3.pkl      -> 2D PCA coordinates of the training customers
    train_cluster_labels3.pkl  -> cluster label for each training customer
"""

import os
import joblib
import numpy as np
import streamlit as st
import plotly.graph_objects as go

st.set_page_config(page_title="CuStation AI", page_icon="🛍️", layout="wide")

# Resolve all asset paths relative to this script's own location, not the
# current working directory Streamlit happened to be launched from.
APP_DIR = os.path.dirname(os.path.abspath(__file__))

# --------------------------------------------------------------------------
# CLUSTER PROFILES
# --------------------------------------------------------------------------
CLUSTER_INFO = {
    0: {
        "name": "Premium Big Spender",
        "color": "#2563EB",
        "description": (
            "High income, minimal deal-seeking, and by far the highest spend across "
            "every product category. Responds best to campaigns and prefers catalog "
            "and in-store purchasing."
        ),
        "tips": [
            "Prioritize for premium/exclusive product launches and loyalty perks.",
            "Low price-sensitivity — discounting is unnecessary and may erode margin.",
            "Catalog and in-store channels convert well; keep investing there.",
        ],
    },
    1: {
        "name": "Budget-Conscious Browser",
        "color": "#EAB308",
        "description": (
            "Lowest income, frequently has young children, browses the most but "
            "converts the least across every channel. Lowest response to campaigns."
        ),
        "tips": [
            "High web traffic with low conversion suggests a pricing or trust barrier — consider entry-level offers.",
            "Test smaller basket promotions rather than broad discounts.",
            "Re-engagement campaigns may need a different channel than past efforts.",
        ],
    },
    2: {
        "name": "Value-Driven Family Shopper",
        "color": "#16A34A",
        "description": (
            "Middle income, often has teenagers at home, and shows solid spend "
            "especially on wine and meat. Uses deals more than any other segment "
            "and is the most active web purchaser."
        ),
        "tips": [
            "Highly responsive to deals — well suited for targeted discount campaigns.",
            "Web is their preferred purchase channel; prioritize digital offers.",
            "Bundle promotions may perform well given their broader category spend.",
        ],
    },
}

FEATURE_LABELS = {
    "Income": "Annual Household Income ($)",
    "Kidhome": "Children at Home",
    "Teenhome": "Teenagers at Home",
    "Recency": "Days Since Last Purchase",
    "MntWines": "Wine Spend (last 2 years, $)",
    "MntFruits": "Fruit Spend (last 2 years, $)",
    "MntMeatProducts": "Meat Product Spend (last 2 years, $)",
    "MntFishProducts": "Fish Product Spend (last 2 years, $)",
    "MntSweetProducts": "Sweet Product Spend (last 2 years, $)",
    "MntGoldProds": "Gold Product Spend (last 2 years, $)",
    "NumDealsPurchases": "Purchases Made With a Discount",
    "NumWebPurchases": "Purchases via Website",
    "NumCatalogPurchases": "Purchases via Catalog",
    "NumStorePurchases": "Purchases In-Store",
    "NumWebVisitsMonth": "Website Visits Last Month",
    "Complain": "Complained in Last 2 Years?",
    "Response": "Responded to Last Campaign?",
}


# --------------------------------------------------------------------------
# ASSET LOADING
# --------------------------------------------------------------------------
@st.cache_resource
def load_assets():
    model = joblib.load(os.path.join(APP_DIR, "kmeans_model3.pkl"))
    scaler = joblib.load(os.path.join(APP_DIR, "scaler3.pkl"))
    pca = joblib.load(os.path.join(APP_DIR, "pca3.pkl"))
    feature_columns = joblib.load(os.path.join(APP_DIR, "feature_columns3.pkl"))
    train_pca_points = joblib.load(os.path.join(APP_DIR, "train_pca_points3.pkl"))
    train_cluster_labels = joblib.load(os.path.join(APP_DIR, "train_cluster_labels3.pkl"))
    return model, scaler, pca, feature_columns, train_pca_points, train_cluster_labels


# --------------------------------------------------------------------------
# INPUT FORM
# --------------------------------------------------------------------------
def customer_input_form(feature_columns):
    st.subheader("👤 Customer Profile")
    col1, col2, col3 = st.columns(3)
    with col1:
        income = st.number_input(FEATURE_LABELS["Income"], min_value=0, value=50000, step=1000)
        kidhome = st.number_input(FEATURE_LABELS["Kidhome"], min_value=0, max_value=5, value=0)
        teenhome = st.number_input(FEATURE_LABELS["Teenhome"], min_value=0, max_value=5, value=0)
    with col2:
        recency = st.number_input(FEATURE_LABELS["Recency"], min_value=0, max_value=365, value=30)
        web_visits = st.number_input(FEATURE_LABELS["NumWebVisitsMonth"], min_value=0, max_value=30, value=4)
    with col3:
        complain = st.selectbox(FEATURE_LABELS["Complain"], ["No", "Yes"])
        response = st.selectbox(FEATURE_LABELS["Response"], ["No", "Yes"])

    st.subheader("🛒 Spend in the Last 2 Years")
    col1, col2, col3 = st.columns(3)
    with col1:
        wines = st.number_input(FEATURE_LABELS["MntWines"], min_value=0, value=100)
        fruits = st.number_input(FEATURE_LABELS["MntFruits"], min_value=0, value=20)
    with col2:
        meat = st.number_input(FEATURE_LABELS["MntMeatProducts"], min_value=0, value=100)
        fish = st.number_input(FEATURE_LABELS["MntFishProducts"], min_value=0, value=20)
    with col3:
        sweets = st.number_input(FEATURE_LABELS["MntSweetProducts"], min_value=0, value=20)
        gold = st.number_input(FEATURE_LABELS["MntGoldProds"], min_value=0, value=40)

    st.subheader("🧾 Purchase Channel Behavior")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        deals = st.number_input(FEATURE_LABELS["NumDealsPurchases"], min_value=0, value=2)
    with col2:
        web_purchases = st.number_input(FEATURE_LABELS["NumWebPurchases"], min_value=0, value=4)
    with col3:
        catalog = st.number_input(FEATURE_LABELS["NumCatalogPurchases"], min_value=0, value=2)
    with col4:
        store = st.number_input(FEATURE_LABELS["NumStorePurchases"], min_value=0, value=5)

    raw_values = {
        "Income": income,
        "Kidhome": kidhome,
        "Teenhome": teenhome,
        "Recency": recency,
        "MntWines": wines,
        "MntFruits": fruits,
        "MntMeatProducts": meat,
        "MntFishProducts": fish,
        "MntSweetProducts": sweets,
        "MntGoldProds": gold,
        "NumDealsPurchases": deals,
        "NumWebPurchases": web_purchases,
        "NumCatalogPurchases": catalog,
        "NumStorePurchases": store,
        "NumWebVisitsMonth": web_visits,
        "Complain": 1 if complain == "Yes" else 0,
        "Response": 1 if response == "Yes" else 0,
    }
    # Preserve the exact column order the model was trained on
    return [raw_values[col] for col in feature_columns]


# --------------------------------------------------------------------------
# SCATTER PLOT
# --------------------------------------------------------------------------
def segment_scatter(train_pca_points, train_cluster_labels, new_point, new_cluster):
    fig = go.Figure()

    for cluster_id, info in CLUSTER_INFO.items():
        mask = train_cluster_labels == cluster_id
        fig.add_trace(go.Scatter(
            x=train_pca_points[mask, 0],
            y=train_pca_points[mask, 1],
            mode="markers",
            name=info["name"],
            marker=dict(color=info["color"], size=6, opacity=0.5),
        ))

    fig.add_trace(go.Scatter(
        x=[new_point[0]],
        y=[new_point[1]],
        mode="markers+text",
        name="This Customer",
        marker=dict(color="#DC2626", size=20, symbol="star",
                    line=dict(color="white", width=2)),
        text=["You are here"],
        textposition="top center",
    ))

    fig.update_layout(
        title="Customer Landscape (PCA Projection)",
        xaxis_title="Principal Component 1",
        yaxis_title="Principal Component 2",
        height=520,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(t=60, b=40, l=40, r=20),
    )
    return fig


# --------------------------------------------------------------------------
# BACKGROUND STYLING — colorful gradient + falling shopping bags
# --------------------------------------------------------------------------
def apply_background_style():
    st.markdown("""
    <style>
    .stApp {
        background: #16324F;
        overflow: hidden;
    }
    h1, h2, h3, p, label, span, div {
        color: white;
    }
    .shopping-bag {
        position: fixed;
        top: -80px;
        font-size: 32px;
        animation: fallBag 11s infinite ease-in;
        z-index: 0;
    }
    @keyframes fallBag {
        0%   { transform: translateY(0) rotate(-10deg); opacity: 0; }
        8%   { opacity: 0.9; }
        100% { transform: translateY(115vh) rotate(15deg); opacity: 0; }
    }
    .shopping-bag:nth-child(1) { left: 8%;  font-size: 30px; animation-duration: 10s; animation-delay: 0s; }
    .shopping-bag:nth-child(2) { left: 22%; font-size: 22px; animation-duration: 8s;  animation-delay: 2s; }
    .shopping-bag:nth-child(3) { left: 38%; font-size: 36px; animation-duration: 13s; animation-delay: 1s; }
    .shopping-bag:nth-child(4) { left: 52%; font-size: 26px; animation-duration: 9s;  animation-delay: 3.5s; }
    .shopping-bag:nth-child(5) { left: 66%; font-size: 32px; animation-duration: 12s; animation-delay: 0.5s; }
    .shopping-bag:nth-child(6) { left: 80%; font-size: 24px; animation-duration: 10s; animation-delay: 4s; }
    .shopping-bag:nth-child(7) { left: 14%; font-size: 20px; animation-duration: 7s;  animation-delay: 5s; }
    .shopping-bag:nth-child(8) { left: 90%; font-size: 30px; animation-duration: 11s; animation-delay: 2.5s; }
    .block-container { position: relative; z-index: 1; }

    /* Cards/sections keep readable contrast against the colorful background */
    div[data-testid="stForm"] {
        background: rgba(0, 0, 0, 0.35);
        border-radius: 16px;
        padding: 24px;
        backdrop-filter: blur(6px);
    }
    </style>
    <div class="shopping-bag">🛍️</div>
    <div class="shopping-bag">🛒</div>
    <div class="shopping-bag">🛍️</div>
    <div class="shopping-bag">👜</div>
    <div class="shopping-bag">🛍️</div>
    <div class="shopping-bag">🛒</div>
    <div class="shopping-bag">🛍️</div>
    <div class="shopping-bag">👜</div>
    """, unsafe_allow_html=True)


# --------------------------------------------------------------------------
# MAIN
# --------------------------------------------------------------------------
def main():
    apply_background_style()

    st.markdown("""
    <div style="text-align:center; padding: 10px 0 20px 0;">
        <h1 style="font-size:42px; margin-bottom:4px;">🛍️ CuStation AI</h1>
        <p style="font-size:18px; opacity:0.9; margin-top:0;">Customer Segmentation Tool</p>
    </div>
    """, unsafe_allow_html=True)
    st.write("Enter a customer's profile to identify their behavioral segment and see how they compare to your existing customer base.")

    with st.spinner("Loading model..."):
        model, scaler, pca, feature_columns, train_pca_points, train_cluster_labels = load_assets()

    with st.form("customer_form"):
        ordered_values = customer_input_form(feature_columns)
        submitted = st.form_submit_button("Identify Segment", use_container_width=True)

    if submitted:
        input_array = np.array([ordered_values])
        input_scaled = scaler.transform(input_array)
        cluster = int(model.predict(input_scaled)[0])
        new_point = pca.transform(input_scaled)[0]

        info = CLUSTER_INFO[cluster]

        st.markdown("---")
        st.markdown(f"""
        <div style="background-color:{info['color']}; padding:30px; border-radius:16px; text-align:center;">
            <h2 style="color:white; margin-bottom:8px;">{info['name']}</h2>
            <p style="color:white; max-width:700px; margin:0 auto;">{info['description']}</p>
        </div>
        """, unsafe_allow_html=True)

        col1, col2 = st.columns([2, 1])
        with col1:
            st.plotly_chart(
                segment_scatter(train_pca_points, train_cluster_labels, new_point, cluster),
                use_container_width=True,
            )
        with col2:
            st.markdown("#### 💡 Suggested Actions")
            for tip in info["tips"]:
                st.markdown(f"- {tip}")


if __name__ == "__main__":
    main()

#streamlit run C:\Users\afeefa\PyCharmMiscProject\CuStation\app3.py