"""
app.py – Streamlit Dashboard for Weather Data Mining Project.
Run: streamlit run app.py
"""
import os
import sys
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Project root
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from src.data.loader import load_raw_data, load_config
from src.data.cleaner import DataCleaner
from src.features.builder import FeatureBuilder
from src.mining.clustering import ClusterAnalyzer
from src.mining.anomaly import AnomalyDetector
from src.models.supervised import WeatherClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# ============================================================ #
#  Page config                                                  #
# ============================================================ #
st.set_page_config(
    page_title="Weather Data Mining Dashboard",
    page_icon="🌦️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================ #
#  Load data & config                                           #
# ============================================================ #
@st.cache_data
def load_data():
    config = load_config(os.path.join(PROJECT_ROOT, "configs/params.yaml"))
    raw_path = os.path.join(PROJECT_ROOT, config["paths"]["raw_data"])
    try:
        df = load_raw_data(raw_path)
        return df, config
    except FileNotFoundError:
        return None, config


df, config = load_data()

# ============================================================ #
#  Sidebar                                                      #
# ============================================================ #
st.sidebar.title("🌦️ Weather Mining")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    ["🏠 Overview", "📊 EDA", "⛏️ Mining & Clustering", "🤖 Classification", "📈 Time Series"],
)

if df is None:
    st.error("❌ Data not found! Please download the dataset and place it in `data/raw/weatherHistory.csv`")
    st.stop()

numeric_cols = config["preprocessing"]["numeric_columns"]

# ============================================================ #
#  Page: Overview                                               #
# ============================================================ #
if page == "🏠 Overview":
    st.title("🌦️ Weather Data Mining Dashboard")
    st.markdown("### Final Project – Data Mining")
    st.markdown("---")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Rows", f"{len(df):,}")
    col2.metric("Columns", f"{len(df.columns)}")
    col3.metric("Weather Types", f"{df['Summary'].nunique()}")
    col4.metric("Seasons", f"{df['Season'].nunique()}")

    st.markdown("### Sample Data")
    st.dataframe(df.head(20), use_container_width=True)

    st.markdown("### Descriptive Statistics")
    st.dataframe(df.describe().round(2), use_container_width=True)

    # Show saved results
    st.markdown("### Saved Results")
    tables_dir = os.path.join(PROJECT_ROOT, "outputs/tables")
    if os.path.isdir(tables_dir):
        files = [f for f in os.listdir(tables_dir) if f.endswith((".csv", ".xlsx"))]
        if files:
            for f in files:
                st.markdown(f"- `{f}`")
        else:
            st.info("Run the pipeline first to generate result tables.")

# ============================================================ #
#  Page: EDA                                                    #
# ============================================================ #
elif page == "📊 EDA":
    st.title("📊 Exploratory Data Analysis")

    tab1, tab2, tab3, tab4 = st.tabs(["Distribution", "Correlation", "By Season", "By Weather Type"])

    with tab1:
        st.subheader("Numeric Distributions")
        selected_col = st.selectbox("Select column", numeric_cols)
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.histplot(df, x=selected_col, hue="Summary", kde=True, alpha=0.5, ax=ax)
        ax.set_title(f"Distribution of {selected_col}")
        st.pyplot(fig)
        plt.close()

    with tab2:
        st.subheader("Correlation Heatmap")
        fig, ax = plt.subplots(figsize=(10, 7))
        sns.heatmap(df[numeric_cols].corr(), annot=True, cmap="coolwarm", center=0, fmt=".2f", ax=ax)
        st.pyplot(fig)
        plt.close()

    with tab3:
        st.subheader("Analysis by Season")
        metric_col = st.selectbox("Select metric", numeric_cols, key="season_metric")
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.boxplot(data=df, x="Season", y=metric_col, palette="Set2", ax=ax)
        ax.set_title(f"{metric_col} by Season")
        st.pyplot(fig)
        plt.close()

    with tab4:
        st.subheader("By Weather Type")
        ct = pd.crosstab(df["Season"], df["Summary"], normalize="index") * 100
        fig, ax = plt.subplots(figsize=(8, 4))
        ct.plot(kind="bar", stacked=True, ax=ax, colormap="Set2")
        ax.set_ylabel("Percentage")
        ax.set_title("Weather Type by Season (%)")
        ax.legend(bbox_to_anchor=(1.05, 1))
        st.pyplot(fig)
        plt.close()

# ============================================================ #
#  Page: Mining & Clustering                                    #
# ============================================================ #
elif page == "⛏️ Mining & Clustering":
    st.title("⛏️ Mining & Clustering")

    tab1, tab2, tab3 = st.tabs(["Clustering", "Anomaly Detection", "Saved Rules"])

    with tab1:
        st.subheader("KMeans Clustering")
        k = st.slider("Number of clusters (K)", 2, 8, 4)

        scaler = StandardScaler()
        X = scaler.fit_transform(df[numeric_cols])

        ca = ClusterAnalyzer(config)
        labels = ca.fit_kmeans(X, k=k)

        pca = PCA(n_components=2, random_state=42)
        X_2d = pca.fit_transform(X)

        fig, ax = plt.subplots(figsize=(8, 6))
        scatter = ax.scatter(X_2d[:, 0], X_2d[:, 1], c=labels, cmap="tab10", s=10, alpha=0.5)
        plt.colorbar(scatter, ax=ax, label="Cluster")
        ax.set_title(f"KMeans Clusters (k={k})")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        st.pyplot(fig)
        plt.close()

        # Profile
        df_tmp = df.copy()
        df_tmp["Cluster"] = labels
        st.markdown("### Cluster Profiles (Mean)")
        st.dataframe(df_tmp.groupby("Cluster")[numeric_cols].mean().round(2), use_container_width=True)

    with tab2:
        st.subheader("Anomaly Detection")
        ad = AnomalyDetector(config)
        method = st.selectbox("Method", ["IQR", "Z-score", "Isolation Forest"])

        if method == "IQR":
            mask = ad.detect_outliers_iqr(df, numeric_cols)
        elif method == "Z-score":
            mask = ad.detect_outliers_zscore(df, numeric_cols)
        else:
            mask = ad.detect_outliers_iforest(df, numeric_cols)

        n_out = mask.sum()
        st.metric("Outliers found", f"{n_out} ({n_out/len(df)*100:.1f}%)")

        if n_out > 0:
            st.dataframe(df[mask].head(20), use_container_width=True)

    with tab3:
        st.subheader("Saved Association Rules")
        rules_path = os.path.join(PROJECT_ROOT, "outputs/tables/top_association_rules.csv")
        if os.path.isfile(rules_path):
            rules_df = pd.read_csv(rules_path)
            st.dataframe(rules_df, use_container_width=True)
        else:
            st.info("Run the pipeline or notebook 03 first to generate association rules.")

# ============================================================ #
#  Page: Classification                                         #
# ============================================================ #
elif page == "🤖 Classification":
    st.title("🤖 Weather Type Classification")

    # Show saved results
    clf_path = os.path.join(PROJECT_ROOT, "outputs/tables/classification_comparison.csv")
    if os.path.isfile(clf_path):
        clf_df = pd.read_csv(clf_path)
        st.markdown("### Model Comparison")
        st.dataframe(clf_df, use_container_width=True)

        fig, ax = plt.subplots(figsize=(8, 4))
        x = range(len(clf_df))
        w = 0.25
        for i, m in enumerate(["Accuracy", "F1-macro", "F1-weighted"]):
            if m in clf_df.columns:
                ax.bar([xi + i * w for xi in x], clf_df[m], w, label=m)
        ax.set_xticks([xi + w for xi in x])
        ax.set_xticklabels(clf_df["Model"])
        ax.set_title("Classification Comparison")
        ax.legend()
        ax.set_ylim(0, 1.05)
        st.pyplot(fig)
        plt.close()
    else:
        st.info("Run the pipeline or notebook 04 first to generate classification results.")

    # Show saved figures
    st.markdown("### Confusion Matrices & Feature Importance")
    figs_dir = os.path.join(PROJECT_ROOT, "outputs/figures")
    for fname in ["modeling_rf_confusion.png", "modeling_xgb_confusion.png",
                   "modeling_rf_feature_importance.png", "modeling_xgb_feature_importance.png"]:
        fpath = os.path.join(figs_dir, fname)
        if os.path.isfile(fpath):
            st.image(fpath, caption=fname.replace("_", " ").replace(".png", "").title())

# ============================================================ #
#  Page: Time Series                                            #
# ============================================================ #
elif page == "📈 Time Series":
    st.title("📈 Time Series Forecasting")

    for col in ["Temperature (C)", "Humidity"]:
        st.markdown(f"### {col}")

        ts_path = os.path.join(PROJECT_ROOT, f"outputs/tables/ts_{col.lower()}_comparison.csv")
        if os.path.isfile(ts_path):
            ts_df = pd.read_csv(ts_path)
            st.dataframe(ts_df, use_container_width=True)

        # Show forecast figure
        fc_fig = os.path.join(PROJECT_ROOT, f"outputs/figures/ts_{col.lower()}_forecast.png")
        if os.path.isfile(fc_fig):
            st.image(fc_fig, caption=f"{col} Forecast")

        # Show ACF/PACF
        acf_fig = os.path.join(PROJECT_ROOT, f"outputs/figures/ts_{col.lower()}_acf_pacf.png")
        if os.path.isfile(acf_fig):
            st.image(acf_fig, caption=f"{col} ACF/PACF")

        # Show residuals
        res_fig = os.path.join(PROJECT_ROOT, f"outputs/figures/ts_{col.lower()}_residuals.png")
        if os.path.isfile(res_fig):
            st.image(res_fig, caption=f"{col} Residuals")

        st.markdown("---")

    if not any(
        os.path.isfile(os.path.join(PROJECT_ROOT, f"outputs/tables/ts_{c.lower()}_comparison.csv"))
        for c in ["Temperature (C)", "Humidity"]
    ):
        st.info("Run the pipeline or notebook 04 first to generate time series results.")
