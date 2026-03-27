
import io
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, MultiLabelBinarizer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve,
    mean_absolute_error, mean_squared_error, r2_score, confusion_matrix, silhouette_score
)
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from mlxtend.frequent_patterns import apriori, association_rules

st.set_page_config(page_title="PropPulse Analytics", page_icon="🏙️", layout="wide")

DATA_PATH = "proppulse_cleaned_dataset.csv"

MULTI_COLS = [
    "current_marketing_services_used",
    "current_marketing_channels_used",
    "primary_marketing_goals",
    "top_marketing_pain_points",
    "service_interest_for_proppulse",
    "most_important_agency_features",
    "switch_confidence_builders",
]
TARGET_COL = "is_likely_adopter"
REG_TARGET = "monthly_marketing_spend_midpoint_inr"

def load_data():
    return pd.read_csv(DATA_PATH)

@st.cache_data
def cached_data():
    df = load_data()
    return df

def split_multiselect(value):
    if pd.isna(value) or value == "":
        return []
    return [v.strip() for v in str(value).split("|") if v.strip()]

def add_multiselect_counts(df):
    for col in MULTI_COLS:
        if col in df.columns and f"{col}_count" not in df.columns:
            df[f"{col}_count"] = df[col].apply(lambda x: len(split_multiselect(x)))
    return df

def kpi_card(title, value):
    st.markdown(
        f"""
        <div style='padding:18px;border-radius:18px;background:#f5f1ea;border:1px solid #e3ddd2;'>
            <div style='font-size:15px;color:#5f5b57;'>{title}</div>
            <div style='font-size:24px;font-weight:700;color:#1f2937;margin-top:6px;'>{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

def preprocess_for_models(df):
    work = df.copy()
    work = add_multiselect_counts(work)

    feature_cols = [
        "business_type","market_area","years_operating","employee_size","annual_revenue_band",
        "primary_decision_maker","final_approval_role","people_involved_in_approval",
        "monthly_marketing_spend_band","campaign_frequency","monthly_lead_volume_band",
        "ai_automation_importance","expected_campaign_launch_timeline","biggest_switching_barrier",
        "current_marketing_services_used_count","current_marketing_channels_used_count",
        "primary_marketing_goals_count","top_marketing_pain_points_count",
        "service_interest_for_proppulse_count","most_important_agency_features_count",
        "switch_confidence_builders_count"
    ]
    X = work[feature_cols].copy()
    y = work[TARGET_COL].copy()
    y_reg = work[REG_TARGET].copy()

    cat_cols = [
        "business_type","market_area","years_operating","employee_size","annual_revenue_band",
        "primary_decision_maker","final_approval_role","people_involved_in_approval",
        "monthly_marketing_spend_band","campaign_frequency","monthly_lead_volume_band",
        "ai_automation_importance","expected_campaign_launch_timeline","biggest_switching_barrier"
    ]
    num_cols = [c for c in feature_cols if c not in cat_cols]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ("num", StandardScaler(), num_cols),
        ]
    )
    return X, y, y_reg, preprocessor, feature_cols, cat_cols, num_cols

@st.cache_resource
def train_classification():
    df = cached_data()
    X, y, _, preprocessor, _, _, _ = preprocess_for_models(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    model = RandomForestClassifier(
        n_estimators=250, max_depth=10, min_samples_leaf=3, random_state=42, class_weight="balanced"
    )
    pipeline = Pipeline([("preprocessor", preprocessor), ("model", model)])
    pipeline.fit(X_train, y_train)

    proba = pipeline.predict_proba(X_test)[:, 1]
    preds = (proba >= 0.5).astype(int)

    metrics = {
        "accuracy": accuracy_score(y_test, preds),
        "precision": precision_score(y_test, preds, zero_division=0),
        "recall": recall_score(y_test, preds, zero_division=0),
        "f1": f1_score(y_test, preds, zero_division=0),
        "roc_auc": roc_auc_score(y_test, proba),
        "confusion_matrix": confusion_matrix(y_test, preds),
    }
    fpr, tpr, _ = roc_curve(y_test, proba)
    roc_df = pd.DataFrame({"fpr": fpr, "tpr": tpr})

    # feature importance
    ohe = pipeline.named_steps["preprocessor"].named_transformers_["cat"]
    _, _, _, _, _, cat_cols, num_cols = preprocess_for_models(df)
    feature_names = list(ohe.get_feature_names_out(cat_cols)) + num_cols
    importances = pipeline.named_steps["model"].feature_importances_
    fi = pd.DataFrame({"feature": feature_names, "importance": importances}).sort_values(
        "importance", ascending=False
    ).head(20)

    return pipeline, metrics, roc_df, fi

@st.cache_resource
def train_regression():
    df = cached_data()
    X, _, y_reg, preprocessor, _, _, _ = preprocess_for_models(df)
    X_train, X_test, y_train, y_test = train_test_split(X, y_reg, test_size=0.2, random_state=42)
    model = RandomForestRegressor(n_estimators=220, max_depth=10, min_samples_leaf=3, random_state=42)
    pipeline = Pipeline([("preprocessor", preprocessor), ("model", model)])
    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)
    metrics = {
        "mae": mean_absolute_error(y_test, preds),
        "rmse": float(np.sqrt(mean_squared_error(y_test, preds))),
        "r2": r2_score(y_test, preds),
    }
    result = pd.DataFrame({"actual": y_test, "predicted": preds})
    return pipeline, metrics, result

@st.cache_resource
def cluster_data():
    df = cached_data().copy()
    df = add_multiselect_counts(df)
    features = [
        "market_area_code","years_operating_code","employee_size_code","annual_revenue_band_code",
        "monthly_marketing_spend_band_code","campaign_frequency_code","monthly_lead_volume_band_code",
        "ai_automation_importance_code","expected_campaign_launch_timeline_code",
        "people_involved_in_approval_code","current_marketing_services_used_count",
        "current_marketing_channels_used_count","primary_marketing_goals_count",
        "top_marketing_pain_points_count","service_interest_for_proppulse_count",
        "most_important_agency_features_count","switch_confidence_builders_count","is_likely_adopter"
    ]
    X = df[features].fillna(0)
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    inertia = []
    sil_scores = []
    k_values = list(range(2, 9))
    for k in k_values:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(Xs)
        inertia.append(km.inertia_)
        sil_scores.append(silhouette_score(Xs, labels))
    best_k = k_values[int(np.argmax(sil_scores))]

    final_km = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    df["cluster"] = final_km.fit_predict(Xs)

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(Xs)
    df["pca1"] = coords[:, 0]
    df["pca2"] = coords[:, 1]

    profile = df.groupby("cluster").agg(
        businesses=("response_id", "count"),
        avg_spend=(REG_TARGET, "mean"),
        likely_rate=(TARGET_COL, "mean"),
        avg_leads=("monthly_lead_volume_band_code", "mean"),
        ai_importance=("ai_automation_importance_code", "mean"),
    ).reset_index()
    return df, pd.DataFrame({"k": k_values, "inertia": inertia, "silhouette": sil_scores}), best_k, profile

@st.cache_data
def association_results():
    df = cached_data()
    trans_cols = ["current_marketing_channels_used","primary_marketing_goals","service_interest_for_proppulse","most_important_agency_features","switch_confidence_builders"]
    transactions = []
    for _, row in df.iterrows():
        items = []
        for col in trans_cols:
            items.extend([f"{col}:{v}" for v in split_multiselect(row[col])])
        transactions.append(items)

    # one-hot encode manually
    all_items = sorted({item for trans in transactions for item in trans})
    onehot = pd.DataFrame(0, index=range(len(transactions)), columns=all_items, dtype=int)
    for i, trans in enumerate(transactions):
        for item in trans:
            onehot.at[i, item] = 1

    frequent = apriori(onehot, min_support=0.06, use_colnames=True)
    if frequent.empty:
        return pd.DataFrame()
    rules = association_rules(frequent, metric="confidence", min_threshold=0.35)
    if rules.empty:
        return pd.DataFrame()
    rules = rules.sort_values(["lift", "confidence"], ascending=False)
    rules["antecedents"] = rules["antecedents"].apply(lambda s: ", ".join(sorted(list(s))))
    rules["consequents"] = rules["consequents"].apply(lambda s: ", ".join(sorted(list(s))))
    return rules[["antecedents","consequents","support","confidence","lift"]].head(25)

def strategy_for_row(row):
    prob = row.get("adoption_probability", 0)
    spend = row.get("predicted_monthly_spend_inr", row.get(REG_TARGET, 0))
    cluster = int(row.get("cluster", -1))
    barrier = str(row.get("biggest_switching_barrier", ""))
    services = str(row.get("service_interest_for_proppulse", ""))

    if prob >= 0.70 and spend >= 300000:
        priority = "Hot lead"
        message = "Lead with ROI projection, pilot campaign, and transparent dashboard."
        pricing = "Performance-based or premium retainership"
    elif prob >= 0.50:
        priority = "Warm lead"
        message = "Offer free audit plus sample campaign plan with proof-led case studies."
        pricing = "Introductory bundle / pilot package"
    else:
        priority = "Nurture lead"
        message = "Use educational content, AI explainer deck, and light-touch follow-up."
        pricing = "Low-risk starter package"

    if "AI lead scoring" in services or "Analytics dashboard" in services:
        bundle = "AI lead scoring + analytics dashboard + CRM automation"
    elif "Paid ads management" in services or "Landing page optimization" in services:
        bundle = "Performance ads + landing page optimization + reporting dashboard"
    elif "Social media management" in services or "Creative production" in services:
        bundle = "Social media management + creative production + WhatsApp automation"
    else:
        bundle = "Lead generation campaign + reporting dashboard + CRM integration support"

    if barrier == "Doubt about lead quality":
        message += " Emphasize lead-quality filters and qualification logic."
    elif barrier == "High pricing":
        message += " Use a phased pilot and CPL reduction story."
    elif barrier == "Need proof of ROI":
        message += " Show benchmark ROI and pipeline attribution."

    return priority, bundle, pricing, message

def score_uploaded(df_new):
    clf, _, _, _ = train_classification()
    reg, _, _ = train_regression()
    clustered_df, _, _, _ = cluster_data()

    # add missing training columns with sensible defaults
    required_defaults = {
        "years_operating": "1–3 years",
        "employee_size": "6–20 employees",
        "annual_revenue_band": "₹25 lakh–₹1 crore",
        "primary_decision_maker": "Founder / Owner",
        "final_approval_role": "Founder / Owner",
        "people_involved_in_approval": "1",
        "monthly_marketing_spend_band": "₹25,000–₹1,00,000",
        "campaign_frequency": "Campaign-based monthly",
        "monthly_lead_volume_band": "50–200 leads",
        "ai_automation_importance": "Moderately important",
        "expected_campaign_launch_timeline": "Within 2 weeks",
        "biggest_switching_barrier": "Need proof of ROI",
    }
    for col, default in required_defaults.items():
        if col not in df_new.columns:
            df_new[col] = default
    for col in MULTI_COLS:
        if col not in df_new.columns:
            df_new[col] = ""

    df_new = add_multiselect_counts(df_new)
    X_cols = [
        "business_type","market_area","years_operating","employee_size","annual_revenue_band",
        "primary_decision_maker","final_approval_role","people_involved_in_approval",
        "monthly_marketing_spend_band","campaign_frequency","monthly_lead_volume_band",
        "ai_automation_importance","expected_campaign_launch_timeline","biggest_switching_barrier",
        "current_marketing_services_used_count","current_marketing_channels_used_count",
        "primary_marketing_goals_count","top_marketing_pain_points_count",
        "service_interest_for_proppulse_count","most_important_agency_features_count",
        "switch_confidence_builders_count"
    ]
    X_new = df_new[X_cols].copy()
    probs = clf.predict_proba(X_new)[:, 1]
    spend_pred = reg.predict(X_new)

    # lightweight cluster assignment by nearest profile rules
    _, _, _, profile = cluster_data()
    cluster_choice = int(profile.sort_values(["likely_rate","avg_spend"], ascending=False).iloc[0]["cluster"])
    df_new["cluster"] = cluster_choice
    df_new["adoption_probability"] = probs
    df_new["predicted_adoption_class"] = np.where(probs >= 0.5, "Likely adopter", "Not likely adopter")
    df_new["predicted_monthly_spend_inr"] = spend_pred.round(0).astype(int)

    priorities, bundles, pricings, messages = [], [], [], []
    for _, row in df_new.iterrows():
        p, b, pr, m = strategy_for_row(row)
        priorities.append(p); bundles.append(b); pricings.append(pr); messages.append(m)
    df_new["lead_priority"] = priorities
    df_new["recommended_bundle"] = bundles
    df_new["recommended_pricing_strategy"] = pricings
    df_new["recommended_marketing_action"] = messages
    return df_new

def sidebar():
    st.sidebar.markdown("# 🏙️ PropPulse Analytics")
    st.sidebar.markdown("**AI-Powered Real Estate Marketing Intelligence**")
    page = st.sidebar.radio(
        "Navigate",
        [
            "EDA & Overview",
            "Diagnostic Analysis",
            "Purchase Inclination (Classification)",
            "Customer Segmentation",
            "Association Rule Mining",
            "Spend Prediction (Regression)",
            "Prescriptive Strategy",
            "New Customer Predictor",
        ],
    )
    return page

def overview_page(df):
    st.title("📊 Exploratory Data Analysis")
    st.caption("Descriptive analysis for PropPulse's B2B real estate marketing opportunity")
    c1,c2,c3,c4,c5 = st.columns(5)
    with c1: kpi_card("Total Respondents", f"{len(df):,}")
    with c2: kpi_card("Likely Adopters", f"{df[TARGET_COL].mean()*100:.1f}%")
    with c3: kpi_card("Avg Monthly Spend", f"₹{df[REG_TARGET].mean():,.0f}")
    with c4: kpi_card("Median Spend", f"₹{df[REG_TARGET].median():,.0f}")
    with c5: kpi_card("Avg Lead Volume Code", f"{df['monthly_lead_volume_band_code'].mean():.2f}")

    tab1, tab2, tab3, tab4 = st.tabs(["Demographics","Marketing Stack","AI Readiness","Commercials"])

    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            fig = px.bar(df["business_type"].value_counts().reset_index(), x="count", y="business_type", orientation="h",
                         title="Business Type Distribution")
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            fig = px.pie(df, names="market_area", title="Market Area Distribution", hole=0.45)
            st.plotly_chart(fig, use_container_width=True)

    with tab2:
        col1, col2 = st.columns(2)
        services = df["current_marketing_services_used"].str.split("|").explode().value_counts().head(10).reset_index()
        channels = df["current_marketing_channels_used"].str.split("|").explode().value_counts().head(10).reset_index()
        with col1:
            fig = px.bar(services, x="index", y="count", title="Most Used Marketing Services")
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            fig = px.bar(channels, x="index", y="count", title="Most Used Marketing Channels")
            st.plotly_chart(fig, use_container_width=True)

    with tab3:
        col1, col2 = st.columns(2)
        ai_imp = df["ai_automation_importance"].value_counts().reindex(
            ["Not important at all","Slightly important","Moderately important","Important","Very important"]
        ).fillna(0).reset_index()
        ai_imp.columns = ["level","count"]
        confidence = df["switch_confidence_builders"].str.split("|").explode().value_counts().head(10).reset_index()
        with col1:
            st.plotly_chart(px.bar(ai_imp, x="level", y="count", title="AI / Automation Importance"), use_container_width=True)
        with col2:
            st.plotly_chart(px.bar(confidence, x="index", y="count", title="Top Confidence Builders"), use_container_width=True)

    with tab4:
        col1, col2 = st.columns(2)
        spend = df.groupby("business_type", as_index=False)[REG_TARGET].mean().sort_values(REG_TARGET, ascending=False)
        freq = df["campaign_frequency"].value_counts().reset_index()
        with col1:
            st.plotly_chart(px.bar(spend, x="business_type", y=REG_TARGET, title="Average Marketing Spend by Business Type"),
                            use_container_width=True)
        with col2:
            st.plotly_chart(px.bar(freq, x="index", y="count", title="Campaign Frequency Distribution"), use_container_width=True)

def diagnostic_page(df):
    st.title("🩺 Diagnostic Analysis")
    st.caption("Understanding why some real estate businesses are more inclined toward PropPulse")
    tab1, tab2, tab3 = st.tabs(["Adoption by Segment","Pain Points & Barriers","Interpretation"])

    with tab1:
        c1,c2 = st.columns(2)
        adopt_bt = df.groupby("business_type", as_index=False)[TARGET_COL].mean()
        adopt_ma = df.groupby("market_area", as_index=False)[TARGET_COL].mean()
        with c1:
            st.plotly_chart(px.bar(adopt_bt, x="business_type", y=TARGET_COL, title="Adoption Rate by Business Type"),
                            use_container_width=True)
        with c2:
            st.plotly_chart(px.bar(adopt_ma, x="market_area", y=TARGET_COL, title="Adoption Rate by Market Area"),
                            use_container_width=True)

    with tab2:
        c1,c2 = st.columns(2)
        barriers = df["biggest_switching_barrier"].value_counts().reset_index()
        pains = df["top_marketing_pain_points"].str.split("|").explode().value_counts().head(10).reset_index()
        with c1:
            st.plotly_chart(px.bar(barriers, x="index", y="count", title="Top Switching Barriers"), use_container_width=True)
        with c2:
            st.plotly_chart(px.bar(pains, x="index", y="count", title="Top Marketing Pain Points"), use_container_width=True)

    with tab3:
        likely = df[df[TARGET_COL]==1]
        not_likely = df[df[TARGET_COL]==0]
        st.markdown(f"""
        **Key diagnostic insights**
        - Likely adopter rate: **{df[TARGET_COL].mean()*100:.1f}%**
        - Avg spend of likely adopters: **₹{likely[REG_TARGET].mean():,.0f}**
        - Avg spend of non-likely adopters: **₹{not_likely[REG_TARGET].mean():,.0f}**
        - Most common barrier: **{df['biggest_switching_barrier'].mode().iloc[0]}**
        - Most common pain point: **{df['top_marketing_pain_points'].str.split('|').explode().mode().iloc[0]}**

        **Interpretation:** businesses are more willing to consider PropPulse when they value AI/automation, run more frequent campaigns, and need stronger reporting or lead quality. Resistance is usually tied to trust, proof-of-ROI, or pricing concerns.
        """)

def classification_page(df):
    st.title("🎯 Purchase Inclination Prediction")
    st.caption("Classification model to predict whether a business is likely to adopt PropPulse")
    _, metrics, roc_df, fi = train_classification()
    c1,c2,c3,c4,c5 = st.columns(5)
    with c1: kpi_card("Accuracy", f"{metrics['accuracy']:.2f}")
    with c2: kpi_card("Precision", f"{metrics['precision']:.2f}")
    with c3: kpi_card("Recall", f"{metrics['recall']:.2f}")
    with c4: kpi_card("F1-score", f"{metrics['f1']:.2f}")
    with c5: kpi_card("ROC-AUC", f"{metrics['roc_auc']:.2f}")

    tab1, tab2, tab3 = st.tabs(["ROC Curve","Feature Importance","Confusion Matrix"])
    with tab1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=roc_df["fpr"], y=roc_df["tpr"], mode="lines", name="ROC"))
        fig.add_trace(go.Scatter(x=[0,1], y=[0,1], mode="lines", name="Baseline"))
        fig.update_layout(title="ROC Curve", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
        st.plotly_chart(fig, use_container_width=True)
    with tab2:
        st.plotly_chart(px.bar(fi.sort_values("importance"), x="importance", y="feature", orientation="h", title="Top Feature Importances"),
                        use_container_width=True)
    with tab3:
        cm = metrics["confusion_matrix"]
        cm_df = pd.DataFrame(cm, index=["Actual 0","Actual 1"], columns=["Pred 0","Pred 1"])
        st.dataframe(cm_df, use_container_width=True)

def clustering_page(df):
    st.title("👥 Customer Segmentation")
    cl_df, k_eval, best_k, profile = cluster_data()
    tab1, tab2, tab3 = st.tabs(["Optimal K Selection","Cluster Visualization","Cluster Profiles"])
    with tab1:
        c1,c2 = st.columns(2)
        with c1:
            st.plotly_chart(px.line(k_eval, x="k", y="inertia", markers=True, title="Elbow Method — Inertia vs K"),
                            use_container_width=True)
        with c2:
            st.plotly_chart(px.line(k_eval, x="k", y="silhouette", markers=True, title="Silhouette Score vs K"),
                            use_container_width=True)
        st.success(f"Optimal K = {best_k} (highest silhouette score = {k_eval['silhouette'].max():.3f})")
    with tab2:
        fig = px.scatter(cl_df, x="pca1", y="pca2", color="cluster", hover_data=["business_type","monthly_marketing_spend_midpoint_inr"],
                         title="Cluster Visualization (PCA)")
        st.plotly_chart(fig, use_container_width=True)
    with tab3:
        profile["likely_rate"] = (profile["likely_rate"]*100).round(1)
        profile["avg_spend"] = profile["avg_spend"].round(0).astype(int)
        st.dataframe(profile, use_container_width=True)

def association_page(df):
    st.title("🔗 Association Rule Mining")
    rules = association_results()
    if rules.empty:
        st.warning("No association rules found at current thresholds.")
        return
    st.caption("Using support, confidence, and lift to identify meaningful service and preference combinations")
    st.dataframe(rules.style.format({"support":"{:.3f}","confidence":"{:.3f}","lift":"{:.3f}"}), use_container_width=True)

def regression_page(df):
    st.title("💰 Spend Prediction")
    _, metrics, result = train_regression()
    c1,c2,c3 = st.columns(3)
    with c1: kpi_card("MAE", f"₹{metrics['mae']:,.0f}")
    with c2: kpi_card("RMSE", f"₹{metrics['rmse']:,.0f}")
    with c3: kpi_card("R²", f"{metrics['r2']:.2f}")
    fig = px.scatter(result.sample(min(400, len(result)), random_state=42), x="actual", y="predicted", trendline="ols",
                     title="Actual vs Predicted Monthly Marketing Spend")
    st.plotly_chart(fig, use_container_width=True)

def prescriptive_page(df):
    st.title("🧠 Prescriptive Strategy")
    cluster_df, _, _, profile = cluster_data()
    top_segments = df.groupby("business_type", as_index=False).agg(
        likely_rate=(TARGET_COL, "mean"),
        avg_spend=(REG_TARGET, "mean"),
        respondents=("response_id", "count")
    ).sort_values(["likely_rate","avg_spend"], ascending=False).head(5)

    c1,c2 = st.columns(2)
    with c1:
        st.subheader("Best Customer Segments")
        st.dataframe(top_segments.assign(
            likely_rate=lambda x: (x["likely_rate"]*100).round(1),
            avg_spend=lambda x: x["avg_spend"].round(0).astype(int)
        ), use_container_width=True)
    with c2:
        top_interest = df["service_interest_for_proppulse"].str.split("|").explode().value_counts().head(8).reset_index()
        st.plotly_chart(px.bar(top_interest, x="index", y="count", title="Most Demanded Services"), use_container_width=True)

    st.markdown("""
    **Recommended go-to-market actions**
    1. Prioritize high-likelihood, high-spend segments like developers, luxury realty firms, and aggregator-linked businesses.
    2. Sell pilot campaigns and free audits first when the barrier is trust or proof of ROI.
    3. Use performance-based pricing for price-sensitive segments.
    4. Bundle AI lead scoring, reporting dashboards, and CRM automation for tech-ready clients.
    5. Lead with qualified-lead improvement and transparent reporting, not just AI buzzwords.
    """)

def upload_page():
    st.title("🆕 New Customer Predictor")
    st.caption("Upload future prospect data to score adoption inclination, expected spend, and recommended action.")
    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded is not None:
        df_new = pd.read_csv(uploaded)
        scored = score_uploaded(df_new)
        st.dataframe(scored.head(20), use_container_width=True)
        csv = scored.to_csv(index=False).encode("utf-8")
        st.download_button("Download scored results", csv, file_name="proppulse_scored_leads.csv", mime="text/csv")
    else:
        st.info("Use the provided sample template to upload new would-be customer data.")

def main():
    df = cached_data()
    page = sidebar()
    if page == "EDA & Overview":
        overview_page(df)
    elif page == "Diagnostic Analysis":
        diagnostic_page(df)
    elif page == "Purchase Inclination (Classification)":
        classification_page(df)
    elif page == "Customer Segmentation":
        clustering_page(df)
    elif page == "Association Rule Mining":
        association_page(df)
    elif page == "Spend Prediction (Regression)":
        regression_page(df)
    elif page == "Prescriptive Strategy":
        prescriptive_page(df)
    elif page == "New Customer Predictor":
        upload_page()

if __name__ == "__main__":
    main()
