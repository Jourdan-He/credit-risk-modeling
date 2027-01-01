from pathlib import Path

import pandas as pd
import streamlit as st
import plotly.express as px

ROOT = Path(__file__).resolve().parent
REPORT_DIR = ROOT / "reports"

st.set_page_config(
    page_title="Credit Risk Analytics",
    page_icon="📊",
    layout="wide"
)


@st.cache_data
def load_report(filename):
    return pd.read_csv(REPORT_DIR / filename)


model_df = load_report("test_model_comparison.csv")
threshold_df = load_report("risk_threshold_analysis.csv")
strategy_df = load_report("monitoring_strategy_comparison.csv")
risk_df = load_report("risk_segmentation.csv")
portfolio_df = load_report("portfolio_expected_loss.csv")
stress_df = load_report("stress_test_results.csv")

RISK_ORDER = ["Low", "Moderate", "High", "Very High"]

st.title("Credit Risk Analytics Dashboard")

st.caption(
    "Credit default prediction, model validation, "
    "risk segmentation and portfolio loss simulation"
)

st.sidebar.header("Project Overview")

st.sidebar.markdown("""
- **Dataset:** UCI Credit Card Default
- **Population:** 30,000 customers
- **Prediction horizon:** Next month
- **Train / Validation / Test:** 60 / 20 / 20
- **Preferred predictive model:** XGBoost
- **Interpretable benchmark:** Logistic Regression
""")

page = st.sidebar.radio(
    "Analysis",
    [
        "Model Performance",
        "Monitoring Strategy",
        "Risk Segmentation",
        "Portfolio & Stress Testing"
    ]
)

# model performance page
if page == "Model Performance":

    st.header("Holdout Model Performance")

    best = model_df.loc[
        model_df["Model"] == "XGBoost"
    ].iloc[0]

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Test AUC", f"{best['AUC']:.4f}")
    c2.metric("Test KS", f"{best['KS']:.2%}")
    c3.metric("Gini", f"{best['Gini']:.2%}")
    c4.metric("Brier Score", f"{best['Brier']:.4f}")

    metric = st.selectbox(
        "Select performance metric",
        [
            "AUC",
            "KS",
            "Gini",
            "Average_Precision",
            "Brier",
            "Log_Loss"
        ]
    )

    fig = px.bar(
        model_df,
        x="Model",
        y=metric,
        color="Model",
        text_auto=".4f",
        title=f"Holdout {metric} Comparison"
    )

    fig.update_layout(showlegend=False)

    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(
        model_df.round(4),
        use_container_width=True,
        hide_index=True
    )

    st.info(
        "XGBoost is the preferred predictive model. "
        "Logistic regression provides an interpretable "
        "credit scorecard benchmark."
    )

# monitoring strategy page
elif page == "Monitoring Strategy":

    st.header("Capacity-Constrained Risk Monitoring")

    st.caption(
        "Interactive threshold analysis based on "
        "the validation population."
    )

    capacities = (
        threshold_df["target_capacity"] * 100
    ).round().astype(int).tolist()

    capacity = st.select_slider(
        "Target percentage of customers monitored",
        options=capacities,
        value=20
    )

    selected = threshold_df.loc[
        (
            threshold_df["target_capacity"] * 100
        ).round().astype(int) == capacity
    ].iloc[0]

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "PD Threshold",
        f"{selected['threshold']:.2%}"
    )

    c2.metric(
        "Defaults Captured",
        f"{selected['default_capture_rate']:.2%}"
    )

    c3.metric(
        "Flagged Default Rate",
        f"{selected['flagged_default_rate']:.2%}"
    )

    c4.metric(
        "Lift",
        f"{selected['lift']:.2f}x"
    )

    fig = px.line(
        threshold_df,
        x="flagged_rate",
        y="default_capture_rate",
        markers=True,
        title="Monitoring Capacity vs. Default Capture"
    )

    fig.update_xaxes(tickformat=".0%")
    fig.update_yaxes(tickformat=".0%")

    fig.add_vline(
        x=capacity / 100,
        line_dash="dash"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Holdout: Frozen 20% Target Strategy")

    test_strategy = strategy_df[
        strategy_df["dataset"] == "Test"
    ]

    st.dataframe(
        test_strategy.round(4),
        hide_index=True,
        use_container_width=True
    )

# risk segmentation page
elif page == "Risk Segmentation":

    st.header("Customer Risk Segmentation")

    st.caption("Validation population")

    fig = px.bar(
        risk_df,
        x="risk_tier",
        y=[
            "observed_default_rate",
            "average_predicted_pd"
        ],
        barmode="group",
        category_orders={
            "risk_tier": RISK_ORDER
        },
        title="Observed vs. Predicted Default Rate"
    )

    fig.update_yaxes(tickformat=".0%")

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    c1, c2 = st.columns(2)

    with c1:

        fig = px.pie(
            risk_df,
            names="risk_tier",
            values="customer_count",
            title="Population Distribution",
            hole=0.45
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with c2:

        fig = px.pie(
            risk_df,
            names="risk_tier",
            values="default_count",
            title="Default Distribution",
            hole=0.45
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.dataframe(
        risk_df.round(4),
        hide_index=True,
        use_container_width=True
    )

# portfolio and stress testing page
elif page == "Portfolio & Stress Testing":

    st.header("Portfolio Expected Loss Simulation")

    exposure = portfolio_df["total_exposure"].sum()
    baseline_el = portfolio_df["expected_loss"].sum()

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Exposure Proxy",
        f"NT${exposure / 1e6:.2f}M"
    )

    c2.metric(
        "Expected Loss",
        f"NT${baseline_el / 1e6:.2f}M"
    )

    c3.metric(
        "Expected Loss Rate",
        f"{baseline_el / exposure:.2%}"
    )

    fig = px.bar(
        portfolio_df,
        x="risk_tier",
        y=["exposure_share", "loss_share"],
        barmode="group",
        category_orders={
            "risk_tier": RISK_ORDER
        },
        title="Exposure and Loss Concentration"
    )

    fig.update_yaxes(tickformat=".0%")

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Stress Testing")

    stress_plot = stress_df.copy()

    stress_plot["loss_millions"] = (
        stress_plot["expected_loss"] / 1e6
    )

    fig = px.bar(
        stress_plot,
        x="scenario",
        y="loss_millions",
        color="scenario",
        text_auto=".2f",
        title="Expected Loss by Stress Scenario"
    )

    fig.update_layout(
        showlegend=False,
        yaxis_title="Expected Loss (Million NTD)"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(
        stress_df.round(4),
        hide_index=True,
        use_container_width=True
    )

    st.warning(
        "Illustrative simulation using assumed LGD "
        "and positive statement balances as an exposure "
        "proxy. Not a regulatory ECL estimate or "
        "production credit decision system."
    )
    

