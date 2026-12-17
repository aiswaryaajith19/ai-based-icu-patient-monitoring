from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

# --------------------------------------------------
# 1. Settings
# --------------------------------------------------

API_URL = "http://127.0.0.1:8000"
DATA_PATH = Path(__file__).resolve().parent / "prepared_dataset.csv"
DEFAULT_STAY = 144815

MODE_DATASET = "Dataset stay"
MODE_MANUAL = "Manual entry"

FEATURES = [
    "heartrate_mean", "heartrate_min", "heartrate_max",
    "heartrate_std", "heartrate_count",
    "sao2_mean", "sao2_min", "sao2_max",
    "sao2_std", "sao2_count",
    "respiration_mean", "respiration_min", "respiration_max",
    "respiration_std", "respiration_count",
]

# Abnormal ranges used to define the research outcome.
# (low, high) with None meaning "to the edge of the chart".
VITALS = {
    "heartrate": {
        "name": "Heart rate",
        "title": "Heart rate · bpm",
        "abnormal": [(None, 40), (131, None)],
        "view": (30, 160),
    },
    "sao2": {
        "name": "SpO₂",
        "title": "SpO₂ · %",
        "abnormal": [(None, 91)],
        "view": (80, 102),
    },
    "respiration": {
        "name": "Respiration rate",
        "title": "Respiration rate · breaths/min",
        "abnormal": [(None, 8), (25, None)],
        "view": (0, 40),
    },
}

STAT_LABELS = {
    "mean": "Mean",
    "min": "Min",
    "max": "Max",
    "std": "Std dev",
    "count": "Readings",
}

# Example values (ICU stay 144815) used as defaults in manual mode
EXAMPLE = {
    "heartrate_mean": 77.45, "heartrate_min": 68.0,
    "heartrate_max": 95.0, "heartrate_std": 6.16,
    "heartrate_count": 71.0,
    "sao2_mean": 98.14, "sao2_min": 96.0,
    "sao2_max": 100.0, "sao2_std": 0.93,
    "sao2_count": 71.0,
    "respiration_mean": 17.56, "respiration_min": 11.0,
    "respiration_max": 24.0, "respiration_std": 3.10,
    "respiration_count": 71.0,
}

# Colours that stay readable on both light and dark backgrounds
TEAL = "#1f8a70"
CORAL = "#d9694a"
GRID = "rgba(128,128,128,0.25)"
ABNORMAL_FILL = "rgba(217,105,74,0.15)"

st.set_page_config(
    page_title="ICU Patient Monitoring",
    layout="wide",
)

# --------------------------------------------------
# 2. Visual theme (works in light and dark mode)
# --------------------------------------------------
# No text or background colours are forced. Text inherits the
# colour of the active Streamlit theme, and cards use a faint
# translucent grey, so everything stays readable in both modes.

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@600;700;800&display=swap');

html, body, .stApp, .stApp p, .stApp label, .stApp li,
.stApp td, .stApp th, .stApp input, .stApp button,
.stApp [data-testid="stCaptionContainer"] {
    font-family: 'DM Sans', -apple-system, 'Segoe UI', Roboto, sans-serif;
}

.block-container,
[data-testid="stMainBlockContainer"] {
    max-width: 1400px;
    padding-top: 4.5rem;
    padding-bottom: 3rem;
}

[data-testid="stHeader"] { background: transparent; }
footer { visibility: hidden; }

/* ---------- page header ---------- */
.app-header {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    flex-wrap: wrap;
    gap: 1rem;
    padding-bottom: 1.1rem;
    margin-bottom: 0.5rem;
    border-bottom: 1px solid rgba(128,128,128,0.25);
}
.eyebrow {
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    line-height: 1.5;
    padding-left: 0.7rem;
    margin-bottom: 0.6rem;
    border-left: 3px solid #1f8a70;
    opacity: 0.85;
}
.app-title {
    font-family: 'Manrope', 'DM Sans', sans-serif;
    font-size: 2.2rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    line-height: 1.15;
}
.app-sub {
    margin-top: 0.4rem;
    font-size: 1rem;
    opacity: 0.75;
}
.chip {
    display: inline-block;
    padding: 0.3rem 0.85rem;
    border: 1px solid rgba(31,138,112,0.6);
    background: rgba(31,138,112,0.12);
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 600;
    white-space: nowrap;
}

/* ---------- section titles ---------- */
.section-title {
    font-family: 'Manrope', 'DM Sans', sans-serif;
    font-size: 1.2rem;
    font-weight: 700;
    letter-spacing: -0.01em;
    line-height: 1.3;
    margin: 1.8rem 0 0.15rem 0;
    padding-left: 0.7rem;
    border-left: 3px solid #1f8a70;
}
.section-sub {
    font-size: 0.9rem;
    opacity: 0.7;
    margin: 0 0 0.8rem 0.95rem;
}
.card-title {
    font-weight: 700;
    font-size: 1rem;
    margin-bottom: 0.2rem;
}

/* ---------- sidebar ---------- */
.brand {
    font-family: 'Manrope', 'DM Sans', sans-serif;
    font-size: 1.35rem;
    font-weight: 800;
    letter-spacing: -0.02em;
}
.brand-sub { font-size: 0.8rem; opacity: 0.7; }
.pill {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    padding: 0.3rem 0.8rem;
    margin: 0.9rem 0 1rem 0;
    border: 1px solid rgba(128,128,128,0.35);
    border-radius: 999px;
    font-size: 0.85rem;
    font-weight: 600;
}
.dot {
    display: inline-block;
    width: 0.55rem;
    height: 0.55rem;
    border-radius: 50%;
}

/* ---------- cards and metrics ---------- */
[data-testid="stVerticalBlockBorderWrapper"] { border-radius: 14px; }

[data-testid="stMetric"] {
    background: rgba(128,128,128,0.06);
    border: 1px solid rgba(128,128,128,0.25);
    border-radius: 12px;
    padding: 14px 18px;
}
[data-testid="stMetricValue"] {
    font-family: 'Manrope', 'DM Sans', sans-serif;
    font-weight: 800;
}
[data-testid="stMetricValue"] > div {
    white-space: normal;
    overflow: visible;
    text-overflow: clip;
}
[data-testid="stMetricLabel"] p { white-space: normal; }

/* ---------- primary button ---------- */
button[kind="primary"],
button[data-testid="stBaseButton-primary"] {
    background: #1f7a68;
    border-color: #1f7a68;
    color: #ffffff;
    border-radius: 10px;
    font-weight: 700;
    padding: 0.45rem 1.6rem;
}
button[kind="primary"]:hover,
button[data-testid="stBaseButton-primary"]:hover {
    background: #145a4d;
    border-color: #145a4d;
    color: #ffffff;
}
button[kind="primary"] p,
button[data-testid="stBaseButton-primary"] p { color: #ffffff; }

/* ---------- charts: text follows the active theme ---------- */
.stPlotlyChart .infolayer text,
.stPlotlyChart .cartesianlayer text,
[data-testid="stPlotlyChart"] .infolayer text,
[data-testid="stPlotlyChart"] .cartesianlayer text {
    fill: currentColor !important;
}

</style>
"""

st.markdown(CSS, unsafe_allow_html=True)

# --------------------------------------------------
# 3. Helper functions
# --------------------------------------------------


@st.cache_data
def load_dataset():
    if not DATA_PATH.exists():
        return None
    return pd.read_csv(DATA_PATH)


def api_is_running():
    try:
        response = requests.get(f"{API_URL}/health", timeout=3)
        return response.status_code == 200
    except requests.exceptions.RequestException:
        return False


def call_predict(values):
    payload = {name: float(values[name]) for name in FEATURES}
    return requests.post(f"{API_URL}/predict", json=payload, timeout=15)


def section(title, subtitle=""):
    sub = f'<div class="section-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(
        f'<div class="section-title">{title}</div>{sub}',
        unsafe_allow_html=True,
    )


def status_pill(is_running):
    color = TEAL if is_running else CORAL
    text = "API connected" if is_running else "API not reachable"
    return (
        f'<div class="pill"><span class="dot" '
        f'style="background:{color}"></span>{text}</div>'
    )


def pretty_feature(feature):
    prefix, stat = feature.split("_", 1)
    return f"{VITALS[prefix]['name']} {STAT_LABELS[stat].lower()}"


def format_value(feature, value):
    if feature.endswith("_count"):
        return f"{value:.0f}"
    return f"{value:.2f}"


def summary_table(values):
    rows = {}
    for prefix, cfg in VITALS.items():
        rows[cfg["name"]] = {
            STAT_LABELS["mean"]: f"{values[f'{prefix}_mean']:.1f}",
            STAT_LABELS["min"]: f"{values[f'{prefix}_min']:.1f}",
            STAT_LABELS["max"]: f"{values[f'{prefix}_max']:.1f}",
            STAT_LABELS["std"]: f"{values[f'{prefix}_std']:.2f}",
            STAT_LABELS["count"]: f"{values[f'{prefix}_count']:.0f}",
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def style_figure(fig, height, title=None, margin=None):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans, sans-serif", size=13),
        margin=margin or dict(l=10, r=10, t=55, b=40),
    )

    if title:
        fig.update_layout(
            title=dict(
                text=title,
                x=0.5,
                xanchor="center",
                font=dict(size=15),
            )
        )

    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID)
    return fig


def score_chart(score, threshold):
    color = CORAL if score >= threshold else TEAL

    fig = go.Figure(
        go.Bar(
            x=[score],
            y=["Score"],
            orientation="h",
            marker_color=color,
            width=0.5,
            hovertemplate="Model score %{x:.3f}<extra></extra>",
        )
    )
    fig.add_vline(
        x=threshold,
        line_dash="dash",
        line_width=2,
        annotation_text=f"Threshold {threshold}",
        annotation_position="top",
    )
    fig.update_xaxes(
        range=[0, 1],
        tickvals=[0, 0.25, 0.5, 0.75, 1],
        title_text="Model score (0 to 1)",
    )
    fig.update_yaxes(visible=False)
    return style_figure(fig, height=190)


def shap_chart(contributions):
    # Reverse so that the largest contribution appears at the top
    ordered = list(reversed(contributions))
    labels = [
        f"{pretty_feature(item['feature'])} = "
        f"{format_value(item['feature'], item['input_value'])}"
        for item in ordered
    ]

    groups = (
        ("Raises model output", CORAL, lambda v: v > 0),
        ("Lowers model output", TEAL, lambda v: v <= 0),
    )

    fig = go.Figure()
    for name, color, keep in groups:
        idx = [
            k for k, item in enumerate(ordered)
            if keep(item["shap_value"])
        ]
        fig.add_trace(
            go.Bar(
                x=[ordered[k]["shap_value"] for k in idx],
                y=[labels[k] for k in idx],
                orientation="h",
                name=name,
                marker_color=color,
                customdata=[ordered[k]["feature"] for k in idx],
                hovertemplate=(
                    "%{customdata}<br>SHAP value %{x:.3f}"
                    "<extra></extra>"
                ),
            )
        )

    fig.update_yaxes(
        categoryorder="array",
        categoryarray=labels,
        automargin=True,
    )
    fig.update_xaxes(title_text="SHAP value")
    fig.update_layout(
        barmode="overlay",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="center",
            x=0.5,
        ),
    )
    return style_figure(
        fig,
        height=300,
        margin=dict(l=10, r=10, t=55, b=45),
    )


def vital_chart(prefix, values):
    cfg = VITALS[prefix]
    low = values[f"{prefix}_min"]
    high = values[f"{prefix}_max"]
    mean = values[f"{prefix}_mean"]

    axis_low = min(cfg["view"][0], low - 3)
    axis_high = max(cfg["view"][1], high + 3)

    fig = go.Figure()

    # Shaded abnormal zones and their boundary lines
    for zone_low, zone_high in cfg["abnormal"]:
        x0 = axis_low if zone_low is None else zone_low
        x1 = axis_high if zone_high is None else zone_high
        fig.add_vrect(
            x0=x0,
            x1=x1,
            fillcolor=ABNORMAL_FILL,
            line_width=0,
            layer="below",
        )
        for edge in (zone_low, zone_high):
            if edge is not None:
                fig.add_vline(
                    x=edge,
                    line_dash="dash",
                    line_width=1.5,
                    line_color=CORAL,
                )

    # Minimum to maximum range
    fig.add_trace(
        go.Scatter(
            x=[low, high],
            y=[0, 0],
            mode="lines",
            line=dict(width=10, color=TEAL),
            hoverinfo="skip",
        )
    )
    # Mean marker
    fig.add_trace(
        go.Scatter(
            x=[mean],
            y=[0],
            mode="markers",
            marker=dict(
                size=16,
                symbol="diamond",
                color="#ffffff",
                line=dict(width=2, color="#0f3d35"),
            ),
            hovertemplate="Mean %{x:.1f}<extra></extra>",
        )
    )

    fig.update_xaxes(range=[axis_low, axis_high])
    fig.update_yaxes(visible=False, range=[-1, 1])
    fig.update_layout(showlegend=False)

    return style_figure(
        fig,
        height=230,
        title=cfg["title"],
        margin=dict(l=15, r=15, t=55, b=35),
    )


# --------------------------------------------------
# 4. Page header
# --------------------------------------------------

st.caption("CLINICAL DECISION SUPPORT  ·  RESEARCH INTERFACE")
st.title("ICU Patient Monitoring")
st.write(
    "Explainable early-window analysis of heart rate, "
    "SpO₂ and respiration rate"
)
st.divider()

# --------------------------------------------------
# 5. Sidebar: API status and input mode
# --------------------------------------------------

with st.sidebar:
    st.markdown(
        '<div class="brand">ICU Monitor</div>'
        '<div class="brand-sub">Research interface</div>',
        unsafe_allow_html=True,
    )

    api_ok = api_is_running()
    st.markdown(status_pill(api_ok), unsafe_allow_html=True)

    if not api_ok:
        st.caption("Start the API in another terminal:")
        st.code(
            "python -m uvicorn main:app --reload", language="bash"
        )

    mode = st.radio("Input method", [MODE_DATASET, MODE_MANUAL])

# --------------------------------------------------
# 6. Patient input
# --------------------------------------------------

values = {}
actual_label = None
stay_id = None

section("Patient input", "Vital-sign summary from hours 0 to 6 of the ICU stay")

with st.container(border=True):

    if mode == MODE_DATASET:
        df = load_dataset()

        if df is None:
            st.error(
                f"Could not find {DATA_PATH.name}. Save dashboard.py in "
                "the same folder as prepared_dataset.csv, or use "
                "manual entry."
            )
            st.stop()

        stay_ids = sorted(df["patientunitstayid"].tolist())
        default_index = (
            stay_ids.index(DEFAULT_STAY)
            if DEFAULT_STAY in stay_ids
            else 0
        )

        with st.sidebar:
            stay_id = st.selectbox(
                "ICU stay ID", stay_ids, index=default_index
            )

        row = df[df["patientunitstayid"] == stay_id].iloc[0]
        medians = df[FEATURES].median()
        filled = []

        for name in FEATURES:
            value = row[name]
            if pd.isna(value):
                value = medians[name]
                filled.append(name)
            values[name] = float(value)

        actual_label = int(row["label"])

        st.markdown(
            f'<div class="card-title">ICU stay {stay_id}</div>',
            unsafe_allow_html=True,
        )
        st.table(summary_table(values))

        if filled:
            st.info(
                "Missing for this stay and filled with the dataset "
                "median: " + ", ".join(filled)
            )

        st.caption(
            "This stay was part of the model's training data, so this "
            "is a demonstration and not a test of performance."
        )

    else:
        columns = st.columns(3)
        for column, (prefix, cfg) in zip(columns, VITALS.items()):
            with column:
                st.markdown(
                    f'<div class="card-title">{cfg["name"]}</div>',
                    unsafe_allow_html=True,
                )
                for stat in ["mean", "min", "max", "std", "count"]:
                    name = f"{prefix}_{stat}"
                    values[name] = st.number_input(
                        STAT_LABELS[stat],
                        value=float(EXAMPLE[name]),
                        min_value=0.0 if stat in ("std", "count") else None,
                        key=name,
                    )

    run = st.button("Run model", type="primary")

# --------------------------------------------------
# 7. Prediction and results
# --------------------------------------------------

if run:
    try:
        response = call_predict(values)
    except requests.exceptions.RequestException:
        st.error(
            "Could not reach the API. Start it with: "
            "python -m uvicorn main:app --reload"
        )
        st.stop()

    if response.status_code != 200:
        st.error(f"API returned an error ({response.status_code}).")
        st.code(response.text)
        st.stop()

    result = response.json()
    score = result["model_score"]
    threshold = result["threshold_used"]
    contributions = result["top_contributing_features"]
    predicted = result["predicted_label"]

    section("Model output", "Prediction for hours 6 to 12 of the ICU stay")

    metric_cols = st.columns(3)
    with metric_cols[0]:
        st.metric(
            "Model score",
            f"{score:.3f}",
            help="Ranking score from the model. It is not a probability.",
        )
    with metric_cols[1]:
        st.metric(
            "Predicted label",
            "Flagged (1)" if predicted == 1 else "Not flagged (0)",
            help=f"Flagged when the score is at or above {threshold}.",
        )
    with metric_cols[2]:
        if actual_label is None:
            st.metric(
                "Recorded outcome",
                "Not available",
                help="Only available for stays from the dataset.",
            )
        else:
            st.metric(
                "Recorded outcome",
                "Positive (1)" if actual_label == 1 else "Negative (0)",
                help=(
                    "Rule-defined label for hours 6 to 12 of this stay. "
                    "It is not a clinical diagnosis."
                ),
            )

    left, right = st.columns([2, 3])

    with left:
        with st.container(border=True):
            st.markdown(
                '<div class="card-title">Score against threshold</div>',
                unsafe_allow_html=True,
            )
            st.plotly_chart(
                score_chart(score, threshold),
                theme="streamlit",
                config={"displayModeBar": False},
                use_container_width=True,
            )
            st.write(result["interpretation"])
            top = contributions[0]
            st.caption(
                f"Largest contribution: {pretty_feature(top['feature'])} "
                f"({top['direction']})."
            )
            st.caption(
                f"Threshold {threshold}: {result['threshold_status']}."
            )

    with right:
        with st.container(border=True):
            st.markdown(
                '<div class="card-title">'
                'Top 5 contributing features (SHAP)</div>',
                unsafe_allow_html=True,
            )
            st.plotly_chart(
                shap_chart(contributions),
                theme="streamlit",
                config={"displayModeBar": False},
                use_container_width=True,
            )
            st.caption(
                "SHAP shows how the model reached its output. It does "
                "not show causes or clinical importance. "
                f"Base value: {result['shap_base_value']:.3f}."
            )

    section(
        "Vital-sign ranges",
        "Minimum to maximum in the first 6 hours. The diamond marks "
        "the mean and shaded zones mark the abnormal ranges used to "
        "define the research outcome.",
    )

    chart_cols = st.columns(3)
    for column, prefix in zip(chart_cols, VITALS):
        with column:
            with st.container(border=True):
                st.plotly_chart(
                    vital_chart(prefix, values),
                    theme="streamlit",
                    config={"displayModeBar": False},
                    use_container_width=True,
                )
                st.caption(
                    f"Min {values[f'{prefix}_min']:.1f} · "
                    f"Mean {values[f'{prefix}_mean']:.1f} · "
                    f"Max {values[f'{prefix}_max']:.1f} · "
                    f"{values[f'{prefix}_count']:.0f} readings"
                )

else:
    st.caption(
        "Choose a patient and press Run model to see the prediction "
        "and its explanation."
    )

# --------------------------------------------------
