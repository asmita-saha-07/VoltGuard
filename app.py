import inspect
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path

BASE = Path(__file__).parent
st.set_page_config(page_title="VoltGuard", page_icon="🔋", layout="wide")

# ---------- look and feel ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

.stApp, .stApp p, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp li,
[data-testid="stMarkdownContainer"],
[data-testid="stCaptionContainer"],
[data-testid="stMetricLabel"],
[data-testid="stMetricValue"],
[data-testid="stMetricDelta"] {
    font-family: -apple-system, BlinkMacSystemFont, 'SF Pro Text', 'Inter', 'Segoe UI', sans-serif !important;
    -webkit-font-smoothing: antialiased;
}

h1 { font-weight: 700; letter-spacing: -0.5px; }
h3 { font-weight: 600; letter-spacing: -0.2px; }

[data-testid="stMetric"] {
    background: #131C2E;
    border: 1px solid #1F2B44;
    border-radius: 14px;
    padding: 14px 18px;
}

#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 2.5rem; max-width: 1100px; }
</style>
""", unsafe_allow_html=True)

# ---------- shared settings ----------
NAMES = {"LinearReg": "Linear regression", "Linear": "Linear regression",
         "RandomFOrest": "Random forest", "RandomForest": "Random forest", "Forest": "Random forest",
         "XGBR": "XGBoost", "XGBoost": "XGBoost"}

MODEL_COLORS = {"Linear regression": "#00E5A0", "Ridge": "#A78BFA",
                "Random forest": "#38BDF8", "XGBoost": "#F472B6",
                "ANN": "#FBBF24", "LSTM": "#FB923C"}
CELL_COLORS = {"B0005": "#00E5A0", "B0006": "#38BDF8", "B0007": "#FBBF24", "B0018": "#F472B6"}
FALLBACK = ["#A78BFA", "#FB923C", "#34D399", "#60A5FA"]
BASELINE_COLOR = "#64748B"

PLOT_FONT = "-apple-system, BlinkMacSystemFont, SF Pro Text, Inter, Segoe UI, sans-serif"
GRID = "rgba(255,255,255,0.07)"


def style(fig, height):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        margin=dict(l=10, r=10, t=30, b=10),
        font=dict(family=PLOT_FONT, color="#C9D4E5"),
    )
    return fig


_HAS_WIDTH = "width" in inspect.signature(st.plotly_chart).parameters


def show(fig):
    """Full-width chart that works on both older and newer Streamlit versions."""
    if _HAS_WIDTH:
        st.plotly_chart(fig, width="stretch")
    else:
        show(fig)


# ---------- data loaders ----------
@st.cache_data
def load_degradation():
    df = pd.read_csv(BASE / "data" / "cleaned" / "processed.csv")
    return df.sort_values(["battery_id", "cycle"])


@st.cache_data
def load_scores():
    frames = []
    for fname, keep in [("ml_results.csv", None), ("dl_results.csv", ["ANN", "LSTM"])]:
        p = BASE / "results" / fname
        if not p.exists():
            continue
        d = pd.read_csv(p)
        if keep:
            d = d[d["model"].isin(keep)]
        d["family"] = "classic" if keep is None else "neural"
        frames.append(d)
    if not frames:
        return None
    out = pd.concat(frames, ignore_index=True)
    out["model"] = out["model"].map(lambda m: NAMES.get(m, m))
    return out


@st.cache_data
def load_predictions():
    p = BASE / "results" / "predictions.csv"
    if not p.exists():
        return None
    d = pd.read_csv(p)
    needed = {"testcell", "model", "cycle", "actual", "predicted"}
    if not needed.issubset(d.columns):
        return None
    d["model"] = d["model"].map(lambda m: NAMES.get(m, m))
    return d


def baseline_for(src, choice):
    if src.empty:
        return None
    s = src if choice.startswith("All") else src[src["testcell"] == choice]
    if s.empty:
        return None
    return s.groupby("testcell")["baseline"].first().mean()


# ---------- page ----------
st.title("VoltGuard")
st.caption("How four lithium-ion cells lose capacity over repeated charge and discharge cycles")

# ===== 1. degradation =====
df = load_degradation()

summary = df.groupby("battery_id").agg(
    cycles=("cycle", "max"), first=("SOH", "first"), last=("SOH", "last"))

cols = st.columns(len(summary))
for col, (cell, row) in zip(cols, summary.iterrows()):
    drop = (row["last"] - row["first"]) * 100
    col.metric(cell, f"{row['last']:.2f}",
               f"{drop:.0f} pts over {int(row['cycles'])} cycles")

fig = go.Figure()
for i, (cell, g) in enumerate(df.groupby("battery_id")):
    fig.add_trace(go.Scatter(
        x=g["cycle"], y=g["SOH"], mode="lines", name=cell,
        line=dict(color=CELL_COLORS.get(cell, FALLBACK[i % len(FALLBACK)]), width=2.5),
        hovertemplate="cycle %{x}<br>SOH %{y:.3f}<extra>" + cell + "</extra>"))
style(fig, 460)
fig.update_layout(
    hovermode="x unified",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    xaxis=dict(title="Discharge cycle", gridcolor=GRID),
    yaxis=dict(title="State of health (SOH)", gridcolor=GRID))
show(fig)
st.caption("SOH = discharge capacity divided by the cell's own starting capacity "
           "(median of its first 5 cycles).")

st.divider()

# ===== 2. model results =====
st.subheader("How well do the models do on a battery they never saw?")
scores = load_scores()

if scores is None:
    st.info("Add results/ml_results.csv (and dl_results.csv) to show model results here.")
else:
    cells = sorted(scores["testcell"].unique())
    choice = st.selectbox("Held-out battery", ["All four (average)"] + cells)

    d = scores if choice.startswith("All") else scores[scores["testcell"] == choice]
    per_model = d.groupby("model")["mae"].mean()

    classic = scores[scores["family"] == "classic"]
    neural = scores[scores["family"] == "neural"]
    base = baseline_for(classic if not classic.empty else scores, choice)

    bars = pd.DataFrame({
        "name": list(per_model.index) + ["Guess the average"],
        "mae": list(per_model.values) + [base],
        "color": [MODEL_COLORS.get(m, "#94A3B8") for m in per_model.index] + [BASELINE_COLOR],
    }).dropna().sort_values("mae")

    fig2 = go.Figure(go.Bar(
        x=bars["mae"], y=bars["name"], orientation="h",
        marker_color=bars["color"],
        text=[f"{v:.3f}" for v in bars["mae"]], textposition="outside",
        hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
    style(fig2, 80 + 52 * len(bars))
    fig2.update_layout(
        xaxis=dict(title="Mean absolute error in SOH (lower is better)", gridcolor=GRID),
        yaxis=dict(autorange="reversed"))
    show(fig2)

    note = ("The grey bar is what you get by always guessing the average SOH of the training cells. ")
    nb = baseline_for(neural, choice)
    if nb is not None:
        note += (f"The neural networks (ANN, LSTM) are scored on windowed rows, "
                 f"with their own guess-the-average baseline of {nb:.3f}.")
    st.caption(note)

st.divider()


with st.expander("Limitations"):
    st.markdown("""
- **Only four cells.** With so few test cells, a single cell can change which model looks best.
- **Neural networks were unstable.** They were trained once per test cell, and an LSTM run
  averaged 0.073 error in one run and 0.087 in another, so small gaps between them are noise.
- **Different rows for neural models.** They read windows of 10 cycles, so each cell loses
  its first 9 cycles when they are scored.
- **Linear regression was weak on B0007.** I did not test why.
- **This page shows saved validation results.** It is not a live predictor.
""")
    st.caption("Data: NASA Prognostics Center of Excellence Li-ion battery aging dataset.")
