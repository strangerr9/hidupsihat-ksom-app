"""
HidupSihat Malaysia - KSOM Customer Grouping & Programme Recommender
STINK3014 Assignment 02, Task 5

Run locally:   streamlit run app.py
Everything (cluster labels, descriptions, programmes) is read from
model/ksom_model.json, so re-running hidupsihat_clustering.py with new
LLM labels and copying the new JSON here updates the app. Nothing is hardcoded.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from hs_model import FEATURES, FEATURE_INFO, load_model, predict

APP_DIR = Path(__file__).parent
MODEL_PATH = APP_DIR / "model" / "ksom_model.json"

# One colour per cluster id (0-based). Matches the order used in the report figures.
PALETTE = ["#E4572E", "#17BEBB", "#76B041", "#FFC914", "#7B5EA7", "#2E86AB",
           "#F18F01", "#C73E1D", "#3B1F2B", "#6C757D"]

# Input widgets: (min, max, default, step). Limits are a bit wider than the
# training data so unusual inputs (e.g. customer D) can still be tested;
# hs_model warns when a value is outside the training range.
INPUT_SPEC = {
    "Age":           (15, 90, 35, 1),
    "BMI":           (10.0, 60.0, 25.0, 0.1),
    "Workout_Freq":  (0, 14, 3, 1),
    "Avg_Steps":     (0, 30000, 7000, 100),
    "Monthly_Spend": (0, 1000, 150, 5),
    "Stress_Level":  (1, 10, 5, 1),
    "Sleep_Hours":   (0.0, 14.0, 7.0, 0.1),
    "Diet_Quality":  (1, 10, 5, 1),
}

# The four new customers from the brief (Task 3d), handy for the demo.
BRIEF_CUSTOMERS = {
    "A": {"Age": 50, "BMI": 28.0, "Workout_Freq": 6, "Avg_Steps": 6638, "Monthly_Spend": 60,
          "Stress_Level": 3, "Sleep_Hours": 7.9, "Diet_Quality": 5},
    "B": {"Age": 28, "BMI": 34.1, "Workout_Freq": 7, "Avg_Steps": 2000, "Monthly_Spend": 87,
          "Stress_Level": 3, "Sleep_Hours": 7.0, "Diet_Quality": 6},
    "C": {"Age": 44, "BMI": 23.0, "Workout_Freq": 5, "Avg_Steps": 8000, "Monthly_Spend": 300,
          "Stress_Level": 5, "Sleep_Hours": 8.0, "Diet_Quality": 3},
    "D": {"Age": 25, "BMI": 21.0, "Workout_Freq": 8, "Avg_Steps": 10000, "Monthly_Spend": 200,
          "Stress_Level": 7, "Sleep_Hours": 6.0, "Diet_Quality": 4},
}

PRETTY = {f: f.replace("_", " ") for f in FEATURES}

st.set_page_config(page_title="HidupSihat KSOM Recommender", page_icon="💪", layout="wide")


@st.cache_resource
def get_model(mtime):  # mtime in the key -> reload when the JSON file changes
    return load_model(MODEL_PATH)


model = get_model(MODEL_PATH.stat().st_mtime)
clusters = model["clusters"]
cluster_ids = sorted(int(k) for k in clusters)
colour = {cid: PALETTE[cid % len(PALETTE)] for cid in cluster_ids}


# ---------------------------------------------------------------- helpers
def to_py(v, step):
    return float(v) if isinstance(step, float) else int(v)


def set_inputs(values):
    for f in FEATURES:
        st.session_state[f"in_{f}"] = to_py(values[f], INPUT_SPEC[f][3])
    st.session_state.pop("result", None)


def som_map_figure(bmu=None):
    """Cluster map of the 10x10 SOM grid, coloured by cluster, hit counts as text."""
    nc = model["_neuron_cluster"]
    hits = np.asarray(model["hits"])
    rows, cols = nc.shape
    fig = go.Figure()
    for cid in cluster_ids:
        r, c = np.where(nc == cid)
        fig.add_trace(go.Scatter(
            x=c, y=r, mode="markers+text",
            marker=dict(symbol="square", size=34, color=colour[cid], opacity=0.85,
                        line=dict(width=1, color="white")),
            text=[str(hits[i, j]) for i, j in zip(r, c)],
            textfont=dict(size=10, color="black"),
            name=f'{clusters[str(cid)]["name"]}: {clusters[str(cid)]["label"]}',
            hovertemplate="neuron (%{y}, %{x})<br>members mapped: %{text}<extra>"
                          + clusters[str(cid)]["name"] + "</extra>",
        ))
    if bmu is not None:
        fig.add_trace(go.Scatter(
            x=[bmu[1]], y=[bmu[0]], mode="markers", name="This customer (BMU)",
            marker=dict(symbol="star", size=30, color="black", line=dict(width=2, color="white")),
            hovertemplate="Best-matching unit (%{y}, %{x})<extra></extra>",
        ))
    fig.update_layout(
        height=470, margin=dict(l=10, r=10, t=10, b=10),
        xaxis=dict(range=[-0.6, cols - 0.4], showgrid=False, zeroline=False, dtick=1, title="SOM column"),
        yaxis=dict(range=[rows - 0.4, -0.6], showgrid=False, zeroline=False, dtick=1, title="SOM row",
                   scaleanchor="x"),
        legend=dict(orientation="h", yanchor="top", y=-0.12, x=0),
        plot_bgcolor="white",
    )
    return fig


def profile_figure(z_customer, cid):
    """Customer vs cluster centroid, in z-scores (SD from the average member)."""
    feats = [PRETTY[f] for f in FEATURES]
    zc = clusters[str(cid)]["z"]
    fig = go.Figure()
    fig.add_trace(go.Bar(y=feats, x=[zc[f] for f in FEATURES], orientation="h",
                         name=f'{clusters[str(cid)]["name"]} average', marker_color=colour[cid], opacity=0.55))
    fig.add_trace(go.Bar(y=feats, x=[z_customer[f] for f in FEATURES], orientation="h",
                         name="This customer", marker_color="#333333"))
    fig.add_vline(x=0, line_width=1, line_color="grey")
    fig.update_layout(barmode="group", height=420, margin=dict(l=10, r=10, t=10, b=10),
                      xaxis_title="z-score (0 = average member)", yaxis=dict(autorange="reversed"),
                      legend=dict(orientation="h", yanchor="top", y=-0.15, x=0))
    return fig


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Model")
    g = model["som_grid"]
    st.markdown(
        f"- **Kohonen SOM** {g[0]}×{g[1]} grid, {len(FEATURES)} inputs\n"
        f"- Learning rate **{model['som_lr']}**, **{model['som_epochs']}** epochs, σ₀ = {model['som_sigma']}\n"
        f"- Quantisation error **{model['som_QE']:.3f}**\n"
        f"- Topographic error **{model['som_TE']:.3f}**\n"
        f"- Neurons grouped into **K = {model['k']}** clusters"
    )
    st.caption(f"Model file built {model.get('created', '?')}")
    st.divider()
    st.subheader("Try a customer from the brief")
    cols = st.columns(4)
    for col, name in zip(cols, BRIEF_CUSTOMERS):
        if col.button(name, width="stretch"):
            set_inputs(BRIEF_CUSTOMERS[name])
    if st.button("Reset to defaults", width="stretch"):
        set_inputs({f: INPUT_SPEC[f][2] for f in FEATURES})

# ---------------------------------------------------------------- header
st.title("💪 HidupSihat Malaysia: Customer Grouping & Programme Recommender")
st.caption("Enter a member's lifestyle data. The trained Kohonen Self-Organising Map finds the "
           "best-matching neuron, assigns the customer group, and recommends programme(s).")

tab_predict, tab_clusters, tab_batch, tab_about = st.tabs(
    ["🔍 New customer", "📊 Customer groups", "📁 Batch (CSV)", "ℹ️ How it works"])

# ---------------------------------------------------------------- tab 1
with tab_predict:
    left, right = st.columns([1, 1.35], gap="large")
    with left:
        st.subheader("Lifestyle information")
        with st.form("customer_form"):
            values = {}
            c1, c2 = st.columns(2)
            for i, f in enumerate(FEATURES):
                lo, hi, default, step = INPUT_SPEC[f]
                unit, desc = FEATURE_INFO[f]
                key = f"in_{f}"
                if key not in st.session_state:
                    st.session_state[key] = default
                values[f] = (c1 if i % 2 == 0 else c2).number_input(
                    f"{PRETTY[f]} ({unit})", min_value=lo, max_value=hi, step=step, key=key, help=desc)
            submitted = st.form_submit_button("Predict group & recommend", type="primary",
                                              width="stretch")
        if submitted:
            st.session_state["result"] = (dict(values), predict(model, values))

    with right:
        if "result" not in st.session_state:
            st.info("Fill in the form (or pick customer A–D in the sidebar) and press **Predict**.")
            st.plotly_chart(som_map_figure(), width="stretch", key="chart1")
        else:
            inputs, r = st.session_state["result"]
            cid = r["cluster_id"]
            st.markdown(
                f"<div style='border-left:8px solid {colour[cid]};padding:10px 16px;"
                f"background:#f7f7f9;border-radius:6px'>"
                f"<div style='font-size:0.9rem;color:#666'>Predicted group</div>"
                f"<div style='font-size:1.6rem;font-weight:700'>{r['cluster_name']}: {r['cluster_label']}</div>"
                f"<div style='color:#444'>{r['description']}</div></div>",
                unsafe_allow_html=True)
            st.write("")
            st.markdown("#### ✅ Recommended programme(s)")
            for i, p in enumerate(r["programmes"], 1):
                st.success(f"**{i}. {p}**")
            if r["personal_notes"]:
                st.markdown("#### 📝 Personal notes for this member")
                for n in r["personal_notes"]:
                    st.warning(n)
            if r["out_of_range"] or r["unusual_profile"]:
                msgs = []
                if r["out_of_range"]:
                    msgs.append("Outside the range seen in training: "
                                + ", ".join(PRETTY[f] for f in r["out_of_range"]) + ".")
                if r["unusual_profile"]:
                    msgs.append(f"Unusual profile: distance to its neuron is {r['bmu_distance']:.2f}, "
                                f"larger than 95% of training members ({model['bmu_distance_p95']:.2f}). "
                                "Treat the group as a best guess and review manually.")
                st.error("⚠️ " + " ".join(msgs))
            m1, m2, m3 = st.columns(3)
            m1.metric("Best-matching neuron", f"({r['bmu'][0]}, {r['bmu'][1]})")
            m2.metric("Distance to neuron", f"{r['bmu_distance']:.2f}")
            m3.metric("Group size (training)", clusters[str(cid)]["size"])

    if "result" in st.session_state:
        inputs, r = st.session_state["result"]
        st.divider()
        a, b = st.columns(2, gap="large")
        with a:
            st.markdown("**Where the customer lands on the SOM** (★ = best-matching neuron, numbers = members per neuron)")
            st.plotly_chart(som_map_figure(r["bmu"]), width="stretch", key="chart2")
        with b:
            st.markdown(f"**Customer vs {r['cluster_name']} average** (z-scores)")
            st.plotly_chart(profile_figure(r["z_scores"], r["cluster_id"]), width="stretch", key="chart3")

# ---------------------------------------------------------------- tab 2
with tab_clusters:
    st.subheader("Customer groups found by the KSOM")
    rows = []
    for cid in cluster_ids:
        c = clusters[str(cid)]
        row = {"Group": c["name"], "Label": c["label"], "Members": c["size"],
               "Programme(s)": " + ".join(c["programmes"])}
        row.update({PRETTY[f]: round(c["mean"][f], 1) for f in FEATURES})
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    cols = st.columns(len(cluster_ids))
    for col, cid in zip(cols, cluster_ids):
        c = clusters[str(cid)]
        with col:
            st.markdown(f"<div style='border-top:6px solid {colour[cid]};padding-top:6px'>"
                        f"<b>{c['name']}</b><br>{c['label']}</div>", unsafe_allow_html=True)
            st.caption(c.get("description", ""))
            for p in c["programmes"]:
                st.markdown(f"- {p}")

    st.markdown("**Cluster centroids in z-scores** (red = above average, blue = below)")
    zmat = np.array([[clusters[str(cid)]["z"][f] for f in FEATURES] for cid in cluster_ids])
    hm = go.Figure(go.Heatmap(z=zmat, x=[PRETTY[f] for f in FEATURES],
                              y=[f'{clusters[str(c)]["name"]}: {clusters[str(c)]["label"]}' for c in cluster_ids],
                              colorscale="RdBu_r", zmid=0, text=np.round(zmat, 2), texttemplate="%{text}"))
    hm.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), yaxis=dict(autorange="reversed"))
    st.plotly_chart(hm, width="stretch", key="chart4")
    st.markdown("**SOM cluster map**")
    st.plotly_chart(som_map_figure(), width="stretch", key="chart5")

# ---------------------------------------------------------------- tab 3
with tab_batch:
    st.subheader("Score many customers at once")
    st.caption("Upload a CSV with these columns: " + ", ".join(FEATURES))
    template = pd.DataFrame([dict(BRIEF_CUSTOMERS[k], customer=k) for k in BRIEF_CUSTOMERS])[["customer"] + FEATURES]
    st.download_button("Download template CSV (customers A–D)", template.to_csv(index=False),
                       "hidupsihat_template.csv", "text/csv")
    up = st.file_uploader("CSV file", type="csv")
    if up is not None:
        try:
            df = pd.read_csv(up)
            missing = [f for f in FEATURES if f not in df.columns]
            if missing:
                st.error("Missing columns: " + ", ".join(missing))
            else:
                df = df.dropna(subset=FEATURES)
                out = []
                for _, row in df.iterrows():
                    res = predict(model, {f: float(row[f]) for f in FEATURES})
                    out.append({"Group": res["cluster_name"], "Label": res["cluster_label"],
                                "Programme(s)": " + ".join(res["programmes"]),
                                "Personal notes": " ".join(res["personal_notes"]),
                                "Unusual profile": res["unusual_profile"],
                                "BMU": str(res["bmu"]), "BMU distance": round(res["bmu_distance"], 3)})
                result = pd.concat([df.reset_index(drop=True), pd.DataFrame(out)], axis=1)
                st.dataframe(result, hide_index=True, width="stretch")
                st.bar_chart(result["Group"].value_counts().sort_index())
                st.download_button("Download results CSV", result.to_csv(index=False),
                                   "hidupsihat_predictions.csv", "text/csv")
        except Exception as e:  # keep the app alive on a bad file
            st.error(f"Could not read the file: {e}")

# ---------------------------------------------------------------- tab 4
with tab_about:
    st.subheader("How the prediction works")
    st.markdown(f"""
1. **Scale.** The 8 inputs are converted to z-scores with the same StandardScaler used in training
   (mean and SD of the 500 HidupSihat members).
2. **Find the best-matching unit (BMU).** The app computes the Euclidean distance from the customer
   to all {g[0] * g[1]} neuron weight vectors of the trained {g[0]}×{g[1]} Kohonen SOM and picks the closest neuron.
3. **Map neuron → group.** After training, the neuron weight vectors were clustered into K = {model['k']}
   groups. The customer gets the group of their BMU.
4. **Recommend.** Each group has programme(s) from rules based on its centroid
   (e.g. high stress + short sleep → Stress Management and Sleep Improvement).
   Personal notes are added from the customer's own values, because members of the same group
   do not have identical needs.
5. **Sanity checks.** Values outside the training range, and customers much farther from their neuron
   than normal, are flagged so a coach can review them.

Labels, descriptions and programmes all come from `model/ksom_model.json`, produced by the Task 1–4 code.
""")
    st.caption("STINK3014 Neural Networks, Assignment 02 (Task 5). Prototype for academic use; "
               "not medical advice.")
