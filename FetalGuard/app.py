"""
FetalGuard AI — Streamlit App
Run AFTER train_model.py has generated fetal_model.pkl and model_meta.json.
    streamlit run app.py
"""

import streamlit as st
import pickle
import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

st.set_page_config(page_title="FetalGuard AI", page_icon="🫀",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Sans:wght@300;400;500;600&display=swap');
:root {
    --bg:#0a0e1a; --surface:#111827; --border:#1e2d45;
    --normal:#22c55e; --suspect:#f59e0b; --pathological:#ef4444;
    --accent:#3b82f6; --text:#e2e8f0; --muted:#64748b;
}
html,body,[class*="css"] { font-family:'DM Sans',sans-serif; background-color:var(--bg)!important; color:var(--text); }
[data-testid="stSidebar"] { background:var(--surface)!important; border-right:1px solid var(--border); }
[data-testid="stSidebar"] label,[data-testid="stSidebar"] p { color:var(--text)!important; font-size:0.82rem!important; }
.main .block-container { padding:2rem 2.5rem; max-width:1400px; }
.hero-title { font-family:'DM Serif Display',serif; font-size:2.8rem;
    background:linear-gradient(135deg,#e2e8f0 0%,#93c5fd 50%,#818cf8 100%);
    -webkit-background-clip:text; -webkit-text-fill-color:transparent; background-clip:text;
    margin:0; line-height:1.15; }
.hero-sub { color:var(--muted); font-size:0.95rem; margin-top:0.4rem; font-weight:300; letter-spacing:0.5px; }
.stat-card { background:var(--surface); border:1px solid var(--border); border-radius:12px; padding:1.2rem 1.5rem; text-align:center; }
.stat-card .value { font-family:'DM Serif Display',serif; font-size:1.8rem; color:#93c5fd; }
.stat-card .label { font-size:0.7rem; color:var(--muted); text-transform:uppercase; letter-spacing:1px; margin-top:0.2rem; }
.result-normal       { border-left:4px solid var(--normal);       background:rgba(34,197,94,0.07); }
.result-suspect      { border-left:4px solid var(--suspect);      background:rgba(245,158,11,0.07); }
.result-pathological { border-left:4px solid var(--pathological); background:rgba(239,68,68,0.07); }
.result-card { border-radius:14px; padding:2rem; margin:1rem 0; }
.result-label { font-family:'DM Serif Display',serif; font-size:2.2rem; }
.result-desc  { font-size:0.9rem; color:var(--muted); margin-top:0.5rem; }
.badge-normal       { background:rgba(34,197,94,0.15);  color:#4ade80; border:1px solid rgba(34,197,94,0.3);  border-radius:6px; padding:.25rem .7rem; font-size:.8rem; font-weight:600; }
.badge-suspect      { background:rgba(245,158,11,0.15); color:#fbbf24; border:1px solid rgba(245,158,11,0.3); border-radius:6px; padding:.25rem .7rem; font-size:.8rem; font-weight:600; }
.badge-pathological { background:rgba(239,68,68,0.15);  color:#f87171; border:1px solid rgba(239,68,68,0.3);  border-radius:6px; padding:.25rem .7rem; font-size:.8rem; font-weight:600; }
.section-header { font-size:.7rem; letter-spacing:2px; text-transform:uppercase; color:var(--muted); margin-bottom:1rem; border-bottom:1px solid var(--border); padding-bottom:.5rem; }
hr { border-color:var(--border)!important; margin:1.5rem 0; }
.stButton>button { background:linear-gradient(135deg,#3b82f6,#6366f1)!important; color:white!important; border:none!important;
    border-radius:10px!important; font-family:'DM Sans',sans-serif!important; font-weight:600!important;
    font-size:1rem!important; padding:.7rem 2rem!important; width:100%; }
.stButton>button:hover { transform:translateY(-1px)!important; box-shadow:0 8px 24px rgba(99,102,241,.4)!important; }
.stTabs [data-baseweb="tab-list"] { background:var(--surface); border-radius:10px; padding:4px; gap:4px; }
.stTabs [data-baseweb="tab"]      { border-radius:8px!important; color:var(--muted)!important; font-size:.85rem; }
.stTabs [aria-selected="true"]    { background:var(--accent)!important; color:white!important; }
</style>
""", unsafe_allow_html=True)

# ─── Load artifacts ──────────────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    try:
        with open("fetal_model.pkl", "rb") as f:
            model = pickle.load(f)
        with open("model_meta.json") as f:
            meta = json.load(f)
        return model, meta
    except FileNotFoundError as e:
        st.error(f"❌ Missing file: {e}\n\nRun `python train_model.py` first.")
        st.stop()

model, meta = load_artifacts()
FEATURES    = meta["feature_names"]
CLASS_NAMES = meta["class_names"]
RANGES      = meta["feature_ranges"]

# ─── Sidebar inputs ──────────────────────────────────────────────────────────────
def make_slider(label, feat, step):
    r = RANGES[feat]
    lo, hi, mean = float(r["min"]), float(r["max"]), float(r["mean"])
    step = float(step)
    default = max(lo, min(hi, round(round(mean / step) * step, 6)))
    return st.slider(label, lo, hi, default, step, format="%.4g")

with st.sidebar:
    st.markdown("### 🎛️ CTG Parameters")
    st.caption("Adjust each reading from the cardiotocogram")
    inputs = {}
    inputs["baseline value"] = make_slider("Baseline FHR (bpm)", "baseline value", 1.0)

    st.markdown("#### Event Rates (per second)")
    inputs["accelerations"]            = make_slider("Accelerations",           "accelerations",           0.001)
    inputs["fetal_movement"]           = make_slider("Fetal Movement",          "fetal_movement",          0.001)
    inputs["uterine_contractions"]     = make_slider("Uterine Contractions",    "uterine_contractions",    0.001)
    inputs["light_decelerations"]      = make_slider("Light Decelerations",     "light_decelerations",     0.001)
    inputs["severe_decelerations"]     = make_slider("Severe Decelerations",    "severe_decelerations",    0.001)
    inputs["prolongued_decelerations"] = make_slider("Prolonged Decelerations", "prolongued_decelerations",0.001)

    st.markdown("#### Short-Term Variability")
    inputs["abnormal_short_term_variability"]      = make_slider("Abnormal STV (%)", "abnormal_short_term_variability",      1.0)
    inputs["mean_value_of_short_term_variability"] = make_slider("Mean STV",         "mean_value_of_short_term_variability", 0.1)

    st.markdown("#### Long-Term Variability")
    inputs["percentage_of_time_with_abnormal_long_term_variability"] = make_slider(
        "Abnormal LTV (%)", "percentage_of_time_with_abnormal_long_term_variability", 1.0)
    inputs["mean_value_of_long_term_variability"] = make_slider("Mean LTV", "mean_value_of_long_term_variability", 0.5)

    st.markdown("#### CTG Histogram")
    inputs["histogram_width"]            = make_slider("Width",    "histogram_width",            1.0)
    inputs["histogram_min"]              = make_slider("Min",      "histogram_min",              1.0)
    inputs["histogram_max"]              = make_slider("Max",      "histogram_max",              1.0)
    inputs["histogram_number_of_peaks"]  = make_slider("# Peaks",  "histogram_number_of_peaks",  1.0)
    inputs["histogram_number_of_zeroes"] = make_slider("# Zeroes", "histogram_number_of_zeroes", 1.0)
    inputs["histogram_mode"]             = make_slider("Mode",     "histogram_mode",             1.0)
    inputs["histogram_mean"]             = make_slider("Mean",     "histogram_mean",             1.0)
    inputs["histogram_median"]           = make_slider("Median",   "histogram_median",           1.0)
    inputs["histogram_variance"]         = make_slider("Variance", "histogram_variance",         1.0)
    inputs["histogram_tendency"]         = st.select_slider("Tendency", [-1, 0, 1], value=0)

# ─── Predict ────────────────────────────────────────────────────────────────────
X_input    = np.array([[inputs[f] for f in FEATURES]])
proba      = model.predict_proba(X_input)[0]
pred_class = int(np.argmax(proba))
pred_label = CLASS_NAMES[pred_class]
confidence = proba[pred_class]

CLASS_COLOR = {"Normal":"#22c55e","Suspect":"#f59e0b","Pathological":"#ef4444"}
CLASS_BG    = {"Normal":"result-normal","Suspect":"result-suspect","Pathological":"result-pathological"}
CLASS_EMOJI = {"Normal":"✅","Suspect":"⚠️","Pathological":"🚨"}

def hex_to_rgba(hex_color, alpha_hex='22'):
    """Convert hex color to rgba format. alpha_hex is a 2-char hex value (e.g., '22' for ~0.13 opacity)."""
    hex_color = hex_color.lstrip('#')
    r, g, b = int(hex_color[0:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16)
    alpha = int(alpha_hex, 16) / 255.0
    return f'rgba({r},{g},{b},{alpha:.2f})'
CLASS_DESC  = {
    "Normal":       "Fetal heart rate patterns are within normal range. No immediate intervention required.",
    "Suspect":      "Some abnormal patterns detected. Further monitoring and clinical assessment recommended.",
    "Pathological": "Critical abnormalities detected. Immediate clinical evaluation and intervention may be required.",
}

def normalize(feat, val):
    lo = float(RANGES[feat]["min"]); hi = float(RANGES[feat]["max"])
    return (val - lo) / (hi - lo) if hi > lo else 0.5

# ─── Header ──────────────────────────────────────────────────────────────────────
col_h1, col_h2 = st.columns([3, 1])
with col_h1:
    st.markdown('<p class="hero-title">FetalGuard AI</p>', unsafe_allow_html=True)
    st.markdown('<p class="hero-sub">Cardiotocogram-based fetal health classification · Optuna-tuned LightGBM</p>',
                unsafe_allow_html=True)
with col_h2:
    metrics = [
        ("Accuracy",     f"{meta['accuracy']*100:.1f}%"),
        ("Balanced Acc", f"{meta.get('balanced_accuracy', 0)*100:.1f}%"),
        ("F1 Macro",     f"{meta.get('f1_macro', 0)*100:.1f}%"),
        ("ROC-AUC",      f"{meta['roc_auc']*100:.1f}%"),
    ]
    # First row
    c1, c2 = st.columns(2)
    for col, (label, value) in zip([c1, c2], metrics[:2]):
        with col:
            st.markdown(f'<div class="stat-card"><div class="value">{value}</div>'
                        f'<div class="label">{label}</div></div>', unsafe_allow_html=True)
    # Second row
    c3, c4 = st.columns(2)
    for col, (label, value) in zip([c3, c4], metrics[2:]):
        with col:
            st.markdown(f'<div class="stat-card"><div class="value">{value}</div>'
                        f'<div class="label">{label}</div></div>', unsafe_allow_html=True)

st.markdown("---")

# ─── Tabs ────────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["📊 Prediction & Analysis", "📈 Feature Importance", "ℹ️ Model Info"])

# ── Tab 1 ────────────────────────────────────────────────────────────────────────
with tab1:
    st.markdown('<div class="section-header">5-Fold Cross-Validation Confusion Matrix</div>', unsafe_allow_html=True)
    
    if "confusion_matrix" in meta:
        cm_data = np.array(meta["confusion_matrix"])
        fig_cm = px.imshow(cm_data, labels=dict(x="Predicted", y="True", color="Count"),
                          x=CLASS_NAMES, y=CLASS_NAMES, color_continuous_scale="Blues",
                          text_auto=True, aspect="auto")
        fig_cm.update_layout(title="Confusion Matrix (Test Set)", height=400, margin=dict(t=60,b=40,l=100,r=40))
        st.plotly_chart(fig_cm, use_container_width=True)
    
    st.markdown("---")
    col_res, col_chart = st.columns([1, 1.5])

    with col_res:
        st.markdown('<p class="section-header">Prediction Result</p>', unsafe_allow_html=True)
        st.markdown(f"""
        <div class="result-card {CLASS_BG[pred_label]}">
            <div class="result-label">{CLASS_EMOJI[pred_label]} {pred_label}</div>
            <div class="result-desc">{CLASS_DESC[pred_label]}</div>
        </div>""", unsafe_allow_html=True)

        st.markdown('<p class="section-header" style="margin-top:1.5rem">Class Probabilities</p>',
                    unsafe_allow_html=True)
        badge_cls = ["badge-normal","badge-suspect","badge-pathological"]
        for i, (cls, prob) in enumerate(zip(CLASS_NAMES, proba)):
            color = list(CLASS_COLOR.values())[i]
            st.markdown(f"""
            <div style="margin-bottom:.9rem">
              <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:.3rem">
                <span style="font-size:.88rem;font-weight:500">{cls}</span>
                <span class="{badge_cls[i]}">{prob*100:.1f}%</span>
              </div>
              <div style="background:#1a2235;border-radius:6px;height:8px;overflow:hidden">
                <div style="width:{prob*100}%;background:{color};height:100%;border-radius:6px"></div>
              </div>
            </div>""", unsafe_allow_html=True)

        st.markdown("---")
        st.caption("⚕️ *Research/educational use only. Always consult a licensed clinician.*")

    with col_chart:
        st.markdown('<p class="section-header">Key CTG Signal Radar</p>', unsafe_allow_html=True)
        radar_feats = ["baseline value","accelerations","severe_decelerations",
                       "prolongued_decelerations","abnormal_short_term_variability",
                       "mean_value_of_short_term_variability",
                       "percentage_of_time_with_abnormal_long_term_variability",
                       "uterine_contractions"]
        radar_labels = ["Baseline FHR","Accelerations","Severe Decel.","Prolonged Decel.",
                        "Abnormal STV","Mean STV","Abnormal LTV %","Uterine Contr."]

        user_vals = [normalize(f, inputs[f])           for f in radar_feats]
        ref_vals  = [normalize(f, RANGES[f]["mean"])   for f in radar_feats]

        fig_r = go.Figure()
        fig_r.add_trace(go.Scatterpolar(
            r=ref_vals+[ref_vals[0]], theta=radar_labels+[radar_labels[0]],
            fill='toself', name='Dataset Mean',
            line=dict(color='#22c55e',width=1.5), fillcolor='rgba(34,197,94,0.08)'))
        fig_r.add_trace(go.Scatterpolar(
            r=user_vals+[user_vals[0]], theta=radar_labels+[radar_labels[0]],
            fill='toself', name='Your Input',
            line=dict(color=CLASS_COLOR[pred_label],width=2.5),
            fillcolor=hex_to_rgba(CLASS_COLOR[pred_label])))
        fig_r.update_layout(
            polar=dict(bgcolor='rgba(17,24,39,0)',
                       radialaxis=dict(visible=True,range=[0,1],gridcolor='#1e2d45',
                                       tickfont=dict(size=9,color='#64748b')),
                       angularaxis=dict(gridcolor='#1e2d45',tickfont=dict(size=10,color='#94a3b8'))),
            paper_bgcolor='rgba(0,0,0,0)',
            legend=dict(font=dict(color='#94a3b8',size=11),bgcolor='rgba(0,0,0,0)'),
            margin=dict(t=30,b=30,l=60,r=60), height=370)
        st.plotly_chart(fig_r, use_container_width=True)

# ── Tab 2 ────────────────────────────────────────────────────────────────────────
with tab2:
    st.markdown('<p class="section-header">Feature Importance (LightGBM — split gain)</p>',
                unsafe_allow_html=True)
    feat_imp     = meta["feature_importances"]
    sorted_feats = sorted(feat_imp.items(), key=lambda x: x[1])
    fi_labels    = [f[0].replace("_"," ").title() for f in sorted_feats]
    fi_values    = [round(f[1]*100,2) for f in sorted_feats]
    max_v        = max(fi_values)
    fi_colors    = ['#3b82f6' if v < max_v*.5 else '#6366f1' if v < max_v*.75 else '#818cf8'
                    for v in fi_values]

    fig_fi = go.Figure(go.Bar(
        x=fi_values, y=fi_labels, orientation='h', marker=dict(color=fi_colors),
        text=[f"{v:.1f}%" for v in fi_values], textposition='outside',
        textfont=dict(color='#94a3b8',size=10)))
    fig_fi.update_layout(
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(17,24,39,0.6)',
        xaxis=dict(gridcolor='#1e2d45',tickfont=dict(color='#64748b'),
                   title="Importance (%)",title_font=dict(color='#64748b')),
        yaxis=dict(tickfont=dict(color='#94a3b8')),
        margin=dict(l=10,r=80,t=20,b=20), height=560)
    st.plotly_chart(fig_fi, use_container_width=True)

    st.markdown('<p class="section-header" style="margin-top:1rem">Your Input vs. Dataset Mean (Top Features)</p>',
                unsafe_allow_html=True)
    top10    = meta["top_features"]
    t_labels = [f.replace("_"," ").title()[:24] for f in top10]
    t_user   = [normalize(f, inputs[f])          for f in top10]
    t_ref    = [normalize(f, RANGES[f]["mean"])   for f in top10]

    fig_cmp = go.Figure()
    fig_cmp.add_trace(go.Bar(name='Your Input',   x=t_labels, y=t_user,
                              marker_color=CLASS_COLOR[pred_label], opacity=0.85))
    fig_cmp.add_trace(go.Bar(name='Dataset Mean', x=t_labels, y=t_ref,
                              marker_color='#22c55e', opacity=0.4))
    fig_cmp.update_layout(
        barmode='group', paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(17,24,39,0.6)',
        legend=dict(font=dict(color='#94a3b8'),bgcolor='rgba(0,0,0,0)'),
        xaxis=dict(tickfont=dict(color='#94a3b8',size=10),gridcolor='#1e2d45'),
        yaxis=dict(tickfont=dict(color='#64748b'),gridcolor='#1e2d45',
                   title="Normalised Value (0–1)",title_font=dict(color='#64748b')),
        margin=dict(l=10,r=10,t=20,b=10), height=300)
    st.plotly_chart(fig_cmp, use_container_width=True)

# ── Tab 3 ────────────────────────────────────────────────────────────────────────
with tab3:
    col_m1, col_m2 = st.columns(2)

    with col_m1:
        st.markdown('<p class="section-header">Architecture & Training</p>', unsafe_allow_html=True)
        lgb_p = meta.get("best_lgb_params", {})
        st.markdown(f"""
        <div style="background:#111827;border:1px solid #1e2d45;border-radius:12px;
                    padding:1.5rem;font-size:.85rem;line-height:2;color:#94a3b8;">
        <b style="color:#e2e8f0">Model:</b> <span style="color:#a5f3fc">LightGBM</span> Gradient Boosted Trees<br>
        <b style="color:#e2e8f0">n_estimators:</b> {lgb_p.get('n_estimators','?')} &nbsp;
        <b style="color:#e2e8f0">num_leaves:</b> {lgb_p.get('num_leaves','?')}<br>
        <b style="color:#e2e8f0">max_depth:</b> {lgb_p.get('max_depth','?')} &nbsp;
        <b style="color:#e2e8f0">lr:</b> {round(lgb_p.get('learning_rate',0),4)}<br><br>
        <b style="color:#e2e8f0">Imbalance:</b> class_weight="balanced" (built-in)<br>
        <b style="color:#e2e8f0">Tuning:</b> Optuna TPE · {meta.get('optuna_trials','?')} trials<br>
        <b style="color:#e2e8f0">CV objective:</b> Macro F1 (equal weight per class)<br>
        <b style="color:#e2e8f0">Validation:</b> 5-fold Stratified CV<br>
        <b style="color:#e2e8f0">Features:</b> {meta['n_features']} &nbsp;
        <b style="color:#e2e8f0">Samples:</b> {meta['n_samples']}
        </div>""", unsafe_allow_html=True)

        st.markdown('<p class="section-header" style="margin-top:1.5rem">Test Set Performance</p>',
                    unsafe_allow_html=True)

        bal_acc = meta.get("balanced_accuracy", 0)
        perf = {
            "Metric": [
                "Accuracy",
                "Balanced Accuracy ⭐",
                "F1 Macro ⭐",
                "F1 Weighted",
                "ROC-AUC (OvR)",
            ],
            "Score": [
                f"{meta['accuracy']*100:.2f}%",
                f"{bal_acc*100:.2f}%",
                f"{meta.get('f1_macro',0)*100:.2f}%",
                f"{meta['f1_weighted']*100:.2f}%",
                f"{meta['roc_auc']*100:.2f}%",
            ],
            "Why it matters": [
                "Overall correct predictions",
                "Accuracy averaged per class — fair under imbalance",
                "F1 averaged per class — penalises minority misses equally",
                "F1 weighted by class size — dominated by majority",
                "Discrimination across all class pairs",
            ]
        }
        st.dataframe(pd.DataFrame(perf), hide_index=True, use_container_width=True)
        st.caption("⭐ = most informative metrics given the class imbalance (Normal 78% vs Pathological 8%)")

    with col_m2:
        st.markdown('<p class="section-header">Class Distribution</p>', unsafe_allow_html=True)
        dist  = meta.get("class_distribution", {"Normal":1655,"Suspect":295,"Pathological":176})
        total = sum(dist.values())
        fig_pie = go.Figure(go.Pie(
            labels=[f"{k} ({v/total*100:.0f}%)" for k,v in dist.items()],
            values=list(dist.values()),
            marker=dict(colors=["#22c55e","#f59e0b","#ef4444"],
                        line=dict(color='#0a0e1a',width=3)),
            hole=0.55, textfont=dict(size=11,color='white')))
        fig_pie.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            legend=dict(font=dict(color='#94a3b8'),bgcolor='rgba(0,0,0,0)',orientation='h'),
            margin=dict(l=10,r=10,t=20,b=10), height=240,
            annotations=[dict(text=f"{total}<br>samples",x=0.5,y=0.5,
                              font_size=14,showarrow=False,font_color='#e2e8f0')])
        st.plotly_chart(fig_pie, use_container_width=True)

        st.markdown("""
        <div style="font-size:.82rem;color:#64748b;line-height:2;padding:.5rem 0">
        <b style="color:#94a3b8">Dataset:</b> Ayres de Campos et al. (2000), SisPorto 2.0<br>
        <b style="color:#94a3b8">Source:</b> Kaggle — Fetal Health Classification<br>
        <b style="color:#94a3b8">Labels:</b> Expert obstetrician annotations (3-class)<br><br>
        <b style="color:#94a3b8">Why balanced accuracy matters here:</b><br>
        Normal class is 9× larger than Pathological. A model that predicts
        Normal every time scores 78% accuracy — but 0% on the class that matters most.
        Balanced accuracy and macro F1 catch this.
        </div>""", unsafe_allow_html=True)

# ─── Sidebar badge ───────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("---")
    color = CLASS_COLOR[pred_label]
    st.markdown(f"""
    <div style="background:rgba(0,0,0,.3);border:1px solid {color}44;
                border-radius:10px;padding:1rem;text-align:center">
        <div style="font-size:1.5rem">{CLASS_EMOJI[pred_label]}</div>
        <div style="color:{color};font-weight:600;font-size:1.1rem;margin-top:.3rem">{pred_label}</div>
        <div style="color:#64748b;font-size:.78rem;margin-top:.2rem">Confidence: {confidence*100:.1f}%</div>
    </div>""", unsafe_allow_html=True)
