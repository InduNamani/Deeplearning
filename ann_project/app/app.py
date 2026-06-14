import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    confusion_matrix, classification_report,
    roc_auc_score, roc_curve, accuracy_score
)
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping
import warnings
warnings.filterwarnings("ignore")

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ANN – Customer Churn Predictor",
    page_icon="🧠",
    layout="wide",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&family=Space+Grotesk:wght@500;700&display=swap');

  html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

  .hero {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    border-radius: 16px;
    padding: 2.5rem 2rem;
    margin-bottom: 2rem;
    text-align: center;
  }
  .hero h1 {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 2.6rem;
    color: #fff;
    margin: 0;
    letter-spacing: -0.5px;
  }
  .hero p { color: #b0aec8; font-size: 1rem; margin-top: 0.5rem; }

  .metric-card {
    background: #1a1a2e;
    border: 1px solid #2e2e52;
    border-radius: 12px;
    padding: 1.2rem 1rem;
    text-align: center;
  }
  .metric-card .label { color: #8888aa; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 1px; }
  .metric-card .value { font-family: 'Space Grotesk', sans-serif; font-size: 2rem; color: #a78bfa; font-weight: 700; }

  .section-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.25rem;
    color: #e2e0f0;
    font-weight: 600;
    margin-top: 2rem;
    margin-bottom: 0.5rem;
    border-left: 4px solid #a78bfa;
    padding-left: 0.75rem;
  }

  .stButton>button {
    background: linear-gradient(90deg, #7c3aed, #a78bfa);
    color: white;
    border: none;
    border-radius: 8px;
    padding: 0.6rem 2rem;
    font-weight: 600;
    font-size: 1rem;
    width: 100%;
    cursor: pointer;
  }
  .stButton>button:hover { opacity: 0.9; }

  .stTabs [data-baseweb="tab"] { font-weight: 600; color: #b0aec8; }
  .stTabs [aria-selected="true"] { color: #a78bfa !important; border-bottom-color: #a78bfa !important; }
</style>
""", unsafe_allow_html=True)

# ── Hero ───────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <h1>🧠 Artificial Neural Network</h1>
  <p>Customer Churn Prediction · Build · Train · Evaluate</p>
</div>
""", unsafe_allow_html=True)

# ── Load data ──────────────────────────────────────────────────────────────────
import os
DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "customer_data.csv")

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

df = load_data()

# ── Sidebar – Hyperparameters ──────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Model Configuration")

    st.markdown("**Architecture**")
    hidden_layers   = st.slider("Hidden Layers", 1, 5, 3)
    neurons_per     = st.slider("Neurons per Layer", 8, 256, 64, step=8)
    dropout_rate    = st.slider("Dropout Rate", 0.0, 0.5, 0.2, step=0.05)
    use_batchnorm   = st.checkbox("Batch Normalization", value=True)

    st.markdown("**Training**")
    epochs          = st.slider("Max Epochs", 10, 200, 50, step=10)
    batch_size      = st.slider("Batch Size", 16, 256, 32, step=16)
    learning_rate   = st.select_slider("Learning Rate", [0.0001, 0.001, 0.01, 0.1], value=0.001)
    test_size       = st.slider("Test Split (%)", 10, 40, 20) / 100

    st.markdown("**Activation**")
    activation      = st.selectbox("Hidden Activation", ["relu", "tanh", "elu", "selu"], index=0)

    run_btn = st.button("🚀  Train Model")

# ══════════════════════════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════════════════════════
tab1, tab2, tab3, tab4 = st.tabs(["📊 Dataset", "🏗️ Model", "📈 Training", "🎯 Evaluation"])

# ─────────────────────────────── TAB 1 – DATASET ──────────────────────────────
with tab1:
    st.markdown('<div class="section-title">Dataset Overview</div>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    for col, label, val in zip(
        [c1, c2, c3, c4],
        ["Rows", "Features", "Churn Rate", "Avg Balance"],
        [
            f"{len(df):,}",
            str(df.shape[1] - 1),
            f"{df['Exited'].mean()*100:.1f}%",
            f"₹{df['Balance'].mean():,.0f}",
        ],
    ):
        col.markdown(f"""
        <div class="metric-card">
          <div class="label">{label}</div>
          <div class="value">{val}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown('<div class="section-title">Raw Data</div>', unsafe_allow_html=True)
    st.dataframe(df.head(50), use_container_width=True, height=260)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown('<div class="section-title">Churn Distribution</div>', unsafe_allow_html=True)
        fig = px.pie(df, names=df['Exited'].map({0:"Retained",1:"Churned"}),
                     color_discrete_sequence=["#7c3aed","#a78bfa"],
                     hole=0.45)
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          font_color="#e2e0f0", margin=dict(t=10,b=10))
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        st.markdown('<div class="section-title">Age vs Balance (by Churn)</div>', unsafe_allow_html=True)
        fig2 = px.scatter(df.sample(400), x="Age", y="Balance",
                          color=df.sample(400)['Exited'].map({0:"Retained",1:"Churned"}),
                          color_discrete_map={"Retained":"#7c3aed","Churned":"#f87171"},
                          opacity=0.7, size_max=6)
        fig2.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                           font_color="#e2e0f0", margin=dict(t=10,b=10))
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown('<div class="section-title">Correlation Heatmap</div>', unsafe_allow_html=True)
    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    fig3, ax = plt.subplots(figsize=(10, 4))
    fig3.patch.set_facecolor('#0f0c29')
    ax.set_facecolor('#0f0c29')
    sns.heatmap(df[num_cols].corr(), annot=True, fmt=".2f", cmap="RdPu",
                linewidths=0.5, ax=ax, annot_kws={"size": 8},
                cbar_kws={"shrink": 0.8})
    ax.tick_params(colors='#b0aec8')
    plt.tight_layout()
    st.pyplot(fig3)

# ─────────────────────────────── TAB 2 – MODEL ────────────────────────────────
with tab2:
    st.markdown('<div class="section-title">Network Architecture</div>', unsafe_allow_html=True)

    # Preprocess to get input shape
    df_enc = df.copy()
    le = LabelEncoder()
    for c in ["Geography", "Gender"]:
        df_enc[c] = le.fit_transform(df_enc[c])
    X = df_enc.drop(["CustomerId", "Exited"], axis=1)
    input_dim = X.shape[1]

    # Draw architecture diagram
    layer_sizes  = [input_dim] + [neurons_per] * hidden_layers + [1]
    layer_labels = ["Input"] + [f"Hidden {i+1}\n{neurons_per} neurons" for i in range(hidden_layers)] + ["Output"]

    fig_arch, ax_arch = plt.subplots(figsize=(max(10, len(layer_sizes)*1.8), 5))
    fig_arch.patch.set_facecolor('#0f0c29')
    ax_arch.set_facecolor('#0f0c29')
    ax_arch.axis('off')

    x_positions = np.linspace(0.05, 0.95, len(layer_sizes))
    max_neurons  = min(max(layer_sizes), 10)

    for i, (x_pos, size, label) in enumerate(zip(x_positions, layer_sizes, layer_labels)):
        display = min(size, 10)
        y_vals  = np.linspace(0.1, 0.9, display)
        color   = "#a78bfa" if i == 0 else ("#f87171" if i == len(layer_sizes)-1 else "#7c3aed")

        for y in y_vals:
            circle = plt.Circle((x_pos, y), 0.025, color=color, zorder=3)
            ax_arch.add_patch(circle)
        if size > 10:
            ax_arch.text(x_pos, 0.03, f"…{size}", ha='center', va='bottom',
                        color='#b0aec8', fontsize=8)

        ax_arch.text(x_pos, -0.05, label, ha='center', va='top',
                    color='#e2e0f0', fontsize=8, fontweight='bold')

        if i < len(layer_sizes) - 1:
            x_next = x_positions[i+1]
            for y1 in y_vals[:5]:
                for y2 in np.linspace(0.1, 0.9, min(layer_sizes[i+1], 10))[:5]:
                    ax_arch.plot([x_pos+0.025, x_next-0.025], [y1, y2],
                                color='#2e2e52', lw=0.4, zorder=1)

    ax_arch.set_xlim(0, 1)
    ax_arch.set_ylim(-0.15, 1)
    plt.tight_layout()
    st.pyplot(fig_arch)

    # Model summary table
    st.markdown('<div class="section-title">Layer Summary</div>', unsafe_allow_html=True)
    rows = [{"Layer": "Input", "Units": input_dim, "Activation": "—", "Dropout": "—"}]
    for i in range(hidden_layers):
        rows.append({"Layer": f"Dense {i+1}", "Units": neurons_per,
                     "Activation": activation, "Dropout": f"{dropout_rate:.0%}"})
    rows.append({"Layer": "Output", "Units": 1, "Activation": "sigmoid", "Dropout": "—"})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

# ─────────────────────────────── TRAINING LOGIC ───────────────────────────────
if run_btn:
    # ── Preprocessing ───────────────────────────────────────────────────────
    df_enc = df.copy()
    le = LabelEncoder()
    for c in ["Geography", "Gender"]:
        df_enc[c] = le.fit_transform(df_enc[c])

    X = df_enc.drop(["CustomerId", "Exited"], axis=1).values
    y = df_enc["Exited"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    # ── Build model ─────────────────────────────────────────────────────────
    model = Sequential()
    model.add(Dense(neurons_per, input_dim=X_train.shape[1], activation=activation))
    if use_batchnorm:
        model.add(BatchNormalization())
    model.add(Dropout(dropout_rate))

    for _ in range(hidden_layers - 1):
        model.add(Dense(neurons_per, activation=activation))
        if use_batchnorm:
            model.add(BatchNormalization())
        model.add(Dropout(dropout_rate))

    model.add(Dense(1, activation="sigmoid"))
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
                  loss="binary_crossentropy", metrics=["accuracy"])

    # ── Train ────────────────────────────────────────────────────────────────
    with tab3:
        st.markdown('<div class="section-title">Training Progress</div>', unsafe_allow_html=True)
        prog_bar   = st.progress(0)
        status_txt = st.empty()
        chart_ph   = st.empty()

        history_loss, history_val_loss   = [], []
        history_acc,  history_val_acc    = [], []

        es = EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)

        class StreamlitCallback(tf.keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                logs = logs or {}
                history_loss.append(logs.get("loss", 0))
                history_val_loss.append(logs.get("val_loss", 0))
                history_acc.append(logs.get("accuracy", 0))
                history_val_acc.append(logs.get("val_accuracy", 0))

                prog_bar.progress(int((epoch + 1) / epochs * 100))
                status_txt.markdown(
                    f"**Epoch {epoch+1}/{epochs}** · "
                    f"loss: `{logs.get('loss',0):.4f}` · "
                    f"val_loss: `{logs.get('val_loss',0):.4f}` · "
                    f"acc: `{logs.get('accuracy',0):.4f}`"
                )

                if len(history_loss) > 1:
                    ep_range = list(range(1, len(history_loss) + 1))
                    fig_live = go.Figure()
                    fig_live.add_trace(go.Scatter(x=ep_range, y=history_loss,   name="Train Loss",   line=dict(color="#a78bfa")))
                    fig_live.add_trace(go.Scatter(x=ep_range, y=history_val_loss,name="Val Loss",     line=dict(color="#f87171", dash="dash")))
                    fig_live.add_trace(go.Scatter(x=ep_range, y=history_acc,    name="Train Acc",    line=dict(color="#34d399"), yaxis="y2"))
                    fig_live.add_trace(go.Scatter(x=ep_range, y=history_val_acc,name="Val Acc",      line=dict(color="#60a5fa", dash="dash"), yaxis="y2"))
                    fig_live.update_layout(
                        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                        font_color="#e2e0f0",
                        xaxis=dict(title="Epoch", gridcolor="#2e2e52"),
                        yaxis=dict(title="Loss",  gridcolor="#2e2e52", side="left"),
                        yaxis2=dict(title="Accuracy", overlaying="y", side="right", gridcolor="#2e2e52"),
                        legend=dict(bgcolor="rgba(0,0,0,0)"),
                        margin=dict(t=20, b=20),
                        height=380,
                    )
                    chart_ph.plotly_chart(fig_live, use_container_width=True)

        model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=0.15,
            callbacks=[es, StreamlitCallback()],
            verbose=0,
        )
        prog_bar.progress(100)
        status_txt.success("✅ Training complete!")

    # ── Evaluation ───────────────────────────────────────────────────────────
    with tab4:
        st.markdown('<div class="section-title">Model Performance</div>', unsafe_allow_html=True)

        y_pred_prob = model.predict(X_test, verbose=0).flatten()
        y_pred      = (y_pred_prob >= 0.5).astype(int)

        acc  = accuracy_score(y_test, y_pred)
        auc  = roc_auc_score(y_test, y_pred_prob)
        rep  = classification_report(y_test, y_pred, output_dict=True)
        prec = rep["1"]["precision"]
        rec  = rep["1"]["recall"]
        f1   = rep["1"]["f1-score"]

        mc1, mc2, mc3, mc4, mc5 = st.columns(5)
        for col, lbl, v in zip(
            [mc1, mc2, mc3, mc4, mc5],
            ["Accuracy", "AUC-ROC", "Precision", "Recall", "F1-Score"],
            [acc, auc, prec, rec, f1],
        ):
            col.markdown(f"""
            <div class="metric-card">
              <div class="label">{lbl}</div>
              <div class="value">{v:.3f}</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("&nbsp;")
        col_cm, col_roc = st.columns(2)

        with col_cm:
            st.markdown('<div class="section-title">Confusion Matrix</div>', unsafe_allow_html=True)
            cm = confusion_matrix(y_test, y_pred)
            fig_cm = px.imshow(cm, text_auto=True,
                               labels=dict(x="Predicted", y="Actual"),
                               x=["Retained","Churned"], y=["Retained","Churned"],
                               color_continuous_scale="RdPu")
            fig_cm.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#e2e0f0",
                                 margin=dict(t=10,b=10))
            st.plotly_chart(fig_cm, use_container_width=True)

        with col_roc:
            st.markdown('<div class="section-title">ROC Curve</div>', unsafe_allow_html=True)
            fpr, tpr, _ = roc_curve(y_test, y_pred_prob)
            fig_roc = go.Figure()
            fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines",
                                         name=f"AUC = {auc:.3f}", line=dict(color="#a78bfa", width=2)))
            fig_roc.add_trace(go.Scatter(x=[0,1], y=[0,1], mode="lines",
                                         line=dict(color="#2e2e52", dash="dash"), showlegend=False))
            fig_roc.update_layout(
                xaxis=dict(title="FPR", gridcolor="#2e2e52"),
                yaxis=dict(title="TPR", gridcolor="#2e2e52"),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font_color="#e2e0f0", margin=dict(t=10, b=10), height=350,
            )
            st.plotly_chart(fig_roc, use_container_width=True)

        st.markdown('<div class="section-title">Classification Report</div>', unsafe_allow_html=True)
        report_df = pd.DataFrame(rep).T.round(3)
        st.dataframe(report_df, use_container_width=True)

        # Prediction distribution
        st.markdown('<div class="section-title">Prediction Probability Distribution</div>', unsafe_allow_html=True)
        fig_dist = px.histogram(x=y_pred_prob, color=(y_test == 1),
                                nbins=40, barmode="overlay", opacity=0.7,
                                labels={"x": "Predicted Probability", "color": "Actual Churn"},
                                color_discrete_map={True:"#f87171", False:"#a78bfa"})
        fig_dist.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                               font_color="#e2e0f0", xaxis=dict(gridcolor="#2e2e52"),
                               yaxis=dict(gridcolor="#2e2e52"), margin=dict(t=10,b=10))
        st.plotly_chart(fig_dist, use_container_width=True)

else:
    with tab3:
        st.info("👈  Configure your model in the sidebar and click **Train Model** to begin.")
    with tab4:
        st.info("👈  Train the model first to see evaluation metrics here.")
