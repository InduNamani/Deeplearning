import os
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix, classification_report,
    roc_auc_score, accuracy_score
)
from sklearn.datasets import load_digits
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Flatten, Dense,
    Dropout, BatchNormalization, GlobalAveragePooling2D
)
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.utils import to_categorical
import warnings
warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_DIR  = os.path.join(BASE_DIR, "..", "data")
X_PATH    = os.path.join(DATA_DIR, "X_data.npy")
Y_PATH    = os.path.join(DATA_DIR, "y_data.npy")

CLASS_NAMES = [str(i) for i in range(10)]

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CNN – Digit Classifier",
    page_icon="🔬",
    layout="wide",
)

# ── CSS ────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Sora:wght@300;400;600;800&display=swap');

  html, body, [class*="css"] { font-family: 'Sora', sans-serif; }

  .hero {
    background: linear-gradient(120deg, #001a0e 0%, #003320 50%, #001a0e 100%);
    border: 1px solid #00ff8820;
    border-radius: 16px;
    padding: 2.5rem 2rem 2rem;
    margin-bottom: 1.5rem;
    position: relative;
    overflow: hidden;
  }
  .hero::before {
    content: "";
    position: absolute;
    top: -60px; right: -60px;
    width: 220px; height: 220px;
    background: radial-gradient(circle, #00ff4420 0%, transparent 70%);
    border-radius: 50%;
  }
  .hero h1 {
    font-family: 'Sora', sans-serif;
    font-size: 2.4rem;
    font-weight: 800;
    color: #e8ffe8;
    margin: 0;
    letter-spacing: -1px;
  }
  .hero span { color: #00ff88; }
  .hero p { color: #88bb99; font-size: 0.95rem; margin-top: 0.4rem; }

  .kpi {
    background: #001a0e;
    border: 1px solid #00ff8825;
    border-radius: 12px;
    padding: 1.1rem 0.8rem;
    text-align: center;
  }
  .kpi .lbl { color: #558866; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 1.2px; }
  .kpi .val {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.9rem;
    color: #00ff88;
    font-weight: 700;
    line-height: 1.2;
  }

  .sec {
    font-family: 'Sora', sans-serif;
    font-size: 1.1rem;
    font-weight: 600;
    color: #ccffdd;
    margin: 1.5rem 0 0.5rem;
    border-left: 3px solid #00ff88;
    padding-left: 0.7rem;
  }

  .stButton>button {
    background: linear-gradient(90deg, #006633, #00cc66);
    color: #001a0e;
    border: none;
    border-radius: 8px;
    padding: 0.65rem 1.5rem;
    font-family: 'Sora', sans-serif;
    font-weight: 700;
    font-size: 0.95rem;
    width: 100%;
  }
  .stButton>button:hover { opacity: 0.88; }

  .stTabs [data-baseweb="tab"] { font-weight: 600; color: #558866; font-size: 0.9rem; }
  .stTabs [aria-selected="true"] { color: #00ff88 !important; border-bottom-color: #00ff88 !important; }
</style>
""", unsafe_allow_html=True)

# ── Hero ───────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <h1>🔬 <span>Convolutional Neural Network</span></h1>
  <p>Handwritten Digit Recognition · Sklearn Digits Dataset · Build · Train · Evaluate</p>
</div>
""", unsafe_allow_html=True)


# ── Data loading ───────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    if os.path.exists(X_PATH) and os.path.exists(Y_PATH):
        X = np.load(X_PATH)
        y = np.load(Y_PATH)
    else:
        digits = load_digits()
        X, y = digits.images, digits.target
        os.makedirs(DATA_DIR, exist_ok=True)
        np.save(X_PATH, X)
        np.save(Y_PATH, y)
    return X, y


@st.cache_data
def preprocess(test_size, seed=42):
    X_raw, y_raw = load_data()
    X = X_raw.astype("float32") / 16.0
    X = X[..., np.newaxis]
    y_cat = to_categorical(y_raw, 10)

    X_tr, X_te, y_tr, y_te, y_tr_raw, y_te_raw = train_test_split(
        X, y_cat, y_raw,
        test_size=test_size, random_state=seed, stratify=y_raw
    )
    return X_tr, X_te, y_tr, y_te, y_tr_raw, y_te_raw, X_raw, y_raw


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ CNN Config")

    st.markdown("**Convolutional Layers**")
    num_conv_blocks = st.slider("Conv Blocks", 1, 3, 2)
    filters_1       = st.select_slider("Filters (Block 1)", [8, 16, 32, 64], value=32)
    filters_2       = st.select_slider("Filters (Block 2)", [16, 32, 64, 128], value=64)
    kernel_size     = st.radio("Kernel Size", [3], index=0, horizontal=True)
    use_pooling     = st.checkbox("MaxPooling", value=True)
    use_batchnorm   = st.checkbox("Batch Normalization", value=True)
    pooling_type    = st.radio("Classifier Head", ["Flatten", "GlobalAvgPool"], horizontal=True)

    st.markdown("**Dense Head**")
    dense_units  = st.select_slider("Dense Units", [32, 64, 128, 256], value=128)
    dropout_rate = st.slider("Dropout Rate", 0.0, 0.5, 0.3, step=0.05)

    st.markdown("**Training**")
    epochs      = st.slider("Max Epochs", 10, 100, 30, step=5)
    batch_size  = st.select_slider("Batch Size", [16, 32, 64, 128], value=32)
    lr          = st.select_slider("Learning Rate", [0.0001, 0.001, 0.01], value=0.001)
    test_size   = st.slider("Test Split (%)", 10, 30, 20) / 100

    train_btn = st.button("🚀  Train CNN")


# ── Tabs ───────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(["📊 Dataset", "🏗️ Architecture", "📈 Training", "🎯 Evaluation"])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 – DATASET
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    X_raw, y_raw = load_data()

    c1, c2, c3, c4 = st.columns(4)
    for col, lbl, val in zip(
        [c1, c2, c3, c4],
        ["Total Images", "Classes", "Image Size", "Channels"],
        [f"{len(X_raw):,}", "10 (0–9)", "8 × 8 px", "Grayscale"],
    ):
        col.markdown(f'<div class="kpi"><div class="lbl">{lbl}</div><div class="val">{val}</div></div>',
                     unsafe_allow_html=True)

    st.markdown('<div class="sec">Sample Images per Digit</div>', unsafe_allow_html=True)
    fig_samples, axes = plt.subplots(2, 10, figsize=(14, 3.2))
    fig_samples.patch.set_facecolor('#001a0e')
    for digit in range(10):
        idxs = np.where(y_raw == digit)[0][:2]
        for row, idx in enumerate(idxs):
            ax = axes[row, digit]
            ax.imshow(X_raw[idx], cmap='Greens', interpolation='nearest')
            ax.set_title(str(digit), color='#00ff88', fontsize=9, pad=2)
            ax.axis('off')
    plt.tight_layout(pad=0.3)
    st.pyplot(fig_samples)

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown('<div class="sec">Class Distribution</div>', unsafe_allow_html=True)
        counts = pd.Series(y_raw).value_counts().sort_index()
        fig_bar = px.bar(
            x=[f"Digit {i}" for i in counts.index],
            y=counts.values,
            color=counts.values,
            color_continuous_scale="Greens",
            labels={"x": "Digit", "y": "Count"},
        )
        fig_bar.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#ccffdd", showlegend=False, coloraxis_showscale=False,
            xaxis=dict(gridcolor="#002a14"), yaxis=dict(gridcolor="#002a14"),
            margin=dict(t=10, b=10), height=300,
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    with col_b:
        st.markdown('<div class="sec">Pixel Intensity Distribution</div>', unsafe_allow_html=True)
        flat = X_raw.flatten()
        fig_hist = px.histogram(x=flat, nbins=17,
                                color_discrete_sequence=["#00ff88"],
                                labels={"x": "Pixel Value (0–16)", "y": "Frequency"})
        fig_hist.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#ccffdd",
            xaxis=dict(gridcolor="#002a14"), yaxis=dict(gridcolor="#002a14"),
            margin=dict(t=10, b=10), height=300,
        )
        st.plotly_chart(fig_hist, use_container_width=True)

    st.markdown('<div class="sec">Average Pixel Pattern per Digit</div>', unsafe_allow_html=True)
    fig_avg, axes2 = plt.subplots(1, 10, figsize=(14, 2))
    fig_avg.patch.set_facecolor('#001a0e')
    for digit in range(10):
        avg_img = X_raw[y_raw == digit].mean(axis=0)
        ax = axes2[digit]
        ax.imshow(avg_img, cmap='Greens', interpolation='nearest')
        ax.set_title(str(digit), color='#00ff88', fontsize=10, pad=3)
        ax.axis('off')
    plt.tight_layout(pad=0.2)
    st.pyplot(fig_avg)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 – ARCHITECTURE
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown('<div class="sec">CNN Architecture Diagram</div>', unsafe_allow_html=True)

    layers_info = [("Input\n8×8×1", "#00ff88", 0.06)]
    layers_info.append((f"Conv2D\n{filters_1} filters\n3×3", "#22cc77", 0.18))
    if use_batchnorm:
        layers_info.append(("BatchNorm", "#118855", 0.27))
    if use_pooling:
        layers_info.append(("MaxPool\n2×2", "#006633", 0.36))
    if num_conv_blocks >= 2:
        layers_info.append((f"Conv2D\n{filters_2} filters\n3×3", "#22cc77", 0.48))
        if use_batchnorm:
            layers_info.append(("BatchNorm", "#118855", 0.57))
    if num_conv_blocks >= 3:
        layers_info.append((f"Conv2D\n{filters_2} filters\n3×3", "#22cc77", 0.65))
    layers_info.append((pooling_type, "#004422", 0.74))
    layers_info.append((f"Dense\n{dense_units}", "#00bb66", 0.84))
    layers_info.append((f"Dropout\n{dropout_rate:.0%}", "#004422", 0.90))
    layers_info.append(("Output\n10 classes\nSoftmax", "#00ff88", 0.97))

    fig_arch, ax_arch = plt.subplots(figsize=(16, 4))
    fig_arch.patch.set_facecolor('#001a0e')
    ax_arch.set_facecolor('#001a0e')
    ax_arch.axis('off')
    ax_arch.set_xlim(0, 1)
    ax_arch.set_ylim(0, 1)

    for i, (label, color, x) in enumerate(layers_info):
        h = 0.5 if "Conv2D" in label or "Output" in label or "Input" in label else 0.35
        # ✅ FIXED: use FancyBboxPatch directly, not plt.FancyBboxPatch
        rect = FancyBboxPatch((x - 0.04, 0.5 - h/2), 0.08, h,
                               boxstyle="round,pad=0.01",
                               facecolor=color + "33", edgecolor=color,
                               linewidth=1.5)
        ax_arch.add_patch(rect)
        ax_arch.text(x, 0.5, label, ha='center', va='center',
                    color='#e8ffe8', fontsize=7.5, fontweight='bold',
                    fontfamily='monospace')
        if i < len(layers_info) - 1:
            x_next = layers_info[i+1][2]
            ax_arch.annotate("", xy=(x_next - 0.04, 0.5), xytext=(x + 0.04, 0.5),
                            arrowprops=dict(arrowstyle="->", color="#00ff8866", lw=1.5))

    plt.tight_layout()
    st.pyplot(fig_arch)

    st.markdown('<div class="sec">Layer Summary</div>', unsafe_allow_html=True)
    rows = [
        {"Layer": "Input", "Type": "Input", "Output Shape": "8 × 8 × 1", "Parameters": "—"},
        {"Layer": "Conv2D-1", "Type": "Convolutional", "Output Shape": f"6 × 6 × {filters_1}", "Parameters": f"{filters_1 * (3*3) + filters_1:,}"},
    ]
    if use_batchnorm:
        rows.append({"Layer": "BatchNorm-1", "Type": "Normalization", "Output Shape": f"6 × 6 × {filters_1}", "Parameters": f"{filters_1 * 4:,}"})
    if use_pooling:
        rows.append({"Layer": "MaxPool-1", "Type": "Pooling", "Output Shape": f"3 × 3 × {filters_1}", "Parameters": "0"})
    if num_conv_blocks >= 2:
        rows.append({"Layer": "Conv2D-2", "Type": "Convolutional", "Output Shape": f"— × {filters_2}", "Parameters": f"{filters_2 * (3*3*filters_1) + filters_2:,}"})
    rows.append({"Layer": pooling_type, "Type": "Flatten/GAP", "Output Shape": "1D vector", "Parameters": "0"})
    rows.append({"Layer": "Dense", "Type": "Fully Connected", "Output Shape": str(dense_units), "Parameters": f"{dense_units * (dense_units if num_conv_blocks < 2 else dense_units) + dense_units:,}"})
    rows.append({"Layer": "Dropout", "Type": "Regularization", "Output Shape": str(dense_units), "Parameters": "0"})
    rows.append({"Layer": "Output", "Type": "Fully Connected", "Output Shape": "10", "Parameters": f"{dense_units * 10 + 10:,}"})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# TRAINING + EVALUATION
# ══════════════════════════════════════════════════════════════════════════════
if train_btn:
    X_tr, X_te, y_tr, y_te, y_tr_raw, y_te_raw, _, _ = preprocess(test_size)

    # ── Build model ──────────────────────────────────────────────────────────
    model = Sequential()

    model.add(Conv2D(filters_1, (kernel_size, kernel_size), activation='relu',
                     padding='same', input_shape=(8, 8, 1)))
    if use_batchnorm:
        model.add(BatchNormalization())
    if use_pooling:
        model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.1))

    if num_conv_blocks >= 2:
        model.add(Conv2D(filters_2, (kernel_size, kernel_size), activation='relu', padding='same'))
        if use_batchnorm:
            model.add(BatchNormalization())
        model.add(Dropout(0.1))

    if num_conv_blocks >= 3:
        model.add(Conv2D(filters_2, (kernel_size, kernel_size), activation='relu', padding='same'))
        if use_batchnorm:
            model.add(BatchNormalization())

    if pooling_type == "Flatten":
        model.add(Flatten())
    else:
        model.add(GlobalAveragePooling2D())

    model.add(Dense(dense_units, activation='relu'))
    model.add(Dropout(dropout_rate))
    model.add(Dense(10, activation='softmax'))

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    # ── Train ────────────────────────────────────────────────────────────────
    with tab3:
        st.markdown('<div class="sec">Live Training Curves</div>', unsafe_allow_html=True)
        prog_bar   = st.progress(0)
        status_txt = st.empty()
        chart_ph   = st.empty()

        h_loss, h_val_loss, h_acc, h_val_acc = [], [], [], []

        class LiveCallback(tf.keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                logs = logs or {}
                h_loss.append(logs.get("loss", 0))
                h_val_loss.append(logs.get("val_loss", 0))
                h_acc.append(logs.get("accuracy", 0))
                h_val_acc.append(logs.get("val_accuracy", 0))

                pct = int((epoch + 1) / epochs * 100)
                prog_bar.progress(pct)
                status_txt.markdown(
                    f"**Epoch {epoch+1}/{epochs}** · "
                    f"loss `{logs.get('loss',0):.4f}` · "
                    f"val_loss `{logs.get('val_loss',0):.4f}` · "
                    f"acc `{logs.get('accuracy',0):.4f}`"
                )

                if len(h_loss) > 1:
                    ep = list(range(1, len(h_loss) + 1))
                    fig_live = make_subplots(specs=[[{"secondary_y": True}]])
                    fig_live.add_trace(go.Scatter(x=ep, y=h_loss,    name="Train Loss",  line=dict(color="#00ff88")), secondary_y=False)
                    fig_live.add_trace(go.Scatter(x=ep, y=h_val_loss, name="Val Loss",    line=dict(color="#ff4466", dash="dash")), secondary_y=False)
                    fig_live.add_trace(go.Scatter(x=ep, y=h_acc,      name="Train Acc",   line=dict(color="#44ddff")), secondary_y=True)
                    fig_live.add_trace(go.Scatter(x=ep, y=h_val_acc,  name="Val Acc",     line=dict(color="#ffcc00", dash="dash")), secondary_y=True)
                    fig_live.update_layout(
                        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                        font_color="#ccffdd", height=380,
                        xaxis=dict(title="Epoch", gridcolor="#002a14"),
                        yaxis=dict(title="Loss", gridcolor="#002a14"),
                        yaxis2=dict(title="Accuracy", gridcolor="#002a14"),
                        legend=dict(bgcolor="rgba(0,0,0,0)"),
                        margin=dict(t=15, b=15),
                    )
                    chart_ph.plotly_chart(fig_live, use_container_width=True)

        es = EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True)
        model.fit(
            X_tr, y_tr,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=0.15,
            callbacks=[es, LiveCallback()],
            verbose=0,
        )
        prog_bar.progress(100)
        status_txt.success("✅ Training complete!")

    # ── Evaluation ───────────────────────────────────────────────────────────
    with tab4:
        y_pred_prob = model.predict(X_te, verbose=0)
        y_pred      = np.argmax(y_pred_prob, axis=1)

        acc  = accuracy_score(y_te_raw, y_pred)
        top2 = np.mean([y_te_raw[i] in np.argsort(y_pred_prob[i])[-2:] for i in range(len(y_te_raw))])
        rep  = classification_report(y_te_raw, y_pred, output_dict=True)

        st.markdown('<div class="sec">Performance Metrics</div>', unsafe_allow_html=True)
        mc1, mc2, mc3, mc4 = st.columns(4)
        for col, lbl, v in zip(
            [mc1, mc2, mc3, mc4],
            ["Test Accuracy", "Top-2 Accuracy", "Macro F1", "Macro Precision"],
            [f"{acc:.4f}", f"{top2:.4f}",
             f"{rep['macro avg']['f1-score']:.4f}",
             f"{rep['macro avg']['precision']:.4f}"],
        ):
            col.markdown(f'<div class="kpi"><div class="lbl">{lbl}</div><div class="val">{v}</div></div>',
                         unsafe_allow_html=True)

        st.markdown("&nbsp;")
        col_cm, col_pr = st.columns(2)

        with col_cm:
            st.markdown('<div class="sec">Confusion Matrix</div>', unsafe_allow_html=True)
            cm = confusion_matrix(y_te_raw, y_pred)
            fig_cm = px.imshow(
                cm, text_auto=True,
                labels=dict(x="Predicted", y="Actual"),
                x=CLASS_NAMES, y=CLASS_NAMES,
                color_continuous_scale="Greens",
            )
            fig_cm.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", font_color="#ccffdd",
                margin=dict(t=10, b=10), height=400,
            )
            st.plotly_chart(fig_cm, use_container_width=True)

        with col_pr:
            st.markdown('<div class="sec">Per-Class F1 Score</div>', unsafe_allow_html=True)
            f1_scores = [rep[str(i)]["f1-score"] for i in range(10)]
            fig_f1 = px.bar(
                x=CLASS_NAMES, y=f1_scores,
                color=f1_scores, color_continuous_scale="Greens",
                labels={"x": "Digit", "y": "F1 Score"},
                range_y=[0, 1],
            )
            fig_f1.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font_color="#ccffdd", coloraxis_showscale=False,
                xaxis=dict(gridcolor="#002a14"), yaxis=dict(gridcolor="#002a14"),
                margin=dict(t=10, b=10), height=400,
            )
            st.plotly_chart(fig_f1, use_container_width=True)

        st.markdown('<div class="sec">Misclassified Samples</div>', unsafe_allow_html=True)
        _, _, _, _, _, _, X_raw_all, y_raw_all = preprocess(test_size)
        wrong_mask = y_pred != y_te_raw
        wrong_idxs = np.where(wrong_mask)[0][:20]

        if len(wrong_idxs) == 0:
            st.success("🎉 No misclassifications on test set!")
        else:
            n_show = min(len(wrong_idxs), 10)
            fig_wrong, axes_w = plt.subplots(1, n_show, figsize=(n_show * 1.5, 2.5))
            fig_wrong.patch.set_facecolor('#001a0e')
            if n_show == 1:
                axes_w = [axes_w]
            for i, idx in enumerate(wrong_idxs[:n_show]):
                ax = axes_w[i]
                ax.imshow(X_te[idx, :, :, 0], cmap='Reds', interpolation='nearest')
                ax.set_title(f"T:{y_te_raw[idx]}\nP:{y_pred[idx]}", color='#ff6677', fontsize=8, pad=2)
                ax.axis('off')
            plt.tight_layout(pad=0.2)
            st.pyplot(fig_wrong)

        st.markdown('<div class="sec">Full Classification Report</div>', unsafe_allow_html=True)
        report_df = pd.DataFrame(rep).T.round(4)
        st.dataframe(report_df, use_container_width=True)

        st.markdown('<div class="sec">Prediction Confidence Distribution</div>', unsafe_allow_html=True)
        max_conf = y_pred_prob.max(axis=1)
        correct  = (y_pred == y_te_raw)
        fig_conf = px.histogram(
            x=max_conf,
            color=correct,
            nbins=30, barmode="overlay", opacity=0.75,
            labels={"x": "Max Softmax Probability", "color": "Correct"},
            color_discrete_map={True: "#00ff88", False: "#ff4466"},
        )
        fig_conf.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#ccffdd",
            xaxis=dict(gridcolor="#002a14"), yaxis=dict(gridcolor="#002a14"),
            margin=dict(t=10, b=10), height=300,
        )
        st.plotly_chart(fig_conf, use_container_width=True)

else:
    with tab3:
        st.info("👈  Configure your CNN in the sidebar and click **Train CNN** to begin.")
    with tab4:
        st.info("👈  Train the model first to see evaluation metrics.")