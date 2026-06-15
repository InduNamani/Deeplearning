import os, warnings
warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

# ── Config ────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="BERT Sentiment", page_icon="🤖", layout="wide")

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "sentiment.csv")

LABEL2ID = {"positive": 0, "negative": 1, "neutral": 2}
ID2LABEL  = {0: "positive", 1: "negative", 2: "neutral"}
COLORS    = {"positive": "#2ecc71", "negative": "#e74c3c", "neutral": "#3498db"}
EMOJI     = {"positive": "😊", "negative": "😠", "neutral": "😐"}

st.title("🤖 BERT — Sentiment Classifier")
st.caption("Fine-tune DistilBERT for 3-class sentiment · Positive / Negative / Neutral")

# ── Load data ─────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    df["label_id"] = df["label"].map(LABEL2ID)
    return df.dropna().reset_index(drop=True)

df = load_data()

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.header("⚙️ BERT Settings")
bert_model   = st.sidebar.selectbox("Model", ["distilbert-base-uncased", "bert-base-uncased"])
max_len      = st.sidebar.slider("Max Token Length", 32, 128, 64)
train_pct    = st.sidebar.slider("Train Split %", 60, 85, 80)
epochs       = st.sidebar.slider("Fine-tune Epochs", 1, 5, 2)
batch_size   = st.sidebar.selectbox("Batch Size", [8, 16], index=0)
lr           = st.sidebar.select_slider("Learning Rate", [1e-5, 2e-5, 3e-5], value=2e-5,
                                         format_func=lambda x: f"{x:.0e}")
train_btn    = st.sidebar.button("🚀 Fine-tune & Evaluate", type="primary", use_container_width=True)

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["📊 Dataset", "📈 Training", "🎯 Results"])

with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Samples", len(df))
    c2.metric("Positive", int((df["label"]=="positive").sum()))
    c3.metric("Negative", int((df["label"]=="negative").sum()))
    c4.metric("Neutral",  int((df["label"]=="neutral").sum()))

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Sample Texts")
        st.dataframe(df[["text","label"]].sample(8, random_state=1), use_container_width=True)
    with col_b:
        st.subheader("Class Distribution")
        counts = df["label"].value_counts()
        fig_pie = go.Figure(go.Pie(
            labels=counts.index, values=counts.values,
            marker=dict(colors=[COLORS[l] for l in counts.index]),
            hole=0.4, textinfo="label+percent"
        ))
        fig_pie.update_layout(height=280, showlegend=False, margin=dict(t=10,b=10))
        st.plotly_chart(fig_pie, use_container_width=True)

    with st.expander("ℹ️ What is BERT?"):
        st.markdown("""
**BERT** (Bidirectional Encoder Representations from Transformers) reads text in both directions simultaneously using self-attention.

**Fine-tuning steps:**
1. Tokenize text → `[CLS] tokens [SEP]`
2. Pass through pre-trained BERT encoder (12 layers)
3. Take `[CLS]` representation → Dropout → Linear(768→3)
4. Train with CrossEntropyLoss + AdamW

**DistilBERT** is used here — 40% smaller, 60% faster, 97% accuracy of BERT.
        """)

# ── Training ──────────────────────────────────────────────────────────────────
if train_btn:
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader
    from torch.optim import AdamW
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    from transformers import get_linear_schedule_with_warmup

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    st.sidebar.info(f"Device: **{str(device).upper()}**")

    # Tokenizer
    with st.spinner(f"Loading {bert_model} tokenizer..."):
        tokenizer = AutoTokenizer.from_pretrained(bert_model)

    class SentDS(Dataset):
        def __init__(self, texts, labels):
            self.texts = texts; self.labels = labels
        def __len__(self): return len(self.texts)
        def __getitem__(self, i):
            enc = tokenizer(self.texts[i], max_length=max_len,
                            padding="max_length", truncation=True,
                            return_tensors="pt")
            return {
                "input_ids":      enc["input_ids"].squeeze(),
                "attention_mask": enc["attention_mask"].squeeze(),
                "labels":         torch.tensor(self.labels[i], dtype=torch.long)
            }

    X = df["text"].tolist()
    y = df["label_id"].tolist()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=(100-train_pct)/100, random_state=42, stratify=y)

    train_dl = DataLoader(SentDS(X_train, y_train), batch_size=batch_size, shuffle=True)
    test_dl  = DataLoader(SentDS(X_test,  y_test),  batch_size=batch_size)

    with st.spinner(f"Loading {bert_model} weights..."):
        model = AutoModelForSequenceClassification.from_pretrained(
            bert_model, num_labels=3).to(device)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    st.caption(f"Trainable parameters: **{trainable:,}**")

    optimizer   = AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(train_dl) * epochs
    scheduler   = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=max(1, total_steps//10),
        num_training_steps=total_steps)

    with tab2:
        st.subheader("Fine-tuning Progress")
        prog     = st.progress(0)
        stat     = st.empty()
        chart_ph = st.empty()
        tr_losses, vl_losses, tr_accs, vl_accs = [], [], [], []

        for ep in range(epochs):
            model.train()
            ep_loss, correct, total = 0.0, 0, 0
            for step, batch in enumerate(train_dl):
                ids  = batch["input_ids"].to(device)
                mask = batch["attention_mask"].to(device)
                lbls = batch["labels"].to(device)
                optimizer.zero_grad()
                out  = model(input_ids=ids, attention_mask=mask, labels=lbls)
                out.loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step(); scheduler.step()
                ep_loss  += out.loss.item()
                correct  += (out.logits.argmax(-1) == lbls).sum().item()
                total    += lbls.size(0)
                g = (ep * len(train_dl) + step + 1)
                prog.progress(int(g / (epochs * len(train_dl)) * 100))

            tr_losses.append(ep_loss / len(train_dl))
            tr_accs.append(correct / total)

            model.eval()
            vl, vc, vt = 0.0, 0, 0
            with torch.no_grad():
                for batch in test_dl:
                    ids  = batch["input_ids"].to(device)
                    mask = batch["attention_mask"].to(device)
                    lbls = batch["labels"].to(device)
                    out  = model(input_ids=ids, attention_mask=mask, labels=lbls)
                    vl  += out.loss.item()
                    vc  += (out.logits.argmax(-1) == lbls).sum().item()
                    vt  += lbls.size(0)
            vl_losses.append(vl / len(test_dl))
            vl_accs.append(vc / vt)

            stat.info(f"Epoch {ep+1}/{epochs} — Train Loss: {tr_losses[-1]:.4f} | "
                       f"Train Acc: {tr_accs[-1]:.4f} | Val Acc: {vl_accs[-1]:.4f}")

            ep_range = list(range(1, len(tr_losses)+1))
            fig_c = go.Figure()
            fig_c.add_trace(go.Scatter(x=ep_range, y=tr_losses, name="Train Loss", line=dict(color="#e74c3c", width=2)))
            fig_c.add_trace(go.Scatter(x=ep_range, y=vl_losses, name="Val Loss",   line=dict(color="#f39c12", width=2, dash="dash")))
            fig_c.add_trace(go.Scatter(x=ep_range, y=tr_accs,   name="Train Acc",  line=dict(color="#2ecc71", width=2)))
            fig_c.add_trace(go.Scatter(x=ep_range, y=vl_accs,   name="Val Acc",    line=dict(color="#3498db", width=2, dash="dash")))
            fig_c.update_layout(height=340, margin=dict(t=10,b=10),
                                 xaxis_title="Epoch", yaxis_title="Value")
            chart_ph.plotly_chart(fig_c, use_container_width=True)

        prog.progress(100)

    # ── Results ───────────────────────────────────────────────────────────────
    with tab3:
        model.eval()
        all_preds, all_labels, all_probs = [], [], []
        with torch.no_grad():
            for batch in test_dl:
                ids  = batch["input_ids"].to(device)
                mask = batch["attention_mask"].to(device)
                lbls = batch["labels"].to(device)
                out  = model(input_ids=ids, attention_mask=mask)
                probs = torch.softmax(out.logits, dim=-1)
                all_preds.extend(out.logits.argmax(-1).cpu().numpy())
                all_labels.extend(lbls.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())

        all_preds  = np.array(all_preds)
        all_labels = np.array(all_labels)
        all_probs  = np.array(all_probs)

        acc    = accuracy_score(all_labels, all_preds)
        f1_mac = f1_score(all_labels, all_preds, average="macro")
        report = classification_report(all_labels, all_preds,
                                        target_names=["positive","negative","neutral"],
                                        output_dict=True)

        m1, m2, m3 = st.columns(3)
        m1.metric("Test Accuracy", f"{acc*100:.2f}%")
        m2.metric("Macro F1",      f"{f1_mac:.4f}")
        m3.metric("Test Samples",  len(all_labels))

        col_cm, col_f1 = st.columns(2)
        with col_cm:
            st.subheader("Confusion Matrix")
            cm = confusion_matrix(all_labels, all_preds)
            fig_cm = px.imshow(cm, text_auto=True,
                               x=["positive","negative","neutral"],
                               y=["positive","negative","neutral"],
                               color_continuous_scale="Blues",
                               labels=dict(x="Predicted", y="Actual"))
            fig_cm.update_layout(height=350, margin=dict(t=10,b=10))
            st.plotly_chart(fig_cm, use_container_width=True)

        with col_f1:
            st.subheader("Per-Class F1 Score")
            classes = ["positive","negative","neutral"]
            f1s = [report[c]["f1-score"] for c in classes]
            fig_f1 = px.bar(x=classes, y=f1s, color=classes,
                            color_discrete_map=COLORS,
                            labels={"x":"Class","y":"F1 Score"}, range_y=[0,1])
            fig_f1.update_layout(showlegend=False, height=350, margin=dict(t=10,b=10))
            st.plotly_chart(fig_f1, use_container_width=True)

        # Live inference
        st.subheader("✍️ Try it — Live Inference")
        user_text = st.text_area("Enter text:", placeholder="Type a product review...")
        if st.button("🔍 Predict", type="primary"):
            if user_text.strip():
                enc = tokenizer(user_text, max_length=max_len,
                                padding="max_length", truncation=True,
                                return_tensors="pt")
                model.eval()
                with torch.no_grad():
                    out   = model(input_ids=enc["input_ids"].to(device),
                                  attention_mask=enc["attention_mask"].to(device))
                    probs = torch.softmax(out.logits, dim=-1).cpu().numpy()[0]
                pred = ID2LABEL[int(probs.argmax())]
                conf = float(probs.max())
                st.success(f"{EMOJI[pred]} **{pred.upper()}** — {conf*100:.1f}% confidence")
                fig_b = px.bar(x=["positive","negative","neutral"], y=probs,
                               color=["positive","negative","neutral"],
                               color_discrete_map=COLORS,
                               labels={"x":"Sentiment","y":"Probability"}, range_y=[0,1])
                fig_b.update_layout(showlegend=False, height=280, margin=dict(t=10,b=10))
                st.plotly_chart(fig_b, use_container_width=True)
            else:
                st.warning("Please enter some text.")

        st.subheader("Classification Report")
        st.dataframe(pd.DataFrame(report).T.round(4), use_container_width=True)

else:
    with tab2:
        st.info("👈 Configure settings and click **Fine-tune & Evaluate**")
    with tab3:
        st.info("👈 Train the model first to see results")
