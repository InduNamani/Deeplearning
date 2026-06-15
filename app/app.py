import os, warnings, math
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Bidirectional, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# ── Config ────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="BiLSTM Predictor", page_icon="🔄", layout="wide")

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "stock.csv")

st.title("🔄 BiLSTM — Stock Price Predictor")
st.caption("Bidirectional LSTM · Reads sequence forward & backward · Time Series Forecasting")

# ── Load data ─────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH, parse_dates=["Date"])
    df.sort_values("Date", inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df

df = load_data()

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.header("⚙️ BiLSTM Settings")
look_back   = st.sidebar.slider("Look-Back Window (days)", 10, 60, 20)
lstm_units  = st.sidebar.selectbox("BiLSTM Units", [32, 64, 128], index=1)
num_layers  = st.sidebar.radio("BiLSTM Layers", [1, 2], index=1, horizontal=True)
dropout     = st.sidebar.slider("Dropout", 0.0, 0.5, 0.2, 0.1)
epochs      = st.sidebar.slider("Epochs", 10, 80, 30, 10)
batch_size  = st.sidebar.selectbox("Batch Size", [16, 32, 64], index=1)
train_pct   = st.sidebar.slider("Train Split %", 60, 85, 80)
future_days = st.sidebar.slider("Forecast Days", 5, 20, 10)
train_btn   = st.sidebar.button("🚀 Train & Predict", type="primary", use_container_width=True)

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["📊 Data", "📈 Training", "🔮 Forecast"])

with tab1:
    c1, c2, c3 = st.columns(3)
    c1.metric("Records",   len(df))
    c2.metric("Max Price", f"${df['Close'].max():.2f}")
    c3.metric("Min Price", f"${df['Close'].min():.2f}")

    st.subheader("Price History")
    fig_raw = px.line(df, x="Date", y="Close", labels={"Close": "Price ($)"})
    fig_raw.update_traces(line_color="#9b59b6")
    fig_raw.update_layout(height=340, margin=dict(t=10,b=10))
    st.plotly_chart(fig_raw, use_container_width=True)

    with st.expander("ℹ️ What is BiLSTM?"):
        st.markdown("""
**Bidirectional LSTM** runs two LSTM layers simultaneously:
- **Forward LSTM** → reads sequence left to right
- **Backward LSTM** → reads sequence right to left

Both outputs are **concatenated**, giving the model context from both past and future timesteps — making it more powerful than a standard LSTM for many tasks.

```
Input Sequence  →  [Forward LSTM]  ──┐
                                      ├──► Concat ► Dense ► Output
Input Sequence  →  [Backward LSTM] ──┘
```
        """)

    st.subheader("Sample Data")
    st.dataframe(df.tail(10), use_container_width=True)

# ── Helpers ───────────────────────────────────────────────────────────────────
def make_sequences(data, look_back):
    X, y = [], []
    for i in range(len(data) - look_back):
        X.append(data[i:i+look_back, 0])
        y.append(data[i+look_back, 0])
    return np.array(X), np.array(y)

# ── Training ──────────────────────────────────────────────────────────────────
if train_btn:
    prices = df[["Close"]].values
    scaler = MinMaxScaler((0, 1))
    scaled = scaler.fit_transform(prices)

    split      = int(len(scaled) * train_pct / 100)
    train_data = scaled[:split]
    test_data  = scaled[split - look_back:]

    X_train, y_train = make_sequences(train_data, look_back)
    X_test,  y_test  = make_sequences(test_data,  look_back)
    X_train = X_train.reshape(-1, look_back, 1)
    X_test  = X_test.reshape(-1,  look_back, 1)

    # Build BiLSTM model
    model = Sequential()
    if num_layers == 1:
        model.add(Bidirectional(LSTM(lstm_units), input_shape=(look_back, 1)))
        model.add(Dropout(dropout))
    else:
        model.add(Bidirectional(LSTM(lstm_units, return_sequences=True),
                                input_shape=(look_back, 1)))
        model.add(Dropout(dropout))
        model.add(Bidirectional(LSTM(lstm_units)))
        model.add(Dropout(dropout))
    model.add(Dense(1))
    model.compile(optimizer="adam", loss="mse")

    with tab2:
        st.subheader("Training Progress")
        st.caption(f"Model: **{num_layers}-layer BiLSTM** · Units per direction: **{lstm_units}** · Total LSTM units: **{lstm_units*2}**")
        prog = st.progress(0)
        stat = st.empty()
        chart_ph = st.empty()
        h_loss, h_val_loss = [], []

        class CB(tf.keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                logs = logs or {}
                h_loss.append(logs.get("loss", 0))
                h_val_loss.append(logs.get("val_loss", 0))
                prog.progress(int((epoch+1)/epochs*100))
                stat.write(f"Epoch {epoch+1}/{epochs} — "
                           f"loss: {logs.get('loss',0):.5f} — "
                           f"val_loss: {logs.get('val_loss',0):.5f}")
                if len(h_loss) > 1:
                    ep = list(range(1, len(h_loss)+1))
                    fig_c = go.Figure()
                    fig_c.add_trace(go.Scatter(x=ep, y=h_loss,     name="Train Loss",
                                               line=dict(color="#9b59b6", width=2)))
                    fig_c.add_trace(go.Scatter(x=ep, y=h_val_loss, name="Val Loss",
                                               line=dict(color="#e74c3c", width=2, dash="dash")))
                    fig_c.update_layout(height=320, margin=dict(t=10,b=10),
                                        xaxis_title="Epoch", yaxis_title="MSE Loss")
                    chart_ph.plotly_chart(fig_c, use_container_width=True)

        es = EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)
        model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size,
                  validation_split=0.1, callbacks=[es, CB()], verbose=0)
        prog.progress(100)
        stat.success("✅ Training complete!")

        # Metrics
        train_pred  = scaler.inverse_transform(model.predict(X_train, verbose=0))
        test_pred   = scaler.inverse_transform(model.predict(X_test,  verbose=0))
        y_train_inv = scaler.inverse_transform(y_train.reshape(-1,1))
        y_test_inv  = scaler.inverse_transform(y_test.reshape(-1,1))

        rmse = math.sqrt(mean_squared_error(y_test_inv, test_pred))
        mae  = mean_absolute_error(y_test_inv, test_pred)
        r2   = r2_score(y_test_inv, test_pred)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Test RMSE",   f"{rmse:.4f}")
        m2.metric("Test MAE",    f"{mae:.4f}")
        m3.metric("Test R²",     f"{r2:.4f}")
        m4.metric("Total Params",f"{model.count_params():,}")

        # Actual vs Predicted
        st.subheader("Actual vs Predicted")
        train_dates = df["Date"].values[look_back:split]
        test_dates  = df["Date"].values[split:]
        fig_pred = go.Figure()
        fig_pred.add_trace(go.Scatter(x=df["Date"], y=df["Close"],
                                       name="Actual", line=dict(color="#aaa", width=1)))
        fig_pred.add_trace(go.Scatter(x=train_dates, y=train_pred.flatten(),
                                       name="Train Pred",
                                       line=dict(color="#f39c12", dash="dot", width=1.5)))
        fig_pred.add_trace(go.Scatter(x=test_dates, y=test_pred.flatten(),
                                       name="Test Pred",
                                       line=dict(color="#9b59b6", width=2)))
        fig_pred.update_layout(height=380, margin=dict(t=10,b=10),
                                xaxis_title="Date", yaxis_title="Price ($)")
        st.plotly_chart(fig_pred, use_container_width=True)

        # Residuals
        st.subheader("Residual Analysis")
        residuals = y_test_inv.flatten() - test_pred.flatten()
        col_r1, col_r2 = st.columns(2)
        with col_r1:
            fig_res = go.Figure()
            fig_res.add_trace(go.Scatter(y=residuals, mode="lines",
                                          line=dict(color="#e74c3c", width=1), name="Residual"))
            fig_res.add_hline(y=0, line_dash="dash", line_color="gray")
            fig_res.update_layout(height=280, margin=dict(t=10,b=10),
                                   xaxis_title="Sample", yaxis_title="Error")
            st.plotly_chart(fig_res, use_container_width=True)
        with col_r2:
            fig_hist = px.histogram(x=residuals, nbins=25,
                                     color_discrete_sequence=["#9b59b6"],
                                     labels={"x":"Residual","y":"Count"})
            fig_hist.update_layout(height=280, margin=dict(t=10,b=10))
            st.plotly_chart(fig_hist, use_container_width=True)

    # ── Forecast ──────────────────────────────────────────────────────────────
    with tab3:
        st.subheader(f"🔮 Next {future_days}-Day Forecast")

        seq = scaled[-look_back:].reshape(1, look_back, 1)
        future_preds = []
        for _ in range(future_days):
            p = model.predict(seq, verbose=0)[0, 0]
            future_preds.append(p)
            seq = np.append(seq[:, 1:, :], [[[p]]], axis=1)

        future_prices = scaler.inverse_transform(
            np.array(future_preds).reshape(-1,1)).flatten()
        last_date    = df["Date"].iloc[-1]
        future_dates = pd.date_range(last_date + pd.Timedelta(days=1),
                                      periods=future_days, freq="B")

        fig_fut = go.Figure()
        fig_fut.add_trace(go.Scatter(x=df["Date"].tail(60), y=df["Close"].tail(60),
                                      name="Historical", line=dict(color="#aaa", width=1.5)))
        fig_fut.add_trace(go.Scatter(x=future_dates, y=future_prices,
                                      name="BiLSTM Forecast",
                                      mode="lines+markers",
                                      line=dict(color="#9b59b6", width=2.5, dash="dot"),
                                      marker=dict(size=8, color="#9b59b6")))
        fig_fut.add_vline(x=str(last_date), line_dash="dash", line_color="gray")
        fig_fut.update_layout(height=380, margin=dict(t=10,b=10),
                               xaxis_title="Date", yaxis_title="Price ($)")
        st.plotly_chart(fig_fut, use_container_width=True)

        fut_df = pd.DataFrame({
            "Date":               future_dates.strftime("%Y-%m-%d"),
            "Forecast Price ($)": future_prices.round(2),
            "Change ($)":         np.diff(np.insert(future_prices, 0,
                                           df["Close"].iloc[-1])).round(2)
        })
        st.dataframe(fut_df, use_container_width=True)

else:
    with tab2:
        st.info("👈 Configure settings and click **Train & Predict**")
    with tab3:
        st.info("👈 Train the model first to see forecast")
