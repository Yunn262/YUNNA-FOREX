# app.py — Forex/Crypto PRO (LightGBM classification per-horizon + public CCXT + TradingView-like UI)
# Dependencies: streamlit, ccxt, lightgbm, plotly, pandas, numpy, scikit-learn, joblib
import streamlit as st
import pandas as pd
import numpy as np
import ccxt
import joblib
import math
from datetime import timedelta
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
import lightgbm as lgb
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(layout="wide", page_title="Forex/Crypto IA — PRO (Classifiers)")
st.title("⚡ Forex/Crypto IA — PRO (LightGBM Classifiers per-horizon)")

MODEL_SAVE = "pro_models_class.joblib"

# -------------------------
# Exchanges supported (ccxt)
# -------------------------
EXCHANGE_LIST = {
    "Binance": "binance",
    "Coinbase Pro": "coinbasepro",
    "Kraken": "kraken",
    "KuCoin": "kucoin"
}

def create_exchange(name):
    id_ = EXCHANGE_LIST.get(name)
    if id_ is None:
        raise RuntimeError("Exchange not supported")
    ex_class = getattr(ccxt, id_)
    return ex_class({'enableRateLimit': True})

@st.cache_data(ttl=20)
def fetch_ohlcv(exchange_name, symbol, timeframe, limit=1000):
    ex = create_exchange(exchange_name)
    try:
        ohlcv = ex.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
    except Exception as e:
        raise RuntimeError(f"Erro fetch_ohlcv: {e}")
    df = pd.DataFrame(ohlcv, columns=["ts","open","high","low","close","volume"])
    df['Date'] = pd.to_datetime(df['ts'], unit='ms')
    df = df[['Date','open','high','low','close','volume']]
    return df

# -------------------------
# Indicators
# -------------------------
def add_indicators(df):
    df = df.copy()
    df['EMA10'] = df['close'].ewm(span=10, adjust=False).mean()
    df['EMA50'] = df['close'].ewm(span=50, adjust=False).mean()
    df['EMA200'] = df['close'].ewm(span=200, adjust=False).mean()
    delta = df['close'].diff()
    up = delta.clip(lower=0)
    down = -delta.clip(upper=0)
    ema_up = up.ewm(com=13, adjust=False).mean()
    ema_down = down.ewm(com=13, adjust=False).mean().replace(0,1e-9)
    rs = ema_up / ema_down
    df['RSI14'] = 100 - (100 / (1 + rs))
    ema12 = df['close'].ewm(span=12, adjust=False).mean()
    ema26 = df['close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = ema12 - ema26
    df['MACD_sig'] = df['MACD'].ewm(span=9, adjust=False).mean()
    df['ret1'] = df['close'].pct_change().fillna(0)
    df = df.fillna(method='bfill').fillna(0)
    return df

# -------------------------
# Features & labels (classification)
# -------------------------
def build_features(df):
    X = pd.DataFrame()
    X['close'] = df['close']
    X['ema10'] = df['EMA10']
    X['ema50'] = df['EMA50']
    X['ema200'] = df['EMA200']
    X['ema_diff'] = df['EMA10'] - df['EMA50']
    X['rsi'] = df['RSI14']
    X['macd'] = df['MACD']
    X['ret1'] = df['ret1']
    X['t'] = np.arange(len(X))
    X = X.fillna(0)
    return X

def make_label_class(df, horizon):
    # label = 1 if price at t+h > price at t, else 0
    fut = df['close'].shift(-horizon)
    lbl = (fut > df['close']).astype(int)
    return lbl[:-horizon]

def train_lgb_classifier(X, y):
    params = {
        'objective': 'binary',
        'verbosity': -1,
        'n_estimators': 200,
        'learning_rate': 0.05,
        'num_leaves': 31
    }
    clf = lgb.LGBMClassifier(**params)
    clf.fit(X, y)
    return clf

# -------------------------
# Backtest & heatmap
# -------------------------
def simple_backtest(df, signals, initial_cap=10000.0, pos_size=1000.0):
    df_bt = df.copy().reset_index(drop=True)
    df_bt['signal'] = signals.values
    df_bt['next_ret'] = df_bt['close'].pct_change().shift(-1).fillna(0)
    equity = initial_cap
    equity_curve = []
    trades = []
    for i in range(len(df_bt)-1):
        sig = int(df_bt.loc[i,'signal'])
        if sig == 0:
            equity_curve.append(equity)
            continue
        pnl = pos_size * df_bt.loc[i+1,'next_ret'] * (1 if sig==1 else -1)
        equity += pnl
        trades.append({
            'time': df_bt.loc[i,'Date'],
            'signal': sig,
            'entry': float(df_bt.loc[i,'close']),
            'exit': float(df_bt.loc[i+1,'close']),
            'pnl': float(pnl),
            'equity': float(equity)
        })
        equity_curve.append(equity)
    while len(equity_curve) < len(df_bt):
        equity_curve.append(equity)
    trades_df = pd.DataFrame(trades)
    if trades_df.empty:
        summary = {'initial': initial_cap, 'final': equity, 'total_net':0.0, 'num_trades':0}
        return trades_df, equity_curve, summary
    total_net = trades_df['pnl'].sum()
    num_trades = len(trades_df)
    wins = (trades_df['pnl']>0).sum()
    winrate = wins/num_trades if num_trades>0 else 0.0
    eq_arr = np.array(equity_curve)
    peak = np.maximum.accumulate(eq_arr)
    dd = (eq_arr - peak)/peak
    max_dd = float(dd.min()) if len(dd)>0 else 0.0
    days = max(1, (df_bt['Date'].iloc[-1] - df_bt['Date'].iloc[0]).days)
    total_return = (equity - initial_cap)/initial_cap
    cagr = (1+total_return)**(365/days)-1 if days>0 else total_return
    daily = pd.Series(eq_arr)
    daily_ret = daily.pct_change().dropna()
    sharpe = (daily_ret.mean()/(daily_ret.std()+1e-9))*math.sqrt(252) if not daily_ret.empty else 0.0
    summary = {
        'initial': initial_cap, 'final': float(equity), 'total_net': float(total_net),
        'num_trades': int(num_trades), 'winrate': float(winrate), 'max_drawdown': float(max_dd),
        'cagr': float(cagr), 'sharpe': float(sharpe)
    }
    return trades_df, equity_curve, summary

def heatmap_hour_day(trades_df):
    if trades_df is None or trades_df.empty:
        return None
    df = trades_df.copy()
    df['time'] = pd.to_datetime(df['time'])
    df['hour'] = df['time'].dt.hour
    df['weekday'] = df['time'].dt.day_name()
    pivot = df.pivot_table(index='weekday', columns='hour', values='pnl', aggfunc='sum', fill_value=0)
    days = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
    pivot = pivot.reindex([d for d in days if d in pivot.index])
    return pivot

# -------------------------
# UI — controls
# -------------------------
left, middle, right = st.columns([1,2,1])
with left:
    st.subheader("Fonte (public)")
    exchange = st.selectbox("Exchange", list(EXCHANGE_LIST.keys()), index=0)
    symbol = st.text_input("Símbolo (ccxt format)", value="BTC/USDT")
    timeframe = st.selectbox("Timeframe", ["1m","5m","15m","1h","4h","1d"], index=3)
    limit = st.slider("Barras (limit)", 200, 2000, 1000, step=100)
    st.markdown("**Streaming (polling)**")
    enable_poll = st.checkbox("Ativar polling automático (meta refresh)", value=False)
    poll_secs = st.number_input("Intervalo polling (s)", min_value=5, max_value=600, value=20, step=5)
    st.markdown("**Horizontes**")
    h1 = st.checkbox("1 (curto)", value=True)
    h4 = st.checkbox("4 (médio)", value=True)
    h24 = st.checkbox("24 (longo)", value=True)
    horizons = [h for (h,flag) in [(1,h1),(4,h4),(24,h24)] if flag]
    st.markdown("---")
    st.subheader("Sinais / Backtest")
    prob_threshold = st.slider("Threshold probabilidade (p.ex. 0.55)", 0.5, 0.95, 0.55, step=0.01)
    run_backtest_flag = st.checkbox("Executar backtest (após previsões)", value=True)
    initial_cap = st.number_input("Capital inicial (USD)", value=10000.0)
    pos_size = st.number_input("Posição por trade (USD)", value=1000.0)
    st.markdown("---")
    if st.button("Buscar & Gerar (run)"):
        st.session_state['run'] = True
    if enable_poll:
        st.components.v1.html(f"<meta http-equiv='refresh' content='{poll_secs}'>", height=0)

with middle:
    st.subheader("Visão — Price / Indicators / Prob Predictions")

with right:
    st.subheader("Modelos")
    if st.button("Salvar modelos"):
        if 'models' in st.session_state and st.session_state['models']:
            joblib.dump({'models':st.session_state['models'],'scalers':st.session_state['scalers']}, MODEL_SAVE)
            st.success(f"Modelos salvos em {MODEL_SAVE}")
        else:
            st.info("Nenhum modelo treinado para salvar.")
    if st.button("Carregar modelos"):
        try:
            d = joblib.load(MODEL_SAVE)
            st.session_state['models'] = d.get('models',{})
            st.session_state['scalers'] = d.get('scalers',{})
            st.success("Modelos carregados.")
        except Exception as e:
            st.error("Falha carregar modelos: " + str(e))

# -------------------------
# Main execution
# -------------------------
if 'run' in st.session_state and st.session_state['run']:
    try:
        df = fetch_ohlcv(exchange, symbol, timeframe, limit)
    except Exception as e:
        st.error(f"Erro ao buscar dados: {e}")
        st.stop()
    if df is None or df.empty:
        st.error("Sem dados retornados. Verifique símbolo/exchange.")
        st.stop()

    df.columns = [c.lower() if c not in ['Date'] else c for c in df.columns]
    df = df.rename(columns={'Date':'Date','open':'open','high':'high','low':'low','close':'close','volume':'volume'})
    df = add_indicators(df)
    X = build_features(df)

    models = {}
    scalers = {}
    probs_last = {}

    for h in horizons:
        if len(df) <= h + 10:
            st.warning(f"Dados insuficientes para horizonte {h} (need > h+10)")
            continue
        y = make_label_class(df, h)
        X_train = X.iloc[:-h].copy()
        scaler = StandardScaler()
        Xs = scaler.fit_transform(X_train)
        clf = train_lgb_classifier(Xs, y)
        models[h] = clf
        scalers[h] = scaler
        xlast = X.iloc[[-1]]
        xlast_s = scaler.transform(xlast)
        prob = float(clf.predict_proba(xlast_s)[:,1][0])
        probs_last[h] = prob

    st.session_state['models'] = models
    st.session_state['scalers'] = scalers

    # Build per-horizon probability series and convert to signals
    sigs = pd.DataFrame(index=df.index)
    for h in horizons:
        model = models.get(h)
        sc = scalers.get(h)
        if model is None:
            sigs[f'sig_{h}'] = 0
            continue
        X_local = X.iloc[:-h]
        Xs_local = sc.transform(X_local)
        prob_series = model.predict_proba(Xs_local)[:,1]
        # signal: 1 if prob > prob_threshold, -1 if prob < (1 - prob_threshold), else 0
        sig_local = np.zeros(len(prob_series), dtype=int)
        sig_local[prob_series > prob_threshold] = 1
        sig_local[prob_series < (1 - prob_threshold)] = -1
        sigs[f'sig_{h}'] = np.concatenate([sig_local, np.zeros(h, dtype=int)])

    if not sigs.empty:
        votes = sigs.sum(axis=1)
        combined = votes.apply(lambda v: 1 if v>0 else (-1 if v<0 else 0))
    else:
        combined = pd.Series(0, index=df.index)

    trades_df, equity_curve, summary = None, None, None
    if run_backtest_flag:
        trades_df, equity_curve, summary = simple_backtest(df[['Date','close']].copy(), combined, initial_cap=initial_cap, pos_size=pos_size)
        df['equity'] = equity_curve

    # Plot price + EMAs + probability markers for last point
    palette = {"price":"#00D2FF","ema10":"#FFD166","ema50":"#06D6A0","ema200":"#7A3EAE","pred":"#FF6B6B"}
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df['Date'], y=df['close'], name="Price", line=dict(color=palette['price'], width=2)))
    fig.add_trace(go.Scatter(x=df['Date'], y=df['EMA10'], name="EMA10", line=dict(color=palette['ema10'], width=1)))
    fig.add_trace(go.Scatter(x=df['Date'], y=df['EMA50'], name="EMA50", line=dict(color=palette['ema50'], width=1)))
    fig.add_trace(go.Scatter(x=df['Date'], y=df['EMA200'], name="EMA200", line=dict(color=palette['ema200'], width=1, dash='dot')))

    for h,p in probs_last.items():
        # place marker slightly to the right
        if len(df['Date'])>=2:
            dt = (df['Date'].iloc[-1] - df['Date'].iloc[-2])
        else:
            dt = pd.Timedelta(1, unit='m')
        # show probability as text
        fig.add_trace(go.Scatter(x=[df['Date'].iloc[-1] + dt*h], y=[df['close'].iloc[-1]],
                                 mode='markers+text', marker=dict(size=12, color=palette['pred']),
                                 text=[f"{h}h: {p:.2f}"], textposition="top center", name=f"Prob {h}"))

    fig.update_layout(title=f"{exchange} {symbol} — Price + Prob predictions", template='plotly_dark', height=450)
    st.plotly_chart(fig, use_container_width=True)

    # Indicators
    ind1 = go.Figure()
    ind1.add_trace(go.Scatter(x=df['Date'], y=df['RSI14'], name='RSI14'))
    ind1.update_layout(template='plotly_dark', height=200, yaxis=dict(range=[0,100]))
    ind2 = go.Figure()
    ind2.add_trace(go.Bar(x=df['Date'], y=df['MACD'] - df['MACD_sig'], name='MACD hist'))
    ind2.add_trace(go.Scatter(x=df['Date'], y=df['MACD'], name='MACD'))
    ind2.add_trace(go.Scatter(x=df['Date'], y=df['MACD_sig'], name='MACD sig'))
    ind2.update_layout(template='plotly_dark', height=250)
    st.plotly_chart(ind1, use_container_width=True)
    st.plotly_chart(ind2, use_container_width=True)

    # Right-side TradingView-like panel
    c1, c2 = st.columns([2,1])
    with c2:
        st.markdown("## Painel (Estilo TradingView)")
        last_price = float(df['close'].iloc[-1])
        preds_table = []
        for h in sorted(probs_last.keys()):
            p = probs_last[h]
            dirc = "BUY" if p > prob_threshold else ("SELL" if p < (1-prob_threshold) else "NEUTRAL")
            preds_table.append({"horizon":h, "prob":round(p,3), "dir":dirc})
        if preds_table:
            st.table(pd.DataFrame(preds_table).set_index('horizon'))
        st.markdown("**Sinal combinado (voto majoritário)**")
        last_sig = int(combined.iloc[-1])
        if last_sig == 1:
            st.success("🔼 BUY")
        elif last_sig == -1:
            st.error("🔽 SELL")
        else:
            st.info("— NEUTRAL —")
        st.markdown("---")
        st.markdown("**Ordens simuladas**")
        st.number_input("Preço (ordem)", value=last_price, key="order_price")
        st.selectbox("Tipo", ["Market","Limit"])
        st.button("Enviar ordem (simulada)")

    # Backtest & metrics + heatmap
    st.markdown("## Backtest & Metrics")
    if summary is None:
        st.info("Backtest não executado.")
    else:
        cols = st.columns(4)
        cols[0].metric("Final Equity", f"${summary['final']:.2f}")
        cols[1].metric("Total Net", f"${summary['total_net']:.2f}")
        cols[2].metric("Trades", f"{summary['num_trades']}")
        cols[3].metric("Winrate", f"{summary['winrate']*100:.2f}%")
        st.markdown("### Equity curve")
        eq_fig = go.Figure()
        eq_fig.add_trace(go.Scatter(x=df['Date'], y=df['equity'], name='Equity', line=dict(color='#00FFAB')))
        eq_fig.update_layout(template='plotly_dark', height=300)
        st.plotly_chart(eq_fig, use_container_width=True)

        if trades_df is not None and not trades_df.empty:
            st.markdown("### Trades (últimos 200)")
            st.dataframe(trades_df.sort_values('time', ascending=False).head(200))
            pivot = heatmap_hour_day(trades_df)
            if pivot is not None:
                st.markdown("### Heatmap PnL (Weekday x Hour)")
                fig_h = px.imshow(pivot.values, labels=dict(x="Hour", y="Weekday", color="PnL"),
                                  x=list(pivot.columns), y=list(pivot.index), text_auto=True, origin='lower')
                fig_h.update_layout(template='plotly_dark', height=450)
                st.plotly_chart(fig_h, use_container_width=True)

    # Save / download models & preds
    if 'models' in st.session_state and st.session_state['models']:
        if st.button("Download modelos (joblib)"):
            joblib.dump({'models':st.session_state['models'],'scalers':st.session_state['scalers']}, MODEL_SAVE)
            st.success(f"{MODEL_SAVE} salvo no disco.")

    if probs_last:
        pred_df = pd.DataFrame([
            {'horizon':h, 'probability':probs_last[h], 'last_price': last_price}
            for h in probs_last.keys()
        ])
        csv = pred_df.to_csv(index=False).encode()
        st.download_button("Download probabilidades (CSV)", data=csv, file_name="probs_class.csv", mime="text/csv")

else:
    st.info("Ajuste parâmetros à esquerda e clique em 'Buscar & Gerar (run)'.")
