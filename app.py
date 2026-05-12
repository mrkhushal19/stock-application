import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import ta
import datetime
import warnings
from scipy.fftpack import fft, ifft
from sklearn.mixture import GaussianMixture

warnings.filterwarnings('ignore')

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="Hyper-Quant Terminal", page_icon="🌌", layout="wide")

# --- CUSTOM CSS FOR DARK THEME & GLASSMORPHISM ---
st.markdown("""
<style>
    .stApp { background-color: #050505; color: #e2e8f0; }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; background-color: #111111; padding: 10px; border-radius: 12px; border: 1px solid #222; }
    .stTabs [data-baseweb="tab"] { height: 45px; white-space: pre-wrap; background-color: transparent; border-radius: 8px; gap: 1px; padding: 10px 20px; transition: 0.3s; color: #888; }
    .stTabs [aria-selected="true"] { background-color: #8b5cf6 !important; color: white !important; font-weight: bold; box-shadow: 0 0 15px rgba(139, 92, 246, 0.5); }
    div[data-testid="metric-container"] {
        background: linear-gradient(145deg, #111 0%, #080808 100%);
        border: 1px solid rgba(139, 92, 246, 0.2);
        padding: 20px;
        border-radius: 16px;
        box-shadow: 0 4px 30px rgba(0, 0, 0, 0.5);
        transition: transform 0.2s;
    }
    div[data-testid="metric-container"]:hover { transform: translateY(-2px); border-color: rgba(139, 92, 246, 0.8); }
    [data-testid="stSidebar"] { background-color: #0a0a0a; border-right: 1px solid #222; }
    .footer { position: fixed; left: 0; bottom: 0; width: 100%; background: rgba(5, 5, 5, 0.9); backdrop-filter: blur(10px); color: #555; text-align: center; padding: 12px; font-size: 12px; border-top: 1px solid #222; z-index: 100; }
</style>
""", unsafe_allow_html=True)

# --- SIDEBAR ---
st.sidebar.markdown("## 🌌 God-Mode Settings")
ticker_input = st.sidebar.text_input("Stock Ticker", value="NVDA").upper()
start_date = st.sidebar.date_input("Start Date", value=datetime.date.today() - datetime.timedelta(days=730))
end_date = st.sidebar.date_input("End Date", value=datetime.date.today())
interval_input = st.sidebar.selectbox("Interval", options=["1d", "1wk", "1mo"], index=0)

st.sidebar.markdown("### Advanced Options")
risk_free_rate = st.sidebar.number_input("Risk-Free Rate (%)", value=4.5, step=0.1) / 100
mc_sims = st.sidebar.slider("Monte Carlo Simulations", 100, 1000, 200, step=100)
mc_days = st.sidebar.slider("Forecast Horizon (Days)", 10, 252, 30, step=10)

load_data_btn = st.sidebar.button("Initialize Terminal", type="primary", use_container_width=True)

# --- DATA FETCHING ---
@st.cache_data(ttl=300)
def fetch_stock_data(ticker, start, end, interval):
    ticker_obj = yf.Ticker(ticker)
    df = ticker_obj.history(start=start, end=end, interval=interval)
    
    end_30 = datetime.date.today()
    start_30 = end_30 - datetime.timedelta(days=30)
    df_30 = ticker_obj.history(start=start_30, end=end_30, interval="1d")
    
    try: info = ticker_obj.info
    except: info = {}
    try: news = ticker_obj.news
    except: news = []
        
    return df, df_30, info, news

# --- CALC METRICS ---
def calc_risk_metrics(df, rf):
    if df.empty or len(df) < 2: return 0, 0, 0
    daily_returns = df['Close'].pct_change().dropna()
    annual_volatility = daily_returns.std() * np.sqrt(252)
    annual_return = (df['Close'].iloc[-1] / df['Close'].iloc[0]) ** (252/len(df)) - 1
    sharpe = (annual_return - rf) / annual_volatility if annual_volatility != 0 else 0
    
    cum_returns = (1 + daily_returns).cumprod()
    peak = cum_returns.cummax()
    drawdown = (cum_returns - peak) / peak
    max_dd = drawdown.min()
    return annual_volatility, sharpe, max_dd

# --- MAIN LAYOUT ---
st.title(f"Terminal: {ticker_input}")

tabs = st.tabs([
    "📊 Overview & Regimes", 
    "📈 Quantum Charts", 
    "🔮 Signals & FFT", 
    "💼 MPT Optimizer", 
    "🕹️ Backtest AI", 
    "🏦 3D Options Surface"
])

if not load_data_btn and 'data_loaded' not in st.session_state:
    st.info("👈 Configure parameters and click 'Initialize Terminal'. Prepare for extreme quantitative power.")
else:
    st.session_state['data_loaded'] = True
    with st.spinner("Compiling High-Dimensional Math..."):
        try:
            df, df_30, info, news = fetch_stock_data(ticker_input, start_date, end_date, interval_input)
            ticker_obj = yf.Ticker(ticker_input)
            
            if df.empty:
                st.error("No historical data found.")
            else:
                volatility, sharpe, max_dd = calc_risk_metrics(df, risk_free_rate)
                
                # --- OVERVIEW & REGIMES TAB ---
                with tabs[0]:
                    col1, col2, col3, col4, col5 = st.columns(5)
                    cp = info.get("currentPrice", df['Close'].iloc[-1])
                    pc = info.get("previousClose", df['Close'].iloc[-2] if len(df)>1 else cp)
                    dc = ((cp - pc)/pc)*100 if pc else 0
                    
                    col1.metric("Price", f"${cp:.2f}", f"{dc:.2f}%")
                    col2.metric("Market Cap", f"${info.get('marketCap', 0)/1e9:.2f}B" if info.get('marketCap') else "N/A")
                    col3.metric("Volatility (Ann)", f"{volatility*100:.2f}%")
                    col4.metric("Sharpe Ratio", f"{sharpe:.2f}")
                    col5.metric("Max Drawdown", f"{max_dd*100:.2f}%")
                    
                    st.divider()
                    
                    c1, c2 = st.columns([2, 1])
                    with c1:
                        st.markdown("### Hidden Market Regime Detection")
                        st.write("Using a Gaussian Mixture Model (Machine Learning) to mathematically probability-score the current volatility state based on the selected timeframe.")
                        
                        returns_arr = df['Close'].pct_change().dropna().values.reshape(-1, 1)
                        if len(returns_arr) > 50:
                            gmm = GaussianMixture(n_components=2, covariance_type='spherical', random_state=42)
                            gmm.fit(returns_arr)
                            hidden_states = gmm.predict(returns_arr)
                            probs = gmm.predict_proba(returns_arr)
                            
                            # Identify which state is high vol vs low vol
                            if gmm.covariances_[0] > gmm.covariances_[1]:
                                state_names = {0: "High Volatility (Bearish/Transition)", 1: "Low Volatility (Bullish Trend)"}
                                state_colors = {0: "#ef4444", 1: "#10b981"}
                            else:
                                state_names = {1: "High Volatility (Bearish/Transition)", 0: "Low Volatility (Bullish Trend)"}
                                state_colors = {1: "#ef4444", 0: "#10b981"}
                                
                            curr_state = hidden_states[-1]
                            curr_prob = probs[-1][curr_state] * 100
                            
                            st.markdown(f"#### Detected State: <span style='color:{state_colors[curr_state]}'>{state_names[curr_state]}</span>", unsafe_allow_html=True)
                            st.progress(curr_prob/100, text=f"Mathematical Confidence: {curr_prob:.1f}%")
                        else:
                            st.write("Not enough data to run ML regime detection.")

                    with c2:
                        st.markdown("### Company Profile")
                        st.write(f"**Sector**: {info.get('sector', 'N/A')}")
                        st.write(f"**Industry**: {info.get('industry', 'N/A')}")
                        st.write(f"**P/E**: {info.get('trailingPE', 'N/A')}")
                        st.write(f"**Div Yield**: {info.get('dividendYield', 0)*100:.2f}%" if info.get('dividendYield') else "N/A")

                # --- QUANTUM CHARTS (VOLUME PROFILE) TAB ---
                with tabs[1]:
                    st.markdown("### Advanced Price Action & Volume Profile")
                    st.write("The horizontal bars represent Price-by-Volume clusters, identifying major invisible support and resistance zones.")
                    chart_type = st.radio("Chart Type", ["Candlestick", "Heikin-Ashi"], horizontal=True)
                    
                    df_c = df.copy()
                    if chart_type == "Heikin-Ashi":
                        df_c['HA_Close'] = (df_c['Open'] + df_c['High'] + df_c['Low'] + df_c['Close']) / 4
                        df_c['HA_Open'] = (df_c['Open'].shift(1) + df_c['Close'].shift(1)) / 2
                        df_c['HA_Open'].iloc[0] = (df_c['Open'].iloc[0] + df_c['Close'].iloc[0]) / 2
                        df_c['HA_High'] = df_c[['High', 'HA_Open', 'HA_Close']].max(axis=1)
                        df_c['HA_Low'] = df_c[['Low', 'HA_Open', 'HA_Close']].min(axis=1)
                    
                    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.8, 0.2], vertical_spacing=0.02)
                    
                    if chart_type == "Candlestick":
                        fig.add_trace(go.Candlestick(x=df_c.index, open=df_c['Open'], high=df_c['High'], low=df_c['Low'], close=df_c['Close'], name='Price'), row=1, col=1)
                    elif chart_type == "Heikin-Ashi":
                        fig.add_trace(go.Candlestick(x=df_c.index, open=df_c['HA_Open'], high=df_c['HA_High'], low=df_c['HA_Low'], close=df_c['HA_Close'], name='HA Price'), row=1, col=1)
                        
                    # Volume Profile
                    price_bins = np.linspace(df_c['Low'].min(), df_c['High'].max(), 50)
                    vol_profile, _ = np.histogram(df_c['Close'], bins=price_bins, weights=df_c['Volume'])
                    fig.add_trace(go.Bar(y=price_bins, x=vol_profile, orientation='h', marker_color='rgba(139, 92, 246, 0.2)', xaxis='x2', hoverinfo='none', name='Vol Profile'), row=1, col=1)
                    
                    # Volume Bars
                    colors = ['#10b981' if c >= o else '#ef4444' for c, o in zip(df_c['Close'], df_c['Open'])]
                    fig.add_trace(go.Bar(x=df_c.index, y=df_c['Volume'], marker_color=colors, name='Volume'), row=2, col=1)
                    
                    fig.update_layout(
                        template="plotly_dark", height=800, xaxis_rangeslider_visible=False, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                        xaxis2=dict(overlaying='x', side='top', showticklabels=False, range=[0, max(vol_profile)*3]) # Scaled to not cover full chart
                    )
                    st.plotly_chart(fig, use_container_width=True)

                # --- SIGNALS & FFT TAB ---
                with tabs[2]:
                    st.markdown("### Fast Fourier Transform (FFT) Signal Extraction")
                    st.write("Using quantum signal processing techniques to strip out high-frequency noise from the chaotic stock chart, revealing the mathematically dominant underlying macro cycles.")
                    
                    close_prices = df['Close'].values
                    yf_fft = fft(close_prices)
                    yf_filtered = yf_fft.copy()
                    
                    # Filter out noise (keep only top 15 lowest frequency components)
                    cutoff = 15
                    if len(yf_filtered) > cutoff*2:
                        yf_filtered[cutoff:-cutoff] = 0 
                        
                    filtered_price = np.real(ifft(yf_filtered))
                    
                    fig_fft = go.Figure()
                    fig_fft.add_trace(go.Scatter(x=df.index, y=close_prices, line=dict(color='rgba(255,255,255,0.2)', width=1), name='Raw Chaotic Price'))
                    fig_fft.add_trace(go.Scatter(x=df.index, y=filtered_price, line=dict(color='#f59e0b', width=4), name='FFT Dominant Waveform'))
                    fig_fft.update_layout(template="plotly_dark", height=600, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
                    st.plotly_chart(fig_fft, use_container_width=True)

                # --- MPT OPTIMIZER TAB ---
                with tabs[3]:
                    st.markdown("### Modern Portfolio Theory (MPT) Efficient Frontier")
                    st.write("Calculates the exact mathematical weights to allocate your capital among multiple stocks to achieve the absolute maximum return per unit of risk (Sharpe Ratio).")
                    
                    mpt_tickers = st.text_input("Enter basket of stocks for optimization (comma separated)", "NVDA, AAPL, TSLA, MSFT").upper()
                    mpt_list = [t.strip() for t in mpt_tickers.split(",") if t.strip()]
                    
                    if st.button("Run 5,000 Monte Carlo Portfolio Permutations"):
                        with st.spinner("Crunching multi-dimensional covariance matrices..."):
                            mpt_data = pd.DataFrame()
                            for t in mpt_list:
                                d = yf.download(t, start=start_date, end=end_date, progress=False)
                                if not d.empty:
                                    mpt_data[t] = d['Close'].squeeze()
                            
                            if not mpt_data.empty and len(mpt_data.columns) > 1:
                                mpt_returns = mpt_data.pct_change().dropna()
                                mean_returns = mpt_returns.mean() * 252
                                cov_matrix = mpt_returns.cov() * 252
                                
                                num_ports = 5000
                                results = np.zeros((3, num_ports))
                                weights_record = []
                                
                                for i in range(num_ports):
                                    weights = np.random.random(len(mpt_data.columns))
                                    weights /= np.sum(weights)
                                    weights_record.append(weights)
                                    
                                    p_ret = np.sum(mean_returns * weights)
                                    p_std = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
                                    
                                    results[0,i] = p_std
                                    results[1,i] = p_ret
                                    results[2,i] = (p_ret - risk_free_rate) / p_std if p_std != 0 else 0
                                    
                                max_sharpe_idx = np.argmax(results[2])
                                optimal_weights = weights_record[max_sharpe_idx]
                                
                                st.success(f"**Optimal Matrix Found (Max Sharpe: {results[2, max_sharpe_idx]:.2f})**")
                                
                                w_df = pd.DataFrame({"Asset": mpt_data.columns, "Weight Allocation": optimal_weights * 100})
                                
                                c1, c2 = st.columns([3,1])
                                with c1:
                                    fig_mpt = go.Figure(go.Scatter(x=results[0], y=results[1], mode='markers', marker=dict(color=results[2], colorscale='Viridis', showscale=True, size=4, title='Sharpe'), name='Random Portfolios'))
                                    fig_mpt.add_trace(go.Scatter(x=[results[0, max_sharpe_idx]], y=[results[1, max_sharpe_idx]], mode='markers', marker=dict(color='red', size=15, symbol='star'), name='Maximum Sharpe'))
                                    fig_mpt.update_layout(template="plotly_dark", title="The Efficient Frontier", xaxis_title="Annualized Volatility (Risk)", yaxis_title="Annualized Return", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
                                    st.plotly_chart(fig_mpt, use_container_width=True)
                                with c2:
                                    st.dataframe(w_df.style.format({"Weight Allocation": "{:.2f}%"}), use_container_width=True)
                            else:
                                st.error("Need at least 2 valid stocks for portfolio optimization.")

                # --- BACKTEST AI TAB ---
                with tabs[4]:
                    st.markdown("### Algorithmic Strategy Backtesting")
                    c1, c2 = st.columns(2)
                    short_window = c1.number_input("Short SMA", 5, 50, 10)
                    long_window = c2.number_input("Long SMA", 20, 200, 50)
                    
                    bt_df = df.copy()
                    bt_df['SMA_S'] = bt_df['Close'].rolling(short_window).mean()
                    bt_df['SMA_L'] = bt_df['Close'].rolling(long_window).mean()
                    
                    bt_df['Signal'] = np.where(bt_df['SMA_S'] > bt_df['SMA_L'], 1, 0)
                    bt_df['Market_Return'] = bt_df['Close'].pct_change()
                    bt_df['Strategy_Return'] = bt_df['Market_Return'] * bt_df['Signal'].shift(1)
                    
                    bt_df['Cum_Market'] = (1 + bt_df['Market_Return']).cumprod()
                    bt_df['Cum_Strategy'] = (1 + bt_df['Strategy_Return']).cumprod()
                    
                    fig_bt = go.Figure()
                    fig_bt.add_trace(go.Scatter(x=bt_df.index, y=bt_df['Cum_Market'], line=dict(color='#555'), name='Buy & Hold'))
                    fig_bt.add_trace(go.Scatter(x=bt_df.index, y=bt_df['Cum_Strategy'], line=dict(color='#8b5cf6', width=3), name='Algo Strategy'))
                    fig_bt.update_layout(template="plotly_dark", height=500, title="Equity Curve Simulation", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
                    st.plotly_chart(fig_bt, use_container_width=True)
                    
                    strat_ret = (bt_df['Cum_Strategy'].iloc[-1] - 1) * 100 if not pd.isna(bt_df['Cum_Strategy'].iloc[-1]) else 0
                    mkt_ret = (bt_df['Cum_Market'].iloc[-1] - 1) * 100 if not pd.isna(bt_df['Cum_Market'].iloc[-1]) else 0
                    st.metric("Strategy Total Return", f"{strat_ret:.2f}%", f"{strat_ret - mkt_ret:.2f}% vs Buy & Hold")

                # --- 3D OPTIONS SURFACE TAB ---
                with tabs[5]:
                    st.markdown("### 3D Options Implied Volatility Surface")
                    st.write("Visualizing the Black-Scholes Volatility Smile across Strike Prices and Time to Expiration.")
                    
                    try:
                        opts = ticker_obj.options
                        if opts:
                            dates_to_fetch = opts[:4] # Only fetch first 4 expirations to prevent blocking limits
                            surface_data = []
                            for d in dates_to_fetch:
                                chain = ticker_obj.option_chain(d)
                                calls = chain.calls
                                cp = df['Close'].iloc[-1]
                                # Filter strikes near money for clean surface
                                calls = calls[(calls['strike'] > cp*0.7) & (calls['strike'] < cp*1.3)]
                                
                                dte = (datetime.datetime.strptime(d, "%Y-%m-%d").date() - datetime.date.today()).days
                                if dte <= 0: dte = 1
                                
                                for _, row in calls.iterrows():
                                    surface_data.append({'DTE': dte, 'Strike': row['strike'], 'IV': row['impliedVolatility']})
                                    
                            surf_df = pd.DataFrame(surface_data)
                            if not surf_df.empty:
                                z_data = surf_df.pivot_table(index='DTE', columns='Strike', values='IV').interpolate(method='linear', axis=1).bfill(axis=1).ffill(axis=1)
                                
                                fig_3d = go.Figure(data=[go.Surface(z=z_data.values, x=z_data.columns, y=z_data.index, colorscale='Electric', opacity=0.9)])
                                fig_3d.update_layout(scene=dict(xaxis_title='Strike ($)', yaxis_title='DTE (Days)', zaxis_title='Implied Vol'), template="plotly_dark", height=800, margin=dict(l=0, r=0, b=0, t=20), paper_bgcolor='rgba(0,0,0,0)')
                                st.plotly_chart(fig_3d, use_container_width=True)
                            else:
                                st.warning("Insufficient options data near-the-money.")
                        else:
                            st.info("No options chains available.")
                    except Exception as e:
                        st.info(f"Options surface rendering blocked or unavailable: {e}")

        except Exception as e:
            st.error(f"Critical System Failure: {e}")

# --- FOOTER ---
st.markdown(f'<div class="footer">🌌 God-Mode Quant Engine | Powered by Mathematics & Machine Learning | Last Sync: {datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")}</div>', unsafe_allow_html=True)
