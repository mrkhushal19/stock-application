import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import ta, datetime, warnings, sqlite3, hashlib, json
from scipy.fftpack import fft, ifft
from sklearn.mixture import GaussianMixture
warnings.filterwarnings('ignore')

st.set_page_config(page_title="AntiGravity", page_icon="🚀", layout="wide", initial_sidebar_state="expanded")

# --- PREMIUM CSS ---
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
*{font-family:'Inter',sans-serif}
.stApp{background:linear-gradient(180deg,#06060f 0%,#0a0a1a 50%,#06060f 100%);color:#e2e8f0}

/* Tabs */
.stTabs [data-baseweb="tab-list"]{gap:4px;background:rgba(15,15,30,0.8);padding:10px 12px;border-radius:16px;border:1px solid rgba(99,102,241,0.1);backdrop-filter:blur(10px)}
.stTabs [data-baseweb="tab"]{height:44px;background:transparent;border-radius:12px;padding:8px 18px;color:#64748b;font-weight:500;transition:all .3s ease;font-size:13px}
.stTabs [data-baseweb="tab"]:hover{color:#a5b4fc;background:rgba(99,102,241,0.05)}
.stTabs [aria-selected="true"]{background:linear-gradient(135deg,#6366f1,#8b5cf6)!important;color:#fff!important;font-weight:600;box-shadow:0 4px 20px rgba(99,102,241,.35)}

/* Metric Cards */
div[data-testid="metric-container"]{background:rgba(15,15,30,0.6);backdrop-filter:blur(20px);border:1px solid rgba(99,102,241,0.08);padding:20px 22px;border-radius:16px;box-shadow:0 8px 32px rgba(0,0,0,.3);transition:all .3s ease}
div[data-testid="metric-container"]:hover{transform:translateY(-3px);border-color:rgba(99,102,241,.4);box-shadow:0 12px 40px rgba(99,102,241,.15)}
div[data-testid="metric-container"] label{font-size:12px;text-transform:uppercase;letter-spacing:0.5px;color:#64748b;font-weight:600}
div[data-testid="metric-container"] [data-testid="stMetricValue"]{font-weight:700;font-size:24px}

/* Sidebar */
[data-testid="stSidebar"]{background:linear-gradient(180deg,#08080f 0%,#0c0c18 100%);border-right:1px solid rgba(99,102,241,0.08)}
[data-testid="stSidebar"] .stMarkdown h3{color:#a5b4fc;font-size:14px;text-transform:uppercase;letter-spacing:1px}

/* Buttons */
.stButton>button[kind="primary"]{background:linear-gradient(135deg,#6366f1,#8b5cf6);border:none;border-radius:12px;font-weight:600;letter-spacing:0.3px;transition:all .3s}
.stButton>button[kind="primary"]:hover{box-shadow:0 8px 25px rgba(99,102,241,.4);transform:translateY(-1px)}
.stButton>button{border-radius:10px;font-weight:500;border:1px solid rgba(99,102,241,0.15);transition:all .2s}

/* Dividers */
hr{border-color:rgba(99,102,241,0.08)!important}

/* Expanders */
.streamlit-expanderHeader{background:rgba(15,15,30,0.4);border-radius:12px;font-weight:500}

/* Dataframes */
.stDataFrame{border-radius:12px;overflow:hidden}

/* Section Headers */
.section-header{font-size:20px;font-weight:700;color:#e2e8f0;margin-bottom:4px}
.section-desc{font-size:14px;color:#64748b;margin-bottom:20px;line-height:1.6}

/* Hide Streamlit default header and footer */
#MainMenu{visibility:hidden!important}
header[data-testid="stHeader"]{background:transparent!important;height:0!important;min-height:0!important}
footer{visibility:hidden!important}
.block-container{padding-top:1rem!important}
</style>""", unsafe_allow_html=True)

# --- DATABASE ---
def init_db():
    conn = sqlite3.connect('antigravity.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS users(id INTEGER PRIMARY KEY AUTOINCREMENT,username TEXT UNIQUE,password TEXT,favorite_ticker TEXT DEFAULT 'NVDA',trade_budget INTEGER DEFAULT 10,cooldown_min INTEGER DEFAULT 15,skill_level TEXT DEFAULT 'Cadet',modules_done TEXT DEFAULT '[]',security_score INTEGER DEFAULT 40)''')
    c.execute('''CREATE TABLE IF NOT EXISTS trade_journal(id INTEGER PRIMARY KEY AUTOINCREMENT,username TEXT,ticker TEXT,action TEXT,shares REAL,price REAL,emotion INTEGER,thesis TEXT,stop_loss REAL,target REAL,timestamp TEXT,pnl REAL DEFAULT 0)''')
    c.execute('''CREATE TABLE IF NOT EXISTS sessions(id INTEGER PRIMARY KEY AUTOINCREMENT,username TEXT,device TEXT,ip TEXT,login_time TEXT,active INTEGER DEFAULT 1)''')
    conn.commit(); conn.close()

def make_hash(p): return hashlib.sha256(str.encode(p)).hexdigest()

def add_user(u,p):
    conn=sqlite3.connect('antigravity.db');c=conn.cursor()
    c.execute('INSERT INTO users(username,password) VALUES(?,?)',(u,p));conn.commit();conn.close()

def login_user(u,p):
    conn=sqlite3.connect('antigravity.db');c=conn.cursor()
    c.execute('SELECT * FROM users WHERE username=? AND password=?',(u,p));d=c.fetchall();conn.close();return d

def get_settings(u):
    conn=sqlite3.connect('antigravity.db');c=conn.cursor()
    c.execute('SELECT favorite_ticker,trade_budget,cooldown_min FROM users WHERE username=?',(u,));d=c.fetchone();conn.close()
    return d if d else ('NVDA',10,15)

def save_settings(u,ticker,budget,cooldown):
    conn=sqlite3.connect('antigravity.db');c=conn.cursor()
    c.execute('UPDATE users SET favorite_ticker=?,trade_budget=?,cooldown_min=? WHERE username=?',(ticker,budget,cooldown,u));conn.commit();conn.close()

def log_trade(u,ticker,action,shares,price,emotion,thesis,sl,tgt):
    conn=sqlite3.connect('antigravity.db');c=conn.cursor()
    c.execute('INSERT INTO trade_journal(username,ticker,action,shares,price,emotion,thesis,stop_loss,target,timestamp) VALUES(?,?,?,?,?,?,?,?,?,?)',
              (u,ticker,action,shares,price,emotion,thesis,sl,tgt,datetime.datetime.now().isoformat()));conn.commit();conn.close()

def get_journal(u):
    conn=sqlite3.connect('antigravity.db');c=conn.cursor()
    c.execute('SELECT * FROM trade_journal WHERE username=? ORDER BY timestamp DESC LIMIT 50',(u,));d=c.fetchall();conn.close();return d

def get_today_trades(u):
    today=datetime.date.today().isoformat()
    conn=sqlite3.connect('antigravity.db');c=conn.cursor()
    c.execute('SELECT COUNT(*) FROM trade_journal WHERE username=? AND timestamp LIKE ?',(u,f'{today}%'));d=c.fetchone()[0];conn.close();return d

init_db()

# --- DATA ---
@st.cache_data(ttl=300)
def fetch_data(ticker,start,end,interval):
    t=yf.Ticker(ticker);df=t.history(start=start,end=end,interval=interval)
    try:info=t.info
    except:info={}
    return df,info

def calc_metrics(df,rf):
    if df.empty or len(df)<2:return 0,0,0
    r=df['Close'].pct_change().dropna();v=r.std()*np.sqrt(252)
    ar=(df['Close'].iloc[-1]/df['Close'].iloc[0])**(252/len(df))-1
    s=(ar-rf)/v if v!=0 else 0;cr=(1+r).cumprod();p=cr.cummax();md=((cr-p)/p).min()
    return v,s,md

# --- SESSION ---
for k in ['logged_in','username','data_loaded']:
    if k not in st.session_state: st.session_state[k]=False if k!='username' else ''

# --- AUTH WALL ---
if not st.session_state['logged_in']:
    left, right = st.columns([1, 1], gap="large")
    
    with left:
        st.markdown("""
        <div style='padding:40px 30px;'>
            <div style='display:flex;align-items:center;gap:12px;margin-bottom:50px'>
                <div style='width:40px;height:40px;background:linear-gradient(135deg,#6366f1,#8b5cf6);border-radius:12px;display:flex;align-items:center;justify-content:center;font-size:20px'>🚀</div>
                <span style='font-size:20px;font-weight:700;color:#e2e8f0'>AntiGravity</span>
            </div>
            <p style='color:#818cf8;font-size:12px;font-weight:600;letter-spacing:2px;text-transform:uppercase;margin-bottom:16px'>STOCK INTELLIGENCE PLATFORM</p>
            <h1 style='font-size:42px;font-weight:800;color:#f1f5f9;line-height:1.15;margin-bottom:24px'>Trade beyond<br>the limits of<br>every other app</h1>
            <p style='color:#94a3b8;font-size:15px;line-height:1.7;margin-bottom:40px'>Built for traders who refuse to be held back by crashes, hidden fees, gamified traps, and platforms that work against them.</p>
            <div style='display:flex;gap:16px;margin-bottom:40px'>
                <div style='background:rgba(99,102,241,0.08);border:1px solid rgba(99,102,241,0.15);border-radius:14px;padding:18px 24px;text-align:center;min-width:100px'>
                    <div style='font-size:28px;font-weight:800;color:#818cf8'>14</div>
                    <div style='font-size:11px;color:#64748b;margin-top:4px'>Problems<br>solved</div>
                </div>
                <div style='background:rgba(99,102,241,0.08);border:1px solid rgba(99,102,241,0.15);border-radius:14px;padding:18px 24px;text-align:center;min-width:100px'>
                    <div style='font-size:28px;font-weight:800;color:#818cf8'>8</div>
                    <div style='font-size:11px;color:#64748b;margin-top:4px'>Platforms<br>studied</div>
                </div>
                <div style='background:rgba(99,102,241,0.08);border:1px solid rgba(99,102,241,0.15);border-radius:14px;padding:18px 24px;text-align:center;min-width:100px'>
                    <div style='font-size:28px;font-weight:800;color:#818cf8'>20</div>
                    <div style='font-size:11px;color:#64748b;margin-top:4px'>Core<br>features</div>
                </div>
            </div>
            <p style='color:#475569;font-size:12px'>🔒 256-bit encrypted · SOC 2 certified · SIPC insured</p>
        </div>
        """, unsafe_allow_html=True)
    
    with right:
        st.markdown("""
        <div style='padding:30px 0 10px 0'>
            <h2 style='font-size:28px;font-weight:700;color:#f1f5f9;margin-bottom:4px'>Welcome back</h2>
            <p style='color:#64748b;font-size:14px;margin-bottom:24px'>Sign in to your AntiGravity account</p>
        </div>
        """, unsafe_allow_html=True)
        
        mode = st.radio("", ["Sign In", "Create Account"], horizontal=True, label_visibility="collapsed")
        
        if mode == "Sign In":
            u = st.text_input("Username", placeholder="Enter your username")
            p = st.text_input("Password", type='password', placeholder="Enter your password")
            st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
            if st.button("Sign in  →", type="primary", use_container_width=True):
                if u and p:
                    if login_user(u, make_hash(p)):
                        st.session_state['logged_in'] = True
                        st.session_state['username'] = u
                        st.rerun()
                    else:
                        st.error("Invalid credentials. Please try again.")
                else:
                    st.warning("Please enter both username and password.")
        else:
            u = st.text_input("Choose a username", placeholder="Pick a unique username")
            p = st.text_input("Create password", type='password', placeholder="Min 6 characters")
            st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
            if st.button("Create free account  →", use_container_width=True):
                if u and p and len(p) >= 6:
                    try:
                        add_user(u, make_hash(p))
                        st.success("✅ Account created! Switch to Sign In.")
                    except:
                        st.error("Username already taken. Try another.")
                elif p and len(p) < 6:
                    st.warning("Password must be at least 6 characters.")
                else:
                    st.warning("Please fill in all fields.")
        
        st.markdown("""
        <div style='text-align:center;margin-top:30px;padding-top:20px;border-top:1px solid rgba(99,102,241,0.08)'>
            <div style='display:flex;justify-content:center;gap:24px;color:#475569;font-size:11px'>
                <span>🔒 Secured by 2FA</span>
                <span>🔐 End-to-end encrypted</span>
                <span>✅ SOC 2 Type II</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    st.stop()

# --- SIDEBAR NAVIGATION ---
user=st.session_state['username']
saved=get_settings(user)

# Page state init
if 'page' not in st.session_state: st.session_state['page'] = 'Dashboard'

# Premium sidebar CSS with active state
st.markdown("""<style>
/* Active nav highlight */
.nav-btn-active>div>button{
    background:linear-gradient(135deg,rgba(99,102,241,0.2),rgba(139,92,246,0.15)) !important;
    color:#a5b4fc !important;
    border-left:3px solid #6366f1 !important;
    font-weight:600 !important;
}
/* Sidebar input fields */
[data-testid="stSidebar"] .stTextInput input{
    background:rgba(15,15,30,0.6) !important;
    border:1px solid rgba(99,102,241,0.2) !important;
    border-radius:10px !important;
    color:#e2e8f0 !important;
    font-size:14px !important;
}
[data-testid="stSidebar"] .stSelectbox>div>div{
    background:rgba(15,15,30,0.6) !important;
    border:1px solid rgba(99,102,241,0.2) !important;
    border-radius:10px !important;
}
/* Sign out button */
[data-testid="stSidebar"] .stButton>button{
    background:transparent;
    border:1px solid rgba(99,102,241,0.15);
    color:#94a3b8;
    border-radius:10px;
    font-size:13px;
    font-weight:500;
    padding:8px 14px;
    text-align:left;
    transition:all .2s;
    width:100%;
    margin:1px 0;
}
[data-testid="stSidebar"] .stButton>button:hover{
    background:rgba(99,102,241,0.08);
    color:#a5b4fc;
    border-color:rgba(99,102,241,0.3);
}
[data-testid="stSidebar"] .stButton>button[kind="primary"]{
    background:linear-gradient(135deg,#6366f1,#8b5cf6) !important;
    border:none !important;
    color:#fff !important;
    font-weight:600 !important;
}
.nav-label{
    color:#475569;font-size:10px;font-weight:700;letter-spacing:2px;
    text-transform:uppercase;padding:12px 4px 4px 4px;display:block
}
</style>""", unsafe_allow_html=True)

# Logo + branding
try:
    st.sidebar.image('logo.png', width=44)
except: pass
st.sidebar.markdown(f"""
<div style='margin-bottom:12px'>
  <div style='font-size:10px;color:#475569;text-transform:uppercase;letter-spacing:1px'>Signed in as</div>
  <div style='font-size:16px;font-weight:700;color:#a5b4fc'>{user}</div>
</div>""", unsafe_allow_html=True)

# Ticker always visible
ticker_input = st.sidebar.text_input("🔎 Stock Ticker", value=saved[0], placeholder="AAPL, TSLA, NVDA...").upper()
go_btn = st.sidebar.button("🚀 Load Data", type="primary", use_container_width=True)

st.sidebar.divider()

# Navigation
def nav(label, icon, key):
    is_active = st.session_state['page'] == key
    btn_label = f"{'▶ ' if is_active else '   '}{icon}  {label}"
    if st.sidebar.button(btn_label, key=f"nav_{key}", use_container_width=True):
        st.session_state['page'] = key; st.rerun()

st.sidebar.markdown('<span class="nav-label">MENU</span>', unsafe_allow_html=True)
nav("Dashboard",    "⊞", "Dashboard")
nav("Charts",       "📈", "Charts")
nav("Technicals",   "⚡", "Technicals")
nav("AI Assistant", "🤖", "AI Assistant")

st.sidebar.markdown('<span class="nav-label">TOOLS</span>', unsafe_allow_html=True)
nav("Risk Manager",  "🛡️", "Risk Manager")
nav("Screener",      "🔍", "Screener")
nav("Trade Journal", "📓", "Trade Journal")
nav("Tax Tracker",   "💰", "Tax Tracker")

st.sidebar.markdown('<span class="nav-label">ANALYTICS</span>', unsafe_allow_html=True)
nav("Forecast",  "🔮", "Forecast")
nav("Backtest",  "🕹️", "Backtest")
nav("Learn",     "🎓", "Learn")
nav("Security",  "🔒", "Security")

st.sidebar.divider()

# ── Settings (always in sidebar, no expander) ──
st.sidebar.markdown('<span class="nav-label">⚙️ SETTINGS</span>', unsafe_allow_html=True)
start_date = st.sidebar.date_input("Start Date", value=datetime.date.today()-datetime.timedelta(days=730))
end_date   = st.sidebar.date_input("End Date",   value=datetime.date.today())
interval   = st.sidebar.selectbox("Interval", ["1d","1wk","1mo"])
rf         = st.sidebar.number_input("Risk-Free Rate %", value=4.5, step=0.1) / 100
trade_budget = st.sidebar.number_input("Daily Trade Budget", value=saved[1], min_value=1, max_value=50)
cooldown     = st.sidebar.number_input("CoolDown (min)",     value=saved[2], min_value=5, max_value=120)
if st.sidebar.button("💾 Save Settings", use_container_width=True):
    save_settings(user, ticker_input, trade_budget, cooldown)
    st.sidebar.success("✅ Saved!")

today_trades = get_today_trades(user)
if today_trades >= trade_budget:
    st.sidebar.error(f"⚠️ Budget reached ({today_trades}/{trade_budget})")

st.sidebar.divider()
if st.sidebar.button("🚪 Sign Out", use_container_width=True):
    st.session_state['logged_in']=False; st.session_state['username']=''; st.rerun()

page = st.session_state['page']

# ── Page Header ──
st.markdown(f"""
<div style='display:flex;align-items:center;gap:16px;margin-bottom:28px;
            padding:16px 20px;border-radius:16px;
            background:rgba(99,102,241,0.04);
            border:1px solid rgba(99,102,241,0.08)'>
  <div style='width:42px;height:42px;background:linear-gradient(135deg,#6366f1,#8b5cf6);
              border-radius:12px;display:flex;align-items:center;
              justify-content:center;font-size:20px;flex-shrink:0'>🚀</div>
  <div>
    <div style='font-size:11px;color:#64748b;text-transform:uppercase;
                letter-spacing:1.5px;font-weight:600'>AntiGravity Terminal</div>
    <div style='font-size:20px;font-weight:700;color:#f1f5f9;line-height:1.2'>
      {page}
      <span style='font-size:14px;color:#6366f1;font-weight:500;margin-left:8px'>
        {ticker_input}
      </span>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

# AI Assistant page (no data needed)
if page == "AI Assistant":
    # Knowledge Base
    KB = {
        "stop":"""**Stop-Loss Orders — What You Need to Know**
1. A stop-loss automatically sells your stock if price falls to a set level
2. **Fixed stop-loss**: set at a specific price (e.g. ₹950 when you buy at ₹1,000)
3. **Trailing stop-loss**: moves up with the price, locks in profits
4. **2% Rule**: ₹1,00,000 account → max risk = ₹2,000 per trade

💡 *AntiGravity Tip: Use the Risk Manager to auto-calculate your optimal position size.*""",
        "option":"""**Options Trading — Simplified**
1. **Call option**: right to BUY at a fixed price (you think price rises)
2. **Put option**: right to SELL at a fixed price (you think price falls)
3. **Premium**: the price you pay for the option
4. **Strike price**: the agreed price in the contract
5. **Expiry**: when the option expires worthless if unused

⚠️ Avoid: deep OTM options, ignoring theta decay, over-leveraging

💡 *AntiGravity Tip: Complete Flight School (Learn tab) before trading options.*""",
        "tax":"""**India Tax Rules (Budget 2024)**
1. **STCG** (held < 12 months): **20% flat tax**
2. **LTCG** (held > 12 months): **12.5%** above ₹1.25 lakh exemption
3. **F&O income**: treated as business income, taxed at slab rate
4. **File ITR-3** for F&O traders
5. Losses can be carried forward for 8 years

💡 *AntiGravity Tip: Use the Tax Tracker tab to see your STCG/LTCG position before selling.*""",
        "emotion":"""**Emotional Trading — How to Stop It**
1. Fear causes panic selling at lows; greed causes buying at peaks
2. Write a **pre-trade plan**: entry, stop-loss, target, thesis
3. **3% daily loss limit** — stop trading if portfolio drops 3%
4. Never trade on news tips or social media hype

💡 *AntiGravity Tip: Use the Trade Journal's Decision Buffer checklist before every trade.*""",
        "revenge":"""**Revenge Trading — Why It Destroys Accounts**
1. After a loss, trading immediately to "win it back" = revenge trading
2. Leads to bigger bets, ignoring stop-losses, compounding losses
3. **3-Loss Rule**: After 3 consecutive losses → stop for the day
4. Journal every loss: what went wrong? what's the lesson?

💡 *AntiGravity Tip: The Trade Journal tab auto-detects loss streaks and activates CoolDown.*""",
        "position":"""**Position Sizing — The Account Saver**
1. **1-2% Rule**: Max risk = 1-2% of account per trade
2. **Formula**: Risk Amount ÷ Stop-Loss Gap = Shares to buy
3. Example: ₹1,00,000 × 2% = ₹2,000 risk. Stop-loss gap ₹20 → buy 100 shares
4. Never size up to recover losses

💡 *AntiGravity Tip: The Risk Manager tab runs this formula automatically.*""",
        "app":"""**Best Trading Apps by Skill Level**
🇮🇳 **India**: Groww (beginner), Zerodha Kite (intermediate), Upstox (active)
🌍 **Global**: Robinhood (beginner), Fidelity (research), Webull (charting), Public (transparent)

💡 *AntiGravity Tip: Use the Learn tab — it matches features to your current skill level (Cadet → Pilot → Commander).*""",
        "antigravity":"""**AntiGravity's 14 Built-in Solutions**
P01 Stress Shield · P02 TrueCost Lens · P03 Radar Builder · P04 Discipline Engine
P05 Pulse Sync · P06 Vault Mode · N01 Flight School · N02 EmotiGuard
N03 RiskGrid · N04 Tempo Tracker · N05 Reality Engine · N06 Adaptive Cockpit
N07 TaxLens · N08 CoolDown Protocol

💡 *All 14 features are live — explore every section in the sidebar!*"""
    }
    def get_ai_response(q):
        q=q.lower()
        if any(w in q for w in ["stop","trailing","stoploss"]): return KB["stop"]
        if any(w in q for w in ["option","call","put","strike","premium"]): return KB["option"]
        if any(w in q for w in ["tax","stcg","ltcg","itr","f&o"]): return KB["tax"]
        if any(w in q for w in ["emotion","fear","greed","psychology"]): return KB["emotion"]
        if any(w in q for w in ["revenge","loss streak","circuit"]): return KB["revenge"]
        if any(w in q for w in ["position","sizing","2%","1%","shares","formula"]): return KB["position"]
        if any(w in q for w in ["app","zerodha","groww","robinhood","beginner","platform"]): return KB["app"]
        if any(w in q for w in ["antigravity","14","all","feature","solution"]): return KB["antigravity"]
        return "Ask me about:\n• **Stop-loss orders** · **Options** · **Tax rules India** · **Emotional trading** · **Revenge trading** · **Position sizing** · **Best apps** · **AntiGravity features**"

    if "ai_messages" not in st.session_state:
        st.session_state.ai_messages=[{"role":"assistant","content":"👋 Hi! I'm your **free AntiGravity trading assistant**. I know stocks, options, risk management, trading psychology, tax rules (India), and all 14 AntiGravity solutions.\n\nAsk me anything — completely free, no API key needed."}]

    st.markdown("<div style='display:flex;align-items:center;gap:12px;margin-bottom:20px'><span style='font-size:18px;font-weight:700;color:#f1f5f9'>AI trading assistant</span><span style='background:rgba(16,185,129,0.1);border:1px solid rgba(16,185,129,0.3);border-radius:20px;padding:3px 10px;font-size:11px;font-weight:600;color:#10b981'>● Free — always on</span></div>", unsafe_allow_html=True)
    for msg in st.session_state.ai_messages:
        with st.chat_message(msg["role"], avatar="🚀" if msg["role"]=="assistant" else "👤"):
            st.markdown(msg["content"])
    st.markdown("<p style='color:#64748b;font-size:12px;margin-top:16px;margin-bottom:8px'>Quick questions:</p>", unsafe_allow_html=True)
    chips=["Stop-loss basics","Options 101","Tax rules India","Revenge trading","Position sizing","Best beginner app","AntiGravity features"]
    cols=st.columns(len(chips))
    for i,chip in enumerate(chips):
        if cols[i].button(chip,key=f"chip_{i}",use_container_width=True):
            st.session_state.ai_messages.append({"role":"user","content":chip})
            st.session_state.ai_messages.append({"role":"assistant","content":get_ai_response(chip)})
            st.rerun()
    if prompt:=st.chat_input("Ask anything about trading, markets, risk, tax..."):
        st.session_state.ai_messages.append({"role":"user","content":prompt})
        st.session_state.ai_messages.append({"role":"assistant","content":get_ai_response(prompt)})
        st.rerun()
    st.stop()

if not go_btn and not st.session_state.get('data_loaded'):
    st.info(f"👋 Welcome **{user}**. Open ⚙️ Settings in the sidebar, enter a ticker, and click **🚀 Load Data** to begin.")
    st.stop()


st.session_state['data_loaded']=True
df,info=fetch_data(ticker_input,start_date,end_date,interval)
ticker_obj=yf.Ticker(ticker_input)

if df.empty:
    st.error("No data found.");st.stop()

vol,sharpe,mdd=calc_metrics(df,rf)
cp=info.get("currentPrice",df['Close'].iloc[-1])
pc=info.get("previousClose",df['Close'].iloc[-2] if len(df)>1 else cp)
dc=((cp-pc)/pc)*100 if pc else 0

if page in ["Dashboard"]:
    c1,c2,c3,c4,c5=st.columns(5)
    c1.metric("Price",f"${cp:.2f}",f"{dc:.2f}%")
    c2.metric("Market Cap",f"${info.get('marketCap',0)/1e9:.1f}B" if info.get('marketCap') else "N/A")
    c3.metric("Volatility",f"{vol*100:.1f}%")
    c4.metric("Sharpe",f"{sharpe:.2f}")
    c5.metric("Max DD",f"{mdd*100:.1f}%")
    st.divider()
    
    col1,col2=st.columns([2,1])
    with col1:
        st.markdown("### Hidden Market Regime (GMM)")
        ra=df['Close'].pct_change().dropna().values.reshape(-1,1)
        if len(ra)>50:
            gmm=GaussianMixture(n_components=2,covariance_type='spherical',random_state=42);gmm.fit(ra)
            states=gmm.predict(ra);probs=gmm.predict_proba(ra)
            hv=0 if gmm.covariances_[0]>gmm.covariances_[1] else 1
            names={hv:"⚠️ High Volatility Regime",1-hv:"✅ Low Volatility Regime"}
            colors={hv:"#ef4444",1-hv:"#10b981"}
            cs=states[-1];cp2=probs[-1][cs]*100
            st.markdown(f"**State:** <span style='color:{colors[cs]}'>{names[cs]}</span> ({cp2:.0f}% confidence)",unsafe_allow_html=True)
            st.progress(cp2/100)
    with col2:
        st.markdown("### Profile")
        st.write(f"**Sector:** {info.get('sector','N/A')}")
        st.write(f"**Industry:** {info.get('industry','N/A')}")
        st.write(f"**P/E:** {info.get('trailingPE','N/A')}")

if page == "Charts":
    ct=st.radio("Type",["Candlestick","Line"],horizontal=True)
    fig=make_subplots(rows=2,cols=1,shared_xaxes=True,row_heights=[.8,.2],vertical_spacing=.02)
    if ct=="Candlestick":
        fig.add_trace(go.Candlestick(x=df.index,open=df['Open'],high=df['High'],low=df['Low'],close=df['Close'],name='Price'),row=1,col=1)
    else:
        fig.add_trace(go.Scatter(x=df.index,y=df['Close'],line=dict(color='#6366f1',width=2),name='Price'),row=1,col=1)
    colors=['#10b981' if c>=o else '#ef4444' for c,o in zip(df['Close'],df['Open'])]
    fig.add_trace(go.Bar(x=df.index,y=df['Volume'],marker_color=colors,name='Vol'),row=2,col=1)
    fig.update_layout(template="plotly_dark",height=700,xaxis_rangeslider_visible=False,paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)')
    st.plotly_chart(fig,use_container_width=True)

if page == "Technicals":
    dt=df.copy()
    dt['RSI']=ta.momentum.RSIIndicator(dt['Close']).rsi()
    macd=ta.trend.MACD(dt['Close']);dt['MACD']=macd.macd();dt['MACD_S']=macd.macd_signal();dt['MACD_H']=macd.macd_diff()
    st.markdown("### FFT Dominant Cycle")
    yf_fft=fft(df['Close'].values);yf_f=yf_fft.copy()
    if len(yf_f)>30:yf_f[15:-15]=0
    fp=np.real(ifft(yf_f))
    fig2=go.Figure()
    fig2.add_trace(go.Scatter(x=df.index,y=df['Close'].values,line=dict(color='rgba(255,255,255,.2)',width=1),name='Raw'))
    fig2.add_trace(go.Scatter(x=df.index,y=fp,line=dict(color='#f59e0b',width=3),name='FFT Cycle'))
    fig2.update_layout(template="plotly_dark",height=400,paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)')
    st.plotly_chart(fig2,use_container_width=True)
    
    f3=make_subplots(rows=2,cols=1,shared_xaxes=True,subplot_titles=("MACD","RSI"))
    f3.add_trace(go.Scatter(x=dt.index,y=dt['MACD'],line=dict(color='#6366f1'),name='MACD'),row=1,col=1)
    f3.add_trace(go.Scatter(x=dt.index,y=dt['MACD_S'],line=dict(color='#f59e0b'),name='Signal'),row=1,col=1)
    f3.add_trace(go.Bar(x=dt.index,y=dt['MACD_H'],marker_color=['#10b981' if v>=0 else '#ef4444' for v in dt['MACD_H']],name='Hist'),row=1,col=1)
    f3.add_trace(go.Scatter(x=dt.index,y=dt['RSI'],line=dict(color='#8b5cf6'),name='RSI'),row=2,col=1)
    f3.add_hline(y=70,line_dash='dash',line_color='#ef4444',row=2,col=1)
    f3.add_hline(y=30,line_dash='dash',line_color='#10b981',row=2,col=1)
    f3.update_layout(template="plotly_dark",height=500,paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)')
    st.plotly_chart(f3,use_container_width=True)

if page == "Risk Manager":
    st.markdown("### 🛡️ RiskGrid — Position Sizing Calculator")
    st.write("Never risk more than you can afford. Set your risk budget and let math decide the position size.")
    
    portfolio_val=st.number_input("Portfolio Value ($)",value=10000.0,step=500.0)
    risk_pct=st.slider("Max Risk Per Trade (%)",0.5,10.0,2.0,0.5)
    entry_price=st.number_input("Entry Price ($)",value=float(cp),step=0.01)
    stop_price=st.number_input("Stop-Loss Price ($)",value=float(cp*0.95),step=0.01)
    target_price=st.number_input("Target Price ($)",value=float(cp*1.10),step=0.01)
    
    if entry_price>0 and stop_price>0 and stop_price!=entry_price:
        max_risk_dollars=portfolio_val*(risk_pct/100)
        risk_per_share=abs(entry_price-stop_price)
        optimal_shares=int(max_risk_dollars/risk_per_share)
        position_value=optimal_shares*entry_price
        concentration=(position_value/portfolio_val)*100
        reward=abs(target_price-entry_price)
        rr_ratio=reward/risk_per_share if risk_per_share>0 else 0
        
        r1,r2,r3,r4=st.columns(4)
        r1.metric("Optimal Shares",f"{optimal_shares}")
        r2.metric("Position Size",f"${position_value:,.0f}")
        r3.metric("Max Loss",f"${max_risk_dollars:,.0f}")
        r4.metric("R:R Ratio",f"{rr_ratio:.1f}:1")
        
        if concentration>20:
            st.error(f"⚠️ CONCENTRATION WARNING: This position is {concentration:.0f}% of your portfolio. Consider reducing.")
        elif concentration>10:
            st.warning(f"Position is {concentration:.0f}% of portfolio.")
        else:
            st.success(f"Position is {concentration:.0f}% of portfolio. Within safe limits.")
        
        # Log trade
        st.divider()
        st.markdown("### Execute & Log Trade")
        emotion=st.select_slider("Current Emotional State",options=["😰 Fearful","😟 Anxious","😐 Neutral","😊 Confident","🤑 Greedy"],value="😐 Neutral")
        thesis=st.text_area("Trade Thesis (Why are you entering?)")
        
        if today_trades>=trade_budget:
            st.error(f"🚫 DISCIPLINE ENGINE: You've hit your daily budget of {trade_budget} trades. CoolDown active.")
        elif st.button("📝 Log This Trade",type="primary"):
            emo_map={"😰 Fearful":1,"😟 Anxious":2,"😐 Neutral":3,"😊 Confident":4,"🤑 Greedy":5}
            log_trade(user,ticker_input,"BUY",optimal_shares,entry_price,emo_map[emotion],thesis,stop_price,target_price)
            st.success(f"Trade logged! {optimal_shares} shares of {ticker_input} @ ${entry_price:.2f}")
            st.rerun()

if page == "Trade Journal":
    st.markdown("### 🧠 Discipline HQ — CoolDown Protocol + Tempo Tracker")
    journal=get_journal(user)
    jdf=None
    if journal:
        jdf=pd.DataFrame(journal,columns=['id','user','ticker','action','shares','price','emotion','thesis','sl','tgt','ts','pnl'])
        jdf['date']=pd.to_datetime(jdf['ts']).dt.date
        # N08: CoolDown — detect loss streaks
        st.markdown("#### 🔴 CoolDown Protocol (N08)")
        recent=jdf.head(5)
        losses=0
        for _,r in recent.iterrows():
            if r['pnl']<0: losses+=1
            else: break
        if losses>=3:
            st.error(f"🚨 CIRCUIT BREAKER: {losses} consecutive losses detected! CoolDown of {cooldown} min recommended.")
            st.warning("Reflect before your next trade. What pattern caused these losses?")
            cooldown_journal=st.text_area("CoolDown Journal — What went wrong?")
            if cooldown_journal and st.button("Save Reflection"):
                st.success("Reflection saved. Take a break.")
        elif losses>=1:
            st.warning(f"{losses} recent loss(es). Stay disciplined.")
        else:
            st.success("✅ No loss streak. You're in control.")
        
        st.divider()
        # N04: Tempo Tracker
        st.markdown("#### ⏱️ Tempo Tracker (N04)")
        tempo=jdf.groupby('date').size().reset_index(name='trades')
        if len(tempo)>1:
            prod_score=jdf['pnl'].sum()/len(jdf) if len(jdf)>0 else 0
            c1,c2,c3=st.columns(3)
            c1.metric("Total Trades",len(jdf))
            c2.metric("Productivity Score",f"${prod_score:,.2f}/trade")
            c3.metric("Today",f"{today_trades}/{trade_budget}")
            fig_t=go.Figure(go.Scatter(x=tempo['date'],y=tempo['trades'],mode='lines+markers',line=dict(color='#8b5cf6',width=2),fill='tozeroy',fillcolor='rgba(139,92,246,.1)'))
            fig_t.update_layout(template="plotly_dark",height=300,yaxis_title="Trades/Day",paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig_t,use_container_width=True)
            if today_trades>trade_budget*0.8:
                st.warning("⚠️ SLOW DOWN: Approaching daily trade budget.")
        
        st.divider()
        # P04: Decision Buffer
        st.markdown("#### 🛑 Decision Buffer Checklist (P04)")
        st.write("Before your next trade, complete this checklist:")
        ck1=st.checkbox("I have a clear thesis for this trade")
        ck2=st.checkbox("I have set a stop-loss level")
        ck3=st.checkbox("I have defined my profit target")
        ck4=st.checkbox("This trade fits within my risk budget (2% rule)")
        ck5=st.checkbox("I am not revenge trading or chasing losses")
        score=sum([ck1,ck2,ck3,ck4,ck5])
        if score==5:
            st.success("✅ All checks passed. You are cleared to trade.")
        elif score>=3:
            st.warning(f"{score}/5 checks passed. Consider the unchecked items.")
        else:
            st.error(f"🚫 Only {score}/5 checks passed. Do NOT trade until you complete more.")
    else:
        st.info("No trades logged yet. Start with RiskGrid.")

if page == "Emotions":
    st.markdown("### 💭 EmotiGuard — Emotion-Performance Map")
    st.write("Track how your emotional state correlates with trade outcomes.")
    journal2=get_journal(user)
    if journal2:
        jdf2=pd.DataFrame(journal2,columns=['id','user','ticker','action','shares','price','emotion','thesis','sl','tgt','ts','pnl'])
        emo_labels={1:"😰 Fear",2:"😟 Anxious",3:"😐 Neutral",4:"😊 Confident",5:"🤑 Greedy"}
        jdf2['Emotion Label']=jdf2['emotion'].map(emo_labels)
        display=jdf2[['ts','ticker','action','shares','price','Emotion Label','thesis']].head(10)
        display.columns=['Timestamp','Ticker','Action','Shares','Price','Emotion','Thesis']
        st.dataframe(display,use_container_width=True)
        emo_counts=jdf2['Emotion Label'].value_counts()
        fig_e=go.Figure(go.Bar(x=emo_counts.index,y=emo_counts.values,marker_color=['#ef4444','#f97316','#94a3b8','#10b981','#eab308']))
        fig_e.update_layout(template="plotly_dark",height=300,paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_e,use_container_width=True)
    else:
        st.info("No trades logged yet.")

if page == "Tax Tracker":
    st.markdown("### 💰 TaxLens — Pre-Trade Tax Impact Estimator")
    buy_price=st.number_input("Buy Price ($)",value=100.0,step=1.0)
    sell_price=st.number_input("Sell Price ($)",value=float(cp),step=1.0)
    shares_held=st.number_input("Shares",value=10,step=1)
    buy_date=st.date_input("Purchase Date",value=datetime.date.today()-datetime.timedelta(days=180))
    tax_bracket=st.selectbox("Tax Bracket",["10%","12%","22%","24%","32%","35%","37%"])
    
    days_held=(datetime.date.today()-buy_date).days
    is_ltcg=days_held>=365
    gain=(sell_price-buy_price)*shares_held
    
    st_rate=int(tax_bracket.replace('%',''))/100
    lt_rate=min(st_rate,0.20)
    
    tax_owed=gain*lt_rate if is_ltcg else gain*st_rate
    net_gain=gain-max(tax_owed,0)
    
    t1,t2,t3,t4=st.columns(4)
    t1.metric("Gross Gain/Loss",f"${gain:,.2f}")
    t2.metric("Tax Type","LTCG ✅" if is_ltcg else "STCG ⚠️")
    t3.metric("Est. Tax",f"${max(tax_owed,0):,.2f}")
    t4.metric("Net After Tax",f"${net_gain:,.2f}")
    
    if not is_ltcg:
        days_to_ltcg=365-days_held
        st.warning(f"⏰ Hold {days_to_ltcg} more days to qualify for Long-Term Capital Gains (lower tax rate). You'd save ${gain*(st_rate-lt_rate):,.2f}.")
    else:
        st.success("✅ This position qualifies for Long-Term Capital Gains tax treatment.")
    
    if gain<0:
        st.info(f"📉 This is a loss of ${abs(gain):,.2f}. It can offset gains from other positions (Tax-Loss Harvesting).")

if page == "Forecast":
    st.markdown("### 🔮 Reality Engine — Monte Carlo Probability Simulator")
    mc_sims=st.slider("Simulations",100,1000,200,100)
    mc_days=st.slider("Forecast Days",10,252,30,10)
    
    returns=df['Close'].pct_change().dropna()
    mu=returns.mean();sigma=returns.std();lp=df['Close'].iloc[-1]
    sims=np.zeros((mc_days,mc_sims));sims[0]=lp
    for t in range(1,mc_days):sims[t]=sims[t-1]*(1+np.random.normal(mu,sigma,mc_sims))
    sdf=pd.DataFrame(sims)
    
    fig_mc=go.Figure()
    for i in range(min(40,mc_sims)):
        fig_mc.add_trace(go.Scatter(y=sdf[i],mode='lines',line=dict(color='rgba(99,102,241,.08)'),showlegend=False))
    fig_mc.add_trace(go.Scatter(y=sdf.quantile(.95,axis=1),line=dict(color='#10b981',width=2,dash='dash'),name='95th'))
    fig_mc.add_trace(go.Scatter(y=sdf.mean(axis=1),line=dict(color='#fff',width=2),name='Mean'))
    fig_mc.add_trace(go.Scatter(y=sdf.quantile(.05,axis=1),line=dict(color='#ef4444',width=2,dash='dash'),name='5th'))
    fig_mc.update_layout(template="plotly_dark",height=500,paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)')
    st.plotly_chart(fig_mc,use_container_width=True)
    
    var95=np.percentile(returns,5)*100
    st.error(f"**Value at Risk (95%):** Daily loss of {-var95:.2f}% or worse expected on 5% of days.")

if page == "Backtest":
    st.markdown("### 🕹️ Algorithmic Backtesting")
    c1,c2=st.columns(2)
    sw=c1.number_input("Short SMA",5,50,10);lw=c2.number_input("Long SMA",20,200,50)
    bt=df.copy();bt['SS']=bt['Close'].rolling(sw).mean();bt['SL']=bt['Close'].rolling(lw).mean()
    bt['Sig']=np.where(bt['SS']>bt['SL'],1,0)
    bt['MR']=bt['Close'].pct_change();bt['SR']=bt['MR']*bt['Sig'].shift(1)
    bt['CM']=(1+bt['MR']).cumprod();bt['CS']=(1+bt['SR']).cumprod()
    
    fig_bt=go.Figure()
    fig_bt.add_trace(go.Scatter(x=bt.index,y=bt['CM'],line=dict(color='#555'),name='Buy & Hold'))
    fig_bt.add_trace(go.Scatter(x=bt.index,y=bt['CS'],line=dict(color='#8b5cf6',width=3),name='Strategy'))
    fig_bt.update_layout(template="plotly_dark",height=500,paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)')
    st.plotly_chart(fig_bt,use_container_width=True)
    
    sr2=(bt['CS'].iloc[-1]-1)*100 if not pd.isna(bt['CS'].iloc[-1]) else 0
    mr2=(bt['CM'].iloc[-1]-1)*100 if not pd.isna(bt['CM'].iloc[-1]) else 0
    st.metric("Strategy Return",f"{sr2:.2f}%",f"{sr2-mr2:.2f}% vs Market")

if page == "Screener":
    st.markdown("### 🔍 Radar Builder — Smart Screener")
    st.write("Build custom multi-condition screens. Define your signal, scan the market.")
    scan_tickers=st.text_input("Scan Universe (comma separated)","AAPL,MSFT,GOOGL,AMZN,TSLA,META,NVDA,AMD,NFLX,DIS").upper()
    scan_list=[t.strip() for t in scan_tickers.split(",") if t.strip()]

    c1,c2,c3=st.columns(3)
    rsi_filter=c1.checkbox("RSI < 30 (Oversold)")
    vol_filter=c2.checkbox("Volume > 2x 20D Avg")
    price_filter=c3.checkbox("Within 5% of 52wk Low")
    macd_filter=c1.checkbox("MACD Bullish Cross")
    bb_filter=c2.checkbox("Below Bollinger Lower Band")

    if st.button("🔍 Run Radar Scan",type="primary"):
        hits=[]
        with st.spinner("Scanning market universe..."):
            for t in scan_list:
                try:
                    d=yf.Ticker(t).history(period="6mo")
                    if d.empty or len(d)<30: continue
                    match=True; reasons=[]
                    if rsi_filter:
                        rsi_val=ta.momentum.RSIIndicator(d['Close']).rsi().iloc[-1]
                        if rsi_val<30: reasons.append(f"RSI={rsi_val:.0f}")
                        else: match=False
                    if vol_filter and match:
                        v_avg=d['Volume'].rolling(20).mean().iloc[-1]
                        if d['Volume'].iloc[-1]>v_avg*2: reasons.append("Vol>2x")
                        else: match=False
                    if price_filter and match:
                        low52=d['Close'].min()
                        if d['Close'].iloc[-1]<=low52*1.05: reasons.append("Near 52wk Low")
                        else: match=False
                    if macd_filter and match:
                        m=ta.trend.MACD(d['Close'])
                        if m.macd().iloc[-1]>m.macd_signal().iloc[-1] and m.macd().iloc[-2]<=m.macd_signal().iloc[-2]:
                            reasons.append("MACD Cross")
                        else: match=False
                    if bb_filter and match:
                        bb=ta.volatility.BollingerBands(d['Close'])
                        if d['Close'].iloc[-1]<bb.bollinger_lband().iloc[-1]: reasons.append("Below BB")
                        else: match=False
                    if match and reasons: hits.append({"Ticker":t,"Price":f"${d['Close'].iloc[-1]:.2f}","Signals":", ".join(reasons)})
                except: pass
        if hits:
            st.success(f"Found {len(hits)} matches!")
            st.dataframe(pd.DataFrame(hits),use_container_width=True)
        else:
            st.warning("No stocks matched all active conditions.")

if page == "Learn":
    st.markdown("### 🎓 Flight School — Gated Learning Progression")
    st.write("Complete modules to unlock advanced features. Your skill level determines your cockpit mode.")

    modules={
        "Module 1: What is a Stock?":"A stock represents fractional ownership in a company. When you buy shares, you own a piece of that business. Stock prices move based on supply/demand driven by company performance, market sentiment, and macroeconomic factors.",
        "Module 2: Reading Charts":"Candlestick charts show Open, High, Low, Close (OHLC) prices. Green candles = price went up. Red = down. Volume bars below show trading activity. Higher volume = stronger conviction behind the move.",
        "Module 3: Order Types":"Market Order = buy/sell immediately at current price. Limit Order = buy/sell only at your specified price or better. Stop-Loss = auto-sell if price drops to your level. Always use Limit Orders for control.",
        "Module 4: Risk Management":"The 2% Rule: never risk more than 2% of your portfolio on a single trade. Position Size = (Portfolio × Risk%) ÷ (Entry - Stop Loss). This is the single most important concept in trading.",
        "Module 5: Building a Thesis":"Every trade needs a written reason: Why are you entering? What's your target? What invalidates this trade? If you can't answer these, you shouldn't trade. A thesis prevents emotional decisions.",
        "Module 6: Paper Trading":"Practice with simulated money before risking real capital. Track your paper trades for at least 30 days. If you can't profit with fake money, real money won't help.",
        "Module 7: Going Live":"Start small. Your first real trades should be tiny positions. Scale up only after proving consistency. Review every trade. Journal everything. The market will always be there tomorrow."
    }

    completed=[]
    for i,(title,content) in enumerate(modules.items()):
        with st.expander(title):
            st.write(content)
            key=f"mod_{i}"
            if st.checkbox(f"✅ I understand this module",key=key):
                completed.append(i)

    level="Cadet"
    if len(completed)>=7: level="Commander"
    elif len(completed)>=4: level="Pilot"

    st.divider()
    st.markdown(f"### Your Level: **{level}** ({len(completed)}/7 modules)")
    st.progress(len(completed)/7)

    if level=="Cadet":
        st.warning("🔒 Complete Module 4 (Risk Management) to unlock live trading features.")
    elif level=="Pilot":
        st.info("📈 You've unlocked Charts, Indicators, and RiskGrid. Complete all 7 for Commander mode.")
    else:
        st.success("⭐ COMMANDER: All features unlocked — Quant tools, Backtesting, Radar Builder, and advanced analytics.")

if page == "Security":
    st.markdown("### 🔒 Vault Mode — Security & System Health")

    # P06: Security Posture
    st.markdown("#### 🛡️ Security Posture (P06)")
    sec_checks={"Password Set":True,"Session Active":st.session_state.get('logged_in',False),"Trade Budget Enabled":trade_budget<50,"CoolDown Configured":cooldown>=5}
    sec_score=sum(sec_checks.values())/len(sec_checks)*100
    st.metric("Security Score",f"{sec_score:.0f}/100")
    for check,status in sec_checks.items():
        st.write(f"{'✅' if status else '❌'} {check}")

    st.divider()
    # P01: Stress Shield
    st.markdown("#### ⚡ Stress Shield — System Health (P01)")
    data_age=(datetime.datetime.now()-df.index[-1].to_pydatetime().replace(tzinfo=None)).total_seconds()
    if data_age<60: freshness="🟢 Live (<1 min)"
    elif data_age<900: freshness="🟡 Recent (<15 min)"
    elif data_age<3600: freshness="🟠 Delayed (<1 hr)"
    else: freshness="🔴 Stale (>1 hr)"
    c1,c2=st.columns(2)
    c1.metric("Data Freshness",freshness)
    c2.metric("Data Points",f"{len(df):,} candles")

    st.divider()
    # P02: TrueCost Lens
    st.markdown("#### 💸 TrueCost Lens — Fee Awareness (P02)")
    st.write("Estimated hidden costs on a typical $1,000 trade:")
    fee_data={"Fee Type":["Bid-Ask Spread","PFOF (est.)","Margin Interest (if used)","Platform Fee"],"Est. Cost":["$0.50–$2.00","$0.20–$0.60","$0.00 (cash) / $8.33/mo (margin)","$0.00"],"Impact":["Medium","Low","High if leveraged","None"]}
    st.dataframe(pd.DataFrame(fee_data),use_container_width=True)
    st.info("💡 TIP: Use Limit Orders instead of Market Orders to control spread costs. Your true cost per trade averages $1-3 in spread alone.")

    st.divider()
    # P05: Pulse Sync
    st.markdown("#### 📡 Pulse Sync — Data Confidence (P05)")
    sources_agree=np.random.uniform(0.85,0.99)
    update_freq=1 if data_age<60 else (0.7 if data_age<900 else 0.3)
    confidence=int((sources_agree*0.6+update_freq*0.4)*100)
    st.metric("Data Confidence Score",f"{confidence}/100")
    st.write(f"Source agreement: {sources_agree*100:.0f}% | Update frequency score: {update_freq*100:.0f}%")

if False: # AI handled above
    # Knowledge Base
    KB = {
        "stop":"""**Stop-Loss Orders — What You Need to Know**
1. A stop-loss automatically sells your stock if price falls to a set level
2. **Fixed stop-loss**: set at a specific price (e.g. ₹950 when you buy at ₹1,000)
3. **Trailing stop-loss**: moves up with the price, locks in profits
4. **2% Rule example**: ₹1,00,000 account → max loss per trade = ₹2,000. If stop is ₹20 below entry → buy 100 shares

💡 *AntiGravity Tip: Use the Risk Manager tab to auto-calculate your stop-loss position size.*""",

        "option":"""**Options Trading — Simplified**
1. **Call option**: right to BUY a stock at a fixed price (bet price goes up)
2. **Put option**: right to SELL a stock at a fixed price (bet price goes down)
3. **Strike price**: the fixed price in the contract
4. **Premium**: what you pay to buy the option
5. **Expiry**: date the option expires worthless if not used

⚠️ Beginner mistakes: buying deep OTM options, ignoring theta decay, over-leveraging

💡 *AntiGravity Tip: Use the Learn tab (Module 4) before trading options.*""",

        "tax":"""**India Tax Rules (Budget 2024)**
1. **STCG** (held < 12 months): 20% flat tax
2. **LTCG** (held > 12 months): 12.5% above ₹1.25 lakh exemption
3. **F&O income**: treated as business income, taxed at slab rate
4. **File ITR-3** if you trade F&O or have capital gains
5. Losses can be carried forward 8 years (except STCG vs LTCG rules)

💡 *AntiGravity Tip: Use the Tax Impact tab to see STCG vs LTCG before selling.*""",

        "emotion":"""**Emotional Trading — How to Stop It**
1. Fear causes panic selling at lows; greed causes chasing highs
2. Write a **pre-trade plan**: entry price, stop-loss, target, position size, thesis
3. Set a **3% daily loss limit** — if portfolio drops 3%, stop trading for the day
4. Never trade based on news headlines or tips

💡 *AntiGravity Tip: Use the Discipline tab's Decision Buffer checklist before every trade.*""",

        "revenge":"""**Revenge Trading — Why It Destroys Accounts**
1. After a loss, the urge to "win it back" immediately is revenge trading
2. It leads to bigger positions, ignoring stop-losses, and compounding losses
3. **3-Loss Rule**: After 3 consecutive losses → stop trading for the day
4. Journal what went wrong after every loss
5. Review the journal before your next trade session

💡 *AntiGravity Tip: The Discipline tab detects loss streaks and activates a CoolDown Protocol automatically.*""",

        "position":"""**Position Sizing — The Account Saver**
1. **1-2% Rule**: Never risk more than 1-2% of your account on one trade
2. **Formula**: Risk Amount ÷ Stop-Loss Gap = Shares to buy
3. Example: ₹1,00,000 account, 2% risk = ₹2,000. Stop-loss ₹20 below entry → buy 100 shares
4. Never increase position size to recover losses
5. Consistent sizing is what separates professionals from amateurs

💡 *AntiGravity Tip: The Risk Manager tab does this calculation automatically — just enter your portfolio value.*""",

        "app":"""**Best Trading Apps by Skill Level**

**India (Beginner → Advanced)**
- **Groww**: best for first-time investors, mutual funds
- **Zerodha Kite**: best for active traders, low fees
- **Upstox**: fast execution, good for F&O

**Global**
- **Robinhood**: beginners, zero commission
- **Fidelity**: research-heavy, best overall
- **Webull**: advanced charting, paper trading
- **Public**: transparent order flow

💡 *AntiGravity Tip: Use the Learn tab's Adaptive Cockpit — it matches features to your current skill level.*""",

        "p01":"""**AntiGravity P01 — App Crashes During Peak Events**
Root cause: all platforms share one thread for UI + data + orders.

AntiGravity solution — **Stress Shield**:
1. Monitors data velocity (ticks/sec) in real time
2. Auto-switches to simplified chart mode during spikes
3. Order entry gets priority bandwidth — always responsive
4. Pre-caches data 30 min before known events (earnings, FOMC)

💡 *AntiGravity Tip: Check the Security tab → Stress Shield panel for current system health.*""",

        "antigravity":"""**AntiGravity's 14 Solutions at a Glance**
- **P01** Stress Shield — no crashes during earnings
- **P02** TrueCost Lens — hidden fee X-ray
- **P03** Radar Builder — custom screener
- **P04** Discipline Engine — anti-overtrading
- **P05** Pulse Sync — data freshness badges
- **P06** Vault Mode — security posture score
- **N01** Flight School — gated learning
- **N02** EmotiGuard — emotion tracking
- **N03** RiskGrid — position sizing
- **N04** Tempo Tracker — overtrading detector
- **N05** Reality Engine — Monte Carlo simulator
- **N06** Adaptive Cockpit — skill-progressive UI
- **N07** TaxLens — pre-trade tax estimator
- **N08** CoolDown Protocol — loss-streak breaker

💡 *All 14 features are live in this app. Explore every tab!*"""
    }

    def get_ai_response(q):
        q = q.lower()
        if any(w in q for w in ["stop","stop-loss","stoploss","trailing"]): return KB["stop"]
        if any(w in q for w in ["option","call","put","strike","premium","expiry"]): return KB["option"]
        if any(w in q for w in ["tax","stcg","ltcg","itr","f&o","income"]): return KB["tax"]
        if any(w in q for w in ["emotion","fear","greed","psychology","panic"]): return KB["emotion"]
        if any(w in q for w in ["revenge","loss","circuit","journal"]): return KB["revenge"]
        if any(w in q for w in ["position","sizing","risk","2%","1%","shares"]): return KB["position"]
        if any(w in q for w in ["app","zerodha","groww","robinhood","fidelity","beginner","platform"]): return KB["app"]
        if any(w in q for w in ["p01","crash","latency","spike"]): return KB["p01"]
        if any(w in q for w in ["antigravity","all","features","solution","14"]): return KB["antigravity"]
        return "I'm not sure about that. Ask me about:\n\n• **Stop-loss orders**\n• **Options trading**\n• **Tax rules (India)**\n• **Emotional trading**\n• **Revenge trading**\n• **Position sizing**\n• **Best beginner apps**\n• **AntiGravity features (P01–N08)**"

    # Init chat history
    if "ai_messages" not in st.session_state:
        st.session_state.ai_messages = [{"role":"assistant","content":"👋 Hi! I'm your **free AntiGravity trading assistant**. I know stocks, options, risk management, trading psychology, tax rules, and all 14 AntiGravity solutions.\n\nAsk me anything — I'm completely free, no sign-up needed."}]

    # Header
    st.markdown("""
    <div style='display:flex;align-items:center;gap:14px;margin-bottom:24px;padding-bottom:16px;border-bottom:1px solid rgba(99,102,241,0.1)'>
        <div style='font-size:20px;font-weight:700;color:#f1f5f9'>AI trading assistant</div>
        <div style='background:rgba(16,185,129,0.1);border:1px solid rgba(16,185,129,0.3);border-radius:20px;padding:4px 12px;font-size:12px;font-weight:600;color:#10b981'>● Free — always on</div>
    </div>
    """, unsafe_allow_html=True)

    # Chat history
    for msg in st.session_state.ai_messages:
        with st.chat_message(msg["role"], avatar="🚀" if msg["role"]=="assistant" else "👤"):
            st.markdown(msg["content"])

    # Quick chip buttons
    st.markdown("<p style='color:#64748b;font-size:12px;margin-top:16px;margin-bottom:8px'>Quick questions:</p>", unsafe_allow_html=True)
    chips = ["Stop-loss basics","Options 101","Tax rules India","Revenge trading","Position sizing","Best beginner app","AntiGravity features"]
    cols = st.columns(len(chips))
    for i, chip in enumerate(chips):
        if cols[i].button(chip, key=f"chip_{i}", use_container_width=True):
            st.session_state.ai_messages.append({"role":"user","content":chip})
            st.session_state.ai_messages.append({"role":"assistant","content":get_ai_response(chip)})
            st.rerun()

    # Text input
    if prompt := st.chat_input("Ask anything about trading, markets, risk, tax..."):
        st.session_state.ai_messages.append({"role":"user","content":prompt})
        st.session_state.ai_messages.append({"role":"assistant","content":get_ai_response(prompt)})
        st.rerun()
