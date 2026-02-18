import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from streamlit_autorefresh import st_autorefresh


plt.rcParams.update({
    'text.color': 'white',
    'axes.labelcolor': 'white',
    'xtick.color': 'white',
    'ytick.color': 'white'
})

st.set_page_config(layout="wide")
st_autorefresh(interval=60000, key="datarefresh")

st.markdown("""
<style>
.main {
    background-color: #0e1117;
}

.block-container {
    padding-top: 2rem;
}

div[data-testid="metric-container"] {
    background-color: #1c1f26;
    border: 1px solid #2a2f3a;
    padding: 15px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)


# -----------------------------
# LOAD DATA
# -----------------------------
@st.cache_data
def load_data():
    return pd.read_csv("cyber_data.csv")

df = load_data()

import ast

df["sectors"] = df["sectors"].apply(lambda x: ast.literal_eval(x) if isinstance(x, str) else x)
df["countries"] = df["countries"].apply(lambda x: ast.literal_eval(x) if isinstance(x, str) else x)

top_sector = df["sectors"].explode().value_counts().idxmax()
top_country = df["countries"].explode().value_counts().idxmax()


# -----------------------------
# SIDEBAR FILTERS
# -----------------------------
st.sidebar.title("🔎 Filters")

severity_filter = st.sidebar.multiselect(
    "Select Severity",
    options=df["severity"].unique(),
    default=df["severity"].unique()
)

sentiment_filter = st.sidebar.multiselect(
    "Select Sentiment",
    options=df["tf_sentiment"].unique(),
    default=df["tf_sentiment"].unique()
)

# Apply filters
filtered_df = df[
    (df["severity"].isin(severity_filter)) &
    (df["tf_sentiment"].isin(sentiment_filter))
]

# -----------------------------
# SEARCH FILTER
# -----------------------------
search = st.sidebar.text_input("🔎 Search news title")

if search:
    filtered_df = filtered_df[
        filtered_df["title"].str.contains(search, case=False, na=False)
    ]


# -----------------------------
# HEADER
# -----------------------------

st.markdown("""
<h1 style='
text-align:center;
font-size:42px;
font-weight:800;
color:#00BFFF;
margin-bottom:10px;
'>
🛡️ AI Cyber Threat Intelligence Platform
</h1>
""", unsafe_allow_html=True)


st.caption("Real-time cyber risk monitoring powered by NLP, ML & AI")

# -----------------------------
# KPIs
# -----------------------------
total_articles = len(filtered_df)
critical_count = (filtered_df["severity"] == "CRITICAL").sum()
high_count = (filtered_df["severity"] == "HIGH").sum()
negative_pct = (filtered_df["tf_sentiment"] == "NEGATIVE").mean() * 100

st.markdown(f"""
<div style='
background: linear-gradient(135deg,#0f2027,#203a43,#2c5364);
padding:30px;
border-radius:15px;
margin-bottom:20px;
'>

<h2 style='color:white;margin-bottom:18px;'>🧠 Strategic Threat Overview</h2>

<div style='color:#e6e6e6;font-size:17px;line-height:2;'>

<p>🛡️ <b>{total_articles}</b> cyber intelligence reports actively monitored across global sources</p>

<p>🚨 <b>{critical_count}</b> critical-level threats indicate active high-risk attack environment</p>

<p>⚠️ Threat activity concentrated around <b>{top_sector}</b>, signaling targeted infrastructure focus</p>

<p>🌐 Geopolitical exposure highest in <b>{top_country}</b>, suggesting regional attack density</p>

<p>📊 Overall threat landscape shows <b>{negative_pct:.1f}%</b> negative sentiment pressure in cyber media</p>

<p>🧭 Early warning indicators suggest coordinated and persistent threat patterns</p>

</div>
</div>
""", unsafe_allow_html=True)


# Get most targeted sector
sector_counts = {}
for sectors in filtered_df["sectors"]:
    for s in sectors:
        sector_counts[s] = sector_counts.get(s, 0) + 1

top_sector = max(sector_counts, key=sector_counts.get) if sector_counts else "N/A"


# Get most targeted country
country_counts = {}
for countries in filtered_df["countries"]:
    for c in countries:
        country_counts[c] = country_counts.get(c, 0) + 1

top_country = max(country_counts, key=country_counts.get) if country_counts else "N/A"
st.markdown("## 🌍 Global Threat Overview")
st.divider()

# LIVE THREAT COUNTER
counter_placeholder = st.empty()

import time
for i in range(3):
    counter_placeholder.metric(
        "⚡ Live Threat Events Detected",
        total_articles + i
    )
    time.sleep(0.3)


# GLOBAL RISK INDICATOR
if negative_pct > 70:
    st.error(f"🔴 GLOBAL CYBER RISK LEVEL: HIGH ({negative_pct:.1f}% negative news)")
elif negative_pct > 40:
    st.warning(f"🟡 GLOBAL CYBER RISK LEVEL: MEDIUM ({negative_pct:.1f}% negative news)")
else:
    st.success(f"🟢 GLOBAL CYBER RISK LEVEL: LOW ({negative_pct:.1f}% negative news)")

st.markdown("### 📊 Key Risk Indicators")

t1, t2, t3, t4 = st.columns(4)

t1.markdown(f"""
<div style='
background: linear-gradient(135deg,#1f4e79,#173b5e);
padding:20px;
border-radius:15px;
text-align:center;
'>
<h3>Total Articles</h3>
<h1>{total_articles}</h1>
</div>
""", unsafe_allow_html=True)

t2.markdown(f"""
<div style='
background: linear-gradient(135deg,#8B0000,#5a0000);
padding:20px;
border-radius:15px;
text-align:center;
'>
<h3>Critical Threats</h3>
<h1>{critical_count}</h1>
</div>
""", unsafe_allow_html=True)

t3.markdown(f"""
<div style='
background: linear-gradient(135deg,#ff8c00,#b35a00);
padding:20px;
border-radius:15px;
text-align:center;
'>
<h3>High Threats</h3>
<h1>{high_count}</h1>
</div>
""", unsafe_allow_html=True)

t4.markdown(f"""
<div style='
background: linear-gradient(135deg,#006400,#004d00);
padding:20px;
border-radius:15px;
text-align:center;
'>
<h3>Negative News %</h3>
<h1>{negative_pct:.1f}%</h1>
</div>
""", unsafe_allow_html=True)

# ================= SECOND ROW =================

st.markdown("###")

b1, b2, b3 = st.columns(3)

b1.markdown(f"""
<div style='
background: linear-gradient(135deg,#003366,#001f3f);
padding:20px;
border-radius:15px;
text-align:center;
'>
<h3>🎯 Most Targeted Sector</h3>
<h1>{top_sector}</h1>
</div>
""", unsafe_allow_html=True)

b2.markdown(f"""
<div style='
background: linear-gradient(135deg,#004d40,#00251a);
padding:20px;
border-radius:15px;
text-align:center;
'>
<h3>🌍 Most Targeted Country</h3>
<h1>{top_country}</h1>
</div>
""", unsafe_allow_html=True)

b3.markdown(f"""
<div style='
background: linear-gradient(135deg,#4b0082,#2c004d);
padding:20px;
border-radius:15px;
text-align:center;
'>
<h3>😨 Avg Fear Score</h3>
<h1>{round(filtered_df["fear"].mean(),2)}</h1>
</div>
""", unsafe_allow_html=True)


st.divider()

st.markdown("## 📊 Threat Analytics Dashboard")
st.caption("Interactive visual intelligence from real-time cyber threat data")

# -----------------------------
# ROW 1 (2 CHARTS SIDE BY SIDE)
# -----------------------------
c1, c2 = st.columns(2)

with c1:
    st.subheader("Threat Severity Distribution")

    severity_counts = filtered_df["severity"].value_counts()

    colors = severity_counts.index.map({
        "CRITICAL": "#ff4b4b",
        "HIGH": "#ff8c00",
        "MEDIUM": "#ffd700",
        "LOW": "#00c853"
    })

    fig, ax = plt.subplots(figsize=(6,4))
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")

    bars = ax.bar(severity_counts.index, severity_counts.values, color=colors)

    ax.set_title("Severity Level Count", color="white", fontsize=14)
    ax.tick_params(axis='x', colors='white')
    ax.tick_params(axis='y', colors='white')

    # Add numbers on top of bars
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, height,
                f'{int(height)}',
                ha='center', va='bottom', color='white')

    st.pyplot(fig)


with c2:
    st.subheader("Sentiment Distribution")

    sentiment_counts = filtered_df["tf_sentiment"].value_counts()

    colors = sentiment_counts.index.map({
        "NEGATIVE": "#ff4b4b",
        "POSITIVE": "#00c853",
        "NEUTRAL": "#00BFFF"
    })

    fig, ax = plt.subplots(figsize=(6,6))
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")

    ax.pie(
        sentiment_counts,
        labels=sentiment_counts.index,
        autopct="%1.1f%%",
        colors=colors,
        textprops={'color': "white", 'fontsize': 12}
    )

    ax.set_title("News Sentiment Split", color="white", fontsize=14)
    ax.set_ylabel("")

    st.pyplot(fig)
    

st.subheader("Critical Threat Share")

c_pie, c_bar = st.columns(2)

severity_counts = filtered_df["severity"].value_counts()

severity_colors = severity_counts.index.map({
    "CRITICAL": "#ff4b4b",
    "HIGH": "#ff8c00",
    "MEDIUM": "#ffd700",
    "LOW": "#00c853"
})

# PIE CHART (LEFT)
with c_pie:
    fig, ax = plt.subplots(figsize=(6,6))
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")

    ax.pie(
        severity_counts,
        labels=severity_counts.index,
        autopct="%1.1f%%",
        colors=severity_colors,
        textprops={'color': "white", 'fontsize': 12}
    )

    ax.set_title("Threat Severity Share", color="white", fontsize=14)
    ax.set_ylabel("")

    st.pyplot(fig)

with c_bar:
    st.markdown("#### 📈 Threat Intensity Pattern")

    severity_counts = filtered_df["severity"].value_counts()

    fig, ax = plt.subplots(figsize=(6,4))
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")

    severity_counts.plot(kind="area", ax=ax, alpha=0.6)

    ax.set_xlabel("Severity Type")
    ax.set_ylabel("Threat Volume")

    ax.tick_params(axis='x', colors='white')
    ax.tick_params(axis='y', colors='white')

    st.pyplot(fig)

# -----------------------------
# ROW 2
# -----------------------------
c3, c4 = st.columns(2)

with c3:
    st.subheader("Emotion by Severity")
    emotion_cols = ["anger","fear","sadness","joy"]

    fig, ax = plt.subplots(figsize=(6,4))
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")

    ax.tick_params(axis='x', colors='white')
    ax.tick_params(axis='y', colors='white')

    emotion_data = filtered_df.groupby("severity")[emotion_cols].mean()

    colors = ["#4FC3F7", "#FF5252", "#FFD740", "#69F0AE"]

    emotion_data.plot(kind="bar", ax=ax, color=colors)

    st.pyplot(fig)

with c4:
    st.subheader("Fear Signal")

    fig, ax = plt.subplots(figsize=(6,4))
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")

    ax.tick_params(axis='x', colors='white')
    ax.tick_params(axis='y', colors='white')

    fear_data = filtered_df.groupby("severity")["fear"].mean()

    fear_colors = ["#FF4B4B", "#FF8C00", "#FFD700", "#00C853"]

    fear_data.plot(kind="bar", ax=ax, color=fear_colors)

    st.pyplot(fig)

# -----------------------------
# COUNTRY + SECTOR SIDE BY SIDE
# -----------------------------
colA, colB = st.columns(2)

# ===== LEFT: TOP COUNTRIES BAR CHART =====
with colA:
    st.subheader("🌍 Top Targeted Countries")

    country_counts = {}
    for item in filtered_df["countries"]:
        try:
            countries = eval(item) if isinstance(item,str) else item
            for c in countries:
                country_counts[c] = country_counts.get(c,0)+1
        except:
            pass

    if country_counts:
        country_df = pd.Series(country_counts).sort_values(ascending=False).head(10)

        fig, ax = plt.subplots(figsize=(8,4))
        fig.patch.set_alpha(0)
        ax.set_facecolor("none")

        # 🔥 Modern color palette
        colors = ["#00BFFF","#00E5FF","#00C853","#FFD700","#FF8C00","#FF4B4B"]

        bars = country_df.plot(kind="bar", ax=ax, color=colors)

        # White axis text
        ax.tick_params(axis='x', colors='white', rotation=45)
        ax.tick_params(axis='y', colors='white')

        # Add value labels on top
        for p in ax.patches:
            ax.annotate(
                str(int(p.get_height())),
                (p.get_x() + p.get_width()/2., p.get_height()),
                ha='center',
                va='bottom',
                color='white',
                fontsize=11,
                fontweight='bold'
            )

        st.pyplot(fig)

# ===== RIGHT: SECTOR HEATMAP =====
with colB:
    st.subheader("Sector Risk Heatmap")

    sector_counts = {}
    for item in filtered_df["sectors"]:
        try:
            sectors = eval(item) if isinstance(item,str) else item
            for s in sectors:
                sector_counts[s] = sector_counts.get(s,0)+1
        except:
            pass

    if sector_counts:
        sector_df = pd.DataFrame.from_dict(sector_counts, orient="index", columns=["count"])

        fig, ax = plt.subplots(figsize=(6,4))
        fig.patch.set_alpha(0)
        ax.set_facecolor("none")

        sns.heatmap(
            sector_df.sort_values("count",ascending=False).head(10),
            annot=True,
            cmap="Reds",
            ax=ax
        )

        st.pyplot(fig)

# -----------------------------
# LIVE TABLE
# -----------------------------
st.subheader("Live Threat Intelligence Feed")
def color_severity(val):
    if val == "CRITICAL":
        return "background-color: #ff4b4b; color: white"
    elif val == "HIGH":
        return "background-color: orange; color: black"
    elif val == "MEDIUM":
        return "background-color: gold; color: black"
    elif val == "LOW":
        return "background-color: green; color: white"
    return ""

styled_df = filtered_df.style.applymap(color_severity, subset=["severity"])

st.data_editor(styled_df, use_container_width=True)

# -----------------------------
# TOP THREAT ALERT
# -----------------------------
st.subheader("🚨 Highest Risk Threat Detected")
# -----------------------------
# CRITICAL ALERT BANNER
# -----------------------------
if "CRITICAL" in filtered_df["severity"].values:
    st.markdown("""
    <div style="
        background-color:#ff4b4b;
        padding:15px;
        border-radius:10px;
        color:white;
        font-size:20px;
        font-weight:bold;
        text-align:center;
        animation: blinker 1s linear infinite;
    ">
    🚨 CRITICAL CYBER THREAT ACTIVE 🚨
    </div>

    <style>
    @keyframes blinker {
        50% { opacity: 0.3; }
    }
    </style>
    """, unsafe_allow_html=True)


if len(filtered_df) > 0:
    top_threat = filtered_df.sort_values("fear", ascending=False).iloc[0]

    st.error(f"""
    🔥 **Most Dangerous News Identified**

    **Title:** {top_threat['title']}

    **Severity:** {top_threat['severity']}

    **Fear Score:** {round(top_threat['fear'], 2)}

    **Risk Explanation:** {top_threat['risk_explanation']}
    """)

# -----------------------------
# -----------------------------
# AI INSIGHTS PANEL (ADVANCED)
# -----------------------------
st.subheader("🤖 AI Intelligence Center")

col1, col2, col3 = st.columns(3)

# 1️⃣ CRITICAL THREAT RATIO
critical_ratio = (critical_count / total_articles) * 100 if total_articles else 0

with col1:
    st.metric("🚨 Critical Threat Ratio", f"{critical_ratio:.1f}%")

    if critical_ratio > 20:
        st.error("Critical threats unusually HIGH")
    elif critical_ratio > 10:
        st.warning("Critical threats rising")
    else:
        st.success("Critical threats stable")


# 2️⃣ GLOBAL PANIC INDEX
avg_fear = filtered_df["fear"].mean()

with col2:
    st.metric("😨 Global Panic Index", f"{avg_fear:.2f}")

    if avg_fear > 0.65:
        st.error("Global cyber fear extremely high")
    elif avg_fear > 0.40:
        st.warning("Moderate panic across cyber news")
    else:
        st.success("Fear levels under control")


# 3️⃣ TARGETED SECTOR DOMINANCE
sector_distribution = pd.Series(sector_counts)
top_sector_share = (sector_distribution.max() / sector_distribution.sum()) * 100 if len(sector_distribution) else 0

with col3:
    st.metric("🎯 Sector Attack Focus", f"{top_sector_share:.1f}%")

    if top_sector_share > 50:
        st.error("One sector heavily targeted")
    elif top_sector_share > 30:
        st.warning("Sector-focused attacks detected")
    else:
        st.success("Threats spread across sectors")


st.divider()

col4, col5 = st.columns(2)

# 4️⃣ NEGATIVITY PRESSURE SCORE
with col4:
    st.metric("📉 Negativity Pressure", f"{negative_pct:.1f}%")

    if negative_pct > 75:
        st.error("Negative cyber news dominating")
    elif negative_pct > 50:
        st.warning("Rising negative threat sentiment")
    else:
        st.success("Balanced sentiment environment")


# 5️⃣ THREAT INTENSITY INDEX
threat_intensity = (critical_count * 3) + (high_count * 2)

with col5:
    st.metric("⚡ Threat Intensity Index", threat_intensity)

    if threat_intensity > 40:
        st.error("Severe global threat wave detected")
    elif threat_intensity > 20:
        st.warning("Elevated cyber threat activity")
    else:
        st.success("Threat levels manageable")


# ================= CHATBOT =================
st.divider()
st.subheader("🤖 Cyber AI Assistant")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Display old messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# User input
user_input = st.chat_input("Ask about cyber threats...")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})

    with st.chat_message("user"):
        st.write(user_input)

    # ----- SMART RESPONSES -----
    reply = ""

    if "country" in user_input.lower():
        reply = f"🌍 Most targeted country is: {top_country}"

    elif "sector" in user_input.lower():
        reply = f"🎯 Most attacked sector is: {top_sector}"

    elif "critical" in user_input.lower():
        reply = f"🚨 Total critical threats: {critical_count}"

    elif "high" in user_input.lower():
        reply = f"⚠️ High severity threats: {high_count}"

    elif "negative" in user_input.lower():
        reply = f"📉 Negative sentiment: {negative_pct:.1f}%"

    elif "summary" in user_input.lower():
        reply = f"""
        📊 Quick Summary:
        - Total Articles: {total_articles}
        - Critical: {critical_count}
        - High: {high_count}
        - Most Targeted Sector: {top_sector}
        - Most Targeted Country: {top_country}
        """

    else:
        reply = "Ask me about threats, sectors, countries, or risk levels!"

    st.session_state.messages.append({"role": "assistant", "content": reply})

    with st.chat_message("assistant"):
        st.write(reply)


st.divider()

st.markdown("""
<center>
<b>AI Cyber Threat Intelligence Platform</b><br>
Built using NLP • Machine Learning • Streamlit<br><br>
Real-time Threat Monitoring | Security Analytics Dashboard
</center>
""", unsafe_allow_html=True)
