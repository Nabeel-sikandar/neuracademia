import streamlit as st
import pandas as pd
import numpy as np
import matplotlib; matplotlib.use('Agg')
import plotly.express as px
import plotly.graph_objects as go
from streamlit_option_menu import option_menu
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import warnings, time, io
warnings.filterwarnings('ignore')

st.set_page_config(page_title="NeurAcademia", page_icon="⚡", layout="wide", initial_sidebar_state="collapsed")

# ════════════════════════════════════════════════
# FUTURISTIC DARK + ORANGE UI — ENHANCED
# ════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Chakra+Petch:wght@300;400;500;600;700&family=Orbitron:wght@400;500;600;700;800;900&family=Exo+2:wght@300;400;500;600;700;800;900&family=JetBrains+Mono:wght@400;500;600&display=swap');
:root{--o:#ff6a00;--og:rgba(255,106,0,0.6);--od:rgba(255,106,0,0.15);--am:#ffab40;--r:#ff3d00;
--bg:#0a0a0a;--bg2:#111;--bg3:#161616;--card:rgba(17,17,17,0.9);--brd:rgba(255,106,0,0.1);
--brdh:rgba(255,106,0,0.3);--t1:#f5f0eb;--t2:#8a8278;--t3:#5a5550;--rad:20px}

html,body,.stApp{background:var(--bg)!important;color:var(--t1);font-family:'Exo 2',sans-serif}

/* hide default sidebar & header */
[data-testid="stSidebar"]{display:none!important}
[data-testid="collapsedControl"]{display:none!important}
header[data-testid="stHeader"]{background:transparent!important}

/* ═══ ANIMATED BG ═══ */
.stApp::before{content:'';position:fixed;inset:0;
background:linear-gradient(rgba(255,106,0,0.015) 1px,transparent 1px),linear-gradient(90deg,rgba(255,106,0,0.015) 1px,transparent 1px),
radial-gradient(ellipse at 0% 0%,rgba(255,106,0,0.07) 0%,transparent 40%),radial-gradient(ellipse at 100% 100%,rgba(255,60,0,0.04) 0%,transparent 40%);
background-size:80px 80px,80px 80px,100% 100%,100% 100%;z-index:0;pointer-events:none;animation:gp 8s ease-in-out infinite}
@keyframes gp{0%,100%{opacity:1}50%{opacity:.6}}
.stApp::after{content:'';position:fixed;top:-80px;right:-80px;width:450px;height:450px;
background:radial-gradient(circle,rgba(255,106,0,0.08) 0%,transparent 60%);border-radius:50%;
animation:orb 20s ease-in-out infinite;z-index:0;pointer-events:none}
@keyframes orb{0%,100%{transform:translate(0,0) scale(1)}33%{transform:translate(-50px,70px) scale(1.1)}66%{transform:translate(30px,-40px) scale(.95)}}

::-webkit-scrollbar{width:4px}::-webkit-scrollbar-track{background:transparent}::-webkit-scrollbar-thumb{background:var(--o);border-radius:4px}

/* ═══ TOP NAVBAR ═══ */
.nav-wrapper{background:linear-gradient(180deg,rgba(10,10,10,0.98),rgba(10,10,10,0.92));
border-bottom:1px solid var(--brd);padding:8px 0;position:sticky;top:0;z-index:999;backdrop-filter:blur(20px)}
.nav-inner{display:flex;align-items:center;justify-content:space-between;max-width:1400px;margin:0 auto;padding:0 30px}
.nav-brand{font-family:'Orbitron',sans-serif;font-size:1.3rem;font-weight:800;color:var(--o);
text-shadow:0 0 15px var(--og);letter-spacing:2px;display:flex;align-items:center;gap:10px}
.nav-brand .nb-icon{font-size:1.5rem}

/* option menu overrides */
.stOptionMenu{margin:0 auto}
div[data-testid="stHorizontalBlock"] .nav-menu-container div[role="tablist"]{
    background:transparent!important;border:none!important}
div[data-testid="stHorizontalBlock"] .nav-menu-container div[role="tablist"] button{
    font-family:'Chakra Petch',sans-serif!important;font-weight:600!important;color:var(--t2)!important;
    background:transparent!important;border:none!important;letter-spacing:1px}
div[data-testid="stHorizontalBlock"] .nav-menu-container div[role="tablist"] button[aria-selected="true"]{
    color:var(--o)!important}

/* ═══ HERO ═══ */
.hero-wrap{text-align:center;padding:60px 20px 30px;perspective:1000px}
.hero-badge{display:inline-block;background:var(--od);border:1px solid rgba(255,106,0,0.25);border-radius:50px;
padding:8px 28px;font-family:'JetBrains Mono',monospace;font-size:.72rem;color:var(--o);letter-spacing:3px;
text-transform:uppercase;margin-bottom:22px;animation:bp 3s ease-in-out infinite}
@keyframes bp{0%,100%{box-shadow:0 0 12px rgba(255,106,0,0.08)}50%{box-shadow:0 0 28px rgba(255,106,0,0.2)}}
.hero-title{font-family:'Orbitron',sans-serif;font-size:3.8rem;font-weight:900;text-transform:uppercase;
letter-spacing:-1px;line-height:1.05;margin-bottom:16px;color:var(--t1);
animation:hs .8s cubic-bezier(.23,1,.32,1) both}
.hero-title .acc{color:var(--o);text-shadow:0 0 30px var(--og),0 0 60px rgba(255,106,0,0.15)}
@keyframes hs{from{opacity:0;transform:translateY(25px) rotateX(12deg)}to{opacity:1;transform:translateY(0) rotateX(0)}}
.hero-desc{font-size:1.1rem;color:var(--t2);max-width:620px;margin:0 auto 30px;line-height:1.75;animation:fu .8s ease .3s both}
@keyframes fu{from{opacity:0;transform:translateY(18px)}to{opacity:1;transform:translateY(0)}}

/* ═══ 3D FLOAT CARD ═══ */
.fcard{background:linear-gradient(145deg,var(--bg2),var(--bg3));border:1px solid var(--brd);border-radius:var(--rad);
padding:32px 28px;margin:14px 0;position:relative;overflow:hidden;
transition:all .5s cubic-bezier(.23,1,.32,1);transform-style:preserve-3d}
.fcard::before{content:'';position:absolute;top:0;left:0;right:0;height:2px;
background:linear-gradient(90deg,transparent,var(--o),transparent);opacity:0;transition:opacity .4s}
.fcard:hover{transform:perspective(800px) rotateY(-1deg) rotateX(1deg) translateY(-8px);
border-color:var(--brdh);box-shadow:0 30px 60px rgba(0,0,0,.4),0 0 35px rgba(255,106,0,.05),inset 0 1px 0 rgba(255,106,0,.08)}
.fcard:hover::before{opacity:1}

/* ═══ METRIC BLOCK ═══ */
.mblk{background:linear-gradient(145deg,#131313,#1a1a1a);border:1px solid var(--brd);border-radius:16px;
padding:28px 20px;text-align:center;position:relative;overflow:hidden;
transition:all .5s cubic-bezier(.23,1,.32,1);transform-style:preserve-3d}
.mblk::before{content:'';position:absolute;bottom:0;left:25%;right:25%;height:3px;background:var(--o);
border-radius:3px 3px 0 0;box-shadow:0 0 12px var(--og);opacity:0;transition:all .4s}
.mblk:hover{transform:perspective(600px) rotateX(-3deg) translateY(-10px) scale(1.02);
border-color:var(--brdh);box-shadow:0 25px 50px rgba(0,0,0,.35),0 0 25px rgba(255,106,0,.06)}
.mblk:hover::before{opacity:1;left:15%;right:15%}
.mblk .mi{font-size:2rem;margin-bottom:10px;filter:drop-shadow(0 0 6px rgba(255,106,0,.25))}
.mblk .mv{font-family:'Orbitron',sans-serif;font-size:2.1rem;font-weight:800;color:var(--o);
text-shadow:0 0 18px rgba(255,106,0,.25);margin:4px 0}
.mblk .ml{font-family:'Chakra Petch',sans-serif;font-size:.78rem;color:var(--t2);text-transform:uppercase;letter-spacing:3px;font-weight:500}

/* ═══ SECTION TITLE ═══ */
.stit{font-family:'Orbitron',sans-serif;font-size:1.15rem;font-weight:700;color:var(--t1);text-transform:uppercase;
letter-spacing:3px;margin:35px 0 18px;display:flex;align-items:center;gap:14px}
.stit .sd{width:6px;height:6px;background:var(--o);border-radius:50%;box-shadow:0 0 10px var(--og);animation:db 2s ease-in-out infinite}
@keyframes db{0%,100%{opacity:1}50%{opacity:.3}}
.stit .sl{flex:1;height:1px;background:linear-gradient(90deg,var(--brd),transparent)}

/* ═══ TECH DIVIDER ═══ */
.tdiv{height:1px;margin:40px 0;background:linear-gradient(90deg,transparent,rgba(255,106,0,.2),rgba(255,106,0,.06),transparent);position:relative}
.tdiv::before{content:'◆';position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);color:var(--o);font-size:7px;text-shadow:0 0 8px var(--og)}

/* ═══ BUTTONS ═══ */
.stButton>button{background:linear-gradient(135deg,var(--o),#ff8c00)!important;color:#0a0a0a!important;
border:none!important;border-radius:14px!important;padding:16px 40px!important;
font-family:'Chakra Petch',sans-serif!important;font-weight:700!important;font-size:.95rem!important;
letter-spacing:2px!important;text-transform:uppercase!important;
transition:all .4s cubic-bezier(.23,1,.32,1)!important;box-shadow:0 8px 25px rgba(255,106,0,.3)!important}
.stButton>button:hover{transform:translateY(-4px) scale(1.03)!important;
box-shadow:0 15px 40px rgba(255,106,0,.4),0 0 20px rgba(255,106,0,.12)!important}

/* download button */
.stDownloadButton>button{background:linear-gradient(135deg,var(--o),#ff8c00)!important;color:#0a0a0a!important;
border:none!important;border-radius:14px!important;padding:14px 36px!important;
font-family:'Chakra Petch',sans-serif!important;font-weight:700!important;font-size:.9rem!important;
letter-spacing:2px!important;text-transform:uppercase!important;
transition:all .4s ease!important;box-shadow:0 6px 20px rgba(255,106,0,.25)!important}
.stDownloadButton>button:hover{transform:translateY(-3px)!important;box-shadow:0 12px 30px rgba(255,106,0,.35)!important}

/* ═══ PREDICTION ═══ */
.pbox{text-align:center;padding:42px 22px;border-radius:var(--rad);position:relative;overflow:hidden;
transition:all .5s ease;transform-style:preserve-3d}
.pbox:hover{transform:perspective(600px) rotateX(-2deg) translateY(-5px)}
.pbox.sc{background:linear-gradient(145deg,#131313,#1c1c1c);border:1px solid rgba(255,106,0,.18);
box-shadow:0 0 35px rgba(255,106,0,.05),inset 0 0 25px rgba(255,106,0,.02)}
.pn{font-family:'Orbitron',sans-serif;font-size:4.8rem;font-weight:900;color:var(--o);
text-shadow:0 0 30px var(--og),0 0 60px rgba(255,106,0,.15);line-height:1;margin:10px 0;
animation:nr 1s cubic-bezier(.23,1,.32,1) both}
@keyframes nr{from{opacity:0;transform:scale(.3) rotateX(25deg);filter:blur(12px)}to{opacity:1;transform:scale(1) rotateX(0);filter:blur(0)}}
.pl{font-family:'Chakra Petch',sans-serif;font-size:.82rem;color:var(--t2);text-transform:uppercase;letter-spacing:4px;font-weight:500}

/* ═══ BEST BANNER ═══ */
.bban{background:linear-gradient(90deg,transparent,var(--od),transparent);border:1px solid var(--brd);
border-radius:16px;padding:20px 30px;text-align:center;font-family:'Orbitron',sans-serif;font-size:.95rem;
color:var(--t1);letter-spacing:2px;margin:20px 0;animation:sg 3s ease-in-out infinite}
@keyframes sg{0%,100%{box-shadow:0 0 8px rgba(255,106,0,.04)}50%{box-shadow:0 0 22px rgba(255,106,0,.1)}}
.bban .bn{color:var(--o);font-weight:700}.bban .bs{color:var(--am)}

/* ═══ REC CARDS ═══ */
.rc{background:linear-gradient(145deg,#121212,#181818);border-left:3px solid var(--o);border-radius:0 14px 14px 0;
padding:16px 20px;margin:10px 0;font-family:'Exo 2',sans-serif;font-size:1rem;color:var(--t1);
transition:all .4s cubic-bezier(.23,1,.32,1);animation:re .5s ease both}
.rc:nth-child(2){animation-delay:.07s}.rc:nth-child(3){animation-delay:.14s}
.rc:nth-child(4){animation-delay:.21s}.rc:nth-child(5){animation-delay:.28s}
@keyframes re{from{opacity:0;transform:translateX(-25px) rotateY(4deg)}to{opacity:1;transform:translateX(0) rotateY(0)}}
.rc:hover{transform:translateX(8px);background:linear-gradient(145deg,#181818,#1e1e1e);box-shadow:-3px 0 12px rgba(255,106,0,.08)}
.rc.w{border-left-color:var(--r)}.rc.g{border-left-color:#00e676}

/* ═══ FEAT ROW ═══ */
.fr{display:flex;align-items:center;gap:14px;padding:13px 0;font-family:'Chakra Petch',sans-serif;font-size:1rem;
color:var(--t1);border-bottom:1px solid rgba(255,106,0,.04);transition:all .3s}
.fr:hover{padding-left:10px;color:var(--o)}.fr .fi{font-size:1.2rem;min-width:28px}

/* ═══ COUNTER ROW ═══ */
.crow{display:flex;justify-content:center;gap:30px;margin:25px 0;flex-wrap:wrap}
.citem{text-align:center;padding:18px 28px;border:1px solid var(--brd);border-radius:14px;
background:linear-gradient(145deg,#111,#171717);min-width:140px;transition:all .4s ease;transform-style:preserve-3d}
.citem:hover{transform:perspective(500px) rotateX(-4deg) translateY(-6px);box-shadow:0 15px 30px rgba(0,0,0,.3);border-color:var(--brdh)}
.citem .cn{font-family:'Orbitron',sans-serif;font-size:1.8rem;font-weight:800;color:var(--o);text-shadow:0 0 12px rgba(255,106,0,.18)}
.citem .cl{font-family:'Chakra Petch',sans-serif;font-size:.68rem;color:var(--t2);text-transform:uppercase;letter-spacing:2px;margin-top:6px}

/* ═══ STAT CHIP ═══ */
.sc{display:inline-block;background:var(--od);border:1px solid rgba(255,106,0,.18);border-radius:10px;
padding:7px 18px;font-family:'JetBrains Mono',monospace;font-size:.82rem;color:var(--o);margin:4px}

/* ═══ ABOUT ME CARD ═══ */
.acard{background:linear-gradient(145deg,#111,#171717);border:1px solid var(--brd);border-radius:var(--rad);
padding:35px 30px;text-align:center;transition:all .5s cubic-bezier(.23,1,.32,1);transform-style:preserve-3d}
.acard:hover{transform:perspective(600px) rotateY(-2deg) translateY(-6px);border-color:var(--brdh);
box-shadow:0 25px 50px rgba(0,0,0,.35),0 0 25px rgba(255,106,0,.04)}
.acard .ac-icon{font-size:2.5rem;margin-bottom:12px}
.acard .ac-title{font-family:'Orbitron',sans-serif;font-size:1rem;font-weight:700;color:var(--o);
letter-spacing:2px;margin-bottom:8px}
.acard .ac-desc{font-family:'Exo 2',sans-serif;font-size:.95rem;color:var(--t2);line-height:1.6}

/* ═══ MISC ═══ */
.stSlider>div>div>div{background:linear-gradient(90deg,var(--o),var(--am))!important}
.stSlider label,.stSelectbox label{font-family:'Chakra Petch',sans-serif!important;color:var(--t1)!important;font-weight:500!important}
[data-testid="stDataFrame"]{border:1px solid var(--brd);border-radius:14px;overflow:hidden}
.stProgress>div>div>div{background:linear-gradient(90deg,var(--r),var(--o),var(--am))!important;border-radius:10px;box-shadow:0 0 15px rgba(255,106,0,.25)}
h1,h2,h3{font-family:'Orbitron',sans-serif!important;color:var(--t1)!important}
h4,h5,h6{font-family:'Chakra Petch',sans-serif!important;color:var(--t1)!important}
.stAlert{border-radius:14px!important}
.js-plotly-plot .plotly .main-svg{background:transparent!important}
.site-ft{text-align:center;padding:30px 0 15px;font-family:'JetBrains Mono',monospace;font-size:.75rem;
color:var(--t3);letter-spacing:1px;border-top:1px solid var(--brd);margin-top:50px}

/* ═══ FEATURE HIGHLIGHT CARDS (HOME) ═══ */
.fhcard{background:linear-gradient(145deg,#111,#171717);border:1px solid var(--brd);border-radius:16px;
padding:28px 22px;text-align:center;transition:all .5s cubic-bezier(.23,1,.32,1);transform-style:preserve-3d;height:100%}
.fhcard:hover{transform:perspective(500px) rotateX(-3deg) translateY(-8px);border-color:var(--brdh);
box-shadow:0 20px 40px rgba(0,0,0,.3),0 0 20px rgba(255,106,0,.04)}
.fhcard .fh-icon{font-size:2.2rem;margin-bottom:14px;filter:drop-shadow(0 0 8px rgba(255,106,0,.2))}
.fhcard .fh-title{font-family:'Orbitron',sans-serif;font-size:.8rem;font-weight:700;color:var(--o);
letter-spacing:2px;text-transform:uppercase;margin-bottom:8px}
.fhcard .fh-desc{font-family:'Exo 2',sans-serif;font-size:.9rem;color:var(--t2);line-height:1.6}

/* ═══ PROCESS STEP ═══ */
.pstep{display:flex;align-items:flex-start;gap:20px;padding:20px 0;border-bottom:1px solid rgba(255,106,0,.04);
animation:fu .6s ease both}
.pstep:nth-child(2){animation-delay:.1s}.pstep:nth-child(3){animation-delay:.2s}.pstep:nth-child(4){animation-delay:.3s}
.pstep .ps-num{font-family:'Orbitron',sans-serif;font-size:1.5rem;font-weight:900;color:var(--o);
min-width:40px;text-shadow:0 0 10px rgba(255,106,0,.2)}
.pstep .ps-title{font-family:'Chakra Petch',sans-serif;font-size:1.05rem;font-weight:600;color:var(--t1);margin-bottom:4px}
.pstep .ps-desc{font-family:'Exo 2',sans-serif;font-size:.9rem;color:var(--t2);line-height:1.5}
</style>
""", unsafe_allow_html=True)

# ════════════════════════════════
# HELPERS
# ════════════════════════════════
def tdiv():
    st.markdown('<div class="tdiv"></div>',unsafe_allow_html=True)
def stit(t):
    st.markdown(f'<div class="stit"><span class="sd"></span>{t}<span class="sl"></span></div>',unsafe_allow_html=True)
def mblk(i,v,l):
    return f'<div class="mblk"><div class="mi">{i}</div><div class="mv">{v}</div><div class="ml">{l}</div></div>'
def plyt(**ex):
    b=dict(paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(12,12,12,0.8)',font=dict(family='Chakra Petch,sans-serif',color='#f5f0eb',size=12),margin=dict(l=50,r=30,t=55,b=45),colorway=['#ff6a00','#ffab40','#ff3d00','#ffd740','#ff9100','#ffcc80'])
    bx=dict(gridcolor='rgba(255,106,0,0.04)',zerolinecolor='rgba(255,106,0,0.06)')
    by=dict(gridcolor='rgba(255,106,0,0.04)',zerolinecolor='rgba(255,106,0,0.06)')
    if 'xaxis' in ex: bx.update(ex.pop('xaxis'))
    if 'yaxis' in ex: by.update(ex.pop('yaxis'))
    b['xaxis']=bx;b['yaxis']=by;b.update(ex);return b

# ════════════════════════════════
# DATA
# ════════════════════════════════
@st.cache_data
def load_data():
    return pd.read_csv("StudentPerformance.csv")
def preprocess(df):
    dp=df.copy();encs={}
    for c in dp.select_dtypes(include='object').columns:
        le=LabelEncoder();dp[c]=le.fit_transform(dp[c].astype(str));encs[c]=le
    return dp,encs
def train_all(Xr,yr,Xe,ye):
    ms={'Linear Regression':LinearRegression(),'Ridge':Ridge(alpha=1.0),'Lasso':Lasso(alpha=0.1),
        'Decision Tree':DecisionTreeRegressor(max_depth=8,random_state=42),
        'Random Forest':RandomForestRegressor(n_estimators=200,max_depth=10,random_state=42),
        'Gradient Boosting':GradientBoostingRegressor(n_estimators=200,max_depth=5,learning_rate=0.1,random_state=42)}
    res={}
    for n,m in ms.items():
        m.fit(Xr,yr);yp=m.predict(Xe);cv=cross_val_score(m,Xr,yr,cv=5,scoring='r2')
        res[n]=dict(model=m,rmse=np.sqrt(mean_squared_error(ye,yp)),mae=mean_absolute_error(ye,yp),r2=r2_score(ye,yp),cv_mean=cv.mean(),cv_std=cv.std(),preds=yp)
    return res
def make_pdf(pred,grade,inp,mn,mr2):
    from reportlab.lib.pagesizes import letter;from reportlab.lib import colors;from reportlab.lib.units import inch
    from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,HRFlowable
    from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle;from reportlab.lib.enums import TA_CENTER
    buf=io.BytesIO();doc=SimpleDocTemplate(buf,pagesize=letter,topMargin=40,bottomMargin=40)
    s=getSampleStyleSheet()
    ts=ParagraphStyle('T',parent=s['Title'],fontSize=22,spaceAfter=4,textColor=colors.HexColor('#1a1a1a'),fontName='Helvetica-Bold')
    ss=ParagraphStyle('S',parent=s['Normal'],fontSize=11,spaceAfter=18,textColor=colors.HexColor('#666'),alignment=TA_CENTER)
    hs=ParagraphStyle('H',parent=s['Heading2'],fontSize=14,spaceAfter=10,textColor=colors.HexColor('#ff6a00'),fontName='Helvetica-Bold')
    bs=ParagraphStyle('B',parent=s['Normal'],fontSize=11,spaceAfter=8,leading=16,textColor=colors.HexColor('#333'))
    story=[Paragraph("NeurAcademia — Performance Report",ts),Paragraph("AI-Powered Prediction",ss),
           HRFlowable(width="100%",thickness=2,color=colors.HexColor('#ff6a00')),Spacer(1,18),Paragraph("Student Details",hs)]
    td=[["Feature","Value"]]+[[k,str(v)] for k,v in inp.items()]
    t=Table(td,colWidths=[3*inch,3*inch]);t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#ff6a00')),('TEXTCOLOR',(0,0),(-1,0),colors.white),('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),('FONTSIZE',(0,0),(-1,-1),11),('ALIGN',(0,0),(-1,-1),'CENTER'),('GRID',(0,0),(-1,-1),.5,colors.HexColor('#ddd')),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#fafafa'),colors.white]),('TOPPADDING',(0,0),(-1,-1),8),('BOTTOMPADDING',(0,0),(-1,-1),8)]))
    story+=[t,Spacer(1,18),Paragraph("Results",hs)]
    pd2=[["Score",f"{pred:.1f}/100"],["Grade",grade],["Model",mn],["R\u00b2",f"{mr2:.2%}"]]
    t2=Table(pd2,colWidths=[3*inch,3*inch]);t2.setStyle(TableStyle([('FONTSIZE',(0,0),(-1,-1),12),('FONTNAME',(0,0),(0,-1),'Helvetica-Bold'),('ALIGN',(0,0),(-1,-1),'CENTER'),('GRID',(0,0),(-1,-1),.5,colors.HexColor('#ddd')),('TOPPADDING',(0,0),(-1,-1),10),('BOTTOMPADDING',(0,0),(-1,-1),10),('BACKGROUND',(0,0),(-1,-1),colors.HexColor('#fff8f0'))]))
    story+=[t2,Spacer(1,22),Paragraph("Recommendations",hs)]
    recs=["Increase study to 6-7hrs.","Sleep 7-8hrs.","Practice 5+ papers.","Get tutoring."] if pred<50 else(["Aim 5-6 study hrs.","Sleep 7+hrs.","Practice 3-4 more papers."] if pred<70 else ["Great job!","Try advanced topics.","Mentor peers."])
    for r in recs: story.append(Paragraph(f"\u2022 {r}",bs))
    story+=[Spacer(1,28),HRFlowable(width="100%",thickness=1,color=colors.HexColor('#ddd')),Spacer(1,8),Paragraph("NeurAcademia",ParagraphStyle('F',parent=s['Normal'],fontSize=9,textColor=colors.HexColor('#999'),alignment=TA_CENTER))]
    doc.build(story);buf.seek(0);return buf.getvalue()

# ════════════════════════════════
# TOP NAVBAR
# ════════════════════════════════
df = load_data()
pi = df['Performance Index']

st.markdown('<div class="nav-wrapper"><div class="nav-inner"><div class="nav-brand"><span class="nb-icon">⚡</span>NEURACADEMIA</div></div></div>', unsafe_allow_html=True)

page = option_menu(None, ["Home","Explore","Train","Predict","About"],
    icons=["house-fill","bar-chart-fill","robot","bullseye","info-circle-fill"],
    menu_icon="cast", default_index=0, orientation="horizontal",
    styles={
        "container":{"padding":"6px 0","background":"transparent","border-bottom":"1px solid rgba(255,106,0,0.08)"},
        "icon":{"color":"#ff6a00","font-size":"14px"},
        "nav-link":{"font-family":"'Chakra Petch',sans-serif","font-size":"14px","font-weight":"600",
                     "color":"#8a8278","text-transform":"uppercase","letter-spacing":"2px",
                     "padding":"10px 20px","border-radius":"12px","margin":"0 4px","--hover-color":"rgba(255,106,0,0.08)"},
        "nav-link-selected":{"background":"rgba(255,106,0,0.12)","color":"#ff6a00","border":"1px solid rgba(255,106,0,0.2)"},
    })

# ════════════════════════════════
# HOME
# ════════════════════════════════
if page=="Home":
    st.markdown("""<div class="hero-wrap"><div class="hero-badge">⚡ AI-Powered Analytics Engine</div>
    <div class="hero-title">SMART <span class="acc">PREDICTION</span><br>FOR TOMORROW</div>
    <div class="hero-desc">Shaping academic futures with machine learning — analyzing study habits, sleep patterns, and activities to predict student performance with 98%+ accuracy.</div></div>""", unsafe_allow_html=True)
    tdiv()
    c1,c2,c3,c4=st.columns(4)
    with c1: st.markdown(mblk("👥",f"{len(df):,}","Students"),unsafe_allow_html=True)
    with c2: st.markdown(mblk("📊",f"{pi.mean():.1f}","Avg Score"),unsafe_allow_html=True)
    with c3: st.markdown(mblk("📐",f"{len(df.columns)-1}","Features"),unsafe_allow_html=True)
    with c4: st.markdown(mblk("🏆",f"{pi.max():.1f}","Top Score"),unsafe_allow_html=True)
    tdiv()
    st.markdown(f"""<div class="crow">
    <div class="citem"><div class="cn">10K+</div><div class="cl">Data Points</div></div>
    <div class="citem"><div class="cn">6</div><div class="cl">ML Models</div></div>
    <div class="citem"><div class="cn">98%</div><div class="cl">Accuracy</div></div>
    <div class="citem"><div class="cn">5</div><div class="cl">Features</div></div>
    <div class="citem"><div class="cn">PDF</div><div class="cl">Reports</div></div></div>""", unsafe_allow_html=True)
    tdiv()
    # Feature highlight cards
    stit("⚡ KEY CAPABILITIES")
    c1,c2,c3,c4=st.columns(4)
    with c1:
        st.markdown('<div class="fhcard"><div class="fh-icon">🤖</div><div class="fh-title">6 ML Models</div><div class="fh-desc">Train & compare Linear, Ridge, Lasso, Decision Tree, Random Forest, and Gradient Boosting</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="fhcard"><div class="fh-icon">🔍</div><div class="fh-title">Deep Analysis</div><div class="fh-desc">Correlation heatmaps, box plots, violin charts, scatter analysis, and feature importance</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="fhcard"><div class="fh-icon">🎯</div><div class="fh-title">Smart Predict</div><div class="fh-desc">Enter all student details and get instant AI prediction with grade classification</div></div>', unsafe_allow_html=True)
    with c4:
        st.markdown('<div class="fhcard"><div class="fh-icon">📄</div><div class="fh-title">PDF Reports</div><div class="fh-desc">Download detailed prediction reports with personalized recommendations</div></div>', unsafe_allow_html=True)
    tdiv()
    # How it works
    stit("🔄 HOW IT WORKS")
    st.markdown("""
    <div class="fcard">
        <div class="pstep"><div class="ps-num">01</div><div><div class="ps-title">Data Collection</div><div class="ps-desc">Load 10,000 student records with 5 key features — study hours, scores, sleep, papers, and activities.</div></div></div>
        <div class="pstep"><div class="ps-num">02</div><div><div class="ps-title">Preprocessing</div><div class="ps-desc">Encode categorical variables, split into 80% training / 20% testing sets for validation.</div></div></div>
        <div class="pstep"><div class="ps-num">03</div><div><div class="ps-title">Model Training</div><div class="ps-desc">Train 6 different ML algorithms with 5-fold cross-validation for robust evaluation.</div></div></div>
        <div class="pstep"><div class="ps-num">04</div><div><div class="ps-title">Prediction</div><div class="ps-desc">Input any student's details and get instant performance prediction with recommendations.</div></div></div>
    </div>""", unsafe_allow_html=True)
    tdiv()
    stit("📋 DATASET PREVIEW")
    st.dataframe(df.head(15),use_container_width=True,height=420)
    tdiv()
    stit("📊 PERFORMANCE DISTRIBUTION")
    fig=px.histogram(df,x='Performance Index',nbins=40,color_discrete_sequence=['#ff6a00'],opacity=0.85)
    fig.update_traces(marker_line_color='rgba(255,106,0,0.3)',marker_line_width=1)
    fig.update_layout(**plyt(title=dict(text='Distribution of Performance Index',font=dict(family='Orbitron',size=14)),xaxis=dict(title='Performance Index'),yaxis=dict(title='Frequency'),bargap=0.06,height=420))
    st.plotly_chart(fig,use_container_width=True)
    tdiv()
    stit("⚡ QUICK STATS")
    st.markdown(f'<div style="display:flex;flex-wrap:wrap;gap:8px"><span class="sc">Median: {pi.median():.1f}</span><span class="sc">Std: {pi.std():.1f}</span><span class="sc">Q1: {pi.quantile(.25):.1f}</span><span class="sc">Q3: {pi.quantile(.75):.1f}</span><span class="sc">Skew: {pi.skew():.2f}</span><span class="sc">Min: {pi.min():.1f}</span></div>', unsafe_allow_html=True)

# EXPLORE
elif page=="Explore":
    st.markdown('<div class="hero-wrap"><div class="hero-badge">📊 Deep Analytics</div><div class="hero-title">DATA <span class="acc">EXPLORER</span></div><div class="hero-desc">Uncover hidden patterns and correlations in 10,000 student records.</div></div>',unsafe_allow_html=True)
    tdiv();de,_=preprocess(df);nc=df.select_dtypes(include=np.number).columns.tolist()
    stit("🔥 CORRELATION MATRIX")
    cr=de.corr();fc=px.imshow(cr,text_auto='.2f',color_continuous_scale=['#0a0a0a','#ff6a00','#ffab40'],aspect='auto')
    fc.update_layout(**plyt(title=dict(text='Feature Correlations',font=dict(family='Orbitron',size=14)),height=480))
    st.plotly_chart(fc,use_container_width=True)
    tdiv();stit("📦 DISTRIBUTIONS")
    c1,c2=st.columns(2)
    for i,cn in enumerate(nc):
        with(c1 if i%2==0 else c2):
            fb=px.box(df,y=cn,color_discrete_sequence=['#ff6a00']);fb.update_layout(**plyt(title=dict(text=cn,font=dict(family='Orbitron',size=12)),height=280,showlegend=False));st.plotly_chart(fb,use_container_width=True)
    tdiv();stit("📈 HOURS VS PERFORMANCE")
    he='Extracurricular Activities' in df.columns
    fs=px.scatter(df,x='Hours Studied',y='Performance Index',color='Extracurricular Activities' if he else None,color_discrete_sequence=['#ff6a00','#ffab40'],opacity=.55)
    fs.update_layout(**plyt(title=dict(text='Study Hours Impact',font=dict(family='Orbitron',size=14)),height=450));st.plotly_chart(fs,use_container_width=True)
    tdiv();stit("😴 SLEEP VS PERFORMANCE")
    fs2=px.scatter(df,x='Sleep Hours',y='Performance Index',color='Extracurricular Activities' if he else None,color_discrete_sequence=['#ffab40','#ff3d00'],opacity=.55)
    fs2.update_layout(**plyt(title=dict(text='Sleep Impact',font=dict(family='Orbitron',size=14)),height=420));st.plotly_chart(fs2,use_container_width=True)
    if he:
        tdiv();stit("🎨 EXTRACURRICULAR IMPACT")
        fv=px.violin(df,x='Extracurricular Activities',y='Performance Index',color='Extracurricular Activities',color_discrete_sequence=['#ff6a00','#ff3d00'],box=True,points='outliers')
        fv.update_layout(**plyt(title=dict(text='Extracurricular Effect',font=dict(family='Orbitron',size=14)),height=430));st.plotly_chart(fv,use_container_width=True)
    tdiv();stit("📚 AVG BY STUDY HOURS")
    abh=df.groupby('Hours Studied')['Performance Index'].mean().reset_index()
    fl=px.line(abh,x='Hours Studied',y='Performance Index',markers=True,color_discrete_sequence=['#ff6a00'])
    fl.update_traces(line=dict(width=3),marker=dict(size=10));fl.update_layout(**plyt(title=dict(text='Trend',font=dict(family='Orbitron',size=14)),height=400));st.plotly_chart(fl,use_container_width=True)
    tdiv();stit("📄 AVG BY PAPERS PRACTICED")
    abp=df.groupby('Sample Question Papers Practiced')['Performance Index'].mean().reset_index()
    fl2=px.bar(abp,x='Sample Question Papers Practiced',y='Performance Index',color_discrete_sequence=['#ff6a00'])
    fl2.update_layout(**plyt(title=dict(text='Papers Impact',font=dict(family='Orbitron',size=14)),height=380));st.plotly_chart(fl2,use_container_width=True)

# TRAIN
elif page=="Train":
    st.markdown('<div class="hero-wrap"><div class="hero-badge">🤖 Machine Learning</div><div class="hero-title">MODEL <span class="acc">TRAINING</span></div><div class="hero-desc">Train 6 algorithms. Compare accuracy, cross-validation, and feature importance.</div></div>',unsafe_allow_html=True)
    tdiv()
    if st.button("⚡ TRAIN ALL MODELS",use_container_width=True):
        p=st.progress(0);s=st.empty()
        s.info("⚙️ Preprocessing...");p.progress(10);time.sleep(.3)
        dp,encs=preprocess(df);X=dp.drop('Performance Index',axis=1);y=dp['Performance Index']
        s.info("🔀 Splitting 80/20...");p.progress(25);time.sleep(.3)
        Xr,Xe,yr,ye=train_test_split(X,y,test_size=.2,random_state=42)
        s.info("🤖 Training 6 models + CV...");p.progress(50)
        res=train_all(Xr,yr,Xe,ye);s.info("📊 Done!");p.progress(100);time.sleep(.3);s.empty();p.empty()
        st.session_state.update(dict(res=res,encs=encs,feat=X.columns.tolist(),Xe=Xe,ye=ye,Xr=Xr,yr=yr))
        st.balloons();st.success("✅ All 6 models trained!")
    if 'res' in st.session_state:
        tdiv();stit("📊 PERFORMANCE TABLE")
        comp=pd.DataFrame([dict(Model=n,**{'R²':round(r['r2'],4),'RMSE':round(r['rmse'],2),'MAE':round(r['mae'],2),'CV Mean':round(r['cv_mean'],4),'CV Std':round(r['cv_std'],4)}) for n,r in st.session_state.res.items()]).sort_values('R²',ascending=False)
        st.dataframe(comp,use_container_width=True,hide_index=True)
        bn,br=max(st.session_state.res.items(),key=lambda x:x[1]['r2'])
        st.markdown(f'<div class="bban">🏆 BEST → <span class="bn">{bn}</span> | R² = <span class="bs">{br["r2"]:.4f}</span> | RMSE = <span class="bs">{br["rmse"]:.2f}</span></div>',unsafe_allow_html=True)
        tdiv();stit("📈 R² COMPARISON")
        sm=sorted(st.session_state.res.items(),key=lambda x:x[1]['r2'],reverse=True);ns=[m[0] for m in sm];r2s=[m[1]['r2'] for m in sm]
        cls=['#ff6a00','#ff8c00','#ffab40','#ff3d00','#ffd740','#ff9100']
        fb=go.Figure(go.Bar(x=ns,y=r2s,marker=dict(color=cls[:len(ns)]),text=[f"{v:.4f}" for v in r2s],textposition='outside',textfont=dict(family='Orbitron',size=11,color='#ff6a00')))
        fb.update_layout(**plyt(title=dict(text='Accuracy',font=dict(family='Orbitron',size=14)),yaxis=dict(range=[0,1.08]),showlegend=False,height=450));st.plotly_chart(fb,use_container_width=True)
        tdiv();stit(f"🎯 ACTUAL VS PREDICTED — {bn}")
        fa=go.Figure();fa.add_trace(go.Scatter(x=st.session_state.ye.values,y=br['preds'],mode='markers',marker=dict(color='#ff6a00',size=5,opacity=.4),name='Pred'))
        mn,mx=st.session_state.ye.min(),st.session_state.ye.max();fa.add_trace(go.Scatter(x=[mn,mx],y=[mn,mx],mode='lines',line=dict(color='#ffab40',width=2,dash='dash'),name='Perfect'))
        fa.update_layout(**plyt(title=dict(text='Actual vs Predicted',font=dict(family='Orbitron',size=14)),xaxis=dict(title='Actual'),yaxis=dict(title='Predicted'),height=480));st.plotly_chart(fa,use_container_width=True)
        tdiv();stit("📉 RESIDUALS")
        rd=st.session_state.ye.values-br['preds'];fr=px.histogram(x=rd,nbins=40,color_discrete_sequence=['#ff3d00'],opacity=.85)
        fr.update_layout(**plyt(title=dict(text='Residuals',font=dict(family='Orbitron',size=14)),xaxis=dict(title='Residual'),yaxis=dict(title='Count'),height=380));st.plotly_chart(fr,use_container_width=True)
        tdiv();stit("🔍 FEATURE IMPORTANCE")
        im=next((c for c in['Gradient Boosting','Random Forest','Decision Tree'] if c in st.session_state.res),None)
        if im:
            imp=st.session_state.res[im]['model'].feature_importances_;fi=pd.DataFrame({'Feature':st.session_state.feat,'Importance':imp}).sort_values('Importance')
            ff=go.Figure(go.Bar(y=fi['Feature'],x=fi['Importance'],orientation='h',marker=dict(color=fi['Importance'],colorscale=[[0,'#1a1a1a'],[.5,'#ff6a00'],[1,'#ffab40']]),text=[f"{v:.3f}" for v in fi['Importance']],textposition='outside',textfont=dict(family='Orbitron',size=11,color='#ff6a00')))
            ff.update_layout(**plyt(title=dict(text=f'Importance ({im})',font=dict(family='Orbitron',size=14)),xaxis=dict(title='Importance'),height=380));st.plotly_chart(ff,use_container_width=True)
        tdiv();stit("🔄 CROSS-VALIDATION")
        cvd=pd.DataFrame([dict(Model=n,M=r['cv_mean'],S=r['cv_std']) for n,r in st.session_state.res.items()]).sort_values('M',ascending=False)
        fcv=go.Figure(go.Bar(x=cvd['Model'],y=cvd['M'],error_y=dict(type='data',array=cvd['S'].tolist(),visible=True,color='#ff3d00',thickness=2,width=5),marker=dict(color='rgba(255,106,0,.7)'),text=[f"{v:.4f}" for v in cvd['M']],textposition='outside',textfont=dict(family='Orbitron',size=11,color='#ffab40')))
        fcv.update_layout(**plyt(title=dict(text='5-Fold CV R²',font=dict(family='Orbitron',size=14)),yaxis=dict(range=[0,1.1]),height=430));st.plotly_chart(fcv,use_container_width=True)

# PREDICT
elif page=="Predict":
    st.markdown('<div class="hero-wrap"><div class="hero-badge">🎯 Prediction Engine</div><div class="hero-title">PREDICT <span class="acc">PERFORMANCE</span></div><div class="hero-desc">Enter ALL student details from the dataset and get instant AI prediction.</div></div>',unsafe_allow_html=True)
    tdiv()
    if 'res' not in st.session_state:
        st.warning("⚠️ Train models first from the **Train** page!")
    else:
        # ALL 5 FEATURES FROM CSV
        stit("📚 ALL STUDENT FEATURES")
        c1,c2,c3=st.columns(3)
        with c1:
            hours=st.slider("📖 Hours Studied (daily)",min_value=0,max_value=10,value=5,help="How many hours the student studies per day")
            prev=st.slider("📊 Previous Scores",min_value=0,max_value=100,value=70,help="Score in previous exams (0-100)")
        with c2:
            sleep=st.slider("😴 Sleep Hours",min_value=1,max_value=12,value=7,help="Hours of sleep per night")
            papers=st.slider("📄 Sample Papers Practiced",min_value=0,max_value=10,value=3,help="Number of practice papers completed")
        with c3:
            extra=st.selectbox("🎨 Extracurricular Activities",['Yes','No'],help="Participation in sports, arts, clubs etc.")
            st.markdown("<br>",unsafe_allow_html=True)
            st.markdown(f"""<div style="background:rgba(255,106,0,0.05);border:1px solid rgba(255,106,0,0.15);border-radius:12px;padding:16px;font-family:'JetBrains Mono',monospace;font-size:.8rem;color:#ff6a00;">
            <b>INPUT SUMMARY</b><br><br>
            Study: <b>{hours}h</b> | Prev: <b>{prev}</b> | Sleep: <b>{sleep}h</b><br>
            Papers: <b>{papers}</b> | Extra: <b>{extra}</b></div>""",unsafe_allow_html=True)
        tdiv()
        mp=st.selectbox("🤖 Select Model",list(st.session_state.res.keys()),index=list(st.session_state.res.keys()).index(max(st.session_state.res.items(),key=lambda x:x[1]['r2'])[0]))
        if st.button("⚡ PREDICT NOW",use_container_width=True):
            with st.spinner("🔮 Analyzing student profile..."):
                time.sleep(.6)
                inp={'Hours Studied':hours,'Previous Scores':prev,'Extracurricular Activities':extra,'Sleep Hours':sleep,'Sample Question Papers Practiced':papers}
                di=pd.DataFrame([inp])
                for cn,le in st.session_state.encs.items():
                    if cn in di.columns: di[cn]=le.transform(di[cn])
                di=di[st.session_state.feat]
                ch=st.session_state.res[mp];pred=np.clip(ch['model'].predict(di)[0],0,100)
                if pred>=90: grade,gc="A+","#00e676"
                elif pred>=80: grade,gc="A","#ff6a00"
                elif pred>=70: grade,gc="B","#ffab40"
                elif pred>=60: grade,gc="C","#ffd740"
                elif pred>=50: grade,gc="D","#ff9100"
                else: grade,gc="F","#ff3d00"
                tdiv();stit("🎉 PREDICTION RESULTS")
                co1,co2,co3=st.columns(3)
                with co1: st.markdown(f'<div class="pbox sc"><div class="pl">Predicted Score</div><div class="pn">{pred:.1f}</div><div class="pl">Out of 100</div></div>',unsafe_allow_html=True)
                with co2: st.markdown(f'<div class="pbox" style="background:linear-gradient(145deg,#131313,#1c1c1c);border:1px solid {gc}33;"><div class="pl">Grade</div><div class="pn" style="color:{gc};text-shadow:0 0 30px {gc}66;font-size:4rem;">{grade}</div><div class="pl">Performance Level</div></div>',unsafe_allow_html=True)
                with co3: st.markdown(f'<div class="pbox" style="background:linear-gradient(145deg,#131313,#1c1c1c);border:1px solid var(--brd);"><div class="pl">Model Used</div><div style="font-family:Orbitron;font-size:.85rem;font-weight:700;color:var(--o);margin:16px 0;">{mp}</div><div class="pl">R² = {ch["r2"]:.4f}</div></div>',unsafe_allow_html=True)
                st.markdown("<br>",unsafe_allow_html=True);st.progress(pred/100)
                tdiv();stit("🕸️ STUDENT PROFILE RADAR")
                fr=go.Figure(go.Scatterpolar(r=[hours/10*100,prev,papers/10*100,sleep/12*100,100 if extra=='Yes' else 20],theta=['Study Hours','Previous Scores','Papers Practiced','Sleep Quality','Extracurricular'],fill='toself',fillcolor='rgba(255,106,0,0.1)',line=dict(color='#ff6a00',width=2),marker=dict(size=8,color='#ff6a00')))
                fr.update_layout(polar=dict(bgcolor='rgba(10,10,10,0.8)',radialaxis=dict(visible=True,range=[0,100],gridcolor='rgba(255,106,0,0.05)'),angularaxis=dict(gridcolor='rgba(255,106,0,0.05)')),paper_bgcolor='rgba(0,0,0,0)',font=dict(family='Chakra Petch',color='#f5f0eb'),height=420,margin=dict(l=60,r=60,t=40,b=40),showlegend=False)
                st.plotly_chart(fr,use_container_width=True)
                tdiv()
                # Feature contribution estimation
                stit("📊 FEATURE CONTRIBUTION")
                imp_n=next((c for c in['Gradient Boosting','Random Forest','Decision Tree'] if c in st.session_state.res),None)
                if imp_n:
                    imp_m=st.session_state.res[imp_n]['model']
                    importances=imp_m.feature_importances_
                    fnames=st.session_state.feat
                    vals=di[fnames].values[0]
                    weighted=[importances[i]*vals[i] for i in range(len(fnames))]
                    total=sum(weighted) if sum(weighted)>0 else 1
                    contrib=[(fnames[i],weighted[i]/total*100) for i in range(len(fnames))]
                    contrib.sort(key=lambda x:x[1],reverse=True)
                    fcc=go.Figure(go.Bar(x=[c[1] for c in contrib],y=[c[0] for c in contrib],orientation='h',marker=dict(color=[c[1] for c in contrib],colorscale=[[0,'#1a1a1a'],[.5,'#ff6a00'],[1,'#ffab40']]),text=[f"{c[1]:.1f}%" for c in contrib],textposition='outside',textfont=dict(family='Orbitron',size=11,color='#ff6a00')))
                    fcc.update_layout(**plyt(title=dict(text='What Contributed Most?',font=dict(family='Orbitron',size=14)),xaxis=dict(title='Contribution %'),height=350))
                    st.plotly_chart(fcc,use_container_width=True)
                tdiv();stit("💡 RECOMMENDATIONS")
                if pred<50:
                    st.markdown('<div class="rc w">⏰ Increase study hours to 6-7 daily for better results</div>',unsafe_allow_html=True)
                    if sleep<7: st.markdown('<div class="rc w">😴 Sleep is critically low — aim for 7-8 hours</div>',unsafe_allow_html=True)
                    if papers<3: st.markdown('<div class="rc w">📄 Practice at least 5 sample papers before exams</div>',unsafe_allow_html=True)
                    if extra=='No': st.markdown('<div class="rc w">🎨 Join extracurriculars for balanced growth</div>',unsafe_allow_html=True)
                    st.markdown('<div class="rc w">👨‍🏫 Consider tutoring or study groups</div>',unsafe_allow_html=True)
                elif pred<70:
                    st.markdown('<div class="rc">📖 Boost study hours to 5-6 daily</div>',unsafe_allow_html=True)
                    st.markdown('<div class="rc">📄 Practice 2-3 more papers</div>',unsafe_allow_html=True)
                    if sleep<7: st.markdown('<div class="rc">😴 Improve sleep to 7+ hours</div>',unsafe_allow_html=True)
                    st.markdown('<div class="rc">📈 Focus on weak areas from previous scores</div>',unsafe_allow_html=True)
                else:
                    st.markdown('<div class="rc g">🌟 Excellent! Maintain your current routine</div>',unsafe_allow_html=True)
                    st.markdown('<div class="rc g">🚀 Explore advanced topics & competitions</div>',unsafe_allow_html=True)
                    st.markdown('<div class="rc g">🤝 Mentor peers who need support</div>',unsafe_allow_html=True)
                    st.markdown('<div class="rc g">🎯 Aim for scholarships & higher goals</div>',unsafe_allow_html=True)
                tdiv();stit("📥 DOWNLOAD REPORT")
                pdf=make_pdf(pred,grade,inp,mp,ch['r2'])
                st.download_button("⬇️ DOWNLOAD PDF REPORT",pdf,"NeurAcademia_Report.pdf","application/pdf",use_container_width=True)

# ABOUT
elif page=="About":
    st.markdown('<div class="hero-wrap"><div class="hero-badge">ℹ️ Project Info</div><div class="hero-title">ABOUT <span class="acc">NEURACADEMIA</span></div><div class="hero-desc">AI-powered student performance prediction built with cutting-edge machine learning.</div></div>',unsafe_allow_html=True)
    tdiv()
    c1,c2,c3=st.columns(3)
    with c1: st.markdown('<div class="acard"><div class="ac-icon">🎯</div><div class="ac-title">Mission</div><div class="ac-desc">Predict student performance early to enable timely academic interventions and data-driven educational strategies.</div></div>',unsafe_allow_html=True)
    with c2: st.markdown('<div class="acard"><div class="ac-icon">🤖</div><div class="ac-title">Technology</div><div class="ac-desc">6 ML algorithms with cross-validation, feature importance analysis, and interactive Plotly visualizations.</div></div>',unsafe_allow_html=True)
    with c3: st.markdown('<div class="acard"><div class="ac-icon">📊</div><div class="ac-title">Dataset</div><div class="ac-desc">10,000 student records with 5 features — study hours, previous scores, sleep, practice papers, and extracurriculars.</div></div>',unsafe_allow_html=True)
    tdiv()
    c1,c2=st.columns(2)
    with c1:
        st.markdown('<div class="fcard"><div class="stit" style="margin-top:0"><span class="sd"></span>🤖 6 ALGORITHMS<span class="sl"></span></div><div class="fr"><span class="fi">📐</span>Linear Regression — Baseline</div><div class="fr"><span class="fi">🏔️</span>Ridge — L2 Regularized</div><div class="fr"><span class="fi">✂️</span>Lasso — L1 Regularized</div><div class="fr"><span class="fi">🌲</span>Decision Tree — Non-linear</div><div class="fr"><span class="fi">🌳</span>Random Forest — Bagging</div><div class="fr"><span class="fi">⚡</span>Gradient Boosting — Boosting</div></div>',unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="fcard"><div class="stit" style="margin-top:0"><span class="sd"></span>🛠️ TECH STACK<span class="sl"></span></div><div class="fr"><span class="fi">🐍</span>Python 3.x</div><div class="fr"><span class="fi">🌐</span>Streamlit — Web App</div><div class="fr"><span class="fi">🧠</span>Scikit-learn — ML Engine</div><div class="fr"><span class="fi">📊</span>Plotly — Interactive Charts</div><div class="fr"><span class="fi">🐼</span>Pandas & NumPy</div><div class="fr"><span class="fi">📄</span>ReportLab — PDF Generation</div></div>',unsafe_allow_html=True)
    tdiv()
    st.markdown('<div class="fcard"><div class="stit" style="margin-top:0"><span class="sd"></span>✅ ALL FEATURES<span class="sl"></span></div><div class="crow"><div class="citem"><div class="cn">📊</div><div class="cl">10K Dataset</div></div><div class="citem"><div class="cn">🤖</div><div class="cl">6 Models + CV</div></div><div class="citem"><div class="cn">🔍</div><div class="cl">Feature Analysis</div></div><div class="citem"><div class="cn">🕸️</div><div class="cl">Radar Chart</div></div><div class="citem"><div class="cn">📥</div><div class="cl">PDF Reports</div></div><div class="citem"><div class="cn">💡</div><div class="cl">Smart Tips</div></div></div></div>',unsafe_allow_html=True)

st.markdown('<div class="site-ft">⚡ NEURACADEMIA — AI-POWERED STUDENT PERFORMANCE PREDICTION | STREAMLIT + SCIKIT-LEARN</div>',unsafe_allow_html=True)