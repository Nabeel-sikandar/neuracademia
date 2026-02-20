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

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Chakra+Petch:wght@300;400;500;600;700&family=Orbitron:wght@400;500;600;700;800;900&family=Exo+2:wght@300;400;500;600;700;800;900&family=JetBrains+Mono:wght@400;500;600&display=swap');
:root{--o:#ff6a00;--og:rgba(255,106,0,0.6);--od:rgba(255,106,0,0.15);--am:#ffab40;--r:#ff3d00;
--bg:#0a0a0a;--bg2:#111;--bg3:#161616;--brd:rgba(255,106,0,0.1);--brdh:rgba(255,106,0,0.3);
--t1:#f5f0eb;--t2:#8a8278;--t3:#5a5550;--rad:20px}

html,body,.stApp{background:var(--bg)!important;color:var(--t1);font-family:'Exo 2',sans-serif;scroll-behavior:smooth}

/* ═══ NUKE ALL STREAMLIT DEFAULT SPACING ═══ */
[data-testid="stSidebar"]{display:none!important}
[data-testid="collapsedControl"]{display:none!important}
header[data-testid="stHeader"]{display:none!important;height:0!important;min-height:0!important;max-height:0!important}
.stApp>header{display:none!important;height:0!important}
.stAppHeader{display:none!important;height:0!important}
.stDeployButton{display:none!important}
#MainMenu{display:none!important}
footer{display:none!important}
.block-container{padding-top:0!important;padding-bottom:0!important;max-width:100%!important}
.stApp [data-testid="stAppViewContainer"]{padding-top:0!important;margin-top:0!important}
[data-testid="stAppViewBlockContainer"]{padding-top:0!important;margin-top:0!important}
.stMainBlockContainer{padding-top:0!important;margin-top:0!important}
div[data-testid="stVerticalBlock"]:first-child{gap:0!important}
.element-container:first-child{margin-top:0!important}
div.stMarkdown:first-child{margin-top:0!important}
/* kill ANY streamlit generated class with top padding */
[class*="st-emotion-cache"]{padding-top:0!important;margin-top:0!important}
.stApp [data-testid="stAppViewContainer"]>div:first-child{padding-top:0!important;margin-top:0!important}
/* nuclear: pull everything up to kill ghost header space */
.stApp [data-testid="stAppViewContainer"]{margin-top:-0.5rem!important}
iframe[title="streamlitComponentReadyCheck"]{display:none!important;height:0!important}
.reportview-container .main .block-container{padding-top:0!important}

/* ═══ SMOOTH SCROLL ═══ */
*{scroll-behavior:smooth}

/* ═══ ANIMATED BG — ENHANCED ═══ */
.stApp::before{content:'';position:fixed;inset:0;
background:linear-gradient(rgba(255,106,0,0.012) 1px,transparent 1px),
linear-gradient(90deg,rgba(255,106,0,0.012) 1px,transparent 1px),
radial-gradient(ellipse at 0% 0%,rgba(255,106,0,0.06) 0%,transparent 40%),
radial-gradient(ellipse at 100% 100%,rgba(255,60,0,0.035) 0%,transparent 40%),
radial-gradient(ellipse at 50% 50%,rgba(255,106,0,0.02) 0%,transparent 30%);
background-size:80px 80px,80px 80px,100% 100%,100% 100%,100% 100%;z-index:0;pointer-events:none;
animation:gp 10s ease-in-out infinite}
@keyframes gp{0%,100%{opacity:1}50%{opacity:.5}}

/* ═══ SCANLINE OVERLAY ═══ */
.scanlines{position:fixed;inset:0;z-index:0;pointer-events:none;
background:repeating-linear-gradient(0deg,transparent,transparent 2px,rgba(255,106,0,0.008) 2px,rgba(255,106,0,0.008) 4px);
animation:scanMove 8s linear infinite}
@keyframes scanMove{0%{transform:translateY(0)}100%{transform:translateY(4px)}}

/* ═══ HORIZONTAL LASER LINE ═══ */
.laser-line{position:fixed;left:0;right:0;height:1px;z-index:0;pointer-events:none;
background:linear-gradient(90deg,transparent 0%,rgba(255,106,0,0.3) 20%,rgba(255,106,0,0.5) 50%,rgba(255,106,0,0.3) 80%,transparent 100%);
animation:laserScan 12s ease-in-out infinite;filter:blur(0.5px);
box-shadow:0 0 8px rgba(255,106,0,0.15),0 0 20px rgba(255,106,0,0.05)}
@keyframes laserScan{0%{top:-2px;opacity:0}5%{opacity:1}95%{opacity:1}100%{top:100%;opacity:0}}

/* ═══ CORNER GLOW ACCENTS ═══ */
.corner-glow-tl,.corner-glow-br{position:fixed;width:200px;height:200px;z-index:0;pointer-events:none;border-radius:50%;filter:blur(60px)}
.corner-glow-tl{top:-50px;left:-50px;background:rgba(255,106,0,0.08);animation:cGlow 6s ease-in-out infinite}
.corner-glow-br{bottom:-50px;right:-50px;background:rgba(255,60,0,0.06);animation:cGlow 6s ease-in-out infinite 3s}
@keyframes cGlow{0%,100%{opacity:.5;transform:scale(1)}50%{opacity:1;transform:scale(1.3)}}

/* ═══ FLOATING ORBS ═══ */
.orb-container{position:fixed;inset:0;z-index:0;pointer-events:none;overflow:hidden}
.orb{position:absolute;border-radius:50%}
.orb-1{top:-80px;right:-80px;width:500px;height:500px;
background:radial-gradient(circle,rgba(255,106,0,0.07) 0%,transparent 60%);
animation:o1 22s ease-in-out infinite}
.orb-2{bottom:-100px;left:-100px;width:400px;height:400px;
background:radial-gradient(circle,rgba(255,60,0,0.05) 0%,transparent 60%);
animation:o2 28s ease-in-out infinite}
.orb-3{top:40%;left:50%;width:300px;height:300px;
background:radial-gradient(circle,rgba(255,171,64,0.03) 0%,transparent 60%);
animation:o3 18s ease-in-out infinite}
@keyframes o1{0%,100%{transform:translate(0,0) scale(1)}33%{transform:translate(-60px,80px) scale(1.15)}66%{transform:translate(30px,-50px) scale(.9)}}
@keyframes o2{0%,100%{transform:translate(0,0) scale(1)}50%{transform:translate(50px,-60px) scale(1.1)}}
@keyframes o3{0%,100%{transform:translate(0,0) scale(.8)}50%{transform:translate(-40px,40px) scale(1.2)}}
.orb-4{top:20%;right:30%;width:250px;height:250px;
background:radial-gradient(circle,rgba(255,140,0,0.04) 0%,transparent 60%);
animation:o4 30s ease-in-out infinite}
@keyframes o4{0%,100%{transform:translate(0,0) scale(1) rotate(0deg)}33%{transform:translate(60px,-30px) scale(.85) rotate(120deg)}66%{transform:translate(-40px,50px) scale(1.15) rotate(240deg)}}

/* ═══ PARTICLES ═══ */
.ptc-wrap{position:fixed;inset:0;z-index:0;pointer-events:none;overflow:hidden}
.ptc{position:absolute;width:2px;height:2px;background:var(--o);border-radius:50%}
.ptc:nth-child(1){top:20%;left:8%;animation:pfl 14s linear infinite}
.ptc:nth-child(2){top:50%;left:88%;animation:pfl 20s linear infinite 2s}
.ptc:nth-child(3){top:70%;left:25%;animation:pfl 16s linear infinite 4s}
.ptc:nth-child(4){top:30%;left:65%;animation:pfl 22s linear infinite 1s}
.ptc:nth-child(5){top:55%;left:45%;animation:pfl 18s linear infinite 3s}
.ptc:nth-child(6){top:80%;left:72%;animation:pfl 15s linear infinite 5s}
.ptc:nth-child(7){top:10%;left:35%;animation:pfl 19s linear infinite 6s}
.ptc:nth-child(8){top:65%;left:55%;animation:pfl 17s linear infinite 7s}
.ptc:nth-child(9){top:40%;left:15%;animation:pfl2 16s linear infinite 2s;width:3px;height:3px}
.ptc:nth-child(10){top:75%;left:60%;animation:pfl2 21s linear infinite 4s;width:3px;height:3px}
.ptc:nth-child(11){top:15%;left:78%;animation:pfl2 13s linear infinite 1s;width:4px;height:4px;opacity:.08}
.ptc:nth-child(12){top:90%;left:40%;animation:pfl2 18s linear infinite 3s;width:4px;height:4px;opacity:.08}
@keyframes pfl{0%{transform:translateY(0) scale(1);opacity:.12}40%{opacity:.4}70%{opacity:.2}100%{transform:translateY(-300px) scale(.3);opacity:0}}
@keyframes pfl2{0%{transform:translateY(0) translateX(0) scale(1);opacity:.08}30%{transform:translateY(-80px) translateX(20px);opacity:.3}60%{transform:translateY(-180px) translateX(-15px);opacity:.15}100%{transform:translateY(-350px) translateX(10px) scale(.2);opacity:0}}

::-webkit-scrollbar{width:4px}::-webkit-scrollbar-track{background:transparent}
::-webkit-scrollbar-thumb{background:var(--o);border-radius:4px}

/* ═══ BRAND BAR ═══ */
.brand-bar{background:rgba(8,8,8,0.97);backdrop-filter:blur(40px);-webkit-backdrop-filter:blur(40px);
border-bottom:1px solid var(--brd);padding:10px 24px;display:flex;align-items:center;
justify-content:space-between;position:relative;z-index:999;margin:0!important;
animation:bbSlide .6s cubic-bezier(.23,1,.32,1) both}
@keyframes bbSlide{from{opacity:0;transform:translateY(-20px)}to{opacity:1;transform:translateY(0)}}
.brand-name{font-family:'Orbitron',sans-serif;font-size:clamp(1rem,2vw,1.15rem);font-weight:800;
color:var(--o);text-shadow:0 0 15px var(--og);letter-spacing:2px;display:flex;align-items:center;gap:8px}
.brand-name .bicon{font-size:1.2rem;animation:bpulse 2s ease-in-out infinite}
@keyframes bpulse{0%,100%{filter:drop-shadow(0 0 4px rgba(255,106,0,.3))}50%{filter:drop-shadow(0 0 14px rgba(255,106,0,.7))}}
.brand-tag{font-family:'JetBrains Mono',monospace;font-size:clamp(.55rem,1vw,.65rem);color:var(--t3);
letter-spacing:2px;text-transform:uppercase;background:rgba(255,106,0,.05);border:1px solid rgba(255,106,0,.08);
border-radius:20px;padding:4px 14px}

/* ═══ HERO ═══ */
.hero-wrap{text-align:center;padding:clamp(30px,5vw,55px) 16px clamp(15px,3vw,25px);perspective:1000px}
.hero-badge{display:inline-block;background:var(--od);border:1px solid rgba(255,106,0,0.2);border-radius:50px;
padding:7px 24px;font-family:'JetBrains Mono',monospace;font-size:clamp(.6rem,1.2vw,.72rem);color:var(--o);
letter-spacing:3px;text-transform:uppercase;margin-bottom:18px;animation:bp 3s ease-in-out infinite}
@keyframes bp{0%,100%{box-shadow:0 0 10px rgba(255,106,0,.06)}50%{box-shadow:0 0 25px rgba(255,106,0,.18)}}
.hero-title{font-family:'Orbitron',sans-serif;font-size:clamp(1.8rem,5vw,3.8rem);font-weight:900;
text-transform:uppercase;letter-spacing:clamp(-1px,0vw,0px);line-height:1.08;margin-bottom:14px;
color:var(--t1);animation:hs .8s cubic-bezier(.23,1,.32,1) both}
.hero-title .acc{color:var(--o);text-shadow:0 0 25px var(--og),0 0 50px rgba(255,106,0,.12);
animation:accGlow 4s ease-in-out infinite}
@keyframes accGlow{0%,100%{text-shadow:0 0 25px var(--og),0 0 50px rgba(255,106,0,.12)}50%{text-shadow:0 0 40px var(--og),0 0 80px rgba(255,106,0,.2)}}
@keyframes hs{from{opacity:0;transform:translateY(25px) rotateX(12deg)}to{opacity:1;transform:translateY(0) rotateX(0)}}
.hero-desc{font-size:clamp(.85rem,1.8vw,1.05rem);color:var(--t2);max-width:600px;margin:0 auto 25px;
line-height:1.7;animation:fu .8s ease .3s both}
@keyframes fu{from{opacity:0;transform:translateY(15px)}to{opacity:1;transform:translateY(0)}}

/* ═══ STAGGER CHILDREN ═══ */
.stagger > *{animation:stIn .6s cubic-bezier(.23,1,.32,1) both}
.stagger > *:nth-child(1){animation-delay:.05s}
.stagger > *:nth-child(2){animation-delay:.12s}
.stagger > *:nth-child(3){animation-delay:.19s}
.stagger > *:nth-child(4){animation-delay:.26s}
.stagger > *:nth-child(5){animation-delay:.33s}
@keyframes stIn{from{opacity:0;transform:translateY(20px)}to{opacity:1;transform:translateY(0)}}

/* ═══ FLOAT CARD ═══ */
.fcard{background:linear-gradient(145deg,var(--bg2),var(--bg3));border:1px solid var(--brd);
border-radius:var(--rad);padding:clamp(20px,3vw,30px) clamp(16px,2.5vw,26px);margin:12px 0;
position:relative;overflow:hidden;transition:all .5s cubic-bezier(.23,1,.32,1);transform-style:preserve-3d}
.fcard::before{content:'';position:absolute;top:0;left:-100%;width:100%;height:2px;
background:linear-gradient(90deg,transparent,var(--o),transparent);transition:left .6s ease}
.fcard:hover::before{left:100%}
.fcard:hover{transform:perspective(800px) rotateY(-1deg) rotateX(1deg) translateY(-8px);
border-color:var(--brdh);box-shadow:0 30px 60px rgba(0,0,0,.4),0 0 35px rgba(255,106,0,.05)}

/* ═══ METRIC BLOCK ═══ */
.mblk{background:linear-gradient(145deg,#131313,#1a1a1a);border:1px solid var(--brd);border-radius:16px;
padding:clamp(18px,3vw,26px) clamp(12px,2vw,18px);text-align:center;position:relative;overflow:hidden;
transition:all .5s cubic-bezier(.23,1,.32,1);transform-style:preserve-3d}
.mblk::before{content:'';position:absolute;bottom:0;left:30%;right:30%;height:3px;background:var(--o);
border-radius:3px 3px 0 0;box-shadow:0 0 12px var(--og);opacity:0;transition:all .4s}
.mblk::after{content:'';position:absolute;inset:0;background:radial-gradient(circle at 50% 0%,rgba(255,106,0,.03),transparent 70%);
opacity:0;transition:opacity .4s}
.mblk:hover{transform:perspective(600px) rotateX(-3deg) translateY(-10px) scale(1.02);
border-color:var(--brdh);box-shadow:0 25px 50px rgba(0,0,0,.35),0 0 25px rgba(255,106,0,.06)}
.mblk:hover::before{opacity:1;left:10%;right:10%}
.mblk:hover::after{opacity:1}
.mblk .mi{font-size:clamp(1.4rem,2.5vw,1.8rem);margin-bottom:8px;filter:drop-shadow(0 0 6px rgba(255,106,0,.25));
transition:transform .3s ease}
.mblk:hover .mi{transform:scale(1.15) rotate(-5deg)}
.mblk .mv{font-family:'Orbitron',sans-serif;font-size:clamp(1.3rem,3vw,2rem);font-weight:800;
color:var(--o);text-shadow:0 0 18px rgba(255,106,0,.25);margin:4px 0;
transition:text-shadow .3s ease}
.mblk:hover .mv{text-shadow:0 0 30px rgba(255,106,0,.4)}
.mblk .ml{font-family:'Chakra Petch',sans-serif;font-size:clamp(.6rem,1.2vw,.72rem);color:var(--t2);
text-transform:uppercase;letter-spacing:clamp(1px,0.3vw,2px);font-weight:500}

/* ═══ SECTION TITLE ═══ */
.stit{font-family:'Orbitron',sans-serif;font-size:clamp(.8rem,1.8vw,1.1rem);font-weight:700;color:var(--t1);
text-transform:uppercase;letter-spacing:clamp(1px,.4vw,3px);margin:clamp(25px,4vw,35px) 0 16px;
display:flex;align-items:center;gap:12px}
.stit .sd{width:6px;height:6px;background:var(--o);border-radius:50%;box-shadow:0 0 10px var(--og);
animation:db 2s ease-in-out infinite;flex-shrink:0}
@keyframes db{0%,100%{opacity:1;box-shadow:0 0 10px var(--og)}50%{opacity:.3;box-shadow:0 0 3px var(--og)}}
.stit .sl{flex:1;height:1px;background:linear-gradient(90deg,var(--brd),transparent)}

/* ═══ TECH DIVIDER ═══ */
.tdiv{height:1px;margin:clamp(25px,4vw,38px) 0;background:linear-gradient(90deg,transparent,rgba(255,106,0,.18),rgba(255,106,0,.05),transparent);position:relative}
.tdiv::before{content:'◆';position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);
color:var(--o);font-size:6px;text-shadow:0 0 6px var(--og);animation:ddGlow 3s ease-in-out infinite}
@keyframes ddGlow{0%,100%{opacity:.5}50%{opacity:1;text-shadow:0 0 12px var(--og)}}

/* ═══ BUTTONS ═══ */
.stButton>button{background:linear-gradient(135deg,var(--o),#ff8c00)!important;color:#0a0a0a!important;
border:none!important;border-radius:14px!important;padding:clamp(10px,2vw,14px) clamp(20px,4vw,36px)!important;
font-family:'Chakra Petch',sans-serif!important;font-weight:700!important;
font-size:clamp(.8rem,1.5vw,.9rem)!important;letter-spacing:2px!important;text-transform:uppercase!important;
transition:all .4s cubic-bezier(.23,1,.32,1)!important;box-shadow:0 8px 25px rgba(255,106,0,.3)!important;
position:relative!important;overflow:hidden!important}
.stButton>button::after{content:'';position:absolute;top:-50%;left:-50%;width:200%;height:200%;
background:radial-gradient(circle,rgba(255,255,255,.15),transparent 60%);opacity:0;
transition:opacity .4s!important}
.stButton>button:hover{transform:translateY(-4px) scale(1.03)!important;
box-shadow:0 15px 40px rgba(255,106,0,.4),0 0 20px rgba(255,106,0,.12)!important}
.stButton>button:hover::after{opacity:1!important}
.stDownloadButton>button{background:linear-gradient(135deg,var(--o),#ff8c00)!important;color:#0a0a0a!important;
border:none!important;border-radius:14px!important;padding:clamp(10px,2vw,14px) clamp(20px,4vw,36px)!important;
font-family:'Chakra Petch',sans-serif!important;font-weight:700!important;
font-size:clamp(.8rem,1.5vw,.9rem)!important;letter-spacing:2px!important;text-transform:uppercase!important;
transition:all .4s ease!important;box-shadow:0 6px 20px rgba(255,106,0,.25)!important}
.stDownloadButton>button:hover{transform:translateY(-3px)!important;box-shadow:0 12px 30px rgba(255,106,0,.35)!important}

/* ═══ PREDICTION ═══ */
.pbox{text-align:center;padding:clamp(28px,5vw,42px) clamp(14px,2vw,22px);border-radius:var(--rad);
position:relative;overflow:hidden;transition:all .5s ease;transform-style:preserve-3d}
.pbox:hover{transform:perspective(600px) rotateX(-2deg) translateY(-5px)}
.pbox.sc{background:linear-gradient(145deg,#131313,#1c1c1c);border:1px solid rgba(255,106,0,.18);
box-shadow:0 0 35px rgba(255,106,0,.05),inset 0 0 25px rgba(255,106,0,.02)}
.pbox.sc::after{content:'';position:absolute;inset:0;border-radius:var(--rad);
background:radial-gradient(circle at 50% 30%,rgba(255,106,0,.04),transparent 60%);pointer-events:none}
.pn{font-family:'Orbitron',sans-serif;font-size:clamp(2.8rem,7vw,4.8rem);font-weight:900;color:var(--o);
text-shadow:0 0 30px var(--og),0 0 60px rgba(255,106,0,.15);line-height:1;margin:10px 0;
animation:nr 1s cubic-bezier(.23,1,.32,1) both}
@keyframes nr{from{opacity:0;transform:scale(.3) rotateX(25deg);filter:blur(12px)}to{opacity:1;transform:scale(1) rotateX(0);filter:blur(0)}}
.pl{font-family:'Chakra Petch',sans-serif;font-size:clamp(.65rem,1.2vw,.8rem);color:var(--t2);
text-transform:uppercase;letter-spacing:clamp(2px,.5vw,4px);font-weight:500}

/* ═══ BEST BANNER ═══ */
.bban{background:linear-gradient(90deg,transparent,var(--od),transparent);border:1px solid var(--brd);
border-radius:16px;padding:clamp(12px,2.5vw,18px) clamp(16px,3vw,28px);text-align:center;
font-family:'Orbitron',sans-serif;font-size:clamp(.7rem,1.3vw,.9rem);color:var(--t1);letter-spacing:2px;
margin:20px 0;animation:sg 3s ease-in-out infinite}
@keyframes sg{0%,100%{box-shadow:0 0 8px rgba(255,106,0,.04)}50%{box-shadow:0 0 22px rgba(255,106,0,.1)}}
.bban .bn{color:var(--o);font-weight:700}.bban .bs{color:var(--am)}

/* ═══ REC CARDS ═══ */
.rc{background:linear-gradient(145deg,#121212,#181818);border-left:3px solid var(--o);border-radius:0 14px 14px 0;
padding:clamp(10px,2vw,15px) clamp(14px,2vw,18px);margin:8px 0;font-family:'Exo 2',sans-serif;
font-size:clamp(.85rem,1.5vw,.95rem);color:var(--t1);
transition:all .4s cubic-bezier(.23,1,.32,1);animation:re .5s ease both}
.rc:nth-child(2){animation-delay:.07s}.rc:nth-child(3){animation-delay:.14s}
.rc:nth-child(4){animation-delay:.21s}.rc:nth-child(5){animation-delay:.28s}
@keyframes re{from{opacity:0;transform:translateX(-25px)}to{opacity:1;transform:translateX(0)}}
.rc:hover{transform:translateX(8px);background:linear-gradient(145deg,#181818,#1e1e1e);
box-shadow:-3px 0 12px rgba(255,106,0,.08)}
.rc.w{border-left-color:var(--r)}.rc.g{border-left-color:#00e676}

/* ═══ FEAT ROW ═══ */
.fr{display:flex;align-items:center;gap:12px;padding:11px 0;font-family:'Chakra Petch',sans-serif;
font-size:clamp(.85rem,1.5vw,.95rem);color:var(--t1);border-bottom:1px solid rgba(255,106,0,.04);
transition:all .3s}
.fr:hover{padding-left:10px;color:var(--o)}.fr .fi{font-size:1.1rem;min-width:24px}

/* ═══ COUNTER ROW ═══ */
.crow{display:flex;justify-content:center;gap:clamp(8px,1.5vw,16px);margin:20px 0;flex-wrap:wrap}
.citem{text-align:center;padding:clamp(12px,2vw,16px) clamp(14px,2vw,22px);border:1px solid var(--brd);
border-radius:14px;background:linear-gradient(145deg,#111,#171717);min-width:clamp(80px,15vw,120px);
flex:1;max-width:180px;transition:all .4s ease;transform-style:preserve-3d}
.citem:hover{transform:perspective(500px) rotateX(-4deg) translateY(-6px);
box-shadow:0 15px 30px rgba(0,0,0,.3);border-color:var(--brdh)}
.citem .cn{font-family:'Orbitron',sans-serif;font-size:clamp(1rem,2.5vw,1.6rem);
font-weight:800;color:var(--o);text-shadow:0 0 12px rgba(255,106,0,.18)}
.citem .cl{font-family:'Chakra Petch',sans-serif;font-size:clamp(.5rem,1vw,.65rem);color:var(--t2);
text-transform:uppercase;letter-spacing:clamp(1px,.3vw,2px);margin-top:4px}

/* ═══ STAT CHIP ═══ */
.schip{display:inline-block;background:var(--od);border:1px solid rgba(255,106,0,.15);border-radius:10px;
padding:5px clamp(10px,1.5vw,14px);font-family:'JetBrains Mono',monospace;
font-size:clamp(.65rem,1.2vw,.78rem);color:var(--o);margin:3px}

/* ═══ FEATURE HIGHLIGHT CARDS ═══ */
.fhcard{background:linear-gradient(145deg,#111,#171717);border:1px solid var(--brd);border-radius:16px;
padding:clamp(18px,2.5vw,24px) clamp(14px,2vw,18px);text-align:center;
transition:all .5s cubic-bezier(.23,1,.32,1);transform-style:preserve-3d;height:100%;
position:relative;overflow:hidden}
.fhcard::after{content:'';position:absolute;top:0;left:0;right:0;bottom:0;
background:linear-gradient(180deg,rgba(255,106,0,.03),transparent 40%);opacity:0;transition:opacity .4s}
.fhcard:hover{transform:perspective(500px) rotateX(-3deg) translateY(-8px);border-color:var(--brdh);
box-shadow:0 20px 40px rgba(0,0,0,.3),0 0 20px rgba(255,106,0,.04)}
.fhcard:hover::after{opacity:1}
.fhcard .fhi{font-size:clamp(1.5rem,3vw,2rem);margin-bottom:10px;
filter:drop-shadow(0 0 8px rgba(255,106,0,.2));transition:transform .4s ease}
.fhcard:hover .fhi{transform:scale(1.2) translateY(-4px)}
.fhcard .fht{font-family:'Orbitron',sans-serif;font-size:clamp(.6rem,1.2vw,.75rem);font-weight:700;
color:var(--o);letter-spacing:2px;text-transform:uppercase;margin-bottom:8px}
.fhcard .fhd{font-family:'Exo 2',sans-serif;font-size:clamp(.75rem,1.3vw,.85rem);color:var(--t2);line-height:1.5}

/* ═══ PROCESS STEPS ═══ */
.pstep{display:flex;align-items:flex-start;gap:clamp(12px,2vw,18px);padding:clamp(14px,2vw,18px) 0;
border-bottom:1px solid rgba(255,106,0,.04);transition:all .3s ease}
.pstep:hover{padding-left:6px}
.pstep .psn{font-family:'Orbitron',sans-serif;font-size:clamp(1rem,2vw,1.3rem);font-weight:900;
color:var(--o);min-width:clamp(28px,4vw,35px);text-shadow:0 0 10px rgba(255,106,0,.2);
transition:transform .3s ease}
.pstep:hover .psn{transform:scale(1.15)}
.pstep .pst{font-family:'Chakra Petch',sans-serif;font-size:clamp(.88rem,1.5vw,1rem);font-weight:600;color:var(--t1);margin-bottom:4px}
.pstep .psd{font-family:'Exo 2',sans-serif;font-size:clamp(.78rem,1.3vw,.88rem);color:var(--t2);line-height:1.5}

/* ═══ ABOUT CARDS ═══ */
.acard{background:linear-gradient(145deg,#111,#171717);border:1px solid var(--brd);border-radius:var(--rad);
padding:clamp(22px,3vw,30px) clamp(16px,2.5vw,24px);text-align:center;
transition:all .5s cubic-bezier(.23,1,.32,1);transform-style:preserve-3d;height:100%}
.acard:hover{transform:perspective(600px) rotateY(-2deg) translateY(-6px);border-color:var(--brdh);
box-shadow:0 25px 50px rgba(0,0,0,.35),0 0 25px rgba(255,106,0,.04)}
.acard .aci{font-size:clamp(1.6rem,3vw,2.2rem);margin-bottom:10px;transition:transform .4s ease}
.acard:hover .aci{transform:scale(1.15) rotate(-5deg)}
.acard .act{font-family:'Orbitron',sans-serif;font-size:clamp(.7rem,1.2vw,.85rem);font-weight:700;
color:var(--o);letter-spacing:2px;margin-bottom:8px}
.acard .acd{font-family:'Exo 2',sans-serif;font-size:clamp(.8rem,1.3vw,.9rem);color:var(--t2);line-height:1.6}

/* ═══ MISC ═══ */
.stSlider>div>div>div{background:linear-gradient(90deg,var(--o),var(--am))!important}
.stSlider label,.stSelectbox label{font-family:'Chakra Petch',sans-serif!important;color:var(--t1)!important;font-weight:500!important}
[data-testid="stDataFrame"]{border:1px solid var(--brd);border-radius:14px;overflow:hidden}
.stProgress>div>div>div{background:linear-gradient(90deg,var(--r),var(--o),var(--am))!important;
border-radius:10px;box-shadow:0 0 15px rgba(255,106,0,.25);animation:progGlow 2s ease-in-out infinite}
@keyframes progGlow{0%,100%{box-shadow:0 0 15px rgba(255,106,0,.2)}50%{box-shadow:0 0 25px rgba(255,106,0,.4)}}
h1,h2,h3{font-family:'Orbitron',sans-serif!important;color:var(--t1)!important}
h4,h5,h6{font-family:'Chakra Petch',sans-serif!important;color:var(--t1)!important}
.stAlert{border-radius:14px!important}
.js-plotly-plot .plotly .main-svg{background:transparent!important}
.sft{text-align:center;padding:20px 0 12px;font-family:'JetBrains Mono',monospace;
font-size:clamp(.6rem,1vw,.72rem);color:var(--t3);letter-spacing:1px;border-top:1px solid var(--brd);margin-top:40px}

/* ═══ MOBILE ═══ */
@media(max-width:768px){
    .brand-bar{padding:8px 14px}
    .fcard{border-radius:14px;margin:8px 0}
    .crow{gap:6px}
}
@media(max-width:480px){
    .brand-bar{padding:7px 12px}
    .brand-tag{display:none}
}
</style>
""", unsafe_allow_html=True)

# Decorative elements
st.markdown("""
<div class="orb-container"><div class="orb orb-1"></div><div class="orb orb-2"></div><div class="orb orb-3"></div><div class="orb orb-4"></div></div>
<div class="ptc-wrap"><div class="ptc"></div><div class="ptc"></div><div class="ptc"></div><div class="ptc"></div><div class="ptc"></div><div class="ptc"></div><div class="ptc"></div><div class="ptc"></div><div class="ptc"></div><div class="ptc"></div><div class="ptc"></div><div class="ptc"></div></div>
<div class="scanlines"></div>
<div class="laser-line"></div>
<div class="corner-glow-tl"></div>
<div class="corner-glow-br"></div>
""", unsafe_allow_html=True)

# ════════════════════════════════
# HELPERS
# ════════════════════════════════
def tdiv(): st.markdown('<div class="tdiv"></div>',unsafe_allow_html=True)
def stit(t): st.markdown(f'<div class="stit"><span class="sd"></span>{t}<span class="sl"></span></div>',unsafe_allow_html=True)
def mblk(i,v,l): return f'<div class="mblk"><div class="mi">{i}</div><div class="mv">{v}</div><div class="ml">{l}</div></div>'
def plyt(**ex):
    b=dict(paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(12,12,12,0.8)',font=dict(family='Chakra Petch,sans-serif',color='#f5f0eb',size=12),margin=dict(l=50,r=30,t=55,b=45),colorway=['#ff6a00','#ffab40','#ff3d00','#ffd740','#ff9100','#ffcc80'])
    bx=dict(gridcolor='rgba(255,106,0,0.04)',zerolinecolor='rgba(255,106,0,0.06)');by=dict(gridcolor='rgba(255,106,0,0.04)',zerolinecolor='rgba(255,106,0,0.06)')
    if 'xaxis' in ex: bx.update(ex.pop('xaxis'))
    if 'yaxis' in ex: by.update(ex.pop('yaxis'))
    b['xaxis']=bx;b['yaxis']=by;b.update(ex);return b

@st.cache_data
def load_data(): return pd.read_csv("StudentPerformance.csv")
def preprocess(df):
    dp=df.copy();encs={}
    for c in dp.select_dtypes(include='object').columns: le=LabelEncoder();dp[c]=le.fit_transform(dp[c].astype(str));encs[c]=le
    return dp,encs
def train_all(Xr,yr,Xe,ye):
    ms={'Linear Regression':LinearRegression(),'Ridge':Ridge(alpha=1.0),'Lasso':Lasso(alpha=0.1),'Decision Tree':DecisionTreeRegressor(max_depth=8,random_state=42),'Random Forest':RandomForestRegressor(n_estimators=200,max_depth=10,random_state=42),'Gradient Boosting':GradientBoostingRegressor(n_estimators=200,max_depth=5,learning_rate=0.1,random_state=42)}
    res={}
    for n,m in ms.items():
        m.fit(Xr,yr);yp=m.predict(Xe);cv=cross_val_score(m,Xr,yr,cv=5,scoring='r2')
        res[n]=dict(model=m,rmse=np.sqrt(mean_squared_error(ye,yp)),mae=mean_absolute_error(ye,yp),r2=r2_score(ye,yp),cv_mean=cv.mean(),cv_std=cv.std(),preds=yp)
    return res
def make_pdf(pred,grade,inp,mn,mr2):
    from reportlab.lib.pagesizes import letter;from reportlab.lib import colors;from reportlab.lib.units import inch
    from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,HRFlowable
    from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle;from reportlab.lib.enums import TA_CENTER
    buf=io.BytesIO();doc=SimpleDocTemplate(buf,pagesize=letter,topMargin=40,bottomMargin=40);s=getSampleStyleSheet()
    ts=ParagraphStyle('T',parent=s['Title'],fontSize=22,spaceAfter=4,textColor=colors.HexColor('#1a1a1a'),fontName='Helvetica-Bold')
    ss=ParagraphStyle('S',parent=s['Normal'],fontSize=11,spaceAfter=18,textColor=colors.HexColor('#666'),alignment=TA_CENTER)
    hs=ParagraphStyle('H',parent=s['Heading2'],fontSize=14,spaceAfter=10,textColor=colors.HexColor('#ff6a00'),fontName='Helvetica-Bold')
    bs=ParagraphStyle('B',parent=s['Normal'],fontSize=11,spaceAfter=8,leading=16,textColor=colors.HexColor('#333'))
    story=[Paragraph("NeurAcademia — Report",ts),Paragraph("AI Prediction",ss),HRFlowable(width="100%",thickness=2,color=colors.HexColor('#ff6a00')),Spacer(1,18),Paragraph("Details",hs)]
    td=[["Feature","Value"]]+[[k,str(v)] for k,v in inp.items()]
    t=Table(td,colWidths=[3*inch,3*inch]);t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#ff6a00')),('TEXTCOLOR',(0,0),(-1,0),colors.white),('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),('FONTSIZE',(0,0),(-1,-1),11),('ALIGN',(0,0),(-1,-1),'CENTER'),('GRID',(0,0),(-1,-1),.5,colors.HexColor('#ddd')),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#fafafa'),colors.white]),('TOPPADDING',(0,0),(-1,-1),8),('BOTTOMPADDING',(0,0),(-1,-1),8)]))
    story+=[t,Spacer(1,18),Paragraph("Results",hs)]
    pd2=[["Score",f"{pred:.1f}/100"],["Grade",grade],["Model",mn],[u"R\u00b2",f"{mr2:.2%}"]]
    t2=Table(pd2,colWidths=[3*inch,3*inch]);t2.setStyle(TableStyle([('FONTSIZE',(0,0),(-1,-1),12),('FONTNAME',(0,0),(0,-1),'Helvetica-Bold'),('ALIGN',(0,0),(-1,-1),'CENTER'),('GRID',(0,0),(-1,-1),.5,colors.HexColor('#ddd')),('TOPPADDING',(0,0),(-1,-1),10),('BOTTOMPADDING',(0,0),(-1,-1),10),('BACKGROUND',(0,0),(-1,-1),colors.HexColor('#fff8f0'))]))
    story+=[t2,Spacer(1,22),Paragraph("Tips",hs)]
    recs=["Study 6-7hrs.","Sleep 7-8hrs.","Practice 5+ papers."] if pred<50 else(["Aim 5-6hrs study.","Sleep 7+hrs."] if pred<70 else ["Great!","Advanced topics."])
    for r in recs: story.append(Paragraph(f"\u2022 {r}",bs))
    story+=[Spacer(1,28),Paragraph("NeurAcademia",ParagraphStyle('F',parent=s['Normal'],fontSize=9,textColor=colors.HexColor('#999'),alignment=TA_CENTER))]
    doc.build(story);buf.seek(0);return buf.getvalue()

# ════════════════════════════════
# NAV
# ════════════════════════════════
df=load_data();pi=df['Performance Index']
st.markdown('<div class="brand-bar"><div class="brand-name"><span class="bicon">⚡</span>NEURACADEMIA</div><div class="brand-tag">v2.0 • AI Engine</div></div>',unsafe_allow_html=True)
page=option_menu(None,["Home","Explore","Train","Predict","About"],icons=["house-fill","bar-chart-fill","robot","bullseye","info-circle-fill"],default_index=0,orientation="horizontal",styles={"container":{"padding":"3px 6px","background":"rgba(8,8,8,0.97)","backdrop-filter":"blur(30px)","border-bottom":"1px solid rgba(255,106,0,0.06)","margin":"0"},"icon":{"color":"#ff6a00","font-size":"12px"},"nav-link":{"font-family":"'Chakra Petch',sans-serif","font-size":"clamp(11px,1.5vw,13px)","font-weight":"600","color":"#8a8278","text-transform":"uppercase","letter-spacing":"1.5px","padding":"8px clamp(8px,2vw,18px)","border-radius":"10px","margin":"0 2px","--hover-color":"rgba(255,106,0,0.06)"},"nav-link-selected":{"background":"rgba(255,106,0,0.1)","color":"#ff6a00","border":"1px solid rgba(255,106,0,0.15)"}})

# ════════════════════════════════
# PAGES
# ════════════════════════════════
if page=="Home":
    st.markdown("""<div class="hero-wrap"><div class="hero-badge">⚡ AI-Powered Analytics Engine</div><div class="hero-title">SMART <span class="acc">PREDICTION</span><br>FOR TOMORROW</div><div class="hero-desc">Shaping academic futures with machine learning — analyzing study habits, sleep patterns, and activities to predict performance with 98%+ accuracy.</div></div>""",unsafe_allow_html=True)
    tdiv()
    c1,c2,c3,c4=st.columns(4)
    with c1: st.markdown(mblk("👥",f"{len(df):,}","Students"),unsafe_allow_html=True)
    with c2: st.markdown(mblk("📊",f"{pi.mean():.1f}","Avg Score"),unsafe_allow_html=True)
    with c3: st.markdown(mblk("📐",f"{len(df.columns)-1}","Features"),unsafe_allow_html=True)
    with c4: st.markdown(mblk("🏆",f"{pi.max():.1f}","Top Score"),unsafe_allow_html=True)
    tdiv()
    st.markdown(f'<div class="crow"><div class="citem"><div class="cn">10K+</div><div class="cl">Data Points</div></div><div class="citem"><div class="cn">6</div><div class="cl">ML Models</div></div><div class="citem"><div class="cn">98%</div><div class="cl">Accuracy</div></div><div class="citem"><div class="cn">5</div><div class="cl">Features</div></div><div class="citem"><div class="cn">PDF</div><div class="cl">Reports</div></div></div>',unsafe_allow_html=True)
    tdiv();stit("⚡ KEY CAPABILITIES")
    c1,c2,c3,c4=st.columns(4)
    with c1: st.markdown('<div class="fhcard"><div class="fhi">🤖</div><div class="fht">6 ML Models</div><div class="fhd">Train & compare Linear, Ridge, Lasso, Decision Tree, Random Forest, Gradient Boosting</div></div>',unsafe_allow_html=True)
    with c2: st.markdown('<div class="fhcard"><div class="fhi">🔍</div><div class="fht">Deep Analysis</div><div class="fhd">Correlation heatmaps, box plots, violin charts, scatter analysis & feature importance</div></div>',unsafe_allow_html=True)
    with c3: st.markdown('<div class="fhcard"><div class="fhi">🎯</div><div class="fht">Smart Predict</div><div class="fhd">Enter student details and get instant AI prediction with grade classification</div></div>',unsafe_allow_html=True)
    with c4: st.markdown('<div class="fhcard"><div class="fhi">📄</div><div class="fht">PDF Reports</div><div class="fhd">Download detailed prediction reports with personalized recommendations</div></div>',unsafe_allow_html=True)
    tdiv();stit("🔄 HOW IT WORKS")
    st.markdown('<div class="fcard"><div class="pstep"><div class="psn">01</div><div><div class="pst">Data Collection</div><div class="psd">Load 10,000 student records with 5 key features.</div></div></div><div class="pstep"><div class="psn">02</div><div><div class="pst">Preprocessing</div><div class="psd">Encode categorical variables, split 80/20 for validation.</div></div></div><div class="pstep"><div class="psn">03</div><div><div class="pst">Model Training</div><div class="psd">Train 6 ML algorithms with 5-fold cross-validation.</div></div></div><div class="pstep"><div class="psn">04</div><div><div class="pst">Prediction & Report</div><div class="psd">Input details → instant prediction → download PDF report.</div></div></div></div>',unsafe_allow_html=True)
    tdiv();stit("📋 DATASET PREVIEW")
    st.dataframe(df.head(15),use_container_width=True,height=420)
    tdiv();stit("📊 PERFORMANCE DISTRIBUTION")
    fig=px.histogram(df,x='Performance Index',nbins=40,color_discrete_sequence=['#ff6a00'],opacity=.85);fig.update_traces(marker_line_color='rgba(255,106,0,0.3)',marker_line_width=1)
    fig.update_layout(**plyt(title=dict(text='Distribution',font=dict(family='Orbitron',size=14)),xaxis=dict(title='Performance Index'),yaxis=dict(title='Frequency'),bargap=.06,height=420));st.plotly_chart(fig,use_container_width=True)
    tdiv();stit("⚡ QUICK STATS")
    st.markdown(f'<div style="display:flex;flex-wrap:wrap;gap:6px"><span class="schip">Median: {pi.median():.1f}</span><span class="schip">Std: {pi.std():.1f}</span><span class="schip">Q1: {pi.quantile(.25):.1f}</span><span class="schip">Q3: {pi.quantile(.75):.1f}</span><span class="schip">Skew: {pi.skew():.2f}</span><span class="schip">Min: {pi.min():.1f}</span></div>',unsafe_allow_html=True)
elif page=="Explore":
    st.markdown('<div class="hero-wrap"><div class="hero-badge">📊 Deep Analytics</div><div class="hero-title">DATA <span class="acc">EXPLORER</span></div><div class="hero-desc">Uncover hidden patterns in 10,000 student records.</div></div>',unsafe_allow_html=True)
    tdiv();de,_=preprocess(df);nc=df.select_dtypes(include=np.number).columns.tolist()
    stit("🔥 CORRELATION MATRIX");cr=de.corr();fc=px.imshow(cr,text_auto='.2f',color_continuous_scale=['#0a0a0a','#ff6a00','#ffab40'],aspect='auto');fc.update_layout(**plyt(title=dict(text='Correlations',font=dict(family='Orbitron',size=14)),height=480));st.plotly_chart(fc,use_container_width=True)
    tdiv();stit("📦 DISTRIBUTIONS");c1,c2=st.columns(2)
    for i,cn in enumerate(nc):
        with(c1 if i%2==0 else c2): fb=px.box(df,y=cn,color_discrete_sequence=['#ff6a00']);fb.update_layout(**plyt(title=dict(text=cn,font=dict(family='Orbitron',size=12)),height=280,showlegend=False));st.plotly_chart(fb,use_container_width=True)
    tdiv();stit("📈 HOURS VS PERFORMANCE");he='Extracurricular Activities' in df.columns
    fs=px.scatter(df,x='Hours Studied',y='Performance Index',color='Extracurricular Activities' if he else None,color_discrete_sequence=['#ff6a00','#ffab40'],opacity=.55);fs.update_layout(**plyt(title=dict(text='Study Impact',font=dict(family='Orbitron',size=14)),height=450));st.plotly_chart(fs,use_container_width=True)
    tdiv();stit("😴 SLEEP VS PERFORMANCE");fs2=px.scatter(df,x='Sleep Hours',y='Performance Index',color='Extracurricular Activities' if he else None,color_discrete_sequence=['#ffab40','#ff3d00'],opacity=.55);fs2.update_layout(**plyt(title=dict(text='Sleep Impact',font=dict(family='Orbitron',size=14)),height=420));st.plotly_chart(fs2,use_container_width=True)
    if he:
        tdiv();stit("🎨 EXTRACURRICULAR IMPACT");fv=px.violin(df,x='Extracurricular Activities',y='Performance Index',color='Extracurricular Activities',color_discrete_sequence=['#ff6a00','#ff3d00'],box=True,points='outliers');fv.update_layout(**plyt(title=dict(text='Effect',font=dict(family='Orbitron',size=14)),height=430));st.plotly_chart(fv,use_container_width=True)
    tdiv();stit("📚 AVG BY STUDY HOURS");abh=df.groupby('Hours Studied')['Performance Index'].mean().reset_index();fl=px.line(abh,x='Hours Studied',y='Performance Index',markers=True,color_discrete_sequence=['#ff6a00']);fl.update_traces(line=dict(width=3),marker=dict(size=10));fl.update_layout(**plyt(title=dict(text='Trend',font=dict(family='Orbitron',size=14)),height=400));st.plotly_chart(fl,use_container_width=True)
    tdiv();stit("📄 AVG BY PAPERS");abp=df.groupby('Sample Question Papers Practiced')['Performance Index'].mean().reset_index();fl2=px.bar(abp,x='Sample Question Papers Practiced',y='Performance Index',color_discrete_sequence=['#ff6a00']);fl2.update_layout(**plyt(title=dict(text='Papers Impact',font=dict(family='Orbitron',size=14)),height=380));st.plotly_chart(fl2,use_container_width=True)
elif page=="Train":
    st.markdown('<div class="hero-wrap"><div class="hero-badge">🤖 Machine Learning</div><div class="hero-title">MODEL <span class="acc">TRAINING</span></div><div class="hero-desc">Train 6 algorithms with cross-validation.</div></div>',unsafe_allow_html=True)
    tdiv()
    if st.button("⚡ TRAIN ALL MODELS",use_container_width=True):
        p=st.progress(0);s=st.empty();s.info("⚙️ Preprocessing...");p.progress(10);time.sleep(.3)
        dp,encs=preprocess(df);X=dp.drop('Performance Index',axis=1);y=dp['Performance Index']
        s.info("🔀 Splitting...");p.progress(25);time.sleep(.3);Xr,Xe,yr,ye=train_test_split(X,y,test_size=.2,random_state=42)
        s.info("🤖 Training...");p.progress(50);res=train_all(Xr,yr,Xe,ye);p.progress(100);time.sleep(.3);s.empty();p.empty()
        st.session_state.update(dict(res=res,encs=encs,feat=X.columns.tolist(),Xe=Xe,ye=ye));st.balloons();st.success("✅ All 6 models trained!")
    if 'res' in st.session_state:
        tdiv();stit("📊 PERFORMANCE TABLE")
        comp=pd.DataFrame([dict(Model=n,**{u'R²':round(r['r2'],4),'RMSE':round(r['rmse'],2),'MAE':round(r['mae'],2),'CV':round(r['cv_mean'],4)}) for n,r in st.session_state.res.items()]).sort_values(u'R²',ascending=False);st.dataframe(comp,use_container_width=True,hide_index=True)
        bn,br=max(st.session_state.res.items(),key=lambda x:x[1]['r2']);st.markdown(f'<div class="bban">🏆 BEST → <span class="bn">{bn}</span> | R² = <span class="bs">{br["r2"]:.4f}</span> | RMSE = <span class="bs">{br["rmse"]:.2f}</span></div>',unsafe_allow_html=True)
        tdiv();stit("📈 R² COMPARISON");sm=sorted(st.session_state.res.items(),key=lambda x:x[1]['r2'],reverse=True);ns=[m[0] for m in sm];r2s=[m[1]['r2'] for m in sm];cls=['#ff6a00','#ff8c00','#ffab40','#ff3d00','#ffd740','#ff9100']
        fb=go.Figure(go.Bar(x=ns,y=r2s,marker=dict(color=cls[:len(ns)]),text=[f"{v:.4f}" for v in r2s],textposition='outside',textfont=dict(family='Orbitron',size=11,color='#ff6a00')));fb.update_layout(**plyt(title=dict(text='Accuracy',font=dict(family='Orbitron',size=14)),yaxis=dict(range=[0,1.08]),showlegend=False,height=450));st.plotly_chart(fb,use_container_width=True)
        tdiv();stit(f"🎯 ACTUAL VS PREDICTED");fa=go.Figure();fa.add_trace(go.Scatter(x=st.session_state.ye.values,y=br['preds'],mode='markers',marker=dict(color='#ff6a00',size=5,opacity=.4),name='Pred'));mn,mx=st.session_state.ye.min(),st.session_state.ye.max();fa.add_trace(go.Scatter(x=[mn,mx],y=[mn,mx],mode='lines',line=dict(color='#ffab40',width=2,dash='dash'),name='Perfect'));fa.update_layout(**plyt(title=dict(text='Actual vs Predicted',font=dict(family='Orbitron',size=14)),xaxis=dict(title='Actual'),yaxis=dict(title='Predicted'),height=480));st.plotly_chart(fa,use_container_width=True)
        tdiv();stit("📉 RESIDUALS");rd=st.session_state.ye.values-br['preds'];fr=px.histogram(x=rd,nbins=40,color_discrete_sequence=['#ff3d00'],opacity=.85);fr.update_layout(**plyt(title=dict(text='Residuals',font=dict(family='Orbitron',size=14)),xaxis=dict(title='Error'),yaxis=dict(title='Count'),height=380));st.plotly_chart(fr,use_container_width=True)
        tdiv();stit("🔍 FEATURE IMPORTANCE");im=next((c for c in['Gradient Boosting','Random Forest','Decision Tree'] if c in st.session_state.res),None)
        if im:
            imp=st.session_state.res[im]['model'].feature_importances_;fi=pd.DataFrame({'Feature':st.session_state.feat,'Importance':imp}).sort_values('Importance')
            ff=go.Figure(go.Bar(y=fi['Feature'],x=fi['Importance'],orientation='h',marker=dict(color=fi['Importance'],colorscale=[[0,'#1a1a1a'],[.5,'#ff6a00'],[1,'#ffab40']]),text=[f"{v:.3f}" for v in fi['Importance']],textposition='outside',textfont=dict(family='Orbitron',size=11,color='#ff6a00')));ff.update_layout(**plyt(title=dict(text=f'Importance ({im})',font=dict(family='Orbitron',size=14)),xaxis=dict(title='Importance'),height=380));st.plotly_chart(ff,use_container_width=True)
        tdiv();stit("🔄 CROSS-VALIDATION");cvd=pd.DataFrame([dict(Model=n,M=r['cv_mean'],S=r['cv_std']) for n,r in st.session_state.res.items()]).sort_values('M',ascending=False)
        fcv=go.Figure(go.Bar(x=cvd['Model'],y=cvd['M'],error_y=dict(type='data',array=cvd['S'].tolist(),visible=True,color='#ff3d00',thickness=2,width=5),marker=dict(color='rgba(255,106,0,.7)'),text=[f"{v:.4f}" for v in cvd['M']],textposition='outside',textfont=dict(family='Orbitron',size=11,color='#ffab40')));fcv.update_layout(**plyt(title=dict(text='5-Fold CV R²',font=dict(family='Orbitron',size=14)),yaxis=dict(range=[0,1.1]),height=430));st.plotly_chart(fcv,use_container_width=True)
elif page=="Predict":
    st.markdown('<div class="hero-wrap"><div class="hero-badge">🎯 Prediction Engine</div><div class="hero-title">PREDICT <span class="acc">PERFORMANCE</span></div><div class="hero-desc">Enter student details for instant AI prediction.</div></div>',unsafe_allow_html=True)
    tdiv()
    if 'res' not in st.session_state: st.warning("⚠️ Train models first from **Train** page!")
    else:
        stit("📚 STUDENT FEATURES");c1,c2,c3=st.columns(3)
        with c1: hours=st.slider("📖 Hours Studied",0,10,5);prev=st.slider("📊 Previous Scores",0,100,70)
        with c2: sleep=st.slider("😴 Sleep Hours",1,12,7);papers=st.slider("📄 Papers Practiced",0,10,3)
        with c3:
            extra=st.selectbox("🎨 Extracurricular",['Yes','No'])
            st.markdown(f'<div style="background:rgba(255,106,0,.04);border:1px solid rgba(255,106,0,.12);border-radius:12px;padding:12px;font-family:JetBrains Mono,monospace;font-size:clamp(.65rem,1.2vw,.75rem);color:#ff6a00;margin-top:8px;"><b>SUMMARY</b><br>Study: <b>{hours}h</b> | Prev: <b>{prev}</b><br>Sleep: <b>{sleep}h</b> | Papers: <b>{papers}</b><br>Extra: <b>{extra}</b></div>',unsafe_allow_html=True)
        tdiv();mp=st.selectbox("🤖 Model",list(st.session_state.res.keys()),index=list(st.session_state.res.keys()).index(max(st.session_state.res.items(),key=lambda x:x[1]['r2'])[0]))
        if st.button("⚡ PREDICT NOW",use_container_width=True):
            with st.spinner("🔮 Analyzing..."):
                time.sleep(.6);inp={'Hours Studied':hours,'Previous Scores':prev,'Extracurricular Activities':extra,'Sleep Hours':sleep,'Sample Question Papers Practiced':papers}
                di=pd.DataFrame([inp])
                for cn,le in st.session_state.encs.items():
                    if cn in di.columns: di[cn]=le.transform(di[cn])
                di=di[st.session_state.feat];ch=st.session_state.res[mp];pred=np.clip(ch['model'].predict(di)[0],0,100)
                if pred>=90: grade,gc="A+","#00e676"
                elif pred>=80: grade,gc="A","#ff6a00"
                elif pred>=70: grade,gc="B","#ffab40"
                elif pred>=60: grade,gc="C","#ffd740"
                elif pred>=50: grade,gc="D","#ff9100"
                else: grade,gc="F","#ff3d00"
                tdiv();stit("🎉 RESULTS");co1,co2,co3=st.columns(3)
                with co1: st.markdown(f'<div class="pbox sc"><div class="pl">Predicted Score</div><div class="pn">{pred:.1f}</div><div class="pl">Out of 100</div></div>',unsafe_allow_html=True)
                with co2: st.markdown(f'<div class="pbox" style="background:linear-gradient(145deg,#131313,#1c1c1c);border:1px solid {gc}33;"><div class="pl">Grade</div><div class="pn" style="color:{gc};text-shadow:0 0 30px {gc}66;font-size:clamp(2.5rem,5vw,4rem);">{grade}</div><div class="pl">Level</div></div>',unsafe_allow_html=True)
                with co3: st.markdown(f'<div class="pbox" style="background:linear-gradient(145deg,#131313,#1c1c1c);border:1px solid var(--brd);"><div class="pl">Model</div><div style="font-family:Orbitron;font-size:clamp(.65rem,1.1vw,.8rem);font-weight:700;color:var(--o);margin:14px 0;">{mp}</div><div class="pl">R² = {ch["r2"]:.4f}</div></div>',unsafe_allow_html=True)
                st.markdown("<br>",unsafe_allow_html=True);st.progress(pred/100)
                tdiv();stit("🕸️ STUDENT RADAR")
                frad=go.Figure(go.Scatterpolar(r=[hours/10*100,prev,papers/10*100,sleep/12*100,100 if extra=='Yes' else 20],theta=['Study','Prev Scores','Papers','Sleep','Extra'],fill='toself',fillcolor='rgba(255,106,0,0.1)',line=dict(color='#ff6a00',width=2),marker=dict(size=8,color='#ff6a00')))
                frad.update_layout(polar=dict(bgcolor='rgba(10,10,10,0.8)',radialaxis=dict(visible=True,range=[0,100],gridcolor='rgba(255,106,0,0.05)'),angularaxis=dict(gridcolor='rgba(255,106,0,0.05)')),paper_bgcolor='rgba(0,0,0,0)',font=dict(family='Chakra Petch',color='#f5f0eb'),height=400,margin=dict(l=60,r=60,t=30,b=30),showlegend=False);st.plotly_chart(frad,use_container_width=True)
                tdiv();stit("📊 FEATURE CONTRIBUTION");im=next((c for c in['Gradient Boosting','Random Forest','Decision Tree'] if c in st.session_state.res),None)
                if im:
                    imp_m=st.session_state.res[im]['model'];importances=imp_m.feature_importances_;fnames=st.session_state.feat;vals=di[fnames].values[0]
                    weighted=[importances[j]*vals[j] for j in range(len(fnames))];total=sum(weighted) if sum(weighted)>0 else 1;contrib=[(fnames[j],weighted[j]/total*100) for j in range(len(fnames))];contrib.sort(key=lambda x:x[1],reverse=True)
                    fcc=go.Figure(go.Bar(x=[c[1] for c in contrib],y=[c[0] for c in contrib],orientation='h',marker=dict(color=[c[1] for c in contrib],colorscale=[[0,'#1a1a1a'],[.5,'#ff6a00'],[1,'#ffab40']]),text=[f"{c[1]:.1f}%" for c in contrib],textposition='outside',textfont=dict(family='Orbitron',size=11,color='#ff6a00')));fcc.update_layout(**plyt(title=dict(text='Contribution',font=dict(family='Orbitron',size=14)),xaxis=dict(title='%'),height=340));st.plotly_chart(fcc,use_container_width=True)
                tdiv();stit("💡 RECOMMENDATIONS")
                if pred<50:
                    st.markdown('<div class="rc w">⏰ Increase study hours to 6-7 daily</div>',unsafe_allow_html=True)
                    if sleep<7: st.markdown('<div class="rc w">😴 Aim for 7-8 hours sleep</div>',unsafe_allow_html=True)
                    if papers<3: st.markdown('<div class="rc w">📄 Practice 5+ sample papers</div>',unsafe_allow_html=True)
                    if extra=='No': st.markdown('<div class="rc w">🎨 Join extracurriculars</div>',unsafe_allow_html=True)
                    st.markdown('<div class="rc w">👨‍🏫 Consider tutoring</div>',unsafe_allow_html=True)
                elif pred<70:
                    st.markdown('<div class="rc">📖 Study 5-6 hours daily</div>',unsafe_allow_html=True);st.markdown('<div class="rc">📄 Practice more papers</div>',unsafe_allow_html=True)
                    if sleep<7: st.markdown('<div class="rc">😴 Sleep 7+ hours</div>',unsafe_allow_html=True)
                    st.markdown('<div class="rc">📈 Focus on weak areas</div>',unsafe_allow_html=True)
                else:
                    st.markdown('<div class="rc g">🌟 Excellent! Keep it up</div>',unsafe_allow_html=True);st.markdown('<div class="rc g">🚀 Try advanced topics</div>',unsafe_allow_html=True);st.markdown('<div class="rc g">🤝 Mentor peers</div>',unsafe_allow_html=True);st.markdown('<div class="rc g">🎯 Aim for scholarships</div>',unsafe_allow_html=True)
                tdiv();stit("📥 DOWNLOAD");pdf=make_pdf(pred,grade,inp,mp,ch['r2']);st.download_button("⬇️ DOWNLOAD PDF",pdf,"NeurAcademia_Report.pdf","application/pdf",use_container_width=True)
elif page=="About":
    st.markdown('<div class="hero-wrap"><div class="hero-badge">ℹ️ Project</div><div class="hero-title">ABOUT <span class="acc">NEURACADEMIA</span></div><div class="hero-desc">AI-powered student performance prediction.</div></div>',unsafe_allow_html=True)
    tdiv();c1,c2,c3=st.columns(3)
    with c1: st.markdown('<div class="acard"><div class="aci">🎯</div><div class="act">Mission</div><div class="acd">Predict performance early for timely academic interventions.</div></div>',unsafe_allow_html=True)
    with c2: st.markdown('<div class="acard"><div class="aci">🤖</div><div class="act">Technology</div><div class="acd">6 ML algorithms with cross-validation and interactive Plotly charts.</div></div>',unsafe_allow_html=True)
    with c3: st.markdown('<div class="acard"><div class="aci">📊</div><div class="act">Dataset</div><div class="acd">10,000 records with 5 features — study, scores, sleep, papers, activities.</div></div>',unsafe_allow_html=True)
    tdiv();c1,c2=st.columns(2)
    with c1: st.markdown('<div class="fcard"><div class="stit" style="margin-top:0"><span class="sd"></span>🤖 ALGORITHMS<span class="sl"></span></div><div class="fr"><span class="fi">📐</span>Linear Regression</div><div class="fr"><span class="fi">🏔️</span>Ridge (L2)</div><div class="fr"><span class="fi">✂️</span>Lasso (L1)</div><div class="fr"><span class="fi">🌲</span>Decision Tree</div><div class="fr"><span class="fi">🌳</span>Random Forest</div><div class="fr"><span class="fi">⚡</span>Gradient Boosting</div></div>',unsafe_allow_html=True)
    with c2: st.markdown('<div class="fcard"><div class="stit" style="margin-top:0"><span class="sd"></span>🛠️ TECH STACK<span class="sl"></span></div><div class="fr"><span class="fi">🐍</span>Python 3.x</div><div class="fr"><span class="fi">🌐</span>Streamlit</div><div class="fr"><span class="fi">🧠</span>Scikit-learn</div><div class="fr"><span class="fi">📊</span>Plotly</div><div class="fr"><span class="fi">🐼</span>Pandas & NumPy</div><div class="fr"><span class="fi">📄</span>ReportLab</div></div>',unsafe_allow_html=True)

st.markdown('<div class="sft">⚡ NEURACADEMIA — AI-POWERED STUDENT PERFORMANCE PREDICTION</div>',unsafe_allow_html=True)