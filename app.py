"""URL Threat Classifier: Streamlit front end.

Run from the project root:  streamlit run app.py
"""
import glob
import math
import os
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlparse

import joblib
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))  # train.py imports `model.*` directly

from src.preprocessing.clean_data import clean_data  # noqa: E402
from src.features.feature_extraction import extract_features  # noqa: E402

CLASSES = {
    0: dict(name="Benign", color="#5fd1b4",
            note="Nothing in this link matches the patterns of known threats."),
    1: dict(name="Defacement", color="#f2b134",
            note="The structure resembles pages that were altered by an intruder."),
    2: dict(name="Phishing", color="#ff6f59",
            note="This link looks built to imitate a trusted site and collect credentials."),
    3: dict(name="Malware", color="#c77dff",
            note="The pattern matches links that deliver harmful downloads."),
}
IDLE = "#5b8cff"

st.set_page_config(page_title="URL Threat Classifier", layout="wide", initial_sidebar_state="collapsed")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600&family=Hanken+Grotesk:wght@400;500;600&display=swap');
:root { --bg:#0a1330; --panel:#111d45; --line:#26377a; --ink:#e6ecff; --mute:#8fa0d0; --accent:#5b8cff; }
html, body, .stApp { font-family:'Hanken Grotesk',sans-serif; color:var(--ink); }
body {
  background:
    radial-gradient(800px 500px at 90% -10%, rgba(91,140,255,.18), transparent 60%),
    radial-gradient(700px 500px at -10% 60%, rgba(95,209,180,.07), transparent 60%),
    linear-gradient(rgba(143,160,208,.07) 1px, transparent 1px) 0 0/56px 56px,
    linear-gradient(90deg, rgba(143,160,208,.07) 1px, transparent 1px) 0 0/56px 56px,
    var(--bg);
}
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"], .main { background:transparent !important; }
[data-testid="stElementContainer"]:has(iframe[height="0"]) { display:none; }
#MainMenu, header, footer, [data-testid="stToolbar"] { display:none !important; }
.block-container { padding-top:2.2rem; max-width:860px; }
h1.tw { font-family:'Fraunces',serif; font-weight:600; font-size:clamp(2.2rem,4vw,3.3rem); line-height:1.08; margin:.2rem 0 .7rem; letter-spacing:-.015em; color:var(--ink); }
p.lede { color:var(--mute); font-size:1.06rem; max-width:34rem; line-height:1.55; margin-bottom:1.6rem; }
label, .stMarkdown p { color:var(--ink); }
.stTextInput input, .stTextArea textarea {
  background:var(--panel) !important; color:var(--ink) !important;
  border:1px solid var(--line) !important; border-radius:8px !important; font-size:1.02rem !important;
}
.stTextInput input:focus, .stTextArea textarea:focus { border-color:var(--accent) !important; box-shadow:0 0 0 3px rgba(91,140,255,.3) !important; }
.stButton > button, .stFormSubmitButton > button {
  background:var(--accent); color:#06102e; border:0; border-radius:8px; font-weight:600; padding:.6rem 1.6rem; transition:transform .15s, filter .15s;
}
.stButton > button:hover, .stFormSubmitButton > button:hover { filter:brightness(1.12); transform:translateY(-1px); color:#06102e; }
.stTabs [data-baseweb="tab-list"] { gap:1.6rem; border-bottom:1px solid var(--line); }
.stTabs [data-baseweb="tab"] { color:var(--mute); font-weight:500; padding-left:0; padding-right:0; }
.stTabs [aria-selected="true"] { color:var(--ink); }
.verdict { border-left:4px solid var(--c); padding:.4rem 0 .4rem 1.2rem; margin:1.4rem 0 1.2rem; animation:settle .6s cubic-bezier(.2,.8,.2,1); }
.verdict .v { font-family:'Fraunces',serif; font-size:2.5rem; font-weight:600; color:var(--c); line-height:1.1; }
.verdict .n { color:var(--mute); margin-top:.3rem; max-width:32rem; }
@keyframes settle { from { opacity:0; transform:translateX(-14px); } to { opacity:1; transform:none; } }
.bar { margin:.55rem 0; }
.bar .row { display:flex; justify-content:space-between; font-size:.95rem; margin-bottom:.25rem; }
.bar .track { height:8px; background:rgba(230,236,255,.1); border-radius:4px; overflow:hidden; }
.bar .fill { height:100%; background:var(--c); border-radius:4px; transform-origin:left; animation:grow 1s cubic-bezier(.2,.8,.2,1) both; }
@keyframes grow { from { transform:scaleX(0); } }
.anat { font-size:1.05rem; word-break:break-all; background:var(--panel); border:1px solid var(--line); border-radius:8px; padding:.9rem 1rem; line-height:1.8; }
.anat b { font-weight:500; padding:.08rem .3rem; border-radius:4px; }
.s { background:rgba(230,236,255,.12); } .h { background:rgba(91,140,255,.25); } .p { background:rgba(95,209,180,.2); } .q { background:rgba(199,125,255,.22); }
.facts { display:grid; grid-template-columns:repeat(auto-fit,minmax(130px,1fr)); gap:.7rem; margin-top:1rem; }
.facts div { border:1px solid var(--line); border-radius:8px; padding:.6rem .8rem; background:var(--panel); }
.facts span { display:block; color:var(--mute); font-size:.82rem; }
.facts strong { font-size:1.25rem; font-weight:600; }
@media (prefers-reduced-motion: reduce) { .verdict, .bar .fill { animation:none !important; } }
</style>
""", unsafe_allow_html=True)

BG = """
<script>
(function () {
  const P = window.parent, D = P.document;
  if (P.__driftStop) P.__driftStop();
  const cv = D.createElement('canvas');
  cv.style.cssText = 'position:fixed;top:0;left:0;width:100vw;height:100vh;z-index:-1;pointer-events:none;';
  D.body.appendChild(cv);
  let alive = true;
  P.__driftStop = () => { alive = false; cv.remove(); };
  const s = document.createElement('script');
  s.src = 'https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js';
  s.onload = start; document.head.appendChild(s);

  function start() {
    const renderer = new THREE.WebGLRenderer({canvas: cv, alpha: true, antialias: true});
    renderer.setPixelRatio(Math.min(P.devicePixelRatio, 2));
    const scene = new THREE.Scene();
    const cam = new THREE.PerspectiveCamera(50, 1, 0.1, 100); cam.position.z = 8;
    const rnd = (a, b) => a + Math.random() * (b - a);
    const layer = (n, size, color, op) => {
      const pos = new Float32Array(n * 3), vel = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        pos[i * 3] = rnd(-16, 16); pos[i * 3 + 1] = rnd(-8, 8); pos[i * 3 + 2] = rnd(-10, 5); vel[i] = rnd(.1, .4);
      }
      const geo = new THREE.BufferGeometry(); geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
      const mat = new THREE.PointsMaterial({color, size, transparent: true, opacity: op, depthWrite: false});
      scene.add(new THREE.Points(geo, mat));
      return {pos, vel, geo, mat, n};
    };
    const dust = layer(900, .035, 0xe6ecff, .5), glow = layer(90, .1, 0x5b8cff, .85);
    const target = new THREE.Color(0x5b8cff);
    let amp = 1, mx = 0, my = 0, cx = 0, cy = 0, last = P.performance.now();
    P.addEventListener('pointermove', e => { mx = e.clientX / P.innerWidth - .5; my = e.clientY / P.innerHeight - .5; });
    const step = (L, dt) => {
      for (let i = 0; i < L.n; i++) { const k = i * 3 + 1; L.pos[k] += L.vel[i] * dt * amp; if (L.pos[k] > 8) L.pos[k] = -8; }
      L.geo.attributes.position.needsUpdate = true;
    };
    (function loop(now) {
      if (!alive) return;
      const dt = Math.min((now - last) / 1000, .05); last = now;
      const w = P.innerWidth, h = P.innerHeight;
      if (cv.width !== Math.floor(w * renderer.getPixelRatio())) { renderer.setSize(w, h, false); cam.aspect = w / h; cam.updateProjectionMatrix(); }
      const st = P.__drift || {};
      if (st.color) target.set(st.color);
      amp += ((st.amp || 1) - amp) * .04; glow.mat.color.lerp(target, .04);
      step(dust, dt); step(glow, dt);
      cx += (mx - cx) * .03; cy += (my - cy) * .03;
      scene.rotation.y = Math.sin(now * .00008) * .2 + cx * .35; scene.rotation.x = cy * .2;
      renderer.render(scene, cam); P.requestAnimationFrame(loop);
    })(last);
  }
})();
</script>
"""

STATE = "<script>window.parent.__drift = {color: '__COLOR__', amp: __AMP__};</script>"


@st.cache_resource(show_spinner=False)
def load_model():
    files = sorted(glob.glob(str(ROOT / "models" / "baseline" / "*.joblib")), key=os.path.getmtime)
    return joblib.load(files[-1]) if files else None


def featurize(urls):
    """Same clean + feature steps as training. Features go to a throwaway file,
    so data/processed/new.csv is never touched (and read-back versions work too)."""
    df = pd.DataFrame({"url": urls, "type": "benign"})
    clean = clean_data(df)
    with tempfile.TemporaryDirectory() as d:
        feats = extract_features(clean, output_path=Path(d) / "features.csv")
    return feats.drop(columns=["Category"]), clean


def entropy(s):
    return -sum((s.count(c) / len(s)) * math.log2(s.count(c) / len(s)) for c in set(s)) if s else 0.0


def anatomy(url):
    raw = url.strip()
    u = urlparse(raw if "://" in raw else "http://" + raw)
    out = f"<b class='s'>{u.scheme}://</b>" if "://" in raw else ""
    out += f"<b class='h'>{u.netloc}</b>"
    out += f"<b class='p'>{u.path}</b>" if u.path else ""
    out += f"<b class='q'>?{u.query}</b>" if u.query else ""
    return out


model = load_model()
components.html(BG, height=0)

res = st.session_state.get("res")
if res:
    color = CLASSES[int(res["proba"].argmax())]["color"]
    amp = round(1 + (1 - float(res["proba"][0])) * 2.5, 2)
else:
    color, amp = IDLE, 1
components.html(STATE.replace("__COLOR__", color).replace("__AMP__", str(amp)), height=0)

st.markdown("<h1 class='tw'>URL Threat Classifier</h1>"
            "<p class='lede'>Paste a link before you click it. The classifier reads the shape of the address "
            "and tells you whether it looks safe, defaced, phishing or malware.</p>", unsafe_allow_html=True)

if model is None:
    st.error("No trained model found. Run scripts/run_pipeline.sh so a .joblib file exists in models/baseline/.")
    st.stop()

scan, batch = st.tabs(["Check one link", "Check many links"])

with scan:
    with st.form("single", border=False):
        url = st.text_input("Link", placeholder="https://secure-login.example-bank.com/verify?id=3481",
                            label_visibility="collapsed")
        go = st.form_submit_button("Check link")
    if go and url.strip():
        X, _ = featurize([url.strip()])
        if X.empty:
            st.warning("That link could not be read. Check that it is a complete address.")
        else:
            st.session_state["res"] = dict(url=url.strip(), proba=model.predict_proba(X)[0], row=X.iloc[0])
            st.rerun()

with batch:
    raw = st.text_area("Links, one per line", height=150, label_visibility="collapsed",
                       placeholder="One link per line")
    if st.button("Check all links") and raw.strip():
        urls = [x.strip() for x in raw.splitlines() if x.strip()]
        X, clean = featurize(urls)
        pred = model.predict(X)
        st.dataframe(pd.DataFrame({
            "Link": clean["url"].values,
            "Verdict": [CLASSES[int(p)]["name"] for p in pred],
            "Threat score": (1 - model.predict_proba(X)[:, 0]).round(3),
        }), use_container_width=True, hide_index=True)

if res:
    c = CLASSES[int(res["proba"].argmax())]
    st.markdown(f"<div class='verdict' style='--c:{c['color']}'><div class='v'>{c['name']}</div>"
                f"<div class='n'>{c['note']}</div></div>", unsafe_allow_html=True)
    bars = ""
    for i, p in sorted(enumerate(res["proba"]), key=lambda t: -t[1]):
        bars += (f"<div class='bar' style='--c:{CLASSES[i]['color']}'><div class='row'><span>{CLASSES[i]['name']}</span>"
                 f"<span>{p * 100:.1f}%</span></div><div class='track'><div class='fill' style='width:{p * 100:.1f}%'></div></div></div>")
    st.markdown(bars, unsafe_allow_html=True)
    st.markdown("<p style='margin:1.4rem 0 .4rem;color:var(--mute)'>How the link was read</p>"
                f"<div class='anat'>{anatomy(res['url'])}</div>", unsafe_allow_html=True)
    r = res["row"]
    host = r.get("domain", "")
    host = "" if pd.isna(host) else str(host)
    st.markdown(
        "<div class='facts'>"
        f"<div><span>Length</span><strong>{int(r['url_len'])}</strong></div>"
        f"<div><span>Digits</span><strong>{int(r['digits'])}</strong></div>"
        f"<div><span>Hyphens in host</span><strong>{int(r['domain_hyphens'])}</strong></div>"
        f"<div><span>Host randomness</span><strong>{entropy(host):.2f}</strong></div>"
        f"<div><span>Secure scheme</span><strong>{'Yes' if r['https'] else 'No'}</strong></div>"
        f"<div><span>Raw IP address</span><strong>{'Yes' if r['having_ip_address'] else 'No'}</strong></div>"
        "</div>", unsafe_allow_html=True)