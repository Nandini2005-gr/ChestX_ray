import streamlit as st
import torch
import numpy as np
import cv2
import sys
import os
from PIL import Image
from torchvision import transforms
from datetime import datetime

sys.path.append('notebooks')
from train import build_model

CLASSES = ['NORMAL', 'PNEUMONIA']
DEVICE  = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

st.set_page_config(page_title="MedAI X-Ray", page_icon="🫁",
                   layout="wide", initial_sidebar_state="collapsed")

os.makedirs('.streamlit', exist_ok=True)
with open('.streamlit/config.toml','w') as f:
    f.write('[theme]\nbase="light"\nbackgroundColor="#e4e3f5"\nsecondaryBackgroundColor="#f1effa"\ntextColor="#1a1d2e"\nprimaryColor="#6c5ce0"\n')

# ════════════════════════════════════════════════════════════
# DESIGN TOKENS (light theme)
#   bg-base        #e4e3f5   page background
#   bg-surface      #f1effa   panel surface
#   bg-raised       #e0defa   raised / hovered surface
#   accent          #6c5ce0   violet — primary interactive
#   signal-normal   #18a39c   teal — healthy reading
#   signal-alert    #d94f4c   coral — pathological reading
#   text-primary    #1a1d2e
#   text-secondary  #4a4f6b
#   text-faint      #6b7090
#   display face: Space Grotesk · body: Inter · readout: JetBrains Mono
# ════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

:root {
    --bg-base: #e4e3f5;
    --bg-surface: #f1effa;
    --bg-raised: #e0defa;
    --bg-raised-hover: #d3d0f5;
    --border-subtle: rgba(108,92,224,0.25);
    --border-strong: rgba(108,92,224,0.5);
    --accent: #6c5ce0;
    --accent-soft: rgba(108,92,224,0.14);
    --signal-normal: #18a39c;
    --signal-normal-soft: rgba(24,163,156,0.14);
    --signal-alert: #d94f4c;
    --signal-alert-soft: rgba(217,79,76,0.14);
    --text-primary: #1a1d2e;
    --text-secondary: #4a4f6b;
    --text-faint: #6b7090;
}

* { font-family: 'Inter', sans-serif; }
.mono { font-family: 'JetBrains Mono', monospace !important; }
.display { font-family: 'Space Grotesk', sans-serif !important; }

html, body,
[data-testid="stAppViewContainer"],
[data-testid="block-container"],
.stApp, .main, section.main {
    background: var(--bg-base) !important;
}
[data-testid="block-container"] {
    padding: 1.4rem 2.4rem 3rem 2.4rem !important;
    max-width: 1180px !important;
    margin: 0 auto !important;
}

/* ── EKG SIGNATURE RULE ── */
.ekg-rule { width: 100%; height: 18px; margin: 4px 0 18px 0; opacity: 0.55; }
.ekg-rule svg { width: 100%; height: 100%; display: block; }

/* ── TOPBAR ── */
.topbar {
    display:flex; align-items:center; justify-content:space-between;
    padding: 22px 32px; border-radius: 16px;
    background: linear-gradient(120deg, var(--accent) 0%, var(--signal-normal) 100%);
    box-shadow: 0 8px 28px rgba(124,109,242,0.25);
    margin-bottom: 32px;
}
.tb-brand { display:flex; align-items:center; gap:18px; }
.tb-mark {
    width:58px; height:58px; border-radius:14px; flex-shrink:0;
    background: linear-gradient(135deg, rgba(10,13,24,0.35), rgba(10,13,24,0.55));
    border: 1px solid rgba(255,255,255,0.35);
    display:flex; align-items:center; justify-content:center; font-size:1.8rem;
    backdrop-filter: blur(2px);
}
.tb-name { font-family:'Space Grotesk',sans-serif; color:#0a0d18; font-size:1.5rem; font-weight:700; letter-spacing:0.2px; }
.tb-sub  { color:rgba(10,13,24,0.65); font-size:0.8rem; letter-spacing:1.8px; text-transform:uppercase; margin-top:4px; font-weight:600; }
.tb-right { display:flex; align-items:center; gap:18px; }
.tb-pill {
    font-family:'JetBrains Mono',monospace; font-size:0.8rem; font-weight:700;
    color: #0a0d18; background: rgba(10,13,24,0.12);
    border:1px solid rgba(10,13,24,0.3); padding:7px 17px; border-radius:22px;
    display:flex; align-items:center; gap:7px;
}
.tb-pill::before { content:''; width:7px; height:7px; border-radius:50%; background:#0a0d18; }
.tb-clock { font-family:'JetBrains Mono',monospace; color:rgba(10,13,24,0.7); font-size:0.86rem; font-weight:600; }

/* ── SEQUENCE STEP HEADER (replaces sidebar eyebrows) ── */
.seq-step {
    display:flex; align-items:center; gap:14px; margin: 38px 0 16px 0;
}
.seq-step:first-of-type { margin-top: 0; }
.seq-num {
    font-family:'JetBrains Mono',monospace; font-size:0.78rem; font-weight:700;
    color: var(--accent); background: var(--accent-soft); border: 1px solid var(--border-strong);
    width:30px; height:30px; border-radius:50%; display:flex; align-items:center; justify-content:center;
    flex-shrink:0;
}
.seq-num.is-done { color: var(--signal-normal); background: var(--signal-normal-soft); border-color: rgba(62,198,192,0.4); }
.seq-title { font-family:'Space Grotesk',sans-serif; color:var(--text-primary); font-size:1rem; font-weight:700; }
.seq-hint  { color: var(--text-faint); font-size:0.78rem; margin-top: 1px; }
.seq-line {
    flex:1; height:1px; background: var(--border-subtle); margin-left: 8px;
}

/* file uploader / camera (main column now, not sidebar) */
[data-testid="stFileUploaderDropzone"] {
    background: var(--bg-raised) !important;
    border: 1.5px dashed var(--border-strong) !important;
    border-radius: 10px !important;
}
[data-testid="stFileUploaderDropzone"] button {
    background: var(--accent-soft) !important; color: var(--accent) !important;
    border: 1px solid var(--border-strong) !important; border-radius: 7px !important; font-weight:600 !important;
    white-space: nowrap !important; min-width: 110px !important; padding: 8px 18px !important;
}
[data-testid="stFileUploader"] > label,
[data-testid="stCameraInput"] > label { display:none !important; }
[data-testid="stCameraInput"] video, [data-testid="stCameraInput"] img {
    border-radius: 10px !important; border: 1.5px solid var(--border-subtle) !important;
}
[data-testid="stCameraInput"] button {
    background: var(--accent-soft) !important; color: var(--accent) !important;
    border: 1px solid var(--border-strong) !important; border-radius: 7px !important; font-weight:600 !important;
}
small, [data-testid="stFileUploaderDropzone"] small { color: var(--text-secondary) !important; opacity: 1 !important; }

.file-chip {
    background: var(--signal-normal-soft); border:1px solid rgba(62,198,192,0.3);
    border-radius: 8px; padding: 9px 12px; margin-top: 10px;
    display:flex; align-items:center; gap:9px;
}
.file-chip-name { color: var(--text-primary); font-size:0.8rem; font-weight:600; }
.file-chip-meta { font-family:'JetBrains Mono',monospace; color: var(--signal-normal); font-size:0.68rem; }

/* option cards (model / xai) — now in a responsive row, not a stacked sidebar list */
.opt-card {
    background: var(--bg-raised); border: 1px solid var(--border-subtle);
    border-radius: 10px; padding: 14px 16px; height: 100%;
    transition: border-color 0.15s ease;
}
.opt-card.is-active { border-color: var(--accent); background: var(--accent-soft); }
.opt-card-top { display:flex; align-items:center; justify-content:space-between; }
.opt-card-name { color: var(--text-primary); font-weight:600; font-size:0.9rem; }
.opt-card-val  { font-family:'JetBrains Mono',monospace; color: var(--accent); font-size:0.76rem; font-weight:600; }
.opt-card-desc { color: var(--text-faint); font-size:0.74rem; margin-top:5px; line-height:1.5; }

.stButton > button {
    background: var(--bg-raised) !important; color: var(--text-secondary) !important;
    border: 1px solid var(--border-subtle) !important; border-radius: 8px !important;
    font-weight: 600 !important; padding: 9px 16px !important; font-size: 0.8rem !important;
}
.stButton > button:hover { border-color: var(--accent) !important; color: var(--accent) !important; }

/* run button gets its own bolder treatment */
.run-btn-wrap [data-testid="stBaseButton-primary"],
.run-btn-wrap button {
    width: 100% !important;
    background: linear-gradient(135deg, var(--accent), #9d8ff5) !important;
    color: #0a0d18 !important; border: none !important;
    border-radius: 9px !important; font-weight:700 !important; font-size:0.92rem !important;
    padding: 13px 0 !important; box-shadow: 0 4px 18px rgba(124,109,242,0.35) !important;
}
.run-btn-wrap button:hover { color: #0a0d18 !important; border: none !important; opacity: 0.92; }

/* ── EMPTY / IDLE STATE ── */
.empty-state {
    min-height: 30vh; display:flex; flex-direction:column; align-items:center; justify-content:center;
    border: 1px dashed var(--border-subtle); border-radius: 16px; background: var(--bg-surface);
    text-align:center; padding: 48px 30px; margin-top: 30px;
}
.empty-icon { font-size: 2.6rem; opacity: 0.6; margin-bottom: 14px; }
.empty-title { font-family:'Space Grotesk',sans-serif; color: var(--text-primary); font-size:1.15rem; font-weight:700; }
.empty-sub   { color: var(--text-faint); font-size: 0.84rem; margin-top: 8px; max-width: 420px; line-height:1.6; }

/* ── HERO VERDICT ── */
.hero {
    border-radius: 16px; padding: 28px 30px; margin-bottom: 20px;
    display:flex; align-items:center; gap:26px; border: 1px solid var(--border-subtle);
}
.hero-n { background: linear-gradient(135deg, var(--bg-surface), var(--signal-normal-soft)); border-left: 4px solid var(--signal-normal); }
.hero-p { background: linear-gradient(135deg, var(--bg-surface), var(--signal-alert-soft)); border-left: 4px solid var(--signal-alert); }
.hero-icon { font-size: 2.6rem; flex-shrink:0; }
.hero-label { font-family:'Space Grotesk',sans-serif; font-size: 2rem; font-weight:700; letter-spacing: 1.5px; line-height:1; }
.hero-n .hero-label { color: var(--signal-normal); }
.hero-p .hero-label { color: var(--signal-alert); }
.hero-sub { color: var(--text-faint); font-size: 0.78rem; margin-top: 6px; }
.hero-conf {
    margin-left:auto; text-align:right; flex-shrink:0;
    background: var(--bg-raised); border: 1px solid var(--border-subtle); border-radius: 12px;
    padding: 14px 22px;
}
.hero-conf-lbl { font-family:'JetBrains Mono',monospace; font-size:0.62rem; letter-spacing:1.6px; text-transform:uppercase; color:var(--text-faint); }
.hero-conf-val { font-family:'JetBrains Mono',monospace; font-size: 2rem; font-weight:700; color: var(--text-primary); line-height:1.2; }

/* ── INFO STRIP ── */
.info-strip {
    display:flex; gap: 26px; flex-wrap:wrap; padding: 10px 4px 18px 4px;
    border-bottom: 1px solid var(--border-subtle); margin-bottom: 20px;
}
.info-item { font-family:'JetBrains Mono',monospace; font-size: 0.72rem; color: var(--text-faint); }
.info-item b { color: var(--text-secondary); }

/* ── PANELS ── */
.panel {
    background: var(--bg-surface); border: 1px solid var(--border-subtle);
    border-radius: 14px; padding: 20px 22px; margin-bottom: 18px;
}
.panel-title {
    font-family:'JetBrains Mono',monospace; font-size:0.68rem; font-weight:600;
    letter-spacing:1.8px; text-transform:uppercase; color: var(--text-secondary);
    display:flex; align-items:center; gap:8px; margin-bottom: 16px;
}
.panel-title::before { content:''; width:3px; height:13px; background: var(--accent); border-radius:2px; }
.panel-badge {
    margin-left:auto; font-family:'JetBrains Mono',monospace; font-size:0.66rem; font-weight:600;
    color: var(--accent); background: var(--accent-soft); border:1px solid var(--border-strong);
    padding: 3px 11px; border-radius: 14px;
}

/* probability bars */
.prow { display:flex; justify-content:space-between; align-items:center; margin-bottom:5px; }
.pname { color: var(--text-secondary); font-size:0.84rem; font-weight:600; }
.pval { font-family:'JetBrains Mono',monospace; font-size:0.84rem; font-weight:700; }
.pval-n { color: var(--signal-normal); }
.pval-p { color: var(--signal-alert); }
.pbg { background: var(--bg-raised); border-radius:6px; height:9px; margin-bottom:16px; overflow:hidden; }
.pb-n { background: var(--signal-normal); height:100%; border-radius:6px; }
.pb-p { background: var(--signal-alert); height:100%; border-radius:6px; }

/* xai */
.img-frame { background: var(--bg-base); border: 1px solid var(--border-subtle); border-radius: 10px; padding: 6px; }
.img-frame-lbl { text-align:center; font-family:'JetBrains Mono',monospace; font-size:0.66rem; letter-spacing:1.2px; text-transform:uppercase; color:var(--text-faint); margin: 8px 0 4px 0; }
.interp-block {
    background: var(--bg-raised); border: 1px solid var(--border-subtle); border-left: 3px solid var(--accent);
    border-radius: 0 8px 8px 0; padding: 14px 16px; font-size: 0.84rem; color: var(--text-secondary); line-height:1.7;
    margin-bottom: 14px;
}
.legend-block {
    background: transparent; border: 1px solid var(--border-subtle); border-radius: 8px;
    padding: 10px 14px; font-size: 0.74rem; color: var(--text-faint); line-height:1.8;
}

/* warn */
.warn {
    background: rgba(239,100,97,0.08); border-left: 3px solid var(--signal-alert);
    border-radius: 0 8px 8px 0; padding: 10px 14px; margin-top: 14px;
    color: #f0a8a6; font-size: 0.76rem; line-height: 1.6;
}

.stSpinner > div { color: var(--accent) !important; }
#MainMenu,footer,header,.stDeployButton,
[data-testid="stDecoration"],[data-testid="collapsedControl"] { display:none !important; }
hr { border-color: var(--border-subtle) !important; }
</style>
""", unsafe_allow_html=True)

EKG_SVG = """
<div class="ekg-rule"><svg viewBox="0 0 600 18" preserveAspectRatio="none">
<polyline points="0,9 60,9 75,9 85,2 95,16 105,9 140,9 160,9 172,4 184,14 196,9 230,9
260,9 275,9 285,2 295,16 305,9 340,9 360,9 372,4 384,14 396,9 430,9
460,9 475,9 485,2 495,16 505,9 540,9 560,9 572,4 584,14 596,9 600,9"
fill="none" stroke="#7c6df2" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"/>
</svg></div>
"""

# ── HELPERS ──────────────────────────────────────────────
@st.cache_resource
def get_model(arch):
    m = build_model(arch)
    m.load_state_dict(torch.load(f'models/{arch}_best.pth', map_location=DEVICE))
    m.eval().to(DEVICE)
    return m

def preprocess(pil_img):
    rgb = np.array(pil_img.resize((224,224))) / 255.0
    t   = val_transform(pil_img).unsqueeze(0).to(DEVICE)
    return rgb.astype(np.float32), t

def run_gradcam(model, arch, tensor, rgb):
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
    if arch == 'resnet101':         tl = [model.layer4[-1]]
    elif arch == 'densenet121':     tl = [model.features.norm5]
    elif arch == 'efficientnet_b0': tl = [model.features[-1][0]]
    elif arch == 'vgg16':           tl = [model.features[28]]
    cam = GradCAM(model=model, target_layers=tl)
    return show_cam_on_image(rgb, cam(input_tensor=tensor)[0], use_rgb=True)

def run_lime(model, rgb):
    from lime import lime_image
    from skimage.segmentation import mark_boundaries
    def pfn(imgs):
        t = torch.tensor(imgs.transpose(0,3,1,2), dtype=torch.float32).to(DEVICE)
        with torch.no_grad(): return torch.softmax(model(t),1).cpu().numpy()
    e = lime_image.LimeImageExplainer().explain_instance(
        (rgb*255).astype(np.uint8), pfn, top_labels=2, num_samples=300)
    _, mask = e.get_image_and_mask(e.top_labels[0], positive_only=True, num_features=8, hide_rest=False)
    # mark_boundaries alone only draws thin contour lines, it doesn't fill the
    # mask with color, so we blend a visible teal tint over the positive
    # superpixels first (matching this theme's "signal-normal" accent) and
    # then draw the boundary outline on top for definition.
    base = rgb.copy()
    overlay = base.copy()
    tint = np.array([0.24, 0.78, 0.75])  # teal, matches --signal-normal
    alpha = 0.45
    mask_bool = mask > 0
    overlay[mask_bool] = (1 - alpha) * base[mask_bool] + alpha * tint
    return mark_boundaries(overlay, mask, color=(0.24, 0.78, 0.75))

def run_shap(model, tensor, rgb):
    import shap as S
    bg = tensor.repeat(5,1,1,1)
    tc = tensor.clone().detach().requires_grad_(True)
    sv = S.GradientExplainer(model,bg).shap_values(tc)
    sm = np.abs(sv[0][0]).mean(axis=0)
    sm = (sm-sm.min())/(sm.max()-sm.min()+1e-8)
    sm = cv2.resize(sm,(224,224))
    hm = cv2.cvtColor(cv2.applyColorMap((sm*255).astype(np.uint8),cv2.COLORMAP_JET),cv2.COLOR_BGR2RGB)/255.0
    return np.clip(0.5*rgb+0.5*hm,0,1)

def infer(model, tensor):
    with torch.no_grad(): p = torch.softmax(model(tensor),1)[0].cpu().numpy()
    return CLASSES[int(np.argmax(p))], float(np.max(p)), p

MODELS_INFO = {
    'efficientnet_b0': ('EfficientNet B0', '93.8%', 'Fast & efficient — best speed/accuracy tradeoff.'),
    'densenet121':     ('DenseNet121',     '81.2%', 'Dense connections, strong feature reuse.'),
    'resnet101':       ('ResNet101',       '100%',  'Deep 101-layer network, highest val accuracy.'),
    'vgg16':           ('VGG16',           '98.4%', 'Classic architecture, highly interpretable.'),
}
XAI_INFO = {
    'Grad-CAM': ('Grad-CAM', 'WHERE',     'Gradients highlight the spatial regions the model focused on.'),
    'LIME':     ('LIME',     'WHICH',     'Superpixel regions that most influenced the prediction.'),
    'SHAP':     ('SHAP',     'HOW MUCH',  'Game-theory pixel attribution — best for written reports.'),
}

# ── SESSION STATE ─────────────────────────────────────────
defaults = {'arch':'efficientnet_b0', 'xai':'Grad-CAM', 'img':None,
            '_img_source_id':None, '_upload_reset':0, 'result':None}
for k,v in defaults.items():
    if k not in st.session_state: st.session_state[k] = v

# ── TOPBAR ────────────────────────────────────────────────
now = datetime.now().strftime("%d %b %Y · %H:%M")
st.markdown(f"""
<div class="topbar">
  <div class="tb-brand">
    <div class="tb-mark">🫁</div>
    <div>
      <div class="tb-name">MedAI — Chest X-Ray Analysis</div>
      <div class="tb-sub">Explainable Deep Learning Console</div>
    </div>
  </div>
  <div class="tb-right">
    <span class="tb-pill">System Online</span>
    <span class="tb-clock">{now}</span>
  </div>
</div>""", unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════
# SECTION 01 — UPLOAD  (stacked in main flow, no sidebar)
# ════════════════════════════════════════════════════════════
up_done = "is-done" if st.session_state.img is not None else ""
st.markdown(f"""
<div class="seq-step">
  <div class="seq-num {up_done}">{"✓" if up_done else "1"}</div>
  <div>
    <div class="seq-title">Patient X-Ray</div>
    <div class="seq-hint">Upload a frontal PA/AP chest X-ray</div>
  </div>
  <div class="seq-line"></div>
</div>""", unsafe_allow_html=True)

up = st.file_uploader("Upload X-Ray", type=['jpg','jpeg','png'],
                      label_visibility="collapsed",
                      key=f"uploader_{st.session_state._upload_reset}")

if up is not None and st.session_state.get("_img_source_id") != ("upload", up.file_id):
    st.session_state.img = up
    st.session_state._img_source_id = ("upload", up.file_id)
    st.session_state.result = None

if st.session_state.img:
    fname = getattr(st.session_state.img, "name", "capture.jpg")
    fsize = st.session_state.img.size / 1024
    fc1, fc2 = st.columns([1, 2.2])
    with fc1:
        st.image(Image.open(st.session_state.img).convert('RGB'), use_container_width=True)
    with fc2:
        st.markdown(f"""
        <div class="file-chip">
          <span>✓</span>
          <div>
            <div class="file-chip-name">{fname}</div>
            <div class="file-chip-meta">{fsize:.1f} KB · loaded</div>
          </div>
        </div>""", unsafe_allow_html=True)
        if st.button("Clear image", key="clear_img"):
            st.session_state.update(img=None, _img_source_id=None, result=None,
                                    _upload_reset=st.session_state._upload_reset+1)
            st.rerun()

# ════════════════════════════════════════════════════════════
# SECTION 02 — MODEL
# ════════════════════════════════════════════════════════════
st.markdown("""
<div class="seq-step">
  <div class="seq-num is-done">2</div>
  <div>
    <div class="seq-title">Model Architecture</div>
    <div class="seq-hint">Choose which network performs the diagnosis</div>
  </div>
  <div class="seq-line"></div>
</div>""", unsafe_allow_html=True)

mcols = st.columns(4, gap="medium")
for col,(k,(name,acc,desc)) in zip(mcols, MODELS_INFO.items()):
    with col:
        active = "is-active" if st.session_state.arch == k else ""
        st.markdown(f"""
        <div class="opt-card {active}">
          <div class="opt-card-top"><span class="opt-card-name">{name}</span><span class="opt-card-val">{acc}</span></div>
          <div class="opt-card-desc">{desc}</div>
        </div>""", unsafe_allow_html=True)
        if st.session_state.arch != k:
            if st.button("Select", key=f"m_{k}", use_container_width=True):
                st.session_state.arch = k; st.session_state.result = None; st.rerun()
        else:
            st.markdown('<div style="text-align:center;color:var(--text-faint);font-size:0.72rem;padding:9px 0;font-family:JetBrains Mono,monospace">SELECTED</div>', unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════
# SECTION 03 — EXPLAINABILITY METHOD
# ════════════════════════════════════════════════════════════
st.markdown("""
<div class="seq-step">
  <div class="seq-num is-done">3</div>
  <div>
    <div class="seq-title">Explainability Method</div>
    <div class="seq-hint">Choose how the AI's reasoning is visualized</div>
  </div>
  <div class="seq-line"></div>
</div>""", unsafe_allow_html=True)

xcols = st.columns(3, gap="medium")
for col,(k,(name,q,desc)) in zip(xcols, XAI_INFO.items()):
    with col:
        active = "is-active" if st.session_state.xai == k else ""
        st.markdown(f"""
        <div class="opt-card {active}">
          <div class="opt-card-top"><span class="opt-card-name">{name}</span><span class="opt-card-val">{q}</span></div>
          <div class="opt-card-desc">{desc}</div>
        </div>""", unsafe_allow_html=True)
        if st.session_state.xai != k:
            if st.button("Select", key=f"x_{k}", use_container_width=True):
                st.session_state.xai = k; st.session_state.result = None; st.rerun()
        else:
            st.markdown('<div style="text-align:center;color:var(--text-faint);font-size:0.72rem;padding:9px 0;font-family:JetBrains Mono,monospace">SELECTED</div>', unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════
# SECTION 04 — RUN
# ════════════════════════════════════════════════════════════
st.markdown('<div style="height:30px"></div>', unsafe_allow_html=True)
rcol = st.columns([1,1,1])[1]
with rcol:
    st.markdown('<div class="run-btn-wrap">', unsafe_allow_html=True)
    run_clicked = st.button("🔬 Run Analysis", type="primary", use_container_width=True,
                            disabled=st.session_state.img is None)
    st.markdown('</div>', unsafe_allow_html=True)
    if st.session_state.img is None:
        st.markdown('<div style="text-align:center;color:var(--text-faint);font-size:0.75rem;margin-top:8px">Upload an X-ray above to enable analysis</div>', unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════
# RUN ANALYSIS
# ════════════════════════════════════════════════════════════
if run_clicked and st.session_state.img is not None:
    arch, xm = st.session_state.arch, st.session_state.xai
    pil = Image.open(st.session_state.img).convert('RGB')
    rgb, tensor = preprocess(pil)
    with st.spinner("Running inference..."):
        model = get_model(arch)
        pred, conf, probs = infer(model, tensor)
    with st.spinner(f"Generating {xm} heatmap..."):
        if xm == 'Grad-CAM': exp = run_gradcam(model, arch, tensor, rgb)
        elif xm == 'LIME':   exp = run_lime(model, rgb)
        else:                exp = run_shap(model, tensor, rgb)
    st.session_state.result = dict(arch=arch, xm=xm, pil=pil, pred=pred, conf=conf, probs=probs, exp=exp)

result = st.session_state.result

# ════════════════════════════════════════════════════════════
# SECTION 05 — RESULTS  (appears below once analysis has run)
# ════════════════════════════════════════════════════════════
st.markdown(f"""
<div class="seq-step">
  <div class="seq-num {'is-done' if result else ''}">{"✓" if result else "4"}</div>
  <div>
    <div class="seq-title">Diagnosis & Explainability</div>
    <div class="seq-hint">Results appear here after running the analysis</div>
  </div>
  <div class="seq-line"></div>
</div>""", unsafe_allow_html=True)

if result is None:
    st.markdown("""
    <div class="empty-state">
      <div class="empty-icon">🫁</div>
      <div class="empty-title">No analysis yet</div>
      <div class="empty-sub">Complete steps 1–3 above, then click "Run Analysis" to see the diagnosis and explainability heatmap here.</div>
    </div>""", unsafe_allow_html=True)
else:
    adisp = MODELS_INFO[result['arch']][0]
    pred, conf, probs, pil, exp, xm = result['pred'], result['conf'], result['probs'], result['pil'], result['exp'], result['xm']

    st.markdown(f"""
    <div class="info-strip">
      <span class="info-item">MODEL <b>{adisp}</b></span>
      <span class="info-item">METHOD <b>{xm}</b></span>
      <span class="info-item">DEVICE <b>{"GPU" if DEVICE.type=="cuda" else "CPU"}</b></span>
      <span class="info-item">FILE <b>{getattr(st.session_state.img,"name","capture.jpg")}</b></span>
      <span class="info-item">TIME <b>{datetime.now().strftime("%H:%M:%S")}</b></span>
    </div>""", unsafe_allow_html=True)

    is_n = pred == "NORMAL"
    st.markdown(f"""
    <div class="hero {'hero-n' if is_n else 'hero-p'}">
      <div class="hero-icon">{'✓' if is_n else '⚠'}</div>
      <div>
        <div class="hero-label">{pred}</div>
        <div class="hero-sub">{adisp} · {xm} explanation</div>
      </div>
      <div class="hero-conf">
        <div class="hero-conf-lbl">Confidence</div>
        <div class="hero-conf-val">{conf:.1%}</div>
      </div>
    </div>""", unsafe_allow_html=True)
    st.markdown(EKG_SVG, unsafe_allow_html=True)

    c1, c2 = st.columns([1, 1.5], gap="large")
    with c1:
        st.markdown('<div class="panel"><div class="panel-title">Original X-Ray</div>', unsafe_allow_html=True)
        st.image(pil, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    with c2:
        rows = "".join([
            f"""<div class="prow"><span class="pname">{cls}</span>
                <span class="pval {'pval-n' if cls=='NORMAL' else 'pval-p'}">{prob:.1%}</span></div>
                <div class="pbg"><div class="{'pb-n' if cls=='NORMAL' else 'pb-p'}" style="width:{prob*100:.1f}%"></div></div>"""
            for cls, prob in zip(CLASSES, probs)
        ])
        st.markdown(f'<div class="panel"><div class="panel-title">Class Probabilities</div>{rows}</div>',
                    unsafe_allow_html=True)

    interps = {
        'Grad-CAM': {'NORMAL': 'Model scanned global lung texture and bilateral symmetry — no focal consolidation detected, consistent with healthy parenchyma.',
                     'PNEUMONIA': 'Model concentrated on consolidation zones — high activation in the suspected infiltration area indicates pathological opacity.'},
        'LIME':     {'NORMAL': 'No dominant superpixels found — the prediction is driven by a uniform, healthy tissue distribution across both lung fields.',
                     'PNEUMONIA': 'Superpixels in the affected lung segment drove the classification — the pathological region was successfully isolated.'},
        'SHAP':     {'NORMAL': 'Pixel contributions are distributed evenly, consistent with normal chest anatomy and no focal abnormality.',
                     'PNEUMONIA': 'High SHAP values concentrate in the infiltration zone — a radiodense opacity consistent with pneumonia.'},
    }
    legends = {
        'Grad-CAM': 'Warm tones = high attention &nbsp;·&nbsp; cool tones = low attention',
        'LIME':     'Teal tint = positive influence &nbsp;·&nbsp; rest = not influential',
        'SHAP':     'Warm tones = high contribution &nbsp;·&nbsp; cool tones = low contribution',
    }

    st.markdown(f'<div class="panel"><div class="panel-title">Explainability — {xm}<span class="panel-badge">{xm}</span></div>',
               unsafe_allow_html=True)
    x1, x2, x3 = st.columns([1,1,1.1], gap="large")
    with x1:
        st.markdown('<div class="img-frame-lbl">Original</div><div class="img-frame">', unsafe_allow_html=True)
        st.image(pil, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    with x2:
        st.markdown(f'<div class="img-frame-lbl">{xm} Heatmap</div><div class="img-frame">', unsafe_allow_html=True)
        st.image(exp, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    with x3:
        st.markdown(f"""
        <div class="img-frame-lbl" style="text-align:left">Interpretation</div>
        <div class="interp-block">{interps[xm][pred]}</div>
        <div class="img-frame-lbl" style="text-align:left">Reading the heatmap</div>
        <div class="legend-block">{legends[xm]}</div>
        """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    nc1, nc2 = st.columns(2)
    with nc1:
        if st.button("Run again on same image", use_container_width=True):
            st.session_state.result = None; st.rerun()
    with nc2:
        if st.button("Save report", use_container_width=True):
            st.toast("Analysis complete ✓")