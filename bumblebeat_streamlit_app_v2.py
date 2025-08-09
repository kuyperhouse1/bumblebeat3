
import streamlit as st
import numpy as np
import base64, io, wave, contextlib, json

st.set_page_config(page_title="Bumblebeat — Heart-Sound Stability (v2)", page_icon="🐝", layout="centered")
st.title("Bumblebeat — Heart-Sound Stability (v2)")
st.caption("Wellness feedback only — not diagnosis. You vs You, with cycle segmentation + whitening.")

# ---------------- WAV decoding ----------------
def parse_wav_bytes(data: bytes):
    bio = io.BytesIO(data)
    with contextlib.closing(wave.open(bio, 'rb')) as wf:
        ch = wf.getnchannels(); sr = wf.getframerate(); sw = wf.getsampwidth(); n = wf.getnframes()
        raw = wf.readframes(n)
    if sw == 1:
        arr = np.frombuffer(raw, dtype=np.uint8).astype(np.int16) - 128; full = 127.0
    elif sw == 2:
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.int32); full = 32767.0
    elif sw == 3:
        a = np.frombuffer(raw, dtype=np.uint8).reshape(-1,3)
        b = (a[:,0].astype(np.int32) | (a[:,1].astype(np.int32)<<8) | (a[:,2].astype(np.int32)<<16))
        sign = (b & 0x800000) != 0; b = b - (1<<24)*sign; arr = b; full = (1<<23) - 1
    elif sw == 4:
        arr = np.frombuffer(raw, dtype=np.int32).astype(np.int64); full = (1<<31) - 1
    else:
        return None, None
    if ch > 1: arr = arr.reshape(-1, ch).mean(axis=1)
    x = (arr / full).astype(np.float32)
    return x, int(sr)

# ---------------- Simple FFT band tools ----------------
def bandpass_fft(x, sr, f1, f2):
    N = len(x)
    X = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(N, d=1.0/sr)
    mask = (freqs >= f1) & (freqs <= f2)
    Xf = np.zeros_like(X); Xf[mask] = X[mask]
    y = np.fft.irfft(Xf, n=N).astype(np.float32)
    return y

def band_energy_ratio(x, sr, band_lo, band_hi, ref_lo=20.0, ref_hi=600.0):
    N = len(x)
    X = np.fft.rfft(x); P = np.abs(X)**2
    freqs = np.fft.rfftfreq(N, d=1.0/sr)
    ref = (freqs >= ref_lo) & (freqs <= ref_hi)
    band = (freqs >= band_lo) & (freqs <= band_hi)
    num = float(np.sum(P[band]) + 1e-12)
    den = float(np.sum(P[ref]) + 1e-12)
    return num / den

def moving_avg(x, win):
    if win <= 1: return x.copy()
    k = int(win)
    ker = np.ones(k, dtype=np.float32) / float(k)
    return np.convolve(x, ker, mode='same')

# ---------------- Cycle segmentation ----------------
def segment_cycles(x, sr):
    # Low-frequency emphasis for heart sounds (S1/S2 ~20-150 Hz)
    lf = bandpass_fft(x, sr, 20.0, 150.0)
    env = np.abs(lf); env = moving_avg(env, int(0.02*sr))  # ~20ms smoothing
    # Peak picking with refractory ~300 ms
    th = np.percentile(env, 75); min_gap = int(0.30 * sr)
    peaks = []; i = 1; N = len(env)
    while i < N-1:
        if env[i] > th and env[i] >= env[i-1] and env[i] >= env[i+1]:
            if not peaks or (i - peaks[-1] > min_gap):
                peaks.append(i); i += min_gap; continue
        i += 1
    # Build cycles between consecutive S1-like peaks
    cycles = []
    if len(peaks) < 3: return cycles
    for a, b in zip(peaks[:-1], peaks[1:]):
        if b <= a: continue
        seg = x[a:b]
        L = 512
        idx = np.linspace(0, len(seg)-1, L)
        seg_r = np.interp(idx, np.arange(len(seg)), seg).astype(np.float32)
        cycles.append(seg_r)
    return cycles

# ---------------- Template whitening ----------------
def build_template(cycles):
    if not cycles: return None
    A = np.stack(cycles, axis=0)  # [n, L]
    norms = np.linalg.norm(A, axis=1, keepdims=True) + 1e-9
    A = A / norms
    template = A.mean(axis=0).astype(np.float32)
    template = template / (np.linalg.norm(template) + 1e-9)
    return template

def residual_ratio(cycles, template):
    if template is None or not cycles: return None
    T = template / (np.linalg.norm(template) + 1e-9)
    ratios = []
    for c in cycles:
        coef = float(np.dot(c, T))
        proj = coef * T
        num = float(np.sum((c - proj)**2))
        den = float(np.sum(c**2) + 1e-12)
        ratios.append(num/den)
    return float(np.median(ratios)) if ratios else None

# ---------------- Murmur energy ratios ----------------
def murmur_ratios(x, sr):
    # Whole-signal high-band ratio as a proxy (150–600 Hz)
    return float(band_energy_ratio(x, sr, 150.0, 600.0, 20.0, 600.0))

# ---------------- Baseline token pack/unpack ----------------
def pack_token(obj: dict) -> str:
    return base64.b64encode(json.dumps(obj).encode('utf-8')).decode('ascii')

def unpack_token(tok: str) -> dict:
    try:
        return json.loads(base64.b64decode(tok.encode('ascii')).decode('utf-8'))
    except Exception:
        return {}

def load_template(tokobj):
    return np.frombuffer(base64.b64decode(tokobj["template"].encode("ascii")), dtype=np.float32)

def load_spec(tokobj):
    return np.frombuffer(base64.b64decode(tokobj["spec"].encode("ascii")), dtype=np.float32)

# ---------------- Scoring & thresholds ----------------
def combine_score(spec_sim, resid_ratio, hi_ratio_diff):
    k = 3.0
    r_sim = np.exp(-k * max(0.0, resid_ratio if resid_ratio is not None else 0.3))
    h_sim = np.exp(-5.0 * max(0.0, hi_ratio_diff))
    sim = 0.55*spec_sim + 0.35*r_sim + 0.10*h_sim
    return float(sim)

def status_from_score(score, calib=None):
    thr_similar = 0.97
    thr_little = 0.93
    if calib and ('mean' in calib) and ('std' in calib) and calib['std'] is not None:
        mu = calib['mean']; sd = calib['std']
        thr_similar = max(0.90, min(0.985, mu - 0.2*sd))
        thr_little  = max(0.85, min(0.97,  mu - 0.6*sd))
    if score >= thr_similar: return "Similar"
    if score >= thr_little: return "A little different (pending)"
    return "Different (needs confirm)"

def band_embed(x, sr, nfft=1024, hop=512, bands=16, fmin=20.0, fmax=600.0):
    if len(x) < nfft: x = np.pad(x, (0, nfft - len(x)))
    w = np.hanning(nfft).astype(np.float32)
    frames = max(1, (len(x)-nfft)//hop + 1)
    freqs = np.fft.rfftfreq(nfft, d=1.0/sr)
    edges = np.geomspace(fmin, fmax, bands+1)
    masks = [(freqs>=edges[i]) & (freqs<edges[i+1]) for i in range(bands)]
    E = np.zeros((frames, bands), dtype=np.float32)
    for i in range(frames):
        seg = x[i*hop:i*hop+nfft] * w
        P = (np.abs(np.fft.rfft(seg))**2).astype(np.float32)
        for b, m in enumerate(masks): E[i,b] = np.log1p(float(np.sum(P[m])))
    mu = E.mean(axis=0); sd = E.std(axis=0)
    feat = np.concatenate([mu, sd]).astype(np.float32)
    feat /= (np.linalg.norm(feat)+1e-9)
    return feat

def cosine(a,b): return float(np.dot(a,b) / (np.linalg.norm(a)*np.linalg.norm(b)+1e-12))

# ---------------- UI ----------------
st.subheader("1) Create your baseline (3 WAVs)")
st.write("Upload exactly 3 WAVs (20–30s) from the same chest spot. We’ll build a cycle template and spectral profile.")
bfiles = st.file_uploader("Baseline WAVs (3 files)", type=["wav"], accept_multiple_files=True, key="baseline")

colA, colB = st.columns(2)
with colA: build = st.button("Build baseline", type="primary")
with colB: clear = st.button("Clear baseline")

if "baseline_tok" not in st.session_state: st.session_state["baseline_tok"] = None
if "calib_scores" not in st.session_state: st.session_state["calib_scores"] = []

if clear:
    st.session_state["baseline_tok"] = None
    st.session_state["calib_scores"] = []
    st.success("Baseline cleared.")

def make_baseline(files):
    feats = []; all_cycles = []; murmur_list = []
    for f in files:
        x, sr = parse_wav_bytes(f.read())
        if x is None: return None
        cycles = segment_cycles(x, sr)
        if len(cycles) < 2: cycles = []
        all_cycles += cycles
        murmur_list.append(murmur_ratios(x, sr))
        feats.append(band_embed(x, sr))
    if not all_cycles: return None
    template = build_template(all_cycles)
    spec = np.mean(np.stack(feats, axis=0), axis=0)
    spec = spec / (np.linalg.norm(spec)+1e-9)
    murmur_med = float(np.median(np.array(murmur_list)))
    tok = pack_token({
        "template": base64.b64encode(template.astype(np.float32).tobytes()).decode("ascii"),
        "spec": base64.b64encode(spec.astype(np.float32).tobytes()).decode("ascii"),
        "murmur": murmur_med,
        "calib": {"mean": None, "std": None, "n": 0}
    })
    return tok

if build:
    if not bfiles or len(bfiles) != 3:
        st.error("Please upload exactly 3 WAV files.")
    else:
        tok = make_baseline(bfiles)
        if tok is None:
            st.error("Could not build baseline (not enough clean cycles). Try re-recording in a quiet room, same spot.")
        else:
            st.session_state["baseline_tok"] = tok
            st.success("Baseline ready (with cycle template + spectral profile).")

if st.session_state["baseline_tok"]:
    st.info("You can **download** your baseline token to reuse later, or paste an existing token below.")
    st.download_button("Download baseline token", data=st.session_state["baseline_tok"], file_name="baseline_token_v2.txt")
    tok_in = st.text_area("Paste an existing baseline token (optional)", value="", height=80, placeholder="Paste token here…")
    if tok_in.strip():
        st.session_state["baseline_tok"] = tok_in.strip()
        st.success("Baseline token replaced from pasted value.")

st.divider()
st.subheader("2) Weekly check-in (1 WAV)")

cfile = st.file_uploader("Check-in WAV", type=["wav"], key="checkin")
analyze = st.button("Analyze")

def analyze_once(tok, file):
    tokobj = unpack_token(tok)
    if not tokobj or "template" not in tokobj: return None
    x, sr = parse_wav_bytes(file.read())
    if x is None: return None
    cycles = segment_cycles(x, sr)
    # residual
    T = load_template(tokobj)
    rr = residual_ratio(cycles, T) if cycles else 0.25
    # spectral
    S0 = load_spec(tokobj); S1 = band_embed(x, sr); ssim = cosine(S0, S1)
    # murmur delta
    hm0 = float(tokobj.get("murmur", 0.0)); hm1 = float(murmur_ratios(x, sr)); hdiff = abs(hm1 - hm0)
    # combine
    sim = combine_score(ssim, rr, hdiff)
    calib = tokobj.get("calib", {"mean": None, "std": None, "n": 0})
    status = status_from_score(sim, calib=calib)
    return {"score": round(sim*100.0,1), "status": status, "rr": rr, "spec_sim": round(ssim,4), "murmur_delta": round(hdiff,4), "tokobj": tokobj}

if analyze:
    tok = st.session_state.get("baseline_tok")
    if not tok:
        st.error("No baseline yet. Please build or paste a baseline token above.")
    elif not cfile:
        st.error("Please upload a check-in WAV.")
    else:
        res = analyze_once(tok, cfile)
        if not res:
            st.error("Analysis failed. Try another recording.")
        else:
            st.metric("Similarity score", f"{res['score']}")
            st.caption("Cycle-template whitening + spectral + murmur features")
            st.write(f"Status: **{res['status']}**")
            with st.expander("Details"):
                st.write(f"Residual ratio (lower is more similar): {res['rr']:.4f}")
                st.write(f"Spectral cosine similarity: {res['spec_sim']:.4f}")
                st.write(f"Murmur ratio delta: {res['murmur_delta']:.4f}")
            # Per-user calibration (last 7 scores)
            score01 = res['score']/100.0
            hist = st.session_state.get("calib_scores", [])
            hist = [score01] + hist
            hist = hist[:7]
            st.session_state["calib_scores"] = hist
            if len(hist) >= 5:
                mu = float(np.mean(hist)); sd = float(np.std(hist))
                res['tokobj']['calib'] = {"mean": mu, "std": sd, "n": len(hist)}
                new_tok = pack_token(res['tokobj'])
                st.download_button("Download updated baseline token (with calibration)", data=new_tok, file_name="baseline_token_v2_calibrated.txt")

st.divider()
st.caption("© Bumblebeat — wellness feedback, not diagnosis.")
