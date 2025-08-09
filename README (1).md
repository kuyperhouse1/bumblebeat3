
# Bumblebeat — Heart-Sound Stability (v2)

**Wellness feedback only — not diagnosis.**
**You vs You** with cycle segmentation, template whitening, and murmur ratios.

## What this app does
- Build a baseline from **3 WAV** stethoscope recordings (same spot, 20–30s).
- Extract a cycle **template** (S1/S2 aligned) and a spectral profile.
- Weekly check-in compares to your baseline using:
  - Spectral cosine similarity
  - **Residual energy ratio** after whitening (lower = more similar)
  - **Murmur energy ratio** delta (150–600 Hz)
- Combines these into a stricter **Similarity score**:
  - **Similar** (stable)
  - **A little different (pending)** — retake up to 3 times to confirm
  - **Different (needs confirm)** — retake as above and consider sharing audio at next visit

## Repo layout
```
bumblebeat-streamlit-v2/
├─ bumblebeat_streamlit_app_v2.py
├─ requirements.txt
├─ .gitignore
└─ README.md
```

## Run locally
```bash
pip install -r requirements.txt
streamlit run bumblebeat_streamlit_app_v2.py
```

## Deploy on Streamlit Community Cloud
1. Push this folder to a new GitHub repo.
2. Go to https://streamlit.io → Community Cloud → **New app**.
3. Pick your repo; set main file to `bumblebeat_streamlit_app_v2.py`.
4. **Deploy**. You’ll get a public URL.

## Notes
- WAV PCM (8/16/24/32 bit) mono/stereo supported; mono preferred.
- Consistent placement and quiet environment matter a lot.
- This is a **non-diagnostic** demo (you‑vs‑you only).
