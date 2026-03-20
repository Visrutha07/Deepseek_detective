# 🔍 DeepFake Detective

**Trust, but Verify** — AI-powered confidence scoring for video and audio media.

---

## Quick Start (VS Code)

### 1. Clone / open the project
```bash
cd deepfake_detective
```

### 2. Create a virtual environment
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

> **Note:** Make sure `ffmpeg` is installed on your system:
> - **Windows:** `winget install ffmpeg` or download from https://ffmpeg.org
> - **macOS:** `brew install ffmpeg`
> - **Linux:** `sudo apt install ffmpeg`

### 4. Set up API keys (optional but recommended)

```bash
cp .env.example .env
# Then edit .env and add your keys
```

| API | Free tier | Sign up |
|-----|-----------|---------|
| Hive Moderation | Free tier available | https://hivemoderation.com |
| Reality Defender | 50 scans/month free | https://app.realitydefender.com |

> **No keys?** The app still runs — video uses simulated scores, audio uses a local MFCC heuristic.

### 5. Run the app
```bash
python app.py
```

Open your browser at: **http://localhost:7860**

---

## Project Structure

```
deepfake_detective/
├── app.py                    # Gradio UI + orchestration
├── requirements.txt
├── .env.example              # API key template
└── modules/
    ├── video_analysis.py     # Frame extraction + Hive API
    ├── audio_analysis.py     # ffmpeg + Reality Defender API / MFCC fallback
    └── fusion.py             # Score combination + verdict
```

## How It Works

```
Upload (MP4/WAV/MP3)
       │
       ├──► Frame extraction (OpenCV, every 15th frame)
       │         │
       │         └──► Hive Moderation API → per-frame fake score
       │                   │
       │              Aggregate → VIDEO SCORE (avg of frame scores)
       │
       ├──► Audio extraction (ffmpeg → 16kHz WAV)
       │         │
       │         └──► Reality Defender API → AUDIO SCORE
       │              (fallback: MFCC heuristic via librosa)
       │
       └──► Score Fusion (60% video + 40% audio)
                 │
            FINAL SCORE + VERDICT + EXPLANATION
```

## Confidence Score Definition

The final score is a **weighted average** of two independently computed scores:

- **Video score:** Mean of per-frame softmax outputs from the Hive API classifier
- **Audio score:** Reality Defender's deepfake probability (or MFCC heuristic fallback)
- **Fusion:** `final = 0.6 × video_score + 0.4 × audio_score`

| Score range | Verdict |
|-------------|---------|
| 0–20% | ✅ REAL |
| 20–40% | 🟢 LIKELY REAL |
| 40–60% | ⚠️ UNCERTAIN |
| 60–80% | 🟠 LIKELY FAKE |
| 80–100% | 🚨 FAKE |

---

## Datasets for Testing

| Dataset | Where to get it |
|---------|-----------------|
| DFDC (Facebook) | https://www.kaggle.com/competitions/deepfake-detection-challenge |
| FaceForensics++ | https://github.com/ondyari/FaceForensics |
| Celeb-DF v2 | https://github.com/yuezunli/celeb-deepfakeforensics |

## Disclaimer

DeepFake Detective provides **probabilistic estimates**, not definitive verdicts.
False positives and false negatives are possible. Always corroborate findings
with additional sources before making decisions based on this tool.
