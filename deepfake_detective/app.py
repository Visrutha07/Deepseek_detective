"""
DeepFake Detective — Main Application
Run: python app.py
"""

import os
import gradio as gr
from dotenv import load_dotenv

from modules.video_analysis import analyze_video
from modules.audio_analysis import analyze_audio
from modules.fusion import fuse_scores, build_summary

load_dotenv()

RD_API_KEY = os.getenv("REALITY_DEFENDER_API_KEY", "")

VERDICT_STYLES = {
    "REAL":        ("✅", "#22c55e", "#052e16"),
    "LIKELY REAL": ("🟢", "#84cc16", "#1a2e05"),
    "UNCERTAIN":   ("⚠️",  "#eab308", "#422006"),
    "LIKELY FAKE": ("🟠", "#f97316", "#431407"),
    "FAKE":        ("🚨", "#ef4444", "#450a0a"),
    "UNKNOWN":     ("❓", "#6b7280", "#111827"),
}


def run_analysis(media_file, rd_key_input, progress=gr.Progress()):
    if media_file is None:
        return (
            "<div style='padding:40px;text-align:center;color:#6b7280'>No file uploaded</div>",
            _score_bar(None), _score_bar(None), _score_bar(None),
            "Please upload a video or audio file to begin.", "",
            _audio_method_banner(None),
        )

    file_path = media_file
    rd_key = (rd_key_input or "").strip() or RD_API_KEY
    print(f"Received file: {file_path}, Reality Defender key provided: {'Yes' if rd_key else 'No'}")
    progress(0.05, desc="Starting video analysis...")
    video_result = {"video_score": None, "explanation": "", "error": None,
                    "frames_analyzed": 0, "frames_flagged": 0}

    ext = os.path.splitext(file_path)[1].lower()
    is_video = ext in (".mp4", ".mov", ".avi", ".mkv", ".webm")

    if is_video:
        def vid_prog(p, msg):
            progress(0.05 + p * 0.45, desc=msg)
        video_result = analyze_video(file_path, "", progress_callback=vid_prog)
    else:
        video_result["explanation"] = "No video track — audio-only file."

    progress(0.55, desc="Starting audio analysis...")

    def aud_prog(p, msg):
        progress(0.55 + p * 0.35, desc=msg)

    audio_result = analyze_audio(file_path, rd_key, progress_callback=aud_prog)

    progress(0.93, desc="Fusing scores...")
    fusion = fuse_scores(
        video_result.get("video_score"),
        audio_result.get("audio_score"),
    )
    progress(1.0, desc="Done")

    return (
        _verdict_html(fusion),
        _score_bar(fusion.get("final_score"), label="Overall"),
        _score_bar(video_result.get("video_score"), label="Video"),
        _score_bar(audio_result.get("audio_score"), label="Audio"),
        build_summary(fusion, video_result, audio_result),
        _debug_panel(video_result, audio_result, fusion),
        _audio_method_banner(audio_result.get("method")),
    )


def _audio_method_banner(method) -> str:
    """Visible banner showing whether Reality Defender or MFCC was used."""
    if method is None:
        return ""
    if method == "api":
        return """
<div style="background:#052e16;border:1px solid #22c55e;border-radius:10px;
            padding:12px 16px;display:flex;align-items:center;gap:10px;margin:4px 0;">
  <span style="font-size:20px">✅</span>
  <div>
    <div style="font-size:13px;font-weight:600;color:#22c55e">Reality Defender API — Active</div>
    <div style="font-size:11px;color:#4ade80;margin-top:2px">Audio scored using Reality Defender cloud model</div>
  </div>
</div>"""
    elif method == "heuristic":
        return """
<div style="background:#422006;border:1px solid #f97316;border-radius:10px;
            padding:12px 16px;display:flex;align-items:center;gap:10px;margin:4px 0;">
  <span style="font-size:20px">⚠️</span>
  <div>
    <div style="font-size:13px;font-weight:600;color:#f97316">MFCC Heuristic — Fallback Mode</div>
    <div style="font-size:11px;color:#fb923c;margin-top:2px">No API key found — using local MFCC analysis instead</div>
  </div>
</div>"""
    elif method == "failed":
        return """
<div style="background:#450a0a;border:1px solid #ef4444;border-radius:10px;
            padding:12px 16px;display:flex;align-items:center;gap:10px;margin:4px 0;">
  <span style="font-size:20px">🚨</span>
  <div>
    <div style="font-size:13px;font-weight:600;color:#ef4444">Audio Analysis Failed</div>
    <div style="font-size:11px;color:#f87171;margin-top:2px">Could not extract or analyze audio from this file</div>
  </div>
</div>"""
    return ""


def _verdict_html(fusion: dict) -> str:
    verdict = fusion.get("verdict", "UNKNOWN")
    score   = fusion.get("final_score")
    icon, fg, bg = VERDICT_STYLES.get(verdict, VERDICT_STYLES["UNKNOWN"])
    pct = f"{int((score or 0)*100)}%" if score is not None else "N/A"
    return f"""
<div style="background:{bg};border:2px solid {fg};border-radius:16px;
            padding:28px 32px;text-align:center;margin:8px 0;">
  <div style="font-size:48px;margin-bottom:8px">{icon}</div>
  <div style="font-size:36px;font-weight:800;color:{fg};letter-spacing:-0.02em">{verdict}</div>
  <div style="font-size:16px;color:{fg};opacity:0.85;margin-top:6px">{pct} likelihood of AI generation</div>
</div>"""


def _score_bar(score, label: str = "") -> str:
    if score is None:
        return f"""<div style="background:#1f2937;border-radius:10px;padding:14px 18px;margin:4px 0">
  <div style="font-size:13px;color:#9ca3af;margin-bottom:6px">{label or "Score"}</div>
  <div style="font-size:13px;color:#6b7280">N/A — not analyzed</div></div>"""
    pct   = int(score * 100)
    color = _score_color(score)
    return f"""<div style="background:#1f2937;border-radius:10px;padding:14px 18px;margin:4px 0">
  <div style="display:flex;justify-content:space-between;margin-bottom:8px">
    <span style="font-size:13px;color:#d1d5db">{label or "Score"}</span>
    <span style="font-size:14px;font-weight:700;color:{color}">{pct}%</span>
  </div>
  <div style="background:#374151;border-radius:4px;height:8px;overflow:hidden">
    <div style="width:{pct}%;height:100%;background:{color};border-radius:4px"></div>
  </div></div>"""


def _score_color(score: float) -> str:
    if score < 0.2: return "#22c55e"
    if score < 0.4: return "#84cc16"
    if score < 0.6: return "#eab308"
    if score < 0.8: return "#f97316"
    return "#ef4444"


def _debug_panel(video: dict, audio: dict, fusion: dict) -> str:
    method = audio.get("method", "N/A")
    method_label = "✅ Reality Defender API" if method == "api" else "⚠️ MFCC heuristic (fallback)"
    lines = [
        "### Debug / Technical Details", "",
        f"**Video score:** {video.get('video_score', 'N/A')}",
        f"**Frames analyzed:** {video.get('frames_analyzed', 'N/A')}",
        f"**Frames flagged:** {video.get('frames_flagged', 'N/A')}",
        f"**Models used:** {video.get('models_used', 'N/A')}",
        f"**Threshold used:** {video.get('threshold_used', 'N/A')}",
        f"**Audio score:** {audio.get('audio_score', 'N/A')}",
        f"**Audio method:** {method_label}",
        f"**Fusion weights:** {fusion.get('weights_used', {})}",
        f"**Final fused score:** {fusion.get('final_score', 'N/A')}",
    ]
    errs = [e for e in [video.get("error"), audio.get("error")] if e]
    if errs:
        lines.append(f"\n⚠️ **Errors:** {'; '.join(errs)}")
    return "\n".join(lines)


CSS = """
body, .gradio-container { background: #0f172a !important; }
.gr-panel { background: #1e293b !important; border: 1px solid #334155 !important; border-radius: 12px !important; }
.gr-button-primary { background: #6d28d9 !important; border: none !important; }
.gr-button-primary:hover { background: #7c3aed !important; }
footer { display: none !important; }
"""

with gr.Blocks(title="DeepFake Detective", css=CSS,
               theme=gr.themes.Base(primary_hue="violet", neutral_hue="slate",
                                    font=["DM Sans", "sans-serif"])) as demo:

    gr.Markdown("""
# 🔍 DeepFake Detective
### Trust, but Verify — AI-powered confidence scoring for video & audio media
---
""")

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### Upload Media")
            media_input = gr.File(
                label="Video or Audio File",
                file_types=[".mp4", ".mov", ".avi", ".mkv", ".webm", ".mp3", ".wav", ".m4a"],
            )

            gr.Markdown("### API Keys *(optional)*")
            with gr.Accordion("🔑 Configure API Keys", open=False):
                rd_key = gr.Textbox(
                    label="Reality Defender API Key (audio analysis)",
                    placeholder="Get 50 free scans at realitydefender.com",
                    type="password",
                )
                gr.Markdown("""
> **No key?** Audio automatically falls back to local MFCC heuristic.
> Video runs fully locally — no key needed at all.
""")

            analyze_btn = gr.Button("🔍 Analyze Media", variant="primary", size="lg")

            gr.Markdown("""
---
**Supported formats:** MP4, MOV, AVI, MKV, WebM, MP3, WAV, M4A

**Video pipeline:**
- Wvolf ViT (98.7%) — 40% weight
- prithivMLmods SigLIP (94.4%) — 30% weight
- Naman712 ResNext+LSTM temporal — 20% weight
- prithivMLmods ViT v2 (92.1%) — 10% weight
- Face cropping via OpenCV
- Detection threshold: 0.3

**Audio pipeline:**
- Reality Defender API → auto fallback to MFCC heuristic

**Fusion:** 60% video + 40% audio
""")

        with gr.Column(scale=2):
            gr.Markdown("### Verdict")
            verdict_out = gr.HTML(
                value="<div style='padding:40px;text-align:center;color:#6b7280'>Upload a file and click Analyze to begin</div>"
            )

            gr.Markdown("### Audio Analysis Method")
            audio_method_out = gr.HTML(value="")

            gr.Markdown("### Confidence Scores")
            final_bar_out = gr.HTML()
            with gr.Row():
                video_bar_out = gr.HTML()
                audio_bar_out = gr.HTML()

            gr.Markdown("### Analysis Summary")
            summary_out = gr.Markdown()

            with gr.Accordion("🛠 Technical Details", open=False):
                debug_out = gr.Markdown()

    analyze_btn.click(
        fn=run_analysis,
        inputs=[media_input, rd_key],
        outputs=[verdict_out, final_bar_out, video_bar_out, audio_bar_out,
                 summary_out, debug_out, audio_method_out],
    )

    gr.Markdown("""
---
> ⚠️ **Disclaimer:** DeepFake Detective provides probabilistic estimates, not definitive judgments.
> False positives and false negatives are possible. Always corroborate with additional sources.
""")

if __name__ == "__main__":
    demo.launch(share=False, show_error=True)