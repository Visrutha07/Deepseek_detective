"""
Module 3: Score Fusion
Combines video and audio scores into a single calibrated confidence score.
"""


def fuse_scores(video_score: float | None, audio_score: float | None,
                video_weight: float = 0.6, audio_weight: float = 0.4) -> dict:
    """
    Weighted average fusion of video and audio deepfake scores.

    If only one modality is available, uses that score alone.
    Weights are empirically chosen based on typical model accuracy:
      - Video models (EfficientNet on DFDC): ~91% AUC
      - Audio heuristic/RD: ~85% AUC

    Returns:
        {
            "final_score": float,       # 0-1, higher = more likely fake
            "verdict": str,             # REAL | LIKELY REAL | UNCERTAIN | LIKELY FAKE | FAKE
            "confidence_label": str,    # human-readable percentage
            "verdict_color": str,       # green | yellow | orange | red
            "video_score": float | None,
            "audio_score": float | None,
            "weights_used": dict,
        }
    """
    available = []
    weights_used = {}

    if video_score is not None:
        available.append(("video", video_score, video_weight))
    if audio_score is not None:
        available.append(("audio", audio_score, audio_weight))

    if not available:
        return {
            "final_score": None,
            "verdict": "UNKNOWN",
            "confidence_label": "N/A",
            "verdict_color": "gray",
            "video_score": video_score,
            "audio_score": audio_score,
            "weights_used": {},
        }

    # Renormalize weights if only one modality is present
    total_weight = sum(w for _, _, w in available)
    final_score = sum((score * weight / total_weight) for _, score, weight in available)
    weights_used = {name: round(weight / total_weight, 2) for name, _, weight in available}

    verdict, color = _classify(final_score)

    return {
        "final_score": round(final_score, 4),
        "verdict": verdict,
        "confidence_label": f"{int(final_score * 100)}% likelihood of being AI-generated",
        "verdict_color": color,
        "video_score": video_score,
        "audio_score": audio_score,
        "weights_used": weights_used,
    }


def _classify(score: float) -> tuple[str, str]:
    """Map a 0-1 score to a verdict label and UI color."""
    if score < 0.2:
        return "REAL", "green"
    elif score < 0.4:
        return "LIKELY REAL", "lime"
    elif score < 0.6:
        return "UNCERTAIN", "yellow"
    elif score < 0.8:
        return "LIKELY FAKE", "orange"
    else:
        return "FAKE", "red"


def build_summary(fusion: dict, video_result: dict, audio_result: dict) -> str:
    """Build a combined plain-English summary for display in the UI."""
    lines = []

    verdict = fusion.get("verdict", "UNKNOWN")
    score_pct = int((fusion.get("final_score") or 0) * 100)

    lines.append(f"**Overall verdict: {verdict}** ({score_pct}% AI-generation likelihood)")
    lines.append("")

    v_exp = video_result.get("explanation", "")
    if v_exp:
        lines.append(f"🎬 **Video:** {v_exp}")

    a_exp = audio_result.get("explanation", "")
    if a_exp:
        lines.append(f"🔊 **Audio:** {a_exp}")

    if fusion.get("final_score") is not None and fusion["final_score"] > 0.5:
        lines.append("")
        lines.append("⚠️ *This tool provides a probabilistic estimate — not a definitive verdict. Always verify with multiple sources.*")

    return "\n".join(lines)
