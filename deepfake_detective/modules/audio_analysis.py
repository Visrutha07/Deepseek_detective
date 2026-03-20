"""
Module 2: Audio Analysis
Uses the official Reality Defender Python SDK for audio deepfake detection.
Falls back to local MFCC-based heuristic if SDK unavailable or key missing.

Install SDK first: pip install realitydefender
"""

import os
import subprocess
import tempfile
import logging
import numpy as np

logger = logging.getLogger(__name__)


def extract_audio(input_path: str, output_wav: str) -> bool:
    """Extract audio from video or audio file to WAV using ffmpeg."""
    cmd = [
        "ffmpeg", "-y",
        "-i", input_path,
        "-vn",
        "-acodec", "pcm_s16le",
        "-ar", "16000",
        "-ac", "1",
        output_wav
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if result.returncode != 0:
            logger.error(f"ffmpeg error: {result.stderr}")
            return False
        logger.info(f"Audio extracted → {output_wav}")
        return True
    except (subprocess.TimeoutExpired, FileNotFoundError) as e:
        logger.error(f"ffmpeg failed: {e}")
        return False


def score_audio_reality_defender(wav_path: str, api_key: str) -> dict:
    """
    Score audio using the official Reality Defender Python SDK.
    SDK handles upload + polling automatically.
    Install: pip install realitydefender
    """
    try:
        import asyncio
        from realitydefender import RealityDefender

        async def _run():
            rd = RealityDefender(api_key=api_key.strip())
            logger.info(f"Uploading to Reality Defender SDK (key: {api_key[:12]}...)...")

            # Upload file
            response = await rd.upload(file_path=wav_path)
            logger.info(f"Upload response: {response}")

            # Extract request_id
            request_id = (
                response.get("request_id") or
                response.get("requestId") or
                response.get("id") or
                response.get("data", {}).get("requestId")
            )

            if not request_id:
                logger.warning(f"No request_id in upload response: {response}")
                # Try getting score directly from upload response
                score = (
                    response.get("score") or
                    response.get("fake_probability") or
                    response.get("data", {}).get("score")
                )
                return float(score) if score is not None else None

            # Get result
            logger.info(f"Polling result for request_id: {request_id}...")
            result = await rd.get_result(request_id=request_id)
            logger.info(f"RD result: {result}")

            # Extract score from all known locations
            score = (
                result.get("score") or
                result.get("fake_probability") or
                result.get("data", {}).get("score") or
                result.get("result", {}).get("score") or
                result.get("results", {}).get("audio", {}).get("score") or
                result.get("models", {}).get("audio", {}).get("score")
            )
            return float(score) if score is not None else None

        score = asyncio.run(_run())

        if score is not None:
            logger.info(f"Reality Defender audio score: {score}")
            return {"score": score}
        else:
            logger.warning("SDK returned no parseable score")
            return {"score": None, "error": "No score in SDK response"}

    except ImportError:
        logger.warning("realitydefender SDK not installed — run: pip install realitydefender")
        return {"score": None, "error": "SDK not installed — run: pip install realitydefender"}
    except Exception as e:
        logger.error(f"Reality Defender SDK error: {type(e).__name__}: {e}")
        return {"score": None, "error": str(e)}


def _local_mfcc_heuristic(wav_path: str) -> float:
    """
    Fallback: MFCC-based heuristic when API is unavailable.
    Detects synthetic speech via spectral statistics.
    """
    try:
        import librosa
        y, sr = librosa.load(wav_path, sr=16000, mono=True)

        if len(y) < sr * 0.5:
            return 0.5

        mfcc       = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
        mfcc_delta = librosa.feature.delta(mfcc)

        mfcc_var      = float(np.mean(np.var(mfcc, axis=1)))
        spectral_flux = float(np.mean(np.abs(np.diff(mfcc, axis=1))))
        delta_var     = float(np.mean(np.var(mfcc_delta, axis=1)))

        norm_var   = max(0, min(1, 1.0 - (mfcc_var / 80.0)))
        norm_flux  = max(0, min(1, 1.0 - (spectral_flux / 5.0)))
        norm_delta = max(0, min(1, 1.0 - (delta_var / 30.0)))

        score = 0.4 * norm_var + 0.35 * norm_flux + 0.25 * norm_delta
        logger.info(f"MFCC score: {score:.3f} (var={mfcc_var:.1f}, flux={spectral_flux:.2f}, delta={delta_var:.1f})")
        return round(float(score), 4)

    except Exception as e:
        logger.error(f"MFCC heuristic failed: {e}")
        return 0.5


def analyze_audio(input_path: str, api_key: str, progress_callback=None) -> dict:
    """
    Full audio analysis pipeline.
    Uses Reality Defender SDK if key present, falls back to MFCC otherwise.
    """
    if progress_callback:
        progress_callback(0.1, "Extracting audio track...")

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        wav_path = tmp.name

    try:
        success = extract_audio(input_path, wav_path)
        if not success:
            return {
                "audio_score": None,
                "method": "failed",
                "explanation": "Could not extract audio — file may be silent or video-only.",
                "error": "ffmpeg extraction failed"
            }

        if progress_callback:
            progress_callback(0.4, "Analyzing audio...")

        clean_key = (api_key or "").strip()
        use_api = bool(clean_key and clean_key != "your_reality_defender_key_here")

        score  = None
        method = "heuristic"

        if use_api:
            if progress_callback:
                progress_callback(0.5, "Uploading to Reality Defender SDK...")
            result = score_audio_reality_defender(wav_path, clean_key)
            score  = result.get("score")
            method = "api"

            if score is None:
                err = result.get("error", "Unknown")
                logger.warning(f"SDK gave no score ({err}) — falling back to MFCC")
                if progress_callback:
                    progress_callback(0.7, "Falling back to MFCC heuristic...")
                score  = _local_mfcc_heuristic(wav_path)
                method = "heuristic"
        else:
            if progress_callback:
                progress_callback(0.5, "No API key — running MFCC heuristic...")
            logger.info("No Reality Defender key — using MFCC heuristic")
            score = _local_mfcc_heuristic(wav_path)

        return {
            "audio_score": round(float(score), 4),
            "method": method,
            "explanation": _build_audio_explanation(score, method),
            "error": None,
        }

    except Exception as e:
        logger.error(f"Audio analysis failed: {e}")
        return {"audio_score": None, "method": "failed", "explanation": "", "error": str(e)}

    finally:
        if os.path.exists(wav_path):
            os.remove(wav_path)


def _build_audio_explanation(score: float, method: str) -> str:
    method_note = (
        " [Reality Defender API]" if method == "api"
        else " [MFCC heuristic — add Reality Defender key for better accuracy]"
    )
    if score < 0.2:
        return f"Voice characteristics appear natural. Prosody, pitch, and spectral texture consistent with authentic audio.{method_note}"
    elif score < 0.4:
        return f"Minor audio anomalies — possible compression artifacts or background noise.{method_note}"
    elif score < 0.6:
        return f"Moderate synthetic speech indicators: reduced prosodic variation or uniform pitch contours.{method_note}"
    elif score < 0.8:
        return f"Significant voice cloning indicators: unnatural spectral uniformity or absence of natural breath patterns.{method_note}"
    else:
        return f"Strong synthetic audio indicators: highly uniform pitch or spectral signatures typical of TTS systems.{method_note}"