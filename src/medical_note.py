from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


SCHEMA_KEYS = {
    "patient_complaints": list,
    "anamnesis": str,
    "doctor_recommendations": list,
    "is_urgent": bool,
}


SYSTEM_PROMPT = """Ты медицинский ассистент. Извлекай только факты из транскрипта приема.
Верни строго валидный JSON без Markdown и комментариев со структурой:
{
  "patient_complaints": ["..."],
  "anamnesis": "...",
  "doctor_recommendations": ["..."],
  "is_urgent": true
}
Если назначения, лекарства или дозировки не прозвучали, верни пустой массив doctor_recommendations.
is_urgent=true, если в тексте есть признаки экстренного состояния."""


def extract_json_object(content: str) -> dict[str, Any]:
    cleaned = content.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        cleaned = cleaned.removeprefix("json").strip()

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError(f"Model response does not contain a JSON object: {content}")
    return json.loads(cleaned[start : end + 1])


def run_ffmpeg(video_path: Path, audio_path: Path, seconds: int | None) -> None:
    command = [
        "ffmpeg",
        "-y",
        "-ss",
        "00:00:00",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        str(audio_path),
    ]
    if seconds is not None:
        command[4:4] = ["-t", str(seconds)]
    subprocess.run(command, check=True)


def transcribe(audio_path: Path, transcript_path: Path, model_size: str) -> str:
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError(
            "faster-whisper is not installed. Run: pip install -r requirements.txt"
        ) from exc

    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    segments, _info = model.transcribe(
        str(audio_path),
        language="ru",
        vad_filter=True,
        beam_size=5,
    )
    transcript = "\n".join(
        f"[{segment.start:.2f}-{segment.end:.2f}] {segment.text.strip()}"
        for segment in segments
        if segment.text.strip()
    )
    transcript_path.write_text(transcript + "\n", encoding="utf-8")
    return transcript


def summarize_with_openrouter(transcript: str, model: str) -> dict[str, Any]:
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY is not set. Create an API key in OpenRouter "
            "and run: export OPENROUTER_API_KEY='your_key_here'"
        )

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": transcript},
        ],
        "temperature": 0,
        "max_tokens": 1200,
        "response_format": {"type": "json_object"},
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    if os.getenv("OPENROUTER_SITE_URL"):
        headers["HTTP-Referer"] = os.environ["OPENROUTER_SITE_URL"]
    if os.getenv("OPENROUTER_APP_NAME"):
        headers["X-Title"] = os.environ["OPENROUTER_APP_NAME"]

    request = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"OpenRouter request failed: HTTP {exc.code} {exc.reason}. {error_body}"
        ) from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise RuntimeError(f"OpenRouter request failed: {exc}") from exc

    content = body["choices"][0]["message"]["content"]
    return extract_json_object(content)


def validate_result(result: dict[str, Any]) -> dict[str, Any]:
    for key, expected_type in SCHEMA_KEYS.items():
        if key not in result:
            raise ValueError(f"Missing key in result: {key}")
        if not isinstance(result[key], expected_type):
            raise TypeError(f"{key} must be {expected_type.__name__}")
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ASR + JSON summarization pipeline for medical visit audio."
    )
    parser.add_argument("--input", default="data/patient_video.mp4", help="Video or audio source.")
    parser.add_argument("--audio", default="data/patient_audio.wav", help="Extracted WAV path.")
    parser.add_argument("--transcript", default="data/transcript.txt", help="ASR output path.")
    parser.add_argument("--result", default="result.json", help="Final JSON path.")
    parser.add_argument(
        "--seconds",
        type=int,
        default=None,
        help="Optional clip length in seconds. Omit it to process the full file.",
    )
    parser.add_argument("--whisper-model", default="small", help="faster-whisper model size.")
    parser.add_argument("--llm-model", default="anthropic/claude-3.5-haiku", help="OpenRouter model name.")
    parser.add_argument(
        "--skip-asr",
        action="store_true",
        help="Read existing transcript instead of running Whisper.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_path = Path(args.input)
    audio_path = Path(args.audio)
    transcript_path = Path(args.transcript)
    result_path = Path(args.result)

    audio_path.parent.mkdir(parents=True, exist_ok=True)
    transcript_path.parent.mkdir(parents=True, exist_ok=True)

    if not args.skip_asr:
        if input_path.suffix.lower() in {".mp4", ".mov", ".m4v", ".avi", ".mkv"}:
            run_ffmpeg(input_path, audio_path, args.seconds)
        else:
            audio_path = input_path
        transcript = transcribe(audio_path, transcript_path, args.whisper_model)
    else:
        transcript = transcript_path.read_text(encoding="utf-8")

    result = summarize_with_openrouter(transcript, args.llm_model)
    validate_result(result)
    result_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())