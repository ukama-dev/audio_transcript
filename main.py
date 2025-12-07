#!/usr/bin/env python3
"""
Audio Transcription Tool

Transcribes .m4a files using Whisper large model with timestamps.
Supports English and German languages.
Uses whisper-cpp (installed via Homebrew).

Usage:
    uv run main.py <audio_file.m4a> [-l en|de] [-v]
"""

import argparse
import os
import re
import subprocess
import sys
import tempfile
import urllib.request
from datetime import datetime
from pathlib import Path

# Model URLs from Hugging Face (ggml format for whisper-cpp)
MODEL_URLS = {
    "large": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3.bin",
}

# Default model directory - can be overridden with WHISPER_MODELS_DIR env var
# Uses ~/.local/share/whisper-cli by default (shared across projects)
MODEL_DIR = Path(os.environ.get("WHISPER_MODELS_DIR", Path.home() / ".local" / "share" / "whisper-cli"))


def get_model_path(model_name: str = "large") -> Path:
    """Get path to model file, downloading if necessary."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_file = MODEL_DIR / f"ggml-{model_name}-v3.bin"

    if not model_file.exists():
        url = MODEL_URLS.get(model_name)
        if not url:
            raise ValueError(f"Unknown model: {model_name}")

        print(f"Downloading Whisper {model_name} model (~3GB)...")
        print(f"From: {url}")
        print(f"To: {model_file}")
        print("This is a one-time download.")

        # Download with progress
        urllib.request.urlretrieve(url, model_file, _download_progress)
        print("\nDownload complete!")

    return model_file


def _download_progress(block_num: int, block_size: int, total_size: int) -> None:
    """Show download progress."""
    downloaded = block_num * block_size
    percent = min(100, downloaded * 100 // total_size)
    mb_downloaded = downloaded / (1024 * 1024)
    mb_total = total_size / (1024 * 1024)
    print(f"\rProgress: {percent}% ({mb_downloaded:.1f}/{mb_total:.1f} MB)", end="", flush=True)


def convert_to_wav(input_path: Path, output_path: Path) -> None:
    """Convert audio file to WAV format using ffmpeg."""
    cmd = [
        "ffmpeg",
        "-i", str(input_path),
        "-ar", "16000",  # Whisper expects 16kHz
        "-ac", "1",      # Mono audio
        "-y",            # Overwrite output
        "-loglevel", "error",
        str(output_path)
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg conversion failed: {result.stderr}")


def format_timestamp(seconds: float) -> str:
    """Format seconds into HH:MM:SS.mmm format."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:06.3f}"


def transcribe_audio(audio_path: Path, language: str = "en", output_dir: Path | None = None, verbose: bool = False) -> list[dict]:
    """
    Transcribe audio file using whisper-cli.

    Returns list of segments with start, end, and text.
    """
    # Get model path (downloads if needed)
    model_path = get_model_path("large")

    print(f"Transcribing in {language}...")
    print(f"Using model: {model_path}")

    # Determine output file location for the SRT
    # whisper-cli appends .srt to the --output-file path
    if output_dir is None:
        output_dir = audio_path.parent
    srt_base = output_dir / audio_path.stem
    srt_file = Path(str(srt_base) + ".srt")

    # Run whisper-cli with SRT output for timestamps
    cmd = [
        "whisper-cli",
        "-m", str(model_path),
        "-f", str(audio_path),
        "-l", language,
        "--output-srt",                # Output in SRT format (has timestamps)
        "--output-file", str(srt_base), # Base path for output (whisper adds .srt)
    ]

    # Add progress output if verbose mode enabled
    if verbose:
        cmd.append("--print-progress")
        # Run with real-time stdout output to show progress
        result = subprocess.run(cmd, text=True, stderr=subprocess.PIPE)
    else:
        cmd.append("--no-prints")
        result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        raise RuntimeError(f"whisper-cli failed: {result.stderr}")

    # Read SRT file
    if not srt_file.exists():
        raise RuntimeError(f"Expected SRT file not found: {srt_file}")

    with open(srt_file, "r", encoding="utf-8") as f:
        srt_output = f.read()

    # Clean up temporary SRT file
    srt_file.unlink()

    # Parse SRT output
    # SRT format:
    # 1
    # 00:00:00,000 --> 00:00:05,000
    # Text here
    #
    # 2
    # ...

    segments = []

    # Regex to parse SRT entries
    srt_pattern = re.compile(
        r'(\d+)\n'                                    # Index
        r'(\d{2}:\d{2}:\d{2}[,\.]\d{3})\s*-->\s*'     # Start timestamp
        r'(\d{2}:\d{2}:\d{2}[,\.]\d{3})\n'            # End timestamp
        r'(.*?)(?=\n\n|\n\d+\n|\Z)',                  # Text (until next entry or end)
        re.DOTALL
    )

    for match in srt_pattern.finditer(srt_output):
        start_str = match.group(2).replace(',', '.')
        end_str = match.group(3).replace(',', '.')
        text = match.group(4).strip()

        # Parse timestamp to seconds
        start_secs = _parse_timestamp(start_str)
        end_secs = _parse_timestamp(end_str)

        if text:  # Only add non-empty segments
            segments.append({
                "start": start_secs,
                "end": end_secs,
                "text": text
            })

    return segments if segments else [{"start": 0.0, "end": 0.0, "text": ""}]


def _parse_timestamp(ts: str) -> float:
    """Parse SRT timestamp (HH:MM:SS.mmm) to seconds."""
    parts = ts.replace(',', '.').split(':')
    hours = int(parts[0])
    minutes = int(parts[1])
    seconds = float(parts[2])
    return hours * 3600 + minutes * 60 + seconds


def save_transcript(segments: list[dict], output_path: Path) -> None:
    """Save transcript with timestamps to file."""
    with open(output_path, "w", encoding="utf-8") as f:
        for segment in segments:
            start = format_timestamp(segment["start"])
            end = format_timestamp(segment["end"])
            text = segment["text"]
            f.write(f"[{start} --> {end}]  {text}\n")
    print(f"Transcript saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Transcribe .m4a audio files with timestamps using Whisper large."
    )
    parser.add_argument(
        "audio_file",
        type=Path,
        help="Path to the .m4a audio file"
    )
    parser.add_argument(
        "--language", "-l",
        choices=["en", "de"],
        default="en",
        help="Language of the audio (en=English, de=German). Default: en"
    )
    parser.add_argument(
        "--output", "-o",
        type=Path,
        default=None,
        help="Output file path. Default: <audio_file>_transcript_<timestamp>.txt"
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Show transcription progress"
    )

    args = parser.parse_args()

    # Validate input file
    if not args.audio_file.exists():
        print(f"Error: File not found: {args.audio_file}", file=sys.stderr)
        sys.exit(1)

    # Generate output filename with timestamp
    if args.output is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_name = f"{args.audio_file.stem}_transcript_{timestamp}.txt"
        args.output = args.audio_file.parent / output_name

    print(f"Input file: {args.audio_file}")
    print(f"Language: {args.language}")
    print(f"Output file: {args.output}")

    # Convert to WAV if needed (Whisper works better with WAV)
    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = Path(tmpdir) / "audio.wav"

        if args.audio_file.suffix.lower() in [".m4a", ".mp3", ".ogg", ".flac"]:
            print("Converting audio to WAV format...")
            convert_to_wav(args.audio_file, wav_path)
            audio_to_transcribe = wav_path
        else:
            audio_to_transcribe = args.audio_file

        # Transcribe
        segments = transcribe_audio(audio_to_transcribe, args.language, verbose=args.verbose)

    # Save transcript
    save_transcript(segments, args.output)

    print("\nTranscription complete!")
    print(f"Total segments: {len(segments)}")


if __name__ == "__main__":
    main()
