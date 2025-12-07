# Audio Transcript

Transcribe `.m4a` audio files with timestamps using Whisper large model. Supports English and German.

## Requirements

- Python 3.10+ (managed by UV)
- [UV](https://docs.astral.sh/uv/) package manager
- [ffmpeg](https://ffmpeg.org/) for audio conversion
- [whisper.cpp](https://github.com/ggerganov/whisper.cpp) via Homebrew (installs `whisper-cli` command)

```bash
brew install ffmpeg whisper-cpp
```

## Usage

```bash
# Transcribe English audio (default)
uv run main.py your_audio.m4a

# Transcribe German audio
uv run main.py your_audio.m4a -l de

# Show transcription progress
uv run main.py your_audio.m4a -v

# Specify custom output file
uv run main.py your_audio.m4a -o my_transcript.txt
```

## Output

Generates a timestamped transcript file:
```
[00:00:00.000 --> 00:00:05.320]  Hello and welcome to the show.
[00:00:05.320 --> 00:00:12.840]  Today we're going to discuss...
```

Output filename: `<input>_transcript_<YYYYMMDD_HHMMSS>.txt`

## Model

Uses Whisper large-v3 (~3GB). Downloaded automatically on first run to:
```
~/.local/share/whisper-cli/ggml-large-v3.bin
```

Override with environment variable:
```bash
export WHISPER_MODELS_DIR="/path/to/shared/models"
```