# CUDA-Powered Transcription and Diarization

This high-performance script transcribes audio or video files using **WhisperX** (leveraging `faster-whisper`) and performs speaker diarization using **Pyannote.audio**. It is specifically optimized for NVIDIA GPUs via **CUDA**, offering significant speedups over CPU-based processing.

## Why CUDA?

Transcribing long audio files with large models (like `large-v2`) is computationally intensive. By using CUDA, this script:
-   **Speeds up transcription** by up to 10x-20x compared to CPU.
-   **Enables Parallel Processing**: Uses configurable batch sizes to maximize GPU utilization.
-   **Optimized Memory Usage**: Automatically switches to `float16` precision on GPUs to balance speed and memory footprint.
-   **Accurate Alignment**: Leverages GPU-accelerated phonetic alignment for precise word-level timestamps.

## Features

-   **GPU-Accelerated Transcription**: Utilizes NVIDIA CUDA for rapid speech-to-text conversion.
-   **Speaker Diarization**: Identifies and assigns different speakers using state-of-the-art Pyannote models.
-   **Automatic Optimization**: Detects your hardware and applies the best compute settings (`float16` for GPU, `int8` for CPU).
-   **Multiple Output Formats**: Generates `.srt`, `.vtt`, and a beautifully formatted Markdown (`.md`) file.
-   **Smart Formatting**: The Markdown output includes intelligent paragraph breaking based on speaker changes and natural pauses.

## Prerequisites

Before you begin, ensure you have the following installed and configured:

1.  **NVIDIA GPU & Drivers**: A CUDA-compatible NVIDIA GPU is required for hardware acceleration. Ensure you have the latest drivers installed.
2.  **Python 3.11+**: The script is tested on Python 3.11.
3.  **ffmpeg**: Required for audio extraction. Download from [ffmpeg.org](https://ffmpeg.org/download.html).
4.  **Hugging Face Account and Token**: Required for speaker diarization models.
    -   Create an account on [Hugging Face](https://huggingface.co/).
    -   Generate an access token: [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens).
    -   Set it as an environment variable: `$env:HF_TOKEN = "your_token_here"` (PowerShell) or `export HF_TOKEN="your_token_here"` (Bash).

## Installation

This project is optimized for **CUDA 12.1**. It is recommended to use `uv` for fast, reproducible dependency management.

### Option 1: Using `uv` (Recommended)

```powershell
# Install dependencies and the project in editable mode
uv sync
```

### Option 2: Using `pip`

```powershell
# Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate

# Install the project and its dependencies
pip install -e .
```

> [!TIP]
> Installing with `pip install -e .` (editable mode) or `uv sync` creates a `transcribe.exe` shim in your virtual environment's `Scripts` folder, allowing you to run the tool directly.

## Usage

Once installed and the virtual environment is **activated**, you can use the `transcribe` command directly:

```powershell
transcribe --input <path_to_file> [options]
```

Or, if you prefer using the Python script explicitly:
```powershell
python transcribe.py --input <path_to_file> [options]
```

### Optional Arguments

-   `--model`: The Whisper model size (`tiny`, `base`, `small`, `medium`, `large-v2`). Default is `large-v2`. Large models benefit significantly from CUDA acceleration.
-   `--language`: Language code (e.g., `en`, `pt`). Auto-detects if omitted.
-   `--batch_size`: Number of segments processed in parallel. Increase this (e.g., `32` or `64`) if you have high VRAM (12GB+) to further speed up transcription. Default is `16`.
-   `--compute_type`: Default is `int8` for CPU and `float16` for GPU. `float16` is automatically selected on CUDA devices for optimal performance.
-   `--align_model`: Custom alignment model path or repo ID.

### Example (CUDA Optimized)

```powershell
transcribe --input "interview.mp4" --model "large-v2" --batch_size 32
```

## Output

The script generates three files in the same directory as the input:
-   **`.srt`**: Subtitles with speaker labels.
-   **`.vtt`**: WebVTT format for web players.
-   **`.md`**: Readable Markdown transcription with speaker headings and natural paragraph breaks.

## GPU Troubleshooting

If you see "CUDA not available. Running on CPU":
1.  **Drivers**: Ensure you have the latest NVIDIA drivers installed.
2.  **PyTorch Verification**: Run `python -c "import torch; print(torch.cuda.is_available())"`. If `False`, your PyTorch installation does not support your GPU/CUDA version.
3.  **Memory Errors**: If you encounter "Out of Memory" (OOM) errors, reduce the `--batch_size` or use a smaller `--model`.
