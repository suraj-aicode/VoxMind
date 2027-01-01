---
title: VoxMind
emoji: 🎬
colorFrom: purple
colorTo: indigo
sdk: gradio
app_file: gradio_app.py
pinned: false
---

# 🎬 AI Video Assistant (VoxMind)

An AI-powered meeting and video intelligence app that takes a **YouTube URL** or **local audio/video file**, transcribes it locally with **Whisper**, analyzes it in a single structured **Gemini** call (title, summary, action items, key decisions, and open questions), and lets you **chat with the transcript** using a local **Chroma** RAG pipeline.

Comes with both a **CLI** (`main.py`) and an animated **Streamlit UI** (`app.py`) featuring live progress tracking, a real-time elapsed timer, estimated wait times, timing breakdowns, and downloadable reports.

---

## ✨ Features

- **Flexible Input:** Supports YouTube URLs (via `yt-dlp`) and local audio/video files (via `pydub` + `FFmpeg`).
- **Local Transcription & Translation:** Uses **OpenAI Whisper** locally on your machine:
  - `english` → `task="transcribe"`
  - `hinglish` → `task="translate"` (outputs English)
- **Fast Structured AI Analysis (Gemini):**
  - Uses **1 single structured Gemini call** (`MeetingAnalysis` via `with_structured_output`) in `core/summarizer.py` to generate **Title**, **Summary**, **Action Items**, **Key Decisions**, and **Open Questions** all at once.
  - Automatically falls back to **parallel individual calls** (`ThreadPoolExecutor`) if structured output fails or the transcript exceeds `120,000` characters.
  - Multi-chunk `summarize()` uses `map_chain.batch(..., config={"max_concurrency": 6})` and skips map-reduce for single-chunk transcripts.
- **Parallel RAG Indexing & Q&A:** Builds the local **Chroma** vector store (`all-MiniLM-L6-v2` embeddings on CPU) **in parallel** with Gemini analysis so you can immediately ask grounded questions about the transcript.
- **Animated Streamlit UI (`app.py`):**
  - Live browser-ticking **Elapsed** timer and dynamic **Est. Wait** countdown (never freezes while Whisper/Gemini run).
  - Real-time sidebar step tracker with per-stage durations.
  - Processing time breakdown chart, stats strip, Markdown-formatted cards, animated chat typing dots, and **Download Report** (`.md`) / **Download Transcript** (`.txt`) buttons.

---

## 🏗️ Pipeline Architecture

```mermaid
flowchart LR
    A["YouTube URL / Local File"] --> B["utils/audio_processor.py\n(yt-dlp / pydub / FFmpeg)\n10-min WAV chunks"]
    B --> C["core/transcriber.py\nLocal Whisper\n(transcribe / translate)"]
    C --> D["core/summarizer.py\nanalyze_transcript()\n1 structured Gemini call"]
    C --> E["core/vector_store.py +\ncore/rag_engine.py\nChroma + all-MiniLM-L6-v2"]
    D --> F["Title, Summary, Action Items,\nKey Decisions, Open Questions"]
    E --> G["Interactive Q&A Chat"]
    F --> H["Streamlit UI (app.py)\nor CLI (main.py)"]
    G --> H
```

Steps **D** (`analyze_transcript`) and **E** (`build_rag_chain`) execute **concurrently** via `ThreadPoolExecutor(max_workers=2)`.

---

## 📁 Project Structure

```text
AI-Video-Assistant/
├── app.py                   # Streamlit web UI with animations & live timers
├── main.py                  # Interactive CLI entry point
├── test.py                  # Quick test script for audio + transcription
├── Requirement.txt          # Python dependency reference list
├── .env                     # Environment variables (API keys & model config)
├── core/
│   ├── transcriber.py       # Local Whisper transcription / Hinglish translation
│   ├── summarizer.py        # Single-call structured Gemini analysis + batched summarize()
│   ├── extractor.py         # Standalone & parallel extraction helpers
│   ├── vector_store.py      # Chroma vector store & CPU MiniLM embeddings
│   └── rag_engine.py        # LCEL RAG chain & question answering
└── utils/
    └── audio_processor.py   # YouTube download, WAV conversion & 10-min chunking
```

Runtime directories created automatically:
- `downloades/` — downloaded audio and chunked `.wav` files
- `vector_db/` — persisted Chroma vector database

---

## ⚙️ Prerequisites

- **Python** `3.10` – `3.12` (recommended: `3.12` inside `.venv`)
- **FFmpeg** installed and available on system `PATH` (required by `yt-dlp`, `pydub`, and `whisper`):
  ```powershell
  winget install --id Gyan.FFmpeg --exact
  ```
  *(Restart your terminal / IDE after installing so it picks up the updated `PATH`.)*
- **Gemini API Key** from Google AI Studio (`GEMINI_API_KEY`)

---

## 🚀 Setup

1. **Activate the virtual environment:**
   ```powershell
   .\.venv\Scripts\activate.ps1
   ```

2. **Install dependencies** (if setting up fresh):
   ```powershell
   uv pip install --python .\.venv\Scripts\python.exe -r Requirement.txt
   uv pip install --python .\.venv\Scripts\python.exe langchain-google-genai
   ```

3. **Configure `.env`:**
   ```env
   GEMINI_API_KEY=your_gemini_api_key_here
   GEMINI_MODEL=gemini-3.5-flash-lite
   WHISPER_MODEL=small
   ```

   | Variable | Default | Description |
   |---|---|---|
   | `GEMINI_API_KEY` | *(required)* | Google Gemini API key used by `summarizer.py`, `extractor.py`, and `rag_engine.py` |
   | `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Gemini model ID (uses minimal thinking by default; do not set `thinking_budget=0` on `gemini-3.5-flash-lite`) |
   | `WHISPER_MODEL` | `small` | Local Whisper model size (`tiny`, `base`, `small`, `medium`, `large`) |

---

## ▶️ Running the Project

### Option 1: Streamlit Web UI (Recommended)
```powershell
.\.venv\Scripts\streamlit.exe run app.py
```
Then open **http://localhost:8501** in your browser:
1. Paste a YouTube URL or local audio/video path in the sidebar.
2. Select `english` or `hinglish`.
3. Click **Analyse** to watch live progress, timers, and results.
4. Use **Chat with your Meeting** at the bottom to ask follow-up questions, or download the `.md` report / `.txt` transcript.

### Option 2: Command-Line Interface
```powershell
.\.venv\Scripts\python.exe main.py
```
Follow the prompts to enter a source URL/file path and language, then chat with the transcript (`exit` / `quit` / `q` to stop).

---

## ⚡ Performance Notes

- **LLM step:** Combining 6+ sequential calls into 1 structured `gemini-3.5-flash-lite` call (running in parallel with Chroma indexing) reduces the Gemini step to a few seconds (tested at **~1.6s** on a short transcript).
- **Transcription step:** Local Whisper on CPU is now the primary time bottleneck on longer videos.
  - Set `WHISPER_MODEL=base` or `tiny` in `.env` for faster CPU transcription (with slightly lower accuracy).
  - For larger speedups on NVIDIA GPUs, install CUDA-enabled PyTorch or switch to `faster-whisper`.
  - For YouTube URLs, fetching existing subtitles/captions first can skip audio download and Whisper altogether.

---

## 🛠️ Troubleshooting

| Issue | Fix |
|---|---|
| `ffmpeg not found` | Install FFmpeg (`winget install --id Gyan.FFmpeg --exact`) and **fully close & reopen** VS Code / terminal so `PATH` reloads. |
| `ModuleNotFoundError` (e.g. `dotenv`, `whisper`, `streamlit`) | Ensure you run with `.venv\Scripts\python.exe` (in VS Code: `Ctrl+Shift+P` → **Python: Select Interpreter** → `.venv`). |
| `UserWarning: FP16 is not supported on CPU; using FP32 instead` | Harmless Whisper warning when using CPU PyTorch. |
| `404` on `gemini-2.5-flash-lite` | Use `GEMINI_MODEL=gemini-3.5-flash-lite` in `.env` (Google deprecated `gemini-2.5-flash-lite` for new users). |
| `400 INVALID_ARGUMENT` with `thinking_budget=0` | `gemini-3.5-flash-lite` does not accept `thinking_budget=0`; leave default settings. |
