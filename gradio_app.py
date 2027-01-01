"""
VoxMind — Hugging Face Spaces (Gradio + ZeroGPU) entry point.
Keeps all existing core/ and utils/ modules untouched so local Streamlit (app.py)
and CLI (main.py) continue working identically.
"""

from concurrent.futures import ThreadPoolExecutor
import inspect
import os
import tempfile
import time
import uuid

from dotenv import load_dotenv
import gradio as gr
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_text_splitters import RecursiveCharacterTextSplitter

from core.rag_engine import ask_question, format_docs, get_llm
from core.summarizer import analyze_transcript
from core.vector_store import get_embeddings, get_retriever
from utils.audio_processor import process_input

load_dotenv()

# Optional ZeroGPU decorator (auto-enabled on HF Spaces ZeroGPU; harmless locally)
try:
    import spaces

    _HAS_SPACES = True
except ImportError:
    _HAS_SPACES = False


def _run_whisper(chunks: list, language: str) -> str:
    """Transcribe chunks using Whisper inside a ZeroGPU-safe worker."""
    import torch
    import whisper

    model_name = os.getenv("WHISPER_MODEL", "small")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    task = "translate" if language.lower() == "hinglish" else "transcribe"

    model = whisper.load_model(model_name, device=device)
    parts = []
    for chunk in chunks:
        result = model.transcribe(chunk, task=task, fp16=(device == "cuda"))
        parts.append(result.get("text", ""))
    return " ".join(parts).strip()


if _HAS_SPACES:
    _run_whisper = spaces.GPU(duration=120)(_run_whisper)


def _build_session_rag_chain(transcript: str):
    """Build an isolated in-memory Chroma RAG chain for this visitor's session."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_text(transcript)
    docs = [
        Document(page_content=c, metadata={"chunk_index": i})
        for i, c in enumerate(chunks)
    ]

    vector_store = Chroma.from_documents(
        documents=docs,
        embedding=get_embeddings(),
        collection_name=f"voxmind_{uuid.uuid4().hex[:12]}",
    )
    retriever = get_retriever(vector_store, k=4)
    llm = get_llm()

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """You are an expert meeting assistant. Answer the user's question
based ONLY on the meeting transcript context provided below.

If the answer is not found in the context, say:
"I could not find this information in the meeting transcript."

Always be concise and precise. If quoting someone, mention it clearly.

Context from meeting transcript:
{context}""",
        ),
        ("human", "{question}"),
    ])

    return (
        {
            "context": retriever | RunnableLambda(format_docs),
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )


def _fmt_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    mins, secs = divmod(int(seconds), 60)
    return f"{mins}m {secs:02d}s"


def analyze_media(
    youtube_url: str,
    uploaded_file: str | None,
    language: str,
    progress=gr.Progress(track_tqdm=False),
):
    """Run the full VoxMind pipeline and return UI outputs + session RAG chain."""
    source = uploaded_file if uploaded_file else (youtube_url or "").strip()
    if not source:
        raise gr.Error("Please upload an audio/video file or paste a YouTube URL.")

    if not os.getenv("GEMINI_API_KEY"):
        raise gr.Error(
            "GEMINI_API_KEY is missing. Add it in Space Settings → Variables and secrets."
        )

    t_start = time.time()
    timings = {}

    # 1. Audio processing
    progress(0.10, desc="🔊 Step 1/3 — Downloading / converting & chunking audio...")
    t0 = time.time()
    chunks = process_input(source)
    timings["Audio"] = time.time() - t0

    # 2. Whisper transcription (uses ZeroGPU on HF Spaces)
    progress(0.32, desc=f"📝 Step 2/3 — Transcribing {len(chunks)} chunk(s) with Whisper...")
    t0 = time.time()
    transcript = _run_whisper(chunks, language)
    timings["Transcription"] = time.time() - t0

    if not transcript.strip():
        raise gr.Error("Transcription came back empty. Please try a clearer audio clip.")

    # 3. Single structured Gemini call + isolated RAG index in parallel
    progress(0.75, desc="✨ Step 3/3 — Running Gemini analysis & indexing RAG in parallel...")
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_analysis = pool.submit(analyze_transcript, transcript)
        f_rag = pool.submit(_build_session_rag_chain, transcript)
        analysis = f_analysis.result()
        rag_chain = f_rag.result()
    timings["AI Analysis + RAG"] = time.time() - t0

    total = time.time() - t_start
    word_count = len(transcript.split())
    progress(1.0, desc=f"✅ Complete in {_fmt_duration(total)}!")

    # Clean up generated chunk files to save ephemeral Space disk
    for c in chunks:
        try:
            if os.path.exists(c):
                os.remove(c)
        except OSError:
            pass

    stats_md = (
        f"### ✅ Analysis Complete\n\n"
        f"**Total Time:** `{_fmt_duration(total)}` &nbsp;|&nbsp; "
        f"**Words:** `{word_count:,}` &nbsp;|&nbsp; "
        f"**Chunks:** `{len(chunks)}` &nbsp;|&nbsp; "
        f"**Language:** `{language.upper()}`\n\n"
        f"**Breakdown:** "
        + " · ".join(f"{k}: `{_fmt_duration(v)}`" for k, v in timings.items())
    )

    # Save downloadable report (.md) and transcript (.txt)
    report_content = (
        f"# {analysis['title']}\n\n"
        f"## Summary\n{analysis['summary']}\n\n"
        f"## Action Items\n{analysis['action_items']}\n\n"
        f"## Key Decisions\n{analysis['key_decisions']}\n\n"
        f"## Open Questions\n{analysis['open_questions']}\n"
    )
    tmp_dir = tempfile.mkdtemp(prefix="voxmind_")
    report_path = os.path.join(tmp_dir, "voxmind_report.md")
    transcript_path = os.path.join(tmp_dir, "voxmind_transcript.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_content)
    with open(transcript_path, "w", encoding="utf-8") as f:
        f.write(transcript)

    return (
        stats_md,
        f"## 📌 {analysis['title']}",
        analysis["summary"],
        analysis["action_items"],
        analysis["key_decisions"],
        analysis["open_questions"],
        transcript,
        report_path,
        transcript_path,
        rag_chain,
        [],  # reset chat history
    )


def chat_respond(message: str, history: list, rag_chain):
    """Answer a follow-up question grounded in the analyzed transcript."""
    if not message or not message.strip():
        return "", history
    if rag_chain is None:
        history = history or []
        history.append({"role": "user", "content": message})
        history.append({
            "role": "assistant",
            "content": "Please analyze a video or audio file first so I have a transcript to search.",
        })
        return "", history

    answer = ask_question(rag_chain, message.strip())
    history = history or []
    history.append({"role": "user", "content": message.strip()})
    history.append({"role": "assistant", "content": answer})
    return "", history


CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

body, .gradio-container {
    background: #08080e !important;
    color: #ededf5 !important;
    font-family: 'JetBrains Mono', monospace !important;
}
.vox-hero {
    padding: 1.4rem 1.8rem;
    border-radius: 16px;
    border: 1px solid #2a2a42;
    background: linear-gradient(135deg, rgba(124,58,237,0.18), rgba(6,182,212,0.10));
    margin-bottom: 1rem;
}
.vox-title {
    font-family: 'Syne', sans-serif !important;
    font-size: 2.4rem !important;
    font-weight: 800 !important;
    margin: 0 !important;
    background: linear-gradient(120deg, #ffffff 0%, #a78bfa 45%, #06b6d4 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.vox-sub {
    color: #9393c2;
    font-size: 0.85rem;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    margin-top: 0.35rem;
}
.vox-card {
    border: 1px solid #262638;
    border-radius: 12px;
    padding: 1rem 1.2rem;
    background: #101018;
}
"""

_blocks_kwargs = {"title": "VoxMind — AI Video Assistant"}
if "css" in inspect.signature(gr.Blocks.__init__).parameters:
    _blocks_kwargs["css"] = CUSTOM_CSS

with gr.Blocks(**_blocks_kwargs) as demo:
    rag_state = gr.State(None)

    gr.HTML("""
        <div class="vox-hero">
            <div class="vox-title">🎬 VoxMind</div>
            <div class="vox-sub">Transcribe · Summarise · Extract · Chat with your meetings</div>
        </div>
    """)

    with gr.Row():
        with gr.Column(scale=1):
            uploaded_file = gr.File(
                label="Upload Audio / Video File (Recommended)",
                file_types=[".mp3", ".wav", ".m4a", ".mp4", ".mkv", ".webm", ".ogg", ".flac"],
                type="filepath",
            )
            youtube_url = gr.Textbox(
                label="Or Paste YouTube URL",
                placeholder="https://www.youtube.com/watch?v=...",
                info="Note: YouTube may block cloud server IPs; file upload always works.",
            )
            language = gr.Radio(
                choices=["english", "hinglish"],
                value="english",
                label="Language",
            )
            analyze_btn = gr.Button("⚡ Analyse Video / Audio", variant="primary", size="lg")
            stats_out = gr.Markdown(elem_classes=["vox-card"])

            with gr.Row():
                report_dl = gr.File(label="⬇ Report (.md)", interactive=False)
                transcript_dl = gr.File(label="⬇ Transcript (.txt)", interactive=False)

        with gr.Column(scale=2):
            title_out = gr.Markdown("## Ready to Analyse\nUpload a file or paste a URL on the left to get started.")

            with gr.Tabs():
                with gr.Tab("📋 Summary"):
                    summary_out = gr.Markdown(elem_classes=["vox-card"])
                with gr.Tab("✅ Action Items"):
                    actions_out = gr.Markdown(elem_classes=["vox-card"])
                with gr.Tab("🔑 Key Decisions"):
                    decisions_out = gr.Markdown(elem_classes=["vox-card"])
                with gr.Tab("❓ Open Questions"):
                    questions_out = gr.Markdown(elem_classes=["vox-card"])
                with gr.Tab("📝 Full Transcript"):
                    transcript_out = gr.Textbox(
                        label="Transcript",
                        lines=14,
                        interactive=False,
                    )

            gr.Markdown("### 💬 Chat with your Meeting")
            chatbot = gr.Chatbot(height=300, label="Meeting Assistant")
            with gr.Row():
                chat_input = gr.Textbox(
                    placeholder="Ask anything about the meeting transcript…",
                    show_label=False,
                    scale=5,
                )
                send_btn = gr.Button("Send →", variant="primary", scale=1)

    analyze_btn.click(
        fn=analyze_media,
        inputs=[youtube_url, uploaded_file, language],
        outputs=[
            stats_out,
            title_out,
            summary_out,
            actions_out,
            decisions_out,
            questions_out,
            transcript_out,
            report_dl,
            transcript_dl,
            rag_state,
            chatbot,
        ],
    )

    chat_input.submit(
        fn=chat_respond,
        inputs=[chat_input, chatbot, rag_state],
        outputs=[chat_input, chatbot],
    )
    send_btn.click(
        fn=chat_respond,
        inputs=[chat_input, chatbot, rag_state],
        outputs=[chat_input, chatbot],
    )


if __name__ == "__main__":
    _launch_kwargs = {}
    if "css" in inspect.signature(demo.launch).parameters:
        _launch_kwargs["css"] = CUSTOM_CSS
    demo.queue().launch(**_launch_kwargs)
