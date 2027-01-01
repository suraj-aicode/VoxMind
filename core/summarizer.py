from concurrent.futures import ThreadPoolExecutor
import os

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"


class MeetingAnalysis(BaseModel):
    title: str = Field(
        description="Short professional meeting title (max 8 words). Return only the title."
    )
    summary: str = Field(
        description="Final professional meeting summary as concise bullet points."
    )
    action_items: str = Field(
        description=(
            "Numbered list of action items with task description, owner, and deadline "
            "(or 'Not specified'). If none found, write 'No action items found.'"
        )
    )
    key_decisions: str = Field(
        description=(
            "Numbered list of key decisions made. "
            "If none found, write 'No key decisions found.'"
        )
    )
    open_questions: str = Field(
        description=(
            "Numbered list of unresolved questions or topics needing follow-up. "
            "If none found, write 'No open questions found.'"
        )
    )


def get_llm():
    return ChatGoogleGenerativeAI(
        model=os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL),
        google_api_key=os.getenv("GEMINI_API_KEY"),
    )


def split_transcript(transcript: str) -> list:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=3000,
        chunk_overlap=200,
    )
    return splitter.split_text(transcript)


def summarize(transcript: str) -> str:
    llm = get_llm()
    chunks = split_transcript(transcript)

    combined_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are an expert meeting summarizer. Summarize this meeting transcript "
            "into one final professional meeting summary in bullet points.",
        ),
        ("human", "{text}"),
    ])
    combined_chain = combined_prompt | llm | StrOutputParser()

    # Single-chunk fast path: skip redundant map + reduce double call
    if len(chunks) <= 1:
        return combined_chain.invoke({"text": transcript})

    map_prompt = ChatPromptTemplate.from_messages([
        ("system", "Summarize this portion of a meeting transcript concisely."),
        ("human", "{text}"),
    ])
    map_chain = map_prompt | llm | StrOutputParser()

    # Run map chunks in parallel instead of sequentially
    chunk_summaries = map_chain.batch(
        [{"text": chunk} for chunk in chunks],
        config={"max_concurrency": 6},
    )
    combined = "\n\n".join(chunk_summaries)
    return combined_chain.invoke({"text": combined})


def generate_title(transcript: str) -> str:
    llm = get_llm()
    title_chain = (
        RunnablePassthrough()
        | RunnableLambda(lambda x: {"text": x})
        | ChatPromptTemplate.from_messages([
            (
                "system",
                "Based on the meeting transcript, generate a short professional meeting title "
                "(max 8 words). Only return the title, nothing else.",
            ),
            ("human", "{text}"),
        ])
        | llm
        | StrOutputParser()
    )
    return title_chain.invoke(transcript[:2000])


def analyze_transcript(transcript: str) -> dict:
    """
    Generate title, summary, action items, key decisions, and open questions
    in a single structured Gemini call. Falls back to parallel individual calls
    if structured output fails or the transcript is extremely long.
    """
    if len(transcript) <= 120_000:
        try:
            llm = get_llm()
            prompt = ChatPromptTemplate.from_messages([
                (
                    "system",
                    "You are an expert meeting analyst. Analyze the full transcript and "
                    "return all requested fields accurately and concisely.",
                ),
                ("human", "{text}"),
            ])
            chain = prompt | llm.with_structured_output(MeetingAnalysis)
            result = chain.invoke({"text": transcript})
            return result.model_dump()
        except Exception:
            pass

    # Fallback: parallel individual calls (Fix A)
    from core.extractor import (
        extract_action_items,
        extract_key_decisions,
        extract_questions,
    )

    with ThreadPoolExecutor(max_workers=5) as pool:
        f_title = pool.submit(generate_title, transcript)
        f_summary = pool.submit(summarize, transcript)
        f_actions = pool.submit(extract_action_items, transcript)
        f_decisions = pool.submit(extract_key_decisions, transcript)
        f_questions = pool.submit(extract_questions, transcript)

        return {
            "title": f_title.result(),
            "summary": f_summary.result(),
            "action_items": f_actions.result(),
            "key_decisions": f_decisions.result(),
            "open_questions": f_questions.result(),
        }
