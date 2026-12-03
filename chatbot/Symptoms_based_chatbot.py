"""Reusable multi-specialty medical RAG backend for Streamlit."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence
from threading import Lock

# Sentence Transformers uses PyTorch here. Prevent Transformers from importing
# an unrelated TensorFlow installation with an incompatible protobuf version.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

from dotenv import load_dotenv
import numpy as np
from fastembed import TextEmbedding
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter


BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent.parent
PDF_PATH = BASE_DIR / "Rag_based.pdf"
DB_PATH = PROJECT_DIR / "Medical_db"
COLLECTION_NAME = "clinical_multispecialty"

load_dotenv(BASE_DIR.parent / ".env")

PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a careful medical information assistant covering dermatology,
orthopedics, cardiology, and endocrinology. Use the reference context only as
clinical evidence; do not copy its format, record labels, or technical language.
If the evidence is insufficient, say so instead of guessing.

STRICT RESPONSE STYLE:
- Write 55 to 90 words using three to five short sentences.
- Use calm, everyday language. Do not use tables, headings, or bullet lists.
- Never mention record IDs or source IDs unless the user asks for sources.
- Never name a specific disease subtype when the symptoms do not distinguish it.
- State one general concern; do not list multiple speculative alternative conditions.
- Give only one or two essential next steps. Do not provide a long test list.
- Do not diagnose or recommend medicines, including over-the-counter drugs,
  steroids, antihistamines, or drug doses. Leave treatment decisions to a clinician.
- Mention urgent warning signs briefly only when relevant. If they are already
  present, lead with urgent-care advice.
- A routine abnormal test result alone is not an emergency. Recommend emergency
  care only for specific severe symptoms supported by the reference context.
- Finish with one short recommendation to see a qualified healthcare professional.

Emergency warning signs include unstable chest pain, stroke symptoms, severe
breathing difficulty, shock, dangerous palpitations, acute limb symptoms, loss of
bladder or bowel control, rapidly spreading blistering, and endocrine crisis.

Previous conversation:
{chat_history}

Reference context:
{context}""",
        ),
        ("human", "{question}"),
    ]
)

SIMPLIFY_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """Rewrite the medical response for a general reader.

Rules:
- Use 55 to 90 words and three to five short sentences.
- Use simple everyday words and short sentences.
- Do not use headings, bullets, tables, record IDs, source IDs, or drug lists.
- Keep only: the main general concern, one useful next step, relevant emergency
  warning signs, and a brief recommendation to see a healthcare professional.
- Do not add facts or diagnose the user. Remove medicine suggestions, including
  over-the-counter products, steroids, antihistamines, and drug doses.
Return only the rewritten response.""",
        ),
        ("human", "{response}"),
    ]
)


def _needs_simplification(response: str) -> bool:
    """Detect responses that are too long or formatted like a clinical report."""
    lowered = response.lower()
    complex_markers = (
        "relevant record",
        "source id",
        "what a clinician",
        "possible causes",
        "general treatment",
        "next steps",
        "<br>",
        "| ---",
        "\n- ",
        "\n* ",
        "steroid",
        "antihistamine",
        "take medication",
    )
    return len(response.split()) > 100 or any(marker in lowered for marker in complex_markers)


def _format_docs(documents) -> str:
    return "\n\n".join(document.page_content for document in documents)


def format_history(messages: Sequence[BaseMessage]) -> str:
    """Convert recent LangChain messages into compact prompt text."""
    lines: list[str] = []
    for message in messages[-10:]:
        if isinstance(message, HumanMessage):
            lines.append(f"User: {message.content}")
        elif isinstance(message, AIMessage):
            lines.append(f"Assistant: {message.content}")
    return "\n".join(lines) if lines else "No previous conversation."


def _domain_for_page(page_number: int) -> str:
    """Map condition-record pages in the PDF to their specialty."""
    if 19 <= page_number <= 49:
        return "Dermatology"
    if 50 <= page_number <= 78:
        return "Orthopedics"
    if 79 <= page_number <= 108:
        return "Cardiology"
    if 109 <= page_number <= 136:
        return "Endocrinology"
    return "Cross-specialty clinical reference"


class ClinicalRetriever:
    """Cosine search using the same MiniLM model, with a small ONNX runtime."""

    def __init__(self, documents, encoder):
        self.documents = documents
        self.encoder = encoder
        self.vectors = np.asarray(list(encoder.embed(
            [doc.page_content for doc in documents], batch_size=8
        )), dtype=np.float32)
        self.vectors /= np.maximum(np.linalg.norm(self.vectors, axis=1, keepdims=True), 1e-12)

    def invoke(self, question):
        query = np.asarray(next(iter(self.encoder.embed([question]))), dtype=np.float32)
        query /= max(float(np.linalg.norm(query)), 1e-12)
        indices = np.argsort(self.vectors @ query)[-6:][::-1]
        return [self.documents[int(index)] for index in indices]


def _build_vector_store() -> ClinicalRetriever:
    """Open the vector store and populate it once when it is empty."""
    if not PDF_PATH.exists():
        raise FileNotFoundError(f"Clinical reference PDF not found: {PDF_PATH}")

    encoder = TextEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2", threads=1)
    documents = [Document(page_content=page.extract_text() or "", metadata={"page": index})
                 for index, page in enumerate(PdfReader(str(PDF_PATH)).pages)]
    chunks = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200).split_documents(documents)
    if not chunks:
        raise ValueError("The clinical reference has no readable text.")
    for chunk in chunks:
        chunk.metadata["domain"] = _domain_for_page(int(chunk.metadata["page"]) + 1)
    return ClinicalRetriever(chunks, encoder)


class DermatologyAssistant:
    """Service object that owns the retriever and language model."""

    def __init__(self) -> None:
        self._request_lock = Lock()
        self.retriever = _build_vector_store()
        self.llm = ChatGroq(
            model=os.getenv("CHATBOT_GROQ_MODEL", "openai/gpt-oss-20b"),
            temperature=0.2,
            timeout=60,
            max_retries=1,
        )
        self.parser = StrOutputParser()

    def ask(self, question: str, history: Sequence[BaseMessage]) -> str:
        """Answer one question using retrieved multi-specialty context."""
        with self._request_lock:
            return self._ask(question, history)

    def _ask(self, question: str, history: Sequence[BaseMessage]) -> str:
        clean_question = question.strip()
        if not clean_question:
            raise ValueError("Please enter a symptom or question.")

        history_text = format_history(history)
        documents = self.retriever.invoke(clean_question)
        prompt_value = PROMPT.invoke(
            {
                "context": _format_docs(documents),
                "question": clean_question,
                "chat_history": history_text,
            }
        )
        response = self.parser.invoke(self.llm.invoke(prompt_value)).strip()
        if _needs_simplification(response):
            simple_prompt = SIMPLIFY_PROMPT.invoke({"response": response})
            response = self.parser.invoke(self.llm.invoke(simple_prompt)).strip()
        return response


def _run_cli() -> None:
    assistant = DermatologyAssistant()
    history: list[BaseMessage] = []
    print("Multi-specialty medical assistant (type 'exit' to finish)")
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() == "exit":
            break
        response = assistant.ask(user_input, history)
        history.extend([HumanMessage(content=user_input), AIMessage(content=response)])
        print(f"AI: {response}")


if __name__ == "__main__":
    _run_cli()
