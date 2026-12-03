"""Regression checks for private sessions and semantic retrieval ordering."""
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "chatbot"))
from Symptoms_based_chatbot import ClinicalRetriever, format_history, _needs_simplification
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, AIMessage
import chat_store


def test_sessions_do_not_share_conversations(monkeypatch):
    class State(dict):
        def __getattr__(self, key):
            return self[key]
    browser = SimpleNamespace(session_state=State())
    monkeypatch.setattr(chat_store, "st", browser)
    first = chat_store.create_conversation()
    chat_store.add_message(first, "user", "private message")
    browser.session_state = State()
    assert chat_store.list_conversations() == []
    second = chat_store.create_conversation()
    assert second != first
    assert chat_store.get_messages(second) == []


def test_cosine_ranking_ignores_vector_magnitude():
    class Encoder:
        def embed(self, texts, **kwargs):
            if texts == ["query"]:
                return iter([np.array([1., 0.])])
            return iter([np.array([1., 0.]), np.array([100., 100.])])
    docs = [Document(page_content="closest"), Document(page_content="larger")]
    retriever = ClinicalRetriever(docs, Encoder())
    assert retriever.invoke("query")[0].page_content == "closest"


def test_history_keeps_recent_turns():
    history = [HumanMessage(content=str(n)) for n in range(12)]
    history.append(AIMessage(content="reply"))
    result = format_history(history)
    assert "User: 0\n" not in result
    assert "Assistant: reply" in result


def test_medicine_suggestions_require_rewrite():
    assert _needs_simplification("Consider a topical steroid or antihistamine.")
