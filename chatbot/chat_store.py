"""Visitor-private conversation storage for the current browser session."""
from datetime import datetime, timezone
from uuid import uuid4
import streamlit as st


def initialize_store():
    st.session_state.setdefault("clinical_conversations", {})


def _store():
    initialize_store()
    return st.session_state.clinical_conversations


def create_conversation():
    key = str(uuid4())
    now = datetime.now(timezone.utc).isoformat()
    _store()[key] = dict(id=key, title="New conversation", created_at=now, updated_at=now, messages=[])
    return key


def list_conversations(limit=30):
    return sorted(_store().values(), key=lambda item: item["updated_at"], reverse=True)[:limit]


def get_messages(conversation_id):
    return list(_store()[conversation_id]["messages"])


def add_message(conversation_id, role, content):
    conversation = _store()[conversation_id]
    conversation["messages"].append(dict(role=role, content=content))
    conversation["updated_at"] = datetime.now(timezone.utc).isoformat()


def set_title_from_first_message(conversation_id, message):
    conversation = _store()[conversation_id]
    if conversation["title"] == "New conversation":
        title = " ".join(message.split())
        conversation["title"] = title[:39] + "..." if len(title) > 42 else title


def delete_conversation(conversation_id):
    _store().pop(conversation_id, None)
