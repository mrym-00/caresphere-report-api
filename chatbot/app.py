"""ChatGPT-inspired Streamlit interface for the medical assistant."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components
from langchain_core.messages import AIMessage, HumanMessage

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from Symptoms_based_chatbot import DermatologyAssistant
from chat_store import (
    add_message,
    create_conversation,
    delete_conversation,
    get_messages,
    initialize_store,
    list_conversations,
    set_title_from_first_message,
)


st.set_page_config(
    page_title="CareSphere Assistant",
    page_icon="+",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    #MainMenu, footer, [data-testid="stToolbar"],
    [data-testid="stAppDeployButton"], [data-testid="stStatusWidget"],
    [data-testid="stDecoration"], [data-testid="stAppCreatorAvatar"],
    [class*="viewerBadge"], [class*="_viewerBadge"],
    [data-testid="stSidebarNav"] {
        display: none !important;
    }
    /* ---------- Foundation ---------- */
    :root {
        --ink: #202123;
        --muted: #6b7280;
        --line: #cbdcf0;
        --soft: #eaf3ff;
        --sidebar: #e2effc;
        --accent: #2563eb;
        --accent-dark: #1d4ed8;
        --accent-soft: #dbeafe;
        color-scheme: light !important;
    }
    html, body { color-scheme: light !important; }
    html, body, [class*="css"] {
        font-family: Inter, ui-sans-serif, -apple-system, BlinkMacSystemFont,
                     "Segoe UI", sans-serif;
    }
    .stApp {
        background: #ffffff;
        color: var(--ink);
    }
    [data-testid="stHeader"] {
        background: rgba(255, 255, 255, .94);
        border-bottom: 1px solid rgba(190, 211, 235, .8);
        backdrop-filter: blur(12px);
    }
    .main .block-container {
        max-width: 860px;
        padding-top: 1.5rem;
        padding-bottom: 7rem;
    }

    /* ---------- Sidebar ---------- */
    [data-testid="stSidebar"] {
        background: #f8fbff;
        border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] .block-container { padding-top: 1.4rem; }
    .side-brand {
        display: flex;
        align-items: center;
        gap: 11px;
        margin: 0 0 1.15rem 2px;
    }
    .side-logo, .hero-logo {
        display: grid;
        place-items: center;
        color: #fff;
        background: var(--accent);
        font-weight: 750;
        box-shadow: 0 6px 18px rgba(37, 99, 235, .2);
    }
    .side-logo { width: 34px; height: 34px; border-radius: 10px; font-size: 15px; }
    .side-name {
        color: #202123 !important;
        font-size: 1rem;
        font-weight: 700;
        letter-spacing: -.01em;
    }
    .side-caption { color: #6b7280 !important; font-size: .78rem; margin-top: 1px; }
    .side-section {
        color: #8a8f98;
        font-size: .68rem;
        font-weight: 700;
        letter-spacing: .08em;
        text-transform: uppercase;
        margin: 1.5rem 0 .55rem .15rem;
    }
    .privacy-note {
        color: #7b818b;
        font-size: .76rem;
        line-height: 1.5;
        border-top: 1px solid var(--line);
        margin-top: 1.2rem;
        padding-top: 1rem;
    }
    [data-testid="stSidebar"] .stButton > button {
        min-height: 42px;
        border: 1px solid #d9dde3;
        border-radius: 10px;
        background: #f8fbff !important;
        color: #303238 !important;
        font-weight: 600;
        text-align: left;
        transition: border-color .15s ease, box-shadow .15s ease;
    }
    [data-testid="stSidebar"] .stButton > button:hover {
        border-color: #8eb6e5;
        background: #eaf3ff !important;
        box-shadow: 0 2px 8px rgba(37,99,235,.08);
    }
    [data-testid="stSidebar"] .stButton > button p,
    [data-testid="stSidebar"] .stMarkdown p,
    [data-testid="stSidebar"] .stMarkdown li,
    [data-testid="stSidebar"] details summary {
        color: #303238 !important;
    }

    /* ---------- Empty state ---------- */
    .hero {
        text-align: center;
        padding: 8vh 0 2.2rem;
    }
    .hero-logo {
        width: 54px;
        height: 54px;
        border-radius: 17px;
        margin: 0 auto 1.2rem;
        font-size: 21px;
    }
    .hero h1 {
        color: #222428;
        font-size: clamp(1.7rem, 4vw, 2.25rem);
        letter-spacing: -.035em;
        margin: 0 0 .55rem;
        font-weight: 720;
    }
    .hero p {
        max-width: 550px;
        margin: auto;
        color: var(--muted);
        font-size: .98rem;
        line-height: 1.65;
    }
    .safety-pill {
        display: inline-flex;
        align-items: center;
        gap: 7px;
        margin-top: 1.15rem;
        padding: 7px 11px;
        color: #4f625e;
        background: var(--accent-soft);
        border: 1px solid #b8d4fa;
        border-radius: 999px;
        font-size: .75rem;
        font-weight: 600;
    }
    .safety-dot {
        width: 6px;
        height: 6px;
        border-radius: 50%;
        background: var(--accent);
    }
    .prompt-label {
        color: #858b94;
        font-size: .74rem;
        font-weight: 650;
        text-align: center;
        margin: .2rem 0 .65rem;
    }
    .prompt-grid .stButton > button, div[data-testid="column"] .stButton > button {
        min-height: 76px;
        width: 100%;
        padding: .8rem 1rem;
        border: 1px solid var(--line);
        border-radius: 13px;
        background: #e2efff !important;
        color: #30343a !important;
        text-align: left;
        line-height: 1.35;
        font-size: .86rem;
        box-shadow: 0 1px 2px rgba(0,0,0,.02);
        transition: all .16s ease;
    }
    div[data-testid="column"] .stButton > button:hover {
        border-color: #86afe3;
        background: #cfe4ff !important;
        transform: translateY(-1px);
        box-shadow: 0 4px 14px rgba(37,99,235,.1);
    }
    div[data-testid="column"] .stButton > button p {
        color: #30343a !important;
        opacity: 1 !important;
    }

    /* ---------- Active conversation ---------- */
    .conversation-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: .2rem 0 1rem;
        margin-bottom: .5rem;
        border-bottom: 1px solid var(--line);
    }
    .conversation-title { font-weight: 680; font-size: .95rem; }
    .status {
        display: flex;
        align-items: center;
        gap: 7px;
        color: #65706e;
        font-size: .74rem;
    }
    .status-dot { width: 7px; height: 7px; border-radius: 50%; background: #2563eb; }
    [data-testid="stChatMessage"] {
        background: transparent;
        border: 0;
        padding: 1rem .25rem;
        border-radius: 0;
    }
    [data-testid="stChatMessage"] + [data-testid="stChatMessage"] {
        border-top: 1px solid #f0f1f2;
    }
    [data-testid="stChatMessageAvatarUser"] {
        background: #e8eaed;
        color: #4b5057;
    }
    [data-testid="stChatMessageAvatarAssistant"] {
        background: var(--accent);
        color: #fff;
    }
    [data-testid="stChatMessageContent"] {
        color: #2f3135;
        font-size: .94rem;
        line-height: 1.7;
    }

    /* ---------- Composer ---------- */
    [data-testid="stChatInput"] {
        border: 1px solid #d7dbe0;
        border-radius: 16px;
        background: #eaf3ff !important;
        box-shadow: 0 6px 24px rgba(0, 0, 0, .075);
    }
    [data-testid="stChatInput"] > div,
    [data-testid="stChatInput"] textarea {
        background: #eaf3ff !important;
        color: #24272c !important;
        -webkit-text-fill-color: #24272c !important;
        caret-color: var(--accent) !important;
    }
    [data-testid="stChatInput"] textarea::placeholder {
        color: #777e87 !important;
        -webkit-text-fill-color: #777e87 !important;
        opacity: 1 !important;
    }
    [data-testid="stChatInput"] button {
        background: var(--accent) !important;
        color: #fff !important;
    }
    [data-testid="stChatInput"]:focus-within {
        border-color: #60a5fa;
        box-shadow: 0 6px 24px rgba(37, 99, 235, .14);
    }
    [data-testid="stBottomBlockContainer"] {
        background: linear-gradient(rgba(255,255,255,0), #ffffff 28%) !important;
        padding-bottom: 1.25rem;
    }
    .footer-note {
        color: #969ba3;
        text-align: center;
        font-size: .7rem;
        margin-top: .6rem;
    }

    /* Force consistent readable controls even when Streamlit inherits a dark
       operating-system theme. */
    .stApp .stButton > button,
    .stApp div[data-testid="stButton"] > button,
    .stApp button[kind="secondary"] {
        background-color: #e2efff !important;
        background-image: none !important;
        border: 1px solid #b7d1f2 !important;
        color: #172033 !important;
        -webkit-text-fill-color: #172033 !important;
        opacity: 1 !important;
    }
    .stApp .stButton > button p,
    .stApp .stButton > button span,
    .stApp button[kind="secondary"] p,
    .stApp button[kind="secondary"] span {
        color: #172033 !important;
        -webkit-text-fill-color: #172033 !important;
        opacity: 1 !important;
    }
    .stApp .stButton > button:hover,
    .stApp button[kind="secondary"]:hover {
        background-color: #cfe4ff !important;
        border-color: #7aa9e5 !important;
        color: #111827 !important;
    }
    .stApp .stButton > button:focus,
    .stApp .stButton > button:focus-visible,
    .stApp .stButton > button:active,
    .stApp button[kind="secondary"]:focus,
    .stApp button[kind="secondary"]:active {
        background-color: #bddbff !important;
        border-color: #2563eb !important;
        color: #111827 !important;
        box-shadow: 0 0 0 3px rgba(37,99,235,.16) !important;
    }
    [data-testid="stSidebar"] .stButton > button {
        background-color: #f8fbff !important;
    }
    [data-testid="stSidebar"] .stButton > button:hover {
        background-color: #d7e9ff !important;
    }
    [data-testid="stSidebar"] button[kind="primary"] {
        background-color: #2563eb !important;
        border-color: #2563eb !important;
        color: #ffffff !important;
    }
    [data-testid="stSidebar"] button[kind="primary"] p,
    [data-testid="stSidebar"] button[kind="primary"] span {
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
    }
    [data-testid="stSidebar"] button[kind="primary"]:hover {
        background-color: #1d4ed8 !important;
    }
    [data-testid="stBottom"],
    [data-testid="stBottomBlockContainer"] {
        background-color: #ffffff !important;
        border: 0 !important;
        box-shadow: none !important;
    }

    @media (max-width: 640px) {
        .main .block-container { padding: .75rem 1rem 6rem; }
        .hero { padding-top: 4vh; }
        .hero p { font-size: .9rem; }
        div[data-testid="column"] .stButton > button { min-height: 64px; }
    }

    /* The currently open conversation stays dark blue at all times. */
    section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"],
    [data-testid="stSidebar"] .stButton button[data-testid="stBaseButton-primary"],
    [data-testid="stSidebar"] button[kind="primary"] {
        background: #1d4ed8 !important;
        background-color: #1d4ed8 !important;
        background-image: none !important;
        border-color: #1d4ed8 !important;
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
        box-shadow: 0 4px 12px rgba(29, 78, 216, .2) !important;
    }
    section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] p,
    section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] span,
    [data-testid="stSidebar"] button[kind="primary"] p,
    [data-testid="stSidebar"] button[kind="primary"] span {
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
        opacity: 1 !important;
    }
    section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"]:hover,
    section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"]:focus,
    section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"]:active,
    [data-testid="stSidebar"] button[kind="primary"]:hover,
    [data-testid="stSidebar"] button[kind="primary"]:focus,
    [data-testid="stSidebar"] button[kind="primary"]:active {
        background: #1e40af !important;
        background-color: #1e40af !important;
        border-color: #1e40af !important;
        color: #ffffff !important;
    }
    /* Compact welcome: keep examples and the composer within a phone screen. */
    :root {
        --accent: #0f8c83;
        --accent-dark: #08766e;
        --accent-soft: #edf8f5;
        --line: #dfebe7;
    }
    .main .block-container, [data-testid="stMainBlockContainer"] {
        max-width: 720px;
        padding: 1rem 1.1rem 5rem !important;
    }
    .hero {
        padding: 20px 16px 18px;
        margin: 12px 0 10px;
        border: 1px solid #deede6;
        border-radius: 22px;
        background: linear-gradient(145deg, #f1faf5, #ffffff);
    }
    .hero-logo {
        width: 44px; height: 44px; border-radius: 14px;
        margin: 0 auto 16px; font-size: 28px;
        background: #e8f6f1; color: #08766e;
        box-shadow: none;
    }
    .hero h1 {
        font-size: clamp(1.4rem, 5.5vw, 1.8rem);
        line-height: 1.2; margin-bottom: 8px;
        color: #193d37; letter-spacing: -.035em;
    }
    .hero p { font-size: .88rem; line-height: 1.5; max-width: 290px; }
    .welcome-scope {
        margin-top: 14px; color: #52786b;
        font-size: .72rem; line-height: 1.5;
        letter-spacing: .015em;
    }
    .prompt-label {
        font-size: .72rem; font-weight: 500;
        margin: 8px 0 4px; text-transform: none;
    }
    .stApp .stButton > button {
        min-height: 44px !important; padding: .5rem .8rem !important;
        border-radius: 12px !important;
        background: #f4faf7 !important;
        border-color: #d9e9e2 !important;
        box-shadow: none !important;
    }
    .stApp .stButton > button:hover {
        background: #e8f6ef !important; border-color: #72b9a6 !important;
        transform: none !important;
    }
    .stApp .stButton > button p { font-size: .85rem !important; line-height: 1.4; }
    [data-testid="stChatInput"], [data-testid="stChatInput"] > div,
    [data-testid="stChatInput"] textarea { background: #f4f8f6 !important; }
    [data-testid="stChatInput"] { border-color: #d6e5df; box-shadow: none; }
    [data-testid="stChatInput"]:focus-within { border-color: #0f8c83; box-shadow: none; }
    [data-testid="stBottomBlockContainer"] { padding: .5rem 1rem .75rem !important; }
    .footer-note { font-size: .7rem; margin-top: 10px; line-height: 1.4; color: #7b8b84; }
    .conversation-header { padding: 0 0 .6rem; margin-bottom: 0; }
    .conversation-title { font-size: .88rem; }
    .status { font-size: .7rem; }
    @media (max-height: 640px) {
        .hero { padding-top: 12px; margin-top: 4px; }
        .hero-logo { margin-bottom: 10px; width: 36px; height: 36px; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def stored_messages(conversation_id: str) -> list[HumanMessage | AIMessage]:
    messages: list[HumanMessage | AIMessage] = []
    for message in get_messages(conversation_id):
        message_type = HumanMessage if message["role"] == "user" else AIMessage
        messages.append(message_type(content=message["content"]))
    return messages


def open_conversation(conversation_id: str) -> None:
    st.session_state.conversation_id = conversation_id
    st.session_state.messages = stored_messages(conversation_id)
    st.session_state.pop("pending_prompt", None)
    st.session_state.close_chat_sidebar = True


def start_new_conversation() -> None:
    open_conversation(create_conversation())


@st.cache_resource(show_spinner=False)
def load_assistant() -> DermatologyAssistant:
    return DermatologyAssistant()


initialize_store()

if "conversation_id" not in st.session_state:
    saved_conversations = list_conversations()
    first_conversation = (
        saved_conversations[0]["id"] if saved_conversations else create_conversation()
    )
    open_conversation(first_conversation)
elif "messages" not in st.session_state:
    st.session_state.messages = stored_messages(st.session_state.conversation_id)

if st.session_state.pop("close_chat_sidebar", False):
    # Streamlit 1.40 has no Python API for closing an already-open sidebar.
    # Click its own close control so its frontend state stays in sync.
    components.html(
        """<script>
        const doc = window.parent.document;
        function closeSidebar() {
          const sidebar = doc.querySelector('[data-testid="stSidebar"]');
          if (!sidebar || sidebar.getAttribute('aria-expanded') === 'false') return;
          const button = sidebar.querySelector(
            '[data-testid="stSidebarCollapseButton"] button, ' +
            'button[data-testid="baseButton-headerNoPadding"], ' +
            'button[kind="headerNoPadding"], button[aria-label="Close sidebar"]'
          );
          if (button) button.click();
        }
        [100, 400, 900].forEach(delay => setTimeout(closeSidebar, delay));
        </script>""",
        height=0,
    )


with st.sidebar:
    st.markdown(
        """
        <div class="side-brand">
            <div class="side-logo">+</div>
            <div>
                <div class="side-name">CareSphere</div>
                <div class="side-caption">Your health assistant</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.button("+  New conversation", use_container_width=True):
        start_new_conversation()
        st.rerun()

    st.markdown('<div class="side-section">Conversations</div>', unsafe_allow_html=True)
    for conversation in list_conversations():
        title_column, delete_column = st.columns([0.84, 0.16], gap="small")
        is_active = conversation["id"] == st.session_state.conversation_id
        if title_column.button(
            conversation["title"],
            key=f"open_{conversation['id']}",
            type="primary" if is_active else "secondary",
            use_container_width=True,
        ):
            open_conversation(conversation["id"])
            st.rerun()
        if delete_column.button(
            "x",
            key=f"delete_{conversation['id']}",
            help="Delete conversation",
            use_container_width=True,
        ):
            deleting_active = is_active
            delete_conversation(conversation["id"])
            if deleting_active:
                remaining = list_conversations()
                if remaining:
                    open_conversation(remaining[0]["id"])
                else:
                    start_new_conversation()
            st.rerun()

    st.markdown('<div class="side-section">For a better answer</div>', unsafe_allow_html=True)
    st.markdown(
        """
        Tell the assistant:

        - your main symptoms and their location
        - when they started and how they changed
        - relevant medical conditions or medicines
        - what makes the symptoms better or worse
        """
    )

    with st.expander("When to seek urgent help"):
        st.markdown(
            "Seek urgent medical care for chest pain, stroke symptoms, difficulty "
            "breathing, fainting, severe swelling, or rapidly worsening symptoms."
        )

    st.markdown(
        """
        <div class="privacy-note">
            Conversations stay within your current browser session. Messages and
            relevant reference excerpts are sent to Groq to generate replies.
            Do not include identifying information.
        </div>
        """,
        unsafe_allow_html=True,
    )


if not st.session_state.messages:
    st.markdown(
        """
        <section class="hero">
            <div class="hero-logo" aria-hidden="true">+</div>
            <h1>Understand your symptoms</h1>
            <p>Describe what you’re feeling and get clear guidance based on medical references.</p>
            <div class="welcome-scope">Skin · Joints · Heart · Hormones</div>
        </section>
        <div class="prompt-label">Not sure where to start? Try asking</div>
        """,
        unsafe_allow_html=True,
    )

    examples = [
        ("Why does my rash itch at night?", "I have an itchy rash that gets worse at night. What should I do next?"),
        ("My shoulder hurts when I lift my arm", "My shoulder hurts when I lift my arm. What should I do next?"),
    ]
    for label, example in examples:
        if st.button(label, key=f"example_{label}", use_container_width=True):
            st.session_state.pending_prompt = example
            st.rerun()
else:
    st.markdown(
        """
        <div class="conversation-header">
            <span class="conversation-title">CareSphere Assistant</span>
            <span class="status"><span class="status-dot"></span>Ready</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


for message in st.session_state.messages:
    role = "user" if isinstance(message, HumanMessage) else "assistant"
    with st.chat_message(role):
        st.markdown(message.content)


typed_prompt = st.chat_input("Describe your symptoms...")
prompt = typed_prompt or st.session_state.pop("pending_prompt", None)

if prompt:
    if len(prompt) > 4000:
        st.warning("Please keep your message below 4,000 characters.")
        st.stop()
    history = list(st.session_state.messages)
    st.session_state.messages.append(HumanMessage(content=prompt))
    add_message(st.session_state.conversation_id, "user", prompt)
    set_title_from_first_message(st.session_state.conversation_id, prompt)

    with st.chat_message("user"):
        st.markdown(prompt)

    if not os.getenv("GROQ_API_KEY"):
        response = (
            "The assistant is not configured yet. Add `GROQ_API_KEY` to the "
            "project `.env` file, then restart Streamlit."
        )
        with st.chat_message("assistant"):
            st.error(response)
    else:
        with st.chat_message("assistant"):
            try:
                with st.spinner("Reviewing the clinical reference..."):
                    response = load_assistant().ask(prompt, history)
                st.markdown(response)
            except Exception as exc:
                response = (
                    "I could not complete that request. Please check the model and "
                    "API configuration, then try again."
                )
                st.error(response)
                import logging
                logging.getLogger(__name__).exception("Chatbot request failed")

    st.session_state.messages.append(AIMessage(content=response))
    add_message(st.session_state.conversation_id, "assistant", response)

st.markdown(
    '<div class="footer-note">Health information only. Not a diagnosis.</div>',
    unsafe_allow_html=True,
)
