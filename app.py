
import streamlit as st
import json
import uuid
from pathlib import Path
from copy import deepcopy

from rag import PDF_PATH, build_index, ask_question, render_page


# PAGE CONFIGURATION
st.set_page_config(
    page_title="KLH ScholarAI",
    page_icon="🎓",
    layout="centered"
)


# WEBSITE DESIGN
st.markdown("""
<style>

.block-container {
    max-width: 1000px;
    padding-top: 2rem;
    padding-bottom: 7rem;
}

[data-testid="stChatMessage"] {
    border: 1px solid #dfe5ec;
    border-radius: 16px;
    padding: 18px;
    margin-bottom: 12px;
    background: #ffffff;
}

[data-testid="stChatMessage"] p,
[data-testid="stChatMessage"] li {
    font-size: 18px !important;
    line-height: 1.8;
    color: #172b4d;
}

[data-testid="stChatInput"] textarea {
    font-size: 18px !important;
}

.hero {
    background: linear-gradient(120deg, #650d20, #a51c30);
    color: white;
    border-radius: 19px;
    padding: 28px;
    margin-bottom: 24px;
}

.hero h1 {
    color: white !important;
    font-size: 36px;
    margin: 0 0 8px;
    padding: 0;
}

.hero p {
    color: #f8e7eb;
    margin: 0;
    font-size: 17px;
}

[data-testid="stSidebar"] {
    border-right: 1px solid #e2e8f0;
}

.stButton button {
    border-radius: 10px;
    text-align: left;
    min-height: 44px;
    font-size: 16px;
}

</style>

<div class="hero">
    <h1>🎓 KLH ScholarAI</h1>
    <p>Academic Rules Assistant · Y25 B.Tech. AI &amp; DS</p>
</div>

""", unsafe_allow_html=True)


# LOAD DOCUMENT
@st.cache_resource
def load_index(path, modified):
    return build_index(path)


@st.cache_data(show_spinner=False)
def page_preview(i, modified):
    return render_page(i, zoom=1.8)


if not PDF_PATH.is_file():
    st.error("Academic regulations PDF not found.")
    st.stop()


try:
    with st.spinner("Preparing academic knowledge base..."):
        index = load_index(
            PDF_PATH,
            PDF_PATH.stat().st_mtime_ns
        )

except Exception:
    st.error("Unable to read the academic PDF.")
    st.stop()



# PERMANENT CHAT HISTORY
HISTORY_FILE = Path(__file__).parent / "chat_history.json"

LOCAL_HISTORY = (
    Path(__file__).parent / ".env"
).is_file()


if "chat_history" not in st.session_state:
    try:
        saved = (
            json.loads(
                HISTORY_FILE.read_text(encoding="utf-8")
            )
            if LOCAL_HISTORY else {}
        )

        st.session_state.chat_history = (
            saved if isinstance(saved, dict) else {}
        )

    except (OSError, json.JSONDecodeError):
        st.session_state.chat_history = {}


if "messages" not in st.session_state:
    st.session_state.messages = []


if "chat_id" not in st.session_state:
    st.session_state.chat_id = str(uuid.uuid4())


if "draft" not in st.session_state:
    st.session_state.draft = None


# SAVE CONVERSATION
def save_chat():

    if not st.session_state.messages:
        return

    st.session_state.chat_history[
        st.session_state.chat_id
    ] = deepcopy(st.session_state.messages)

    # Prevent shared chat storage during online deployment
    if not LOCAL_HISTORY:
        return

    try:
        temporary = HISTORY_FILE.with_suffix(".tmp")

        temporary.write_text(
            json.dumps(
                st.session_state.chat_history,
                indent=2,
                ensure_ascii=False
            ),
            encoding="utf-8"
        )

        temporary.replace(HISTORY_FILE)

    except (OSError, TypeError):
        st.warning("Unable to save chat history locally.")


# START NEW CHAT
def new_chat():

    save_chat()

    st.session_state.chat_id = str(uuid.uuid4())
    st.session_state.messages = []
    st.session_state.draft = None



# OPEN PREVIOUS CHAT
def open_chat(chat_id):

    save_chat()

    st.session_state.chat_id = chat_id

    st.session_state.messages = deepcopy(
        st.session_state.chat_history[chat_id]
    )

    st.session_state.draft = None


# SUGGESTED QUESTION
def choose(question):
    st.session_state.draft = question


# SUGGESTED ACADEMIC TOPICS
topics = {
    "📋 Attendance":
        "What are the attendance and condonation requirements?",

    "📊 Grades & CGPA":
        "Explain absolute grading and relative grading.",

    "📝 Examinations":
        "What are the rules for supplementary examinations?",

    "📚 Credits":
        "What are the maximum regular and summer semester credits?",

    "🏅 Honors & Minor":
        "What are the requirements for an Honors or Minor degree?",

    "🔄 Branch Transfer":
        "What are the rules for changing my branch?"
}


# SIDEBAR
with st.sidebar:

    st.title("🎓 ScholarAI")

    st.button(
        "＋ New Chat",
        on_click=new_chat,
        use_container_width=True,
        type="primary"
    )

    st.success("Academic regulations loaded")

    total_pages = len(
        set(c["pdf_index"] for c in index[0])
    )

    st.caption(
        f"{total_pages} pages · "
        f"{len(index[0])} indexed passages"
    )

    st.divider()


    # PREVIOUS CHAT HISTORY
    st.subheader("💬 Previous Chats")

    if not st.session_state.chat_history:

        st.caption("No previous conversations")

    else:

        for chat_id, messages in reversed(
            list(st.session_state.chat_history.items())
        ):

            title = next(
                (
                    m["content"]
                    for m in messages
                    if m["role"] == "user"
                ),
                "New conversation"
            )

            short_title = (
                title[:38] + "..."
                if len(title) > 38
                else title
            )

            st.button(
                f"💬 {short_title}",
                key=f"history_{chat_id}",
                on_click=open_chat,
                args=(chat_id,),
                use_container_width=True,
                help=title,
                type=(
                    "primary"
                    if chat_id == st.session_state.chat_id
                    else "secondary"
                )
            )

    st.divider()


    # ACADEMIC TOPICS
    st.subheader("Explore Topics")

    for label, question in topics.items():

        st.button(
            label,
            on_click=choose,
            args=(question,),
            use_container_width=True,
            key="sidebar_" + label
        )

    st.divider()


    # DOWNLOAD DOCUMENT
    st.download_button(
        "📄 Download Academic PDF",
        PDF_PATH.read_bytes(),
        file_name=PDF_PATH.name,
        mime="application/pdf",
        use_container_width=True
    )


    # DOWNLOAD CONVERSATION
    transcript = "\n\n".join(
        f"{message['role'].title()}: "
        f"{message['content']}"

        for message in st.session_state.messages
    )

    if transcript:

        st.download_button(
            "⬇️ Download Chat",
            transcript,
            file_name="scholarai-chat.txt",
            mime="text/plain",
            use_container_width=True
        )

    st.divider()

    st.caption("GENesis AI Hackathon")
    st.caption("Powered by Multimodal RAG")

    st.caption(
        "Confirm important academic decisions "
        "with your academic office."
    )


# DISPLAY CHAT MESSAGES
def show_message(message, position):

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        sources = message.get("sources", [])

        if sources:

            st.caption("📖 Document Evidence")

            seen = set()

            for source in sources:

                key = (
                    source["page"],
                    source["section"]
                )

                if key in seen:
                    continue

                seen.add(key)

                with st.expander(
                    f"📄 Page {source['page']} · "
                    f"{source['section']}"
                ):

                    for passage in sources:

                        if (
                            passage["page"],
                            passage["section"]
                        ) == key:

                            st.write(passage["text"])

                    if st.checkbox(
                        "View Original PDF Page",
                        key=(
                            f"page_{st.session_state.chat_id}_"
                            f"{position}_{source['source_id']}"
                        )
                    ):

                        st.image(
                            page_preview(
                                source["pdf_index"],
                                PDF_PATH.stat().st_mtime_ns
                            ),
                            use_container_width=True
                        )


        # RETRY FAILED QUESTION
        if message.get("failed"):

            st.button(
                "🔄 Retry Question",
                key=(
                    f"retry_{st.session_state.chat_id}_"
                    f"{position}"
                ),
                on_click=choose,
                args=(message["question"],)
            )


# WELCOME SCREEN
if not st.session_state.messages:

    st.title("How can I help you today?")

    st.write(
        "Ask me about attendance, grades, exams, "
        "credits and academic regulations."
    )

    st.caption(
        "Answers are supported by the provided "
        "academic regulations document."
    )

    for start in (0, 2, 4):

        columns = st.columns(2)

        for column, (label, question) in zip(
            columns,
            list(topics.items())[start:start + 2]
        ):

            column.button(
                label,
                on_click=choose,
                args=(question,),
                use_container_width=True,
                key="home_" + label
            )


# DISPLAY EXISTING CONVERSATION
for i, message in enumerate(
    st.session_state.messages
):

    show_message(message, i)


# CHAT INPUT
typed_question = st.chat_input(
    "Ask about your academic regulations...",
    max_chars=1500
)

question = (
    typed_question or st.session_state.draft
)


# PROCESS STUDENT QUESTION
if question:

    st.session_state.draft = None

    question = question.strip()

    if question:

        previous_messages = list(
            st.session_state.messages
        )

        user_message = {
            "role": "user",
            "content": question
        }

        st.session_state.messages.append(
            user_message
        )

        show_message(
            user_message,
            len(previous_messages)
        )


        # GENERATE AI RESPONSE
        with st.chat_message("assistant"):

            with st.spinner(
                "Searching academic regulations "
                "and checking sources..."
            ):

                try:

                    answer, sources = ask_question(
                        question,
                        index,
                        previous_messages
                    )

                    message = {
                        "role": "assistant",
                        "content": answer,
                        "sources": sources
                    }

                except Exception as e:

                    error = str(e).lower()


                    if (
                        "429" in error
                        or "quota" in error
                        or "resource_exhausted" in error
                    ):

                        friendly = (
                            "The AI service has reached "
                            "its usage limit. "
                            "Please wait and retry."
                        )

                    elif (
                        "404" in error
                        or "not_found" in error
                    ):

                        friendly = (
                            "The configured Gemini model "
                            "is unavailable. Check "
                            "GEMINI_MODEL in your .env file."
                        )

                    elif (
                        "api key" in error
                        or "403" in error
                        or "401" in error
                    ):

                        friendly = (
                            "Authentication failed. "
                            "Please check your Gemini "
                            "API key."
                        )

                    else:

                        friendly = (
                            "The AI service could not "
                            "respond. Please check "
                            "your connection and retry."
                        )


                    message = {
                        "role": "assistant",
                        "content": friendly,
                        "failed": True,
                        "question": question
                    }


                # SAVE ASSISTANT RESPONSE
                st.session_state.messages.append(
                    message
                )

                save_chat()

        st.rerun()
