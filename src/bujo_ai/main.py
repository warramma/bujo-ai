import tempfile
from pathlib import Path
import streamlit as st
import streamlit.components.v1 as components
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from bujo_ai.database import get_random_epiphany, init_db
from bujo_ai.graph import build_graph
from bujo_ai.ingest import process_journal_upload

st.set_page_config(page_title="BuJoAI", page_icon="📓", layout="wide")
init_db()


@st.cache_resource
def load_agent():
    return build_graph()


def render_mermaid(mermaid_code: str, height: int = 380):
    """Renders a LangGraph Mermaid diagram cleanly inside Streamlit."""
    html = f"""
    <div class="mermaid" style="display: flex; justify-content: center; background: white; padding: 16px; border-radius: 8px;">
        {mermaid_code}
    </div>
    <script type="module">
        import mermaid from 'https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.esm.min.mjs';
        mermaid.initialize({{ startOnLoad: true, theme: 'default' }});
    </script>
    """
    components.html(html, height=height, scrolling=True)


agent = load_agent()

st.title("📓 BuJoAI — Bullet Journal Indexer")

tab_chat, tab_upload, tab_epiphany, tab_arch = st.tabs(
    ["Ask & Search Journals", "Upload & Index Page", "Random Epiphany", "LangGraph Architecture"]
)

# --- TAB 1: Conversational Agent ---
with tab_chat:
    st.caption("Ask conceptual questions, search by tag, or recall past notes with exact page citations.")
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input("e.g., What career advice did I write down from Aadya?"):
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Searching your journals with AI..."):
                res = agent.invoke({"messages": [HumanMessage(content=prompt)]})
                reply = res["messages"][-1].content
                if isinstance(reply, list):
                    reply = "".join(block.get("text", "") for block in reply if isinstance(block, dict))
                st.markdown(reply)

                # Record trace for Tab 4
                trace = [f"**User Query:** {prompt}"]
                for m in res["messages"][1:]:
                    if isinstance(m, AIMessage) and m.tool_calls:
                        for tc in m.tool_calls:
                            trace.append(f"**Tool Call:** `{tc['name']}({tc['args']})`")
                    elif isinstance(m, ToolMessage):
                        preview = str(m.content)[:300] + ("..." if len(str(m.content)) > 300 else "")
                        trace.append(f"**Tool Result (`{m.name}`):** {preview}")
                trace.append("**Final Response:** Returned synthesized answer.")
                st.session_state.last_trace = trace

        st.session_state.chat_history.append({"role": "assistant", "content": reply})

# --- TAB 2: Upload & Auto-File Image ---
with tab_upload:
    st.subheader("Digitize a Handwritten Page")
    col1, col2 = st.columns(2)
    with col1:
        journal_id = st.text_input("Journal ID", value="J08")
    with col2:
        journal_title = st.text_input("Journal Title / Nickname", value="Personal Journal 8")

    uploaded_file = st.file_uploader(
        "Upload a journal photo (.jpg, .png, .heic)", type=["jpg", "jpeg", "png", "heic"]
    )

    if uploaded_file and st.button("Transcribe & Index Page", type="primary"):
        with st.spinner("Running Vision OCR, PII guardrails, and indexing..."):
            suffix = Path(uploaded_file.name).suffix
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded_file.getvalue())
                tmp_path = tmp.name

            try:
                result = process_journal_upload(tmp_path, journal_id, journal_title)
                st.success(f"Archived to `{result['saved_path']}`!")
                st.json(result["extraction"])
            except Exception as e:
                st.error(f"Error processing page: {e}")
            finally:
                Path(tmp_path).unlink(missing_ok=True)

# --- TAB 3: Serendipity / Random Quote ---
with tab_epiphany:
    st.subheader("Surface a Forgotten Quote or Epiphany")
    topic_filter = st.text_input("Optional topic filter (leave blank for anything)", placeholder="e.g., career-advice")
    if st.button("✨ Pull Random Epiphany", type="primary"):
        entry = get_random_epiphany(topic_filter=topic_filter or None)
        if entry:
            loc = f"{entry['journal_id']}, p.{entry['page_number']}" if entry["page_number"] else f"{entry['journal_id']} ({entry['entry_date'] or 'undated'})"
            st.info(f"**Source:** {loc} | **Tags:** `{entry['tags']}`")
            st.markdown(f"> {entry['raw_text']}")
        else:
            st.warning("No matching entries found.")

# --- TAB 4: Live LangGraph Diagram & Last Run Trace ---
with tab_arch:
    st.subheader("Compiled LangGraph StateGraph")
    try:
        png_bytes = agent.get_graph().draw_mermaid_png()
        st.image(png_bytes, caption="LangGraph StateGraph", use_container_width=False)
    except Exception:
        # Fallback to raw Mermaid code block if offline/mermaid.ink is unreachable
        st.code(agent.get_graph().draw_mermaid(), language="mermaid")