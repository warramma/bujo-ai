import json
import os
from typing import Annotated, TypedDict
from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from bujo_ai.database import (
    get_random_epiphany,
    get_vector_store,
    search_by_tag,
)
from bujo_ai.ingest import process_journal_upload

load_dotenv()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")


# --- 1. Define Agent Tools ---

@tool
def search_by_tag_tool(tag: str) -> str:
    """Search journal fragments in SQLite by a specific keyword or tag (e.g., 'react', 'interview-prep', 'crochet')."""
    try:
        results = search_by_tag(tag)
        if not results:
            return f"No journal entries found matching tag '{tag}'."
        formatted = []
        for r in results:
            loc = f"{r['journal_id']}, p.{r['page_number']}" if r["page_number"] else f"{r['journal_id']} ({r['entry_date'] or 'undated'})"
            formatted.append(f"[{loc}] ({r['entry_type']}) Tags: {r['tags']}\n{r['raw_text']}")
        return "\n\n---\n\n".join(formatted)
    except Exception as e:
        return f"Database search error: {str(e)}"


@tool
def semantic_journal_search_tool(query: str) -> str:
    """Perform semantic similarity search (RAG) across all transcribed journal fragments for concepts or themes."""
    try:
        vector_store = get_vector_store()
        docs = vector_store.similarity_search(query, k=4)
        if not docs:
            return "No semantically matching journal entries found."
        formatted = []
        for d in docs:
            meta = d.metadata
            page_str = f"p.{meta['page_number']}" if meta.get("page_number", -1) != -1 else meta.get("entry_date", "undated")
            formatted.append(
                f"[{meta.get('journal_id')} | {page_str} | {meta.get('entry_type')}] Tags: {meta.get('tags')}\n{d.page_content}"
            )
        return "\n\n---\n\n".join(formatted)
    except Exception as e:
        return f"Vector search error: {str(e)}"


@tool
def random_epiphany_tool(topic: str = "") -> str:
    """Retrieve a random highlight-worthy quote, reflection, or epiphany from the user's journals. Optionally filter by a topic keyword."""
    try:
        entry = get_random_epiphany(topic_filter=topic if topic.strip() else None)
        if not entry:
            return "No highlight-worthy entries found in the database yet."
        loc = f"{entry['journal_id']}, p.{entry['page_number']}" if entry["page_number"] else f"{entry['journal_id']} ({entry['entry_date'] or 'undated'})"
        source = f" — Source: {entry['source_attribution']}" if entry.get("source_attribution") else ""
        return f"[{loc}]{source}\nTags: {entry['tags']}\n\n{entry['raw_text']}"
    except Exception as e:
        return f"Error retrieving epiphany: {str(e)}"


@tool
def ingest_journal_image_tool(image_path: str, journal_id: str, journal_title: str) -> str:
    """Transcribe, tag, and archive a new handwritten journal page image into the database and vector store."""
    try:
        res = process_journal_upload(image_path, journal_id, journal_title)
        frag_count = len(res["extraction"]["fragments"])
        return f"Successfully archived to {res['saved_path']} and indexed {frag_count} fragment(s)."
    except FileNotFoundError as e:
        return f"File error: {str(e)}"
    except Exception as e:
        return f"Ingestion error: {str(e)}"


TOOLS = [
    search_by_tag_tool,
    semantic_journal_search_tool,
    random_epiphany_tool,
    ingest_journal_image_tool,
]


# --- 2. Define LangGraph State & Nodes ---

class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


SYSTEM_PROMPT = SystemMessage(
    content=(
        "You are BuJoAI, an intelligent commonplace book and bullet journal assistant. "
        "Help the user search their handwritten journals, uncover forgotten quotes/epiphanies, "
        "and index new pages. Always cite the exact Journal ID and page number or date when referencing entries. "
        "Use `search_by_tag_tool` for exact tag/topic lookups, `semantic_journal_search_tool` for conceptual questions, "
        "`random_epiphany_tool` when asked for a random quote/epiphany/inspiration, and `ingest_journal_image_tool` "
        "when given a file path to index."
    )
)


def agent_node(state: AgentState):
    llm = ChatGoogleGenerativeAI(model=GEMINI_MODEL).bind_tools(TOOLS)
    response = llm.invoke([SYSTEM_PROMPT] + state["messages"])
    return {"messages": [response]}


def build_graph():
    workflow = StateGraph(AgentState)
    workflow.add_node("agent", agent_node)
    workflow.add_node("tools", ToolNode(TOOLS))

    workflow.add_edge(START, "agent")
    workflow.add_conditional_edges("agent", tools_condition)
    workflow.add_edge("tools", "agent")

    return workflow.compile()


if __name__ == "__main__":
    app = build_graph()
    test_queries = [
        "What debugging issues did I run into with React or nested objects?",
        "Give me a random quote or epiphany from my journals.",
        "Find everything tagged 'interview-prep'.",
    ]
    for q in test_queries:
        print(f"\n=== QUERY: {q} ===")
        result = app.invoke({"messages": [HumanMessage(content=q)]})
        print(result["messages"][-1].content)