import os
import json
import asyncio
import streamlit as st
from dotenv import load_dotenv

from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

# ─────────────────────────────
# Load environment variables
# ─────────────────────────────
load_dotenv()

# ─────────────────────────────
# MCP servers
# ─────────────────────────────
SERVERS = {
    "math": {
        "transport": "stdio",
        "command": "C:\\Users\\HP\\AppData\\Local\\Programs\\Python\\Python311\\Scripts\\uvx.exe",
        "args": [
            "--with",
            "fastmcp",
            "fastmcp",
            "run",
            "C:\\Users\\HP\\Desktop\\mcp-math-server\\main.py"
        ]
    },
    "expense": {
        "transport": "streamable_http",
        "url": "https://splendid-gold-dingo.fastmcp.app/mcp"
    }
}

SYSTEM_PROMPT = (
    "You are a helpful AI assistant. "
    "Use the math tool only for arithmetic operations. "
    "If the query is normal, answer directly without tools. "
    "When tools are used, do not narrate tool actions."
)

# ─────────────────────────────
# Streamlit setup
# ─────────────────────────────
st.set_page_config(page_title="MCP Chat", page_icon="🧰", layout="centered")
st.title("🧰 MCP Tool-Enabled Chat")

# ─────────────────────────────
# GLOBAL EVENT LOOP (fixes async loop mismatch errors)
# ─────────────────────────────
if "global_loop" not in st.session_state:
    st.session_state.global_loop = asyncio.new_event_loop()
    asyncio.set_event_loop(st.session_state.global_loop)

loop = st.session_state.global_loop


# ─────────────────────────────
# Initialize LLM, MCP client, tools (one-time only)
# ─────────────────────────────
if "initialized" not in st.session_state:

    # Load Gemini LLM
    st.session_state.llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        api_key=os.getenv("GOOGLE_API_KEY")
    )

    # MCP client (stdio + HTTP)
    st.session_state.client = MultiServerMCPClient(SERVERS)

    # Load server tools
    tools = loop.run_until_complete(st.session_state.client.get_tools())
    st.session_state.tools = tools
    st.session_state.tool_by_name = {t.name: t for t in tools}

    # Bind tools to LLM
    st.session_state.llm_with_tools = st.session_state.llm.bind_tools(
        tools,
        tool_choice="auto",
        allow_toolless=True
    )

    # Chat history
    st.session_state.history = [SystemMessage(content=SYSTEM_PROMPT)]

    st.session_state.initialized = True


# ─────────────────────────────
# Render chat conversation history
# ─────────────────────────────
for msg in st.session_state.history:
    if isinstance(msg, HumanMessage):
        with st.chat_message("user"):
            st.markdown(msg.content)

    elif isinstance(msg, AIMessage):
        if getattr(msg, "tool_calls", None):
            continue  # skip LLM's tool call messages
        with st.chat_message("assistant"):
            st.markdown(msg.content)


# ─────────────────────────────
# User message input
# ─────────────────────────────
user_text = st.chat_input("Type a message…")

if user_text:

    # Render user message immediately
    with st.chat_message("user"):
        st.markdown(user_text)
    st.session_state.history.append(HumanMessage(content=user_text))

    # ─────────────────────────────
    # FIRST PASS: LLM decides whether to call a tool
    # ─────────────────────────────
    first = loop.run_until_complete(
        st.session_state.llm_with_tools.ainvoke(st.session_state.history)
    )

    tool_calls = getattr(first, "tool_calls", None)

    if not tool_calls:
        # Direct answer (no tools used)
        with st.chat_message("assistant"):
            st.markdown(first.content or "")
        st.session_state.history.append(first)

    else:
        # Store the "tool_call" AI message (hidden from UI)
        st.session_state.history.append(first)

        # ─────────────────────────────
        # TOOL EXECUTION
        # ─────────────────────────────
        tool_msgs = []

        for tc in tool_calls:
            tool_name = tc["name"]
            tool_args = tc.get("args") or {}

            # Sometimes args come as JSON string
            if isinstance(tool_args, str):
                try:
                    tool_args = json.loads(tool_args)
                except:
                    pass

            # Execute chosen tool
            tool = st.session_state.tool_by_name[tool_name]
            tool_result = loop.run_until_complete(tool.ainvoke(tool_args))

            tool_msgs.append(
                ToolMessage(tool_call_id=tc["id"], content=json.dumps(tool_result))
            )

        # Add tool results into chat history
        st.session_state.history.extend(tool_msgs)

        # ─────────────────────────────
        # SECOND PASS: Final answer using tool results
        # ─────────────────────────────
        final = loop.run_until_complete(
            st.session_state.llm.ainvoke(st.session_state.history)
        )

        with st.chat_message("assistant"):
            st.markdown(final.content or "")

        st.session_state.history.append(
            AIMessage(content=final.content or "")
        )
