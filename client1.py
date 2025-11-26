import asyncio
from langchain_mcp_adapters.client import MultiServerMCPClient
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
import os
from langchain_core.messages import ToolMessage
import json

load_dotenv()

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
    "transport": "streamable_http",  # if this fails, try "sse"
    "url": "https://splendid-gold-dingo.fastmcp.app/mcp"
}

}

async def main():
    client = MultiServerMCPClient(SERVERS)
    tools = await client.get_tools()
    named_tool = {tool.name: tool for tool in tools}
    
    
    

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        api_key=os.getenv("GOOGLE_API_KEY")
    )

    # Bind tools and allow tool-less answers
    llm_with_tools = llm.bind_tools(
        tools,
        tool_choice="auto",
        allow_toolless=True  # ⭐ important: allow GK answers without calling a tool
    )

    # Use system_message as the first message
    system_message = (
        "You are a helpful AI assistant. You can answer general knowledge, factual, "
        "and normal questions directly. Use the math tool ONLY for arithmetic operations "
        "(addition, subtraction, multiplication, division). If the question is not math, "
        "answer normally without calling tools."
    )

    prompt = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": "can you divide 120 by 10"}
    ]

    # Get responsess
    response = await llm_with_tools.ainvoke(prompt)

    if not getattr(response, "tool_calls", None):
        print("\nDirect Answer:", response.content)
        return

    # Execute tools if any
    tool_messages = []
    for tc in response.tool_calls:
        selected_tool = tc["name"]
        selected_tool_args = tc.get("args") or {}
        selected_tool_id = tc["id"]

        result = await named_tool[selected_tool].ainvoke(selected_tool_args)
        tool_messages.append(
            ToolMessage(tool_call_id=selected_tool_id, content=json.dumps(result))
        )

    final_response = await llm_with_tools.ainvoke([*prompt, response, *tool_messages])
    print("\nFinal Response:", final_response.content)


if __name__ == "__main__":
    asyncio.run(main())
