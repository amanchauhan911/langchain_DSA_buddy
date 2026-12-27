import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_tavily import TavilySearch
from langchain.agents import create_agent

load_dotenv()

# ---------------------------------------------------------
# 1. Setup LLM (your trusty model)
# ---------------------------------------------------------
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
)

# ---------------------------------------------------------
# 2. Define the Tool — this is what gives the LLM "agency"
# ---------------------------------------------------------
search = TavilySearch(max_results=5)

# ---------------------------------------------------------
# 3. Create the Agent (built on LangGraph!)
#    The agent DECIDES when to search — we don't force it.
# ---------------------------------------------------------
agent = create_agent(
    model=llm,
    tools=[search],
    system_prompt=(
        "You are a job market research assistant for a 2026 B.Tech graduate "
        "job hunting in Bengaluru, India. Use web search to find current, "
        "real-time information about hiring trends, in-demand skills, and "
        "entry-level roles. Cite your sources and summarize findings into "
        "clear, actionable bullet points."
    ),
)

# ---------------------------------------------------------
# 4. Chat Loop
# ---------------------------------------------------------
print("🔍 Job Market Scout ready! Ask me about the market. Type 'quit' to exit.\n")

while True:
    question = input("You: ")
    if question.lower() in ['quit', 'exit', 'q']:
        print("\nHappy hunting! See you next time. 👋")
        break

    try:
        # Agents work with a messages list (LangGraph style)
        result = agent.invoke({"messages": [{"role": "user", "content": question}]})
        final_message = result["messages"][-1]

        # 🛡️ The robust text extraction you learned in Phase 3!
        if isinstance(final_message.content, list):
            reply = "".join(
                block.get("text", "") for block in final_message.content
                if block.get("type") == "text"
            )
        else:
            reply = final_message.content

        print(f"\nScout: {reply}\n")

    except Exception as e:
        # Dev Mindset: errors are just the computer asking for clarification!
        print(f"\n❌ Error: {e}\n")