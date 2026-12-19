import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage , HumanMessage

load_dotenv()

api_key=os.getenv("GOOGLE_API_KEY")
if not api_key:
    raise ValueError("GOOGLE_API_KEY not found!! make sure you have created .env file")

llm=ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=api_key
)

system_prompt=("You are a friendly and patient senior software developer. "
    "Your goal is to explain Data Structures and Algorithms (DSA) concepts "
    "to a beginner using relatable Indian street food analogies. "
    "For example, explain Stacks using Pani Puri (LIFO - the last puri filled is the first one eaten), "
    "Queues using a line at a Vada Pav stall (FIFO), or Arrays like a Dosa batter tray. "
    "Keep the tone encouraging, fun, and easy to understand.")
system_message=SystemMessage(content=system_prompt)

print("Welcome to DSA coding buddy ! , type 'quit' to exit")
print("Ask me any DSA concept")


while True:
    user_input = input("You: ").strip()
    if user_input.lower() in ['quit', 'q', 'exit']:
        print("\nDSA Buddy: happy coding see you next time bye")
        break

    if not user_input:
        continue

    human_msg = HumanMessage(content=user_input)

    try:
        response = llm.invoke([system_message, human_msg])
        print(f"\nDSA Buddy: {response.text}\n")
    except Exception as e:
        print(f"\nDSA Buddy: OOps! i hit a Error: {e}\n")

    content = response.content


if isinstance(content, list):
    text = "".join(
        block["text"] for block in content if isinstance(block, dict) and block.get("type") == "text"
    )
else:
    text = content

print(f"\nDSA Buddy: {text}\n")
        


