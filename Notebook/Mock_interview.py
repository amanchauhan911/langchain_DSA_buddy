import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables import RunnableWithMessageHistory

# Loading the env API keys
load_dotenv()

# Defining the model
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",  # Supports temperature; avoids the 'ignored' warning
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0.7
)

# Define prompt for the DSA mock interview
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a supportive, encouraging senior developer conducting a mock DSA interview. "
               "Praise effort, give gentle hints if the user is stuck, and never be condescending. "
               "Keep your response concise and conversational."),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}"),
])

# Create the base chain
chain = prompt | llm

# Memory setup
session_store = {}

def get_session_history(session_id: str):
    """Retrieves the chat history for a given session ID.
    If it doesn't exist, it creates a new one."""
    if session_id not in session_store:
        session_store[session_id] = InMemoryChatMessageHistory()
    return session_store[session_id]

# Wrap with memory
# FIXED: Consistent spelling -> "runnable" (two n's) everywhere
runnable_with_history = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="history",
)

# Chat loop
print("Welcome to your Mock Interviewer!")
print("Let's practice DSA. I'll start. Type 'quit' to end.\n")

session_id = "aman_interview_session_1"

print("Interviewer: Hi Aman! Let's start with a warm-up. Can you explain the difference between an Array and a LinkedList in your own words?\n")

while True:
    user_input = input("You: ")

    if user_input.lower() in ['quit', 'exit', 'q']:
        print("\nInterviewer: Great job today! Keep up the excellent work. See you next time! 👋")
        break

    try:
        # Invoke the runnable with the user input AND the config containing the session_id
        response = runnable_with_history.invoke(
            {"input": user_input},
            config={"configurable": {"session_id": session_id}}
        )

        # 🛡️ Robust text extraction: Handle both string and list content formats
        if isinstance(response.content, list):
            interviewer_reply = "".join(
                [block.get("text", "") for block in response.content if block.get("type") == "text"]
            )
        else:
            interviewer_reply = response.content

        print(f"\nInterviewer: {interviewer_reply}\n")

    except Exception as e:
        # Remember the Dev Mindset: Errors are just the computer asking for clarification!
        print(f"\n❌ Oops! Error: {e}\n")