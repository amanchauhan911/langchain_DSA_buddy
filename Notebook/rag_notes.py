import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.document_loaders import DirectoryLoader, TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

# ---------------------------------------------------------
# 1. Load Documents from /docs folder
# ---------------------------------------------------------
# Resolve the docs folder relative to this script (repo root / docs)
DOCS_DIR = Path(__file__).resolve().parent.parent / "docs"

md_loader = DirectoryLoader(
    str(DOCS_DIR),
    glob="**/*.md",
    loader_cls=TextLoader,
    loader_kwargs={"autodetect_encoding": True},
    show_progress=False,
)
pdf_loader = DirectoryLoader(
    str(DOCS_DIR),
    glob="**/*.pdf",
    loader_cls=PyPDFLoader,
    show_progress=False,
)
docs = md_loader.load() + pdf_loader.load()
print(f"📚 Loaded {len(docs)} documents")

if not docs:
    raise SystemExit(f"❌ No .md or .pdf documents found in {DOCS_DIR}")

# ---------------------------------------------------------
# 2. Split Documents into Chunks
# ---------------------------------------------------------
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,      # Size of each chunk
    chunk_overlap=50     # Overlap to preserve context between chunks
)
chunks = splitter.split_documents(docs)
print(f"✂️  Split into {len(chunks)} chunks")

# ---------------------------------------------------------
# 3. Create Embeddings & Vector Store
# ---------------------------------------------------------
embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-2",
    google_api_key=os.getenv("GOOGLE_API_KEY")
)

vectorstore = FAISS.from_documents(chunks, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})  # Return top 3 relevant chunks
print("✅ Vector store created")

# ---------------------------------------------------------
# 4. Setup LLM & Prompt
# ---------------------------------------------------------
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
)

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful DSA study assistant. Answer questions using ONLY the provided context. "
               "If the context doesn't contain the answer, say 'I don't have that information in your notes.' "
               "Be concise and reference the source when possible."),
    ("human", "Context:\n{context}\n\nQuestion: {question}")
])

# ---------------------------------------------------------
# 5. Build the RAG Chain (LCEL!)
# ---------------------------------------------------------
def format_docs(docs):
    """Convert retrieved docs into a single string"""
    return "\n\n".join(doc.page_content for doc in docs)

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# ---------------------------------------------------------
# 6. Chat Loop
# ---------------------------------------------------------
print("\n🧠 Welcome to your DSA Notes Assistant!")
print("Ask questions about your notes. Type 'quit' to exit.\n")

while True:
    question = input("You: ")
    if question.lower() in ['quit', 'exit', 'q']:
        print("\nHappy studying! See you next time. 👋")
        break
    
    try:
        answer = rag_chain.invoke(question)
        print(f"\nAssistant: {answer}\n")
    except Exception as e:
        print(f"\n❌ Error: {e}\n")