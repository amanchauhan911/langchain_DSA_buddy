# 🥟 ChaatDSA — Your AI Street Food DSA Buddy

**ChaatDSA** is a beginner-friendly AI chatbot that explains Data Structures and Algorithms (DSA) using relatable Indian street food analogies—built with **Python**, **LangChain**, and the **Google Gemini API**.

Instead of dry textbook definitions, learn core CS concepts the fun way:
- **Stacks (LIFO):** A tower of Pani Puris at the stall (the last puri placed on top is the first one served).
- **Queues (FIFO):** Waiting in line at a Vada Pav stall.
- **Arrays:** A Dosa batter tray.

---

## ✨ Features
- **Analogy-Driven Explanations:** Custom system prompting transforms a senior-developer persona into a patient, encouraging street-food tutor.
- **Interactive CLI Loop:** Ask as many DSA questions as you want directly in your terminal or Jupyter Notebook.
- **Safe API Handling:** Uses `python-dotenv` for secure API key management, empty-input checks, and graceful error handling.
- **Clean Output Parsing:** Extracts readable text from Gemini's structured message responses.

---

## 🛠️ Tech Stack
- **Language:** Python 3.13+
- **LLM Framework:** [LangChain](https://www.langchain.com/) (`langchain-core`, `langchain-google-genai`)
- **Model:** Google Gemini (`gemini-3.5-flash-lite`)
- **Environment Management:** `python-dotenv`

---

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/ChaatDSA.git
cd ChaatDSA
```

### 2. Create a virtual environment & install dependencies
```bash
python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate

pip install python-dotenv langchain-google-genai langchain-core
```

### 3. Configure your Gemini API key
Create a `.env` file in the root directory of the project and add your Google AI Studio API key:
```env
GOOGLE_API_KEY=your_gemini_api_key_here
```

> **Note:** Never commit your `.env` file to GitHub! Make sure `.env` is listed in your `.gitignore`.

### 4. Run the chatbot
Open and run `main.ipynb` in Jupyter / VS Code, or run it as a Python script. When prompted, type your DSA question:

```text
Welcome to DSA coding buddy ! , type 'quit' to exit
Ask me any DSA concept
You: what is stack ?
```
Type `quit`, `q`, or `exit` to end the session.

---

## 📁 Project Structure
```text
ChaatDSA/
├── main.ipynb      # Main Jupyter Notebook running the chatbot
├── .env            # Stores GOOGLE_API_KEY (ignored by Git)
├── .gitignore      # Prevents committing secrets & venv
└── README.md       # Project documentation
```

---

## 🔮 Future Improvements
- [ ] **Conversation Memory:** Add `AIMessage` history tracking so the bot remembers follow-up questions.
- [ ] **Streaming Responses:** Stream replies token-by-token for a snappier chat experience.
- [ ] **Web UI:** Build a simple frontend using Streamlit or Gradio.
- [ ] **Code Examples:** Let users toggle between Python, Java, and C++ snippets alongside analogies.

---

## 📄 License
This project is open source and available under the [MIT License](LICENSE).

---

*Built with curiosity, Python, and cravings for Pani Puri.*