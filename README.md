# Gemini ReAct Research Agent

A CLI-based **ReAct (Reason + Act) AI Agent** built with Python, the **Google GenAI SDK**, and **SerpApi**. It autonomously searches the live web for real-time facts and evaluates safe AST-parsed math expressions to answer multi-step questions with cited sources.

## Features
* **Custom ReAct Execution Loop:** Uses a step-capped reasoning loop (`MAX_STEPS = 8`) to decide when to call external tools or return a final answer.
* **Live Web Search (`web_search`):** Fetches top organic Google search results via SerpApi for current events, news, and live data.
* **Sandboxed Calculator (`calculator`):** Evaluates arithmetic expressions safely using Python's `ast` module instead of unsafe `eval()`.

## Setup & Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/abhijeetprajapati442-art/ReAct-Research-Agent/tree/main
   cd AI_Project-3
   ```

2. **Install dependencies:**
   ```bash
   pip install google-genai serpapi python-dotenv
   ```

3. **Configure environment variables:**
   Copy `.env.example` to a new file named `.env` and add your API keys:
   ```env
   GEMINI_API_KEY=your_gemini_api_key_here
   SERPAPI_KEY=your_serpapi_key_here
   ```

4. **Run the agent:**
   ```bash
   python main.py
   ```