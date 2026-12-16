🧠DocuMind AI

**Intelligent Document Intelligence Platform**

Upload a document, ask questions in plain English, and create answers, charts, and quizzes. AI requests send relevant document text to the configured Groq or Google provider.

**Live Demo:** https://documind-ai.streamlit.app

---

## What Is DocuMind AI?

DocuMind AI lets you upload documents and have a conversation with them. Instead of manually reading through pages of content, you simply ask a question and get a precise, grounded answer in seconds.

It uses a multi-agent AI system that intelligently routes your question to the right tool — whether that is semantic search, keyword search, data computation, or a combination of all three.

---

## Features

**General workspace (local single-user mode)**
- Enable it on a private local deployment with `DOCUMIND_ENABLE_GENERAL_WORKSPACE=true` in `.env`. It is disabled when unset, including on public deployments.
- Chat without a document, search this session's conversations, and manage session knowledge sources and notes
- Choose Groq or Gemini; `Auto` tries Groq then Gemini
- Opt into keyless web search for web evidence and source links shown during the active session; results depend on public search service availability
- Use response mode, audience, and depth controls, plus starter prompts
- Chats, uploaded content, sources, notes, and generated answers stay in server memory for the active browser session. Switching between Chat and Documents keeps them available. Signing out, ending the session, or restarting the server clears them. The app does not save new chat or document content to a local database or temporary upload file.

**Skills across the workspace**
- Choose a built-in skill from the **Skill** picker. **Auto** matches phrases declared by each skill; an explicit choice applies that skill to written answers.
- Open **Skills** from either chat mode to create, import, edit, and delete skills. On a private local deployment (`DOCUMIND_ENABLE_GENERAL_WORKSPACE=true`), the workspace uses the saved library in `data/skills/`.
- Import a UTF-8 file named `SKILL.md` (maximum 16 KB). This release reads its Markdown instructions and standard YAML metadata. It does not execute scripts, load referenced files, or grant the `allowed-tools` field any permissions.
- Signed-in public users save personal skills to PostgreSQL and can use the same library in both chat modes.

Example `SKILL.md`:

```markdown
---
name: meeting-brief
description: Prepare a concise meeting brief with decisions and action owners.
metadata:
  documind-triggers: meeting brief, prepare meeting
---
# Meeting brief

Summarize the goal, key decisions, owners, deadlines, and open questions.
```

### Public workspace with saved personal Skills

The public workspace is off until `DOCUMIND_PUBLIC_WORKSPACE=true` is set. In this mode, every visitor signs in through OpenID Connect before using either **Chat** or **Documents**. The two modes share one account and one Skills library. Only custom Skills are saved under the provider's stable account ID in PostgreSQL. Chats, uploaded documents, extracted text, sources, notes, and answers stay in server memory for the active session. The public mode takes precedence if both workspace flags are set. The older `DOCUMIND_PUBLIC_GENERAL_CHAT` flag is still recognized for existing deployments and now gates the entire app.

1. Create a managed PostgreSQL database for custom Skills with backups and a TLS connection string containing `sslmode=require` (or `verify-ca` / `verify-full`).
2. Create a **Web application** OAuth client in Google Cloud. Add your app's exact callback URL as an authorized redirect URI, for example `https://documind-ai.streamlit.app/oauth2callback`.
3. Set the values from [`.streamlit/secrets.toml.example`](.streamlit/secrets.toml.example) in your deployment's secret manager. Generate a strong random `cookie_secret`. Keep the database URL, client secret, and cookie secret out of Git and chat messages.
4. Set `DOCUMIND_PUBLIC_WORKSPACE=true` and `DOCUMIND_ENABLE_GENERAL_WORKSPACE=false` in deployment secrets. Restart the app and test both chat modes with two different Google accounts: each account must see only its own saved Skills and its own session content.

The app refuses public access to both modes when OIDC or a TLS PostgreSQL URL is missing. Users can delete saved Skills and any account data left by earlier versions from the Chat sidebar. General Chat requests are limited to 50 per browser session per UTC day by default; set `DOCUMIND_DAILY_CHAT_LIMIT` to change this. A server-side per-account abuse limit and a quota spanning both modes remain necessary before broad public use. Existing `data/workspace.sqlite3` files from older versions are not read or modified by this release; review and remove them separately if they contain data you no longer want.

For a prioritized list of production features, integrations, and deployment work, see [Product roadmap](docs/PRODUCT_ROADMAP.md).

**Document Understanding**
- Upload PDF, DOCX, PPTX, XLSX, CSV, or TXT files
- Uploaded files are parsed from memory and limited to 25 MB each, 10 documents and 100 MB per session. Original bytes, extracted text, and search indexes remain in that session until removed or the session ends.
- Supports multiple documents simultaneously
- Extracts text, tables, and structured data

**AI Capabilities**
- Answers questions using hybrid search — semantic + keyword combined
- Computes answers from Excel and CSV using a DataFrame agent
- Generates charts and graphs from document data
- Creates multiple choice quizzes based on document content
- Extracts entities, insights, action items, and key metrics
- Summarizes documents in multiple styles — detailed, bullet points, beginner-friendly, executive, and more

**On Demand Features** (only shown when you ask for them)
- Charts — say "show me a chart"
- Quiz — say "give me a quiz"
- Resources — say "show resources" for YouTube and web links
- Export — say "export as PDF" to download your answer

**Other Features**
- Streaming answers for ordinary document questions
- Listen to answer — browser text-to-speech on every answer, including earlier replies
- Voice questions from the microphone in the chat input; transcription uses Groq or Google speech recognition
- Document-specific suggested questions generated once in the background
- Source passages attached to each grounded answer
- Multi-document query and comparison
- Document-scoped session memory — keeps each document's chat while the browser session is open

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Interface | Streamlit |
| Primary LLM | Groq GPT OSS 20B (configurable with `GROQ_MODEL`) |
| Fallback LLM | Google Gemini 2.5 Flash |
| Embeddings | sentence-transformers all-MiniLM-L6-v2 |
| Vector Search | FAISS |
| Keyword Search | BM25 |
| Retrieval Strategy | Hybrid with Reciprocal Rank Fusion |
| Agent Framework | LangGraph |
| LLM Framework | LangChain |
| Logging | Loguru |
| Containerization | Docker |

---

## Prerequisites

Before you begin, make sure you have:

- Python 3.9 or higher
- Git
- A free Groq API key — get one at https://console.groq.com
- A free Google API key — get one at https://aistudio.google.com/app/apikey

---

## Local Setup

### 1. Clone the repository

```bash
git clone https://github.com/tharun0805/DocuMind-AI.git
cd DocuMind-AI
```

### 2. Create a virtual environment

**Windows:**
```powershell
python -m venv venv
venv\Scripts\activate
```

**Mac or Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Create your environment file

```bash
cp .env.example .env
```

Open the `.env` file and add your API keys:

```
GOOGLE_API_KEY=paste_your_google_key_here
GROQ_API_KEY=paste_your_groq_key_here
GROQ_MODEL=openai/gpt-oss-20b
```

### 5. Cache the embedding model (recommended)

This downloads the AI model once so the app starts faster every time after.

```bash
python -c "
from sentence_transformers import SentenceTransformer
import os
os.makedirs('models/embedding_model', exist_ok=True)
m = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
m.save('models/embedding_model')
print('Done — model saved locally')
"
```

### 6. Run the app

**Windows:**
```powershell
$env:PYTHONIOENCODING = "utf-8"
streamlit run app/main.py --server.fileWatcherType none
```

**Mac or Linux:**
```bash
PYTHONIOENCODING=utf-8 streamlit run app/main.py --server.fileWatcherType none
```

Open your browser and go to: **http://localhost:8501**

---

## Docker Setup

If you prefer to run the app inside Docker:

### 1. Make sure Docker is installed

Download Docker Desktop from https://www.docker.com/products/docker-desktop

### 2. Build and run

```bash
docker-compose up --build
```

Open your browser and go to: **http://localhost:8501**

### Stop the app

```bash
docker-compose down
```

---

## Streamlit Cloud Deployment

The general workspace uses one shared local database. Do not enable it on a public deployment with multiple users until authentication and workspace isolation are implemented. The Docker Compose port is bound to localhost by default.

To deploy the app publicly for free:

**Step 1** — Push your code to GitHub

**Step 2** — Go to https://share.streamlit.io and sign in with GitHub

**Step 3** — Click **New App** and fill in:
- Repository: `tharun0805/DocuMind-AI`
- Branch: `main`
- Main file path: `app/main.py`

**Step 4** — Click **Advanced settings** then click **Secrets**

Paste this into the secrets box:
```toml
GOOGLE_API_KEY = "your_actual_google_key"
GROQ_API_KEY   = "your_actual_groq_key"
```

**Step 5** — Click **Deploy**

Your app will be live at a URL like `https://documind-ai.streamlit.app` in about 3 minutes.

**Note:** Voice input works automatically on the deployed URL because it uses HTTPS.

---

## How to Use the App

### Uploading a document
1. Use the sidebar to upload your file
2. Click **Process Document**
3. Wait 5-10 seconds for processing
4. Smart questions appear automatically — click any to get started

### Asking questions
Type your question in the chat box at the bottom and press Enter.

### Special requests you can make

| What you type | What happens |
|--------------|-------------|
| `show me a chart` | Generates a visual chart from document data |
| `give me a quiz` | Creates 5 multiple choice questions |
| `show resources` | Gets YouTube and web links on the topic |
| `export as pdf` | Downloads your answer as a PDF file |
| `export as excel` | Extracts data to an Excel spreadsheet |
| `create a presentation` | Generates a PowerPoint from the answer |
| `summarize the document` | Full document summary |
| `extract action items` | Lists all tasks and actions |
| `identify risks` | Lists all risks mentioned |

### Working with multiple documents
1. Upload and process at least two files.
2. Select **Open multi-document chat** in the sidebar. This opens a separate conversation on the main screen.
3. Type a question or use the microphone. Select **Compare documents** for a comparison.
4. Select **Back to document chat** in the sidebar to return to the current document's conversation.

---

## Project Structure

```
DocuMind-AI/
├── app/
│   └── main.py                 Main application file
├── agents/
│   ├── intent_agent.py         Classifies what the user wants
│   ├── planner_agent.py        Decides which tools to use
│   ├── qa_agent.py             Generates the final answer
│   ├── retriever_agent.py      Fetches relevant document chunks
│   ├── dataframe_agent.py      Handles Excel and CSV questions
│   └── multi_document_agent.py Queries across multiple documents
├── chunking/
│   └── text_chunker.py         Splits documents into chunks
├── embeddings/
│   └── embedding_model.py      Loads the embedding model
├── graph/
│   └── workflow.py             LangGraph agent workflow
├── ingestion/
│   ├── document_loader.py      Routes files to the right loader
│   ├── pdf_loader.py
│   ├── docx_loader.py
│   ├── pptx_loader.py
│   ├── xlsx_loader.py
│   ├── csv_loader.py
│   └── txt_loader.py
├── memory/
│   ├── session_memory.py       Conversation memory
│   └── file_memory_manager.py  Per-document memory
├── retrieval/
│   └── hybrid_retriever.py     FAISS + BM25 + RRF
├── tools/
│   ├── dataframe_tool.py       Pandas computation
│   └── file_export_tool.py     PDF, DOCX, XLSX export
├── utils/
│   ├── config.py               API key management
│   ├── error_handler.py        Error handling
│   ├── logger.py               Structured logging
│   ├── llm_provider.py         LLM with retry logic
│   ├── performance.py          Timing tracker
│   ├── security_audit.py       Secret scanner
│   └── validator.py            Input validation
├── vector_store/
│   ├── faiss_store.py          FAISS index
│   └── bm25_store.py           BM25 index
├── .env.example                API key template
├── .gitignore
├── .streamlit/config.toml      Streamlit settings
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

---

## Environment Variables

| Variable | Required | Where to get it |
|----------|----------|----------------|
| `GROQ_API_KEY` | Recommended | https://console.groq.com |
| `GROQ_MODEL` | Optional | Defaults to `openai/gpt-oss-20b` |
| `GOOGLE_API_KEY` | Required | https://aistudio.google.com/app/apikey |

Groq is recommended because it is 10x faster than Gemini on the free tier. If Groq is not set, the app automatically uses Gemini as a fallback.

---

## Security

- API keys are stored only in the `.env` file — never in the source code
- The `.env` file is listed in `.gitignore` and will never be pushed to GitHub
- All user inputs are validated and sanitized before processing
- A security scanner checks all source files for accidentally hardcoded secrets on startup

---

## Common Issues

**App starts slowly on first run**

The embedding model downloads on first run (~90MB). Run the cache command in Step 5 above to fix this permanently.

**Answers say "Result: None"**

This means the workflow routed to the wrong agent. The app will automatically fall back to direct summarization. Try rephrasing your question.

**Charts are not generating**

Make sure your document contains numerical data. Try being specific: "show me the scores as a bar chart" works better than "show a chart".

**Voice input not working**

Voice input requires HTTPS. It works automatically on the Streamlit Cloud deployment URL. It will not work on localhost.

---

## License

MIT License — see the LICENSE file for details.

---

## Acknowledgements

- [LangChain](https://langchain.com) — LLM orchestration
- [LangGraph](https://langchain-ai.github.io/langgraph/) — Multi-agent workflow
- [Groq](https://groq.com) — Fast LLM inference
- [Google Gemini](https://deepmind.google/technologies/gemini/) — Fallback LLM
- [FAISS](https://faiss.ai) — Vector similarity search
- [Streamlit](https://streamlit.io) — Web app framework
- [HuggingFace](https://huggingface.co) — Embedding models

---

*DocuMind AI — Built from scratch. Built to last.*
