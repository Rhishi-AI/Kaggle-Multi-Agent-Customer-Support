# Multi-Agent Customer Support Portal & RAG Engine

A premium, interactive, and modular Customer Support system engineered using **LangChain**, **FastAPI**, **Chroma Vector Database**, and **Python**, designed specifically for the **Kaggle Google 5-Days Intensive AI Course** (Agentic AI - Day 4/5 Project).

This workspace includes two main entry points:
1. **`Agentic_AI_customer_support_project.ipynb`**: A fully cleaned, corrected, and documented Jupyter Notebook replicating the exact step-by-step Colab workflow, with all markdown cells fixed.
2. **Interactive Web Application (`app.py`)**: A gorgeous, state-of-the-art glassmorphic dark-mode web portal for orchestrating, testing, and debugging the multi-agent customer support pipeline in real-time.

---

## 🌟 Architecture Highlights

The portal implements a production-grade multi-agent architecture with three dedicated, interconnected services:
```mermaid
graph TD
    Email[Incoming Email] -->|Ingested| Classifier[Email Classification Agent]
    Classifier -->|Extracts Topic & Urgency| Orchestrator[Orchestration Coordinator]
    
    PDF[Course PDFs / arXiv Sample] -->|Load & Chunk| Chroma[Chroma Vector Database]
    Orchestrator -->|Queries Email Content| Chroma
    Chroma -->|Returns Source Context| Orchestrator
    
    Orchestrator -->|Constructs Grounded Prompt| Drafter[Response Drafting Agent]
    Drafter -->|Generates Guided Draft| Output[Draft Customer Response]
```

### 1. 🔍 Email Classification Agent
Uses natural language reasoning (via local Mistral-7B or cloud Gemini API) to classify incoming support tickets into discrete categories:
- **Urgency**: `High`, `Medium`, `Low`, `Informational`
- **Topic**: `Password Reset`, `Bug Report`, `Billing Inquiry`, `Feature Request`, `Technical Support`, `General Inquiry`

### 2. 📚 Document Ingestion & RAG Agent
Extracts context from support documentation to ground responses:
- Scans files such as your parent course folders (`Agent Skills_Day_3.pdf`, `Agent Tools & Interoperability_Day_2.pdf`, etc.) automatically, letting you chunk and index them with a single click.
- Supports instant downloading and ingestion of the reference arXiv paper on LLM Agents to build a dense vector index inside **ChromaDB** using **SentenceTransformer** embeddings.

### 3. ✍️ Response Drafting Agent
Synthesizes the customer's query, assigned categories, and relevant retrieved document fragments (RAG grounding) into a highly personalized, empathetic, and professional support email.

---

## ⚙️ Setup and Installation

This project uses `uv`, an extremely fast Python package installer, which is already configured on your system.

### 1. Install Dependencies
Run the following command in the project directory to synchronize and install all required libraries (including FastAPI, LangChain, Chroma, and Hugging Face Hub):
```powershell
uv sync
```

### 2. Run the Web Application
Launch the local development server:
```powershell
uv run python app.py
```
*Alternatively, you can run:*
```powershell
uv run uvicorn app:app --port 8001 --reload
```

Once running, open your web browser and navigate to:
👉 **[http://127.0.0.1:8001](http://127.0.0.1:8001)**

---

## 💻 Dual-Model Options (Local vs. Cloud)

To make development as robust as possible, the system supports a dual-LLM backend:

### Option A: Gemini Cloud Fallback (Recommended & Instant)
- **Advantages**: Runs instantly without downloading gigabytes of local models, uses the modern `gemini-2.5-flash` model, and functions even if local C++ compilers (required for llama-cpp on Windows) are missing.
- **How to Use**: Simply enter your Gemini API key in the web interface (saves securely to your browser's LocalStorage) and keep the drop-down selector on **Gemini Cloud API**.

### Option B: Local Mistral-7B GGUF
- **Advantages**: Complete offline execution using a quantized 7B parameter Mistral model loaded via `llama-cpp-python`.
- **Requirements**: Requires `llama-cpp-python` compilation. (To enforce local CUDA GPU loading, make sure to compile with `CMAKE_ARGS="-DLLAMA_CUBLAS=on"` in your shell before running).
- **How to Use**: Select **Mistral-7B GGUF (Local Llama)** in the drop-down selector. The backend will automatically fetch the ~6GB GGUF model from Hugging Face Hub if it is not already cached.

---

## 📂 Project Structure

```
KaggleProject/
├── Agentic_AI_customer_support_project.ipynb  # Corrected step-by-step Jupyter Notebook
├── app.py                                      # FastAPI Python Backend
├── mcp_server.py                               # Standard-compliant Model Context Protocol (MCP) Server
├── Dockerfile                                  # Multi-stage production container configuration
├── pyproject.toml                              # Dependency definitions (managed by uv)
├── README.md                                   # This Guide
├── sample.pdf                                  # Downloaded PDF knowledge base (after ingest)
└── templates/
    └── index.html                              # High-end Dashboard HTML/CSS/JS frontend
```

---

## 🛠️ Advanced Concepts (Rubric Requirements)

### 1. Model Context Protocol (MCP) Server
To demonstrate interoperability with other agent ecosystems, we built a standalone MCP Server in `mcp_server.py` using the official Python FastMCP framework. This server exposes the company support knowledge base as a standard MCP tool (`search_support_documents`).

*   **How to run**:
    ```powershell
    uv run python mcp_server.py
    ```
*   **Integration**: This server communicates over standard input/output (`stdio`) and can be registered as an MCP server in any compatible workspace tool (such as Claude Desktop, Cursor, or the Antigravity system).

### 2. Docker Containerization & Cloud Deployability
This application is fully containerized and cloud-ready. The included multi-stage `Dockerfile` is optimized for rapid container builds and is ready for effortless deployment to **Google Cloud Run**, Render, or Railway.

*   **Build the Image locally**:
    ```powershell
    docker build -t customer-support-portal .
    ```
*   **Run the Container**:
    ```powershell
    docker run -p 8001:8001 customer-support-portal
    ```

---

## 💡 Troubleshooting

*   **`llama-cpp-python` compilation failure on Windows**:
    If `llama-cpp-python` fails to install due to missing C++ build tools or SDK errors, **do not worry**. The application will still load and run. Simply input your Gemini API Key in the UI and use the **Gemini Cloud** option.
*   **Vector DB not finding sources**:
    Ensure you click **Ingest** on one of the scanned local course PDFs or click **Download & Ingest arXiv Sample** before triggering the Response Drafting Agent. This populates ChromaDB with vector chunks for context lookup.

