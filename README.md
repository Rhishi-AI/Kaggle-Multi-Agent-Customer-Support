# SupportGuard: Multi-Agent Customer Support Engine with Critic Self-Correction & RAG

Customer support teams spend significant time manually categorizing tickets and searching through documentation. While language models can automate parts of this workflow, standard ungrounded LLM responses can hallucinate incorrect refund policies, invalid technical steps, or broken URLs.

**SupportGuard** is a modular multi-agent support system that automates ticket triage, retrieves verified internal documentation via ChromaDB, drafts contextual replies, and runs an automated Critic agent to check drafts against source documents before human dispatch.

---

## Architecture

The system coordinates four specialized components alongside human oversight:

```mermaid
graph TD
    Email[Incoming Customer Email] -->|Ingested| Classifier[1. Email Triage Agent]
    Classifier -->|Urgency & Topic Metadata| Orchestrator[Orchestration Coordinator]
    
    PDF[Internal Support Docs / PDFs] -->|Chunk & Embed| Chroma[Chroma Vector Database]
    Orchestrator -->|Similarity Search Query| Chroma
    Chroma -->|Grounding Context Chunks| Orchestrator
    
    Orchestrator -->|Construct Grounded Prompt| Drafter[2. Response Drafting Agent]
    Drafter -->|Initial Draft| Critic[3. Critic & Compliance Auditor Agent]
    
    Critic -->|Audit Failed: Hallucination/Tone| Revise[Automated Self-Correction Rewrite]
    Revise -->|Revised Compliant Draft| HITL[4. Human-In-The-Loop Admin Review]
    Critic -->|Audit Passed: Grounded| HITL
    
    HITL -->|Admin Review & Approval| Dispatch[Dispatched Response to Customer]
```

### Component Breakdown
1. **Email Triage Agent**: Uses Gemini 2.5 Flash with structured Pydantic schema (`EmailTriage`) to classify tickets into discrete topics (`Password Reset`, `Bug Report`, `Billing Inquiry`, `Feature Request`, `Technical Support`, `General Inquiry`) and urgency tiers (`High`, `Medium`, `Low`, `Informational`).
2. **Document Ingestion & RAG (ChromaDB)**: Chunks internal support documentation (PDFs, manuals, API specifications) via LangChain's `RecursiveCharacterTextSplitter` and embeds them using `SentenceTransformer` (`all-MiniLM-L6-v2`) into a local Chroma vector database.
3. **Response Drafting Agent**: Invokes dynamic database search tools (`search_knowledge_base`) via native function calling to retrieve troubleshooting guidance, formulating an initial grounded response draft.
4. **Critic & Compliance Auditor Agent**: Evaluates the initial draft against raw ChromaDB context snippets using structured JSON output (`EmailReview`). If the draft claims unsupported policies, false refund amounts, or unverified steps, it rejects the draft and automatically generates a self-corrected revision before showing it to the support administrator.
5. **Human-In-The-Loop (HITL) Interface**: An interactive web interface where human support agents can review the original query, inspect retrieved RAG chunks, view the Critic agent's audit feedback, edit the draft if needed, and dispatch the response.

---

## Model Options & Runtime Configuration

The application supports two execution modes configured in [app.py](app.py):

*   **Gemini 2.5 Flash Cloud (Default)**: Leverages Google GenAI SDK for structured outputs and native tool/function calling. Requires a `GEMINI_API_KEY`.
*   **Offline Mock Mode (Fallback)**: A deterministic, rule-based fallback used when no API key is supplied. This ensures the web dashboard and UI execution traces remain demonstrable offline without crashing.

*(Note on local models: Quantized local model loading via `llama-cpp-python` was tested during initial prototyping, but was replaced with the Gemini Cloud API to remove C++ compilation and CUDA dependencies on Windows).*

---

## Evaluation & Reproducibility

SupportGuard includes a standalone evaluation suite located in [`eval/`](eval/) to benchmark classification accuracy and measure pipeline latency.

### Benchmark Dataset
*   **File**: [`eval/scenarios.json`](eval/scenarios.json)
*   **Contents**: 20 curated customer support tickets covering edge cases across billing disputes, system crashes, password resets, API errors, and feature requests, with ground-truth topic and urgency labels.

### Running the Evaluation
To run the evaluation benchmark and generate performance metrics:

```powershell
uv run python eval/run_eval.py
```

The script evaluates each scenario, records prediction matches, measures execution latency, and exports raw results to [`eval/results.csv`](eval/results.csv).

### How Hallucination Prevention is Evaluated
Measuring hallucination in support drafts requires comparing generated statements against the retrieved knowledge base chunks:
1.  **Factual Consistency Check**: The Critic agent compares draft statements against source documents retrieved from ChromaDB. If an instruction or policy (e.g., refund amounts) is not present in the source text, the Critic marks `approved = False`.
2.  **Self-Correction Verification**: When `approved = False`, the Critic generates a revised version that strips out unsupported assertions.
3.  **Human Audit**: While automated critic passes reduce ungrounded statements, high-risk emails (such as billing refunds) still pass through the Human-in-the-Loop review pane before final delivery.

---

## Advanced Features

### 1. Model Context Protocol (MCP) Server
To demonstrate interoperability with other agent systems, [`mcp_server.py`](mcp_server.py) implements a standalone FastMCP server exposing the knowledge base tool (`search_support_documents`) over standard I/O (`stdio`). This allows external tools (such as Claude Desktop, Cursor, or CLI agents) to query the support database.
```powershell
uv run python mcp_server.py
```

### 2. Multi-Agent Visual Trace UI
The web dashboard includes an execution trace overlay that displays active states across each pipeline phase:
`Triage (1) -> Knowledge Retrieval (2) -> Drafting (3) -> Critic Audit (4)`.

### 3. Containerization (Docker)
A multi-stage [`Dockerfile`](Dockerfile) is provided for deploying the FastAPI application to Google Cloud Run, Render, or Docker Desktop:
```powershell
docker build -t supportguard .
docker run -p 8001:8001 supportguard
```

---

## Setup & Quickstart

### Prerequisites
*   Python 3.11+
*   [`uv`](https://docs.astral.sh/uv/) (recommended) or `pip`

### 1. Install Dependencies
```powershell
uv sync
```

### 2. Configure Environment (Optional)
Set your Gemini API key in your terminal session, or enter it directly in the web dashboard UI:
```powershell
$env:GEMINI_API_KEY="your-api-key-here"
```
*(When entered in the browser UI, the API key is stored in your browser's local storage for demo use only).*

### 3. Start the Server
```powershell
uv run python app.py
```
*Or with uvicorn:*
```powershell
uv run uvicorn app:app --port 8001 --reload
```

Open your browser at:  
**http://127.0.0.1:8001**

---

## Project Structure

```text
KaggleProject/
├── eval/
│   ├── scenarios.json                         # 20 curated test scenarios with ground-truth labels
│   ├── run_eval.py                            # Standalone benchmark evaluation script
│   └── results.csv                            # Raw evaluation outputs and latency records
├── assets/
│   └── architecture_diagram.png               # High-resolution architecture visual
├── templates/
│   └── index.html                             # Web dashboard with live agent trace UI
├── app.py                                     # Core FastAPI backend & multi-agent pipeline
├── mcp_server.py                              # FastMCP Model Context Protocol server
├── main.py                                    # Application entrypoint
├── Dockerfile                                 # Container build configuration
├── pyproject.toml                             # Project dependencies and packaging
├── README.md                                  # System documentation and evaluation guide
└── LICENSE                                    # Project license
```

---

## Limitations

*   **Sample Data**: The default knowledge base utilizes sample PDFs and documentation for demonstration. Production deployment requires indexing comprehensive company knowledge bases.
*   **Single-Session State**: The current web dashboard maintains ticket states in memory. Multi-tenant production usage requires persistent database storage (e.g., PostgreSQL).
*   **Human Review Required**: The system is designed as an assistant with human-in-the-loop verification, not as an unsupervised auto-responder.
*   **API Rate Limits**: Cloud reasoning performance and response speed depend on standard Google GenAI API rate limits.

---

## License

This project is licensed under the [MIT License](LICENSE).
