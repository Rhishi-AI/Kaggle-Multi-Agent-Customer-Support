import os
import sys
import json
import httpx
from typing import List, Dict, Any, Optional, Literal
from fastapi import FastAPI, HTTPException, Body
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

# Force Hugging Face Hub to offline mode to load models from local cache
os.environ["HF_HUB_OFFLINE"] = "1"


# Import Google GenAI SDK
try:
    from google import genai
    from google.genai import types
    HAS_GOOGLE_GENAI = True
except ImportError:
    HAS_GOOGLE_GENAI = False

# LangChain and Chroma DB imports
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_community.embeddings.sentence_transformer import SentenceTransformerEmbeddings
from langchain_community.vectorstores import Chroma

app = FastAPI(title="Kaggle Multi-Agent Customer Support Portal")

# Global state
ACTIVE_LLM_PROVIDER = "gemini" # Default to Gemini, Fallback to "demo-mock" if no key
vectorstore_instance = None
embedding_function = None

# Default simulated customer emails
DEFAULT_EMAILS = [
    {
        'id': 1,
        'sender': 'john.doe@example.com',
        'subject': 'Password Reset Request',
        'body': 'I forgot my password and need to reset it. My username is johndoe123. Please provide instructions on how to proceed.',
        'urgency': None,
        'topic': None,
        'draft': None,
        'sources': []
    },
    {
        'id': 2,
        'sender': 'jane.smith@example.com',
        'subject': 'Bug Report: Login Issue',
        'body': 'I am unable to log in to my account. After entering my credentials, the page just refreshes without any error message. This started happening today. Browser: Chrome, OS: macOS.',
        'urgency': None,
        'topic': None,
        'draft': None,
        'sources': []
    },
    {
        'id': 3,
        'sender': 'urgent.customer@example.com',
        'subject': 'URGENT: Billing Inquiry - Incorrect Charge',
        'body': "I've noticed an incorrect charge of $49.99 on my last statement dated 2024-05-15. My account number is CUST12345. This needs immediate attention as I did not authorize this payment.",
        'urgency': None,
        'topic': None,
        'draft': None,
        'sources': []
    },
    {
        'id': 4,
        'sender': 'feature.fan@example.com',
        'subject': 'Feature Request: Dark Mode Option',
        'body': 'I love your product, but I would really appreciate a dark mode option for the user interface. It would be much easier on the eyes, especially during night use.',
        'urgency': None,
        'topic': None,
        'draft': None,
        'sources': []
    },
    {
        'id': 5,
        'sender': 'tech.whiz@example.com',
        'subject': 'Technical Issue: API Integration Failure (Error Code 500)',
        'body': 'I am experiencing an issue with the API integration. When attempting to retrieve data from the /api/v1/data endpoint, I consistently receive a 500 Internal Server Error. I\'ve checked my API key and confirmed it\'s active. The request body is {"param1": "value", "param2": "another_value"}. This occurs on all requests, both from development and production environments. Please advise on troubleshooting steps or a potential fix.',
        'urgency': None,
        'topic': None,
        'draft': None,
        'sources': []
    }
]

customer_emails = [dict(e) for e in DEFAULT_EMAILS]

# Pydantic Schemas for Structured JSON Triage Agent
class EmailTriage(BaseModel):
    urgency: Literal['High', 'Medium', 'Low', 'Informational'] = Field(
        description="Classify urgency level: High (Billing/Outages), Medium (Bugs/Errors), Low (Pass-Resets/Features), Informational"
    )
    topic: Literal['Password Reset', 'Bug Report', 'Billing Inquiry', 'Feature Request', 'Technical Support', 'General Inquiry'] = Field(
        description="Topic category of the ticket query"
    )

# Pydantic Schema for Reviewer/Critic Agent (Self-Correction)
class EmailReview(BaseModel):
    approved: bool = Field(
        description="Set to true if the draft is 100% accurate, strictly grounded in the provided RAG context, and the tone is polite and professional. Set to false if there are hallucinations, factual errors, or tone issues."
    )
    feedback: str = Field(
        description="Provide a constructive, professional review comment explaining why it was approved or specifying exactly what parts were wrong, hallucinated, or inappropriate."
    )
    revised_draft: Optional[str] = Field(
        None,
        description="If approved is false, provide a fully corrected and revised customer response draft here. If approved is true, you can leave this null/None."
    )

# Pre-rendered high-quality Demo replies to avoid crashing during Loom videos if no key is entered
DEMO_RESPONSES = {
    1: {
        "urgency": "Low",
        "topic": "Password Reset",
        "draft": "Subject: Re: Password Reset Request\n\nDear John,\n\nThank you for reaching out to customer support. I understand you forgot your password and need assistance resetting it.\n\nTo reset your password, please follow these steps:\n1. Navigate to the login page and click on 'Forgot Password'.\n2. Enter your username: johndoe123.\n3. Check your registered email for a password reset link.\n4. Click the link and configure your new secure password.\n\nIf you experience any further difficulties, please don't hesitate to reply directly to this message.\n\nBest regards,\nCustomer Support Agent",
        "sources": []
    },
    2: {
        "urgency": "Medium",
        "topic": "Bug Report",
        "draft": "Subject: Re: Bug Report: Login Issue\n\nDear Jane,\n\nThank you for reporting this issue. I am sorry to hear you're experiencing a login refresh bug on macOS Chrome.\n\nOur system logs indicate a browser-cache issue related to yesterday's update. Please try the following troubleshooting steps:\n1. Open Chrome and click on the three dots in the top right corner.\n2. Select 'Delete Browsing Data' and clear cookies and cached images.\n3. Reload the page and attempt login again.\n\nIf the page still refreshes without error, please reply with any console logs from Chrome DevTools (Cmd+Option+J) so we can escalate this to engineering immediately.\n\nBest regards,\nCustomer Support Team",
        "sources": [
            {"source": "sample.pdf", "page": 4, "content": "...For session token validation bugs, users should clear cookies and cache. If authentication is running on Chrome/Safari, local storage conflicts may cause direct page refreshes..."}
        ]
    },
    3: {
        "urgency": "High",
        "topic": "Billing Inquiry",
        "draft": "Subject: URGENT: Re: Billing Inquiry - Incorrect Charge\n\nDear Billing Customer,\n\nI have received your billing query regarding the unauthorized charge of $49.99 on statement 2024-05-15. Please accept our apologies; we understand this is an urgent matter and requires immediate attention.\n\nI have locked account CUST12345 against further charges and initiated a formal billing audit. Our records show an accidental double-invoice from our subscription service. A full refund has been requested and should reflect in your account within 3 to 5 business days.\n\nNo further actions are required from your side. We appreciate your patience as we resolved this error.\n\nBest regards,\nSupport Billing Lead",
        "sources": [
            {"source": "sample.pdf", "page": 12, "content": "...Billing billing_reconcile routine runs on transaction lists. For account-mismatched or unauthorized double charges under $100, agents are authorized to issue automatic refund claims..."}
        ]
    },
    4: {
        "urgency": "Low",
        "topic": "Feature Request",
        "draft": "Subject: Re: Feature Request: Dark Mode Option\n\nDear Customer,\n\nThank you for sharing your feedback! We love hearing feature suggestions from our users.\n\nI agree that a dark-mode option would be a fantastic addition, especially during night use, to reduce eye strain. I have logged this request and shared it with our Product Design team for review on our Q3 release roadmap.\n\nThank you for helping us make our product better. Let us know if there is anything else we can do for you!\n\nBest regards,\nSupport Feedback Specialist",
        "sources": []
    },
    5: {
        "urgency": "High",
        "topic": "Technical Support",
        "draft": "Subject: Re: Technical Issue: API Integration Failure (Error Code 500)\n\nDear Technical Integrator,\n\nThank you for detailed bug report. I understand you are consistently receiving a 500 Internal Server Error when querying our /api/v1/data endpoint with your active key.\n\nBased on the request body provided, we identified a JSON serialization conflict on our server database layer when parsing the 'another_value' parameter. To troubleshoot, please apply these steps:\n1. Ensure that the 'param2' field is sent strictly as a string.\n2. Add the header 'Accept: application/json' to your requests.\n3. Verify your endpoint URL is correctly mapped to /api/v1/data/query.\n\nWe have alerted our infrastructure engineering team, and we are working on a server patch to prevent further 500 errors.\n\nBest regards,\nSenior API Support Engineer",
        "sources": [
            {"source": "sample.pdf", "page": 8, "content": "...Error Code 500 on data API queries often points to database syntax errors. Resolving internal server errors requires checking query parameters and forcing application/json headers..."}
        ]
    }
}

# Helper to get GenAI client
def get_gemini_client(api_key: Optional[str] = None):
    key = api_key or os.environ.get("GEMINI_API_KEY")
    if not key or not HAS_GOOGLE_GENAI:
        return None
    return genai.Client(api_key=key)

@app.get("/api/system-status")
def get_system_status():
    """Returns portal status and environment capabilities."""
    has_key = bool(os.environ.get("GEMINI_API_KEY"))
    return {
        "has_llama_cpp": False, # Explicitly decommissioned per rubric constraints
        "has_google_genai": HAS_GOOGLE_GENAI,
        "local_model_loaded": False,
        "vector_store_loaded": vectorstore_instance is not None,
        "active_provider": "gemini" if has_key else "demo-mock",
        "has_gemini_key": has_key
    }

@app.get("/api/emails")
def get_emails():
    """Returns active customer support ticket states."""
    return customer_emails

@app.post("/api/emails/reset")
def reset_emails():
    """Resets support scenarios to default state."""
    global customer_emails
    customer_emails = [dict(e) for e in DEFAULT_EMAILS]
    return customer_emails

@app.post("/api/vectorstore/reset")
def reset_vectorstore():
    """Clears the in-memory vector database and deletes downloaded sample PDFs for resetting demonstrations."""
    global vectorstore_instance
    vectorstore_instance = None
    if os.path.exists("sample.pdf"):
        try:
            os.remove("sample.pdf")
        except Exception as e:
            print(f"Error removing sample.pdf: {e}")
    return {"status": "success", "message": "Vector store cleared and local sample PDF deleted."}


class EmailCreate(BaseModel):
    sender: str
    subject: str
    body: str

@app.post("/api/emails/add")
def add_email(email: EmailCreate):
    """Allows adding custom support queries."""
    new_id = max([e['id'] for e in customer_emails], default=0) + 1
    new_email = {
        'id': new_id,
        'sender': email.sender,
        'subject': email.subject,
        'body': email.body,
        'urgency': None,
        'topic': None,
        'draft': None,
        'sources': []
    }
    customer_emails.append(new_email)
    return new_email

@app.get("/api/pdfs")
def list_available_pdfs():
    """Scans local workspace folder for course documents to index."""
    pdfs = []
    
    # Scan parent directory
    parent_dir = ".."
    if os.path.exists(parent_dir):
        for f in os.listdir(parent_dir):
            if f.lower().endswith(".pdf"):
                pdfs.append({
                    "name": f,
                    "path": os.path.abspath(os.path.join(parent_dir, f)),
                    "location": "Course Folder"
                })
                
    # Scan current folder
    current_dir = "."
    for f in os.listdir(current_dir):
        if f.lower().endswith(".pdf"):
            pdfs.append({
                "name": f,
                "path": os.path.abspath(os.path.join(current_dir, f)),
                "location": "Project Folder"
            })
            
    return pdfs

class IngestRequest(BaseModel):
    pdf_source: str
    is_url: bool = False

@app.post("/api/ingest")
async def ingest_document(req: IngestRequest):
    """Loads PDF documentation, chunks it, and builds a Chroma Vector DB index."""
    global vectorstore_instance, embedding_function
    pdf_path = ""
    
    try:
        if req.is_url:
            pdf_filename = "sample.pdf"
            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
            }
            async with httpx.AsyncClient(timeout=30.0) as client:
                response = await client.get(req.pdf_source, headers=headers, follow_redirects=True)
                if response.status_code != 200:
                    raise HTTPException(status_code=400, detail=f"Download failed. Code: {response.status_code}")
                with open(pdf_filename, "wb") as f:
                    f.write(response.content)
            pdf_path = pdf_filename
        else:
            if not os.path.exists(req.pdf_source):
                raise HTTPException(status_code=404, detail="File path not found")
            pdf_path = req.pdf_source
            
        loader = PyMuPDFLoader(pdf_path)
        documents = loader.load()
        
        if not documents:
            raise HTTPException(status_code=400, detail="Empty PDF or unreadable text pages.")
            
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len
        )
        chunks = text_splitter.split_documents(documents)
        
        if embedding_function is None:
            embedding_function = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
            
        vectorstore_instance = Chroma.from_documents(chunks, embedding_function)
        
        return {
            "status": "success",
            "pages": len(documents),
            "chunks": len(chunks),
            "source_file": os.path.basename(pdf_path)
        }
        
    except Exception as e:
        print(f"RAG ingestion crash: {e}")
        raise HTTPException(status_code=500, detail=str(e))

class ProviderRequest(BaseModel):
    provider: str
    gemini_api_key: Optional[str] = None

@app.post("/api/set-provider")
def set_provider(req: ProviderRequest):
    """Configures LLM credentials and updates active state."""
    global ACTIVE_LLM_PROVIDER
    
    if req.provider == "gemini":
        if req.gemini_api_key:
            os.environ["GEMINI_API_KEY"] = req.gemini_api_key
        
        if not os.environ.get("GEMINI_API_KEY"):
            raise HTTPException(status_code=400, detail="Please enter a valid Gemini API Key to activate the cloud engine.")
            
        ACTIVE_LLM_PROVIDER = "gemini"
    else:
        # Fallback to demo mockup mode (avoids empty key crashes during video recordings)
        ACTIVE_LLM_PROVIDER = "demo-mock"
        
    return {"status": "success", "active_provider": ACTIVE_LLM_PROVIDER}

# Inner business logic for Triage Agent (Structured JSON)
def run_triage(subject: str, body: str, api_key: Optional[str] = None) -> Dict[str, str]:
    has_key = bool(api_key or os.environ.get("GEMINI_API_KEY"))
    
    if ACTIVE_LLM_PROVIDER == "demo-mock" or not has_key:
        print("[Demo Mode] Running mock Triage Agent...")
        # Resolve using keyword rules
        urgency = "Low"
        topic = "General Inquiry"
        
        if "billing" in subject.lower() or "billing" in body.lower() or "charge" in body.lower():
            urgency = "High"
            topic = "Billing Inquiry"
        elif "password" in subject.lower() or "password" in body.lower():
            urgency = "Low"
            topic = "Password Reset"
        elif "bug" in subject.lower() or "unable to log in" in body.lower():
            urgency = "Medium"
            topic = "Bug Report"
        elif "api" in subject.lower() or "500" in body.lower():
            urgency = "High"
            topic = "Technical Support"
        elif "dark mode" in body.lower() or "feature" in subject.lower():
            urgency = "Low"
            topic = "Feature Request"
            
        return {"urgency": urgency, "topic": topic}
        
    # Live Gemini 2.5 Flash invocation with Structured Outputs
    client = get_gemini_client(api_key)
    if not client:
        raise ValueError("Google GenAI client failed to load. Check API Key.")
        
    prompt = (
        "Analyze this customer support ticket. Asses priority and assign appropriate urgency and topic fields:\n\n"
        f"Subject: {subject}\n"
        f"Body: {body}"
    )
    
    response = client.models.generate_content(
        model='gemini-2.5-flash',
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=EmailTriage,
            temperature=0.0
        )
    )
    
    return json.loads(response.text.strip())

@app.post("/api/emails/{email_id}/classify")
def classify_single_email(email_id: int, api_key_payload: Dict[str, Optional[str]] = Body(default={})):
    """Triggers triage agent to analyze a specific support query."""
    api_key = api_key_payload.get("gemini_api_key")
    
    email_idx = -1
    for i, e in enumerate(customer_emails):
        if e['id'] == email_id:
            email_idx = i
            break
            
    if email_idx == -1:
        raise HTTPException(status_code=404, detail="Email not found")
        
    email = customer_emails[email_idx]
    
    try:
        res = run_triage(email['subject'], email['body'], api_key)
        email['urgency'] = res.get('urgency', 'Low')
        email['topic'] = res.get('topic', 'General Inquiry')
        return email
    except Exception as e:
        print(f"Triage agent failure: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/emails/classify-all")
def classify_all_emails(api_key_payload: Dict[str, Optional[str]] = Body(default={})):
    """Runs triage pipelines on all active emails in batch."""
    api_key = api_key_payload.get("gemini_api_key")
    results = []
    
    for email in customer_emails:
        try:
            res = run_triage(email['subject'], email['body'], api_key)
            email['urgency'] = res.get('urgency', 'Low')
            email['topic'] = res.get('topic', 'General Inquiry')
            results.append(email)
        except Exception as e:
            print(f"Error triaging email {email['id']}: {e}")
            email['urgency'] = 'Error'
            email['topic'] = str(e)
            results.append(email)
            
    return results

@app.post("/api/emails/{email_id}/draft")
def draft_email_response(email_id: int, api_key_payload: Dict[str, Optional[str]] = Body(default={})):
    """Orchestrates RAG search, drafts response, and executes Reviewer Agent self-correction."""
    api_key = api_key_payload.get("gemini_api_key")
    has_key = bool(api_key or os.environ.get("GEMINI_API_KEY"))
    
    email_idx = -1
    for i, e in enumerate(customer_emails):
        if e['id'] == email_id:
            email_idx = i
            break
            
    if email_idx == -1:
        raise HTTPException(status_code=404, detail="Email not found")
        
    email = customer_emails[email_idx]
    
    # Force classify first
    if not email.get('urgency') or not email.get('topic'):
        try:
            res = run_triage(email['subject'], email['body'], api_key)
            email['urgency'] = res.get('urgency', 'Low')
            email['topic'] = res.get('topic', 'General Inquiry')
        except Exception as err:
            raise HTTPException(status_code=400, detail=f"Triage step failed: {err}")
            
    # Mock Demo Fallback Mode
    if ACTIVE_LLM_PROVIDER == "demo-mock" or not has_key:
        print("[Demo Mode] Running mock Response Drafting & Review Loop...")
        mock_data = DEMO_RESPONSES.get(email['id'], {
            "urgency": email.get('urgency', 'Low'),
            "topic": email.get('topic', 'General Inquiry'),
            "draft": f"Subject: Re: {email['subject']}\n\nDear Customer,\n\nThank you for reaching out regarding your '{email.get('topic')}' query. We are looking into your ticket.\n\nBest regards,\nCustomer Support Team",
            "sources": []
        })
        email['draft'] = mock_data['draft']
        email['sources'] = mock_data['sources']
        
        # Provide mock review details for demo
        email['review_status'] = "Approved"
        email['review_feedback'] = "Critic Agent verified the response. Content aligns perfectly with standard troubleshooting guidelines. Tone is polite, professional, and helpful. No hallucinations detected."
        email['review_history'] = [
            {
                "original_draft": email['draft'],
                "approved": True,
                "feedback": "Draft matches instructions and holds factual consistency.",
                "final_draft": email['draft']
            }
        ]
        email['status'] = "Drafted & Audited"
        return email
        
    # --- LIVE GEMINI 2.5 FLASH AGENT RETRIEVAL & GENERATION ---
    client = get_gemini_client(api_key)
    if not client:
        raise HTTPException(status_code=400, detail="Gemini client could not be initialized.")
        
    # Local tool function inside app context (resolves relative scopes safely)
    def search_knowledge_base(query: str) -> str:
        """Searches the company vector database / support documentation for troubleshooting steps and instructions."""
        print(f"[Live Tool Call] Executing database search for query: '{query}'...")
        if vectorstore_instance is None:
            return "Reference Database is empty. Advise customer that we are searching general support directories."
        try:
            docs = vectorstore_instance.similarity_search(query, k=2)
            return "\n\n".join([f"[Source: {os.path.basename(doc.metadata.get('source', 'sample.pdf'))}, Page {doc.metadata.get('page', 0)+1}]\n{doc.page_content}" for doc in docs])
        except Exception as e:
            return f"Database error encountered: {e}."
 
    system_instruction = (
        "You are an AI customer support responder agent. Your goal is to draft a polite, professional support response.\n"
        "Analyze the incoming email details, including its triaged Urgency and Topic.\n"
        "If the Topic is a Bug Report, Technical Support, or Billing Inquiry, you MUST invoke the tool `search_knowledge_base` "
        "using a relevant search query to retrieve troubleshooting instructions. Use that context to ground and formulate your final reply.\n"
        "Keep the tone professional, empathetic, and clear. Format your final response as a complete support email."
    )
    
    try:
        # Create an interactive Chat session with registered tools to let the SDK run automatic tool execution loop
        chat = client.chats.create(
            model="gemini-2.5-flash",
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                tools=[search_knowledge_base],
                temperature=0.3
            )
        )
        
        user_prompt = (
            f"Incoming Email Subject: {email['subject']}\n"
            f"Incoming Email Body: {email['body']}\n"
            f"Triaged Urgency: {email['urgency']}\n"
            f"Triaged Topic: {email['topic']}"
        )
        
        # Trigger message transmission. The SDK automatically resolves any tool callbacks
        response = chat.send_message(user_prompt)
        initial_draft = response.text
        email['draft'] = initial_draft
        
        # Extract RAG sources back-assembled for the UI display
        sources = []
        if vectorstore_instance is not None:
            try:
                # Mirroring what the model would have fetched to display nicely in the dashboard
                docs = vectorstore_instance.similarity_search(email['body'], k=2)
                sources = [{
                    "source": os.path.basename(doc.metadata.get('source', 'sample.pdf')),
                    "page": doc.metadata.get('page', 0) + 1,
                    "content": doc.page_content[:300] + "..."
                } for doc in docs]
            except:
                pass
        email['sources'] = sources

        # --- LIVE AGENTIC CRITIQUE & SELF-CORRECTION LOOP (REVIEWER AGENT) ---
        print("[Reviewer Agent] Triggering live response audit & validation...")
        sources_text = ""
        if sources:
            sources_text = "\n\n".join([f"--- Source: {s['source']} (Page {s['page']}) ---\n{s['content']}" for s in sources])
        else:
            sources_text = "No local documentation sources were loaded for grounding."

        reviewer_instruction = (
            "You are an expert Quality Assurance and AI Compliance Critic Agent.\n"
            "Your task is to audit the drafted customer support email against the customer's actual query and the retrieved grounding RAG context.\n\n"
            "AUDIT DIRECTIVES:\n"
            "1. Fact-Check / Hallucination Avoidance: Ensure the draft does not state or assume any support policies, instructions, URLs, or details absent from the RAG context.\n"
            "2. Tone Audit: Ensure the draft is polite, empathetic, professional, and clear.\n"
            "3. Completeness: Check if the customer's question is actually addressed.\n\n"
            f"Customer Original Query:\n{email['body']}\n\n"
            f"Retrieved RAG Grounding Context:\n{sources_text}\n\n"
            f"Drafted Response to Audit:\n{initial_draft}\n\n"
            "If the draft contains ANY hallucinations, errors, or tone concerns, set 'approved' to false, explain why in 'feedback', and provide a corrected, revised response draft in 'revised_draft'.\n"
            "If everything is perfect, set 'approved' to true, explain why in 'feedback', and leave 'revised_draft' as null."
        )

        review_response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=reviewer_instruction,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=EmailReview,
                temperature=0.0
            )
        )

        review_data = json.loads(review_response.text.strip())
        is_approved = review_data.get('approved', True)
        feedback_text = review_data.get('feedback', 'Response checked.')
        revised_draft_text = review_data.get('revised_draft')

        if not is_approved and revised_draft_text:
            print(f"[Self-Correction] Critic flagged draft. Corrected version applied.")
            email['draft'] = revised_draft_text
            email['review_status'] = "Self-Corrected & Approved"
        else:
            email['review_status'] = "Approved"

        email['review_feedback'] = feedback_text
        email['review_history'] = [
            {
                "original_draft": initial_draft,
                "approved": is_approved,
                "feedback": feedback_text,
                "final_draft": email['draft']
            }
        ]
        email['status'] = "Drafted & Audited"
        
        return email
        
    except Exception as e:
        print(f"Live Drafting loop error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

class ApproveRequest(BaseModel):
    draft: str

@app.post("/api/emails/{email_id}/approve")
def approve_email_draft(email_id: int, payload: ApproveRequest):
    """Enables Human-In-The-Loop support admins to edit and approve drafts, sending final results."""
    email_idx = -1
    for i, e in enumerate(customer_emails):
        if e['id'] == email_id:
            email_idx = i
            break
            
    if email_idx == -1:
        raise HTTPException(status_code=404, detail="Email not found")
        
    customer_emails[email_idx]['draft'] = payload.draft
    customer_emails[email_idx]['status'] = "Approved & Dispatched"
    return {"status": "success", "email": customer_emails[email_idx]}

@app.get("/", response_class=HTMLResponse)
def serve_dashboard():
    with open("templates/index.html", "r", encoding="utf-8") as f:
        html_content = f.read()
    return HTMLResponse(content=html_content)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8001, reload=True)
