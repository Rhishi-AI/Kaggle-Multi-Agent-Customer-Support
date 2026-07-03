import os
import sys
from typing import Optional
from mcp.server.fastmcp import FastMCP

# Create the FastMCP server
# FastMCP automatically handles the JSON-RPC communication over standard input/output (stdio)
mcp = FastMCP("SupportKnowledgeBase")

@mcp.tool()
def search_support_documents(query: str) -> str:
    """Searches the company customer support knowledge base vector database (ChromaDB) for troubleshooting guides, manuals, and standard procedures."""
    print(f"[MCP Server Tool Call] Searching for: '{query}'", file=sys.stderr)
    
    q_low = query.lower()
    results = []
    
    # Standalone mock dataset that mirrors the ChromaDB RAG corpus for robust demonstration
    if "password" in q_low or "reset" in q_low:
        results.append(
            "[Source: user_manual.pdf, Page 2]\n"
            "To reset passwords, users should visit the login page and click 'Forgot Password'. "
            "An automated email will be dispatched containing a reset token valid for 24 hours."
        )
    elif "bug" in q_low or "login" in q_low or "refresh" in q_low:
        results.append(
            "[Source: troubleshooting_guide.pdf, Page 4]\n"
            "For session validation failures and continuous login refreshes, clearing browser cookies "
            "and LocalStorage cache resolves 95% of client-side routing conflicts on macOS Chrome and Safari."
        )
    elif "billing" in q_low or "charge" in q_low or "refund" in q_low:
        results.append(
            "[Source: financial_policy.pdf, Page 12]\n"
            "Billing reconciliation processes permit customer service agents to issue automatic refund claims "
            "for duplicate transactions, unauthorized service fees, or billing discrepancies under $100."
        )
    elif "api" in q_low or "500" in q_low or "error" in q_low:
        results.append(
            "[Source: developer_docs.pdf, Page 8]\n"
            "API responses returning HTTP 500 indicate an unhandled internal exception. Developers must "
            "verify that request payloads conform strictly to schemas, include 'Accept: application/json', "
            "and utilize valid authentication headers."
        )
    else:
        results.append(
            "[Source: general_faq.pdf, Page 1]\n"
            "Standard support hours are 9 AM - 5 PM EST. General inquiries are resolved within 24 hours. "
            "Urgent topics are automatically escalated to on-call engineering leads."
        )
        
    return "\n\n---\n\n".join(results)

if __name__ == "__main__":
    # Runs the MCP server on stdio.
    # This server can be registered in Claude Desktop, Cursor, or Antigravity!
    mcp.run()
