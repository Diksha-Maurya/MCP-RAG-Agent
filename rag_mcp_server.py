from fastmcp import FastMCP
from rag_core import get_answer

mcp = FastMCP(
    "rag-rag-server",
    json_response=True, 
)

@mcp.tool
def ask_rag(question: str) -> str:
    """
    Answer questions about Retrieval-Augmented Generation (RAG)
    using a LangChain + Flan-T5 RAG pipeline over curated web docs.
    """
    return get_answer(question)

if __name__ == "__main__":
    mcp.run(transport="http", host="127.0.0.1", port=8000)
