"""
api.py  —  API & APPLICATION LAYER  (FastAPI)
=============================================
A small REST API around the RAG pipeline, built with FastAPI exactly like the. 
It exposes three endpoints and also serves the simple
web page in web/index.html.

Run it with:

   uv run uvicorn team5Rag.api.api:app --reload

Then open http://localhost:8000  (web UI)
or     http://localhost:8000/docs (auto-generated Swagger documentation).
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

import team5Rag.core.config
#from team5Rag.rag_pipeline import answer_question
#from team5Rag.vector_store import search

app = FastAPI(
    title="EU Regulatory Compliance Assistant",
    description="Ask natural-language questions about EU financial regulations.",
    version="0.1.0",
)

# Allow the browser page to call the API from anywhere
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    """Quick check that the API is up (used by the web UI's button)."""
    return {"status": "ok", "llm_backend": team5Rag.core.config.LLM_BACKEND}


@app.get("/ask")
def ask(question: str, top_k: int | None = None):
    """Main endpoint: ask a question, get a grounded answer + citations."""
    result = answer_question(question, top_k=top_k)
    return result.model_dump()


@app.get("/search")
def search_endpoint(query: str, top_k: int = 4):
    """Retrieval only: return the raw chunks that match a query (no answer)."""
    docs = search(query, top_k=top_k)
    return {
        "query": query,
        "results": [
            {"title": d.metadata.get("title"), "chunk_id": d.metadata.get("chunk_id"),
             "text": d.page_content}
            for d in docs
        ],
    }


@app.get("/")
def home():
    """Serve the simple web UI at the root URL."""
    return FileResponse(team5Rag.core.config.WEB_DIR / "index.html")





"""
Rag_pipeline Code
def answer_question(question: str, top_k: int | None = None) -> Answer:
   # Run the full RAG pipeline for one question and return an Answer.
    # 1. Retrieve the most relevant regulation chunks.
    docs = search(question, top_k=top_k)
    citations = _build_citations(docs)

    # 2. Generate the answer with the configured back-end.
    llm = get_llm()
    if llm is None:
        # Offline mode — no model call.
        text = _offline_answer(question, docs)
    else:
        # LLM mode — a LangChain chain: prompt -> model -> plain text.
        chain = RAG_PROMPT | llm | StrOutputParser()
        text = chain.invoke({"context": _format_context(docs), "question": question})

    return Answer(
        question=question,
        answer=text,
        citations=citations,
        backend=config.LLM_BACKEND,
    )


"""



"""
vectore_store code

def search(query: str, top_k: int | None = None) -> list[Document]:
   # Return the `top_k` chunks most relevant to `query`.
    if top_k is None:
        top_k = config.TOP_K
    store = get_vector_store()
    return store.similarity_search(query, k=top_k)




"""