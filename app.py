import time
from contextlib import asynccontextmanager
from typing import Optional
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from tools import (
    init_vector_store,
    get_rag_status,
    query_rag_directly,
    update_store_credentials,
    get_live_shopify_products,
    STORE_CONFIG,
)
from graph import (
    discover_api_keys,
    get_all_keys_health,
    chat_with_store,
    KEY_POOL,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Pre-warm vector index on startup if COHERE_API_KEY & data file are present
    try:
        init_vector_store()
    except Exception as exc:
        print(f"[Startup Warning] Vector store not pre-indexed yet: {exc}")
    yield


app = FastAPI(
    title="Aab-E-Zar Organics — Agentic RAG API",
    description="LangGraph + Qdrant + Shopify Live Catalog API for Aab-E-Zar Organics",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Pydantic Request Schemas ---
class RagCheckRequest(BaseModel):
    query: str = Field(..., example="How should I store Sidr honey if it crystallizes?")
    k: int = Field(default=4, ge=1, le=10)


class StoreConfigRequest(BaseModel):
    store_url: Optional[str] = Field(default="https://aabezarorganics.com")
    api_key: Optional[str] = Field(default="")
    clear_cache: bool = Field(default=True)


class SystemCheckRequest(BaseModel):
    test_query: str = Field(
        default="What is the price of 500g Sidr Honey and is your honey lab tested?",
        description="End-to-end test prompt run through the combined system",
    )
    session_id: str = Field(default="system_healthcheck")


class ChatRequest(BaseModel):
    message: str = Field(..., example="What bundles do you have and how much is 500g Sidr honey?")
    session_id: str = Field(default="visitor_001")


# ==============================================================================
# 1. HEALTH FUNCTION: Checks all API keys (LLM pool, Cohere, Qdrant, Store)
# ==============================================================================
@app.get("/health", tags=["1. Health"])
def health_check():
    KEY_POOL[:] = discover_api_keys()
    keys_info = get_all_keys_health()
    rag_info = get_rag_status()
    overall_ok = keys_info["available_llm_keys"] > 0 and keys_info["cohere_api_key_configured"]

    return {
        "status": "healthy" if overall_ok else "degraded",
        "timestamp": time.time(),
        "api_keys": keys_info,
        "vector_store": rag_info,
        "store_connected": bool(STORE_CONFIG["store_url"]),
    }


# ==============================================================================
# 2. POST FUNCTION FOR CHECKING RAG: Inspects vector retrieval with JSON body
# ==============================================================================
@app.post("/rag/check", tags=["2. RAG Check"])
def check_rag_post(payload: RagCheckRequest):
    try:
        return query_rag_directly(query=payload.query, k=payload.k)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"RAG retrieval failed: {exc}")


# ==============================================================================
# 3. GET FUNCTION FOR RAG ANSWERING: Retrieves RAG context via query parameters
# ==============================================================================
@app.get("/rag/answer", tags=["3. RAG Answer"])
def get_rag_answer(
    query: str = Query(..., description="Question or topic to look up in the knowledge base"),
    k: int = Query(default=4, ge=1, le=10),
):
    try:
        rag_result = query_rag_directly(query=query, k=k)
        combined_context = "\n\n---\n\n".join(c["content"] for c in rag_result["chunks"])
        return {
            "query": query,
            "matches_found": rag_result["matches_found"],
            "rag_answer_context": combined_context,
            "sources": rag_result["chunks"],
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"RAG lookup error: {exc}")


# ==============================================================================
# 4. POST FUNCTION FOR BACKEND STORE API KEY: Configures Shopify URL & API key
# ==============================================================================
@app.post("/store/config", tags=["4. Store Backend Config"])
def set_store_backend_key(payload: StoreConfigRequest):
    updated = update_store_credentials(
        store_url=payload.store_url,
        api_key=payload.api_key,
        clear_cache=payload.clear_cache,
    )
    return {
        "message": "Store backend configuration updated successfully.",
        "config": updated,
    }


# ==============================================================================
# 5. GET FUNCTION FOR BACKEND STORE CONFIG: Verifies store endpoint & catalog
# ==============================================================================
@app.get("/store/config", tags=["5. Store Backend Config"])
def get_store_backend_status():
    key = STORE_CONFIG["storefront_api_key"]
    sample_catalog = get_live_shopify_products.invoke({"product_query": ""})
    return {
        "store_url": STORE_CONFIG["store_url"],
        "api_key_configured": bool(key),
        "masked_api_key": f"{key[:4]}...{key[-4:]}" if len(key) >= 8 else ("***" if key else None),
        "live_catalog_reachable": not sample_catalog.startswith("Live Shopify API error"),
        "catalog_preview": sample_catalog[:500] + ("..." if len(sample_catalog) > 500 else ""),
    }


# ==============================================================================
# 6. GET & POST FUNCTIONS FOR FULL COMBINED SYSTEM CHECK
# ==============================================================================
@app.get("/system/check", tags=["6. Full System Check"])
def full_system_check_get(
    test_query: str = Query(
        default="What is the price of 500g Sidr Honey and is your honey lab tested?"
    ),
):
    return _run_combined_system_check(test_query=test_query, session_id="sys_check_get")


@app.post("/system/check", tags=["6. Full System Check"])
def full_system_check_post(payload: SystemCheckRequest):
    return _run_combined_system_check(test_query=payload.test_query, session_id=payload.session_id)


def _run_combined_system_check(test_query: str, session_id: str):
    start = time.time()
    keys_health = get_all_keys_health()
    rag_check = query_rag_directly(test_query, k=2)
    shopify_preview = get_live_shopify_products.invoke({"product_query": ""})
    agent_output = chat_with_store(user_message=test_query, session_id=session_id)

    return {
        "system_status": "operational",
        "latency_seconds": round(time.time() - start, 2),
        "components": {
            "api_keys": keys_health,
            "qdrant_rag_matches": rag_check["matches_found"],
            "shopify_live_ok": not shopify_preview.startswith("Live Shopify API error"),
        },
        "end_to_end_test": agent_output,
    }


# ==============================================================================
# 7. FINAL FUNCTION THAT RETURNS OUR ANSWER (Agentic RAG Chat Endpoint)
# ==============================================================================
@app.post("/chat", tags=["7. Final Agent Answer"])
def final_answer_post(payload: ChatRequest):
    try:
        return chat_with_store(user_message=payload.message, session_id=payload.session_id)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/chat", tags=["7. Final Agent Answer"])
def final_answer_get(
    message: str = Query(..., description="Customer message for Aab-E-Zar Organics assistant"),
    session_id: str = Query(default="visitor_001"),
):
    try:
        return chat_with_store(user_message=message, session_id=session_id)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# ==============================================================================
# DEMO FRONTEND ROUTE
# ==============================================================================
@app.get("/", include_in_schema=False)
def serve_demo_frontend():
    return FileResponse("index.html")