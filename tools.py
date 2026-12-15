import os
import time
import requests
from typing import Dict, Any
from dotenv import load_dotenv

from langchain_core.tools import tool
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_cohere import CohereEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams

load_dotenv()

# --- Store & RAG Configuration ---
DATA_FILE = os.getenv("DATA_FILE", "aabezar_organics_data.txt")
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "RAG1")
STORE_CONFIG: Dict[str, Any] = {
    "store_url": os.getenv("SHOPIFY_STORE_URL", "https://aabezarorganics.com").rstrip("/"),
    "storefront_api_key": os.getenv("SHOPIFY_API_KEY", ""),  # Optional private/storefront token
    "cache_ttl_seconds": 30 * 60,
}

# Local 30-minute TTL Cache for live Shopify catalog
_LIVE_PRODUCT_CACHE: Dict[str, Any] = {"expires_at": 0.0, "data": None}

HANDLE_NOTES = {
    "aab-e-zar-premium-shiftal-honey": "Official URL uses 'shiftal' spelling for Shaftal Honey.",
    "aab-e-zar-premium-nutty-honey": "Official URL for AAB-E-ZAR Premium Nutty Shaftal Honey.",
}

# --- Vector Store Initialization ---
_retriever = None
_rag_status: Dict[str, Any] = {"ready": False, "chunks": 0, "error": None}


def init_vector_store(force_rebuild: bool = False):
    """Loads the cleaned text file, splits it, embeds via Cohere, and indexes into Qdrant."""
    global _retriever, _rag_status
    if _retriever is not None and not force_rebuild:
        return _retriever

    try:
        if not os.path.exists(DATA_FILE):
            raise FileNotFoundError(f"Missing '{DATA_FILE}' in working directory.")

        cohere_key = os.getenv("COHERE_API_KEY", "").strip()
        if not cohere_key or cohere_key.startswith("your_"):
            raise ValueError("COHERE_API_KEY is missing or placeholder in .env.")

        loader = TextLoader(DATA_FILE, encoding="utf-8")
        raw_docs = loader.load()

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=750,
            chunk_overlap=120,
            separators=[
                "\n--------------------------------------------------------------------------------------------------------------\n",
                "\n\n",
                "\n",
                " ",
            ],
        )
        splits = text_splitter.split_documents(raw_docs)

        embeddings = CohereEmbeddings(
            model="embed-english-v3.0",
            cohere_api_key=cohere_key,
        )

        qdrant_url = os.getenv("QDRANT_URL", "").strip()
        qdrant_api_key = os.getenv("QDRANT_API_KEY", "").strip()

        if qdrant_url and not qdrant_url.startswith("os.getenv"):
            qdrant_client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key or None)
        else:
            qdrant_client = QdrantClient(":memory:")

        if force_rebuild and qdrant_client.collection_exists(COLLECTION_NAME):
            qdrant_client.delete_collection(COLLECTION_NAME)

        if not qdrant_client.collection_exists(COLLECTION_NAME):
            qdrant_client.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=VectorParams(size=1024, distance=Distance.COSINE),
            )

        vector_store = QdrantVectorStore(
            client=qdrant_client,
            collection_name=COLLECTION_NAME,
            embedding=embeddings,
        )
        vector_store.add_documents(splits)
        _retriever = vector_store.as_retriever(search_kwargs={"k": 4})
        _rag_status = {"ready": True, "chunks": len(splits), "error": None}
        return _retriever

    except Exception as exc:
        _rag_status = {"ready": False, "chunks": 0, "error": str(exc)}
        raise


def get_rag_status() -> Dict[str, Any]:
    return _rag_status


def update_store_credentials(store_url: str = None, api_key: str = None, clear_cache: bool = True) -> Dict[str, Any]:
    """Updates backend store URL / API key and optionally invalidates the product cache."""
    if store_url:
        STORE_CONFIG["store_url"] = store_url.rstrip("/")
    if api_key is not None:
        STORE_CONFIG["storefront_api_key"] = api_key.strip()
    if clear_cache:
        _LIVE_PRODUCT_CACHE["data"] = None
        _LIVE_PRODUCT_CACHE["expires_at"] = 0.0

    return {
        "store_url": STORE_CONFIG["store_url"],
        "api_key_configured": bool(STORE_CONFIG["storefront_api_key"]),
        "masked_api_key": (
            f"{STORE_CONFIG['storefront_api_key'][:4]}...{STORE_CONFIG['storefront_api_key'][-4:]}"
            if len(STORE_CONFIG["storefront_api_key"]) >= 8
            else ("***" if STORE_CONFIG["storefront_api_key"] else None)
        ),
        "cache_ttl_seconds": STORE_CONFIG["cache_ttl_seconds"],
    }


def query_rag_directly(query: str, k: int = 4) -> Dict[str, Any]:
    """Directly queries Qdrant without invoking the LLM (used by FastAPI RAG check endpoints)."""
    retriever = init_vector_store()
    docs = retriever.invoke(query)[:k]
    return {
        "query": query,
        "matches_found": len(docs),
        "chunks": [
            {"index": i + 1, "content": doc.page_content, "metadata": doc.metadata}
            for i, doc in enumerate(docs)
        ],
    }


# --- Agentic LangChain Tools ---
@tool
def search_store_knowledge(query: str) -> str:
    """
    Search static Aab-E-Zar Organics knowledge base for brand story, honey purity & lab testing,
    storage/crystallization care, nut ingredients, bundle breakdowns, and verified contact info.
    """
    try:
        retriever = init_vector_store()
        docs = retriever.invoke(query)
        if not docs:
            return "No matching information found in the store knowledge base."
        return "\n\n---\n\n".join(doc.page_content for doc in docs)
    except Exception as exc:
        return f"Knowledge base error: {exc}"


@tool
def get_live_shopify_products(product_query: str = "") -> str:
    """
    Fetch live product prices (PKR), compare-at discounts, variants, direct URLs, and real-time
    stock availability from Aab-E-Zar Organics' Shopify endpoint (cached for 30 minutes).
    Always call this when the user asks about current prices, stock status, sizes, or bundle deals.
    """
    now = time.time()
    store_url = STORE_CONFIG["store_url"]

    if _LIVE_PRODUCT_CACHE["data"] is not None and now < _LIVE_PRODUCT_CACHE["expires_at"]:
        products = _LIVE_PRODUCT_CACHE["data"]
        mins_remaining = int((_LIVE_PRODUCT_CACHE["expires_at"] - now) // 60)
        cache_status = f"CACHE HIT ({mins_remaining}m left in 30m TTL)"
    else:
        url = f"{store_url}/products.json"
        headers = {
            "User-Agent": "AabEZarAgenticRAG/1.0",
            "Accept": "application/json",
        }
        if STORE_CONFIG["storefront_api_key"]:
            headers["X-Shopify-Storefront-Access-Token"] = STORE_CONFIG["storefront_api_key"]

        try:
            resp = requests.get(url, headers=headers, timeout=10)
            resp.raise_for_status()
            products = resp.json().get("products", [])
            _LIVE_PRODUCT_CACHE["data"] = products
            _LIVE_PRODUCT_CACHE["expires_at"] = now + STORE_CONFIG["cache_ttl_seconds"]
            cache_status = "CACHE MISS (fetched live & cached for 30m)"
        except Exception as e:
            return f"Live Shopify API error: {e}. Use search_store_knowledge as fallback."

    lines = [f"[Shopify Live Catalog | {cache_status}]"]
    for p in products:
        title = p.get("title", "")
        handle = p.get("handle", "")
        product_url = f"{store_url}/products/{handle}"

        variant_lines = []
        for v in p.get("variants", []):
            v_title = v.get("title", "Default")
            price = v.get("price", "N/A")
            compare_at = v.get("compare_at_price")
            avail = "In Stock" if v.get("available") else "Out of Stock"
            price_text = f"Rs. {price} PKR"
            if compare_at:
                price_text += f" (Compare at: Rs. {compare_at} PKR)"
            variant_lines.append(f"  * {v_title}: {price_text} [{avail}]")

        note = f" | Note: {HANDLE_NOTES[handle]}" if handle in HANDLE_NOTES else ""
        lines.append(f"- {title} ({product_url}){note}\n" + "\n".join(variant_lines))

    return "\n".join(lines)


TOOLS = [search_store_knowledge, get_live_shopify_products]