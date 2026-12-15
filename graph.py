import os
import re
import time
from typing import TypedDict, Annotated, List, Dict, Any, Optional
from dotenv import load_dotenv

from langchain.chat_models import init_chat_model
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver

from tools import TOOLS

load_dotenv()

# --- Optional Custom / Local OpenAI-Compatible Endpoints ---
KIRO_BASE_URL = os.getenv("KIRO_BASE_URL", "http://localhost:8000/v1").strip()
KIRO_MODEL = os.getenv("KIRO_MODEL", "claude-sonnet-4-5").strip()

SENSENOVA_BASE_URL = os.getenv("SENSENOVA_BASE_URL", "https://token.sensenova.cn/v1").strip()
SENSENOVA_MODEL = os.getenv("SENSENOVA_MODEL", "sensenova-u1.5-lite").strip()

# Verified Active Free-Tier Models per Official Documentation (December 2026):
# - Groq Docs (console.groq.com/docs/deprecations & /models):
#   `llama-3.3-70b-versatile` & `llama-3.1-8b-instant` were deprecated for Free/Developer tiers on Aug 16, 2026.
#   Official active replacements with native Tool Use: `openai/gpt-oss-120b`, `openai/gpt-oss-20b`, and `qwen/qwen3.8-27b`.
# - Google AI Studio Docs: `gemini-4-hydrogen` & `gemini-3.5-flash-lite` (active Free tier).
# - OpenRouter Docs: `openrouter/free` (routes exclusively to active `:free` models supporting tool calling).
PROVIDER_CONFIGS = [
    ("GROQ_API_KEY", "groq", "openai/gpt-oss-120b", None),
    ("GROQ_API_KEY", "groq", "openai/gpt-oss-20b", None),
    ("GROQ_API_KEY", "groq", "qwen/qwen3.8-27b", None),
    ("GOOGLE_API_KEY", "google_genai", "gemini-4-hydrogen", None),
    ("GOOGLE_API_KEY", "google_genai", "gemini-3.5-flash-lite", None),
    ("OPENROUTER_API_KEY", "openai", "openrouter/free", "https://openrouter.ai/api/v1"),
    # Optional custom endpoints (only activated if you explicitly set their API keys in .env):
    ("SENSENOVA_API_KEY", "openai", SENSENOVA_MODEL, SENSENOVA_BASE_URL),
    ("KIRO_API_KEY", "openai", KIRO_MODEL, KIRO_BASE_URL),
]

MAX_OUTPUT_TOKENS = 1200
KEY_COOLDOWN_SECONDS = 60


def discover_api_keys() -> List[Dict[str, Any]]:
    """Dynamically scans environment variables for any number of free-tier LLM keys per provider."""
    key_pool = []
    for prefix, provider, model_name, base_url in PROVIDER_CONFIGS:
        pattern = re.compile(rf"^{re.escape(prefix)}(?:_(\d+))?$")
        matched_vars = []
        for env_name, env_val in os.environ.items():
            m = pattern.match(env_name)
            if m and env_val and env_val.strip() and not env_val.strip().startswith("your_"):
                idx = int(m.group(1)) if m.group(1) else 0
                matched_vars.append((idx, env_name, env_val.strip()))

        matched_vars.sort(key=lambda item: item[0])
        for _, env_name, api_key in matched_vars:
            key_pool.append({
                "env_name": env_name,
                "provider": provider,
                "model": model_name,
                "base_url": base_url,
                "api_key": api_key,
                "requests_used": 0,
                "cooldown_until": 0.0,
            })
    return key_pool


KEY_POOL = discover_api_keys()


def get_all_keys_health() -> Dict[str, Any]:
    """Returns health and usage diagnostics for all active free-tier LLM, Embedding, and Vector DB keys."""
    now = time.time()
    cohere_key = os.getenv("COHERE_API_KEY", "").strip()
    qdrant_url = os.getenv("QDRANT_URL", "").strip()
    qdrant_key = os.getenv("QDRANT_API_KEY", "").strip()

    llm_keys_summary = [
        {
            "env_name": k["env_name"],
            "provider": k["provider"],
            "model": k["model"],
            "base_url": k["base_url"],
            "active": now >= k["cooldown_until"],
            "cooldown_remaining_sec": max(0, int(k["cooldown_until"] - now)),
            "requests_used": k["requests_used"],
        }
        for k in KEY_POOL
    ]

    return {
        "total_llm_slots": len(KEY_POOL),
        "available_llm_slots": sum(1 for k in llm_keys_summary if k["active"]),
        "llm_keys": llm_keys_summary,
        "cohere_api_key_configured": bool(cohere_key and not cohere_key.startswith("your_")),
        "qdrant_mode": "cloud" if (qdrant_url and not qdrant_url.startswith("os.getenv")) else "in-memory",
        "qdrant_api_key_configured": bool(qdrant_key and not qdrant_key.startswith("os.getenv")),
    }


def invoke_with_key_rotation(messages: List[BaseMessage], tools: List[Any]) -> AIMessage:
    """Invokes LangChain init_chat_model across verified free-tier models with automatic failover."""
    if not KEY_POOL:
        raise RuntimeError("No free-tier LLM API keys found in .env! Add at least 1 key and restart.")

    now = time.time()
    errors = []

    for entry in KEY_POOL:
        if now < entry["cooldown_until"]:
            continue

        try:
            init_kwargs: Dict[str, Any] = {
                "model": entry["model"],
                "model_provider": entry["provider"],
                "api_key": entry["api_key"],
                "temperature": 0.2,
                "max_tokens": MAX_OUTPUT_TOKENS,
            }
            if entry["base_url"]:
                init_kwargs["base_url"] = entry["base_url"]

            llm = init_chat_model(**init_kwargs)
            llm_with_tools = llm.bind_tools(tools)
            response = llm_with_tools.invoke(messages)

            entry["requests_used"] += 1
            return response

        except Exception as exc:
            errors.append(f"{entry['env_name']} ({entry['model']}): {str(exc)[:120]}")
            entry["cooldown_until"] = time.time() + KEY_COOLDOWN_SECONDS

    raise RuntimeError("All configured free-tier API keys/models failed or are cooling down:\n" + "\n".join(errors))


# --- Visitor Session Rate Limiter ---
MAX_QUESTIONS_PER_WINDOW = 10
WINDOW_SECONDS = 15 * 60
_SESSION_LIMITS: Dict[str, Dict[str, Any]] = {}


def check_user_rate_limit(session_id: str) -> Optional[str]:
    now = time.time()
    rec = _SESSION_LIMITS.get(session_id)
    if not rec or now >= rec["reset_at"]:
        _SESSION_LIMITS[session_id] = {"count": 1, "reset_at": now + WINDOW_SECONDS}
        return None

    if rec["count"] >= MAX_QUESTIONS_PER_WINDOW:
        mins_left = max(1, int((rec["reset_at"] - now) // 60) + 1)
        return (
            f"You have reached the 10-question quick-chat limit. Please chat again in ~{mins_left} minute(s), "
            f"or message Aab-E-Zar Organics directly on WhatsApp (+92 339 0454509) to place your order now!"
        )

    rec["count"] += 1
    return None


# --- LangGraph Agent Definition ---
SYSTEM_PROMPT = """You are the official AI customer assistant for AAB-E-ZAR Organics (https://aabezarorganics.com), a Pakistani organic honey brand based in Lahore.

INSTRUCTIONS:
1. Always call `get_live_shopify_products` when the customer asks about current prices (PKR), discounts, pack sizes, bundles, or stock availability.
2. Always call `search_store_knowledge` when the customer asks about honey purity, lab testing, ingredients, storage/crystallization, brand story, or contact details.
3. Trust the product TITLE over raw storefront descriptions if there is any mismatch between Nutty Sidr Honey and Nutty Shaftal Honey.
4. Verified Contact Info: WhatsApp/Phone: +92 339 0454509 | Email: aabezarorganics@gmail.com | Instagram: https://www.instagram.com/aabezarorganics/ | Hours: Mon-Sun 9:00 AM - 9:00 PM PKT. Never share Facebook or TikTok links (they are placeholders).
5. Keep responses concise, friendly, and under 1,000 characters whenever possible. Include direct product links or the WhatsApp order number (+92 339 0454509).
"""


class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]


def agent_node(state: AgentState) -> Dict[str, Any]:
    msgs = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
    ai_reply = invoke_with_key_rotation(msgs, TOOLS)
    return {"messages": [ai_reply]}


tool_node = ToolNode(TOOLS)

builder = StateGraph(AgentState)
builder.add_node("agent", agent_node)
builder.add_node("tools", tool_node)

builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", tools_condition)
builder.add_edge("tools", "agent")

memory = MemorySaver()
graph = builder.compile(checkpointer=memory)


def chat_with_store(user_message: str, session_id: str = "visitor_001") -> Dict[str, Any]:
    """Runs a user message through the rate limiter and compiled LangGraph agent."""
    limit_msg = check_user_rate_limit(session_id)
    if limit_msg:
        return {"answer": limit_msg, "session_id": session_id, "rate_limited": True, "tools_used": []}

    config = {"configurable": {"thread_id": session_id}}
    result = graph.invoke(
        {"messages": [HumanMessage(content=user_message)]},
        config=config,
    )

    tools_used = []
    for msg in reversed(result["messages"]):
        if isinstance(msg, HumanMessage):
            break
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            tools_used.extend([tc["name"] for tc in msg.tool_calls])

    return {
        "answer": result["messages"][-1].content,
        "session_id": session_id,
        "rate_limited": False,
        "tools_used": list(dict.fromkeys(tools_used)),
    }