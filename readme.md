# AAB-E-ZAR Organics — Agentic RAG Storefront & FastAPI Backend

A **$0/month Agentic RAG customer assistant** for **Aab-E-Zar Organics** (`https://aabezarorganics.com`), built with **FastAPI**, **LangGraph**, **Cohere Embeddings**, **Qdrant**, and a **30-minute TTL Live Shopify Catalog** sync.

---

## Project Architecture

```text
├── app.py                      # FastAPI server (health, RAG diagnostics, store config, chat & frontend route)
├── graph.py                    # Multi-key auto-discovery, rate limiter & LangGraph StateGraph agent
├── tools.py                    # Cohere + Qdrant vector retriever & Shopify live products TTL cache
├── index.html                  # Branded Aab-E-Zar Organics storefront demo & floating AI chat widget
├── aabezar_organics_data.txt   # Cleaned store knowledge base (purity, lab tests, storage, contact info)
├── vercel.json                 # Vercel Python serverless routing & file bundling config
├── requirements.txt            # Python dependencies
└── .env                        # Local environment variables (do NOT commit to Git)
