# AAB-E-ZAR Organics — Agentic RAG Storefront & FastAPI Backend

A **$0/month Agentic RAG customer assistant** for **Aab-E-Zar Organics** (`https://aabezarorganics.com`), built with **FastAPI**, **LangGraph**, **Cohere Embeddings**, **Qdrant**, and a **30-minute TTL Live Shopify Catalog** sync.

---

## Project Architecture

```text
├── api/
│   └── index.py                # Vercel Serverless Function entrypoint
├── app.py                      # Main FastAPI app (still works locally with `uvicorn app:app`)
├── graph.py
├── tools.py
├── index.html
├── aabezar_organics_data.txt
├── requirements.txt
└── vercel.json
