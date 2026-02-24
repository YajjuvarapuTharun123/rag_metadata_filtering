# 📚 School Textbook RAG — Google Gemini + Weaviate

A production-ready Retrieval-Augmented Generation (RAG) system for Indian school textbooks.  
Queries are filtered by **class, subject, and chapter** so answers come only from the right book.

---

## Architecture

```
PDFs (class_8 / class_10)
  ↓  PyMuPDF extract text
  ↓  LangChain chunk (500 tokens, 50 overlap)
  ↓  Gemini text-embedding-004  (RETRIEVAL_DOCUMENT)
  ↓  Weaviate (HNSW, cosine) + metadata properties
         ┌──────────────────────────────┐
         │  class_num | subject | chapter│
         └──────────────────────────────┘
  ↓  Query time:
  ↓  Gemini text-embedding-004  (RETRIEVAL_QUERY)
  ↓  Weaviate near_vector + Filter(class=10, subject=science)
  ↓  Top-K chunks → Gemini 1.5 Flash (generation)
  ↓  Grounded answer
```

---

## File Structure

```
rag_gemini_weaviate/
├── ingest.py           # PDF → Weaviate ingestion pipeline
├── retriever.py        # Semantic search with metadata filters
├── rag_pipeline.py     # Full RAG (retrieval + Gemini generation)
├── app.py              # Streamlit chat UI (optional)
├── docker-compose.yml  # Local Weaviate instance
├── requirements.txt
└── .env.example        # Copy to .env and fill in keys
```

```
data/
├── class_8/
│   └── science/
│       ├── chapter_1_motion.pdf
│       └── chapter_2_force.pdf
└── class_10/
    └── science/
        ├── chapter_1_light.pdf
        └── chapter_2_human_eye.pdf
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Set up API keys

```bash
cp .env.example .env
# Edit .env and add:
#   GEMINI_API_KEY=...
#   WEAVIATE_URL=...
#   WEAVIATE_API_KEY=...  (leave blank for local)
```

### 3. Start Weaviate

**Option A — Weaviate Cloud (production)**
1. Sign up at https://console.weaviate.cloud
2. Create a free Serverless cluster
3. Copy the Cluster URL and API key to `.env`

**Option B — Local Docker**
```bash
docker-compose up -d
# Weaviate runs at http://localhost:8080
```

### 4. Ingest PDFs

```bash
python ingest.py
```

Output:
```
✅  Weaviate connected: True
✅  Collection 'BookChunk' created.

📂  Class 8 / science  (2 PDFs)
  PDFs: 100%|████████| 2/2 [00:12<00:00]

📂  Class 10 / science  (2 PDFs)
  PDFs: 100%|████████| 2/2 [00:08<00:00]

✅  Ingestion complete!
```

### 5. Run a query

```bash
python rag_pipeline.py
```

### 6. Launch chat UI (optional)

```bash
pip install streamlit
streamlit run app.py
```

---

## Code Examples

### Simple search (retriever only)

```python
from retriever import search

results = search(
    query="What is reflection of light?",
    class_filter=10,
    subject_filter="science",
    top_k=5,
)

for r in results:
    print(r["chapter"], r["score"])
    print(r["text"][:200])
```

### Full RAG answer

```python
from rag_pipeline import ask

result = ask(
    query="Explain Newton's second law",
    class_filter=8,
    subject_filter="science",
)

print(result["answer"])
# Sources used:
for src in result["sources"]:
    print(src["chapter"], src["score"])
```

### Filter by specific chapter

```python
result = ask(
    query="What are concave and convex mirrors?",
    class_filter=10,
    subject_filter="science",
    chapter_filter="chapter_1_light",   # ← pinpoint chapter
)
```

---

## Metadata Schema in Weaviate

| Property     | Type | Example           |
|-------------|------|-------------------|
| `text`       | TEXT | "Reflection is…"  |
| `class_num`  | INT  | 10                |
| `subject`    | TEXT | "science"         |
| `chapter`    | TEXT | "chapter_1_light" |
| `source_file`| TEXT | "data/class_10/…" |
| `chunk_index`| INT  | 3                 |

### Weaviate Filter Operators

```python
from weaviate.classes.query import Filter

# Single filter
Filter.by_property("class_num").equal(10)

# Compound AND filter
Filter.by_property("class_num").equal(10) & Filter.by_property("subject").equal("science")

# OR filter (e.g. class 8 or class 10)
Filter.by_property("class_num").equal(8) | Filter.by_property("class_num").equal(10)
```

---

## Models Used

| Task              | Model                        | API            |
|-------------------|------------------------------|----------------|
| Embedding         | `text-embedding-004`         | Google Gemini  |
| Answer generation | `gemini-1.5-flash`           | Google Gemini  |
| Vector DB         | Weaviate HNSW (cosine)       | Weaviate v4    |

---

## Scaling

| Feature              | How                                         |
|----------------------|---------------------------------------------|
| More classes/subjects| Just add folders under `data/`              |
| More subjects        | Ingest as-is; filter by `subject` property  |
| Millions of chunks   | Weaviate Cloud scales automatically         |
| Faster embeddings    | Increase `EMBED_BATCH` (watch rate limits)  |
| Better answers       | Switch to `gemini-1.5-pro`                  |

---

## Get API Keys

- **Gemini** → https://aistudio.google.com/app/apikey (free tier available)
- **Weaviate** → https://console.weaviate.cloud (free Serverless tier available)
