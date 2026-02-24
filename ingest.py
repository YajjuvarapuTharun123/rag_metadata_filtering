"""
ingest.py  –  PDF → chunk → embed (OpenAI) → store (Weaviate LOCAL Docker)
─────────────────────────────────────────────────────────────────────────────
Fixes:
  - Stores page_number per chunk for accurate source display
  - Stores chapter_num (int) for reliable numeric filtering
  - Auto-detects & resets wrong-dimension collections
  - chapter name normalized from filename (jesc101 → chapter_1)
─────────────────────────────────────────────────────────────────────────────
"""

import os, re, time, fitz
import weaviate
from weaviate.classes.config import Configure, Property, DataType, VectorDistances
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI
from tqdm import tqdm

load_dotenv()

DATA_PATH       = "data"
COLLECTION_NAME = "BookChunk"
CHUNK_SIZE      = 500
CHUNK_OVERLAP   = 50
EMBED_MODEL     = "text-embedding-3-small"
EXPECTED_DIM    = 1536
EMBED_BATCH     = 100
SLEEP_BETWEEN   = 0.2

openai_client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
client        = weaviate.connect_to_local(host="localhost", port=8080)
print(f"✅  Weaviate ready: {client.is_ready()}")

# ─── Filename → chapter metadata ─────────────────────────────────────────────
def parse_chapter_num(filename: str) -> int:
    """
    Extract chapter number from filename.
    jesc101.pdf  → 1       (NCERT pattern: last 2 digits before ext = chapter)
    chapter_3_light.pdf → 3
    ch04.pdf → 4
    Falls back to 0 if not found.
    """
    stem = os.path.splitext(filename)[0].lower()

    # Pattern: word 'chapter' followed by number
    m = re.search(r'chapter[_\-\s]*(\d+)', stem)
    if m:
        return int(m.group(1))

    # NCERT style: letters + class_digits + chapter_digits  e.g. jesc110 → ch 10
    # typically last 2 digits are chapter
    m = re.search(r'[a-z]+\d{2}(\d{2})$', stem)
    if m:
        return int(m.group(1))

    # any trailing digits
    m = re.search(r'(\d+)$', stem)
    if m:
        return int(m.group(1))

    return 0

def chapter_label(filename: str) -> str:
    num = parse_chapter_num(filename)
    return f"chapter_{num}" if num else os.path.splitext(filename)[0]

# ─── Schema ───────────────────────────────────────────────────────────────────
def get_existing_dim() -> int | None:
    try:
        col    = client.collections.get(COLLECTION_NAME)
        sample = col.query.fetch_objects(limit=1, include_vector=True)
        if sample.objects and sample.objects[0].vector:
            vec    = sample.objects[0].vector
            values = vec.get("default", vec) if isinstance(vec, dict) else vec
            return len(values)
    except Exception:
        pass
    return None

def create_schema():
    if client.collections.exists(COLLECTION_NAME):
        dim = get_existing_dim()
        if dim != EXPECTED_DIM:
            print(f"⚠️   Wrong vector dimension ({dim} vs {EXPECTED_DIM}). Deleting old collection…")
            client.collections.delete(COLLECTION_NAME)
        else:
            print(f"ℹ️   Collection OK ({EXPECTED_DIM}-dim) — skipping creation.")
            return

    client.collections.create(
        name=COLLECTION_NAME,
        description="School textbook chunks with full metadata",
        vector_index_config=Configure.VectorIndex.hnsw(
            distance_metric=VectorDistances.COSINE
        ),
        properties=[
            Property(name="text",        data_type=DataType.TEXT),
            Property(name="class_num",   data_type=DataType.INT),
            Property(name="subject",     data_type=DataType.TEXT),
            Property(name="chapter",     data_type=DataType.TEXT),   # "chapter_1"
            Property(name="chapter_num", data_type=DataType.INT),    # 1  ← for filtering
            Property(name="source_file", data_type=DataType.TEXT),
            Property(name="page_number", data_type=DataType.INT),
            Property(name="chunk_index", data_type=DataType.INT),
        ],
    )
    print(f"✅  Collection '{COLLECTION_NAME}' created ({EXPECTED_DIM}-dim).")

# ─── Helpers ─────────────────────────────────────────────────────────────────
splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
)

def extract_pages(pdf_path: str) -> list[tuple[int, str]]:
    """Returns list of (page_number, text) tuples."""
    doc    = fitz.open(pdf_path)
    return [(i + 1, page.get_text()) for i, page in enumerate(doc)]

def embed_texts(texts: list[str]) -> list[list[float]]:
    cleaned = [t.replace("\n", " ") for t in texts]
    resp    = openai_client.embeddings.create(model=EMBED_MODEL, input=cleaned)
    return [item.embedding for item in resp.data]

# ─── Ingest ───────────────────────────────────────────────────────────────────
def ingest_all():
    create_schema()
    collection = client.collections.get(COLLECTION_NAME)
    total      = 0

    for class_folder in sorted(os.listdir(DATA_PATH)):
        class_path = os.path.join(DATA_PATH, class_folder)
        if not os.path.isdir(class_path) or not class_folder.startswith("class_"):
            continue
        class_num = int(class_folder.split("_")[1])

        for subject_folder in sorted(os.listdir(class_path)):
            subject_path = os.path.join(class_path, subject_folder)
            if not os.path.isdir(subject_path):
                continue
            subject   = subject_folder.lower()
            pdf_files = [f for f in os.listdir(subject_path) if f.endswith(".pdf")]
            if not pdf_files:
                continue

            print(f"\n📂  Class {class_num} / {subject}  ({len(pdf_files)} PDFs)")

            for pdf_file in tqdm(pdf_files, desc="   PDFs"):
                pdf_path    = os.path.join(subject_path, pdf_file)
                chapter     = chapter_label(pdf_file)
                chapter_num = parse_chapter_num(pdf_file)

                # Build chunk list WITH page numbers
                pages  = extract_pages(pdf_path)
                chunks = []   # (page_number, text)
                for page_num, page_text in pages:
                    for chunk_text in splitter.split_text(page_text):
                        chunks.append((page_num, chunk_text))

                for i in range(0, len(chunks), EMBED_BATCH):
                    batch        = chunks[i : i + EMBED_BATCH]
                    batch_texts  = [c[1] for c in batch]
                    batch_pages  = [c[0] for c in batch]
                    vectors      = embed_texts(batch_texts)
                    time.sleep(SLEEP_BETWEEN)

                    with collection.batch.dynamic() as wb:
                        for j, (text, vec, pg) in enumerate(
                            zip(batch_texts, vectors, batch_pages)
                        ):
                            wb.add_object(
                                properties={
                                    "text":        text,
                                    "class_num":   class_num,
                                    "subject":     subject,
                                    "chapter":     chapter,
                                    "chapter_num": chapter_num,
                                    "source_file": pdf_file,
                                    "page_number": pg,
                                    "chunk_index": i + j,
                                },
                                vector=vec,
                            )
                    total += len(batch)

    print(f"\n✅  Done! Total chunks stored: {total}")
    print("\nChapter mapping preview:")
    resp = collection.query.fetch_objects(limit=200)
    seen = {}
    for o in resp.objects:
        p   = o.properties
        key = (p["class_num"], p["source_file"])
        if key not in seen:
            seen[key] = p["chapter"]
            print(f"  Class {p['class_num']} | {p['source_file']:20s} → {p['chapter']}")

if __name__ == "__main__":
    try:
        ingest_all()
    finally:
        client.close()