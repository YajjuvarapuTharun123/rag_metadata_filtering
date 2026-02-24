"""
retriever.py  –  Semantic search with strict metadata filters
"""

import os
import weaviate
from weaviate.classes.query import Filter, MetadataQuery
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

COLLECTION_NAME = "BookChunk"
EMBED_MODEL     = "text-embedding-3-small"

openai_client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

def _get_weaviate():
    return weaviate.connect_to_local(host="localhost", port=8080)

def _embed_query(query: str) -> list[float]:
    resp = openai_client.embeddings.create(
        model=EMBED_MODEL,
        input=query.replace("\n", " "),
    )
    return resp.data[0].embedding

def search(
    query: str,
    class_filter: int,
    subject_filter: str = "science",
    chapter_num_filter: int | None = None,   # filter by chapter NUMBER (1, 2, 3…)
    top_k: int = 6,
) -> list[dict]:
    """
    Semantic search with STRICT metadata filters.
    ONLY returns chunks from the specified class + subject (+ optional chapter).
    """
    vector = _embed_query(query)

    # Always filter by both class AND subject — this is the critical guard
    filters = (
        Filter.by_property("class_num").equal(class_filter)
        & Filter.by_property("subject").equal(subject_filter)
    )
    if chapter_num_filter is not None:
        filters = filters & Filter.by_property("chapter_num").equal(chapter_num_filter)

    wv = _get_weaviate()
    try:
        col  = wv.collections.get(COLLECTION_NAME)
        resp = col.query.near_vector(
            near_vector=vector,
            limit=top_k,
            filters=filters,
            return_metadata=MetadataQuery(distance=True),
        )
    finally:
        wv.close()

    return [
        {
            "text":        o.properties["text"],
            "class_num":   o.properties["class_num"],
            "subject":     o.properties["subject"],
            "chapter":     o.properties["chapter"],
            "chapter_num": o.properties.get("chapter_num", 0),
            "page":        o.properties.get("page_number", "?"),
            "source_file": o.properties.get("source_file", ""),
            "score":       round(1 - o.metadata.distance, 4),
        }
        for o in resp.objects
    ]

# ─── Quick test ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    r10 = search("What is reflection of light?", class_filter=10)
    r8  = search("What is friction?",            class_filter=8)

    for label, results in [("Class 10", r10), ("Class 8", r8)]:
        print(f"\n{'='*50}\n{label}\n{'='*50}")
        for r in results:
            print(f"  class={r['class_num']} | {r['chapter']} | pg {r['page']} | score={r['score']}")