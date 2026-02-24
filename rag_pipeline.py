"""
rag_pipeline.py  –  Full RAG with strict class/chapter isolation
  Embeddings : OpenAI text-embedding-3-small
  Generation : OpenAI gpt-4o-mini
  Vector DB  : Weaviate LOCAL Docker
"""

import re, os
from openai import OpenAI
from dotenv import load_dotenv
from retriever import search

load_dotenv()

GEN_MODEL     = "gpt-4o-mini"
openai_client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

SYSTEM_PROMPT = """You are a strictly constrained teacher's assistant.

CRITICAL INSTRUCTIONS:
1. You MUST answer the user's question ONLY using the provided TEXTBOOK CONTEXT.
2. You are FORBIDDEN from using any external knowledge, pre-training knowledge, or general facts.
3. If the TEXTBOOK CONTEXT does not explicitly contain the exact answer to the user's question, you MUST reply with EXACTLY this sentence and nothing else: "I could not find this in the textbook."
4. If the context does contain the answer, provide it clearly and succinctly, and always cite the chapter and page number from the context.
5. DO NOT hallucinate. DO NOT try to be helpful if the context is irrelevant to the question.
"""

# ─── Parse chapter number from user query ─────────────────────────────────────
def extract_chapter_num(query: str) -> int | None:
    """
    Detect if the user is asking about a specific chapter.
    "chapter 1", "chapter one", "ch 3", "first chapter" → int
    """
    word_to_num = {
        "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
        "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
        "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
        "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5,
    }
    q = query.lower()

    # "chapter 3" / "ch 3" / "chapter3"
    m = re.search(r'\bch(?:apter)?\s*(\d+)\b', q)
    if m:
        return int(m.group(1))

    # "chapter one" / "chapter first"
    m = re.search(r'\bch(?:apter)?\s+([a-z]+)\b', q)
    if m and m.group(1) in word_to_num:
        return word_to_num[m.group(1)]

    # standalone ordinal/number word near "chapter"
    for word, num in word_to_num.items():
        if word in q.split():
            return num

    return None

def build_prompt(query, class_num, subject, chunks):
    blocks = []
    for i, c in enumerate(chunks, 1):
        blocks.append(
            f"[Chunk {i} | Class {c['class_num']} | {c['chapter']} | Page {c['page']}]\n{c['text']}"
        )
    context = "\n\n".join(blocks)

    return f"""You are answering a question for a Class {class_num} {subject} student.

=== TEXTBOOK CONTEXT ===
{context}
========================

Student's Question: {query}

Answer (cite chapter and page):"""


def ask(
    query: str,
    class_filter: int,
    subject_filter: str = "science",
    chapter_num_filter: int | None = None,
    top_k: int = 6,
    auto_detect_chapter: bool = True,
) -> dict:
    """
    Full RAG with strict class isolation.
    auto_detect_chapter: if True, parses chapter number from query automatically.
    """
    # Auto-detect chapter from query if not explicitly provided
    if auto_detect_chapter and chapter_num_filter is None:
        chapter_num_filter = extract_chapter_num(query)
        if chapter_num_filter:
            print(f"[INFO] Auto-detected chapter {chapter_num_filter} from query.")

    chunks = search(
        query=query,
        class_filter=class_filter,
        subject_filter=subject_filter,
        chapter_num_filter=chapter_num_filter,
        top_k=top_k,
    )

    # Filter out low-confidence chunks to prevent hallucinations from irrelevant context
    SIMILARITY_THRESHOLD = 0.45
    chunks = [c for c in chunks if c["score"] >= SIMILARITY_THRESHOLD]

    # Verify isolation — all chunks must be from correct class
    wrong = [c for c in chunks if c["class_num"] != class_filter]
    if wrong:
        print(f"[WARNING] {len(wrong)} chunks from wrong class leaked through!")

    if not chunks:
        return {
            "answer":  f"No content found for Class {class_filter} {subject_filter}"
                       + (f" Chapter {chapter_num_filter}" if chapter_num_filter else "") + ".",
            "sources": [],
            "query":   query,
            "class":   class_filter,
            "subject": subject_filter,
        }

    prompt   = build_prompt(query, class_filter, subject_filter, chunks)
    response = openai_client.chat.completions.create(
        model=GEN_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": prompt},
        ],
        temperature=0.1,   # low temp = more factual, less hallucination
    )

    return {
        "answer":  response.choices[0].message.content.strip(),
        "sources": [
            {
                "chapter":  c["chapter"],
                "page":     c["page"],
                "file":     c["source_file"],
                "score":    c["score"],
                "text":     c["text"][:180] + "...",
            }
            for c in chunks
        ],
        "query":             query,
        "class":             class_filter,
        "subject":           subject_filter,
        "chapter_detected":  chapter_num_filter,
    }


def _print_result(r: dict):
    print("\n" + "="*65)
    print(f"[CLASS] Class {r['class']} | {r['subject'].title()}"
          + (f" | Chapter {r['chapter_detected']}" if r.get('chapter_detected') else ""))
    print(f"[QUERY] {r['query']}")
    print("-" * 65)
    print(f"[ANSWER] {r['answer']}")
    print("\n[SOURCES] Sources retrieved:")
    for i, s in enumerate(r["sources"], 1):
        print(f"  {i}. {s['file']:20s} | {s['chapter']}  |  page {s['page']}  |  score={s['score']}")
    print("="*65)


if __name__ == "__main__":
    # Test 1: class isolation — class 10 should NOT return class 8 results
    _print_result(ask("What is Autotrophic Nutrition",         class_filter=10))
    _print_result(ask("What is Autotrophic Nutrition",         class_filter=8))

