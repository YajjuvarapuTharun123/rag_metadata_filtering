"""
app.py  –  Streamlit chat UI with strict class/chapter filtering
Run:  streamlit run app.py
"""
import streamlit as st
from rag_pipeline import ask

st.set_page_config(page_title="📚 School RAG", page_icon="📚", layout="wide")
st.title("📚 School Textbook Q&A")
st.caption("OpenAI GPT-4o-mini + text-embedding-3-small  |  Weaviate  |  Strict class isolation")

with st.sidebar:
    st.header("🔎 Filters")
    class_filter   = st.selectbox("Class", [8, 10], index=1)
    subject_filter = st.selectbox("Subject", ["science", "maths", "social_science", "english"])
    chapter_num    = st.number_input("Chapter number (0 = all chapters)", min_value=0, max_value=20, value=0)
    top_k          = st.slider("Top-K chunks", 3, 10, 6)
    st.divider()
    st.success(f"🔒 Locked to: Class **{class_filter}** | **{subject_filter}**"
               + (f" | Chapter **{chapter_num}**" if chapter_num > 0 else ""))

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Ask anything from your textbook…"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching textbook…"):
            result = ask(
                query=prompt,
                class_filter=class_filter,
                subject_filter=subject_filter,
                chapter_num_filter=int(chapter_num) if chapter_num > 0 else None,
                top_k=top_k,
                auto_detect_chapter=True,
            )
        st.markdown(result["answer"])

        with st.expander(f"📄 Sources ({len(result['sources'])} chunks from Class {result['class']})"):
            for i, src in enumerate(result["sources"], 1):
                st.markdown(
                    f"**{i}. {src['chapter']}** | Page {src['page']} | `score={src['score']}`"
                )
                st.caption(src["text"])

    st.session_state.messages.append({"role": "assistant", "content": result["answer"]})