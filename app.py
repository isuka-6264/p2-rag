"""Streamlit UI: сотрудник задаёт вопрос, видит ответ, источники и состояние реестра."""
import pandas as pd
import streamlit as st

from common import ALIAS, LLM, pg, qdrant
from rag import answer

st.set_page_config(page_title="Поиск по регламентам", layout="wide")
st.title("Поиск ответов по регламентам УМК")

with st.sidebar:
    st.header("Настройки")
    mode = st.radio("Поиск", ["hybrid", "dense", "bm25"], help="hybrid = векторы + BM25, слияние RRF")
    k = st.slider("Сколько фрагментов давать модели (top-k)", 1, 6, 3)
    use_rag = st.checkbox("Использовать RAG", value=True)
    st.caption(f"LLM: {LLM}")
    try:
        target = next((a.collection_name for a in qdrant().get_aliases().aliases if a.alias_name == ALIAS), "—")
        st.caption(f"Индекс: {ALIAS} → {target}")
    except Exception as e:
        st.caption(f"Qdrant недоступен: {e}")

q = st.text_input("Вопрос", placeholder="Как часто меняют рабочие валки чистовой клети?")
if st.button("Спросить") and q:
    with st.spinner("Ищу и генерирую ответ..."):
        text, hits = answer(q, mode=mode, k=k, use_rag=use_rag)
    st.subheader("Ответ")
    st.write(text)
    if hits:
        st.subheader("Источники")
        for i, h in enumerate(hits, start=1):
            p = h.payload
            st.markdown(f"**[{i}] {p['file_name']}** · редакция v{p['version']} · раздел «{p['heading']}» · score {h.score:.3f}")
            st.text(p["text"][:400])

with st.expander("Реестр документов (PostgreSQL)"):
    try:
        rows = pg().execute("SELECT doc_id, file_name, version, status, updated_at FROM documents ORDER BY doc_id").fetchall()
        st.dataframe(pd.DataFrame(rows, columns=["doc_id", "файл", "версия", "статус", "обновлён"]), hide_index=True)
    except Exception as e:
        st.write(f"Реестр недоступен: {e}")
