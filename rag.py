"""4б. Гибридный поиск + 5а. Промпт + 5б. Генерация (Ollama). Общая логика для UI и оценки."""
import requests
from qdrant_client import models

from common import ALIAS, LLM, OLLAMA_URL, bm25_query, embed, qdrant


def search(question, collection=ALIAS, mode="hybrid", k=3, qd=None):
    """mode: hybrid (dense + BM25, слияние RRF), dense (только векторы), bm25 (только термы)."""
    qd = qd or qdrant()
    dense = embed([question])[0]
    idx, val = bm25_query(question)
    sparse = models.SparseVector(indices=idx, values=val)
    if mode == "dense":
        res = qd.query_points(collection, query=dense, using="dense", limit=k, with_payload=True)
    elif mode == "bm25":
        res = qd.query_points(collection, query=sparse, using="bm25", limit=k, with_payload=True)
    else:
        res = qd.query_points(
            collection,
            prefetch=[models.Prefetch(query=dense, using="dense", limit=20),
                      models.Prefetch(query=sparse, using="bm25", limit=20)],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=k, with_payload=True)
    return res.points


def build_prompt(question, hits):
    ctx = "\n\n".join(f"[Источник {i}: {h.payload['file_name']}, раздел «{h.payload['heading']}»]\n{h.payload['text']}"
                      for i, h in enumerate(hits, start=1))
    return ("Ты помощник по внутренним регламентам. Отвечай ТОЛЬКО по контексту ниже, кратко, на русском языке. "
            "В конце укажи номер источника в квадратных скобках. Если ответа в контексте нет — скажи, что не знаешь.\n\n"
            f"Контекст:\n{ctx}\n\nВопрос: {question}")


def generate(prompt, model=LLM):
    r = requests.post(f"{OLLAMA_URL}/api/chat", timeout=600, json={
        "model": model, "stream": False, "options": {"temperature": 0},
        "messages": [{"role": "user", "content": prompt}]})
    r.raise_for_status()
    return r.json()["message"]["content"]


def answer(question, mode="hybrid", k=3, use_rag=True):
    if not use_rag:
        return generate(f"Ответь кратко на русском языке.\nВопрос: {question}"), []
    hits = search(question, mode=mode, k=k)
    return generate(build_prompt(question, hits)), hits


if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) or "Как часто меняют рабочие валки чистовой клети?"
    text, hits = answer(q)
    print(text)
    for h in hits:
        print(f"  doc {h.payload['doc_id']:02d} v{h.payload['version']} «{h.payload['heading']}» score={h.score:.3f}")
