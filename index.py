"""2. Чанкинг + 3. Эмбеддинги + 4а. Запись в новую версию коллекции Qdrant.

Сервис ищет по алиасу docs_prod. Индексация никогда не трогает рабочую коллекцию:
  1) создаём новую коллекцию docs_<время> (dense 384d с индексом HNSW + sparse BM25);
  2) копируем из docs_prod точки неизменённых документов;
  3) старые чанки изменённых документов НЕ копируем (это и есть «delete по doc_id»);
  4) режем, векторизуем и пишем документы со статусом extracted.
Переключить алиас на новую коллекцию решает evaluate.py (ворота качества).
"""
import json
import time
import uuid

from qdrant_client import models

from common import (ALIAS, CHUNK_SIZE, CLEAN, DIM, OVERLAP, bm25_doc, embed,
                    minio, pg, qdrant)


def split_long(text, size=CHUNK_SIZE, overlap=OVERLAP):
    if len(text) <= size:
        return [text]
    out, start = [], 0
    while start < len(text):
        out.append(text[start:start + size])
        start += size - overlap
    return out


def chunk(doc):
    """Чанкинг по разделам: раздел целиком, если влезает в CHUNK_SIZE, иначе окно с перекрытием.
    К каждому чанку приписываем название документа и раздела — без них кусок теряет смысл."""
    chunks = []
    for s in doc["sections"]:
        for piece in split_long(s["text"].strip()):
            chunks.append({"heading": s["heading"], "page": s.get("page"),
                           "text": f"{doc['title']}. {s['heading']}\n{piece}"})
    return chunks


def current_collection(qd):
    for a in qd.get_aliases().aliases:
        if a.alias_name == ALIAS:
            return a.collection_name
    return None


def main():
    conn, mc, qd = pg(), minio(), qdrant()
    todo = conn.execute("SELECT doc_id, version FROM documents WHERE status='extracted' ORDER BY doc_id").fetchall()
    if not todo:
        print("[2-4а] новых или изменённых документов нет — индекс не пересобираем")
        return
    changed = {d for d, _ in todo}

    new = f"docs_{time.strftime('%Y%m%d_%H%M%S')}"
    qd.create_collection(
        new,
        vectors_config={"dense": models.VectorParams(size=DIM, distance=models.Distance.COSINE,
                                                     hnsw_config=models.HnswConfigDiff(m=16, ef_construct=100))},
        sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},
    )
    qd.create_payload_index(new, "doc_id", models.PayloadSchemaType.INTEGER)

    # копируем неизменённые документы из рабочей коллекции
    old = current_collection(qd)
    copied = dropped = 0
    if old:
        offset = None
        while True:
            pts, offset = qd.scroll(old, limit=256, offset=offset, with_vectors=True, with_payload=True)
            keep = []
            for p in pts:
                if p.payload["doc_id"] in changed:
                    dropped += 1               # старая редакция -> не переносим
                else:
                    keep.append(models.PointStruct(id=p.id, vector=p.vector, payload=p.payload))
            if keep:
                qd.upsert(new, keep)
                copied += len(keep)
            if offset is None:
                break

    # индексируем новые / изменённые
    added = 0
    for doc_id, version in todo:
        doc = json.loads(mc.get_object(CLEAN, f"{doc_id:02d}/v{version}.json").read())
        chunks = chunk(doc)
        vecs = embed([c["text"] for c in chunks])
        points = []
        for i, (c, v) in enumerate(zip(chunks, vecs)):
            idx, val = bm25_doc(c["text"])
            points.append(models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc_id}:{version}:{i}")),
                vector={"dense": v, "bm25": models.SparseVector(indices=idx, values=val)},
                payload={"doc_id": doc_id, "version": version, "file_name": doc["file_name"],
                         "heading": c["heading"], "page": c["page"], "chunk_index": i, "text": c["text"]},
            ))
        qd.upsert(new, points)
        added += len(points)
        conn.execute("UPDATE documents SET status='embedded', updated_at=now() WHERE doc_id=%s", (doc_id,))
        print(f"[2-3] doc {doc_id:02d} v{version}: {len(chunks)} чанков (≤{CHUNK_SIZE} симв.) -> векторы 384d + BM25")

    print(f"[4а] коллекция {new}: скопировано {copied}, удалено старых чанков {dropped}, добавлено {added}; "
          f"рабочий алиас {ALIAS} -> {old or '(ещё нет)'}")
    open("/tmp/last_collection", "w").write(new)


if __name__ == "__main__":
    main()
