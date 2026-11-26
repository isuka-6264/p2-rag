"""Общие настройки и клиенты: PostgreSQL (реестр), MinIO, Qdrant, эмбеддинги, BM25."""
import os
import re
import zlib
from collections import Counter
from functools import lru_cache

PG_DSN = os.getenv("PG_DSN", "postgresql://rag:rag@postgres:5432/rag")
MINIO_HOST = os.getenv("MINIO_HOST", "minio:9000")
QDRANT_URL = os.getenv("QDRANT_URL", "http://qdrant:6333")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://ollama:11434")
LLM = os.getenv("LLM", "qwen2.5:1.5b")
DOCS_DIR = os.getenv("DOCS_DIR", "/app/documents")
GOLD_CSV = os.getenv("GOLD_CSV", "/app/documents/gold.csv")

EMB_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DIM = 384
RAW, CLEAN = "raw", "clean"           # бакеты MinIO
ALIAS = "docs_prod"                   # алиас в Qdrant, по которому ищет сервис
CHUNK_SIZE = 1000                     # выбор по лабе 4: MRR 1.000 у 1000 против 0.806 у 200
OVERLAP = 100
MIN_TEXT_CHARS = 50                   # меньше — считаем документ сканом без текстового слоя
RECALL_THRESHOLD = 0.9                # ворота качества: публикуем индекс только если recall@3 >= 0.9


# ---------- PostgreSQL: реестр документов ----------
def pg():
    import psycopg
    conn = psycopg.connect(PG_DSN, autocommit=True)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS documents (
            doc_id     INT PRIMARY KEY,
            file_name  TEXT NOT NULL,
            sha256     TEXT NOT NULL,
            version    INT  NOT NULL,
            status     TEXT NOT NULL,   -- loaded / extracted / quarantine / embedded / indexed
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )""")
    return conn


# ---------- MinIO ----------
def minio():
    from minio import Minio
    mc = Minio(MINIO_HOST, access_key="minioadmin", secret_key="minioadmin", secure=False)
    for b in (RAW, CLEAN):
        if not mc.bucket_exists(b):
            mc.make_bucket(b)
    return mc


# ---------- Qdrant ----------
def qdrant():
    from qdrant_client import QdrantClient
    return QdrantClient(url=QDRANT_URL)


@lru_cache(maxsize=1)
def embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMB_MODEL)


def embed(texts):
    return embedder().encode(texts, normalize_embeddings=True).tolist()


# ---------- BM25 как разреженный вектор ----------
# Термы -> индексы через хэш, вес = TF-часть формулы BM25.
# IDF Qdrant считает сам (Modifier.IDF), поэтому новые документы не требуют пересчёта.
_STOP = set("и в во на по с со к ко о об от до из за для не ни а но или что как это при у же ли бы то".split())
K1, B, AVG_LEN = 1.2, 0.75, 120


@lru_cache(maxsize=1)
def _stemmer():
    import snowballstemmer
    return snowballstemmer.stemmer("russian")


def terms(text):
    toks = re.findall(r"[0-9a-zа-яё]+", text.lower())
    out = []
    for t in toks:
        if t in _STOP:
            continue
        out.append(_stemmer().stemWord(t) if re.search(r"[а-яё]", t) else t)
    return out


def _idx(term):
    return zlib.crc32(term.encode("utf-8")) & 0x7FFFFFFF


def bm25_doc(text):
    tf = Counter(terms(text))
    n = sum(tf.values()) or 1
    idx, val = [], []
    for t, f in tf.items():
        idx.append(_idx(t))
        val.append(f * (K1 + 1) / (f + K1 * (1 - B + B * n / AVG_LEN)))
    return idx, val


def bm25_query(text):
    ts = sorted(set(terms(text)))
    return [_idx(t) for t in ts], [1.0] * len(ts)
