"""Проверка качества + Публикация (ворота качества).

По gold.csv (вопрос -> правильный doc_id) считаем recall@3 и MRR для новой коллекции
в трёх режимах поиска: dense, bm25 и hybrid. Решение принимаем по hybrid — так работает сервис:
recall@3 >= порога -> переключаем алиас docs_prod на новую коллекцию, статус документов = indexed;
иначе алерт, алиас остаётся на старой коллекции (пользователи не видят плохой индекс).
"""
import argparse
import csv

from qdrant_client import models

from common import ALIAS, GOLD_CSV, RECALL_THRESHOLD, pg, qdrant
from rag import search


def metrics(qd, collection, gold, mode, k=5, at=3, verbose=False):
    hits = mrr = 0.0
    for q, want in gold:
        got = [p.payload["doc_id"] for p in search(q, collection=collection, mode=mode, k=k, qd=qd)]
        if want in got[:at]:
            hits += 1
        rank = next((i + 1 for i, d in enumerate(got) if d == want), None)
        mrr += 1 / rank if rank else 0
        if verbose:
            mark = "ok " if want in got[:at] else "MISS"
            print(f"   {mark} gold={want} top-{k}={got}  {q[:60]}")
    n = len(gold)
    return hits / n, mrr / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--collection", help="по умолчанию — последняя созданная index.py")
    args = ap.parse_args()
    qd = qdrant()
    coll = args.collection
    if not coll:
        try:
            coll = open("/tmp/last_collection").read().strip()
        except FileNotFoundError:
            print("[eval] новой коллекции нет — индекс не менялся, проверять нечего")
            return
    gold = [(r["question"], int(r["doc_id"])) for r in csv.DictReader(open(GOLD_CSV, encoding="utf-8"))]

    print(f"[eval] коллекция {coll}, вопросов в gold.csv: {len(gold)}")
    res = {}
    for mode in ("dense", "bm25", "hybrid"):
        res[mode] = metrics(qd, coll, gold, mode, verbose=(mode == "hybrid"))
        print(f"[eval] {mode:6}: recall@3 = {res[mode][0]:.2f}, MRR = {res[mode][1]:.3f}")

    recall = res["hybrid"][0]
    conn = pg()
    if recall >= RECALL_THRESHOLD:
        ops = [models.CreateAliasOperation(create_alias=models.CreateAlias(collection_name=coll, alias_name=ALIAS))]
        if ALIAS in {a.alias_name for a in qd.get_aliases().aliases}:
            ops.insert(0, models.DeleteAliasOperation(delete_alias=models.DeleteAlias(alias_name=ALIAS)))
        qd.update_collection_aliases(change_aliases_operations=ops)   # атомарное переключение
        conn.execute("UPDATE documents SET status='indexed', updated_at=now() WHERE status='embedded'")
        print(f"[publish] recall@3 {recall:.2f} >= {RECALL_THRESHOLD} -> алиас {ALIAS} теперь указывает на {coll}")
    else:
        print(f"[publish] АЛЕРТ: recall@3 {recall:.2f} < {RECALL_THRESHOLD} -> алиас {ALIAS} НЕ переключаем, "
              f"пользователи остаются на прежнем индексе")
    import os
    os.remove("/tmp/last_collection")


if __name__ == "__main__":
    main()
