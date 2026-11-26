"""1а. Загрузка: обход папки-источника, sha256, сверка с реестром, оригиналы в MinIO raw.

Новый файл -> version 1; изменился hash -> version + 1 (новая редакция); hash тот же -> пропуск.
doc_id берётся из имени файла: NN-название.pdf / .docx -> doc_id = NN.
"""
import argparse
import hashlib
import os

from common import DOCS_DIR, RAW, minio, pg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=DOCS_DIR)
    args = ap.parse_args()

    conn, mc = pg(), minio()
    stats = {"new": 0, "changed": 0, "same": 0}
    for name in sorted(os.listdir(args.source)):
        path = os.path.join(args.source, name)
        head = name.split("-", 1)[0]
        if not os.path.isfile(path) or not head.isdigit() or not name.lower().endswith((".pdf", ".docx")):
            continue
        doc_id = int(head)
        data = open(path, "rb").read()
        sha = hashlib.sha256(data).hexdigest()

        row = conn.execute("SELECT sha256, version FROM documents WHERE doc_id=%s", (doc_id,)).fetchone()
        if row and row[0] == sha:
            stats["same"] += 1
            print(f"[1а] {name}: без изменений (v{row[1]})")
            continue
        version = 1 if row is None else row[1] + 1
        kind = "new" if row is None else "changed"
        stats[kind] += 1

        obj = f"{doc_id:02d}/v{version}/{name}"
        mc.fput_object(RAW, obj, path)
        conn.execute("""
            INSERT INTO documents (doc_id, file_name, sha256, version, status, updated_at)
            VALUES (%s, %s, %s, %s, 'loaded', now())
            ON CONFLICT (doc_id) DO UPDATE SET file_name=EXCLUDED.file_name, sha256=EXCLUDED.sha256,
                version=EXCLUDED.version, status='loaded', updated_at=now()""",
            (doc_id, name, sha, version))
        print(f"[1а] {name}: {'НОВЫЙ' if kind == 'new' else 'НОВАЯ РЕДАКЦИЯ'} -> v{version}, "
              f"sha256={sha[:12]}…, s3://{RAW}/{obj}")
    print(f"[1а] итог: новых {stats['new']}, изменённых {stats['changed']}, без изменений {stats['same']}")


if __name__ == "__main__":
    main()
