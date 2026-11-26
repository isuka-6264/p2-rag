"""1б. Извлечение текста: PDF -> PyMuPDF, DOCX -> python-docx. Результат — JSON в MinIO clean.

Текст режется на разделы по заголовкам (жирный шрифт в PDF, стиль Heading в DOCX) —
это нужно чанкеру. Нет текстового слоя (скан) -> статус quarantine, дальше не идёт.
"""
import io
import json

from common import CLEAN, MIN_TEXT_CHARS, RAW, minio, pg


def pdf_sections(data):
    import pymupdf
    doc = pymupdf.open(stream=data, filetype="pdf")
    sections, cur = [], {"heading": "", "text": ""}
    for page_no, page in enumerate(doc, start=1):
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                spans = [s for s in line["spans"] if s["text"].strip()]
                if not spans:
                    continue
                text = "".join(s["text"] for s in spans).strip()
                bold = all("Bold" in s["font"] or s["flags"] & 16 for s in spans)
                if bold and spans[0]["size"] >= 11.5:          # заголовок раздела
                    if cur["text"].strip():
                        sections.append(cur)
                    cur = {"heading": text, "text": "", "page": page_no}
                else:
                    cur.setdefault("page", page_no)
                    cur["text"] += text + " "
    if cur["text"].strip():
        sections.append(cur)
    return sections


def docx_sections(data):
    from docx import Document
    sections, cur = [], {"heading": "", "text": ""}
    for p in Document(io.BytesIO(data)).paragraphs:
        if not p.text.strip():
            continue
        if p.style.name.startswith(("Heading", "Title")):
            if cur["text"].strip():
                sections.append(cur)
            cur = {"heading": p.text.strip(), "text": ""}
        else:
            cur["text"] += p.text.strip() + "\n"
    if cur["text"].strip():
        sections.append(cur)
    return sections


def main():
    conn, mc = pg(), minio()
    rows = conn.execute("SELECT doc_id, file_name, version FROM documents WHERE status='loaded' ORDER BY doc_id").fetchall()
    if not rows:
        print("[1б] нечего извлекать (нет документов со статусом loaded)")
    for doc_id, name, version in rows:
        data = mc.get_object(RAW, f"{doc_id:02d}/v{version}/{name}").read()
        sections = pdf_sections(data) if name.lower().endswith(".pdf") else docx_sections(data)
        chars = sum(len(s["text"]) for s in sections)
        if chars < MIN_TEXT_CHARS:
            conn.execute("UPDATE documents SET status='quarantine', updated_at=now() WHERE doc_id=%s", (doc_id,))
            print(f"[1б] {name}: текста нет ({chars} симв.) -> КАРАНТИН (скан, нужен OCR или ручная проверка)")
            continue
        # раздел без заголовка в начале — шапка документа (название организации): в индекс не берём
        sections = [s for s in sections if s["heading"] or len(s["text"]) > 200]
        title = next((s["heading"] for s in sections if s["heading"]), name)
        payload = json.dumps({"doc_id": doc_id, "version": version, "file_name": name,
                              "title": title, "sections": sections}, ensure_ascii=False).encode("utf-8")
        mc.put_object(CLEAN, f"{doc_id:02d}/v{version}.json", io.BytesIO(payload), len(payload),
                      content_type="application/json")
        conn.execute("UPDATE documents SET status='extracted', updated_at=now() WHERE doc_id=%s", (doc_id,))
        print(f"[1б] {name}: {len(sections)} разделов, {chars} симв. -> s3://{CLEAN}/{doc_id:02d}/v{version}.json")


if __name__ == "__main__":
    main()
