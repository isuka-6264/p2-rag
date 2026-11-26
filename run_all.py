"""Ночной конвейер — то, что на схеме делал бы DAG в Airflow (Airflow не поднимаем: не хватит памяти).
Шаги по порядку: 1а загрузка -> 1б извлечение -> 2-4а индексация -> проверка и публикация.
"""
import subprocess
import sys

for step in ("ingest.py", "extract.py", "index.py", "evaluate.py"):
    print(f"\n===== {step} =====", flush=True)
    rc = subprocess.call([sys.executable, step])
    if rc != 0:
        print(f"шаг {step} упал (код {rc}) — конвейер остановлен")
        sys.exit(rc)
print("\n===== конвейер завершён =====")
