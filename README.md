# MedGraphRAG

GraphRAG по клиническим рекомендациям Минздрава РФ: сопоставление лекарств с МНН/АТХ и проверка связей противопоказаний и взаимодействий.

## Установка

Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Проверка назначения в браузере

Запусти локальную Neo4j с загруженными МКБ-10, ГРЛС и клиническими связями.
Приложение использует параметры Neo4j из `.env`. Порядок загрузки описан в
[документации чекера](docs/prescription_checker.md).

Из корня проекта запусти Streamlit:

```bash
python -m streamlit run src/ui/app.py --server.address 127.0.0.1
```

После обновления кода перезапусти Streamlit, чтобы загрузить изменения сценария LangGraph.

Списки показывают препараты и диагнозы с доступными чекеру связями в Neo4j.
После выбора препарата доступны его известные пары и связанные диагнозы.
Другое название или код можно ввести вручную и нажать Enter.
Для контрольного примера укажи `апиксабан` и
`I05.0`, используя выгрузку `auto_checked_relations.json` из описанного
импорта. Для проверки взаимодействий выбери `бозентан` и `варфарин` и оставь
поле диагнозов пустым. По кнопке «Проверить назначения» LangGraph проверит
уникальные пары препаратов. Если есть диагнозы, он также проверит каждую
пару «препарат — диагноз». Результаты с цитатами и условиями появляются в
блоке «Результаты проверки». Те же проверки доступны через CLI:

```bash
python -m src.graph.prescription_cli --include-auto-checked drug-disease --drug апиксабан --icd10 I05.0
python -m src.graph.prescription_cli --include-auto-checked drug-drug --first бозентан --second варфарин
```

## ГРЛС

Загрузить выборку Д/П с проверкой покрытия и обработать последний snapshot:

```bash
python -m src.nlp.grls_active --delay 1
python -m src.nlp.grls_etl --repair-mojibake --mapped-only
```

- `data/raw/grls/` — исходные JSON и manifest.
- `data/processed/grls_normalized.parquet` — заполненные связи: `trade_name_norm`, `inn_norm`, `atx_code` (список кодов).
- `data/processed/grls_normalized_records.parquet` — регистрационные записи и происхождение.
- `data/processed/grls_normalized_report.json` — статистика обработки.

Полнота проверяется для Д/П относительно API. Исходные JSON не изменяются; выгрузки и локальная конфигурация не включаются в Git.

Проверить и загрузить уникальный normalized-справочник в Neo4j:

```bash
python -m src.graph.grls_loader --dry-run
python -m src.graph.grls_loader --batch-size 1000
```

Подключение использует `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD` из локального
`.env`. Повторный импорт не создаёт дубликаты; МНН и АТХ привязаны к уникальной
связи справочника, без неподтверждённых пар между кодами. Одна связь из поискового
Parquet соответствует одному `GRLSDrug`. Подробные регистрационные источники
импортируются отдельно с `--records`; просмотр источников — `search_records`.
Схема, происхождение и поиск — в [документации графа ГРЛС](docs/grls_graph.md).

## PDF клинических рекомендаций

Скачать PDF по сохранённому манифесту (для пробного запуска — первые три):

```bash
python -m src.nlp.downloader --limit 3
python -m src.nlp.downloader
```

По умолчанию используется `data/processed/cr_manifest.json`, файлы сохраняются в
`data/raw/guidelines/pdf/<CodeVersion>.pdf`. API ожидает `CodeVersion` (например,
`1078_1`), а не внутренний `Id` записи. Допускается манифест с полями `Code` и
`Version`. Уже скачанные PDF пропускаются после проверки сигнатуры и конца файла.
Ответы HTML, в том числе ошибки IIS с HTTP 200, не сохраняются как PDF.
При ошибках процесс возвращает ненулевой код; повторный запуск доскачивает оставшееся.
Пути и паузу можно задать через `--manifest`, `--output-dir`, `--delay`.

## Извлечение клинических утверждений

Извлечение утверждений через Instructor и Pydantic, проверка цитат
и сопоставление лекарств с ГРЛС описаны в
[clinical_extraction.md](docs/clinical_extraction.md).

Извлечение по умолчанию работает через Ollama с `gemma4:12b`.
Загрузка модели: `ollama pull gemma4:12b`; настройки — в `.env.example`.
Оценка ответов на размеченной выборке: `python -m src.nlp.clinical_evaluation`.

Последовательный батч по подготовленным страницам:

```bash
python -m src.nlp.clinical_batch --dry-run
python -m src.nlp.clinical_batch --limit 5 --output-dir data/processed/clinical_batches/first
python -m src.nlp.clinical_batch --output-dir data/processed/clinical_batches/full
```

Продолжение запуска: добавьте `--resume` с тем же `--output-dir` и теми же
параметрами выборки; для повторения ошибочных страниц добавьте `--retry-errors`.
Результаты страниц и сводка сохраняются по ходу обработки.
Формат файлов и ограничения описаны в [clinical_extraction.md](docs/clinical_extraction.md).

Небольшая выборка для ручной проверки описана в
[clinical_reference.md](docs/clinical_reference.md).
### Извлечение текста и таблиц

Запуск из корня проекта после скачивания PDF:

```bash
python -m src.nlp.cr_pipeline --workers 4 --tessdata data/models/tessdata
```

`--workers` задаёт число процессов (по умолчанию 1, минимум 1). Каждый процесс
обрабатывает PDF целиком; главный процесс собирает результаты и записывает Parquet.
Пул создаётся, когда есть несколько документов и `--workers` больше 1.

Страницы с текстовым слоем обрабатываются напрямую. Для страниц без текста
автоматически выполняется OCR через встроенный в PyMuPDF Tesseract: `rus+eng`,
300 DPI. Исходные PDF не изменяются. Нужны языковые модели; отдельный Python-пакет
для OCR не требуется. Скачать модели из официального репозитория Tesseract:

```bash
mkdir -p data/models/tessdata
curl -fL https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/main/rus.traineddata -o data/models/tessdata/rus.traineddata
curl -fL https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/main/eng.traineddata -o data/models/tessdata/eng.traineddata
```

Папку моделей можно указать через `--tessdata` или переменную `TESSDATA_PREFIX`.
Без этих настроек PyMuPDF попробует найти установленный Tesseract.
`--no-ocr` отключает распознавание и позволяет запускать извлечение без моделей.
Подробности: [OCR в PyMuPDF](https://pymupdf.readthedocs.io/en/latest/faq.html).

Результаты в `data/processed/` (повторный запуск перезаписывает файлы):

- `cr_pages.parquet`: одна строка на страницу, текст в `text`; `text_source` —
  `native`, `ocr` или `empty`; `ocr_attempted` и `ocr_error` — попытка OCR и её ошибка.
- `cr_extraction_report.parquet`: статус документа, число страниц и пустых страниц
  после OCR; `ocr_pages` — число попыток OCR (включая пустые результаты и ошибки),
  `ocr_failed_pages` — число ошибок, `ocr_messages` — сообщения с номерами страниц.
  Статус `partial` означает, что текст получен частично и есть ошибки OCR;
  `error` — текст не получен из-за ошибки, `empty` — текста нет без ошибок OCR.
  Пустой результат OCR сам по себе не считается ошибкой.
- `cr_tables.parquet`: таблицы и причины, по которым их не удалось извлечь.

OCR запускается только на полностью лишённых текста страницах: сканы на странице
с уже существующим текстом не распознаются. OCR не сохраняет надёжно жирное
начертание, поэтому текущий поиск заголовков на сканах ограничен. Извлечение
структуры таблиц из изображений не реализовано; найденные OCR подписи могут
попасть в отчёт таблиц со статусом `unprocessed`. Ошибки распознавания возможны,
в том числе в числах и дозировках; важные фрагменты нужно сверять с PDF.

## Тесты

```bash
python -m pytest -q
```

Основные тесты используют мокированный HTTP. Архитектура и правила разработки — в [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md).
