# HW3 — NLP: Transformer и MASSIVE

Начните с **`hw3_solution.ipynb`**: в нём сохранены выполненные проверки,
результаты экспериментов, графики и разбор ошибок. Для запуска ноутбука
нужна вся папка проекта. Выданный `dl_sem5_hw03_aie_nlp.ipynb` сохранён
как исходный Colab-шаблон; локальный ноутбук не требует GitHub-токена.

## Что реализовано

- `modules/tokenization.py`: BPE и regex-токенизатор SMILES (1.1–1.2).
- `modules/embeddings.py`: динамический padding, bool-маски, синусоидальные
  и обучаемые позиции, TokenEmbeddingPipeline с масштабированием sqrt(d_model) (1.3–1.5).
- `modules/attention.py`: scaled dot-product attention и multi-head self/cross-attention (2.1–2.2).
- `modules/transformer.py`: собственный pre-norm TransformerEncoder из двух блоков.
- `modules/text_classifier.py`: masked mean pooling и TextClassifier.
- `scripts/train_text.py`: collate, DataLoader, pretrained-классификатор,
  заморозка и обучение с AdamW/CosineAnnealingLR.
- `bonus/b1_drift/`: MMD, cosine, sliced Wasserstein, извлечение эмбеддингов
  и оконный детектор с явным/адаптивным порогом (B1.1–B1.3).
- `tests/`: 23 проверки разделов 1–3, NLP-части и бонуса B1 без сетевой загрузки.

Полные условия разделов 1–3 найдены в
[оригинальном репозитории](https://github.com/L1st3ner/dl_sem5_hw03_aie)
и сохранены в `docs/homework.md`; условия бонусов — в `docs/bonus/`.
Сигнатуры и архитектура сверены с ними. Полный список выполненных пунктов
находится в `docs/completion.md`. В NLP-варианте раздел 4N заменяет весь CV-раздел 4,
поэтому обучение ViT/EuroSAT не требуется. Из альтернативных бонусов выбран B1.
Закрытые тесты преподавателя доступны только его CI; локально выполнены собственные
контрактные и численные проверки, включая сравнение MHA и pre-norm блока с PyTorch.

## Реальные результаты

Все запуски: RTX 4060 Laptop GPU, seed 42, 10 эпох, batch size 64,
max_len 64, официальные 11 514 / 2 033 / 2 974 примеров, без `--fast`.

| Режим | Test accuracy | Время обучения |
|---|---:|---:|
| С нуля | 83.09% | 33.0 с |
| Замороженный rubert-tiny2, mean | 83.36% | 17.7 с |
| Полное дообучение rubert-tiny2 | 89.71% | 54.7 с |
| Дополнительно: замороженный rubert-tiny2, CLS | 84.50% | 15.6 с |

Все три обязательных порога пройдены. В каждой папке запуска сохранены
`metrics.json`, `loss_curve.png`, `confusion_matrix.png`, `predictions.csv`.
Подробные ответы — в `results/nlp/report.md`. Веса в сдачу не включены.

## Повторный запуск локально

Проверенное окружение: Python 3.12.10, Windows, CUDA GPU.
Точные версии использованного окружения указаны в `requirements-local.txt`;
выданные файлы requirements сохранены отдельно без изменений.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-local.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m scripts.train_text --model scratch --num-workers 0
.\.venv\Scripts\python.exe -m scripts.train_text --model pretrained --num-workers 0
.\.venv\Scripts\python.exe -m scripts.train_text --model pretrained --unfreeze-backbone --num-workers 0
.\.venv\Scripts\python.exe -m scripts.train_text --model pretrained --pooling cls --num-workers 0
.\.venv\Scripts\python.exe -m scripts.verify_results
```

Для ноутбука выберите kernel этого окружения. По умолчанию он показывает
сохранённые результаты; `RUN_TRAINING=True` повторяет три полных запуска.
Первый запуск требует интернета для скачивания MASSIVE, токенизатора и весов.
`--num-workers 0` выбран для локального Windows и ноутбуков.

Для автоматического выполнения ноутбука через `nbclient` дополнительные
инструменты вынесены в `requirements-dev.txt`. Для обычного запуска ноутбука
и обучения достаточно `requirements-local.txt`.

В `student.json` указан ИСУ **467715** и `chosen_bonus: "b1_drift"`,
согласно структуре найденного исходного шаблона.
