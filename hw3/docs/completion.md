# Выполнение HW3, NLP-вариант

ИСУ: **467715**. Основная часть: **1–3 + 4N**. Выбранный бонус: **B1**.

Основные условия и шаблоны взяты из
[L1st3ner/dl_sem5_hw03_aie](https://github.com/L1st3ner/dl_sem5_hw03_aie/tree/6980984d29c042d187c03c6ae578251653f34b4c),
commit `6980984d29c042d187c03c6ae578251653f34b4c`.
NLP-условия — из выданной папки `hw3_nlp_students`.
HW1/HW2 проверены, дополнительных условий HW3 в них не найдено.

| Пункт | Реализация | Локальная проверка |
|---|---|---|
| 1.1 BPE | `modules/tokenization.py: BPETokenizer` | статистика пар, последовательность слияний, round-trip, OOV, refit, копия словаря |
| 1.2 SMILES | `modules/tokenization.py: SmilesTokenizer` | Br/Cl, скобочные атомы, стереохимия, спецтокены, лексикографический словарь, round-trip |
| 1.3a Sinusoidal PE | `modules/embeddings.py: sinusoidal_positional_encoding` | независимый расчёт по формуле, нечётные размерности, валидация |
| 1.3b Learnable PE | `modules/embeddings.py: LearnablePositionalEmbedding` | градиенты параметров, broadcast по батчу, max_len |
| 1.4 Collate | `modules/embeddings.py: collate_fn` | паддинг и bool-маска по длинам, пустые строки и пустой батч |
| 1.5 Embedding pipeline | `modules/embeddings.py: TokenEmbeddingPipeline` | sqrt(d_model), оба PE, порядок операций, LayerNorm/Identity, неперсистентный буфер |
| 2.1 Scaled dot-product | `modules/attention.py: scaled_dot_product_attention` | численное совпадение с PyTorch, маски, градиенты, полностью закрытые строки |
| 2.2 Multi-head attention | `modules/attention.py: MultiHeadAttention` | self/cross-attention, проекции и число параметров, совпадение с nn.MultiheadAttention |
| 3.1 Encoder block | `modules/transformer.py: TransformerEncoderBlock` | pre-norm, GELU, три Dropout, residual identity, сравнение с PyTorch |
| 3.2 Encoder | `modules/transformer.py: TransformerEncoder` | embedding/layers/final_norm, 2D→3D маска, None, разная глубина, padding invariance |
| 4.1N Text classifier | `modules/text_classifier.py` | pooling mean/cls, пустые маски, формы, градиенты, число параметров |
| 4.2N Pretrained и train | `scripts/train_text.py` | реальные и тестовые DataLoader, заморозка, обучение, воспроизводимость |
| 4.3N Эксперименты | `results/nlp/{scratch,frozen,finetune}/`, `results/nlp/report.md` | 10 эпох без fast; CSV покрывают 2 974 test id; все три порога пройдены |
| B1.1 Метрики дрифта | `bonus/b1_drift/drift_metrics.py` | MMD/median heuristic, cosine, SWD с разными N/M, локальный RNG |
| B1.2 Извлечение | `bonus/b1_drift/embeddings_extractor.py` | mean/cls, eval/no_grad/detach, восстановление режима в finally |
| B1.3 Детектор | `bonus/b1_drift/drift_detector.py` | адаптивный mean+3*population_std, строгий порог, первый индекс, полный обход окон |

Локально: `python -m unittest discover -s tests -v` — **23 теста**.
Артефакты: `python -m scripts.verify_results` — проверка всех четырёх запусков,
включая дополнительный эксперимент frozen_cls.

Бонус B1 по условию не требует обучения и файлов в `results/`.
Раздел 4 CV (ViT/EuroSAT) заменён разделом 4N; бонусы B2–B4 являются
альтернативами B1, а не дополнительными обязательными задачами.
Закрытый автогрейдер преподавателя локально недоступен и не запускался.
