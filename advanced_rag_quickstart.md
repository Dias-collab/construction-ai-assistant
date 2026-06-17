# 🚀 Advanced RAG: Quick Start Guide

## Задание: Улучшить RAG-систему и доказать улучшение на 30%+

---

## 📋 Что нужно сделать

1. ✅ Выбрать метрики для оценки
2. ✅ Создать базовое измерение (baseline)
3. ✅ Улучшить систему
4. ✅ Повторно измерить метрики
5. ✅ Доказать улучшение на 30%+

**Минимум для сдачи:** 70 баллов = улучшение метрики на 30%+

---

## 🎯 Выбранные метрики

### Primary Metric 1: **Precision@3**
- Процент релевантных документов среди топ-3 результатов
- Формула: `(Релевантные в топ-3) / 3`
- **Почему важна:** Эти 3 документа идут в контекст LLM

### Primary Metric 2: **MRR (Mean Reciprocal Rank)**
- Среднее обратной позиции первого релевантного документа
- Формула: `1/позиция_первого_релевантного`
- **Почему важна:** Первый результат критичен для UX

---

## 📁 Структура файлов

Создайте эти файлы в вашем проекте:

```
construction-ai-assistant/
│
├── tests/
│   └── test_queries.json          # 20 тестовых запросов с метками
│
├── scripts/
│   ├── evaluate_rag.py            # Автоматическая оценка метрик
│   ├── query_expansion.py         # Расширение запросов (Enhancement 1)
│   └── enhanced_rag.py            # Улучшенная RAG pipeline
│
├── results/
│   ├── baseline_results.json      # Результаты до улучшений
│   └── enhanced_iteration1_results.json  # После улучшения
│
└── RAG_EVALUATION_REPORT.md       # Итоговый отчёт
```

---

## 🚀 Пошаговая инструкция

### Шаг 1: Подготовка тестовых данных

Создайте файл `tests/test_queries.json` (скопируйте из артефакта "test_queries.json"):

```bash
mkdir tests
# Скопируйте содержимое артефакта в tests/test_queries.json
```

**Что внутри:**
- 20 тестовых запросов
- Для каждого указаны релевантные документы
- Разделены по категориям (standards, materials, calculations, etc.)

---

### Шаг 2: Базовое измерение (Baseline)

Убедитесь что база данных заполнена:

```bash
# Если ещё не заполняли
python scripts/populate_database.py
```

Запустите базовую оценку:

```bash
python scripts/evaluate_rag.py
```

**Результат:**
```
📊 EVALUATION SUMMARY
====================================
Total Queries: 20

🎯 PRIMARY METRICS:
  Precision@3:  0.XXXX
  MRR:          0.XXXX
```

Результаты сохранятся в `results/baseline_metrics.json`

---

### Шаг 3: Реализация улучшений

#### **Enhancement 1: Query Expansion** (расширение запроса)

Создайте файл `scripts/query_expansion.py` (из артефакта).

**Что делает:**
- Добавляет синонимы: "стена" → "несущая конструкция", "кладка"
- Расширяет запрос вариациями
- Усредняет embeddings всех вариаций

**Пример:**
```
Запрос: "Какая толщина стены?"
→ "Какая толщина несущей конструкции?"
→ "Какая толщина кладки?"
→ Усреднить все 3 embedding
```

---

### Шаг 4: Оценка улучшенной системы

Создайте `scripts/enhanced_rag.py` (из артефакта).

Запустите сравнение:

```bash
python scripts/enhanced_rag.py
```

**Результат:**
```
🔬 BASELINE vs ENHANCED COMPARISON

1️⃣ BASELINE (No Query Expansion)
  Precision@3:  0.XXXX
  MRR:          0.XXXX

2️⃣ ENHANCED (With Query Expansion)
  Precision@3:  0.YYYY
  MRR:          0.YYYY

📈 IMPROVEMENT ANALYSIS
  Precision@3: +XX.XX%
  MRR:         +XX.XX%
```

---

### Шаг 5: Заполнение отчёта

Откройте `RAG_EVALUATION_REPORT.md` (из артефакта) и заполните:

#### Раздел 3.2: Baseline Results

Вставьте результаты из шага 2:

```markdown
| Metric | Value |
|--------|-------|
| **Precision@3** | 0.XXXX |
| **MRR** | 0.XXXX |
```

#### Раздел 5.1: Iteration 1 Results

Вставьте результаты сравнения:

```markdown
| Metric | Baseline | After Enhancement | Δ | % Change |
|--------|----------|-------------------|---|----------|
| Precision@3 | 0.XXXX | 0.YYYY | +0.ZZZZ | +XX.XX% |
| MRR | 0.XXXX | 0.YYYY | +0.ZZZZ | +XX.XX% |
```

---

## 📊 Ожидаемые результаты

### Если Query Expansion не дало 30%+:

**Не паникуйте!** Попробуйте дополнительные улучшения:

#### **Enhancement 2: Hybrid Search** (Vector + BM25)

```python
from rank_bm25 import BM25Okapi

# Комбинируйте векторный поиск с ключевым
vector_results = vector_search(query, top_k=10)
bm25_results = bm25_search(query, top_k=10)

# Взвешенная комбинация
final_results = 0.7 * vector + 0.3 * bm25
```

#### **Enhancement 3: Cross-Encoder Re-ranking**

```python
from sentence_transformers import CrossEncoder

reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')

# Переранжируйте топ-10 результатов
scores = reranker.predict([(query, doc) for doc in top_10])
reranked = sort_by_scores(top_10, scores)
```

---

## ✅ Критерии приёмки

### Минимальный проход (70 баллов):

- [ ] Выбрана ценная метрика (Precision@3 или MRR)
- [ ] Измерен baseline
- [ ] Реализовано улучшение
- [ ] Метрика выросла на **30%+**
- [ ] Процесс задокументирован в отчёте

### Высокая оценка (90-100 баллов):

- [ ] Всё выше +
- [ ] Несколько итераций улучшений
- [ ] Качественный анализ почему что работает
- [ ] Хорошая техническая реализация
- [ ] Подробная документация

---

## 💡 Советы

### Как легко получить 30%+ улучшение:

1. **Query Expansion** - обычно даёт +15-25%
2. **Hybrid Search** - добавляет ещё +10-20%
3. **Re-ranking** - финальные +5-10%

**Комбинация всех трёх** почти гарантирует 30%+!

### Если результаты слабые:

1. **Проверьте тестовые метки** - правильно ли указаны relevant_docs?
2. **Добавьте больше синонимов** в query_expansion.py
3. **Улучшите датасет** - больше документов = лучше поиск
4. **Попробуйте другую embedding модель**

---

## 🐛 Решение проблем

### Ошибка: "Collection not found"

```bash
# Заполните базу данных
python scripts/populate_database.py
```

### Ошибка: "Test queries file not found"

```bash
mkdir tests
# Скопируйте test_queries.json из артефакта
```

### Низкий baseline (< 0.3)

Это нормально! Простой векторный поиск не идеален. Главное - показать улучшение.

### Query expansion не помогает

Попробуйте:
- Добавить больше синонимов в словарь
- Использовать другие веса при усреднении embeddings
- Комбинировать с Hybrid Search

---

## 📝 Шаблон отчёта

В отчёте обязательно укажите:

1. **Выбор метрик** - почему именно эти
2. **Baseline результаты** - конкретные цифры
3. **Описание улучшений** - что и как сделали
4. **Результаты после улучшений** - цифры
5. **Анализ** - почему сработало/не сработало
6. **Итоговое улучшение** - % изменения

---

## 🎯 Примерный таймлайн

- **День 1**: Создать test_queries.json, измерить baseline
- **День 2**: Реализовать Query Expansion, оценить
- **День 3**: (если нужно) Добавить Hybrid Search
- **День 4**: (если нужно) Добавить Re-ranking
- **День 5**: Финальная оценка, заполнение отчёта

**Итого:** 3-5 дней на всё задание

---

## 📚 Полезные ресурсы

- **Query Expansion**: https://en.wikipedia.org/wiki/Query_expansion
- **BM25 Algorithm**: https://pypi.org/project/rank-bm25/
- **Cross-Encoders**: https://www.sbert.net/examples/applications/cross-encoder/README.html
- **RAG Evaluation**: https://huggingface.co/blog/rag-evaluation

---

## ✨ Пример успешного отчёта

```markdown
## Iteration 1: Query Expansion

**Implementation**: Added 50+ construction synonyms

**Results**:
- Baseline Precision@3: 0.45
- Enhanced Precision@3: 0.62
- **Improvement: +37.8%** ✅

**Analysis**: 
- Worked best for standards queries (СНиП, ГОСТ)
- Less effective for problem-solving queries
- Recommendation: Combine with keyword search
```

---

**Удачи! При вопросах - пишите!** 🚀
