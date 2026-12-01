# Multilingual text & NLP

`mlpilot.text` works in every language: Hindi, Arabic, Chinese, Japanese, Korean, Russian, Spanish,
Urdu, Persian, Bengali, Tamil, Thai, romanised Hindi (Hinglish) and more. Nothing needs downloading.
Optional packages are used when installed:

- `jieba`, `janome`, `pythainlp`: word segmentation for Chinese, Japanese and Thai.
- `spacy`: POS tags, dependency parses and named entities.
- `sentence-transformers`: neural embeddings.
- `transformers`: sentiment, NER, translation, question answering and fine-tuning.

```bash
pip install "dataspoof-mlpilot[text]"                    # language detection, spelling, profanity
pip install "dataspoof-mlpilot[text,text-multilingual]"  # + CJK / Thai word segmenters
pip install "dataspoof-mlpilot[documents]"               # + PDF and Word files
pip install "dataspoof-mlpilot[text-models]"             # + transformers, sentence-transformers, PEFT (large)
```

```python
from mlpilot import text as mt
```

## Why "any language" needed more than a flag

English-centric tools fail on other scripts in three ways, and all three are handled:

| Problem | Example | What `mlpilot.text` does |
|---|---|---|
| **Vowel signs are dropped.** The usual `\w+` regex treats them as separators. | `अच्छी` → `अच` | Tokens keep combining marks: `अच्छी` stays one word. |
| **There are no spaces between words.** | `这部电影非常好看` becomes one "word" | Uses a segmenter when installed, otherwise character bigrams (`这部 部电 电影 …`), as CJK search engines do. |
| **Accent stripping destroys words.** | Removing every combining mark breaks Hindi and Thai | Accents are only stripped from Latin, Greek and Cyrillic letters. |

The Rust cleaner behind `preprocess_text` also had an emoji range wide enough to delete every
Chinese, Japanese and Korean character. That is fixed.

## The three engines

```python
clean = mt.TextDataEngine().run(df, "review")      # text data engineering
print(clean.summary())                             # quality 69 -> 87/100, what was done

report = mt.NLPIntelligence().analyze(clean.data["review"])   # NLP intelligence
print(report.summary())                            # languages, keywords, topics, entities, summary

models = mt.TextModelEngine(["tfidf", "lsa"]).train(texts, labels)   # text model engineering
print(models.summary()); models.predict(["बहुत खराब फ़िल्म"])
```

Each engine combines the functions below; use them directly for finer control.

## 1. Language and script

```python
mt.detect_language("यह फ़िल्म अच्छी है")      # 'hi'
mt.detect_language("یہ فلم بہت اچھی تھی")     # 'ur'  (Urdu-only letters separate it from Arabic and Persian)
mt.detect_language("yaar ye movie bahut acchi thi")   # 'hi-Latn'  (Hinglish)
mt.detect_language_scored("Это хороший фильм")        # ('ru', 1.0)
mt.detect_script("こんにちは世界")              # 'Japanese'
mt.script_mix("ye movie बहुत अच्छी thi")        # {'Latin': 0.62, 'Devanagari': 0.38}
mt.language_profile(df["review"])             # language distribution of a column
```

Detection combines three signals:

1. **The script, which is exact.** Hangul means Korean, kana means Japanese, and Bengali script means Bengali.
2. **Stopword overlap.** This separates languages that share a script (Latin, Cyrillic, Devanagari, Arabic).
3. **`langdetect`**, when it is installed, as a tie-breaker.

## 2. Normalization

```python
mt.normalize_text(text,
    form="NFKC",            # NFC / NFKC (ligatures, full-width) / NFD / NFKD
    case="lower",           # "casefold" (ß -> ss), "none"; Turkish İ/ı with language="tr"
    strip_accents=False,    # café -> cafe, never touching Indic / Thai vowel signs
    zero_width="safe",      # removes ZWSP / BOM / soft hyphens, keeps ZWJ / ZWNJ (Persian, Indic, emoji)
    html_tags=True, html_entities=True, markdown=False,
    urls="keep", emails="keep", mentions="keep", hashtags="keep", numbers="keep", emoji="keep",
                            # each: "keep" | "remove" | "token" (<url>, <email>, <user>, <num>, <emoji>)
    digits="keep",          # "ascii": ٣ ३ ৩ ๓ -> 3
    max_repeat=3,           # soooooo -> sooo
    punctuation="keep",     # "normalize" (curly quotes, dashes) | "remove" (all Unicode punctuation)
    arabic="standard",      # tashkeel, tatweel, alef forms; "aggressive" also ى->ي, ة->ه
    nukta="canonical",      # one spelling of क़ ख़ ग़ ज़ ड़ ढ़ फ़; "remove"
    chinese=None)           # "t2s" / "s2t" with opencc
mt.normalize_preset(text, "social")    # presets: search, ml, social, display, llm
```

## 3. Tokenization, sentences, stopwords

```python
mt.tokenize("यह एक अच्छी फ़िल्म है", stopwords="hi")   # ['अच्छी', 'फ़िल्म']
mt.tokenize("这部电影", cjk="bigram")                  # ['这部', '部电', '电影']  (jieba words if installed)
mt.split_sentences("这很好。那很坏！")                  # ['这很好。', '那很坏！']   also । ؟ ۔
mt.get_stopwords(["en", "hi"], extra=["film"], remove=["not"])   # 35+ built-in languages
tok = mt.SubwordTokenizer.train(texts, vocab_size=8000)          # BPE, or .pretrained("xlm-roberta-base")
```

## 4. Quality analysis

```python
q = mt.analyze_text_quality(df, "review", label="sentiment")
print(q.summary())          # 0-100 score and issues
q.rows                      # per-text measures
q.flagged("pii", "gibberish")
```

Per text:

- characters, words and sentences
- language and confidence, and script mix
- lexical diversity (MATTR) and repetition
- readability: Flesch / Flesch-Kincaid for English, the localized formulas for es, fr, de, it, pt and
  nl, and a language-neutral score elsewhere
- gibberish (keyboard mashing, encoding garbage) and information density
- toxicity, from a multilingual seed lexicon or your own word list
- PII, truncation and all-caps

Per collection:

- empty texts and exact duplicates
- **near duplicates (MinHash + LSH, any script)**
- boilerplate lines, and a language mix when one language dominates
- **label conflicts:** identical texts with different labels
- **label mismatches:** a cross-validated model disputes the label
- label imbalance

## 5. NLP

```python
mt.extract_keywords(doc, method="yake")       # also "textrank", "tfidf" (vs a corpus); any language
tm = mt.TopicModel(n_topics=8).fit(texts)     # NMF or LDA, NPMI coherence, diversity
mt.summarize(article, sentences=3)            # extractive TextRank; abstractive=True uses mT5
mt.extract_entities(text)                     # EMAIL URL DATE MONEY PERCENT PHONE HASHTAG MENTION
mt.extract_entities(text, backend="rules+spacy")    # + PERSON ORG GPE ... (spaCy model per language)
mt.linguistic_analysis(text)                  # POS, lemma, dependency, noun chunks (spaCy)
```

These tasks use multilingual Hugging Face models by default (`pip install "dataspoof-mlpilot[text-models]"`):

| Function | Task |
|---|---|
| `mt.sentiment`, `mt.emotion` | Sentiment and emotion |
| `mt.zero_shot_classify`, `mt.detect_intent` | Classification and intent, with no training data |
| `mt.nli` | Natural-language inference |
| `mt.translate` | Translation between 200 languages (NLLB) |
| `mt.answer_question` | Question answering |
| `mt.extract_relations` | Relation extraction (mREBEL) |

## 6. Embeddings, search and similarity

```python
enc = mt.TextEncoder("e5")          # multilingual E5; query/passage prefixes added for you
enc = mt.TextEncoder("lsa").fit(texts)   # local, no download; also "hashing", "word2vec", "fasttext"
vectors = enc.encode(texts)         # batched, GPU when available, L2-normalized, cache_dir=... caching
mt.compare_encoders(["lsa", "hashing", "labse"], texts, labels)   # kNN accuracy, silhouette, Recall@10, MRR
mt.reduce_dimensions(vectors, 2, method="umap"); mt.quantize(vectors, "int8")   # or "binary"
mt.SparseEncoder()                  # SPLADE
mt.LateInteractionEncoder()         # ColBERT MaxSim

idx = mt.SearchIndex(docs, method="hybrid")        # bm25 / tfidf / dense / hybrid (RRF)
idx.search("फ़िल्म खराब", k=5); idx.evaluate(queries, relevant)   # Recall@K, MRR, NDCG, MAP
mt.semantic_duplicates(texts, threshold=0.9)       # paraphrases, translations with a multilingual encoder
```

Encoder presets:

| Preset | Model | Languages |
|---|---|---|
| `multilingual-minilm` | Default for `"auto"` | 50+ |
| `labse` | LaBSE | 109 |
| `e5`, `e5-small`, `e5-large` | Multilingual E5 | Multilingual |
| `bge-m3` | BGE-M3 | Multilingual |
| `minilm`, `mpnet`, `bge-small-en` | English models | English |

## 7. Documents and chunking

```python
doc = mt.read_document("report.pdf")       # .txt .md .html .json .csv .pdf .docx; metadata included
mt.segment_document(doc.text)              # headings, paragraphs, lists, tables, code, with section paths
mt.extract_tables(doc.text)                # Markdown / tab tables as DataFrames
mt.chunk_text(doc.text, method="contextual", size=200, overlap=30, title=doc.metadata["title"])
mt.dedupe_documents(texts)                 # near-duplicate documents across a corpus
```

`chunk_text` methods:

| Method | How it splits |
|---|---|
| `fixed` | Fixed-size windows with overlap |
| `sentence` | Whole sentences, packed to the size |
| `paragraph` | Whole paragraphs |
| `recursive` | Paragraphs first, then sentences |
| `hierarchical` | Chunks keep their section path |
| `semantic` | Splits where consecutive sentences stop being similar |
| `contextual` | Each chunk is prefixed with the document title and section |

Sizes count words, or characters for Chinese, Japanese and Thai.

## 8. Models

```python
clf = mt.TextClassifier().fit(texts, labels)                          # multiclass
clf = mt.TextClassifier().fit(texts, [["billing", "urgent"], ...])    # multilabel
clf = mt.TextClassifier(hierarchy_sep="/").fit(texts, ["tech/phones/android", ...])   # hierarchical
clf.metrics_; clf.explain(); clf.save("clf.pkl")

ft = mt.fine_tune(texts, labels, model="multilingual", lora=True)    # XLM-R + LoRA
# shortcuts: bert, roberta, distilbert, deberta, mbert, mdeberta, indic, muril, arabic, chinese, japanese
```

## 9. Metrics

| Task | Metrics |
|---|---|
| Generation | `rouge`, `bleu`, `chrf` (chrF++ with `word_order=2`), `bertscore`. Scored on characters for CJK. |
| Entities | `entity_f1` (exact or partial spans, per type) |
| Classification | `mcc`, `classification_metrics` (multilabel too) |
| Correlation | `spearman` |
| Retrieval | `recall_at_k`, `precision_at_k`, `mrr`, `ndcg_at_k` (graded relevance), `average_precision` |

## 10. Monitoring

```python
mon = mt.TextDriftMonitor(train_texts, reference_confidence=train_probs, topic_model=tm)
print(mon.check(live_texts, current_confidence=live_probs).summary())
```

The monitor checks:

- vocabulary distance and emerging terms
- out-of-vocabulary rate
- language and script distribution
- length (PSI)
- embedding drift (domain-classifier AUC)
- confidence drop
- topic drift
- toxicity increase

## Pipeline steps

| Step | What it does |
|---|---|
| `text_normalize` | Normalizes text columns (every `normalize_text` option, or a preset) |
| `text_language` | Adds `<col>_language` and `<col>_script` |
| `text_features` | Adds numeric quality features: words, readability, diversity and more |
| `text_dedupe` | Drops near-duplicate rows (MinHash; fit only) |
| `text_remove_boilerplate` | Learns repeated lines and removes them |
| `text_filter_language` | Keeps the given languages (fit only) |

`TextEmbeddings` (used by AutoML and `TextPipeline`) now tokenizes every language
(`analyzer="auto"`, or `"char"`). Pipelines saved before this change keep their original tokenizer, so
their vectors don't change.

The older functions are language-aware too:

- `preprocess_text(text, language="hi" | "auto")`
- `detect_language`
- `filter_by_language(keep=[...])`
- `correct_spelling_text(language=...)`: never "corrects" another script into English
- `redact_profanity(words=..., multilingual=True)`
