"""Multilingual text: data engineering, NLP intelligence and text model engineering.

Every function works for any language - Hindi, Arabic, Chinese, Japanese, Russian, Spanish, Urdu,
Bengali, Tamil, Thai, Hinglish and more - with no downloads; optional packages (spaCy, jieba,
sentence-transformers, transformers) are used when installed.

Three engines (see ``mlpilot.text.engines``)::

    from mlpilot import text as mt
    clean = mt.TextDataEngine().run(df, "review")          # normalize, dedupe, language, quality
    report = mt.NLPIntelligence().analyze(clean.data["review"])   # keywords, topics, entities, summary
    models = mt.TextModelEngine().train(texts, labels)     # compare classifiers, keep the best

Building blocks
---------------
language    detect_language, detect_language_scored, detect_script, script_mix, language_profile
normalize   normalize_text (NFC/NFKC, accents, zero-width, HTML, Markdown, URLs, emoji, Arabic, Indic, CJK)
tokenize    tokenize, split_sentences, char_ngrams, count_tokens, SubwordTokenizer
stopwords   get_stopwords (35+ languages, configurable)
quality     analyze_text_quality, text_stats, readability, gibberish_score, near_duplicate_groups,
            boilerplate_lines, label_consistency
nlp         extract_keywords, TopicModel, summarize, extract_entities, linguistic_analysis, vocabulary
transformer sentiment, emotion, zero_shot_classify, detect_intent, nli, translate, answer_question,
            extract_relations (Hugging Face, multilingual defaults)
embeddings  TextEncoder, SparseEncoder (SPLADE), LateInteractionEncoder (ColBERT), reduce_dimensions,
            quantize, evaluate_embeddings, compare_encoders, embedding_drift
search      SearchIndex (BM25 / TF-IDF / dense / hybrid), similarity, semantic_duplicates
documents   read_document, read_documents, segment_document, extract_tables, chunk_text, dedupe_documents
models      TextClassifier (multiclass, multilabel, hierarchical), fine_tune (BERT ... XLM-R, LoRA)
metrics     rouge, bleu, chrf, bertscore, entity_f1, mcc, spearman, recall_at_k, mrr, ndcg_at_k
monitor     TextDriftMonitor, text_drift
"""

from . import steps as _steps  # noqa: F401  (registers the pipeline steps)
from .classify import TextClassifier
from .documents import (Document, chunk_frame, chunk_text, dedupe_documents, document_metadata, extract_tables,
                        html_to_text, read_document, read_documents, segment_document)
from .embeddings import (PRESETS as ENCODER_PRESETS, LateInteractionEncoder, SparseEncoder, TextEncoder,
                         compare_encoders, embedding_drift, evaluate_embeddings, normalize_vectors, quantize,
                         reduce_dimensions)
from .engines import NLPIntelligence, TextDataEngine, TextModelEngine
from .finetune import FineTunedTextModel, fine_tune
from .language import (LANGUAGES, detect_language, detect_language_scored, detect_script, dominant_language,
                       language_info, language_profile, script_mix, script_profile)
from .metrics import (average_precision, bertscore, bleu, chrf, classification_metrics, entity_f1, mcc, mrr,
                      ndcg_at_k, precision_at_k, recall_at_k, rouge, spearman)
from .monitor import TextDriftMonitor, js_divergence, psi, text_drift
from .nlp import (TopicModel, entities_frame, extract_entities, extract_keywords, keywords_frame,
                  linguistic_analysis, noun_chunks, summarize, topic_drift, vocabulary)
from .normalize import PRESETS as NORMALIZE_PRESETS, normalize_preset, normalize_text, normalize_texts
from .quality import (TextQualityReport, analyze_text_quality, boilerplate_lines, gibberish_score,
                      label_consistency, lexical_diversity, minhash_signatures, near_duplicate_groups,
                      readability, remove_boilerplate, repetition_ratio, text_stats, toxicity_score)
from .search import SearchIndex, semantic_duplicates, similarity
from .stopwords import LANGUAGES_WITH_STOPWORDS, get_stopwords
from .tokenize import (SubwordTokenizer, char_ngrams, count_tokens, graphemes, split_paragraphs, split_sentences,
                       tokenize)
from .transformers_tasks import (answer_question, detect_intent, emotion, extract_relations, nli, sentiment,
                                 translate, zero_shot_classify)
from .vectorize import char_vectorizer, multilingual_vectorizer, word_vectorizer

__all__ = [n for n in dir() if not n.startswith("_")]
