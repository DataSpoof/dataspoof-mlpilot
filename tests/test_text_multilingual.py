"""Multilingual text: Hindi, Arabic, Chinese, Japanese, Korean, Russian, Spanish, Urdu, Persian, Thai ..."""

import importlib.util

import numpy as np
import polars as pl
import pytest

import mlpilot.text as mt
from mlpilot import Pipeline

POS = {
    "hi": ["यह फ़िल्म बहुत अच्छी है, मुझे बहुत पसंद आई।", "शानदार अभिनय और बेहतरीन कहानी।", "मैं इसे फिर से देखूँगा, बहुत मज़ेदार।"],
    "ar": ["هذا الفيلم رائع جداً وأنصح بمشاهدته.", "تمثيل ممتاز وقصة جميلة.", "أحببت هذا الفيلم كثيراً."],
    "zh": ["这部电影非常好看，我很喜欢。", "演员的表演非常精彩。", "故事情节很感人，推荐大家去看。"],
    "en": ["This movie was wonderful, I loved it.", "Great acting and a beautiful story.", "I would watch it again, so much fun."],
}
NEG = {
    "hi": ["यह फ़िल्म बहुत खराब है, समय की बर्बादी।", "बेकार कहानी और कमज़ोर अभिनय।", "मुझे यह बिल्कुल पसंद नहीं आई।"],
    "ar": ["هذا الفيلم سيء جداً ومضيعة للوقت.", "تمثيل ضعيف وقصة مملة.", "لم يعجبني هذا الفيلم أبداً."],
    "zh": ["这部电影太难看了，浪费时间。", "演员的表演很差劲。", "故事情节无聊，不推荐。"],
    "en": ["This movie was terrible, a waste of time.", "Weak acting and a boring story.", "I did not like it at all."],
}


@pytest.fixture(scope="module")
def corpus():
    texts, labels = [], []
    for rep in range(5):
        for lang in POS:
            for t in POS[lang]:
                texts.append(t if rep == 0 else f"{t} ({rep})")
                labels.append("positive")
            for t in NEG[lang]:
                texts.append(t if rep == 0 else f"{t} ({rep})")
                labels.append("negative")
    return texts, labels


# ── language and script ──────────────────────────────────────────────────────

@pytest.mark.parametrize("text,lang", [
    ("यह एक अच्छी फ़िल्म है", "hi"), ("هذا فيلم رائع جداً", "ar"), ("这部电影非常好看", "zh"),
    ("この映画はとても面白かった", "ja"), ("이 영화 정말 재미있어요", "ko"), ("Это очень хороший фильм", "ru"),
    ("Película muy buena, me encantó", "es"), ("Ce film est vraiment très bien", "fr"),
    ("Dieser Film ist wirklich sehr gut", "de"), ("این فیلم خیلی خوب بود", "fa"), ("یہ فلم بہت اچھی تھی", "ur"),
    ("ภาพยนตร์เรื่องนี้ดีมาก", "th"), ("এই সিনেমাটি খুব ভালো", "bn"), ("இந்த படம் மிகவும் நல்லது", "ta"),
    ("Bu film gerçekten çok güzel ve ben bunu sevdim", "tr"), ("Phim này rất hay và tôi rất thích", "vi"),
    ("yaar ye movie bahut acchi thi", "hi-Latn"), ("Цей фільм дуже гарний і я його люблю", "uk"),
    ("The movie was great and I liked it", "en"),
])
def test_detect_language(text, lang):
    assert mt.detect_language(text) == lang


def test_scripts_and_profiles():
    assert mt.detect_script("नमस्ते दुनिया") == "Devanagari"
    assert mt.detect_script("مرحبا") == "Arabic"
    assert mt.detect_script("こんにちは世界") == "Japanese"
    assert mt.detect_script("") is None
    mix = mt.script_mix("ye movie बहुत अच्छी thi")
    assert set(mix) == {"Latin", "Devanagari"}
    prof = mt.language_profile(["नमस्ते", "مرحبا بكم", "你好世界", "hello there my friend"])
    assert set(prof["language"]) == {"hi", "ar", "zh", "en"}
    assert mt.script_profile(["ye movie बहुत अच्छी thi", "hello"])["mixed"] == 0.5
    assert mt.language_info("ar")["rtl"] and not mt.language_info("ja")["spaces"]
    assert mt.detect_language_scored("")[0] == "und"


# ── tokenization ─────────────────────────────────────────────────────────────

def test_tokenize_keeps_combining_marks_and_splits_cjk():
    assert mt.tokenize("यह एक अच्छी फ़िल्म है") == ["यह", "एक", "अच्छी", "फ़िल्म", "है"]
    assert mt.tokenize("هذا فيلمٌ رائعٌ") == ["هذا", "فيلمٌ", "رائعٌ"]
    zh = mt.tokenize("这部电影", cjk="bigram")
    assert zh == ["这部", "部电", "电影"]
    assert mt.tokenize("这部电影", cjk="char") == ["这", "部", "电", "影"]
    assert mt.tokenize("iPhone是好手机", cjk="bigram")[0] == "iphone"
    thai = mt.tokenize("ภาพยนตร์", cjk="char")
    assert "".join(thai) == "ภาพยนตร์" and all(not t[0] in "ัิี็่้์" for t in thai)
    assert mt.tokenize("This is a test", stopwords="en") == ["test"]
    assert mt.tokenize("यह एक अच्छी फ़िल्म है", stopwords="hi") == ["अच्छी", "फ़िल्म"]
    assert mt.count_tokens("这部电影非常好看") == 8 and mt.count_tokens("one two three") == 3
    assert "ab" in mt.char_ngrams("abc", 2)


def test_custom_segmenter_and_missing_segmenter():
    assert mt.tokenize("电影好看", segmenter=lambda s: ["电影", "好看"]) == ["电影", "好看"]
    if importlib.util.find_spec("jieba") is None:
        with pytest.raises(ImportError, match="jieba"):
            mt.tokenize("电影好看", cjk="segment")


def test_sentences():
    assert mt.split_sentences("यह अच्छा है। वह बुरा है।") == ["यह अच्छा है।", "वह बुरा है।"]
    assert mt.split_sentences("这很好。那很坏！真的吗？") == ["这很好。", "那很坏！", "真的吗？"]
    assert mt.split_sentences("هل هذا جيد؟ نعم.") == ["هل هذا جيد؟", "نعم."]
    assert mt.split_sentences("Dr. Smith arrived. He sat down.") == ["Dr. Smith arrived.", "He sat down."]
    assert mt.split_paragraphs("a\n\nb") == ["a", "b"]


def test_subword_tokenizer(tmp_path, corpus):
    tok = mt.SubwordTokenizer.train(corpus[0], vocab_size=300)
    pieces = tok.tokenize("शानदार wonderful")
    assert "".join(pieces).replace("</w>", "") == "शानदारwonderful"
    path = tok.save(tmp_path / "bpe.json")
    assert mt.SubwordTokenizer.load(path).encode("शानदार") == tok.encode("शानदार")


# ── normalization ────────────────────────────────────────────────────────────

def test_normalize_options():
    n = mt.normalize_text
    assert n("Ｈｅｌｌｏ ﬁne") == "hello fine"                         # NFKC: full-width, ligatures
    assert n("café", strip_accents=True) == "cafe"
    assert n("अच्छी", strip_accents=True) == "अच्छी"                   # Indic vowel signs are not accents
    assert n("a​b﻿") == "ab"
    assert n("می‌خواهم") == "می‌خواهم"                     # ZWNJ kept for Persian
    assert n("<p>Tom &amp; Jerry</p>") == "tom & jerry"
    assert n("**bold** [link](http://x.com) `code`", markdown=True) == "bold link code"
    assert n("see https://x.com now", urls="token") == "see <url> now"
    assert n("mail a@b.co", emails="remove") == "mail"
    assert n("hi @bob #Fun", mentions="token", hashtags="text") == "hi <user> fun"
    assert n("great 😀😀!", emoji="token") == "great <emoji> !"
    assert n("٣٤ १२ ๓", digits="ascii") == "34 12 3"
    assert n("soooooo good!!!!!") == "sooo good!!!"
    assert n("“quote” — done…", punctuation="normalize") == '"quote" - done...'
    assert n("नमस्ते। ¿Qué? 你好。", punctuation="remove") == "नमस्ते qué 你好"
    assert n("İSTANBUL", language="tr") == "istanbul"
    assert n("Straße", case="casefold") == "strasse"
    assert n("Keep Case", case="none") == "Keep Case"


def test_normalize_arabic_and_hindi():
    assert mt.normalize_text("فيلمٌ رائعٌ جداً أَحمد إِسلام آمن ـــ") == "فيلم رائع جدا احمد اسلام امن"
    assert mt.normalize_text("مدرسة على", arabic="aggressive") == "مدرسه علي"
    assert mt.normalize_text("كتاب", language="fa", arabic="aggressive") == "کتاب"
    composed, decomposed = "क़", "क़"                      # क़ two ways
    assert mt.normalize_text(composed) == mt.normalize_text(decomposed)
    assert mt.normalize_text("फ़िल्म", nukta="remove") == "फिल्म"
    assert mt.normalize_preset("Hi @bob https://x.com 😀", "social") == "hi <user> <url> <emoji>"
    with pytest.raises(ValueError):
        mt.normalize_preset("x", "nope")


def test_stopwords():
    assert "the" in mt.get_stopwords("en") and "का" in mt.get_stopwords("hi") and "的" in mt.get_stopwords("zh")
    both = mt.get_stopwords(["en", "ar"], extra=["foo"], remove=["not"])
    assert "في" in both and "foo" in both and "not" not in both
    assert mt.get_stopwords("hi-Latn") >= {"hai", "nahi"}
    assert len(mt.LANGUAGES_WITH_STOPWORDS) >= 35


# ── quality ──────────────────────────────────────────────────────────────────

def test_quality_report(corpus):
    texts, labels = corpus
    df = pl.DataFrame({"review": texts + ["", "asdfghjkl qwerty zxcvb", "Call +91 98765 43210 or a@b.com", texts[0]],
                       "label": labels + ["negative", "negative", "positive", "negative"]})
    q = mt.analyze_text_quality(df, "review", label="label")
    kinds = {i.kind for i in q.issues}
    assert {"empty_text", "gibberish", "pii", "exact_duplicates", "near_duplicates", "label_conflict"} <= kinds
    assert set(q.flagged("label_conflict")["row"]) == {0, df.height - 1}
    assert 0 <= q.score < 100 and q.languages.height == 4
    assert "Text quality" in q.summary() and q.flagged("pii").height == 1
    assert q.to_dict()["n_texts"] == df.height
    assert set(q.rows.columns) >= {"words", "language", "gibberish", "readability", "lexical_diversity"}


def test_quality_measures():
    assert mt.gibberish_score("asdfghjkl qwerty") > 0.6
    for natural in ("यह फ़िल्म बहुत अच्छी है", "这部电影非常好看", "هذا فيلم رائع", "The movie was really good"):
        assert mt.gibberish_score(natural) < 0.3
    en = mt.readability("The cat sat on the mat. It was happy.", "en")
    assert "flesch" in en and "fk_grade" in en and 0 <= en["ease"] <= 100
    assert "flesch" not in mt.readability("यह एक अच्छा साल था।", "hi")
    assert mt.repetition_ratio("a b c a b c a b c a b c".split()) > 0.5
    assert mt.lexical_diversity(["a", "b", "c"]) == 1.0
    assert mt.toxicity_score("you are an idiot") > 0 and mt.toxicity_score("तुम बेवकूफ हो") > 0
    assert mt.toxicity_score("你是傻逼") > 0 and mt.toxicity_score("nice day") == 0
    s = mt.text_stats("This is a long text that keeps going and going without any final punctuation at all here")
    assert s["truncated"] and s["language"] == "en"


def test_near_duplicates_and_boilerplate():
    texts = ["这部电影非常好看我很喜欢", "这部电影非常好看我很喜欢！", "完全不同的文本内容", "यह फ़िल्म बहुत अच्छी है",
             "यह फ़िल्म बहुत अच्छी है!"]
    groups = mt.near_duplicate_groups(texts, threshold=0.7)
    assert [0, 1] in groups and [3, 4] in groups
    docs = [f"Story {i} body text.\nSent from my phone - unsubscribe here" for i in range(10)]
    lines = mt.boilerplate_lines(docs)
    assert lines and "unsubscribe" in lines[0][0]
    assert all("unsubscribe" not in d for d in mt.remove_boilerplate(docs))
    sig = mt.minhash_signatures(["abc def", ""], num_perm=16)
    assert sig.shape == (2, 16)


def test_label_consistency(corpus):
    texts, labels = corpus
    bad = mt.label_consistency(texts + ["शानदार अभिनय और बेहतरीन कहानी।"], labels + ["negative"])
    assert len(texts) in bad["row"].to_list()


# ── NLP ──────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("lang,expect", [("en", "acting"), ("hi", "अभिनय"), ("ar", "الفيلم"), ("zh", "演员")])
def test_keywords_every_language(lang, expect):
    doc = " ".join(POS[lang] + NEG[lang])
    for method in ("yake", "textrank"):
        kws = [k for k, _ in mt.extract_keywords(doc, top_k=8, method=method)]
        assert any(expect in k for k in kws), (method, kws)
    if lang == "zh":
        assert all(len(k) <= 4 for k in kws)                            # no glued bigram garbage
    tf = mt.extract_keywords(doc, method="tfidf", corpus=[" ".join(POS["en"])])
    assert tf


def test_japanese_keywords_without_segmenter():
    kws = [k for k, _ in mt.extract_keywords("この映画はとても面白かった。俳優の演技も素晴らしかった。この映画をもう一度見たい。")]
    assert "映画" in kws and "演技" in kws


def test_topics_summary_entities(corpus):
    texts, _ = corpus
    tm = mt.TopicModel(n_topics=4).fit(texts)
    words = [w for t in tm.topics() for w in t]
    assert not any(w.isdigit() for w in words) and "的" not in words
    assert -1 <= tm.coherence <= 1 and 0 < tm.diversity <= 1
    assert tm.transform(texts[:3]).shape == (3, len(tm.topics()))
    assert "topics" in tm.summary() and tm.topics_frame().height == len(tm.topics())
    lda = mt.TopicModel(n_topics=3, method="lda").fit(texts)
    assert len(lda.assign(texts[:2])) == 2
    assert mt.topic_drift(tm, texts[:30], texts[30:])["js_distance"] >= 0
    hi = " ".join(POS["hi"] + NEG["hi"])
    summary = mt.summarize(hi, sentences=2)
    assert summary.count("।") == 2
    zh = mt.summarize("".join(POS["zh"]), sentences=1)
    assert zh in POS["zh"]
    ents = mt.extract_entities("Pay ₹5,000 by 12/05/2024 to raj@example.com or call +91 98765 43210; 20% off "
                               "#Diwali @shop https://x.in/a 2024年5月12日")
    labels = [e["label"] for e in ents]
    assert labels.count("DATE") == 2 and {"MONEY", "EMAIL", "PHONE", "PERCENT", "HASHTAG", "MENTION", "URL"} <= set(labels)
    assert mt.entities_frame(["a@b.com", "no entities"]).height == 1
    assert mt.vocabulary(texts, top=5).height == 5


def test_spacy_backend_when_available():
    pytest.importorskip("spacy")
    import spacy
    if not spacy.util.get_installed_models():
        pytest.skip("no spaCy model installed")
    ents = mt.extract_entities("Apple is buying a London startup for $1 billion.", backend="rules+spacy", language="en")
    assert len({(e["start"], e["end"], e["label"]) for e in ents}) == len(ents)
    assert {"ORG", "MONEY"} <= {e["label"] for e in ents}
    table = mt.linguistic_analysis("Apple is looking at buying a startup.", language="en")
    assert {"pos", "lemma", "dep", "head", "noun_chunk"} <= set(table.columns)
    assert "Apple" in mt.noun_chunks("Apple is looking at buying a startup.", language="en")


def test_transformer_tasks_need_transformers():
    if importlib.util.find_spec("transformers") is not None:
        pytest.skip("transformers installed: covered by integration runs")
    for call in (lambda: mt.sentiment("x"), lambda: mt.translate("नमस्ते"), lambda: mt.zero_shot_classify("x", ["a"]),
                 lambda: mt.summarize("a. b. c.", abstractive=True), lambda: mt.fine_tune(["a"], ["b"]),
                 lambda: mt.SubwordTokenizer.pretrained()):
        with pytest.raises(ImportError, match="transformers"):
            call()
    from mlpilot.text.transformers_tasks import _parse_rebel
    assert _parse_rebel("<triplet> Paris <subj> France <obj> capital of") == [("Paris", "capital of", "France")]


# ── search, embeddings, metrics ──────────────────────────────────────────────

def test_search_and_similarity(corpus):
    texts, _ = corpus
    for method in ("bm25", "tfidf", "dense"):
        idx = mt.SearchIndex(texts, method=method, encoder=mt.TextEncoder("lsa", dim=16) if method == "dense" else None)
        top = idx.search("फ़िल्म खराब", 3)
        assert top and "खराब" in texts[top[0][0]], method
    idx = mt.SearchIndex(texts, method="bm25")
    rel = [[i for i, t in enumerate(texts) if "खराब" in t], [i for i, t in enumerate(texts) if "好看" in t]]
    scores = idx.evaluate(["फ़िल्म खराब", "电影 好看"], rel, k=5)
    assert scores["mrr"] == 1.0 and scores["recall@5"] > 0
    assert idx.search_frame("电影", 2).height == 2
    assert mt.similarity("यह फ़िल्म बहुत अच्छी है", "यह फ़िल्म अच्छी है") > 0.5
    assert mt.similarity("abc", "xyz", method="jaccard") == 0.0
    assert mt.similarity("这部电影", "这部电影", method="chars") == 1.0
    dups = mt.semantic_duplicates(texts[:24] + texts[:2], threshold=0.99, encoder="lsa")
    assert dups.height >= 2


def test_encoders_and_embedding_tools(corpus, tmp_path):
    texts, labels = corpus
    enc = mt.TextEncoder("lsa", dim=16).fit(texts)
    v = enc.encode(texts)
    assert v.shape == (len(texts), 16) and np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-6)
    assert enc.encode("एक").shape == (16,)
    ev = mt.evaluate_embeddings(v, labels)
    assert ev["knn_accuracy"] > 0.8 and "uniformity" in ev and "effective_dim" in ev
    board = mt.compare_encoders({"lsa": enc, "hashing": mt.TextEncoder("hashing", dim=256)}, texts, labels,
                                queries=["फ़िल्म खराब"], relevant=[[i for i, t in enumerate(texts) if "खराब" in t]])
    assert board.height == 2 and "mrr" in board.columns
    assert mt.reduce_dimensions(v, 2).shape == (len(texts), 2)
    assert mt.reduce_dimensions(v, 2, method="svd").shape == (len(texts), 2)
    q, params = mt.quantize(v, "int8")
    assert q.dtype == np.int8
    assert mt.quantize(v, "binary")[0].shape == (len(texts), 2)
    drift = mt.embedding_drift(v[:30], v[30:])
    assert set(drift) == {"centroid_distance", "mmd", "domain_auc", "drift"}
    with pytest.raises(RuntimeError, match="fit"):
        mt.TextEncoder("lsa").encode(["x"])
    if importlib.util.find_spec("sentence_transformers") is None:
        with pytest.raises(ImportError, match="sentence-transformers"):
            mt.TextEncoder("labse").encode(["x"])
        assert mt.TextEncoder("auto").model == "lsa"


def test_metrics():
    r = mt.rouge("the cat sat on the mat", "the cat is on the mat")
    assert r["rouge1"]["f1"] == pytest.approx(0.8333, abs=1e-3)
    assert mt.rouge("这部电影非常好看", "这部电影很好看")["rougeL"]["f1"] > 0.7     # character-level for CJK
    assert mt.bleu(["the cat sat on the mat"], ["the cat sat on the mat"]) == 100.0
    assert 0 < mt.bleu(["the cat sat on the mat"], [["the cat is on the mat", "a cat sat"]]) < 100
    assert mt.chrf("यह फ़िल्म अच्छी है", "यह फ़िल्म अच्छी है") == 100.0
    assert mt.chrf("abc", "xyz", word_order=2) == 0.0
    f = mt.entity_f1([(0, 5, "PER"), (10, 15, "ORG")], [(0, 5, "PER"), (11, 15, "ORG")])
    assert f["overall"]["f1"] == 0.5 and f["per_type"]["PER"]["f1"] == 1.0
    assert mt.entity_f1([[(0, 5, "PER")]], [[(1, 5, "PER")]], mode="partial")["overall"]["f1"] == 1.0
    assert mt.mcc(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == 1.0
    assert mt.spearman([1, 2, 3], [1, 2, 3]) == 1.0
    assert mt.recall_at_k([[3, 1, 2]], [[1, 2]], 2) == 0.5
    assert mt.precision_at_k([[1, 2]], [[1]], 2) == 0.5
    assert mt.mrr([[3, 1]], [[1]]) == 0.5
    assert mt.ndcg_at_k([[1, 2]], [[1]], 2) == 1.0 and mt.ndcg_at_k([[1, 2]], [{2: 3.0, 1: 1.0}], 2) < 1.0
    assert mt.average_precision([[1, 3, 2]], [[1, 2]]) == pytest.approx((1 + 2 / 3) / 2)
    cm = mt.classification_metrics([["a"], ["a", "b"]], [["a"], ["a"]])
    assert "hamming_loss" in cm


# ── documents ────────────────────────────────────────────────────────────────

DOC = """# Annual Report

## Summary
Revenue grew 20% this year. Profit also increased. यह एक अच्छा साल था।

## Details
- item one
- item two

| region | sales |
|---|---|
| North | 10 |
| South | 20 |

1.2 Outlook
We expect growth to continue next year. 我们预计明年继续增长。
"""


def test_document_structure_and_tables(tmp_path):
    blocks = mt.segment_document(DOC)
    types = [b["type"] for b in blocks]
    assert types.count("heading") == 4 and "table" in types and "list" in types
    assert blocks[2]["section"] == "Annual Report > Summary"
    table = mt.extract_tables(DOC)[0]
    assert table.columns == ["region", "sales"] and table.height == 2
    (tmp_path / "a.md").write_text(DOC, encoding="utf-8")
    (tmp_path / "b.html").write_text("<html><title>T</title><h1>Head</h1><p>नमस्ते दुनिया</p><script>x()</script></html>",
                                     encoding="utf-8")
    d = mt.read_document(tmp_path / "a.md")
    assert d.metadata["title"] == "Annual Report" and d.metadata["tables"] == 1
    h = mt.read_document(tmp_path / "b.html")
    assert h.metadata["title"] == "T" and "नमस्ते" in h.text and "x()" not in h.text
    frame = mt.read_documents(tmp_path)
    assert frame.height == 2 and "language" in frame.columns
    assert len(d.chunks(method="contextual", size=20)) >= 2


@pytest.mark.parametrize("method", ["fixed", "sentence", "paragraph", "recursive", "hierarchical", "semantic", "contextual"])
def test_chunking(method):
    chunks = mt.chunk_text(DOC, method=method, size=12, overlap=3, title="Report")
    assert chunks and all(c["text"].strip() for c in chunks)
    assert all(c["words"] <= 30 for c in chunks)
    joined = " ".join(c["text"] for c in chunks)
    assert "我们预计明年继续增长" in joined.replace(" ", "")
    if method == "contextual":
        assert chunks[0]["text"].startswith("Report > Annual Report > Summary")
    if method == "hierarchical":
        assert chunks[0]["section"] == "Annual Report > Summary"


def test_chunk_cjk_without_spaces_and_dedupe():
    text = "这是一个很长的中文句子。" * 30
    chunks = mt.chunk_text(text, method="fixed", size=50, overlap=10)
    assert len(chunks) > 3 and all(" " not in c["text"] for c in chunks)
    frame = mt.chunk_frame(pl.DataFrame({"id": ["a"], "doc": [DOC]}), "doc", id_column="id", size=15)
    assert frame["document"].unique().to_list() == ["a"]
    d = mt.dedupe_documents(["hello world this is a test", "hello world this is a test!", "完全不同的文本"], threshold=0.7)
    assert d["drop"] == [1] and d["keep"] == [0, 2]


# ── models and monitoring ────────────────────────────────────────────────────

def test_classifier_modes(corpus, tmp_path):
    texts, labels = corpus
    clf = mt.TextClassifier().fit(texts, labels)
    assert clf.metrics_["accuracy"] >= 0.9
    assert clf.predict(["बहुत खराब फ़िल्म", "فيلم سيء جداً", "太难看了", "terrible boring movie"]) == ["negative"] * 4
    assert set(clf.explain(3)) == {"positive", "negative"}
    assert clf.predict_proba(texts[:2]).columns == ["negative", "positive"]
    clf2 = mt.TextClassifier.load(clf.save(tmp_path / "clf.pkl"))
    assert clf2.predict(texts[:3]) == clf.predict(texts[:3])
    multi = mt.TextClassifier().fit(texts, [[lab, "film"] for lab in labels])
    assert multi.mode_ == "multilabel" and "film" in multi.predict(texts[:1])[0]
    piped = mt.TextClassifier(label_sep="|").fit(texts, [f"{lab}|film" for lab in labels])
    assert piped.mode_ == "multilabel"
    is_hindi = [mt.detect_script(t) == "Devanagari" for t in texts]
    paths = [f"{lab}/{'hi' if h else 'other'}" for h, lab in zip(is_hindi, labels)]
    hier = mt.TextClassifier(hierarchy_sep="/").fit(texts, paths)
    assert hier.metrics_["top_level_accuracy"] >= 0.9
    assert all("/" in p for p in hier.predict(texts[:5]))
    assert "confidence" in hier.predict_proba(texts[:2]).columns
    dense = mt.TextClassifier(features="lsa").fit(texts, labels)
    assert dense.metrics_["accuracy"] >= 0.8


def test_text_drift_monitor(corpus):
    texts, _ = corpus
    mon = mt.TextDriftMonitor(texts[:60], reference_confidence=[0.9] * 60)
    same = mon.check(texts[60:], current_confidence=[0.9] * 60)
    by = {c.name: c for c in same.checks}
    assert not by["language_js"].drift and not by["oov_rate"].drift and not by["embedding_auc"].drift
    shifted = mon.check(["Новый продукт вышел сегодня, цены выросли"] * 20 + ["새로운 제품 출시, 가격 인상"] * 20,
                        current_confidence=[0.5] * 40)
    assert shifted.drift and {c.name for c in shifted.checks if c.drift} >= {"language_js", "oov_rate", "confidence_drop"}
    assert "новый" in [t for t, _ in shifted.new_terms]
    assert "Text drift" in shifted.summary() and shifted.to_dict()["drift"]
    assert mt.text_drift(texts[:30], texts[30:60]).checks
    assert mt.psi([1, 2, 3] * 10, [1, 2, 3] * 10) == pytest.approx(0, abs=1e-9)
    assert mt.js_divergence({"a": 1}, {"b": 1}) == 1.0


def test_three_engines(corpus):
    texts, labels = corpus
    df = pl.DataFrame({"review": texts + ["", texts[0], "asdfghjkl qwerty zxcvb"], "label": labels + ["x", "x", "x"]})
    data = mt.TextDataEngine(mask_pii=True).run(df, "review")
    assert data.after.n_texts < data.before.n_texts and "review_language" in data.data.columns
    assert data.after.score >= data.before.score and "Text data engine" in data.summary()
    report = mt.NLPIntelligence(n_topics=4).analyze(texts)
    assert report.topics is not None and len(report.keywords) >= 8 and "NLP intelligence" in report.summary()
    assert {"hi", "ar", "zh", "en"} <= set(report.languages["language"])
    models = mt.TextModelEngine(approaches=["tfidf", "lsa"]).train(texts, labels)
    assert models.approach in ("tfidf", "lsa") and models.leaderboard.height == 2
    assert models.predict(["बहुत खराब फ़िल्म"]) == ["negative"]
    assert mt.TextModelEngine.monitor(texts[:30]).check(texts[30:60]).checks


# ── pipeline steps and integration with the rest of MLPilot ──────────────────

def test_pipeline_steps_roundtrip(corpus, tmp_path):
    texts, labels = corpus
    df = pl.DataFrame({"review": texts + [texts[0]], "label": labels + [labels[0]]})
    pipe = Pipeline([
        {"step": "text_remove_boilerplate", "params": {"columns": ["review"]}},
        {"step": "text_normalize", "params": {"columns": ["review"], "preset": "ml", "digits": "ascii"}},
        {"step": "text_language", "params": {"columns": ["review"]}},
        {"step": "text_features", "params": {"columns": ["review"], "features": ["words", "readability"]}},
        {"step": "text_dedupe", "params": {"column": "review", "threshold": 0.95}},
    ])
    out = pipe.fit_transform(df)
    assert {"review_language", "review_script", "review_words", "review_readability"} <= set(out.columns)
    assert out.height < df.height
    pipe.save(tmp_path / "p.json")
    again = Pipeline.load(tmp_path / "p.json").transform(df)
    assert again.height == df.height                                   # dedupe is fit-only
    only_hi = Pipeline([{"step": "text_filter_language", "params": {"column": "review", "languages": ["hi"]}}]).fit_transform(df)
    assert set(mt.detect_language(t) for t in only_hi["review"]) == {"hi"}


def test_text_embeddings_step_multilingual_and_legacy(corpus):
    from mlpilot.features.text import TextEmbeddings
    texts, _ = corpus
    df = pl.DataFrame({"review": texts})
    step = TextEmbeddings(columns=["review"], n_components=8, min_df=1)
    step.fit(df)
    vocab = step.state_["columns"]["review"]["vocab"]
    assert "अच्छी" in vocab and "फ़िल्म" in vocab and step.state_["analyzer"] == "auto"
    assert any(len(t) == 2 and "一" <= t[0] <= "鿿" for t in vocab)    # Chinese bigrams
    out = step.transform(df)
    assert out.width == 8
    char = TextEmbeddings(columns=["review"], n_components=4, min_df=1, analyzer="char").fit(df)
    assert char.transform(df).width == 4
    legacy = TextEmbeddings(columns=["review"], n_components=4, min_df=1, analyzer="legacy").fit(df)
    old_state = dict(legacy.state_)
    old_state.pop("analyzer")                                          # as saved by MLPilot <= 2.4
    restored = TextEmbeddings(columns=["review"], n_components=4, min_df=1)
    restored.state_ = old_state
    assert restored.transform(df).equals(legacy.transform(df))
    with pytest.raises(ValueError):
        TextEmbeddings(analyzer="nope")


def test_legacy_functions_are_language_aware():
    from mlpilot import steps as legacy
    from mlpilot.cleaning import preprocess_text
    assert preprocess_text("यह फ़िल्म बहुत अच्छी है!", language="hi") == "फ़िल्म अच्छी"
    assert preprocess_text("这部电影非常好看", language="auto")
    assert preprocess_text("هذا الفيلم رائع جداً https://x.com", language="auto") == "الفيلم رائع جدا"
    df = pl.DataFrame({"t": ["यह फ़िल्म अच्छी है", "这部电影非常好看", "the movie is good", None]})
    assert legacy.detect_language(df, "t")["t_lang"].to_list() == ["hi", "zh", "en", None]
    assert legacy.filter_by_language(df, "t", keep=["hi", "zh"]).height == 2
    red = legacy.redact_profanity(pl.DataFrame({"t": ["तुम बेवकूफ हो", "你是傻逼", "nice"]}), ["t"], words=["nice"])
    assert "बेवकूफ" not in red["t"][0] and "傻逼" not in red["t"][1] and "nice" not in red["t"][2]
    pytest.importorskip("spellchecker")
    fixed = legacy.correct_spelling_text(pl.DataFrame({"t": ["यह फ़िल्म अच्छी है", "this moive is grate"]}), ["t"])
    assert fixed["t"][0] == "यह फ़िल्म अच्छी है"                       # Hindi left untouched
    assert "moive" not in fixed["t"][1]                                 # English still corrected


def test_text_engine_detects_and_validates_cjk():
    from mlpilot.engines.builtin import TextEngine
    base = ["这部电影非常好看，我很喜欢。", "演员的表演非常精彩。", "故事情节很感人，推荐大家去看。", "太难看了，浪费时间。",
            "演员的表演很差劲。", "故事情节无聊，不推荐。", "この映画はとても面白かった。", "이 영화 정말 재미있어요"]
    df = pl.DataFrame({"r": [b + str(i) for i in range(4) for b in base], "id": [str(i) for i in range(32)]})
    assert TextEngine._guess_column(df) == "r"
    report = TextEngine("r").validate(df)
    assert report.summary_stats["languages"]["zh"] == 24
    assert not [i for i in report.issues if i.check == "very_short"]    # CJK characters count as words
    from mlpilot.engines.multimodal import detect_column_modalities
    assert detect_column_modalities(df)["r"] == "text"
