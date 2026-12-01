"""Transformer NLP tasks with multilingual default models (``pip install transformers torch``).

Every function takes ``model=`` to use any Hugging Face model instead of the default, and
``device="auto"`` picks the GPU when there is one. Models are loaded once and cached.

======================  ===================================================  ===============
task                    default model                                        languages
======================  ===================================================  ===============
sentiment               cardiffnlp/twitter-xlm-roberta-base-sentiment        ~100 (XLM-R)
emotion                 MilaNLProc/xlm-emo-t                                 multilingual
zero-shot / intent      MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7  ~100
nli                     MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7  ~100
ner                     Davlan/xlm-roberta-base-ner-hrl                      10 high-resource
summarization           csebuetnlp/mT5_multilingual_XLSum                    45
translation             facebook/nllb-200-distilled-600M                     200
question answering      deepset/xlm-roberta-base-squad2                      multilingual
relation extraction     Babelscape/mrebel-base                               18
======================  ===================================================  ===============
"""

from __future__ import annotations

import functools

DEFAULT_MODELS = {
    "sentiment-analysis": "cardiffnlp/twitter-xlm-roberta-base-sentiment",
    "emotion": "MilaNLProc/xlm-emo-t",
    "zero-shot-classification": "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7",
    "nli": "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7",
    "ner": "Davlan/xlm-roberta-base-ner-hrl",
    "summarization": "csebuetnlp/mT5_multilingual_XLSum",
    "translation": "facebook/nllb-200-distilled-600M",
    "question-answering": "deepset/xlm-roberta-base-squad2",
    "relation-extraction": "Babelscape/mrebel-base",
}
_ALIASES = {"sentiment": "sentiment-analysis", "zero-shot": "zero-shot-classification", "intent": "zero-shot-classification",
            "qa": "question-answering", "summarize": "summarization", "translate": "translation"}
_HF_TASK = {"emotion": "text-classification", "nli": "text-classification", "relation-extraction": "text2text-generation"}

# ISO 639-1 -> NLLB-200 / FLORES codes for the most used languages
NLLB_CODES = {
    "en": "eng_Latn", "hi": "hin_Deva", "ar": "arb_Arab", "zh": "zho_Hans", "ja": "jpn_Jpan", "ko": "kor_Hang",
    "es": "spa_Latn", "fr": "fra_Latn", "de": "deu_Latn", "it": "ita_Latn", "pt": "por_Latn", "ru": "rus_Cyrl",
    "uk": "ukr_Cyrl", "tr": "tur_Latn", "fa": "pes_Arab", "ur": "urd_Arab", "bn": "ben_Beng", "ta": "tam_Taml",
    "te": "tel_Telu", "mr": "mar_Deva", "gu": "guj_Gujr", "kn": "kan_Knda", "ml": "mal_Mlym", "pa": "pan_Guru",
    "ne": "npi_Deva", "si": "sin_Sinh", "th": "tha_Thai", "vi": "vie_Latn", "id": "ind_Latn", "ms": "zsm_Latn",
    "nl": "nld_Latn", "pl": "pol_Latn", "sv": "swe_Latn", "el": "ell_Grek", "he": "heb_Hebr", "sw": "swh_Latn",
    "am": "amh_Ethi", "my": "mya_Mymr", "km": "khm_Khmr", "tl": "tgl_Latn", "ro": "ron_Latn", "cs": "ces_Latn",
    "hu": "hun_Latn", "da": "dan_Latn", "fi": "fin_Latn", "no": "nob_Latn", "bg": "bul_Cyrl", "sr": "srp_Cyrl",
}


def _resolve_device(device):
    if device not in (None, "auto"):
        return device
    try:
        import torch
        return 0 if torch.cuda.is_available() else -1
    except ImportError:
        return -1


@functools.lru_cache(maxsize=16)
def _load(task: str, model: str, device):
    try:
        from transformers import pipeline as hf_pipeline
    except ImportError as exc:
        raise ImportError("Transformer NLP tasks need: pip install transformers torch") from exc
    kwargs: dict = {"aggregation_strategy": "simple"} if task == "ner" else {}
    if task == "emotion" or task == "nli":
        kwargs["top_k"] = None
    return hf_pipeline(_HF_TASK.get(task, task), model=model, device=_resolve_device(device), **kwargs)


def pipeline(task: str, *, model: str | None = None, device="auto"):
    """A cached Hugging Face pipeline for ``task`` with the multilingual default model."""
    task = _ALIASES.get(task, task)
    return _load(task, model or DEFAULT_MODELS.get(task, ""), device)


def _as_list(texts):
    return [texts] if isinstance(texts, str) else ["" if t is None else str(t) for t in texts]


def sentiment(texts, *, model: str | None = None, device="auto", batch_size: int = 16) -> list:
    """``[{"label": "positive"|"neutral"|"negative", "score"}]`` per text, any language."""
    out = pipeline("sentiment", model=model, device=device)(_as_list(texts), batch_size=batch_size, truncation=True)
    return [{"label": str(r["label"]).lower(), "score": round(float(r["score"]), 4)} for r in out]


def emotion(texts, *, model: str | None = None, device="auto") -> list:
    """Per text, emotions with scores, strongest first."""
    out = pipeline("emotion", model=model, device=device)(_as_list(texts), truncation=True)
    return [sorted(({"label": r["label"], "score": round(float(r["score"]), 4)} for r in row), key=lambda r: -r["score"])
            for row in out]


def zero_shot_classify(texts, labels, *, multi_label: bool = False, model: str | None = None, device="auto",
                       hypothesis_template: str = "This text is about {}.") -> list:
    """Classify into any labels without training data (also intent detection). Labels may be in any language."""
    pipe = pipeline("zero-shot", model=model, device=device)
    out = pipe(_as_list(texts), candidate_labels=list(labels), multi_label=multi_label,
               hypothesis_template=hypothesis_template)
    out = [out] if isinstance(out, dict) else out
    return [{"label": r["labels"][0], "score": round(float(r["scores"][0]), 4),
             "scores": dict(zip(r["labels"], [round(float(s), 4) for s in r["scores"]]))} for r in out]


detect_intent = zero_shot_classify


def nli(premise: str, hypothesis: str, *, model: str | None = None, device="auto") -> dict:
    """Natural-language inference: ``{"entailment", "neutral", "contradiction"}`` probabilities."""
    out = pipeline("nli", model=model, device=device)({"text": premise, "text_pair": hypothesis})
    rows = out[0] if out and isinstance(out[0], list) else out
    return {str(r["label"]).lower(): round(float(r["score"]), 4) for r in rows}


def translate(texts, *, target: str = "en", source: str | None = None, model: str | None = None, device="auto",
              max_length: int = 400) -> list:
    """Translate between 200 languages (NLLB). ``source`` is detected when omitted. ISO codes (``"hi"``) or NLLB codes."""
    from .language import detect_language
    items = _as_list(texts)
    pipe = pipeline("translation", model=model, device=device)
    out = []
    for t in items:
        src = source or detect_language(t)
        src_code = NLLB_CODES.get(src, src)
        tgt_code = NLLB_CODES.get(target, target)
        res = pipe(t, src_lang=src_code, tgt_lang=tgt_code, max_length=max_length)
        out.append(res[0]["translation_text"])
    return out


def answer_question(question: str, context: str, *, model: str | None = None, device="auto") -> dict:
    """Extractive question answering over a context (question and context may differ in language)."""
    r = pipeline("qa", model=model, device=device)(question=question, context=context)
    return {"answer": r["answer"], "score": round(float(r["score"]), 4), "start": r["start"], "end": r["end"]}


def extract_relations(texts, *, model: str | None = None, device="auto") -> list:
    """``(head, relation, tail)`` triplets per text with mREBEL (multilingual relation extraction)."""
    pipe = pipeline("relation-extraction", model=model, device=device)
    out = []
    for t in _as_list(texts):
        gen = pipe(t, return_tensors=True, return_text=False, max_length=256)[0]["generated_token_ids"]
        decoded = pipe.tokenizer.batch_decode([gen])[0]
        out.append(_parse_rebel(decoded))
    return out


def _parse_rebel(text: str) -> list:
    triplets, head, tail, rel, current = [], "", "", "", None
    for tok in text.replace("<s>", "").replace("<pad>", "").replace("</s>", "").replace("tp_XX", "").split():
        if tok in ("<triplet>", "<relation>"):
            if rel and head and tail:
                triplets.append((head.strip(), rel.strip(), tail.strip()))
            head, tail, rel, current = ("", "", "", "head") if tok == "<triplet>" else (head, "", "", "tail")
        elif tok.startswith("<") and tok.endswith(">"):
            if current == "head":
                current = "tail"
            elif current == "tail":
                current = "rel"
        elif current == "head":
            head += " " + tok
        elif current == "tail":
            tail += " " + tok
        elif current == "rel":
            rel += " " + tok
    if rel and head and tail:
        triplets.append((head.strip(), rel.strip(), tail.strip()))
    return triplets
