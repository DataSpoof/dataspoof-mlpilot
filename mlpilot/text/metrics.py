"""NLP evaluation metrics, language-aware.

Generation: ``rouge`` (ROUGE-1/2/L), ``bleu`` (corpus BLEU with smoothing), ``chrf`` (chrF / chrF++),
``bertscore`` (optional, ``pip install bert-score``). Texts in Chinese, Japanese or Thai are scored
on characters, as is standard, so no segmenter is needed.
Sequence labelling: ``entity_f1`` (exact or partial span match, per type).
Classification and regression: ``mcc``, ``spearman``, ``classification_metrics``.
Retrieval / ranking: ``recall_at_k``, ``precision_at_k``, ``mrr``, ``ndcg_at_k``, ``average_precision``.
"""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

from ._unicode import UNSPACED_SCRIPTS, script_of
from .tokenize import graphemes, tokenize


def _units(text: str, lowercase: bool = True) -> list:
    """Words, or characters for unspaced scripts (the convention of multilingual ROUGE / BLEU)."""
    toks = tokenize(text, lowercase=lowercase, cjk="char")
    return toks


def _ngrams(tokens, n):
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def _lcs(a, b) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def _prf(overlap, pred_total, ref_total) -> dict:
    p = overlap / pred_total if pred_total else 0.0
    r = overlap / ref_total if ref_total else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4)}


def rouge(predictions, references, *, types=("rouge1", "rouge2", "rougeL")) -> dict:
    """Mean ROUGE F1 (and P/R) over pairs. Accepts single strings or lists."""
    if isinstance(predictions, str):
        predictions, references = [predictions], [references]
    sums: dict = {t: {"precision": 0.0, "recall": 0.0, "f1": 0.0} for t in types}
    for pred, ref in zip(predictions, references):
        p, r = _units(pred), _units(ref)
        for t in types:
            if t == "rougeL":
                lcs = _lcs(p, r)
                s = _prf(lcs, len(p), len(r))
            else:
                n = int(t[-1])
                pn, rn = _ngrams(p, n), _ngrams(r, n)
                s = _prf(sum((pn & rn).values()), sum(pn.values()), sum(rn.values()))
            for k in s:
                sums[t][k] += s[k]
    n = max(1, len(predictions))
    return {t: {k: round(v / n, 4) for k, v in s.items()} for t, s in sums.items()}


def bleu(predictions, references, *, max_n: int = 4, smooth: bool = True) -> float:
    """Corpus BLEU (0-100). ``references`` may be a list of strings or a list of lists (several references)."""
    if isinstance(predictions, str):
        predictions, references = [predictions], [references]
    matches, totals = [0] * max_n, [0] * max_n
    pred_len = ref_len = 0
    for pred, refs in zip(predictions, references):
        refs = [refs] if isinstance(refs, str) else list(refs)
        p = _units(pred)
        rs = [_units(r) for r in refs]
        pred_len += len(p)
        ref_len += min((abs(len(r) - len(p)), len(r)) for r in rs)[1]
        for n in range(1, max_n + 1):
            pn = _ngrams(p, n)
            best: Counter = Counter()
            for r in rs:
                best |= _ngrams(r, n)
            matches[n - 1] += sum((pn & best).values())
            totals[n - 1] += max(0, len(p) - n + 1)
    if pred_len == 0:
        return 0.0
    logs = []
    for n in range(max_n):
        m, t = matches[n], totals[n]
        if smooth:
            m, t = m + (1 if n else 0), t + (1 if n else 0)
        if m == 0 or t == 0:
            return 0.0
        logs.append(math.log(m / t))
    bp = 1.0 if pred_len > ref_len else math.exp(1 - ref_len / max(1, pred_len))
    return round(100 * bp * math.exp(sum(logs) / max_n), 2)


def chrf(predictions, references, *, char_order: int = 6, word_order: int = 0, beta: float = 2.0) -> float:
    """chrF (``word_order=0``) or chrF++ (``word_order=2``), 0-100, averaged over pairs. Script-independent."""
    if isinstance(predictions, str):
        predictions, references = [predictions], [references]
    scores = []
    for pred, ref in zip(predictions, references):
        pc, rc = graphemes("".join(str(pred).split())), graphemes("".join(str(ref).split()))
        precs, recs = [], []
        for n in range(1, char_order + 1):
            pn, rn = _ngrams(pc, n), _ngrams(rc, n)
            if sum(pn.values()) and sum(rn.values()):
                ov = sum((pn & rn).values())
                precs.append(ov / sum(pn.values()))
                recs.append(ov / sum(rn.values()))
        pw, rw = _units(pred, False), _units(ref, False)
        for n in range(1, word_order + 1):
            pn, rn = _ngrams(pw, n), _ngrams(rw, n)
            if sum(pn.values()) and sum(rn.values()):
                ov = sum((pn & rn).values())
                precs.append(ov / sum(pn.values()))
                recs.append(ov / sum(rn.values()))
        if not precs:
            scores.append(0.0)
            continue
        p, r = float(np.mean(precs)), float(np.mean(recs))
        b2 = beta ** 2
        scores.append(0.0 if p + r == 0 else (1 + b2) * p * r / (b2 * p + r))
    return round(100 * float(np.mean(scores)), 2) if scores else 0.0


def bertscore(predictions, references, *, lang: str | None = None, model_type: str | None = None) -> dict:
    """BERTScore P/R/F1 (``pip install bert-score``); multilingual model chosen from ``lang``."""
    try:
        from bert_score import score
    except ImportError as exc:
        raise ImportError("bertscore needs: pip install bert-score") from exc
    if lang is None:
        from .language import dominant_language
        lang = dominant_language(references)
    p, r, f = score(list(predictions), list(references), lang=lang, model_type=model_type, verbose=False)
    return {"precision": round(float(p.mean()), 4), "recall": round(float(r.mean()), 4), "f1": round(float(f.mean()), 4)}


# ── sequence labelling ───────────────────────────────────────────────────────

def _spans(items):
    out = []
    for e in items:
        if isinstance(e, dict):
            out.append((int(e["start"]), int(e["end"]), str(e.get("label", e.get("type", "ENT")))))
        else:
            s, en, lab = e
            out.append((int(s), int(en), str(lab)))
    return out


def entity_f1(predicted, gold, *, mode: str = "exact") -> dict:
    """Entity-level precision / recall / F1, overall and per type.

    ``predicted`` and ``gold``: per document, a list of ``(start, end, label)`` or ``{"start", "end", "label"}``.
    ``mode="exact"`` needs identical boundaries and type; ``"partial"`` counts overlapping spans of the same type.
    """
    def _is_span(x):
        return isinstance(x, dict) or (isinstance(x, (list, tuple)) and len(x) == 3 and isinstance(x[0], int))
    sample = next((x for x in list(predicted) + list(gold) if x), None)
    if sample is not None and _is_span(sample):        # one document, not a list of documents
        predicted, gold = [predicted], [gold]
    tp: Counter = Counter()
    fp: Counter = Counter()
    fn: Counter = Counter()
    for pred_doc, gold_doc in zip(predicted, gold):
        ps, gs = _spans(pred_doc), _spans(gold_doc)
        used = set()
        for s, e, lab in ps:
            hit = None
            for j, (gs_, ge, gl) in enumerate(gs):
                if j in used or gl != lab:
                    continue
                if (mode == "exact" and (s, e) == (gs_, ge)) or (mode == "partial" and s < ge and gs_ < e):
                    hit = j
                    break
            if hit is None:
                fp[lab] += 1
            else:
                used.add(hit)
                tp[lab] += 1
        for j, (_, _, gl) in enumerate(gs):
            if j not in used:
                fn[gl] += 1
    labels = sorted(set(tp) | set(fp) | set(fn))
    per = {lab: _prf(tp[lab], tp[lab] + fp[lab], tp[lab] + fn[lab]) | {"support": tp[lab] + fn[lab]} for lab in labels}
    overall = _prf(sum(tp.values()), sum(tp.values()) + sum(fp.values()), sum(tp.values()) + sum(fn.values()))
    return {"overall": overall, "per_type": per}


# ── classification / correlation ─────────────────────────────────────────────

def mcc(y_true, y_pred) -> float:
    """Matthews correlation coefficient (binary or multiclass), -1..1."""
    from sklearn.metrics import matthews_corrcoef
    return round(float(matthews_corrcoef(list(map(str, y_true)), list(map(str, y_pred)))), 4)


def spearman(a, b) -> float:
    """Spearman rank correlation (e.g. predicted vs human similarity scores)."""
    from scipy.stats import spearmanr
    return round(float(spearmanr(a, b).statistic), 4)


def classification_metrics(y_true, y_pred, *, average: str = "macro") -> dict:
    """Accuracy, macro P/R/F1 and MCC. For multilabel pass lists of label sets."""
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
    if y_true and isinstance(next(iter(y_true)), (list, set, tuple)):
        from sklearn.preprocessing import MultiLabelBinarizer
        mlb = MultiLabelBinarizer().fit(list(y_true) + list(y_pred))
        t, p = mlb.transform(y_true), mlb.transform(y_pred)
        return {"subset_accuracy": round(float(accuracy_score(t, p)), 4),
                "f1": round(float(f1_score(t, p, average=average, zero_division=0)), 4),
                "precision": round(float(precision_score(t, p, average=average, zero_division=0)), 4),
                "recall": round(float(recall_score(t, p, average=average, zero_division=0)), 4),
                "hamming_loss": round(float((t != p).mean()), 4)}
    t, p = list(map(str, y_true)), list(map(str, y_pred))
    return {"accuracy": round(float(accuracy_score(t, p)), 4),
            "f1": round(float(f1_score(t, p, average=average, zero_division=0)), 4),
            "precision": round(float(precision_score(t, p, average=average, zero_division=0)), 4),
            "recall": round(float(recall_score(t, p, average=average, zero_division=0)), 4),
            "mcc": mcc(t, p)}


# ── retrieval ────────────────────────────────────────────────────────────────

def _relevant_sets(relevant):
    return [set(r) if isinstance(r, (list, set, tuple, np.ndarray)) else {r} for r in relevant]


def recall_at_k(ranking, relevant, k: int = 10) -> float:
    """Mean share of each query's relevant items found in its top ``k``. ``ranking``: per query, ranked ids."""
    rel = _relevant_sets(relevant)
    vals = [len(set(list(r)[:k]) & g) / len(g) for r, g in zip(ranking, rel) if g]
    return float(np.mean(vals)) if vals else 0.0


def precision_at_k(ranking, relevant, k: int = 10) -> float:
    rel = _relevant_sets(relevant)
    vals = [len(set(list(r)[:k]) & g) / k for r, g in zip(ranking, rel)]
    return float(np.mean(vals)) if vals else 0.0


def mrr(ranking, relevant) -> float:
    """Mean reciprocal rank of the first relevant item."""
    rel = _relevant_sets(relevant)
    vals = []
    for r, g in zip(ranking, rel):
        rank = next((i + 1 for i, d in enumerate(r) if d in g), None)
        vals.append(1 / rank if rank else 0.0)
    return float(np.mean(vals)) if vals else 0.0


def ndcg_at_k(ranking, relevant, k: int = 10) -> float:
    """NDCG@k with binary relevance, or graded relevance when ``relevant`` items are ``{id: grade}`` dicts."""
    vals = []
    for r, g in zip(ranking, relevant):
        grades = g if isinstance(g, dict) else {d: 1.0 for d in _relevant_sets([g])[0]}
        dcg = sum(grades.get(d, 0.0) / math.log2(i + 2) for i, d in enumerate(list(r)[:k]))
        ideal = sorted(grades.values(), reverse=True)[:k]
        idcg = sum(v / math.log2(i + 2) for i, v in enumerate(ideal))
        vals.append(dcg / idcg if idcg else 0.0)
    return float(np.mean(vals)) if vals else 0.0


def average_precision(ranking, relevant) -> float:
    """Mean average precision (MAP)."""
    rel = _relevant_sets(relevant)
    vals = []
    for r, g in zip(ranking, rel):
        hits, total = 0, 0.0
        for i, d in enumerate(r):
            if d in g:
                hits += 1
                total += hits / (i + 1)
        vals.append(total / len(g) if g else 0.0)
    return float(np.mean(vals)) if vals else 0.0


def is_unspaced(text: str) -> bool:
    letters = [c for c in str(text) if c.isalpha()]
    return bool(letters) and sum(script_of(c) in UNSPACED_SCRIPTS for c in letters) > len(letters) / 2
