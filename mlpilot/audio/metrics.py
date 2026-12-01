"""Audio evaluation metrics.

Speech recognition: ``wer`` / ``cer`` (with substitutions / insertions / deletions, text normalization,
character-level for Chinese / Japanese / Thai). Diarization: ``der`` (missed speech, false alarm,
speaker confusion, optimal speaker mapping, collar). Speaker verification: ``equal_error_rate``,
``min_dcf``. Signal: ``snr``, ``si_sdr``, ``stoi`` (short-time objective intelligibility, implemented
here; ``extended=True`` for ESTOI), ``pesq`` (``pip install pesq``). Sound events: ``segment_metrics``
(segment-based F1 / error rate), ``event_metrics`` (onset / offset collars), ``frame_map`` (frame-level
mean average precision). Classification: ``audio_classification_report`` (per-class, confusion,
ROC / PR-AUC, top-k, calibration). Robustness: ``robustness_report`` (accuracy under noise, reverb,
band-limiting, clipping and speed changes).
"""

from __future__ import annotations

import re
import unicodedata

import numpy as np
import polars as pl

from ._io import Clip, load

# ── speech recognition ───────────────────────────────────────────────────────


def normalize_transcript(text: str, *, lowercase: bool = True, punctuation: bool = True) -> str:
    text = unicodedata.normalize("NFKC", str(text or ""))
    if lowercase:
        text = text.lower()
    if punctuation:
        text = "".join(" " if unicodedata.category(ch)[0] == "P" and ch not in "'" else ch for ch in text)
    return re.sub(r"\s+", " ", text).strip()


def _edit_ops(ref: list, hyp: list) -> tuple:
    """(substitutions, deletions, insertions) of the minimum edit alignment."""
    n, m = len(ref), len(hyp)
    D = np.zeros((n + 1, m + 1), dtype=np.int32)
    D[:, 0] = np.arange(n + 1)
    D[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]))
    i, j, s, d, ins = n, m, 0, 0, 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i, j] == D[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            s += ref[i - 1] != hyp[j - 1]
            i, j = i - 1, j - 1
        elif i > 0 and D[i, j] == D[i - 1, j] + 1:
            d += 1
            i -= 1
        else:
            ins += 1
            j -= 1
    return int(s), int(d), int(ins)


def _units(text: str, chars: bool) -> list:
    from ..text._unicode import UNSPACED_SCRIPTS, script_of
    if chars:
        return [c for c in text if not c.isspace()]
    out = []
    for w in text.split():
        if any(script_of(ch) in UNSPACED_SCRIPTS for ch in w):
            out += list(w)                              # CJK / Thai: characters are the units
        else:
            out.append(w)
    return out


def _error_rate(refs, hyps, chars: bool, normalize: bool) -> dict:
    if isinstance(refs, str):
        refs, hyps = [refs], [hyps]
    S = D = I = N = 0
    for r, h in zip(refs, hyps):
        if normalize:
            r, h = normalize_transcript(r), normalize_transcript(h)
        ru, hu = _units(r, chars), _units(h, chars)
        s, d, i = _edit_ops(ru, hu)
        S, D, I, N = S + s, D + d, I + i, N + len(ru)
    rate = (S + D + I) / N if N else float(S + D + I > 0)
    return {"rate": round(rate, 4), "substitutions": S, "deletions": D, "insertions": I, "reference_units": N}


def wer(references, hypotheses, *, normalize: bool = True, details: bool = False):
    """Word error rate over one or many transcripts (Chinese / Japanese / Thai scored per character)."""
    r = _error_rate(references, hypotheses, False, normalize)
    return r if details else r["rate"]


def cer(references, hypotheses, *, normalize: bool = True, details: bool = False):
    """Character error rate."""
    r = _error_rate(references, hypotheses, True, normalize)
    return r if details else r["rate"]


# ── diarization ──────────────────────────────────────────────────────────────

def _labels_on_grid(turns, step: float, total: float, collar_mask=None):
    n = int(np.ceil(total / step))
    speakers = sorted({t[2] if isinstance(t, tuple) else t.speaker for t in turns})
    M = np.zeros((n, len(speakers)), dtype=bool)
    for t in turns:
        s, e, spk = (t if isinstance(t, tuple) else (t.start, t.end, t.speaker))
        M[int(s / step):int(np.ceil(e / step)), speakers.index(spk)] = True
    return M, speakers


def der(reference, hypothesis, *, collar: float = 0.25, step: float = 0.01) -> dict:
    """Diarization error rate = (missed + false alarm + confusion) / reference speech, with the optimal
    one-to-one speaker mapping and a ``collar`` (seconds) ignored around reference boundaries.
    Turns: ``Turn`` objects or ``(start, end, speaker)`` tuples."""
    from scipy.optimize import linear_sum_assignment
    end = max([t[1] if isinstance(t, tuple) else t.end for t in list(reference) + list(hypothesis)] + [0])
    R, rs = _labels_on_grid(reference, step, end)
    H, hs = _labels_on_grid(hypothesis, step, end)
    n = max(len(R), len(H))
    R = np.pad(R, ((0, n - len(R)), (0, 0)))
    H = np.pad(H, ((0, n - len(H)), (0, 0)))
    keep = np.ones(n, dtype=bool)
    for t in reference:
        for b in ((t[0], t[1]) if isinstance(t, tuple) else (t.start, t.end)):
            keep[max(0, int((b - collar) / step)):int(np.ceil((b + collar) / step))] = False
    R, H = R[keep], H[keep]
    overlap = R.T.astype(int) @ H.astype(int) if R.size and H.size else np.zeros((len(rs), len(hs)))
    rows, cols = linear_sum_assignment(-overlap) if overlap.size else ([], [])
    mapping = {hs[c]: rs[r] for r, c in zip(rows, cols)}
    nref, nhyp = R.sum(axis=1), H.sum(axis=1)
    missed = np.maximum(nref - nhyp, 0).sum()
    false_alarm = np.maximum(nhyp - nref, 0).sum()
    correct = 0
    for hi, h in enumerate(hs):
        if h in mapping:
            correct += int((H[:, hi] & R[:, rs.index(mapping[h])]).sum())
    confusion = np.minimum(nref, nhyp).sum() - correct
    total = nref.sum()
    rate = (missed + false_alarm + confusion) / total if total else 0.0
    return {"der": round(float(rate), 4), "missed": round(float(missed / max(total, 1)), 4),
            "false_alarm": round(float(false_alarm / max(total, 1)), 4), "confusion": round(float(confusion / max(total, 1)), 4),
            "mapping": mapping}


# ── speaker verification ─────────────────────────────────────────────────────

def _roc(scores, labels):
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=bool)
    order = np.argsort(-s)
    s, y = s[order], y[order]
    tp = np.cumsum(y)
    fp = np.cumsum(~y)
    P, N = max(1, y.sum()), max(1, (~y).sum())
    fnr = 1 - tp / P
    fpr = fp / N
    return s, fpr, fnr


def equal_error_rate(scores, same_speaker) -> tuple:
    """``(eer, threshold)``: where false acceptances equal false rejections."""
    s, fpr, fnr = _roc(scores, same_speaker)
    k = int(np.argmin(np.abs(fnr - fpr)))
    return round(float((fpr[k] + fnr[k]) / 2), 4), float(s[k])


def min_dcf(scores, same_speaker, *, p_target: float = 0.01, c_miss: float = 1.0, c_fa: float = 1.0) -> float:
    """Minimum normalized detection cost function (NIST SRE)."""
    _, fpr, fnr = _roc(scores, same_speaker)
    dcf = c_miss * fnr * p_target + c_fa * fpr * (1 - p_target)
    return round(float(dcf.min() / min(c_miss * p_target, c_fa * (1 - p_target))), 4)


# ── signal quality ───────────────────────────────────────────────────────────

def _pair(reference, estimate, sr=None):
    r = load(reference, sr=sr) if not isinstance(reference, np.ndarray) else Clip(reference, sr or 16000)
    e = load(estimate, sr=r.sr) if not isinstance(estimate, np.ndarray) else Clip(estimate, r.sr)
    n = min(len(r.x), len(e.x))
    return r.x[:n].astype(np.float64), e.x[:n].astype(np.float64), r.sr


def snr(reference, estimate) -> float:
    """Signal-to-noise ratio (dB) of ``estimate`` against the clean ``reference``."""
    r, e, _ = _pair(reference, estimate, None)
    noise = e - r
    return round(float(10 * np.log10(np.sum(r ** 2) / max(np.sum(noise ** 2), 1e-12))), 3)


def si_sdr(reference, estimate) -> float:
    """Scale-invariant signal-to-distortion ratio (dB) - the standard source-separation / enhancement metric."""
    r, e, _ = _pair(reference, estimate, None)
    r, e = r - r.mean(), e - e.mean()
    alpha = (e @ r) / max(r @ r, 1e-12)
    target = alpha * r
    return round(float(10 * np.log10(np.sum(target ** 2) / max(np.sum((e - target) ** 2), 1e-12))), 3)


def _third_octave_bands(fs: int, nfft: int, num_bands: int = 15, min_freq: float = 150.0):
    f = np.linspace(0, fs, nfft + 1)[: nfft // 2 + 1]
    k = np.arange(num_bands)
    cf = 2 ** (k / 3) * min_freq
    lo = min_freq * 2 ** ((2 * k - 1) / 6)
    hi = min_freq * 2 ** ((2 * k + 1) / 6)
    obm = np.zeros((num_bands, len(f)))
    for i in range(num_bands):
        a = int(np.argmin(np.square(f - lo[i])))
        b = int(np.argmin(np.square(f - hi[i])))
        obm[i, a:b] = 1
    return obm, cf


def stoi(reference, estimate, *, sr: int | None = None, extended: bool = False) -> float:
    """Short-time objective intelligibility (Taal et al. 2011), 0..1; ``extended=True`` for ESTOI
    (Jensen & Taal 2016). Implemented here following the reference algorithm (10 kHz, 1/3-octave bands,
    384 ms segments, silent-frame removal)."""
    from ..media.audio import resample
    r, e, rate = _pair(reference, estimate, sr)
    fs, N_frame, nfft, N, beta = 10000, 256, 512, 30, -15.0
    r, e = resample(r, rate, fs).astype(np.float64), resample(e, rate, fs).astype(np.float64)
    # remove silent frames (more than 40 dB below the loudest reference frame)
    w = np.hanning(N_frame + 2)[1:-1]
    hop = N_frame // 2
    starts = range(0, len(r) - N_frame, hop)
    rf = np.array([w * r[s:s + N_frame] for s in starts])
    ef = np.array([w * e[s:s + N_frame] for s in starts])
    if not len(rf):
        return 0.0
    energy = 20 * np.log10(np.linalg.norm(rf, axis=1) + 1e-12)
    keep = energy > energy.max() - 40
    rf, ef = rf[keep], ef[keep]

    def overlap_add(fr):
        out = np.zeros((len(fr) - 1) * hop + N_frame)
        for i, f in enumerate(fr):
            out[i * hop:i * hop + N_frame] += f
        return out
    r, e = overlap_add(rf), overlap_add(ef)
    obm, _ = _third_octave_bands(fs, nfft)

    def spec(x):
        fr = np.array([w * x[s:s + N_frame] for s in range(0, len(x) - N_frame + 1, hop)])
        return np.abs(np.fft.rfft(fr, nfft, axis=1)).T          # (bins, frames)
    X = np.sqrt(obm @ spec(r) ** 2)
    Y = np.sqrt(obm @ spec(e) ** 2)
    if X.shape[1] < N:
        return 0.0
    scores = []
    for m in range(N, X.shape[1] + 1):
        xs, ys = X[:, m - N:m], Y[:, m - N:m]
        if extended:
            def norm(a):
                a = a - a.mean(axis=1, keepdims=True)
                a = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)
                a = a - a.mean(axis=0, keepdims=True)
                return a / (np.linalg.norm(a, axis=0, keepdims=True) + 1e-12)
            scores.append(float(np.sum(norm(xs) * norm(ys)) / N))
        else:
            alpha = np.linalg.norm(xs, axis=1, keepdims=True) / (np.linalg.norm(ys, axis=1, keepdims=True) + 1e-12)
            yp = np.minimum(ys * alpha, xs * (1 + 10 ** (-beta / 20)))
            xm = xs - xs.mean(axis=1, keepdims=True)
            ym = yp - yp.mean(axis=1, keepdims=True)
            corr = (xm * ym).sum(axis=1) / (np.linalg.norm(xm, axis=1) * np.linalg.norm(ym, axis=1) + 1e-12)
            scores.append(float(corr.mean()))
    return round(float(np.mean(scores)), 4)


def pesq(reference, estimate, *, sr: int = 16000, mode: str = "wb") -> float:
    """Perceptual evaluation of speech quality (ITU-T P.862, 1-4.5): ``pip install pesq``."""
    try:
        from pesq import pesq as _pesq   # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError("pesq needs: pip install pesq") from exc
    r, e, rate = _pair(reference, estimate, 16000 if mode == "wb" else 8000)
    return round(float(_pesq(rate, r, e, mode)), 3)


# ── sound event detection ────────────────────────────────────────────────────

def _event_grid(events, step: float, total: float, labels: list) -> np.ndarray:
    n = int(np.ceil(total / step)) or 1
    M = np.zeros((n, len(labels)), dtype=bool)
    for ev in events:
        if ev["label"] in labels:
            M[int(ev["start"] / step):int(np.ceil(ev["end"] / step)), labels.index(ev["label"])] = True
    return M


def segment_metrics(reference, estimated, *, segment: float = 1.0, total: float | None = None) -> dict:
    """Segment-based F1 and error rate (Mesaros et al. 2016) over ``segment``-second segments.
    Events: ``[{"label", "start", "end"}]``."""
    labels = sorted({e["label"] for e in list(reference) + list(estimated)})
    end = total or max([e["end"] for e in list(reference) + list(estimated)] + [segment])
    R, E = _event_grid(reference, segment, end, labels), _event_grid(estimated, segment, end, labels)
    tp = (R & E).sum()
    fp = (~R & E).sum()
    fn = (R & ~E).sum()
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    seg_fn, seg_fp = (R & ~E).sum(axis=1), (~R & E).sum(axis=1)
    S = np.minimum(seg_fn, seg_fp).sum()
    D = np.maximum(0, seg_fn - seg_fp).sum()
    I = np.maximum(0, seg_fp - seg_fn).sum()
    per = {}
    for j, lab in enumerate(labels):
        t, f1n, f1p = (R[:, j] & E[:, j]).sum(), (R[:, j] & ~E[:, j]).sum(), (~R[:, j] & E[:, j]).sum()
        per[lab] = round(float(2 * t / max(2 * t + f1n + f1p, 1)), 4)
    return {"f1": round(float(2 * p * r / max(p + r, 1e-12)), 4), "precision": round(float(p), 4), "recall": round(float(r), 4),
            "error_rate": round(float((S + D + I) / max(R.sum(), 1)), 4), "per_class_f1": per}


def event_metrics(reference, estimated, *, onset_collar: float = 0.2, offset_collar: float | None = 0.2) -> dict:
    """Event-based F1: an estimated event matches a reference event of the same label when its onset is
    within ``onset_collar`` seconds (and offset within ``max(offset_collar, 20 % of duration)``)."""
    used = set()
    tp = 0
    for est in sorted(estimated, key=lambda e: e["start"]):
        for i, ref in enumerate(reference):
            if i in used or ref["label"] != est["label"] or abs(ref["start"] - est["start"]) > onset_collar:
                continue
            if offset_collar is not None:
                tol = max(offset_collar, 0.2 * (ref["end"] - ref["start"]))
                if abs(ref["end"] - est["end"]) > tol:
                    continue
            used.add(i)
            tp += 1
            break
    fp, fn = len(estimated) - tp, len(reference) - tp
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"f1": round(2 * p * r / max(p + r, 1e-12), 4), "precision": round(p, 4), "recall": round(r, 4),
            "true_positives": tp, "false_positives": fp, "false_negatives": fn}


def frame_map(reference_events, frame_scores, labels, *, hop: float) -> dict:
    """Frame-level mean average precision: ``frame_scores`` ``(frames, labels)`` against reference events."""
    from sklearn.metrics import average_precision_score
    S = np.asarray(frame_scores, dtype=float)
    R = _event_grid(reference_events, hop, S.shape[0] * hop, list(labels))[:len(S)]
    aps = {lab: round(float(average_precision_score(R[:, j], S[:len(R), j])), 4)
           for j, lab in enumerate(labels) if R[:, j].any()}
    return {"mAP": round(float(np.mean(list(aps.values()))), 4) if aps else 0.0, "per_class_ap": aps}


# ── classification, calibration, robustness ──────────────────────────────────

def audio_classification_report(y_true, probs, classes=None, *, top_k: int = 3):
    """Accuracy, balanced accuracy, macro F1, per-class P/R/F1, confusion matrix, ROC / PR-AUC, top-k and ECE."""
    from ..vision.evaluation import classification_report
    return classification_report(y_true, probs, classes, top_k=top_k)


ROBUSTNESS_CONDITIONS = {
    "noise_20db": lambda c, s: _aug("add_noise", c, snr_db=20, color="pink", seed=s),
    "noise_10db": lambda c, s: _aug("add_noise", c, snr_db=10, color="pink", seed=s),
    "noise_0db": lambda c, s: _aug("add_noise", c, snr_db=0, color="white", seed=s),
    "reverb_small": lambda c, s: _aug("add_reverb", c, room="small", seed=s),
    "reverb_hall": lambda c, s: _aug("add_reverb", c, room="hall", seed=s),
    "telephone": lambda c, s: _dsp("bandpass", c, low=300, high=3400),
    "quiet_-20db": lambda c, s: _aug("gain", c, db_change=-20),
    "clipped": lambda c, s: Clip(np.clip(c.x * 8, -1, 1), c.sr, c.name),
    "speed_0.9": lambda c, s: _aug("speed_perturb", c, factor=0.9),
    "speed_1.1": lambda c, s: _aug("speed_perturb", c, factor=1.1),
}


def _aug(name, c, **kw):
    from . import augment
    return getattr(augment, name)(c, **kw)


def _dsp(name, c, **kw):
    from . import dsp
    return getattr(dsp, name)(c, **kw)


def robustness_report(model, audio, labels, *, conditions=None, sr: int = 16000, seed: int = 0) -> pl.DataFrame:
    """Accuracy of any model with ``predict`` under noise (20/10/0 dB), reverberation, telephone band,
    low level, clipping and speed changes - and the drop from clean."""
    from ._io import audio_list
    clips = [load(it, sr=sr) for it in audio_list(audio)]
    labels = [str(v) for v in labels]
    names = list(conditions or ROBUSTNESS_CONDITIONS)
    base = float(np.mean([str(p) == t for p, t in zip(model.predict(clips), labels)]))
    rows = [{"condition": "clean", "accuracy": round(base, 4), "drop": 0.0}]
    for name in names:
        fn = ROBUSTNESS_CONDITIONS[name] if isinstance(name, str) else name
        altered = [fn(c, seed + i) for i, c in enumerate(clips)]
        acc = float(np.mean([str(p) == t for p, t in zip(model.predict(altered), labels)]))
        rows.append({"condition": name if isinstance(name, str) else getattr(name, "__name__", "custom"),
                     "accuracy": round(acc, 4), "drop": round(base - acc, 4)})
    return pl.DataFrame(rows)


def snr_bucket(snr_db) -> str:
    if snr_db is None:
        return "unknown"
    return "clean (>30 dB)" if snr_db > 30 else "mild (20-30 dB)" if snr_db > 20 else "noisy (10-20 dB)" if snr_db > 10 \
        else "very noisy (<10 dB)"
