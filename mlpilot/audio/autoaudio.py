"""AutoAudio: recommend the task, pick models, train or run the workflow, evaluate, explain, export.

``recommend(dataset)`` reads what the data supports: labels -> classification (sound / scene / speech
command / emotion ...), transcripts -> speech recognition, only "normal" recordings -> anomaly
detection, speech without labels -> transcription + diarization + language / speaker analysis,
otherwise clustering / search. It also lists concrete next actions (fix leakage, de-duplicate,
denoise, segment long recordings ...).

``AutoAudio(task="auto", model="auto", accelerator="auto").fit(dataset)``:

* classification: compares ``features+automl`` (hand-crafted features + MLPilot AutoML, CPU),
  ``embeddings+linear:<encoder>`` (frozen pretrained encoder + logistic regression) and
  ``cnn`` / ``finetune:<model>`` (deep models when PyTorch is present), keeps the best;
* speech_recognition: an inference workflow (Whisper / wav2vec2) evaluated with WER / CER against the
  dataset's transcripts;
* anomaly_detection: ``AnomalyDetector`` fitted on the (normal) recordings;
* sound_event_detection: a ``SoundEventDetector`` over the best clip classifier.
"""

from __future__ import annotations

import importlib.util
import time
from typing import Any

import numpy as np
import polars as pl


def _has(m: str) -> bool:
    return importlib.util.find_spec(m) is not None


def recommend(dataset, *, report=None, accelerator: str = "auto") -> dict:
    from .encoders import _device
    ds = dataset
    gpu = _device(accelerator) in ("cuda", "mps")
    torch_ok = _has("torch")
    n = len(ds.items)
    stats = report.stats if report is not None else {}
    speechy = stats.get("speech_clip_share", 0) > 0.5
    actions: list = []
    if ds.transcripts is not None and sum(t is not None for t in ds.transcripts) >= 0.5 * n:
        task, model = "speech_recognition", "whisper-small" if not gpu else "whisper-turbo"
        why = "transcripts are available: evaluate / fine-tune speech-to-text"
        actions += ["Run speech-to-text and measure WER / CER against the transcripts",
                    "Check speaker leakage between training and testing"]
    elif ds.labels is not None and sum(v is not None for v in ds.labels) >= 0.5 * n:
        k = len({str(v) for v in ds.labels if v is not None})
        if k == 1:
            task, model = "anomaly_detection", "gaussian log-mel patches"
            why = "a single class (normal recordings): learn normal sound, flag deviations"
        else:
            task = "classification"
            model = ("finetune:ast" if gpu and n >= 2000 else "cnn" if torch_ok and n >= 500 else "features+automl")
            why = f"{k} labelled classes, {n} clips" + ("" if gpu else ", CPU only")
        actions.append("Train and compare audio classifiers (AutoAudio)")
    elif speechy:
        task, model = "speech_analytics", "whisper + diarization"
        why = "unlabelled speech: transcribe, find speakers and languages"
        actions += ["Run speech-to-text transcription", "Identify languages and speakers (diarization)",
                    "Find recordings with low speech intelligibility (speech_quality)"]
    else:
        task, model = "exploration", "embeddings + clustering"
        why = "unlabelled non-speech audio: cluster, search and label a sample, or detect anomalies"
        actions += ["Cluster recordings and label one example per cluster", "Use SoundEventDetector / classify_sounds to tag events"]
    for sev, kind, msg in (report.issues if report is not None else []):
        if kind == "split_leakage":
            actions.insert(0, "Fix leakage between splits (leakage_safe_split)")
        elif kind in ("exact_duplicates", "perceptual_duplicates"):
            actions.append("Remove duplicate recordings")
        elif kind in ("very_noisy", "hum"):
            actions.append("Detect and reduce background noise (reduce_noise / enhance_speech / notch)")
        elif kind == "label_issues":
            actions.append("Review clips whose label looks wrong")
        elif kind == "duration_spread":
            actions.append("Segment long recordings with VAD / fixed windows to a common length")
        elif kind == "class_imbalance":
            actions.append("Balance classes (augmentation, class weights)")
        elif kind in ("clipping",):
            actions.append("Repair or exclude clipped recordings (repair_clipping)")
    if speechy and task != "speech_recognition" and "Run speech-to-text transcription" not in actions:
        actions.append("Run speech-to-text transcription to enable text analytics")
    actions = list(dict.fromkeys(actions))                 # unique, order kept
    return {"task": task, "model": model, "why": why, "actions": actions, "accelerator": "gpu" if gpu else "cpu"}


class _FeatureAutoML:
    def __init__(self, budget: float, seed: int):
        self.budget, self.seed = budget, seed

    def fit(self, clips, y):
        from ..automl import AutoML
        from .encoders import handcrafted_vector
        X = np.vstack([handcrafted_vector(c) for c in clips])
        self.cols = [f"f{i}" for i in range(X.shape[1])]
        df = pl.DataFrame(X, schema=self.cols).with_columns(pl.Series("label", [str(v) for v in y]))
        self.model = AutoML("label", time_budget=max(10, self.budget), verbose=False, seed=self.seed).fit(df)
        self.classes_ = sorted({str(v) for v in y})
        return self

    def _frame(self, clips):
        from ._io import audio_list, load
        from .encoders import handcrafted_vector
        return pl.DataFrame(np.vstack([handcrafted_vector(load(c)) for c in audio_list(clips)]), schema=self.cols)

    def predict(self, clips):
        return [str(v) for v in self.model.predict(self._frame(clips)).to_list()]

    def predict_proba(self, clips):
        p = self.model.predict_proba(self._frame(clips))
        return pl.DataFrame({c: p[f"proba_{c}"] if f"proba_{c}" in p.columns else pl.Series([0.0] * p.height) for c in self.classes_})


class _EmbeddingLinear:
    def __init__(self, model: str):
        from .encoders import AudioEncoder
        self.encoder = AudioEncoder(model)

    def fit(self, clips, y):
        from sklearn.linear_model import LogisticRegression
        X = self.encoder.encode(clips)
        self.clf = LogisticRegression(max_iter=3000, C=2.0).fit(X, [str(v) for v in y])
        self.classes_ = [str(c) for c in self.clf.classes_]
        return self

    def predict(self, clips):
        from ._io import audio_list
        return [str(v) for v in self.clf.predict(self.encoder.encode(audio_list(clips)))]

    def predict_proba(self, clips):
        from ._io import audio_list
        p = self.clf.predict_proba(self.encoder.encode(audio_list(clips)))
        return pl.DataFrame({c: p[:, j] for j, c in enumerate(self.classes_)})


class AutoAudio:
    def __init__(self, task: str = "auto", *, model: str = "auto", accelerator: str = "auto", candidates=None,
                 time_budget: float = 120, epochs: int = 15, test_size: float = 0.2, seed: int = 0, verbose: bool = True):
        self.task, self.model, self.accelerator, self.candidates = task, model, accelerator, candidates
        self.time_budget, self.epochs, self.test_size, self.seed, self.verbose = time_budget, epochs, test_size, seed, verbose
        self.best_: Any = None
        self.best_name_: str | None = None
        self.leaderboard_: pl.DataFrame | None = None
        self.results_: dict = {}

    def _candidates(self):
        if self.candidates:
            return list(self.candidates)
        if self.model not in ("auto", None):
            return [self.model]
        out = ["features+automl", "embeddings+linear:handcrafted"]
        if _has("torch"):
            out.append("cnn")
        return out

    def fit(self, dataset, labels=None):
        from sklearn.model_selection import train_test_split

        from ._io import audio_list
        from .dataset import AudioDataset
        ds = dataset if isinstance(dataset, AudioDataset) else AudioDataset(audio_list(dataset), labels)
        task = recommend(ds, accelerator=self.accelerator)["task"] if self.task == "auto" else self.task
        self.task_ = task
        if task == "speech_recognition":
            return self._fit_asr(ds)
        if task == "anomaly_detection":
            from .sound import AnomalyDetector
            ok = ds.readable_indices()
            self.best_ = AnomalyDetector().fit([ds.clip(i) for i in ok])
            self.best_name_ = "anomaly:gaussian"
            self.leaderboard_ = pl.DataFrame([{"candidate": self.best_name_, "status": "ok",
                                               "threshold": round(self.best_.threshold_, 4)}])
            return self
        idx = [i for i in ds.readable_indices() if ds.labels is not None and ds.labels[i] is not None]
        y = [str(ds.labels[i]) for i in idx]
        strat = y if min(np.unique(y, return_counts=True)[1]) >= 2 else None
        tr, te = train_test_split(idx, test_size=self.test_size, random_state=self.seed, stratify=strat)
        tr_c, te_c = [ds.clip(i) for i in tr], [ds.clip(i) for i in te]
        tr_y, te_y = [str(ds.labels[i]) for i in tr], [str(ds.labels[i]) for i in te]
        rows, models = [], {}
        start = time.perf_counter()
        for cand in self._candidates():
            if time.perf_counter() - start > self.time_budget and models:
                rows.append({"candidate": cand, "status": "skipped: time budget"})
                continue
            t0 = time.perf_counter()
            try:
                if cand == "features+automl":
                    model = _FeatureAutoML(self.time_budget / 3, self.seed).fit(tr_c, tr_y)
                elif cand.startswith("embeddings+linear"):
                    model = _EmbeddingLinear(cand.partition(":")[2] or "handcrafted").fit(tr_c, tr_y)
                elif cand == "cnn" or cand.startswith("finetune"):
                    from .models import AudioClassifier
                    bb = "cnn" if cand == "cnn" else cand.partition(":")[2]
                    model = AudioClassifier(bb, epochs=self.epochs, device=self.accelerator, seed=self.seed,
                                            verbose=False).fit(tr_c, tr_y)
                else:
                    raise ValueError(f"unknown candidate {cand!r}")
                pred = model.predict(te_c)
                from sklearn.metrics import f1_score
                acc = float(np.mean([str(a) == b for a, b in zip(pred, te_y)]))
                f1 = float(f1_score(te_y, [str(p) for p in pred], average="macro", zero_division=0))
                models[cand] = model
                rows.append({"candidate": cand, "status": "ok", "accuracy": round(acc, 4), "f1_macro": round(f1, 4),
                             "seconds": round(time.perf_counter() - t0, 2)})
            except ImportError as exc:
                rows.append({"candidate": cand, "status": f"skipped: {exc}"})
            if self.verbose:
                print(rows[-1])
        ok = [r for r in rows if r["status"] == "ok"]
        if not ok:
            raise RuntimeError("no candidate could be trained: " + "; ".join(r["status"] for r in rows))
        best = max(ok, key=lambda r: (r["f1_macro"], r["accuracy"]))
        self.best_name_, self.best_ = best["candidate"], models[best["candidate"]]
        self.leaderboard_ = pl.DataFrame(rows)
        self.test_ = (te_c, te_y)
        return self

    def _fit_asr(self, ds):
        from .metrics import cer, wer
        from .speech import transcribe
        model = "auto" if self.model in ("auto", None) else self.model
        idx = [i for i in ds.readable_indices() if ds.transcripts[i] is not None]
        hyps = [transcribe(ds.clip(i), model=model, word_timestamps=False)["text"] for i in idx]
        refs = [ds.transcripts[i] for i in idx]
        self.results_ = {"wer": wer(refs, hyps), "cer": cer(refs, hyps), "n": len(idx)}
        self.predictions_ = pl.DataFrame({"audio": [ds.names[i] for i in idx], "reference": refs, "hypothesis": hyps})
        self.best_name_ = f"asr:{model}"
        self.leaderboard_ = pl.DataFrame([{"candidate": self.best_name_, "status": "ok", **self.results_}])
        return self

    def predict(self, audio):
        if self.task_ == "speech_recognition":
            from ._io import audio_list
            from .speech import transcribe
            return [transcribe(a, model=self.best_name_.removeprefix("asr:"))["text"] for a in audio_list(audio)]
        if self.task_ == "anomaly_detection":
            return self.best_.score_many(audio)
        return self.best_.predict(audio)

    def predict_proba(self, audio):
        return self.best_.predict_proba(audio)

    def evaluate(self, audio=None, labels=None):
        if self.task_ == "speech_recognition":
            return self.results_
        from .metrics import audio_classification_report
        audio, labels = (audio, labels) if audio is not None else self.test_
        p = self.best_.predict_proba(audio)
        P = p.to_numpy() if isinstance(p, pl.DataFrame) else np.asarray(p)
        return audio_classification_report([str(v) for v in labels], P, list(self.best_.classes_))

    def explain(self, audio, *, method: str = "auto"):
        from .explain import explain
        return explain(self.best_, audio, method=method)

    def export(self, path, *, format: str = "onnx"):
        if hasattr(self.best_, "export"):
            return self.best_.export(path, format=format)
        raise NotImplementedError(f"export of '{self.best_name_}': save it with mlpilot.save / the model registry")

    def summary(self) -> str:
        lines = [f"AutoAudio ({self.task_}): best = {self.best_name_}"]
        if self.leaderboard_ is not None:
            for r in self.leaderboard_.iter_rows(named=True):
                lines.append("  " + ", ".join(f"{k}={v}" for k, v in r.items() if v is not None))
        return "\n".join(lines)
