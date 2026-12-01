"""mlpilot.audio: dataset intelligence, signal processing, augmentation, speech, sound, music, models,
metrics, explanations, leakage, drift, AutoAudio - on synthetic signals (no downloads)."""

import importlib.util
import shutil
import zlib
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from scipy.io import wavfile
from scipy.signal import lfilter

import mlpilot

A = mlpilot.audio
SR = 16000
HAS_TORCH = importlib.util.find_spec("torch") is not None


def _rng(*key):
    return np.random.default_rng(zlib.crc32("|".join(map(str, key)).encode()))


def _write(path, x, sr=SR):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(path, sr, (np.clip(x, -1, 1) * 32767).astype(np.int16))


def tone(seed, seconds=1.0):
    r = _rng("tone", seed)
    t = np.arange(int(seconds * SR)) / SR
    f = r.uniform(200, 900)
    return sum(0.3 / k * np.sin(2 * np.pi * f * k * t) for k in range(1, 4)) * np.minimum(1, t * 20) + 0.003 * r.standard_normal(len(t))


def noise(seed, seconds=1.0):
    r = _rng("noise", seed)
    x = lfilter([1], [1, -r.uniform(0.5, 0.95)], r.standard_normal(int(seconds * SR)))
    return 0.25 * x / np.abs(x).max()


def chirp(seed, seconds=1.0):
    r = _rng("chirp", seed)
    t = np.arange(int(seconds * SR)) / SR
    f0, f1 = r.uniform(100, 400), r.uniform(2000, 5000)
    return 0.4 * np.sin(2 * np.pi * (f0 * t + (f1 - f0) / (2 * seconds) * t ** 2)) + 0.003 * r.standard_normal(len(t))


def voice(f0, seconds, seed, formants=(700, 1200, 2600)):
    r = _rng("voice", f0, seed)
    n = int(seconds * SR)
    t = np.arange(n) / SR
    f = f0 * (1 + 0.08 * np.sin(2 * np.pi * 0.7 * t + r.uniform(0, 6))) * (1 + 0.01 * r.standard_normal(n))
    phase = np.cumsum(2 * np.pi * f / SR)
    y = np.sign(np.sin(phase)) * 0.5 + 0.5 * np.sin(phase)
    for fm in formants:
        rr = np.exp(-np.pi * 90 / SR)
        th = 2 * np.pi * fm / SR
        y = lfilter([1 - rr], [1, -2 * rr * np.cos(th), rr * rr], y)
    y = y * 0.5 * (1 + np.sin(2 * np.pi * 4.0 * t - np.pi / 2)) ** 1.5
    return 0.3 * y / (np.abs(y).max() + 1e-9)


def conversation():
    parts, turns, t = [], [], 0.0
    r = _rng("conv")
    for k in range(6):
        spk = "A" if k % 2 == 0 else "B"
        d = float(r.uniform(1.5, 2.5))
        parts.append(voice(110 if spk == "A" else 230, d, k, (650, 1100, 2500) if spk == "A" else (850, 1700, 3000)))
        turns.append((round(t, 3), round(t + d, 3), spk))
        t += d
        gap = float(r.uniform(0.4, 0.8))
        parts.append(0.001 * r.standard_normal(int(gap * SR)))
        t += gap
    return A.Clip(np.concatenate(parts), SR, "conversation"), turns


def machine(seed, anomalous=False, seconds=2.0):
    r = _rng("machine", seed)
    t = np.arange(int(seconds * SR)) / SR
    f = 120 * (1 + 0.002 * r.standard_normal())
    x = sum(0.15 / k * np.sin(2 * np.pi * f * k * t + r.uniform(0, 6)) for k in range(1, 6)) + 0.02 * r.standard_normal(len(t))
    if anomalous:
        for s in r.uniform(0.2, seconds - 0.2, 5):
            i = int(s * SR)
            k = np.arange(400)
            x[i:i + 400] += 0.6 * np.exp(-k / 60) * np.sin(2 * np.pi * 3200 * k / SR)
    return A.Clip(x, SR)


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    root = tmp_path_factory.mktemp("audio")
    for split, n in (("train", 10), ("test", 4)):
        for kind, fn in (("tone", tone), ("noise", noise), ("chirp", chirp)):
            for i in range(n):
                _write(root / split / kind / f"{kind}_{split}_{i:02d}.wav", fn(f"{split}{i}"))
    shutil.copy(root / "train" / "tone" / "tone_train_00.wav", root / "train" / "tone" / "tone_train_dup.wav")
    shutil.copy(root / "train" / "tone" / "tone_train_01.wav", root / "test" / "tone" / "tone_test_leak.wav")
    _write(root / "train" / "noise" / "noise_train_wrong.wav", chirp("wrong"))
    (root / "train" / "chirp" / "chirp_train_corrupt.wav").write_bytes(b"RIFF not really")
    return root


@pytest.fixture(scope="module")
def ds(root):
    return A.load(root)


@pytest.fixture(scope="module")
def report(ds):
    return ds.analyze()


def _train(ds):
    tr = ds.split("train")
    return tr.subset([i for i in range(len(tr)) if "corrupt" not in tr.items[i]])


# ── dataset intelligence ─────────────────────────────────────────────────────

def test_load_layouts_and_manifest(root, ds, tmp_path):
    assert len(ds) == 3 * 14 + 4 and set(ds.splits) == {"train", "test"} and set(ds.labels) == {"tone", "noise", "chirp"}
    flat = A.load(root / "train")
    assert flat.splits is None and "tone" in set(flat.labels)
    manifest = pl.DataFrame({"audio": ds.items[:3], "label": ["a", "b", "c"], "transcript": ["x", "y", "z"], "speaker": ["s1", "s1", "s2"]})
    m = A.load(manifest)
    assert m.labels == ["a", "b", "c"] and m.transcripts == ["x", "y", "z"]
    _write(tmp_path / "utt1.wav", tone(1))
    (tmp_path / "utt1.txt").write_text("hello world", encoding="utf-8")
    assert A.load(tmp_path).transcripts == ["hello world"]


def test_intelligence_report(report, tmp_path):
    kinds = {k for _, k, _ in report.issues}
    assert {"unreadable", "exact_duplicates", "label_issues", "split_leakage"} <= kinds
    assert 0 < report.readiness < 100 and report.hours > 0 and report.stats["duplicate_share"] > 0
    assert report.label_issues.filter(pl.col("audio").str.contains("noise_train_wrong"))["suggested"][0] == "chirp"
    assert report.recommendation["task"] == "classification"
    assert report.actions[0].startswith("Fix leakage")
    assert {"duration", "snr_db", "bandwidth_hz", "speech_ratio", "hum"} <= set(report.measures.columns)
    assert "Audio Dataset Intelligence Report" in report.summary()
    page = report.save_html(tmp_path / "r.html").read_text(encoding="utf-8")
    assert "Total audio hours" in page and "Recommended actions" in page


def test_leakage_and_safe_split(ds, tmp_path):
    lk = ds.leakage()
    assert lk.leaked and "exact_duplicate" in set(lk.findings["kind"])
    spk = A.detect_leakage({"train": ds.items[:3], "test": ds.items[3:6]}, speakers={"train": ["x", "y", "z"], "test": ["x", "q", "r"]})
    assert "same_speaker" in set(spk.findings["kind"])
    for i in range(4):
        _write(tmp_path / f"call7_seg{i}.wav", voice(110, 0.6, i))
    segs = sorted(str(p) for p in tmp_path.glob("call7_seg*.wav"))
    rec = A.detect_leakage({"train": segs[:2], "test": segs[2:]})
    assert "same_recording" in set(rec.findings["kind"])
    split = A.leakage_safe_split(ds.items, speakers=[f"s{i // 3}" for i in range(len(ds.items))], test_size=0.25)
    tr_spk = {i // 3 for i in split["train"]}
    assert not any(i // 3 in tr_spk for i in split["test"])


def test_versioning(ds, tmp_path):
    ds.commit(tmp_path / "repo", "clips", pipeline={"sr": 16000})
    v2 = A.AudioDataset(ds.items[1:], ["x"] + ds.labels[2:], splits=ds.splits[1:])
    v2.commit(tmp_path / "repo", "clips")
    diff = mlpilot.vision.diff_versions(tmp_path / "repo", "clips", 1, 2)
    assert diff["removed"] == [ds.items[0]] and diff["changed_label"] == [ds.items[1]]


# ── signal processing and augmentation ───────────────────────────────────────

def test_denoise_filters_hum():
    clean = A.Clip(voice(120, 2, 1), SR)
    noisy = A.add_noise(clean, snr_db=5, seed=1)
    assert A.snr(clean, noisy) == pytest.approx(5, abs=0.2)
    den = A.reduce_noise(noisy)
    assert A.snr(clean, den) > A.snr(clean, noisy) + 3
    assert A.stoi(clean, clean) == pytest.approx(1.0, abs=1e-3) and A.stoi(clean, den) > A.stoi(clean, noisy)
    assert 0 < A.stoi(clean, noisy, extended=True) < 1
    hum = A.Clip(clean.x + 0.1 * np.sin(2 * np.pi * 50 * np.arange(len(clean.x)) / SR), SR)
    assert A.detect_hum(hum) == 50.0 and A.detect_hum(A.notch(hum, 50)) is None and A.detect_hum(clean) is None
    for fn in (A.highpass, A.lowpass, A.bandpass, A.compress, A.normalize, A.enhance_speech, A.dereverberate):
        assert len(fn(noisy).x) == len(noisy.x)
    clipped = A.Clip(np.clip(clean.x * 4, -1, 1), SR)
    assert np.abs(A.repair_clipping(clipped).x).max() < 1.0
    tel = A.bandpass(clean, 300, 3400)
    assert A.speech.effective_bandwidth(tel) < A.speech.effective_bandwidth(A.Clip(noise(0, 2), SR))


def test_reverb_and_rt60():
    c = conversation()[0]
    est = A.estimate_rt60(A.add_reverb(c, rt60=0.8))
    assert est is not None and est > (A.estimate_rt60(c) or 0) and 0.3 < est < 1.6
    assert len(A.synthetic_rir(SR, room="hall")) > len(A.synthetic_rir(SR, room="small"))


def test_separation():
    mix = A.Clip(tone(1, 2) + 0.3 * (np.arange(2 * SR) % 4000 < 200), SR)
    h, p = A.hpss(mix)
    assert len(h.x) == len(mix.x) and A.rms(p.x) > 0 if hasattr(A, "rms") else True
    nmf = A.separate_sources(mix, method="nmf", n_sources=2)
    assert set(nmf) == {"source_0", "source_1"}
    assert set(A.separate_sources(mix, method="hpss")) == {"harmonic", "percussive"}


def test_augmentations():
    c = A.Clip(voice(120, 1.0, 2), SR)
    assert A.time_stretch(c, 1.25).duration == pytest.approx(0.8, abs=0.02)
    f0 = A.pitch_track(c)
    up = A.pitch_track(A.pitch_shift(c, 12))
    assert np.median(up[up > 0]) / np.median(f0[f0 > 0]) == pytest.approx(2.0, rel=0.08)
    assert A.speed_perturb(c, 1.1).duration == pytest.approx(1 / 1.1, abs=0.01)
    assert A.mix(c, A.Clip(noise(1), SR), snr_db=3).duration == c.duration
    assert A.random_crop(c, 0.5).duration == 0.5
    assert A.gain(c, -6).x.max() == pytest.approx(c.x.max() * 10 ** (-6 / 20), rel=1e-3)
    aug = A.AudioAugmenter()
    assert np.array_equal(aug(c, seed=3).x, aug(c, seed=3).x)
    spec = A.melspectrogram(c.x, SR)
    masked = A.spec_augment(spec, freq_masks=2, time_masks=2, time_warp=5, seed=1)
    assert masked.shape == spec.shape and not np.allclose(masked, spec)
    assert len(A.colored_noise(1000, "pink")) == 1000


# ── speech ───────────────────────────────────────────────────────────────────

def test_vad_diarization_der():
    c, turns = conversation()
    segs = A.detect_speech(c)
    assert len(segs) == 6
    for (s, e), (rs, re_, _) in zip(segs, turns):
        assert abs(s - rs) < 0.25 and abs(e - re_) < 0.25
    hyp = A.diarize(c)
    assert {t.speaker for t in hyp} == {"SPEAKER_00", "SPEAKER_01"}
    assert A.der(turns, hyp)["der"] < 0.1
    assert A.diarize(c, num_speakers=2) and A.speaker_stats(hyp).height == 2
    assert A.turns_frame(hyp).height == len(hyp)


def test_speakers_verification_identification():
    a1, a2 = A.Clip(voice(110, 2, 1, (650, 1100, 2500)), SR), A.Clip(voice(112, 2, 2, (650, 1100, 2500)), SR)
    b1 = A.Clip(voice(230, 2, 3, (850, 1700, 3000)), SR)
    v = A.SpeakerVerifier()
    assert v.verify(a1, a2)["same_speaker"] and not v.verify(a1, b1)["same_speaker"]
    v.calibrate([(a1, a2), (a1, b1), (a2, b1)], [1, 0, 0])
    assert v.eer_ == 0.0
    with pytest.raises(PermissionError):
        A.SpeakerRegistry().enroll("x", a1)
    reg = A.SpeakerRegistry().enroll("A", a1, consent=True).enroll("B", b1, consent=True)
    assert reg.identify(a2)["speaker"] == "A"
    reg.remove("A")
    assert "A" not in reg.voiceprints


def test_quality_prosody_keywords_punctuation():
    c, _ = conversation()
    q = A.speech_quality(c)
    assert q["snr_db"] > 20 and 1 <= q["quality"] <= 5 and q["intelligibility"] in ("good", "fair", "poor")
    noisy = A.speech_quality(A.add_noise(c, snr_db=0))
    assert noisy["quality"] < q["quality"]
    p = A.prosody(c)
    assert p["pause_count"] == 5 and 90 < p["pitch_mean"] < 260
    kw = A.Clip(c.x[int(0.3 * SR):int(1.0 * SR)], SR)
    hits = A.spot_keywords(c, {"word": kw}, threshold=0.2)
    assert any(abs(h["start"] - 0.3) < 0.1 for h in hits)
    tr = {"words": [{"word": "Hello", "start": 0.1, "end": 0.4, "probability": 0.9}, {"word": "refund,", "start": 0.5, "end": 0.9}]}
    assert A.spot_keywords(None, ["refund"], transcript=tr)[0]["start"] == 0.5
    assert A.punctuate("hello there i am fine") == "Hello there I am fine."


# ── sound ────────────────────────────────────────────────────────────────────

def _beeps():
    sig = np.zeros(SR * 4)
    for s in (0.5, 1.5, 2.7):
        i = int(s * SR)
        sig[i:i + 3200] += 0.5 * np.sin(2 * np.pi * 800 * np.arange(3200) / SR) * np.exp(-np.arange(3200) / 1200)
    return A.Clip(sig + 0.002 * np.random.default_rng(0).standard_normal(len(sig)), SR)


def test_events_onsets_impulses_sed():
    c = _beeps()
    ev = A.detect_events(c)
    assert [round(e["start"], 1) for e in ev] == [0.5, 1.5, 2.7]
    assert A.count_events(c) == 3 and np.allclose(A.detect_onsets(c), [0.49, 1.49, 2.69], atol=0.03)
    bang = 0.003 * np.random.default_rng(1).standard_normal(SR * 3)
    k = np.arange(4000)
    bang[SR:SR + 4000] += 0.9 * np.random.default_rng(2).standard_normal(4000) * np.exp(-k / 500)
    imp = A.detect_impulses(A.Clip(bang, SR))
    assert len(imp) == 1 and abs(imp[0]["time"] - 1.0) < 0.05
    assert A.detect_impulses(conversation()[0]) == []
    assert A.detect_dangerous(A.Clip(bang, SR))[0]["kind"] == "impulse"
    sed = A.SoundEventDetector(lambda clip: {"beep": min(1.0, float(np.sqrt(np.mean(clip.x ** 2))) * 20)},
                               window=0.25, hop=0.05).detect(c)
    assert len(sed) == 3 and all(e["label"] == "beep" for e in sed)
    ref = [{"label": "beep", "start": e["start"], "end": e["end"]} for e in ev]
    assert A.event_metrics(ref, sed, onset_collar=0.3, offset_collar=None)["f1"] == 1.0
    assert A.segment_metrics(ref, sed, segment=0.5)["f1"] > 0.6


def test_anomaly_detection():
    normal = [machine(i) for i in range(10)]
    tests = [machine(100 + i) for i in range(3)] + [machine(200 + i, anomalous=True) for i in range(3)]
    for method in ("gaussian", "isolation_forest"):
        det = A.AnomalyDetector(method=method).fit(normal)
        flags = [det.score(t).anomaly for t in tests]
        assert flags[3:] == [True] * 3 and sum(flags[:3]) <= 1, method
    det = A.AnomalyDetector().fit(normal)
    res = det.score(tests[-1])
    assert res.segments(det.frame_threshold_) and det.score_many(tests).height == 6
    emb = A.AnomalyDetector(features="embedding").fit(normal)
    assert emb.score(tests[-1]).score > emb.score(tests[0]).score


def test_localization():
    src = np.random.default_rng(3).standard_normal(SR)
    pos = np.array([[0, 0], [0.2, 0], [0, 0.2]])
    for deg in (30, 60, 200):
        u = np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg))])
        up = np.interp(np.arange(len(src) * 8) / 8.0, np.arange(len(src)), src)
        chs = [np.roll(up, int(round(-(p @ u) / 343.0 * SR * 8)))[::8] for p in pos]
        assert abs((A.localize(np.array(chs), SR, mic_positions=pos)["azimuth_deg"] - deg + 180) % 360 - 180) < 4


# ── music ────────────────────────────────────────────────────────────────────

def _music(bpm=120, seconds=8.0, key_notes=(60, 64, 67)):
    t = np.arange(int(seconds * SR)) / SR
    x = np.zeros_like(t)
    for b in np.arange(0, seconds, 60 / bpm):
        i = int(b * SR)
        k = np.arange(min(800, len(x) - i))
        x[i:i + len(k)] += 0.5 * np.exp(-k / 120) * np.sin(2 * np.pi * 1000 * k / SR)
    for m in key_notes:
        x += 0.1 * np.sin(2 * np.pi * 440 * 2 ** ((m - 69) / 12) * t)
    return A.Clip(x / np.abs(x).max() * 0.8, SR)


def test_tempo_beats_key_chords():
    for bpm in (90, 120, 140):
        assert A.estimate_tempo(_music(bpm)) == pytest.approx(bpm, rel=0.04)
    beats = A.track_beats(_music(120))
    assert np.median(np.diff(beats)) == pytest.approx(0.5, abs=0.03)
    assert A.estimate_key(_music())["key"] == "C major"
    assert A.estimate_key(_music(key_notes=(57, 60, 64)))["key"] == "A minor"
    assert A.recognize_chords(_music())[0]["chord"] == "C"
    assert A.recognize_chords(_music(key_notes=(62, 65, 69)))[0]["chord"] == "Dm"


def test_melody_midi_fingerprint(tmp_path):
    out = []
    for m in (60, 62, 64, 65, 67):
        t = np.arange(int(0.4 * SR)) / SR
        f = 440 * 2 ** ((m - 69) / 12)
        out.append(0.4 * (np.sin(2 * np.pi * f * t) + 0.3 * np.sin(4 * np.pi * f * t)) * np.minimum(1, t * 50) * np.minimum(1, (0.4 - t) * 50))
    notes = A.transcribe_melody(A.Clip(np.concatenate(out), SR))
    assert [n["note"] for n in notes] == ["C4", "D4", "E4", "F4", "G4"]
    midi = A.write_midi(notes, tmp_path / "m.mid").read_bytes()
    assert midi[:4] == b"MThd" and midi.count(b"\x90") >= 5
    assert A.notes_frame(notes).height == 5
    refs = [conversation()[0]]
    refs.append(A.Clip(np.concatenate([voice(150, 3, 9), voice(200, 3, 10)]), SR))
    idx = A.FingerprintIndex()
    for i, r in enumerate(refs):
        idx.add(r, name=f"rec{i}")
    snip = A.add_noise(A.Clip(refs[0].x[SR * 4:SR * 9], SR), snr_db=5)
    best = idx.match(snip)[0]
    assert best["name"] == "rec0" and abs(best["offset_s"] - 4.0) < 0.1
    assert idx.match(machine(1))[0]["score"] < 5


def test_music_features_index_singing():
    f = A.music_features(_music())
    assert f["key"] == "C major" and abs(f["tempo"] - 120) < 5
    ix = A.MusicIndex([_music(90), _music(120, key_notes=(57, 60, 64)), _music(140, key_notes=(62, 65, 69))])
    assert ix.search(_music(92))[0][0] == "<clip 0>"
    assert "BPM" in A.analyze_music(_music()).summary()
    assert all({"start", "end", "singing", "score"} <= set(s) for s in A.detect_singing(conversation()[0])[:2])


# ── embeddings, metrics, explanations ────────────────────────────────────────

def test_encoder_index(ds, tmp_path):
    items = [ds.items[i] for i in ds.readable_indices()]
    enc = A.AudioEncoder("handcrafted", cache_dir=tmp_path)
    v = enc.encode(items)
    assert v.shape[0] == len(items) and np.allclose(np.linalg.norm(v, axis=1), 1) and np.allclose(enc.encode(items), v)
    assert A.AudioEncoder("auto").model == "handcrafted"
    hits = A.AudioIndex(items, encoder=enc).search(items[0], 3)
    assert hits[0][0] == items[0] and Path(hits[1][0]).parent.name == Path(items[0]).parent.name


def test_metrics():
    assert A.wer("the cat sat on the mat", "the cat sit on mat") == pytest.approx(2 / 6, abs=1e-3)
    d = A.wer("the cat", "a cat", details=True)
    assert d["substitutions"] == 1 and d["reference_units"] == 2
    assert A.wer("这部电影很好", "这部电影好") == pytest.approx(1 / 6, abs=1e-3)       # CJK per character
    assert A.cer("hello", "helo") == 0.2 and A.wer("Hello, World!", "hello world") == 0.0
    eer, thr = A.equal_error_rate([0.9, 0.8, 0.85, 0.3, 0.2, 0.75], [1, 1, 1, 0, 0, 0])
    assert eer == 0.0 and 0.75 <= thr <= 0.8 and A.min_dcf([0.9, 0.1], [1, 0]) == 0.0
    ref = [(0, 2, "A"), (2, 4, "B")]
    assert A.der(ref, [(0, 2, "x"), (2, 4, "y")])["der"] == 0.0
    assert A.der(ref, [(0, 4, "x")], collar=0)["der"] == pytest.approx(0.5, abs=0.01)
    x = np.sin(np.linspace(0, 100, SR))
    assert A.si_sdr(x, 3 * x) > 60 and A.snr(x, x + 0.1 * np.random.default_rng(0).standard_normal(SR)) == pytest.approx(17, abs=1)
    fm = A.frame_map([{"label": "e", "start": 1.0, "end": 2.0}], np.r_[np.zeros(20), np.ones(20), np.zeros(20)][:, None], ["e"], hop=0.05)
    assert fm["mAP"] == pytest.approx(1.0)


def test_explanations_gallery(ds, tmp_path):
    tr = _train(ds)
    model = A.AutoAudio(candidates=["embeddings+linear:handcrafted"], verbose=False).fit(tr)
    e = A.occlusion_saliency(model, tr.items[0], bands=4, time_steps=6)
    assert e.saliency.shape == (4, 6) and e.label in model.best_.classes_ and len(e.top_regions(2)) == 2
    assert e.image().size == (512, 128)
    te = ds.split("test")
    page = A.error_gallery(te.items, te.labels, ["tone"] * len(te), tmp_path / "g.html").read_text(encoding="utf-8")
    assert "data:audio/wav;base64," in page and "&rarr;" in page
    rob = A.robustness_report(model, te.items, te.labels, conditions=["noise_10db", "telephone"])
    assert rob["condition"].to_list() == ["clean", "noise_10db", "telephone"]


# ── drift, performance, AutoAudio ────────────────────────────────────────────

def test_drift_and_performance(ds):
    tr, te = _train(ds), ds.split("test")
    mon = A.AudioDriftMonitor(tr.items)
    assert not mon.check(te.items).drift
    shifted = [A.bandpass(A.add_noise(it, snr_db=0, seed=i), 300, 3400) for i, it in enumerate(te.items)]
    rep = mon.check(shifted)
    assert rep.drift and "embedding_auc" in {c.name for c in rep.checks if c.drift}
    pm = A.PerformanceMonitor(metric="wer", tolerance=0.05)
    pm.log(["hello world"] * 60, ["hello world"] * 60, period="w1")
    pm.log(["hello world"] * 60, ["hello word"] * 60, period="w2")
    assert pm.should_retrain()["retrain"] and pm.report().height == 2
    with pytest.raises(ValueError):
        A.PerformanceMonitor(metric="nope")


def test_autoaudio_and_recommend(ds):
    tr, te = _train(ds), ds.split("test")
    auto = A.AutoAudio(candidates=["features+automl", "embeddings+linear:handcrafted"], time_budget=30, verbose=False).fit(tr)
    assert auto.evaluate(te.items, te.labels).metrics["accuracy"] >= 0.7 and "AutoAudio" in auto.summary()
    normal = A.AudioDataset([machine(i) for i in range(8)])
    anom = A.AutoAudio(task="anomaly_detection").fit(normal)
    assert anom.predict([machine(300, anomalous=True)])["anomaly"][0]
    assert A.recommend(A.AudioDataset(ds.items[:4], transcripts=["a"] * 4))["task"] == "speech_recognition"
    assert A.recommend(A.AudioDataset(ds.items[:4], ["normal"] * 4))["task"] == "anomaly_detection"
    assert A.recommend(A.AudioDataset(ds.items[:4]))["task"] == "exploration"


def test_generation_and_missing_backends():
    assert A.tone(440, 0.5).duration == 0.5 and A.chirp().duration == 1.0 and A.noise(color="pink").duration == 1.0
    if importlib.util.find_spec("transformers") is None:
        for call in (lambda: A.transcribe(A.tone(), backend="transformers"), lambda: A.synthesize_speech("hi"),
                     lambda: A.AudioEncoder("wav2vec2").encode(A.tone())):
            with pytest.raises(ImportError, match="transformers"):
                call()
    if importlib.util.find_spec("pyannote") is None:
        with pytest.raises(ImportError, match="pyannote"):
            A.diarize(A.tone(), method="pyannote")
    with pytest.raises(ImportError, match="demucs"):
        A.separate_sources(A.tone(), method="demucs") if importlib.util.find_spec("demucs") is None else (_ for _ in ()).throw(ImportError("demucs"))


# ── deep models (PyTorch) ────────────────────────────────────────────────────

@pytest.mark.skipif(not HAS_TORCH, reason="needs torch")
def test_cnn_classifier_onnx_ssl(ds, tmp_path):
    tr, te = _train(ds), ds.split("test")
    clf = A.AudioClassifier("cnn", epochs=6, duration=1.0, batch_size=8, patience=None, verbose=False,
                            checkpoint_dir=tmp_path / "ck").fit(tr)
    assert clf.evaluate(te.items, te.labels)["accuracy"] >= 0.75 and (tmp_path / "ck" / "last.pt").exists()
    assert clf.predict_proba(te.items[:2]).columns == clf.classes_ and clf.embed(te.items[:2]).shape[0] == 2
    clf.save(tmp_path / "m")
    back = A.AudioClassifier.load(tmp_path / "m")
    assert back.predict(te.items) == clf.predict(te.items)
    if importlib.util.find_spec("onnxruntime"):
        onnx = A.OnnxAudioClassifier(clf.export(tmp_path / "m.onnx"))
        assert onnx.predict(te.items) == clf.predict(te.items)
    assert len(A.AudioClassifier.load(tmp_path / "m").quantize().predict(te.items[:2])) == 2
    g = A.gradient_saliency(clf, te.items[0])
    assert g.saliency.shape[0] == clf.n_mels and g.label in clf.classes_
    state = A.pretrain_contrastive(tr.items[:16], epochs=1, batch_size=8, duration=0.5, verbose=False)
    ssl = A.AudioClassifier("cnn", init=state, epochs=1, duration=1.0, verbose=False, patience=None).fit(tr)
    assert set(ssl.predict(te.items[:3])) <= set(ssl.classes_)
    ml = A.AudioClassifier("cnn", epochs=1, duration=1.0, verbose=False).fit(tr.items[:12], [[lab, "sound"] for lab in tr.labels[:12]])
    assert ml.multilabel_ and all(isinstance(p, list) for p in ml.predict(te.items[:2]))
