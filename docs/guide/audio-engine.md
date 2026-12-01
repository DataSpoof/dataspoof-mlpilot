# Audio intelligence: speech, sound, music and AutoAudio

`mlpilot.audio` follows the same path as the vision and text engines:

> dataset intelligence → preparation → embeddings → models → evaluation → production

Its core needs only NumPy and SciPy. Pretrained models are optional, and only used when you name
one. Downloads are explicit: `prefetch(...)` fetches models up front, `revision=` pins a version, and
`offline=True` (or `HF_HUB_OFFLINE=1`) never touches the network.

```bash
pip install "dataspoof-mlpilot[audio]"          # core + FLAC / OGG / MP3 decoding
pip install "dataspoof-mlpilot[audio-models]"   # + PyTorch, transformers (wav2vec2, HuBERT, WavLM, Whisper, AST, CLAP)
pip install "dataspoof-mlpilot[speech]"         # + faster-whisper, SpeechBrain
```

```python
import mlpilot

ds = mlpilot.audio.load("./calls")              # root/<class>/*.wav, root/<train|test>/<class>/*.wav, CSV manifest
report = ds.analyze()                           # Audio Dataset Intelligence Report
print(report.summary()); report.save_html("audio_report.html")
mlpilot.audio.recommend(ds)                     # task + recommended actions

auto = mlpilot.audio.AutoAudio(task="auto", model="auto", accelerator="auto").fit(ds)
print(auto.summary()); auto.evaluate().summary(); auto.export("model.onnx")
```

## 1. Audio Dataset Intelligence Report

`ds.analyze()` reports:

| Area | What it covers |
|---|---|
| Size | Recordings, total hours, duration pattern |
| Duplicates | Exact duplicates, and perceptual ones (embeddings confirmed by audio fingerprints) |
| Quality | Low-quality share: clipping, mostly silent, too short, SNR below 5 dB |
| Noise | Profile of the background: hum, hiss, rumble, babble |
| Environment | Telephone band, noisy, indoor, quiet studio |
| Speech | Share of clips with speech; estimated distinct speakers |
| Languages | Distribution, with `language_fn=` |
| Structure | Acoustic clusters, outliers |
| Labels | Clips whose label disagrees with similar-sounding clips; class and speaker balance |
| Leakage | The same file, recording, copy or speaker in train and test |

It ends with a readiness score and recommended actions, such as:

- run speech-to-text;
- identify languages and speakers;
- reduce background noise;
- fix speaker leakage;
- segment long recordings.

`report.save_html()` writes the dashboard-style page.

## 2. Signal processing and augmentation

| Need | Functions |
|---|---|
| Filtering | `highpass`, `lowpass`, `bandpass` (telephone band), `notch` (50 / 60 Hz hum and harmonics) |
| Noise | `reduce_noise` (spectral gating), `enhance_speech` (DSP chain, or DeepFilterNet when installed) |
| Room | `dereverberate`, `estimate_rt60`, `add_reverb`, `synthetic_rir` |
| Level | `compress`, `normalize`, `repair_clipping` |
| Sources | `hpss`, `separate_sources` (Demucs when installed, else NMF) |
| Augmentation | `time_stretch`, `pitch_shift`, `speed_perturb`, `add_noise` (white / pink / brown or a recording, at an SNR), `mix`, `gain`, `time_shift`, `random_crop`, `spec_augment`, `AudioAugmenter` |
| Library adapters | `audiomentations_pipeline`, `pedalboard_pipeline` |

## 3. Speech intelligence

```python
mlpilot.audio.detect_speech(clip)               # VAD -> [(start, end)]; method="silero" / "webrtc"
mlpilot.audio.diarize(clip)                     # who spoke when (CPU); method="pyannote" with a HF token
mlpilot.audio.transcribe(clip, model="small")   # faster-whisper / whisper / transformers: text, words, language
mlpilot.audio.transcribe_with_speakers(clip)    # [{"speaker", "start", "end", "text"}]
mlpilot.audio.SpeakerVerifier().calibrate(pairs, same).verify(a, b)
mlpilot.audio.SpeakerRegistry().enroll("Asha", clips, consent=True).identify(clip)
mlpilot.audio.identify_language(clip); mlpilot.audio.recognize_emotion(clip); mlpilot.audio.classify_accent(clip)
mlpilot.audio.punctuate(text)                   # rules; model="auto" for a neural model
mlpilot.audio.spot_keywords(clip, {"refund": example_clip})    # or words from a transcript
mlpilot.audio.speech_quality(clip)              # SNR, clipping, reverberation, bandwidth, hum -> 1-5 quality
mlpilot.audio.prosody(clip)                     # pitch, energy, speaking rate, pauses
```

Identifying known speakers needs their consent: `enroll(..., consent=True)` is required.

## 4. Sound intelligence

| Task | API |
|---|---|
| Sound and scene classification | `classify_sounds` (AST, AudioSet's 527 classes; CLAP zero-shot with `labels=`), `classify_scene` |
| Sound events with timestamps | `SoundEventDetector(classifier).detect(clip)`, `detect_events`, `detect_onsets` |
| Machine and environment anomalies | `AnomalyDetector().fit(normal_clips).score(clip)`: clip scores and anomalous time ranges |
| Gunshot / explosion / slam candidates | `detect_impulses`, `detect_dangerous`. These are leads for human review, not alerts. |
| Counting | `count_events` (onsets, or matches of an example) |
| Direction of arrival | `localize(channels, sr, mic_positions=...)` (GCC-PHAT) |

## 5. Music intelligence

| Task | API |
|---|---|
| Tempo and beats | `estimate_tempo`, `track_beats` |
| Key and chords | `estimate_key`, `recognize_chords` |
| Melody | `transcribe_melody` (YIN, or basic-pitch), `write_midi` |
| Singing | `detect_singing` |
| Fingerprinting | `FingerprintIndex().add(track).match(snippet)` (landmark hashing, with the time offset) |
| Similarity | `music_features`, `MusicIndex` |
| Genre and instruments | `classify_genre`, `recognize_instruments` (pretrained) |
| Everything at once | `analyze_music` |

## 6. Embeddings and models

- **Embeddings:** `AudioEncoder("handcrafted" | "wav2vec2" | "hubert" | "wavlm" | "whisper" | "ast" | "clap" | "hf:<repo>" | "onnx:<path>")`
  batches, uses the GPU or MPS, supports half precision and caches to disk. `layer=` picks a hidden
  layer.
- **Search and zero-shot:** `ClapModel` for text-audio zero-shot, and `AudioIndex` for similarity or
  text search.
- **Compression:** `encodec_compress` (neural audio compression).
- **`AudioClassifier("cnn")`** is a log-mel CNN that trains on a CPU. It supports:
  - SpecAugment, waveform augmentation and MixUp;
  - class weights, mixed precision, DDP under `torchrun`, checkpoints and `resume`;
  - multilabel training;
  - ONNX export, served by `OnnxAudioClassifier` without PyTorch, and int8 quantization.
- **`AudioClassifier("wav2vec2" | "hubert" | "wavlm" | "ast" | "hf:<repo>")`** fine-tunes a pretrained
  model. `freeze="feature_encoder"` freezes its feature encoder; `freeze="backbone"` trains only a
  linear probe.
- **`pretrain_contrastive(unlabelled_clips)`:** self-supervised SimCLR pre-training. Pass the result
  as `AudioClassifier(init=...)`.

## 7. Evaluation and explainability

| Task | Metrics |
|---|---|
| Speech recognition | `wer`, `cer` (per character for CJK / Thai) |
| Diarization | `der` (missed, false alarm, confusion; collar; optimal mapping) |
| Speaker verification | `equal_error_rate`, `min_dcf` |
| Signal quality | `snr`, `si_sdr`, `stoi` / ESTOI (implemented here), `pesq` (with the `pesq` package) |
| Sound events | `segment_metrics`, `event_metrics`, `frame_map` |
| Classification | `audio_classification_report` (per class, confusion, ROC / PR-AUC, top-k, ECE) |
| Robustness | `robustness_report`: noise at 20 / 10 / 0 dB, reverb, telephone band, low level, clipping, speed |

Explanations and review:

- `occlusion_saliency` works with any model;
- `gradient_saliency` works with the CNN;
- `render_spectrogram` draws the spectrogram with the saliency overlaid;
- `error_gallery` writes an HTML page with playable mistakes.

## 8. Production

- **Drift:** `AudioDriftMonitor(train_clips).check(live_clips)` checks:
  - duration, loudness, silence and speech ratio;
  - noise floor, SNR and hum;
  - sample-rate and bandwidth changes, which point to new recording devices;
  - embeddings, the acoustic cluster mix, new voices and language mix.

  A shift is only flagged when it is also statistically significant.
- **Performance:** `PerformanceMonitor(metric="wer" | "accuracy")` tracks live quality as ground
  truth arrives. `should_retrain()` recommends retraining when quality degrades.
- **Versioning:** `ds.commit(repo, name, pipeline=preprocessor)` versions files, labels, transcripts,
  speakers, splits and the preprocessing config. `diff_versions` shows what changed.
- **Leakage-safe splits:** `leakage_safe_split(clips, speakers=...)` keeps each speaker, recording or
  copy on one side of the split.
