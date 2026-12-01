"""MLPilot Audio Intelligence: an audio dataset goes in; understanding, problems, a recommended task,
models, evaluation, explanations and monitoring come out.

    import mlpilot
    ds = mlpilot.audio.load("./audio_dataset")            # folders / splits / CSV manifest / transcripts
    report = ds.analyze()                                 # Audio Dataset Intelligence Report
    print(report.summary()); report.save_html("report.html")
    mlpilot.audio.recommend(ds)                           # task + recommended actions
    auto = mlpilot.audio.AutoAudio(task="auto", model="auto", accelerator="auto").fit(ds)
    auto.evaluate(); auto.export("model.onnx")

The core needs only NumPy / SciPy (and soundfile for FLAC / OGG / MP3). Optional extras:
``[audio-models]`` (PyTorch + transformers: wav2vec2, HuBERT, WavLM, Whisper, AST, CLAP, EnCodec,
TTS), ``[speech]`` (faster-whisper, SpeechBrain), and third-party tools used when installed
(pyannote.audio, Silero VAD, Demucs, DeepFilterNet, basic-pitch, audiomentations, pedalboard, pesq).
Pretrained models are only used when you name one (``prefetch`` downloads them explicitly; pin with
``revision=``; ``offline=True`` never touches the network).

Engines
-------
dataset       load, AudioDataset, analyze -> AudioDatasetReport, commit (versioning)
dsp           highpass / lowpass / bandpass / notch, reduce_noise, dereverberate, compress, normalize,
              repair_clipping, hpss, separate_sources, enhance_speech, detect_hum, estimate_rt60
augment       time_stretch, pitch_shift, speed_perturb, add_noise, add_reverb, synthetic_rir, mix, gain,
              time_shift, random_crop, spec_augment, AudioAugmenter (+ audiomentations / pedalboard adapters)
speech        detect_speech (VAD), transcribe (word timestamps), transcribe_with_speakers, diarize,
              speaker_embedding, SpeakerVerifier, SpeakerRegistry, identify_language, recognize_emotion,
              classify_accent, punctuate, spot_keywords, speech_quality, estimate_snr, prosody, pitch_track, mfcc
sound         classify_sounds, classify_scene, SoundEventDetector, detect_events, detect_onsets, AnomalyDetector,
              detect_impulses, detect_dangerous, count_events, localize, gcc_phat
music         estimate_tempo, track_beats, estimate_key, chroma, recognize_chords, transcribe_melody, write_midi,
              detect_singing, fingerprint, FingerprintIndex, music_features, MusicIndex, classify_genre,
              recognize_instruments, analyze_music
encoders      AudioEncoder (handcrafted / wav2vec2 / hubert / wavlm / whisper / ast / clap / beats / ONNX),
              ClapModel, AudioIndex, prefetch, encodec_compress
models        AudioClassifier (CNN or fine-tuned transformers), OnnxAudioClassifier, pretrain_contrastive
metrics       wer, cer, der, equal_error_rate, min_dcf, snr, si_sdr, stoi, pesq, segment_metrics, event_metrics,
              frame_map, audio_classification_report, robustness_report
explain       occlusion_saliency, gradient_saliency, render_spectrogram, error_gallery
leakage       detect_leakage, leakage_safe_split
drift         AudioDriftMonitor, PerformanceMonitor, clip_measures
autoaudio     recommend, AutoAudio
generation    synthesize_speech, generate_audio, tone, chirp, noise
"""

from ._io import Clip, audio_list, istft, melspectrogram, save, stft
from ._io import load as load_clip
from ..vision.dataset import diff_versions
from .augment import (AudioAugmenter, add_noise, add_reverb, audiomentations_pipeline, colored_noise, gain, mix,
                      pedalboard_pipeline, pitch_shift, random_crop, spec_augment, speed_perturb, synthetic_rir, time_shift,
                      time_stretch)
from .autoaudio import AutoAudio, recommend
from .dataset import AudioDataset, AudioDatasetReport, analyze_dataset
from .dataset import load_dataset as load
from .drift import AudioDriftMonitor, AudioDriftReport, PerformanceMonitor, audio_drift, clip_measures
from .dsp import (bandpass, compress, dereverberate, detect_hum, enhance_speech, estimate_rt60, highpass, hpss, lowpass,
                  normalize, notch, reduce_noise, repair_clipping, separate_sources)
from .encoders import PRESETS as ENCODER_PRESETS, AudioEncoder, AudioIndex, ClapModel, embed_audio, encodec_compress, prefetch
from .explain import AudioExplanation, error_gallery, explain, gradient_saliency, occlusion_saliency, render_spectrogram
from .generation import chirp, generate_audio, noise, synthesize_speech, tone
from .leakage import AudioLeakageReport, detect_leakage, leakage_safe_split
from .metrics import (audio_classification_report, cer, der, equal_error_rate, event_metrics, frame_map, min_dcf,
                      normalize_transcript, pesq, robustness_report, segment_metrics, si_sdr, snr, stoi, wer)
from .models import AudioClassifier, OnnxAudioClassifier, logmel, mel_cnn, pretrain_contrastive
from .music import (FingerprintIndex, MusicIndex, analyze_music, chroma, classify_genre, detect_singing, estimate_key,
                    estimate_tempo, fingerprint, music_features, notes_frame, recognize_chords, recognize_instruments,
                    track_beats, transcribe_melody, write_midi)
from .sound import (AnomalyDetector, SoundEventDetector, classify_scene, classify_sounds, count_events, detect_dangerous,
                    detect_events, detect_impulses, detect_onsets, gcc_phat, localize)
from .speech import (SpeakerRegistry, SpeakerVerifier, Turn, classify_accent, detect_speech, diarize, estimate_snr,
                     identify_language, mfcc, pitch_track, prosody, punctuate, recognize_emotion, speaker_embedding,
                     speaker_stats, speech_quality, speech_ratio, spot_keywords, transcribe, transcribe_with_speakers,
                     turns_frame)

__all__ = [n for n in dir() if not n.startswith("_")]
