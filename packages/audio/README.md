# dataspoof-mlpilot-audio

Audio intelligence: dataset reports, speech (VAD, diarization, speakers), sound events, anomalies, music, augmentation, AutoAudio, drift.

This distribution installs [MLPilot](https://github.com/DataSpoof/dataspoof-mlpilot) with exactly the
dependencies for **audio** (`dataspoof-mlpilot[audio]`), nothing else:

```bash
pip install dataspoof-mlpilot-audio
```

```python
import mlpilot
from mlpilot import engines
print(engines.engines_report())
```

Every capability package depends on the same MLPilot version, so you can combine them
(`pip install dataspoof-mlpilot-vision dataspoof-mlpilot-audio`) or install everything with
`pip install "dataspoof-mlpilot[all]"`.
