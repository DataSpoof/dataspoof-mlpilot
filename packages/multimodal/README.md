# dataspoof-mlpilot-multimodal

Multimodal fusion over tables, text, images, audio and video.

This distribution installs [MLPilot](https://github.com/DataSpoof/dataspoof-mlpilot) with exactly the
dependencies for **multimodal** (`dataspoof-mlpilot[image,vision,audio,video,text]`), nothing else:

```bash
pip install dataspoof-mlpilot-multimodal
```

```python
import mlpilot
from mlpilot import engines
print(engines.engines_report())
```

Every capability package depends on the same MLPilot version, so you can combine them
(`pip install dataspoof-mlpilot-vision dataspoof-mlpilot-audio`) or install everything with
`pip install "dataspoof-mlpilot[all]"`.
