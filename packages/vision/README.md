# dataspoof-mlpilot-vision

Computer vision: dataset intelligence, embeddings, annotation, curation, leakage, drift, AutoCV, evaluation, conditions, faces, plates, OCR.

This distribution installs [MLPilot](https://github.com/DataSpoof/dataspoof-mlpilot) with exactly the
dependencies for **vision** (`dataspoof-mlpilot[image,vision,ocr]`), nothing else:

```bash
pip install dataspoof-mlpilot-vision
```

```python
import mlpilot
from mlpilot import engines
print(engines.engines_report())
```

Every capability package depends on the same MLPilot version, so you can combine them
(`pip install dataspoof-mlpilot-vision dataspoof-mlpilot-audio`) or install everything with
`pip install "dataspoof-mlpilot[all]"`.
