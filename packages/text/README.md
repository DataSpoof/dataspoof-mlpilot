# dataspoof-mlpilot-text

Multilingual text and NLP: any language, quality, keywords, topics, search, documents, classifiers, embeddings, drift.

This distribution installs [MLPilot](https://github.com/DataSpoof/dataspoof-mlpilot) with exactly the
dependencies for **text** (`dataspoof-mlpilot[text,nlp,pii,text-multilingual,documents]`), nothing else:

```bash
pip install dataspoof-mlpilot-text
```

```python
import mlpilot
from mlpilot import engines
print(engines.engines_report())
```

Every capability package depends on the same MLPilot version, so you can combine them
(`pip install dataspoof-mlpilot-vision dataspoof-mlpilot-audio`) or install everything with
`pip install "dataspoof-mlpilot[all]"`.
