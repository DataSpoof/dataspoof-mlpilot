# dataspoof-mlpilot-tabular

Tabular data science: ingestion connectors, EDA dashboard, AutoML model families, SHAP.

This distribution installs [MLPilot](https://github.com/DataSpoof/dataspoof-mlpilot) with exactly the
dependencies for **tabular** (`dataspoof-mlpilot[automl,explain,excel,sql,dashboard]`), nothing else:

```bash
pip install dataspoof-mlpilot-tabular
```

```python
import mlpilot
from mlpilot import engines
print(engines.engines_report())
```

Every capability package depends on the same MLPilot version, so you can combine them
(`pip install dataspoof-mlpilot-vision dataspoof-mlpilot-audio`) or install everything with
`pip install "dataspoof-mlpilot[all]"`.
