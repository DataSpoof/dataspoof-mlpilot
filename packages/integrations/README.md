# dataspoof-mlpilot-integrations

MLflow, DVC, Feast, AWS and Azure bridges.

This distribution installs [MLPilot](https://github.com/DataSpoof/dataspoof-mlpilot) with exactly the
dependencies for **integrations** (`dataspoof-mlpilot[mlflow,dvc,feast,aws,azure]`), nothing else:

```bash
pip install dataspoof-mlpilot-integrations
```

```python
import mlpilot
from mlpilot import engines
print(engines.engines_report())
```

Every capability package depends on the same MLPilot version, so you can combine them
(`pip install dataspoof-mlpilot-vision dataspoof-mlpilot-audio`) or install everything with
`pip install "dataspoof-mlpilot[all]"`.
