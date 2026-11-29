# dataspoof-mlpilot-core

Pipelines, cleaning steps, data quality, contracts, registry, lineage, orchestration engine, domain intelligence.

This distribution installs [MLPilot](https://github.com/DataSpoof/dataspoof-mlpilot) with exactly the
dependencies for **core** (`dataspoof-mlpilot`), nothing else:

```bash
pip install dataspoof-mlpilot-core
```

```python
import mlpilot
from mlpilot import engines
print(engines.engines_report())
```

Every capability package depends on the same MLPilot version, so you can combine them
(`pip install dataspoof-mlpilot-vision dataspoof-mlpilot-audio`) or install everything with
`pip install "dataspoof-mlpilot[all]"`.
