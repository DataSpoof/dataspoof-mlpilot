# dataspoof-mlpilot-bigdata

Big data and distributed execution: streaming datasets, Dask / Ray / Spark, checkpointed jobs, catalog, governance, workflows, Kubernetes, benchmarks.

This distribution installs [MLPilot](https://github.com/DataSpoof/dataspoof-mlpilot) with exactly the
dependencies for **bigdata** (`dataspoof-mlpilot[bigdata,distributed]`), nothing else:

```bash
pip install dataspoof-mlpilot-bigdata
```

```python
import mlpilot
from mlpilot import engines
print(engines.engines_report())
```

Every capability package depends on the same MLPilot version, so you can combine them
(`pip install dataspoof-mlpilot-vision dataspoof-mlpilot-audio`) or install everything with
`pip install "dataspoof-mlpilot[all]"`.
