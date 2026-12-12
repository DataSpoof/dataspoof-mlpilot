# dataspoof-mlpilot-dl

Deep learning: one training contract for tables, sequences and images (PyTorch, Keras), GPU selection, checkpoints, DDP, hyperparameter search.

This distribution installs [MLPilot](https://github.com/DataSpoof/dataspoof-mlpilot) with exactly the
dependencies for **dl** (`dataspoof-mlpilot[dl,dl-keras]`), nothing else:

```bash
pip install dataspoof-mlpilot-dl
```

```python
import mlpilot
from mlpilot import engines
print(engines.engines_report())
```

Every capability package depends on the same MLPilot version, so you can combine them
(`pip install dataspoof-mlpilot-vision dataspoof-mlpilot-audio`) or install everything with
`pip install "dataspoof-mlpilot[all]"`.
