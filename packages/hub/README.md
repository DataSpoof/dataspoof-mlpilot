# dataspoof-mlpilot-hub

The MLPilot Hub / Command Center web platform.

This distribution installs [MLPilot](https://github.com/DataSpoof/dataspoof-mlpilot) with exactly the
dependencies for **hub** (`dataspoof-mlpilot[server]`), nothing else:

```bash
pip install dataspoof-mlpilot-hub
```

```python
import mlpilot
from mlpilot import engines
print(engines.engines_report())
```

Every capability package depends on the same MLPilot version, so you can combine them
(`pip install dataspoof-mlpilot-vision dataspoof-mlpilot-audio`) or install everything with
`pip install "dataspoof-mlpilot[all]"`.
