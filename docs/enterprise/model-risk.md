# Model-risk dossier

One document per model version, for a credit committee, a model-risk team or an auditor. It is put together
from what the Hub recorded.

Open it from Models → a model → **Artifacts** → Model-risk dossier, in HTML, PDF or JSON. Or call:

```
GET /api/workspaces/{ws}/models/{name}/versions/{v}/risk-dossier?format=html|pdf|json&sensitive=Gender,State
```

| Section | From |
|---|---|
| 1. Model and intended use | the registry (owner, algorithm, target, risk tier, artifact hash, signature) |
| 2. Data | the training dataset: rows, source, fingerprint, quality score, personal-data columns, purpose and lawful basis |
| 3. Methodology | the training run's parameters and validation |
| 4. Performance | held-out metrics, the train/test gap, the confusion matrix |
| 5. Fairness | outcome rates by group in the training data, with the four-fifths screen (see below) |
| 6. Explainability | permutation feature importance |
| 7. Approvals and history | promotion requests and decisions; the model's audit-log entries |
| 8. Ongoing monitoring | deployments, monitoring checks, drift reports, alerts |
| 9. Limitations | written from the facts above (overfitting, weak separation, group disparities ...) |
| 10. Gaps | what is missing before approval, such as no recorded purpose or no independent approval |
| Sign-off | model owner, independent validator, committee, compliance |

**Fairness** looks at columns named like protected or proxy attributes: gender, age, religion, caste,
state, city, PIN code. You can also name the columns with `sensitive=`.

- It compares each group's rate of the favourable outcome (for example, no default) with the best group's
  rate. A ratio under 0.8 is flagged for review.
- These figures describe the training data, not the model's decisions. Once the model is live, check
  approval rates by group.

!!! warning
    The dossier supports your model-risk policy and your regulator's expectations. It doesn't certify
    compliance with any regulation: your model-risk and compliance teams decide what is sufficient.
