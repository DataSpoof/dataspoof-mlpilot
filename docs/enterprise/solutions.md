# Solutions

Ten ready-made answers to the questions mid-size companies bring most often. Each solution states:

- the columns it needs and the column to predict;
- how the model is judged;
- what the business does with the predictions, and which KPIs to track.

| Industry | Solution | Predicts |
|---|---|---|
| Finance | Loan default risk | `Defaulted` |
| Finance | Collections prioritisation | `Paid_Within_30_Days` |
| Finance | Transaction fraud (UPI, cards) | `Is_Fraud` |
| Retail | Demand forecast by store and item | `Units_Sold` |
| Retail | Customer churn | `Churned` |
| Retail | Stock-out risk | `Stockout_Next_14_Days` |
| Healthcare | Appointment no-shows | `No_Show` |
| Healthcare | Insurance claim rejection (TPA) | `Rejected` |
| Manufacturing | Predictive maintenance | `Failure_Next_7_Days` |
| Manufacturing | Quality defects | `Defective` |

In the Console, open **Solutions** and pick one:

- **Try it on sample data** makes a synthetic dataset in the workspace and opens Quick Start with the target
  chosen. Quick Start then gives you a cleaned dataset, raw and cleaned dashboards, and a model.
- **Use my data** opens Quick Start with the target chosen, for your own file.

You can also use the API (`POST /api/workspaces/{ws}/solutions/{id}/install`) or Python:

```python
from mlpilot import solutions
solutions.catalog()
df = solutions.sample("loan_default", rows=5000)
```

!!! note
    The sample data is synthetic. It looks like Indian business data (cities, rupee amounts, festival
    seasons) and has realistic patterns, but it is for trying the flow, not for training a model you will use.
