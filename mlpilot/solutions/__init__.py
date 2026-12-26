"""Ready-made solutions for the problems mid-size Indian companies bring most often.

Each solution is a business problem with a known shape: the columns it needs, the column to predict, how to
judge the model, and what to do with the predictions. ``sample(id)`` makes realistic synthetic data in that
shape (Indian cities, rupee amounts, festival seasons) so a team can see the whole flow - clean, dashboard,
model, deploy - before they bring their own file. With their own data, the same column names (or close ones)
make Quick Start pick the right target.

    from mlpilot import solutions
    solutions.catalog()                  # all ten, grouped by industry
    df = solutions.sample("loan_default", rows=5000)

The sample data is made up: it is for trying the product, not for training a model you will use.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import polars as pl

CITIES = ["Mumbai", "Delhi", "Bengaluru", "Hyderabad", "Chennai", "Kolkata", "Pune", "Ahmedabad", "Jaipur", "Lucknow",
          "Indore", "Nagpur", "Surat", "Coimbatore", "Kochi", "Bhopal", "Patna", "Chandigarh"]
STATES = {"Mumbai": "Maharashtra", "Pune": "Maharashtra", "Nagpur": "Maharashtra", "Delhi": "Delhi", "Bengaluru": "Karnataka",
          "Hyderabad": "Telangana", "Chennai": "Tamil Nadu", "Coimbatore": "Tamil Nadu", "Kolkata": "West Bengal",
          "Ahmedabad": "Gujarat", "Surat": "Gujarat", "Jaipur": "Rajasthan", "Lucknow": "Uttar Pradesh", "Indore": "Madhya Pradesh",
          "Bhopal": "Madhya Pradesh", "Kochi": "Kerala", "Patna": "Bihar", "Chandigarh": "Chandigarh"}
TIER = {c: (1 if c in ("Mumbai", "Delhi", "Bengaluru", "Hyderabad", "Chennai", "Kolkata", "Pune", "Ahmedabad") else 2) for c in CITIES}


@dataclass(frozen=True)
class Solution:
    id: str
    industry: str
    title: str
    question: str                 # the business question, in the customer's words
    target: str
    task: str                     # classification | regression
    metric: str
    columns: dict[str, str]       # column -> what it means
    actions: list[str]            # what the business does with the predictions
    kpis: list[str]
    id_columns: list[str] = field(default_factory=list)
    positive: str | None = None   # the outcome that matters, for classification

    def info(self) -> dict:
        d = asdict(self)
        d["rows_default"] = 5000
        return d


def _sig(x):
    return 1 / (1 + np.exp(-x))


def _pick(rng, values, n, p=None):
    return rng.choice(np.array(values), size=n, p=p)


def _dates(rng, n, start="2024-04-01", days=365):
    base = np.datetime64(start)
    return (base + rng.integers(0, days, n).astype("timedelta64[D]")).astype("datetime64[D]")


def _festive(d) -> np.ndarray:
    """1 in Oct-Nov (Navratri, Dussehra, Diwali) and mid-Jan (Sankranti/Pongal), else 0."""
    m = d.astype("datetime64[M]").astype(int) % 12 + 1
    day = (d - d.astype("datetime64[M]")).astype(int) + 1
    return (((m == 10) | (m == 11)) | ((m == 1) & (day >= 10) & (day <= 20))).astype(float)


def _ids(prefix, n):
    return [f"{prefix}{i:06d}" for i in range(1, n + 1)]


# ── finance ─────────────────────────────────────────────────────────────────
def _loan_default(rng, n):
    city = _pick(rng, CITIES, n)
    emp = _pick(rng, ["Salaried", "Self-employed", "Business owner", "Gig worker"], n, [0.55, 0.2, 0.15, 0.1])
    income = np.round(np.exp(rng.normal(10.6, 0.55, n)) * np.where(emp == "Salaried", 1.0, 1.15), -2)
    amount = np.round(income * rng.uniform(2, 14, n), -3)
    tenure = _pick(rng, [12, 24, 36, 48, 60], n)
    bureau = np.clip(rng.normal(715, 70, n), 300, 900).round()
    foir = np.clip(amount / tenure / income + rng.normal(0.25, 0.1, n), 0.05, 0.95).round(2)
    dpd = rng.poisson(np.where(bureau < 650, 1.2, 0.25))
    z = -2.6 + 0.012 * (650 - bureau) + 3.2 * (foir - 0.45) + 0.55 * dpd + 0.5 * (emp == "Gig worker") + 0.25 * (TIER_ARR(city) == 2)
    y = rng.random(n) < _sig(z)
    return pl.DataFrame({
        "Application_ID": _ids("APP", n), "Application_Date": _dates(rng, n), "City": city, "State": [STATES[c] for c in city],
        "Age": rng.integers(21, 61, n), "Employment_Type": emp, "Monthly_Income": income, "Loan_Amount": amount,
        "Tenure_Months": tenure, "Loan_Purpose": _pick(rng, ["Two-wheeler", "Personal", "Home improvement", "Education", "Business", "Consumer durable"], n),
        "Bureau_Score": bureau, "FOIR": foir, "Past_DPD_Count": dpd, "Existing_Loans": rng.poisson(1.1, n),
        "Defaulted": np.where(y, "Yes", "No")})


def TIER_ARR(city):
    return np.array([TIER[c] for c in city])


def _collections(rng, n):
    dpd = rng.integers(1, 120, n)
    os_amt = np.round(np.exp(rng.normal(11, 0.8, n)), -2)
    contacts = rng.poisson(3, n)
    ptp = rng.random(n) < 0.35
    z = 1.1 - 0.028 * dpd + 0.9 * ptp + 0.12 * contacts - 0.25 * np.log(os_amt / 5e4) + rng.normal(0, 0.4, n)
    city = _pick(rng, CITIES, n)
    return pl.DataFrame({
        "Account_ID": _ids("ACC", n), "City": city, "Product": _pick(rng, ["Personal loan", "Credit card", "Two-wheeler loan", "BNPL"], n),
        "Days_Past_Due": dpd, "Outstanding_Amount": os_amt, "EMI_Amount": np.round(os_amt / rng.uniform(6, 30, n), -1),
        "Calls_Last_30_Days": contacts, "Promise_To_Pay": np.where(ptp, "Yes", "No"),
        "Preferred_Language": _pick(rng, ["Hindi", "English", "Tamil", "Telugu", "Marathi", "Bengali", "Kannada"], n),
        "Last_Payment_Days_Ago": np.clip(dpd + rng.integers(0, 40, n), 0, 400),
        "Paid_Within_30_Days": np.where(rng.random(n) < _sig(z), "Yes", "No")})


def _fraud(rng, n):
    amt = np.round(np.exp(rng.normal(7.2, 1.3, n)), 2)
    hour = rng.integers(0, 24, n)
    new_device = rng.random(n) < 0.08
    mismatch = rng.random(n) < 0.05
    velocity = rng.poisson(1.2, n)
    channel = _pick(rng, ["UPI", "Card - POS", "Card - online", "Net banking", "Wallet"], n, [0.55, 0.15, 0.15, 0.08, 0.07])
    z = -6.2 + 1.9 * new_device + 2.1 * mismatch + 0.45 * velocity + 0.9 * ((hour <= 4)) + 0.35 * np.log1p(amt / 5000) \
        + 0.6 * (channel == "Card - online")
    return pl.DataFrame({
        "Transaction_ID": _ids("TXN", n), "Transaction_Time": _dates(rng, n, days=90), "Hour": hour, "Channel": channel,
        "Amount": amt, "Merchant_Category": _pick(rng, ["Grocery", "Electronics", "Fuel", "Travel", "Gaming", "Utilities", "Fashion"], n),
        "Customer_City": _pick(rng, CITIES, n), "New_Device": np.where(new_device, "Yes", "No"),
        "Location_Mismatch": np.where(mismatch, "Yes", "No"), "Txns_Last_Hour": velocity,
        "Account_Age_Days": rng.integers(5, 3000, n), "Is_Fraud": np.where(rng.random(n) < _sig(z), "Yes", "No")})


# ── retail ──────────────────────────────────────────────────────────────────
def _demand(rng, n):
    stores = [f"ST{i:03d}" for i in range(1, 13)]
    skus = [f"SKU{i:04d}" for i in range(1, 41)]
    d = _dates(rng, n)
    store = _pick(rng, stores, n)
    sku = _pick(rng, skus, n)
    base = np.array([20 + (int(s[3:]) % 7) * 6 for s in sku], dtype=float)
    dow = (d.astype("datetime64[D]").astype(int) + 4) % 7
    promo = rng.random(n) < 0.15
    price = np.round(np.array([99 + (int(s[3:]) * 37) % 900 for s in sku]) * np.where(promo, 0.85, 1.0), 0)
    units = rng.poisson(base * (1 + 0.6 * _festive(d) + 0.25 * (dow >= 5) + 0.5 * promo) * np.array([1.0 + (int(s[2:]) % 4) * 0.15 for s in store]))
    return pl.DataFrame({"Date": d, "Store_ID": store, "City": [CITIES[int(s[2:]) % len(CITIES)] for s in store], "SKU": sku,
                         "Category": [["Staples", "Personal care", "Snacks", "Beverages", "Home care"][int(s[3:]) % 5] for s in sku],
                         "Price": price, "On_Promotion": np.where(promo, "Yes", "No"), "Festive_Season": np.where(_festive(d) > 0, "Yes", "No"),
                         "Units_Sold": units}).sort("Date")


def _churn(rng, n):
    tenure = rng.integers(1, 72, n)
    orders = rng.poisson(np.clip(tenure / 6, 0.5, 9))
    recency = rng.integers(1, 180, n)
    complaints = rng.poisson(0.4, n)
    spend = np.round(orders * np.exp(rng.normal(7, 0.5, n)), 0)
    member = rng.random(n) < 0.3
    z = -1.4 + 0.018 * recency - 0.12 * orders + 0.55 * complaints - 0.7 * member - 0.01 * tenure
    city = _pick(rng, CITIES, n)
    return pl.DataFrame({"Customer_ID": _ids("CUS", n), "City": city, "City_Tier": TIER_ARR(city), "Tenure_Months": tenure,
                         "Orders_Last_6M": orders, "Days_Since_Last_Order": recency, "Spend_Last_6M": spend,
                         "Complaints": complaints, "Loyalty_Member": np.where(member, "Yes", "No"),
                         "Preferred_Payment": _pick(rng, ["UPI", "COD", "Card", "Wallet"], n, [0.5, 0.25, 0.15, 0.1]),
                         "Churned": np.where(rng.random(n) < _sig(z), "Yes", "No")})


def _stockout(rng, n):
    stock = rng.integers(0, 400, n)
    daily = np.round(np.exp(rng.normal(2.8, 0.7, n)), 1)
    lead = rng.integers(2, 21, n)
    reliab = np.round(rng.uniform(0.6, 0.99, n), 2)
    festive = rng.random(n) < 0.2
    cover = stock / np.maximum(daily * (1 + 0.6 * festive), 0.1)
    z = -1.2 - 0.12 * (cover - lead) - 2.5 * (reliab - 0.8)
    return pl.DataFrame({"Store_ID": _pick(rng, [f"ST{i:03d}" for i in range(1, 25)], n), "SKU": _pick(rng, [f"SKU{i:04d}" for i in range(1, 200)], n),
                         "Stock_On_Hand": stock, "Avg_Daily_Sales": daily, "Supplier_Lead_Days": lead, "Supplier_Fill_Rate": reliab,
                         "Open_Purchase_Orders": rng.poisson(1, n), "Festive_Week": np.where(festive, "Yes", "No"),
                         "Stockout_Next_14_Days": np.where(rng.random(n) < _sig(z), "Yes", "No")})


# ── healthcare ──────────────────────────────────────────────────────────────
def _no_show(rng, n):
    lead = rng.integers(0, 45, n)
    prior = rng.poisson(0.5, n)
    sms = rng.random(n) < 0.7
    dist = np.round(np.exp(rng.normal(1.8, 0.8, n)), 1)
    pay = _pick(rng, ["Cash", "Insurance", "Ayushman Bharat (PM-JAY)", "Corporate"], n, [0.45, 0.3, 0.15, 0.1])
    z = -2.0 + 0.04 * lead + 0.6 * prior - 0.6 * sms + 0.05 * dist + 0.3 * (pay == "Cash")
    return pl.DataFrame({"Appointment_ID": _ids("APT", n), "Appointment_Date": _dates(rng, n), "Department": _pick(rng, ["General medicine", "Orthopaedics", "Gynaecology", "Paediatrics", "Cardiology", "Dermatology"], n),
                         "Patient_Age": rng.integers(1, 90, n), "Gender": _pick(rng, ["F", "M"], n), "Booking_Lead_Days": lead,
                         "Previous_No_Shows": prior, "SMS_Reminder_Sent": np.where(sms, "Yes", "No"), "Distance_KM": dist,
                         "Payment_Type": pay, "No_Show": np.where(rng.random(n) < _sig(z), "Yes", "No")})


def _claim_rejection(rng, n):
    amt = np.round(np.exp(rng.normal(11.2, 0.9, n)), -2)
    docs = rng.random(n) < 0.82
    pre = rng.random(n) < 0.75
    days = rng.integers(0, 60, n)
    code_ok = rng.random(n) < 0.9
    tpa = _pick(rng, ["TPA A", "TPA B", "TPA C", "TPA D"], n)
    z = 0.2 - 1.5 * docs - 0.8 * pre + 0.03 * days - 1.2 * code_ok + 0.2 * np.log(amt / 1e5) + 0.3 * (tpa == "TPA C")
    return pl.DataFrame({"Claim_ID": _ids("CLM", n), "Admission_Date": _dates(rng, n), "Hospital_City": _pick(rng, CITIES, n),
                         "Insurer_Type": _pick(rng, ["Private", "Public sector", "PM-JAY", "Corporate"], n), "TPA": tpa,
                         "Claim_Amount": amt, "Length_Of_Stay": rng.integers(1, 15, n), "Treatment": _pick(rng, ["Surgical", "Medical", "Day care", "Maternity"], n),
                         "Documents_Complete": np.where(docs, "Yes", "No"), "Pre_Authorised": np.where(pre, "Yes", "No"),
                         "Days_To_Submit": days, "Diagnosis_Code_Valid": np.where(code_ok, "Yes", "No"),
                         "Rejected": np.where(rng.random(n) < _sig(z), "Yes", "No")})


# ── manufacturing ───────────────────────────────────────────────────────────
def _maintenance(rng, n):
    age = rng.integers(100, 40000, n)
    vib = np.round(rng.gamma(2.0, 1.4, n), 2)
    temp = np.round(rng.normal(68, 8, n), 1)
    since = rng.integers(0, 2000, n)
    load = np.round(rng.uniform(40, 105, n), 1)
    z = -5 + 0.55 * vib + 0.07 * (temp - 68) + 0.0012 * since + 0.02 * (load - 75) + 0.00002 * age
    return pl.DataFrame({"Machine_ID": _pick(rng, [f"MC-{i:03d}" for i in range(1, 80)], n), "Plant": _pick(rng, ["Pune", "Chennai", "Manesar", "Sanand", "Hosur"], n),
                         "Machine_Type": _pick(rng, ["CNC lathe", "Injection moulding", "Press", "Compressor", "Conveyor"], n),
                         "Operating_Hours": age, "Vibration_mm_s": vib, "Temperature_C": temp, "Load_Pct": load,
                         "Hours_Since_Service": since, "Shift": _pick(rng, ["A", "B", "C"], n),
                         "Failure_Next_7_Days": np.where(rng.random(n) < _sig(z), "Yes", "No")})


def _defects(rng, n):
    temp = np.round(rng.normal(210, 6, n), 1)
    pres = np.round(rng.normal(85, 5, n), 1)
    speed = np.round(rng.normal(120, 10, n), 0)
    humid = np.round(rng.uniform(30, 90, n), 0)
    lot = _pick(rng, ["Supplier A", "Supplier B", "Supplier C"], n, [0.5, 0.3, 0.2])
    shift = _pick(rng, ["A", "B", "C"], n)
    z = -3.6 + 0.08 * np.abs(temp - 210) + 0.07 * np.abs(pres - 85) + 0.02 * (speed - 120) + 0.025 * (humid - 60) \
        + 0.7 * (lot == "Supplier C") + 0.35 * (shift == "C")
    return pl.DataFrame({"Batch_ID": _ids("B", n), "Production_Date": _dates(rng, n), "Line": _pick(rng, ["L1", "L2", "L3", "L4"], n),
                         "Shift": shift, "Material_Lot_Supplier": lot, "Mould_Temp_C": temp, "Pressure_Bar": pres,
                         "Line_Speed": speed, "Humidity_Pct": humid, "Operator_Experience_Yrs": rng.integers(0, 20, n),
                         "Defective": np.where(rng.random(n) < _sig(z), "Yes", "No")})


SOLUTIONS: dict[str, tuple[Solution, callable]] = {}


def _add(sol: Solution, gen):
    SOLUTIONS[sol.id] = (sol, gen)


_add(Solution("loan_default", "Finance", "Loan default risk", "Which new loan applications are likely to default?",
              "Defaulted", "classification", "ROC AUC and default rate in the riskiest 10%",
              {"Bureau_Score": "CIBIL/Experian score", "FOIR": "fixed obligations to income ratio", "Monthly_Income": "₹ per month",
               "Loan_Amount": "₹", "Past_DPD_Count": "times 30+ days past due", "Employment_Type": "salaried, self-employed ...",
               "Defaulted": "Yes if 90+ days past due within 12 months"},
              ["Send the top risk band to manual underwriting", "Price or cap amounts by risk band",
               "Keep the model-risk dossier for the credit committee"],
              ["Default rate by risk band", "Approval rate", "Loss avoided"], ["Application_ID"], "Yes"), _loan_default)
_add(Solution("collections", "Finance", "Collections prioritisation", "Which overdue accounts will pay if we call them this month?",
              "Paid_Within_30_Days", "classification", "Recovery in the top 30% of calls",
              {"Days_Past_Due": "days", "Outstanding_Amount": "₹", "Promise_To_Pay": "a promise in the last call",
               "Preferred_Language": "for the agent assignment", "Paid_Within_30_Days": "the outcome"},
              ["Call the likeliest payers first", "Route by preferred language", "Send soft reminders (SMS/WhatsApp) to the rest"],
              ["₹ recovered per agent hour", "Roll rate to the next bucket"], ["Account_ID"], "Yes"), _collections)
_add(Solution("fraud", "Finance", "Transaction fraud", "Which UPI and card transactions look fraudulent?",
              "Is_Fraud", "classification", "Precision at the review capacity; PR AUC (fraud is rare)",
              {"Channel": "UPI, card, net banking, wallet", "New_Device": "first use of this device", "Location_Mismatch": "far from usual city",
               "Txns_Last_Hour": "velocity", "Is_Fraud": "confirmed fraud"},
              ["Hold and verify the top-scored transactions", "Step-up authentication for medium scores", "Review rules monthly"],
              ["Fraud loss", "False-positive rate", "Review queue size"], ["Transaction_ID"], "Yes"), _fraud)
_add(Solution("demand_forecast", "Retail", "Demand forecast", "How many units will each store sell of each item?",
              "Units_Sold", "regression", "MAPE / WAPE by store and category",
              {"Date": "day", "Store_ID": "store", "SKU": "item", "On_Promotion": "promotion running", "Festive_Season": "Diwali, Navratri, Sankranti ...",
               "Units_Sold": "units sold that day"},
              ["Order from the forecast plus safety stock", "Plan festive-season stock early", "Move stock between stores"],
              ["Forecast accuracy", "Stock-outs", "Inventory days"], [], None), _demand)
_add(Solution("churn", "Retail", "Customer churn", "Which customers are about to stop buying from us?",
              "Churned", "classification", "Recall in the top 20% at-risk list",
              {"Days_Since_Last_Order": "recency", "Orders_Last_6M": "frequency", "Spend_Last_6M": "₹ monetary value",
               "Complaints": "tickets raised", "Churned": "no order in the next 90 days"},
              ["Win-back offers for high-value at-risk customers", "Fix the top complaint reasons", "Measure with a holdout group"],
              ["Churn rate", "Customers saved", "Offer cost per saved customer"], ["Customer_ID"], "Yes"), _churn)
_add(Solution("stockout", "Retail", "Stock-out risk", "Which store-item pairs will run out in the next two weeks?",
              "Stockout_Next_14_Days", "classification", "Recall at the replenishment budget",
              {"Stock_On_Hand": "units", "Avg_Daily_Sales": "units per day", "Supplier_Lead_Days": "days", "Supplier_Fill_Rate": "share of orders filled",
               "Stockout_Next_14_Days": "the outcome"},
              ["Raise purchase orders for flagged pairs", "Expedite unreliable suppliers", "Transfer from overstocked stores"],
              ["Stock-out rate", "Lost sales", "Excess stock"], [], "Yes"), _stockout)
_add(Solution("no_show", "Healthcare", "Appointment no-shows", "Which patients will miss their appointment?",
              "No_Show", "classification", "Recall of no-shows in the top 25% list",
              {"Booking_Lead_Days": "days between booking and appointment", "Previous_No_Shows": "count", "SMS_Reminder_Sent": "reminder sent",
               "Payment_Type": "cash, insurance, PM-JAY", "No_Show": "the outcome"},
              ["Call or WhatsApp high-risk patients the day before", "Overbook slots with expected no-shows", "Offer tele-consults"],
              ["No-show rate", "Doctor utilisation", "Wait time"], ["Appointment_ID"], "Yes"), _no_show)
_add(Solution("claim_rejection", "Healthcare", "Insurance claim rejection", "Which claims will the insurer or TPA reject?",
              "Rejected", "classification", "Precision of the pre-submission check list",
              {"Documents_Complete": "all documents attached", "Pre_Authorised": "pre-authorisation taken", "Days_To_Submit": "days after discharge",
               "Diagnosis_Code_Valid": "ICD code passes checks", "Rejected": "the outcome"},
              ["Check flagged claims before submission", "Fix documentation gaps by department", "Track TPA-wise rejection reasons"],
              ["Rejection rate", "Days to payment", "₹ written off"], ["Claim_ID"], "Yes"), _claim_rejection)
_add(Solution("predictive_maintenance", "Manufacturing", "Predictive maintenance", "Which machines will fail in the next week?",
              "Failure_Next_7_Days", "classification", "Recall of failures at the maintenance crew's capacity",
              {"Vibration_mm_s": "vibration", "Temperature_C": "temperature", "Hours_Since_Service": "hours", "Load_Pct": "load",
               "Failure_Next_7_Days": "the outcome"},
              ["Service flagged machines in the next planned stop", "Stock spares for flagged machine types", "Review sensor thresholds"],
              ["Unplanned downtime", "OEE", "Maintenance cost"], [], "Yes"), _maintenance)
_add(Solution("defects", "Manufacturing", "Quality defects", "Which production batches will fail quality inspection?",
              "Defective", "classification", "Recall of defective batches; the process settings that matter most",
              {"Mould_Temp_C": "°C", "Pressure_Bar": "bar", "Line_Speed": "units per minute", "Material_Lot_Supplier": "supplier of the material lot",
               "Defective": "failed inspection"},
              ["Inspect flagged batches first", "Tighten the settings the model ranks highest", "Raise supplier quality issues"],
              ["Defect rate (PPM)", "Scrap and rework cost", "First-pass yield"], ["Batch_ID"], "Yes"), _defects)


def catalog() -> list[dict]:
    return [s.info() for s, _ in SOLUTIONS.values()]


def get(solution_id: str) -> Solution:
    if solution_id not in SOLUTIONS:
        raise KeyError(f"Unknown solution '{solution_id}'. Available: {', '.join(SOLUTIONS)}")
    return SOLUTIONS[solution_id][0]


def sample(solution_id: str, rows: int = 5000, seed: int = 7) -> pl.DataFrame:
    """Synthetic data in the solution's shape (made up: for trying the flow, not for a production model)."""
    get(solution_id)
    rows = max(200, min(int(rows), 200_000))
    df = SOLUTIONS[solution_id][1](np.random.default_rng(seed), rows)
    return df.with_columns([pl.col(c).cast(pl.String) for c, t in df.schema.items() if t == pl.Object])


__all__ = ["Solution", "SOLUTIONS", "catalog", "get", "sample"]
