# Changelog

All notable changes are listed here. The project follows [Semantic Versioning](https://semver.org/)
(see the [versioning policy](https://dataspoof.github.io/dataspoof-mlpilot/policies/)).

## [Unreleased]

### Performance and reliability ([guide](https://dataspoof.github.io/dataspoof-mlpilot/guide/performance/))
- **Performance Doctor.** It times a deployed model stage by stage (JSON to table, preprocessing, model) at several batch sizes, names the bottleneck and recommends fixes, each with its evidence. **Approve & apply** makes the change, audits it and measures again.
  - **Fast scoring**: ONNX Runtime, switched on only when the answers match the original model and it is at least 15% faster. It falls back to the original model by itself.
  - **Smaller column types**: a dataset is saved as a new version in smaller types, with values unchanged.
  - A new model version that is slower than the previous one is flagged.
- **Benchmarks in CI.** `mlpilot bench compare` fails when something got slower, ignoring timer noise.
- **SLOs and error budgets** per endpoint: availability and latency targets, error budget left, and burn rates over 5 minutes to 6 hours.
  - Alerts are raised for fast burn and for a used-up budget.
  - Each endpoint shows how many servers it needs, when growth will need one more, cost per 1,000 requests (`AC_HUB_SERVER_COST_PER_HOUR`), and hours with unusual latency.
- **GPUs.**
  - The page shows each GPU's utilisation, memory, temperature and processes (`nvidia-smi`), and the GPUs of each worker.
  - It flags GPUs that are idle or saturated.
  - A per-workspace GPU quota refuses training jobs that would go over it.
- **Private LLM.** AutoBI and the Doctor's explanations can use your own OpenAI-compatible server (`AC_LLM_URL`).
  - `deploy/llm/` has a vLLM (GPU) and Ollama (CPU) kit.
  - Admins can benchmark it (time to first token, tokens per second, prefix caching) and try prompts.
- **AutoPilot runs survive a restart.** An interrupted run resumes from its last finished step, at most twice. With several servers, a run whose server stops sending heartbeats is taken over by another.
- **Fixed:** the data-quality check crashed on narrow integer columns (Int8) when it looked for placeholder values like -999.

### Enterprise: run MLPilot as a production system ([guide](https://dataspoof.github.io/dataspoof-mlpilot/enterprise/))
- **Install.**
  - `deploy/install/install.sh` installs everything with one command: Postgres, the Hub, HTTPS through Caddy, and a nightly backup. It writes new secrets and creates the first admin without printing the token.
  - `make-offline-bundle.sh` builds a checksummed bundle for servers without internet.
  - The Helm chart (0.2.0) adds `/livez`, `/readyz` and startup probes, a pre-upgrade migration Job, autoscaling, sticky sessions, and encryption-key and licence secrets.
- **Production profile.** With `AC_HUB_PROFILE=production`, the second factor, HTTPS and notebook isolation are on by default. The Hub refuses to start without Postgres, encryption at rest, HTTPS, a second factor, an audit copy or safe model loading.
- **Several Hub servers.**
  - One scheduler is elected through a database lease, and the sign-in lockout is shared.
  - Rate limits are split between servers (`AC_HUB_REPLICAS`).
  - On Postgres, table creation and migrations run under an advisory lock.
- **Upgrades, backup and restore.**
  - Versioned schema migrations: `mlpilot hub migrate [--status]`. SQLite is backed up before each one. An older Hub refuses a newer schema.
  - `mlpilot hub backup` / `restore` check every checksum before restoring anything. RTO and RPO are documented.
- **Licences.**
  - Licence keys are signed (Ed25519, checked offline): `mlpilot license keygen | issue | show`.
  - The Hub meters named users, live models and predictions, and produces a monthly usage report.
  - Limits are soft by default; `AC_HUB_LICENSE_ENFORCE=1` makes them hard.
- **Identity.**
  - SCIM 2.0 provisioning: users removed in the directory are deactivated at once.
  - Directory groups map to workspace roles.
  - Custom roles add or remove 11 named permissions, such as `data.export` and `data.view_personal`.
- **Indian data.**
  - `read_indian_excel` reads exports as Indian businesses send them: title rows, merged headers, totals, lakh/crore, Dr/Cr and day-first dates. Hub Excel uploads use it.
  - New connectors: Tally (XML server), Zoho Books, SAP Business One Service Layer, Busy and Google Sheets. Data Lake has a "Pull data" action.
- **Outputs.**
  - Reports go by email with the PDF attached, or as a WhatsApp summary (Meta Cloud API), after each scheduled run or with "Send now".
  - Power BI and Excel can read a live OData v4 feed (`/odata/<workspace>/`).
  - Datasets export to Excel.
- **Solutions.** Ten ready-made problems across finance, retail, healthcare and manufacturing, with realistic Indian sample data. "Try it" opens Quick Start ready to go.
- **Model-risk dossier.** One HTML/PDF/JSON document per model version covering:
  - purpose, data, methodology and held-out performance;
  - outcome rates by group (four-fifths screen) and explainability;
  - approvals, monitoring and limitations;
  - gaps, and a sign-off block.
- **Languages.** The Console is available in Hindi, Marathi and Tamil, with a language picker.
- **Enterprise kit.** A DPDP Act note, security questionnaire, VAPT scope and ISO 27001 readiness. Templates for a DPA, MSA, licence and SLA (to be reviewed by a lawyer). A support process, release-notes and case-study templates, and an escrow note.

### Security: the Hub, hardened end to end ([guide](https://dataspoof.github.io/dataspoof-mlpilot/guide/hub-security/))
- **Model files can't run code when loaded.**
  - `load_model` and `load_pickle` unpickle through an allowlist of model classes, so a file that would call
    `os.system`, `eval` or a file reader fails with `UnsafePickleError` before anything runs.
  - For a model with your own classes, use `trusted=True`, `AC_PICKLE_ALLOW=<package>`, or
    `AC_TRUST_PICKLES=1` (the old behaviour).
- **HTTPS, rate limits and lockout.**
  - The Hub refuses plain HTTP from other machines and sends HSTS over HTTPS.
  - `mlpilot hub serve` takes `--ssl-certfile`/`--ssl-keyfile`. It won't listen on a network address in
    clear text without `--allow-http`.
  - API and prediction calls are rate-limited per caller. Repeated failed sign-ins lock the address out;
    the lockout is audited and raises an alert.
- **Scoped, shorter-lived tokens.**
  - Tokens can be limited to `read`, `write` or `predict`, and to one workspace.
  - Tokens default to 30 days (365 at most); the bootstrap token lasts 7 days.
  - Notebook kernels and jobs get tokens that reach only their own workspace.
- **Deployment keys** (`mlp_...`) call one prediction endpoint and nothing else, with optional allowed IP
  ranges, a daily record quota, expiry and revocation.
- **Browser sign-in moved to an HttpOnly cookie.**
  - The Console, the classic UI and the endpoint page no longer keep the token in the page.
  - Writes need a CSRF token, and sessions time out after idling and absolutely.
- **Second factor and four-eyes approval.** With `AC_HUB_REQUIRE_MFA=1`, approvals, production promotions and
  deployments, and admin actions need a second factor: SSO `amr`, a built-in authenticator code, or
  `X-MFA-Code`.
- **Encryption at rest.** Set `AC_HUB_ENCRYPTION_KEY` (`mlpilot hub new-key`) to write artifacts and datasets
  with AES-256-GCM. Keys can be rotated.
- **Personal data (DPDP).**
  - Datasets are scanned for Aadhaar, PAN, phone, email and card numbers.
  - Previews mask these columns by role.
  - Purpose, lawful basis and retention are recorded, and a privacy report lists what's missing or overdue.
  - One call makes a masked copy.
- **Notebooks.**
  - `AC_HUB_KERNEL_ISOLATION=required` refuses weak sandboxes; `AC_HUB_KERNEL_NETWORK=0` cuts the network.
  - Memory, CPU, process and file-size limits apply, plus a per-cell time limit.
  - Output never shows tokens or other secrets.
- **Prediction endpoints.**
  - Body-size, time and concurrency limits apply, and `NaN`/`Infinity` are refused.
  - Probabilities are rounded by default; a deployment can return labels only.
  - Inputs outside the training range, or categories the model never saw, are flagged.
- **Audit and alerts.**
  - `AC_HUB_AUDIT_SINK` copies every committed audit entry to a file opened for appending only, to syslog or
    to HTTPS.
  - `AC_HUB_ALERT_WEBHOOK` reports security events.
  - Errors never echo internals, and logs are redacted.
- **Posture.** `GET /api/security/posture` shows admins which production controls are off, and the Hub logs
  them at start-up.
- **Supply chain and testing.** A `security` workflow runs:
  - gitleaks;
  - npm audit with an SBOM;
  - pip-audit on a hash-pinned lock;
  - CodeQL;
  - parser fuzzing;
  - an OWASP ZAP baseline.

  Also new: Dependabot, a pre-commit secret scan, and a [penetration test plan](https://dataspoof.github.io/dataspoof-mlpilot/guide/pentest-plan/).
- **Fixed, found by the new fuzz tests.** A malformed `metrics` field or `manifest.json` in a model upload,
  and `Infinity` in a prediction body, gave a 500. They now give a 422 that says what's wrong.

### Fixed: found by an end-to-end test, from upload to a live deployment
- **Opening an endpoint in a browser only showed an error.** A browser now gets a page that signs in with
  the Console's session (an HttpOnly cookie, so the page never holds the token), then shows the model, the columns to send, an example
  request built from a typical training record, a Send button with the predictions and probabilities, and
  code to call it from PowerShell, cURL, Python and Node.js. The page itself holds nothing about the model;
  callers that aren't browsers still get the 401 explanation.
- **Scoring asked for ID columns the model never used.** Cleaning drops ID-like and mostly-empty columns
  before training, but `expected_columns` still listed them, so endpoints, example requests and record checks
  asked callers for an `Application_ID` and warned when it was missing. They now list only the columns the
  model uses; the dropped ones are reported as `ignored_columns` (with the reason) in `/metadata` and on the
  Hub's endpoint, are accepted and ignored when sent, and are no longer watched for drift. New:
  `mlpilot.deploy.ignored_columns(model)`.
- **A deployment's endpoint answered "page not found".** The Hub recorded `/v1/predict/<name>` for every
  deployment but nothing served it, so opening it showed the Console's 404 page. The Hub now serves its live
  deployments there: `POST` scores `{"records": [...]}` with the deployed model (fetched, checked against its
  checksum and loaded once), `GET` shows the model, its input columns and an example request. It takes a Hub
  token (`Authorization: Bearer` or `X-API-Key`) with the viewer role, follows canary and shadow traffic, answers
  503 while paused and says when a stopped deployment was stopped. Every call is recorded as the deployment's
  traffic, latency and request log, so the Deployments page shows real use. The Console's code snippets now
  send a Hub token.
- **A notebook could read the Hub's database and other users' files.** Kernels ran with the Hub's own file
  access. Each kernel is now held to its own folder: in a bubblewrap sandbox on Linux (enforced by the operating
  system), else by a guard in Python that blocks files outside the folder, other programs and other processes'
  environments, in the kernel and in every Python process it starts (joblib workers included). Polars, pandas,
  PyArrow, DuckDB and SQLite are covered. `AC_HUB_KERNEL_SANDBOX` chooses (`auto`, `bwrap`, `guard`, `off`) and
  `AC_HUB_KERNEL_READ_PATHS` adds read-only folders.
- **AutoML could run far past its time budget.** The budget was checked only between trials, so one slow trial
  could take 1,836 seconds against a 120-second budget. Models built during the search now stop growing at the
  deadline (boosting stops adding rounds, forests stop adding trees), and once one model has been scored, later
  trials are skipped. The final model is the plain library estimator, trained in full.
- **Uploading the same file again made another pair of dashboards.** Each upload is a new version of the dataset,
  and dashboards were looked up on that version only (one test was left with six identical pairs). The raw and
  cleaned dashboards now move forward to the new version; the previous layout is kept as a version to restore.
  Asking for a pair under a different name still makes a new one.
- **ZeroGPU printed an empty list when nothing fit the memory budget.** It now says no alternative fits, how much
  memory the smallest plan needs and that `max_memory` must go up.
- **Income and loan amounts were dropped as "IDs".** Any whole-number column that was 95% unique counted as an
  identifier, so rupee amounts (income, loan size, price) never reached the model. A nearly unique whole-number
  column is now an ID only if its name says so (`Customer_ID`, `AccountNo`, `sku`) or it runs as a dense sequence.
- **Training could hang on a busy server.** Every run asked for all CPU cores, and so did random forests, LightGBM
  and XGBoost (`n_jobs=-1`); with other work on the machine their threads starved each other (a 2-second step took
  11 minutes, a 9-second LightGBM fit 30). Each Hub run now gets a quarter of the cores, or one when the machine is
  busy; set `AC_HUB_RUN_THREADS`, or `MLPILOT_TRAIN_THREADS` outside the Hub.
- **Runs left "running" forever after a Hub restart.** A run whose process is gone is marked failed at start-up
  with the reason ("Interrupted: the Hub stopped while this run was in progress").
- **The audit log could fork on SQLite.** Two actions in the same moment could both link to the same entry, and
  verification then reported the log broken. Appends now take the write lock first (PostgreSQL already did).
- **"OK" before the data was saved.** Changes were committed after the response was sent, so a client could
  read stale data right after a success (2 in 20 tries), or be told "saved" when the save then failed. Every
  endpoint now commits before it answers.
- **Artifact uploads could stall for 30 s and fail** ("database is locked") when a worker uploaded a checkpoint
  while another request was saving: the upload waited for SQLite on the server's event loop, which the other
  request needed in order to finish. The upload now does its database work off the event loop.
- **`http://localhost` was 2 seconds slower per request** than `http://127.0.0.1` for a model served with
  `python -m mlpilot.deploy serve`: Windows tries the IPv6 loopback first and the server listened only on IPv4.
  It now listens on both loopbacks (still local-only), and a prediction takes about 45 ms either way.
- **The first Tab press in a notebook showed no completions.** Completion gave up after one quiet second, and
  the first one in a session loads the completion library, which takes longer; it now waits up to 8 seconds.
- **Notebook and console sessions inherited the Hub's secrets** (database URL, cloud keys, API keys). They now
  get only safe settings and the user's own short-lived token; `AC_HUB_KERNEL_ENV_ALLOW` lets named variables through.
- Uploads read `₹1,20,000`, `Rs. 5,000`, `INR 2500`, `75,000/-`, `$1,200.50` and `€ 3` as numbers, not text.
  Deployed models read them the same way: a model trained on cleaned amounts gave 422 for a raw row with
  `"Loan_Amount": "₹5,00,000"`; it now scores it exactly as it scores `500000`, and `"NA"` or `"-"` counts as missing.
- **A misspelling typed often stayed in the "cleaned" data.** Typo correction only looked at values under 1% of a
  column, so "Salried" (18 of 1,500 rows) survived. Values up to 5% are corrected now when they are one letter
  away from a category at least ten times as common; "Male" is never turned into "Female".
- **Loan data was reported as revenue.** AutoBI read any column with "income" or "amount" in its name as revenue,
  so a lender's overview showed "Total Revenue" as the sum of applicants' salaries. A person's income
  ("Monthly_Income", "Applicant_Income") is now averaged, money lent or owed ("Loan_Amount", "EMI_Amount",
  "Claim_Amount") is its own total, and sales columns ("Sales_Amount", "Total_Income") are still revenue. Amounts
  are no longer mistaken for IDs either: a loan overview now leads with Total Loan Amount and Avg Monthly Income.
- **A saved dashboard could open as a blank page** when the data no longer defined one of its KPIs. It now opens
  with the current headline numbers in the gaps and a note to Rebuild; a dashboard that can't be drawn at all
  explains why and offers Rebuild instead of crashing.
- **"Monthly Spend by City" failed** with "no date column, so there's no trend": the "monthly" in a column's
  name was read as a request for a monthly trend. Words inside column names no longer pick the chart.
- "Ask MLPilot AI" suggests questions about the data at hand ("Loan Amount by City", "Top 5 Employment by Loan
  Amount") instead of the same sales examples on every dashboard, and each one is checked to have an answer.
- Filters read "City: All" rather than "All Defaulteds".
- Console: the Alerts & Incidents page no longer runs off the screen on laptop widths; notebook headings keep
  underscores inside names (`e2e_loan_check` showed as "e2eloancheck", with "loan" in italics); Deploy Model opens on the environment the
  model is cleared for, not on a failed Production check, and names the deployment after the version
  being deployed (it always said "-v1").

### Added: Quick Start, from a raw file to answers in one go
- A new **Quick Start** page (first in the sidebar, and the main button on Home) for teams without a data
  scientist: upload a CSV, Excel or Parquet file (or pick a dataset), confirm the column to predict, and
  one click gives a cleaned dataset, raw and cleaned management dashboards, and a trained prediction model.
- It suggests the column to predict from the data (the domain's use case, or a column that looks like an
  outcome: churn, default, sales, price …); leave it empty for data and dashboards only.
- Results show before/after cleaning facts (rows, missing cells, duplicates, quality), links to both
  dashboards, and the model's live progress, then its key numbers in plain words ("Correct predictions",
  "Cases caught", "Average error") with links to the Model Registry.

### Changed: automatic dashboards look like designed reports
- More headline numbers: up to five KPI cards, adding averages people look at (age, income, price …) when
  the data has few business KPIs; each card has an icon for what it measures.
- Better charts, about ten per dashboard: donuts for columns with a few values, ranked top-10 bars (with
  share of total) for the rest, numbers split into round ranges ("Revenue by age group": 20–29, 30–39 …),
  the average of a number per group, and a scatter of the measure that moves most with the main one.
- Queries accept `{"column": "Age", "bins": 8}` to group a number into equal, round ranges.
- Layout: three columns on wide screens, a colour per chart, values printed on bars, centred donuts, a
  full-width correlation grid and up to four filters.
- "Rebuild" on a dashboard lays it out again with the current automatic design; the old layout is kept as
  a version to restore (`POST /api/autobi/dashboards/{id}/rebuild`).

### Fixed: misspelt categories are corrected, not grouped as "Other"
- New cleaning step `fix_category_typos` (`FixCategoryTypos`), run in the default pipeline before
  `group_rare_categories`: a rare value that clearly misspells a common category is corrected to it
  ("Ba" → "Bad", "Goo" → "Good", "medium" → "Medium"). Values with digits (codes) and values about as
  close to two categories are left alone.
- "Raw + cleaned" dashboards: a cleaned version made by an older cleaning pipeline is cleaned again, and
  its Cleaned dashboard moves to the new version (same dashboard, refreshed).

### Changed: a new notebook editor
- Notebooks have a File / Edit / View / Insert / Runtime / Help menu bar, a runtime status chip, and a toolbar
  (add code or text, run all, interrupt, restart, clear outputs).
- Each code cell has a round run button with its run number, a tick or cross with the time taken, and Python
  syntax colours. The selected cell has a floating toolbar (move, change type, clear output, delete), and
  "+ Code / + Text" appears between cells on hover.
- Text cells show a live preview while you edit them.
- A side panel shows a table of contents built from headings, datasets to insert, runs from the notebook,
  and keyboard shortcuts. New menu actions: run before, run selected and after, restart and run all, clear all
  outputs (Ctrl+F9 runs all). A status bar shows the runtime, cell count and save state.

### Changed: Intelligent Execution
- A new page header, a goal form split into "What to predict" and "Limits", and redesigned plan cards: the
  predicted range on a bar with the goal marked, time, cost and memory, pass/fail chips, and the details
  folded away.
- When the Hub can't be reached (stopped or restarting), the Console now says so instead of "Failed to
  fetch", and a server error that isn't JSON shows its text instead of a parsing error.

### Added: dashboards for raw and cleaned data
- **AutoBI → Saved Dashboards → Raw + cleaned** cleans a dataset with the standard pipeline, saves the result as a
  new version, and builds two dashboards: one on the data as uploaded, one on the cleaned data
  (`POST /api/workspaces/{ws}/autobi/dashboards/raw-and-cleaned`). Running it again reuses the cleaned version
  and the dashboards. For dashboards, ID columns stay (KPIs count them) and no "was missing" columns are added.
- Every dashboard says which data it shows. A cleaned dashboard shows what cleaning changed (rows, columns,
  missing cells, duplicates, quality score, and each step), and each dashboard of a pair links to the other.
  A raw dashboard can build its cleaned partner in one click.
- Dashboard pages have a new header (title, data label, dataset, owner, refresh time, period) and titled
  sections: Key metrics, Charts and Explore further.

### Changed: a new look for the Console
- One indigo-and-violet theme across every screen: a deeper shell with a lit active item in the sidebar,
  softer cards, gradient KPI tiles, pill badges, and a redesigned sign-in screen.
- **Home** opens with a welcome panel and four quick actions (upload, AutoPilot, notebook, AutoBI), and the
  activity feed is a timeline.
- Tables, dialogs, menus, toasts, inputs and charts share the new styles. Keyboard focus is always visible.
- Layouts hold at every width: KPI rows of eight stack their tiles instead of breaking words, and nothing
  scrolls sideways on a phone or tablet.

### Fixed
- **Model Registry** failed (500) for models trained by AutoPilot, whose runs recorded the dataset as a
  bare id. AutoPilot now records the full dataset reference, and older runs are read either way.
- **Data Explorer:** a scatter plot of a column against itself failed (500), which was the default for
  datasets with one numeric column.
- **SQLite Hubs:** page loads could fail with "database is locked" behind a long background write. A
  token's last use is now written at most once a minute, and the database uses write-ahead logging with a
  30-second busy timeout.
- **A/B tests** and other SciPy statistics could fail while another request was importing PyTorch. The
  Hub imports it once at start when it is installed (`AC_HUB_PRELOAD=0` turns this off).
- Buttons that did nothing: Configure Monitor, Share on a dashboard, Schedule Release (now **Plan
  rollout**), and the "⋯" buttons on Deployments, Models and Releases, which now open real menus.
- Batch Jobs' Upload Data and Settings shortcuts reloaded the whole page instead of moving within it.

### Changed: sample data stays out of your way
- Workspaces can be marked as sample data (`Workspace.sample`; `/api/me` lists them in `sample_workspaces`).
  The console opens your own workspace, never a sample one unless you switch to it. The workspace menu lists
  samples apart, and a banner inside a sample workspace says so.
- `mlpilot hub demo` marks its workspace as sample data and creates an empty `my-workspace` for your own work.

### Added: dataset journey
- **Datasets → Journey** in the Console shows a dataset's project and everything that happened after it
  was uploaded, across its versions (`GET /api/datasets/{id}/journey`).
  - **Stages:** data, quality, analysis, training, models, deployment and monitoring, each with a status
    and the next step to take.
  - **Timeline:** uploads and derived versions, quality, dashboards and reports, AutoPilot runs,
    AutoML, training, goal-plan and allocation jobs, registered models, deployments and incidents.
    Each event says who did it, and failed runs give the reason.
- A dataset can be put in a project from the Journey tab (`PUT /api/datasets/{id}/project`, all versions),
  and the upload button takes a project.

### Added: value of computation
- **`mlpilot.mci.allocate`** decides where compute goes, one computation at a time, under a budget
  ([guide](https://dataspoof.github.io/dataspoof-mlpilot/guide/compute-intelligence/#decide-where-compute-goes)).
  - **What it can run**, across the lifecycle:
    - each model family on 10%, 30% or all of the rows;
    - date features;
    - tuning rounds sized to the budget;
    - an ensemble;
    - your own data, feature or model steps (`Action`).
  - **How it chooses.** It runs whatever has the highest net value: the expected improvement over the
    best model so far, worth `Utility.usd_per_point`; plus, for small-sample runs, the value of the
    information they give about the full run; minus the expected cost at the machine's price. It stops
    when nothing is worth its cost or the budget can't pay for more.
  - **The result** explains every decision: the predicted range next to the actual result, the
    predicted time next to the actual time, and the alternatives it beat. Quality is reported on a
    test split kept apart from the decisions.
  - **`ComputeLedger`** records every prediction and outcome (JSON lines). **`OutcomeModel`** learns
    from it: score and time bias per kind of action, weighted by how similar the data is; failure
    risk; and calibrated ranges. A single stalled run can move a time correction by at most ×12.
  - **In the Hub and Console:** **Intelligent Execution → Allocate compute**
    (`POST /api/workspaces/{ws}/allocations`).
    - The allocation runs as a job. Decisions stream in live, and the workspace's past allocations
      are the ledger it learns from.
    - Approving `best` registers the model the allocation chose, as it is; approving `automl` retrains
      the winning families with AutoML and compares the result with the allocation's expectation.
  - `AllocationResult.save(path)` writes the chosen model in AutoML's format, with its tuned settings and
    kept MLPilot steps, so `mlpilot.load_model` and the Hub read it. `exportable` says why one can't be saved.
  - A full run's value now includes the first tuning round it unlocks (option value).
  - CLI: `mlpilot allocate data.csv --target churn --budget 1 --worth 3 --save model/`, with a persistent ledger
    (`~/.mlpilot/compute-ledger.jsonl`).
  - Orchestration goals take `trainer: allocate` (and `usd_per_point`) to train with the allocator instead of AutoML.
  - AutoBI: a gauge's target can be set in the dashboard editor; shaded maps have a colour scale and bubble maps
    a size key; the Hub demo has a web conversion-funnel dataset and a Conversion Funnel dashboard.

### Added: AutoBI, automatic dashboards and AI business intelligence
- **`mlpilot.autobi`** ([guide](https://dataspoof.github.io/dataspoof-mlpilot/guide/autobi/)).
  `auto_dashboard(df)` reads a table, finds its KPIs and picks the charts worth showing. Every number is
  computed from the data.
  - **The semantic model** (`infer`) gives each column a role, a business meaning, an aggregation and a
    format. KPIs (revenue, orders, customers, average order value, units) are defined once, so every
    chart, answer and report agrees. Overrides are checked against allowed values.
  - **Queries are JSON specs, never SQL text.**
    - `validate` checks every column, aggregation and operator against allow-lists and caps the rows.
      It always adds the model's mandatory row filters.
    - Specs run in Polars; the SQL is rendered only for people to read.
    - Relative time ranges are anchored to the data's latest date.
    - Partial first and last periods are flagged.
  - **Ask MLPilot AI** (`ask`) handles plain-English questions: trends, top N, share, two groupings,
    compare, two measures, forecasts, anomalies, distributions, filters and time ranges.
    - It works offline with rules. With an API key it uses Claude on the schema only, never rows.
    - Claude's spec is validated like any other and falls back to the rules on any problem.
    - The answer sentence is computed from the result rows.
  - **Dashboards** are versioned specs: add, retype, move, resize and remove tiles, default filters, and
    alert rules (`lt`, `gt`, `change_lt`, `change_gt`).
  - **Insights**: growth, leaders, movers, unusual days, customer concentration, weekday against weekend,
    correlations and data quality, each with its evidence.
  - **Forecasts and anomalies**: forecasts use Holt's damped trend with seasonality, 95% intervals and a
    backtest; anomalies use a robust z-score.
  - **Reports** come from six templates, a prompt (unanswerable parts are listed, not invented) or a
    dashboard. They export to HTML, Excel (native charts) and PDF.
  - **Chart types**: number, gauge, line, area, bar, horizontal bar, stacked and grouped bar, combo (bar
    and line on two axes), donut, treemap, funnel, waterfall, map, heatmap, table, histogram, box plot,
    scatter, bubble, forecast and anomalies. Each is recommended where it fits, can be asked for by name
    or by intent ("what drove revenue"), switches in place, and draws in the console and in all three
    exports.
    - Waterfalls bridge two periods' totals by category, and zoom the axis (saying so) when the changes
      would be slivers.
    - Gauges compare with a target from the question or the KPI (`KPI.target`), or else the previous
      period.
    - Box plots use Tukey whiskers and count the outliers.
    - Maps place values with built-in gazetteers (Indian states, cities, countries, US states).
      `geo.register_shapes` or `AC_AUTOBI_SHAPES` adds boundary shapes for shaded regions. Shape and data
      names are matched through the same aliases ("Jammu & Kashmir" and "J&K"). A shape set's
      `attribution` is printed under every map that uses it, in the console and the exports.
  - The demo sales data has a `state` column (from the city).
  - **Model performance dashboards**: metrics, confusion matrix, ROC curve, feature importance, drift by
    feature, and metrics across versions.
- **The Hub's AutoBI routes** (`/api/workspaces/{ws}/autobi/...`, `/api/autobi/...`).
  - Per-dataset semantic settings. Row filters are admin-only and always enforced.
  - Overview, query, render and ask (audited).
  - Saved dashboards with folders, search, favourites, private or workspace access, sharing, 30 kept
    versions with restore, refresh and auto refresh. Tripped alert rules open alerts.
  - Reports with daily, weekly, monthly or cron schedules, run by the Hub scheduler, with exports.
  - Model dashboards from the registry.
  - Everything is workspace-scoped and checked by role.
- **The console's AutoBI section**: Overview, Interactive Analysis (fields panel, pivot, correlation,
  distribution, map, advanced SQL, AI Co-Pilot), Reports (AI Report Builder, templates, schedules,
  preview, downloads), Saved Dashboards (folders, grid or list, a details panel with auto refresh, tags,
  sharing and versions; a dashboard page with edit mode and alert rules) and Model Performance.
- The demo seeds a simulated INR sales dataset with dashboards, folders and reports. It is labelled as
  simulated in the audit log.

### Changed
- A route can now set its own (stricter) Content-Security-Policy. The Hub's default applies only when
  the route sets none. Report exports use `default-src 'none'`.

### Added: ZeroGPU, machine learning on data larger than RAM
- **`mlpilot.zerogpu` and `MLPilot.Engine`: the Adaptive Compute Engine** ([guide](https://dataspoof.github.io/dataspoof-mlpilot/guide/zerogpu/)).
  `Engine(execution="adaptive", max_memory="4GB", max_disk="100GB", accelerator="cpu", workers=4)`
  works on files, folders, globs, buckets or frames, and never loads the whole dataset.
  - `plan()` answers eight questions: dataset size, available RAM, cores, SSD, incremental algorithms,
    what spills, what can be skipped, and the cheapest plan that keeps the quality.
  - `plan()` compares ZeroGPU (streaming, out-of-core, in-memory sample), Hybrid (CUDA where it helps)
    and Distributed plans on estimated peak RAM, temporary SSD, runtime, quality and cost.
  - Estimates come from measurements: Parquet footers, a timed read, pilots on three sample sizes in a
    separate process, and a memory model calibrated on real runs.
  - `fit()` runs the chosen plan under a memory governor and reports metrics, runtime, CPU time, peak RAM,
    disk read and written, spill, throughput and cost, each next to its prediction.
  - `fit()` checkpoints as it goes; `resume=True` continues after a crash or a budget stop.
  - `predict()` streams scores to Parquet; `sql()`, `aggregate()` and `dedupe()` run DuckDB under the
    budget, spilling to SSD.
- **Incremental and external-memory learners.**
  - SGD logistic and linear, naive Bayes (exact merge), a PyTorch MLP, mini-batch k-means,
    incremental PCA, and a reservoir or window anomaly detector.
  - XGBoost external memory (quantised pages on SSD, checkpoints every 10 rounds).
  - In-memory gradient boosting and random forests on all rows, or on the largest sample that fits.
  - Data-parallel worker processes or a Dask cluster, with parameter averaging after every pass.
- **Algorithm substitution is never silent.** An algorithm that can't fit raises `SubstitutionRequired`,
  which lists the alternatives with their quality next to the requested one. You approve one with
  `approve_substitution=`, and the approver and time are recorded.
- **Data reduction.**
  - Column pruning (identifiers, constants, mostly-null columns).
  - Predicate pushdown from row-group statistics.
  - Adaptive sample sizes and permutation-importance feature selection.
  - Exact (DuckDB) or Bloom-filter dedupe.
  - Incremental aggregation over new files.
  - A one-pass profile with HyperLogLog, KLL quantiles and top-k: a few MB per column at any size.
- **Rust sketches** (`src/sketch.rs`): HyperLogLog, KLL quantiles, Bloom filter, signed feature hashing and
  stable string hashing, all with the GIL released. Pure-NumPy fallbacks give byte-identical results.
- **The MLPilot 100GB Challenge** (`mlpilot zerogpu challenge`): synthetic fraud data, then profile,
  aggregate, dedupe, train, score and crash-and-resume.
  - Each workload runs on MLPilot, pandas, Polars and DuckDB, each in a fresh process under the same
    memory limit enforced by a watchdog.
  - The report records peak RAM, time, disk I/O, AUC, cost and failures. Untested configurations are
    marked "not run".
- **`mlpilot zerogpu resources | profile | plan | fit | predict | dedupe | sql | challenge`.**
- **Console: Compute → ZeroGPU.** Plan a dataset under a budget, see the eight answers and the plan
  comparison, approve a substitution, train, and see predicted against actual. Hub endpoints:
  `POST /api/workspaces/{ws}/zerogpu/plans`, `POST /api/compute/jobs/{id}/zerogpu-fit`,
  `GET /api/workspaces/{ws}/console/zerogpu`.
  - A **budget explorer** under the plan table: drag the memory budget and see which plans fit, the best
    expected quality at that budget, and re-plan at it with one click.
- **Measured benchmark** ([ZeroGPU benchmark](https://dataspoof.github.io/dataspoof-mlpilot/benchmarks/zerogpu/)):
  1 GB / 28.6M rows under a 1.5 GB limit. MLPilot ran every workload; pandas and Polars were killed on every
  workload; DuckDB ran its SQL workloads. Failures, the dedupe error rate and the unrun matrix rows are reported.
- `fit(..., checkpoint_seconds=30)`: a time floor between streaming checkpoints. On the 1 GB benchmark the
  crash-and-resume pair wrote 520 MB instead of 4.4 GB to SSD, with the same AUC.

### Added: console interaction and motion
- **Command palette (Ctrl/⌘ K)**: jump to any page, search datasets, projects, models, deployments and jobs,
  and run actions (refresh, settings, sign out) from the keyboard. No open/close animation: it has to feel
  instant.
- **Navigation on phones and tablets**: below 1024 px the sidebar opens as a drawer from a menu button, and a
  search button opens the palette. Before, there was no navigation at all on small screens.
- **A motion system** (`console/src/index.css`) used by the shared components: strong ease-out curves, at
  most 250 ms for anything the user triggers, transform and opacity only, and reduced-motion support.
  - Popovers scale in from their trigger; modals fade and scale in, centred.
  - Buttons press (`scale(0.97)`).
  - The tab underline slides between tabs.
  - Progress bars and toggles move with transforms.
  - Hover styles apply only on devices that really hover.
- Modals move focus inside on open, return it to the trigger on close, and lock page scroll. Menus and popovers
  close on Esc.
- Toasts enter from and leave towards the bottom, pause their timer on hover and while the tab is hidden, can
  be dismissed, and announce errors to screen readers.

### Changed
- `BigDataset.batches(readahead=N)` now scans with bounded memory: no pre-buffering, one decode thread and
  at most N batches decoded ahead. On a 2M-row file, Arrow buffers dropped from 210 MB to 34 MB.
- `mlpilot.bigdata` no longer imports PyTorch to look for GPUs when `nvidia-smi` is available.
- `Engine.sql` reads results through a DuckDB relation (zero copy) instead of a DB-API result, which copied the
  rows once more.

### Fixed
- `Engine.sql(query, frame)` failed with `TypeError: unhashable type: 'DataFrame'` for any in-memory input.
- Console: `text-ink-600`, `bg-ink-100` and `bg-ink-50` were used in seven places but missing from the theme, so
  that text inherited its colour and those surfaces had no background.
- Console: cards in grid columns grew to the width of their tables instead of letting the table scroll, which
  made pages wider than a phone screen. Lineage and lake-zone diagrams now scroll inside their cards.

### Added: compute and business intelligence
- **`mlpilot.mci`: measure, skip, predict and plan before spending compute** ([guide](https://dataspoof.github.io/dataspoof-mlpilot/guide/compute-intelligence/)).
  - `Profiler` / `profile_pipeline`: time, CPU, memory and I/O per stage, the bottleneck, and what to do
    about it.
  - `ComputeCache`: reuses function results and unchanged pipeline prefixes, fitted state included.
  - `estimate_frame`, `estimate_training`, `learning_curve`: memory, out-of-memory risk, the largest
    batch that fits, time, cost and expected quality, measured on samples and pilot runs.
  - `Goal`, `plan_goal`, `execute`: candidate plans with predicted quality, time, cost and memory, a
    recommendation with its reasons, and the real run compared with the prediction.
- **Intelligent Execution in the Console.** Describe the outcome: a dataset, a target, a quality
  threshold, a budget and a time limit. The Hub pilots candidate plans and predicts each one's results.
  **Run this plan** runs it as a real job that registers the model, and the screen shows predicted
  against actual.
- **Estimate before training.** **Estimate** in the deep-learning training dialog shows time, cost, peak
  memory, out-of-memory risk and the largest batch that fits, measured with a few real steps.
- **Cost & Usage.** Spend by project, user, experiment, cluster and job type; the unattributed share;
  idle clusters and over-sized clusters with their waste per day; the projected monthly spend.
- **Business value and a retraining advisor.** Set what a correct positive and each error are worth.
  Model Monitoring then shows the model's value per day, the money lost to degradation, and whether
  retraining pays back within your horizon. **Retrain now** (`POST .../models/{name}/retrain`) retrains
  on the newest data.
- **Experiment insights.** Runs that exactly repeat an earlier one, with what they cost; compute spent on
  failed runs; and which parameters moved the primary metric.
- **Environment capture.** Runs logged with `HubClient` record Python, the platform and key package
  versions as `env.*` tags. Compare highlights the ones that differ, and the run manifest lists them.
- **[Problem coverage](https://dataspoof.github.io/dataspoof-mlpilot/problem-coverage/).** 100 problems
  ML teams report with existing platforms, each mapped to what MLPilot does about it: 71 addressed,
  26 partly, 3 not yet.

### Fixed
- The Console shows the server's validation message (field and reason) instead of
  "Unprocessable Content".

### Added: deep learning, the Data Science Workspace, compute workers, load testing
- **`mlpilot.dl`: one training contract for deep learning** ([guide](https://dataspoof.github.io/dataspoof-mlpilot/guide/deep-learning/)).
  `train(data, TrainSpec)` returns the model, the per-epoch history, the best metrics, checkpoints and a
  reproducibility manifest.
  - Tables (MLP, FT-Transformer), sequences (LSTM, GRU, RNN, 1-D CNN, Transformer) and images (CNN), or
    your own registered model.
  - PyTorch first, with a Keras 3 adapter.
  - Mixed precision; early stopping; atomic checkpoints with exact resume; DDP under `torchrun`; GPU
    selection and memory monitoring; Optuna search with pruning.
  - Saved models load with `torch.load(weights_only=True)` and work in the registry, batch jobs and
    serving.
  - New extras: `dl`, `dl-keras`, and a slim `dataspoof-mlpilot-dl` package.
- **Data Science Workspace in the Console** ([guide](https://dataspoof.github.io/dataspoof-mlpilot/guide/workspace/)):
  - notebooks on real Jupyter kernels: one per notebook, signed in as the user with a short-lived
    token, `.ipynb` import / export, opt-in with `AC_HUB_NOTEBOOKS=1`;
  - a Python console;
  - a SQL editor over the workspace's datasets (DuckDB, with file and network access off);
  - a data explorer (distributions, correlations, scatter, group-by).
- **Experiments studio:**
  - step-wise metric history, run artifacts and checkpoints;
  - the notebook and git commit each run came from;
  - side-by-side comparison of up to ten runs (metrics, differing parameters, curves, artifacts,
    cost);
  - a reproducibility manifest per run.
  - `HubClient` gains `dataset()`, `sql()`, `upload_dataset()`, `run()` (a context manager),
    `log(step=)` and `log_artifact()`.
- **Compute workers** ([guide](https://dataspoof.github.io/dataspoof-mlpilot/guide/workers/)):
  - deep-learning training jobs from the Console or API: in the Hub, or on a cluster's worker;
  - `mlpilot hub worker` claims a cluster's queued jobs (compare-and-set) and runs training, batch
    scoring or allowed commands;
  - it streams progress, metrics and logs, honours pause and cancel, and sends heartbeats with its
    hardware;
  - GPU hours and cost per job;
  - `--backend kubernetes` runs each job as a Kubernetes Job with GPU requests;
  - schedules can carry the command a worker runs;
  - training jobs can be re-run (`/retrain`).
- **Automated retraining:** remediating a drift incident retrains the model on the newest version of
  its data (its training spec, or AutoML with the same algorithm). The new version goes through
  approval.
- **`mlpilot loadtest`** ([guide](https://dataspoof.github.io/dataspoof-mlpilot/guide/load-testing/)):
  - open and closed load models, without coordinated omission;
  - latency percentiles, a per-second timeline, a JSON report;
  - SLO gates that fail the exit code.
- **Evidence-generated feature matrix:** `scripts/feature_evidence.py` writes the tests-per-file table
  into the feature matrix. CI checks that every cited test file exists and that the table is current.
  The feature matrix and the enterprise gap audit now describe the current code.
- A [product blueprint](https://dataspoof.github.io/dataspoof-mlpilot/product-blueprint/): the six
  studios, what is built, and what is left in order.
- The demo workspace adds:
  - experiment runs for every model;
  - a real FT-Transformer training (history, artifacts, job);
  - a starter notebook.

### Added: the MLPilot Console (enterprise web interface)
A new web application for the Hub, served at `/`. The previous Command Center stays at `/classic`.
It is built with React, TypeScript, Vite, Tailwind CSS, TanStack Query and Recharts, into
`mlpilot/hub/web`, so it needs no separate server. See the
[guide](https://dataspoof.github.io/dataspoof-mlpilot/guide/console/).

- **Screens:**
  - Compute;
  - Data Lake;
  - Model, Data and Drift monitoring, Alerts & Incidents;
  - Deployments, the Deploy Model wizard, the Deployment Registry, Release & Rollback, A/B Testing,
    Batch Jobs;
  - the Model Registry, Model Compare and Model Serving;
  - Home, Projects, Datasets, Pipelines, AutoML, Governance, the Audit Log, Settings, and the ML engine
    pages.
  - Global search and notifications.
- **Console API (`mlpilot.hub.console_api`):** new tables for clusters, jobs, metric time series,
  request logs, connectors, alerts, incidents, drift reports, A/B tests, schedules, container images
  and Python environments. Existing databases gain
  them, and the new columns, in place.
- **Real computations, not mock-ups:**
  - drift reports from `mlpilot.monitoring` (with per-segment drift and an alert on high drift);
  - lake datasets of any size registered in place through `mlpilot.bigdata`;
  - batch jobs that really score a dataset with a registered model;
  - an A/B significance test (Welch);
  - pre-deployment checks: artifact checksum, model load, health prediction, Docker context, policy;
  - evidence-based incident root cause, with remediation that queues retraining;
  - connector tests, refusing plaintext credentials.
- **Compute, Governance and Tabular screens:**
  - Clusters: per-cluster cost, utilization (CPU, GPU, memory, disk), events, autoscaling rules,
    scale / stop / restart;
  - Jobs: filters, pagination, trends and a detail panel with logs, artifacts and live utilization;
  - Scheduling: cron and one-time schedules with dependencies, timeouts and retries; a run calendar and
    SLA, on-time and missed-run health. Batch schedules really run in the Hub; the others queue a job
    for their cluster's worker. They fire on `POST /api/workspaces/{ws}/schedules/tick` or with the
    Hub's own ticker (`AC_HUB_SCHEDULER=1`);
  - Images & Environments: container images pushed by CI, pulls, builds and vulnerability scans (Trivy
    on the Hub when installed), pinned Python environments (from requirements or captured from the
    Hub), and generated Dockerfiles;
  - Governance overview: asset compliance, compliance trend, AI risk, policy violations from the audit
    log, the model lifecycle, lineage, audit activity, and a regulatory self-assessment (clearly not a
    certification);
  - the Tabular engine overview: datasets, storage, quality, usage, issues, profiling and lineage.
- **Telemetry endpoints** for cluster agents, model servers, routers and pipelines.
- **`mlpilot hub demo`:** a demo workspace with real models, approvals, checks, drift and jobs. The
  traffic and utilization history in it is simulated, and the audit log says so.
- **Also:**
  - the `hub` extra now includes `croniter` (full cron expressions for schedules);
  - the Hub keeps the `affected` row count and title of quality issues;
  - the members API returns display names.

### Added: big data and distributed execution (`mlpilot.bigdata`)
MLPilot can now work on datasets larger than memory. A dataset is a set of files, partitions and
record batches, and it is never loaded into RAM whole. Work streams through a local, Dask, Ray or Spark
back-end with checkpoints. New extras: `bigdata`, `distributed`, `spark`, `lake`, and the slim
`dataspoof-mlpilot-bigdata` package. See the [guide](https://dataspoof.github.io/dataspoof-mlpilot/guide/bigdata/).

- **Datasets (`load`, `BigDataset`):**
  - local, S3, GCS, Azure and HTTP storage (fsspec);
  - Parquet, Arrow, CSV, NDJSON and Avro, with media files as references;
  - a unified schema across files and schema-evolution reports;
  - hive partitions with file pruning;
  - row counts from Parquet footers;
  - adaptive partitions (small files grouped, big files split by row group);
  - streaming batches with projection and predicate pushdown;
  - DuckDB / Polars SQL;
  - a one-pass profile with mergeable sketches, and reservoir samples;
  - partitioned Parquet rewrite and incremental (new-file) processing;
  - Delta / Iceberg tables and SQL cursors.
- **Memory intelligence:** resource detection (CPU, RAM, GPU), dataset / worker / task budgets,
  adaptive batch sizes, spill to memory-mapped Arrow IPC, bounded queues (backpressure) and an
  out-of-memory guard.
- **Planner and executors:**
  - `plan()` picks the back-end, workers, partition and batch sizes, GPU and spill, with time and cost
    estimates, and explains its choices;
  - `Executor.create("local" | "dask" | "ray" | "spark")` adds retries, timeouts and backpressure.
- **Jobs:**
  - a job manifest with dataset fingerprint, inputs, config, library versions and models;
  - atomic, idempotent partition outputs;
  - resume after a crash, and re-run of only the partitions whose input files changed;
  - dead-letter isolation of bad rows (by bisection);
  - validation gates and a partial-failure policy;
  - cancellation, status, an audit log, and tenant quotas.
- **Pipelines:**
  - `transform` with a content-addressed `FeatureCache` and `fit_on_sample`;
  - exact `aggregate` from mergeable partials, and an out-of-core `join`;
  - distributed `process_media` (image / audio / video / text) with per-file errors;
  - `build_index` and `multimodal_join`.
- **Training:** `IncrementalTrainer` (out-of-core `partial_fit`), `distributed_cv`,
  `distributed_search` (Optuna), `predict_dataset`, `shard_dataset` / `torchrun_command` for DDP,
  and `train_lightgbm_dask`.
- **Catalog and governance:**
  - `Catalog`: versions that dedupe on fingerprint, time-travel snapshots and diffs, lineage,
    grants, search, quality and lifecycle policies;
  - AES-256-GCM file encryption with secret-store keys, and `require_tls`;
  - `PIIMasker` (token or salted-hash modes);
  - deny-overrides `Policy`, `TenantQuota` and `apply_lifecycle`.
- **Observability:** `JobMonitor` records throughput, skew, worker imbalance, CPU / RAM and cost per
  GB. It exports Prometheus (serve or push) and OpenTelemetry spans, and writes an HTML dashboard.
- **Workflows:** DAGs with dynamic fan-out, resource pools, priorities, retries, cancellation, cost
  limits, cron schedules, version hashes, resume, and Airflow / Argo export.
- **Deployment:** `render_kubernetes` (control plane, Dask or KubeRay CPU and GPU pools,
  NetworkPolicy, ResourceQuota, IRSA) and an `aws_reference()` architecture.
- **Benchmarks:** `generate` (seeded synthetic data) and `run_benchmark`, which records time, peak
  RAM, CPU, throughput, scaling efficiency, recovery after an injected failure, cost per GB, and
  correctness against a single-node checksum.
- **`AutoPipeline(execution="auto", memory_limit=, workers=)`:** plans the run and analyzes the
  dataset (profile, schema evolution, sampled quality score, likely keys), or runs a distributed media
  scan with the modality's report.

Verified on small data on one machine with the local, Dask (local cluster) and Ray back-ends. Spark,
object stores, Kubernetes and terabyte-scale runs are not covered by the tests.

### Added: the audio intelligence engine (`mlpilot.audio`)
Speech, sound and music, built the same way as the vision and text engines. The core is NumPy /
SciPy only; pretrained models are used only when you name one (`prefetch`, `revision=`, `offline=True`).
See the [guide](https://dataspoof.github.io/dataspoof-mlpilot/guide/audio-engine/).

- **Audio Dataset Intelligence Report:** `mlpilot.audio.load(...).analyze()` gives:
  - recordings and hours;
  - exact and perceptual duplicates (embeddings confirmed by fingerprints), low-quality share;
  - noise profile (hum, hiss, rumble, babble) and recording environment;
  - speech share and estimated speakers;
  - acoustic clusters, outliers, label validation, class / speaker balance;
  - leakage between splits;
  - a readiness score and recommended actions, plus an HTML report.
- **Signal processing:**
  - filters: high / low / band-pass, hum notch;
  - spectral-gating noise reduction, dereverberation, blind RT60 estimation;
  - compression, normalization, clipping repair;
  - HPSS, NMF and Demucs source separation, and speech enhancement.
- **Augmentation:** time stretch, pitch shift, speed perturbation, noise at an SNR (coloured or
  recorded), synthetic and recorded room impulse responses, mixing, SpecAugment, `AudioAugmenter`
  chains, and audiomentations / pedalboard adapters.
- **Speech:**
  - VAD (energy, Silero, WebRTC);
  - diarization on a CPU, or with pyannote;
  - transcription with word timestamps (faster-whisper / whisper / transformers), speaker-attributed
    transcripts;
  - speaker embeddings, verification (EER calibration), and consent-gated identification;
  - language, emotion and accent recognition, punctuation restoration;
  - query-by-example keyword spotting;
  - speech quality (SNR, reverberation, bandwidth, hum, 1-5 estimate) and prosody (YIN pitch).
- **Sound:**
  - AudioSet (AST) and CLAP zero-shot classification, acoustic scenes;
  - timestamped sound event detection, onsets and event counting;
  - unsupervised machine / environment anomaly detection with time ranges;
  - impulsive-event (gunshot / explosion) candidates;
  - microphone-array localization (GCC-PHAT).
- **Music:**
  - tempo and beat tracking, key and chord recognition;
  - melody transcription to MIDI, singing detection;
  - landmark fingerprinting, similarity search;
  - genre and instrument models.
- **Embeddings and models:**
  - `AudioEncoder`: hand-crafted, wav2vec 2.0, HuBERT, WavLM, Whisper encoder, AST, CLAP, any
    Hugging Face repo or ONNX;
  - `ClapModel` text-audio search, EnCodec compression;
  - `AudioClassifier`: a CPU-trainable log-mel CNN, or fine-tuned / frozen pretrained models, with
    mixed precision, DDP, checkpoints, multilabel, ONNX export and quantization;
  - SimCLR self-supervised pre-training.
- **Metrics:**
  - recognition and speakers: WER and CER (per character for CJK), DER, EER, minDCF;
  - signal: SNR, SI-SDR, STOI / ESTOI, PESQ;
  - sound events: segment and event F1, frame mAP;
  - calibration, and robustness under noise / reverb / telephone / clipping / speed.
- **Explainability:** occlusion and gradient saliency on spectrograms, spectrogram rendering, and HTML
  error galleries with playable clips.
- **Production:**
  - `AudioDriftMonitor`: signal, noise, device, embedding, cluster, speaker and language drift, with
    a PSI + KS significance check;
  - `PerformanceMonitor` (accuracy / WER) with retraining triggers;
  - dataset versioning, including the preprocessing config.
- **AutoAudio:** `recommend` and `AutoAudio` cover classification (AutoML features vs embeddings vs
  CNN), speech recognition (WER evaluation), anomaly detection and sound events.
- **Also:**
  - generation (MMS text-to-speech, MusicGen) and test signals;
  - new extras `[audio-models]` and `[speech]`;
  - `mlpilot.audio` is reachable straight from `import mlpilot`.

### Fixed (vision, found while integrating with transformers 5)
- `ZeroShotClassifier` and the CLIP / SigLIP backbones handle `get_*_features` returning model outputs.
- Hugging Face vision backbones use the model's own input size.

### Added: the vision engine (`mlpilot.vision`)
An image dataset goes in. MLPilot understands it, finds its problems, recommends the task and the
model, trains, evaluates, explains, exports and monitors. The core is CPU-only; PyTorch, timm,
transformers, Ultralytics and ONNX Runtime are used when installed. See the
[guide](https://dataspoof.github.io/dataspoof-mlpilot/guide/vision-engine/).

- **Loading:** `mlpilot.vision.load` reads folders (class and train/val/test layouts), globs, lists,
  URLs, DataFrames and CSV files, plus COCO, YOLO, VOC and LabelMe annotations.
- **Dataset intelligence:** `ds.analyze()` returns a readiness report covering:
  - quality, duplicates, visual clusters and outliers;
  - label problems: neighbour disagreement, duplicates with different labels;
  - content: complexity, object estimate, background, composition, watermarks and repeated
    overlays, orientation, an AI-generation estimate;
  - capture conditions and split leakage;
  - a task and model recommendation.
- **Embeddings:** `ImageEncoder` supports hand-crafted features, any torchvision or timm backbone,
  CLIP, SigLIP, DINOv2 and MAE, and ONNX models. It batches, runs on GPU or Apple MPS, supports half
  precision, and caches vectors on disk. Also `ImageIndex` similarity search and `cluster_images`.
- **Models:** `VisionClassifier` provides:
  - transfer learning and fine-tuning, with layer-wise learning rates;
  - mixed precision, DDP under `torchrun`, checkpoints and resume, early stopping;
  - MixUp, CutMix, random erasing, label smoothing;
  - multiclass and multilabel, test-time augmentation;
  - ONNX and TorchScript export, int8 quantization.

  Also `OnnxClassifier`, `distill` and `tune_classifier` (Optuna).
- **Tasks:**
  - detection: torchvision, YOLO, RT-DETR, and open-vocabulary OWL-ViT / Grounding DINO;
  - semantic segmentation: DeepLab, LR-ASPP, FCN, SegFormer and a trainable U-Net;
  - instance segmentation (Mask R-CNN, YOLO-seg) and SAM / SAM 2;
  - pose estimation;
  - OCR with layout and table rebuilding, and handwriting (TrOCR);
  - CLIP / SigLIP zero-shot and multilabel classification, and image-text search;
  - captioning and visual question answering;
  - detector and segmenter training.
- **Annotation:**
  - `AnnotationSet` with COCO, YOLO, VOC and LabelMe conversion;
  - validation, multi-annotator consensus (Fleiss' kappa, box merging);
  - active learning (uncertainty, diversity, hybrid), pseudo- and auto-labelling;
  - a persistent `ReviewQueue`;
  - a self-contained HTML annotation tool (boxes, polygons, labels, COCO export).
- **Preparation:**
  - restoration: super-resolution, deblurring, inpainting, background removal and matting,
    perspective and lens correction;
  - colour normalization and Fourier domain adaptation;
  - augmentation: MixUp, CutMix, random erasing, mosaic with boxes, test-time augmentation;
  - Albumentations and Kornia adapters.
- **Evaluation:**
  - classification report: confusion matrix, per-class precision / recall / F1, ROC-AUC, PR-AUC,
    top-k, ECE and temperature scaling;
  - detection mAP and segmentation IoU / Dice;
  - slices by capture condition, bias reports, OOD scores;
  - HTML error galleries and adversarial robustness (FGSM / PGD, black-box).
- **Explainability:** Grad-CAM, saliency, SmoothGrad, and model-agnostic occlusion maps.
- **Operations:**
  - curation plans that change nothing until approved, then copy into a new folder;
  - leakage detection (duplicates, video frames, cameras, subjects) and leakage-safe splits;
  - dataset versioning on `DataRepository`, with diffs;
  - `ImageDriftMonitor`: image statistics with PSI + KS, conditions, embeddings, clusters, concepts.
- **AutoCV:** `recommend` and `AutoCV` compare hand-crafted features + AutoML, frozen embeddings +
  a linear model, and fine-tuning, then explain and export the winner.
- **New extras:** `[vision-models]` (PyTorch, torchvision, timm, transformers, ONNX Runtime) and
  `[yolo]` (Ultralytics, AGPL-3.0).
- `mlpilot.vision` and `mlpilot.text` are reachable straight from `import mlpilot`, and load on first use.

### Added: multilingual text and NLP (`mlpilot.text`)
Text support was English-only. It now works for Hindi, Arabic, Chinese, Japanese, Korean, Russian,
Spanish, Urdu, Persian, Bengali, Tamil, Thai, Hinglish and other languages, with no downloads.
See the [guide](https://dataspoof.github.io/dataspoof-mlpilot/guide/text/).

- **Language and script detection, offline.**
  - Exact script rules, letters unique to Urdu and Persian, stopword voting, and `langdetect` as a
    tie-breaker.
  - 50+ languages, including romanised Hindi (`hi-Latn`).
  - `language_profile`, `script_mix` and `script_profile` describe a whole collection.
- **Normalization** (`normalize_text`, with presets):
  - Unicode forms (NFC/NFKC/NFD/NFKD), ligatures, full-width characters.
  - Accents removed safely: only from Latin, Greek and Cyrillic letters.
  - Zero-width characters, HTML entities and tags, Markdown.
  - URLs, emails, mentions, hashtags, numbers and emoji: keep, remove or replace with a token.
  - Native digits to ASCII, repeated characters, punctuation.
  - Arabic tashkeel, tatweel and alef forms; Devanagari nukta; Turkish i; German ß;
    Traditional/Simplified Chinese.
- **Tokenization and stopwords.**
  - Unicode word tokens that keep combining marks.
  - Chinese, Japanese and Thai through jieba, janome or pythainlp when installed, otherwise character
    bigrams.
  - Multilingual sentence splitting (`।`, `؟`, `۔`, `。！？`).
  - Character n-grams and a BPE `SubwordTokenizer` (or any Hugging Face tokenizer).
  - Stopword lists for 35+ languages, configurable.
- **Quality analysis** (`analyze_text_quality`): a 0-100 score and per-text measures.
  - Readability, with localized formulas for es, fr, de, it, pt and nl.
  - Lexical diversity, repetition, gibberish, information density, toxicity, PII, truncation.
  - Exact and MinHash near duplicates, boilerplate lines, language mix.
  - Label conflicts, cross-validated label mismatches, label imbalance.
- **NLP:**
  - Keyphrases (YAKE-style, TextRank, TF-IDF), with CJK keyphrases that don't need a segmenter.
  - NMF/LDA topics with NPMI coherence and diversity.
  - Extractive summaries.
  - Rule-based entities in any language, plus spaCy and transformer back-ends.
  - POS tags, dependencies and noun chunks.
  - Multilingual transformer tasks: sentiment, emotion, zero-shot and intent, NLI, translation (NLLB,
    200 languages), question answering, relation extraction, abstractive summaries.
- **Embeddings.**
  - `TextEncoder`: local LSA, hashing, Word2Vec and FastText, or multilingual pretrained presets
    (MiniLM, LaBSE, E5, BGE-M3), with E5/BGE prefixes, batching, GPU and an on-disk cache.
  - SPLADE (`SparseEncoder`) and ColBERT-style MaxSim (`LateInteractionEncoder`).
  - PCA / SVD / UMAP / t-SNE, int8 and binary quantization.
  - `evaluate_embeddings`, `compare_encoders`, `embedding_drift`.
- **Search:**
  - `SearchIndex` (BM25, TF-IDF, dense, or a hybrid with reciprocal-rank fusion), evaluated with
    Recall@K, MRR, NDCG and MAP.
  - `similarity` and `semantic_duplicates`.
- **Documents:**
  - Read .txt, .md, .html, .json, .csv, .pdf and .docx with metadata.
  - Segment into headings, paragraphs, lists, tables and code; extract tables.
  - Seven chunking methods: fixed, sentence, paragraph, recursive, hierarchical, semantic, contextual.
  - Cross-document de-duplication.
- **Models:**
  - `TextClassifier`: multiclass, multilabel and hierarchical, on word + character TF-IDF or any
    encoder.
  - `fine_tune`: BERT, RoBERTa, DistilBERT, DeBERTa, XLM-R, mBERT, MuRIL and others, with optional
    LoRA via PEFT.
- **Metrics:** ROUGE, BLEU, chrF/chrF++ (scored on characters for CJK), BERTScore, entity F1 (exact
  or partial), MCC, Spearman, Recall@K, Precision@K, MRR, NDCG and MAP.
- **Monitoring:** `TextDriftMonitor` checks vocabulary distance and emerging terms, OOV rate,
  language and script shift, length PSI, embedding drift, confidence drop, topic drift and toxicity.
- **Three engines:** `TextDataEngine`, `NLPIntelligence` and `TextModelEngine`.
- **Pipeline steps:** `text_normalize`, `text_language`, `text_features`, `text_dedupe`,
  `text_remove_boilerplate`, `text_filter_language`.
- **New extras:** `[text-multilingual]` (segmenters), `[documents]` (PDF/Word) and `[text-models]`
  (transformers, sentence-transformers, PEFT). The `-text` capability package includes the first two.

### Fixed
- **The Rust text cleaner deleted Chinese, Japanese and Korean text.** Its emoji range
  (`U+24C2-U+1F251`) covered every CJK character, so `preprocess_text` returned `""` for them.
- **Embeddings cut Hindi words apart:** the old tokenizer dropped vowel signs (`अच्छी` → `अच`), and
  turned whole Chinese sentences into a single token. `TextEmbeddings` now tokenizes every language
  (`analyzer="auto"` or `"char"`). Pipelines saved earlier keep their original tokenizer and vectors.
- **Short Chinese and Japanese texts weren't recognised as text.** Column detection, the text
  engine and the multimodal engine now weigh CJK characters, and count words per language.
- **Language-aware older functions:**
  - `preprocess_text(language=...)`.
  - `detect_language` and `filter_by_language`, which no longer need `langdetect` and accept several
    languages.
  - `correct_spelling_text(language=...)`, which leaves other scripts untouched.
  - `redact_profanity(words=..., multilingual=True)`.

## [2.4.1] — 2026-11-30

### Fixed
- **`import mlpilot` failed on Polars versions without `pl.Float16`.** Google Colab ships
  Polars 1.35, which raised `AttributeError: module 'polars' has no attribute 'Float16'`. The
  `float16` embedding dtype now falls back to Float32 there. The test suite was run against
  Polars 1.35 on Python 3.13, the Colab setup.
- **The capability names now work as pip extras:** `pip install "dataspoof-mlpilot[tabular]"`,
  `[serving]`, `[agents]`, `[hub]` and `[integrations]`. The 2.4.0 notebooks asked for `[tabular]`,
  which didn't exist.
- **The example notebooks install themselves:** on Colab or a fresh environment, the first code cell
  installs or upgrades MLPilot to at least 2.4.1, and does nothing when it's already installed.
- **Scoring a frame with no columns crashed on older Polars.** `hash_rows` panics there, and a Rust
  panic isn't an `Exception`. The pipeline fingerprint now skips such frames and survives panics.
- **`AutoML(metric="mae")` and the other short metric names** (`rmse`, `mse`, `median_ae`, `mape`,
  `log_loss`) are accepted, matching the names AutoML prints.
- **Linux wheel on PyPI** (manylinux2014, x86-64), so Colab and Linux installs no longer compile
  from source.

### Changed
- **`examples/01_tabular_end_to_end.ipynb` uses a real CSV:** `examples/data/Company_Data.csv`,
  store-level car-seat sales with typical data problems. It walks every tabular capability in order:
  load, profile and EDA dashboard, quality, industry KPIs and rules, cleaning, contract validation,
  leakage, split, AutoML, evaluation with confidence intervals, error analysis, prediction intervals,
  SHAP, fairness, robustness, poisoning, clustering, anomalies, insights, model card, registry,
  export, monitoring and autonomous mode.

## [2.4.0] — 2026-11-28

### Added: install only what you need
- **Capability packages:** `dataspoof-mlpilot-core`, `-tabular`, `-text`, `-vision`, `-audio`,
  `-video`, `-multimodal`, `-serving`, `-agents`, `-hub` and `-integrations`. Each is a slim
  distribution that pins the same MLPilot version with exactly that capability's extras.
  - Generated from `mlpilot/packages.py` by `scripts/gen_packages.py` (`--check` in CI).
  - New extras `[video]` and `[multimodal]`.
- **CLI:** `mlpilot engines` lists installed engines and how to add the rest;
  `mlpilot install vision audio` prints, or with `--yes` runs, the pip command.

### Added: modality engines (`mlpilot.engines`)
- **One contract for every data type:** `ModalityEngine` covers ingest → validate → preprocess →
  features → AutoML → evaluate.
  - `EnginePipeline` runs it end to end and returns an `EngineResult`: dataset metadata, config,
    model, held-out metrics, quality report, reproducibility manifest, execution log and lineage.
  - Pipelines `save` / `load` and `predict`.
- **Engines:** `TabularPipeline`, `TextPipeline`, `VisionPipeline`, `AudioPipeline`,
  `VideoPipeline`, `MultimodalPipeline`, plus `auto_pipeline` / `detect_modality`.
- **Plugins:** discovered through the `mlpilot.engines` entry-point group, without importing their
  dependencies; `register_engine` registers one at run time.
- **Video** (`mlpilot.media.video`): `scan_videos`, `video_quality_report` (unreadable, empty, short,
  low-resolution, frozen, dark, duplicate clips, mixed frame rates), `read_frames` (uniform / per
  second / per scene), `detect_scenes`, `motion_features` (optical flow), `video_features`,
  `extract_frames`.
- **Multimodal:** detects each column's modality and fuses the features (early fusion).
  - Rows missing a modality keep the others, with `<column>__missing` indicators.
  - Training feature columns are kept, so a batch with no files of one kind still scores.
  - Modality importance: the held-out metric drop when one modality is shuffled.

### Added: domain intelligence (`mlpilot.domains`)
- **25 versioned industry packs and a shared data-science glossary:**
  - 419 concepts with column synonyms, 208 KPIs, 106 business rules, 114 feature recipes and
    131 ML use cases;
  - 749 glossary terms in 17 standard sections;
  - Retail, banking, manufacturing, transportation and healthcare are the deep packs.
- **Analysis:** `detect_domain`, `map_columns` (confidence scores, `needs_confirmation`, `confirm`),
  `compute_kpis`, `check_rules`, `add_domain_features` (RFM, entity aggregates, past-only rolling
  windows, ratios, tenure …), `recommend_use_cases`, `analyze` (report with `summary` /
  `to_markdown`), and `glossary` / `define` / `search_terms`.
- **Formulas:** KPIs and rules use a safe expression language, parsed and compiled to Polars, with
  no `eval`.
- **Company packs** extend industry packs (`extends:`), load from `MLPILOT_DOMAIN_PATH` or
  `register_domain`, and are checked with `validate_pack`.
- **Orchestration:** goals take `domain` (named industries are detected in plain-English requests)
  and `max_rule_violations`. Runs get a `domain_analysis` step that writes `domain_report.md` and can
  gate on high-severity rule violations.
- **CLI:** `mlpilot domains`, `mlpilot domain-report DATA`, `mlpilot define TERM`.

### Added: the Command Center (Hub web UI and API)
- **Twelve screens:**
  - Dashboard;
  - AutoPilot: plan from plain English, run, four-eyes approval in the UI, live steps, reports,
    reproduce;
  - Projects;
  - Data Studio: preview a step pipeline on a sample, save as a new dataset version with lineage;
  - Datasets: versions, profile, quality, industry analysis, compare, impact analysis;
  - Workflow Builder: validate, DAG, YAML, versioned workflows;
  - Experiments: grouping and run comparison;
  - Model Registry;
  - Deployments: direct / canary / shadow / blue-green records with promotion and rollback, health
    from monitoring;
  - Monitoring: trends, alerts, root-cause diagnosis;
  - Governance: policy engine with metric limits, signed models, mandatory risk review and highest
    allowed risk; compliance; risk classification; approvals; audit;
  - Settings: members, tokens, engines, capability packages, industry packs, glossary.
- **New tables:** projects, datasets, workflows, AutoPilot runs and deployments, plus a `risk`
  column on model versions (added in place to existing databases).
- **AutoPilot runs** execute in a background job. Successful runs publish their model to the Hub
  registry in the stage they reached (approvers recorded) and log an experiment run.

### Added: examples and docs
- **Seven master notebooks**, executed: `examples/01_tabular_end_to_end` … `07_autonomous_ml_workflow`,
  each with Basic, Advanced and Production parts (`scripts/build_example_notebooks.py`).
- **Guides:** engines & modular installation, domain intelligence, Command Center.
- **[Verified feature matrix](https://dataspoof.github.io/dataspoof-mlpilot/feature-matrix/):** every capability with its test evidence,
  and what is not built.

### Fixed
- **AutoML on free-text columns** embedded nothing for new rows. `GroupRareCategories` treated
  sentences as categories, so every unseen text became "Other" before the embeddings. Free text is
  now left alone.
- **The CLI** writes UTF-8, so reports no longer crash a cp1252 Windows console or pipe.

## [2.3.1] — 2026-11-22

### Fixed (found by a test sweep of every public function)
- **`clean_data()` (the interactive flow):**
  - It crashed on numeric columns with negative values (`replace_symbols_and_convert_to_float`
    applied string operations to floats). It also crashed when a text column's most common
    value was missing.
  - It no longer flags numeric columns (counts, fares) as PII, and it ignores low-confidence
    PII matches.
  - Complete numeric columns keep their integer dtype after KNN imputation.
  - The missing-values chart is optional: without the `[dashboard]` extra (matplotlib) the
    chart is skipped and imputation still runs.
- **Currency conversion:**
  - `replace_symbols_and_convert_to_float` and `replace_symbols` only convert text columns
    that are numbers once `$ ₹ € £` and thousands separators are removed.
  - The minus sign is kept, so "-$5" becomes -5.0, not 5.0.
  - Dates and hyphenated text are left untouched.
- **Cleaning helpers:**
  - `check_skewness` works on Polars 2 and returns `{column: skewness}`.
  - `fix_skewness` skips columns with values below -1.
  - `fix_incorrect_data_types` works on Polars frames and converts only columns that are
    mostly numeric (including pandas frames with Arrow-backed string columns).
  - `remove_outliers` keeps rows with missing values, and `check_outliers` handles all-empty
    columns.
- **`load_data`:** reads JSON / NDJSON and every format `mlpilot.read` supports.
- **`mlpilot.steps`:**
  - `drop_id_like_columns` keeps unique measurements (floats) and free text.
  - The outlier removers keep rows with missing values.
  - `fuzzy_deduplicate(keep="last")` now keeps the last row of each group.
  - `downcast_numeric` actually downcasts.
  - The Polars 2 deprecations in `replace_disguised_missing`, `check_referential_integrity`
    and `bin_numeric` are gone.
- **`standardize_column_names`:** maps `-` `.` `/` `:` `|` to `_`. Behaviour change:
  `first-name` → `first_name` (previously `firstname`).
- **Namespace:** `import mlpilot` no longer exposes the cleaning module's imports (`mlpilot.os`,
  `mlpilot.pl`, `mlpilot.KNNImputer`, ...).
- **Type checking:** mypy is clean with the mlflow and feast extras installed.

### Tests
- New suites:
  - `test_api_surface`: every module imports, `__all__` is accurate, and every CLI command
    answers `--help`.
  - `test_steps_functions`, covering every function in `mlpilot.steps`.
  - `test_legacy_cleaning`: the scripted interactive flow plus its helpers.

## [2.3.0] — 2026-11-22

### Added: the autonomous execution engine
- **`mlpilot.orchestration`:** a goal is a YAML file or a sentence, drafted by rules plus
  optional Claude and always validated.
  - The engine plans it into a typed workflow of registered tools only. Steps: ingest →
    quality / contract → leak-checked split → poisoning check → AutoML → evaluation against the
    goal → latency and size limits → SHAP → fairness → robustness → privacy → model-file scan →
    model card → register → promote → monitor baseline.
  - Runs can be resumed: each step's inputs are hashed, so only changed steps re-run.
  - Promotion waits for four-eyes approvals tied to the exact inputs.
  - Gates stop a run and are never retried away; unexpected errors are retried.
  - Each run records cost per step with a budget stop, an append-only event log, a
    reproducibility manifest and a report.
  - A killed run is taken over and resumed.
- **Cost-aware AutoML:** with latency or size limits, the engine searches for the best model
  that meets them.
- **CLI:** `mlpilot plan`, `run`, `approve`, `status`.

### Added: enterprise operations
- **Data observability and reconciliation** (`quality.DataMonitor`, `quality.reconcile`):
  - freshness, volume, schema, nulls and distribution over time, with SLAs;
  - source-to-destination checks of keys, changed rows, sums and schema.
- **Incident management** (`monitoring.diagnose`, `IncidentLog`):
  - root causes: upstream data, infrastructure, bad release, concept drift, covariate shift;
  - playbooks where low-risk actions run automatically and high-risk actions (rollback) need
    approval;
  - an incident closes only after a healthy verification.
- **Backups and disaster recovery** (`mlpilot.backup`, `mlpilot backup | restore | dr-drill`):
  - checksummed archives, consistent snapshots of live SQLite databases;
  - restores that are verified first and refuse path traversal;
  - drills that measure RTO and RPO, plus retention.
- **Supply chain** (`mlpilot.supply_chain`, `mlpilot scan-model | sbom`):
  - malicious pickle and joblib detection without executing anything, and ONNX checks;
  - CycloneDX 1.5 SBOM.
- **Serving:** per-client rate limits (`rate_limit=`, `AC_RATE_LIMIT`; `429` with
  `Retry-After`), and request validation against the model's input schema (`validate=`,
  `AC_VALIDATE`).
- **Model governance:**
  - `ModelRegistry.set_risk()`: unacceptable models are blocked; high-risk ones need two
    approvers and a current review;
  - `retire()`: archives every version and points to the replacement.
- **Active learning** (`mlpilot.labeling`): uncertainty and diversity selection, a labeling
  queue with votes and agreement, and a simulation against random labeling.
- **Privacy attacks** (`mlpilot.model_privacy`):
  - membership inference and model extraction tests;
  - an engine gate, `max_membership_auc`.
- **Hub multi-tenancy:**
  - organisations with quotas (workspaces, model versions, storage, runs per day);
  - cross-tenant membership refused;
  - usage metered per tenant and day;
  - existing databases migrated in place.
- **CI:** a `certify` job that every release requires. It runs the production-guarantee
  suites and a live sequence (autonomous run, model scan, DR drill, SBOM) and uploads the
  evidence.
- **Docs:**
  - [Autonomous engine & operations guide](https://dataspoof.github.io/dataspoof-mlpilot/guide/enterprise-operations/);
  - [enterprise gap audit](https://dataspoof.github.io/dataspoof-mlpilot/enterprise-gap-audit/);
  - the GitHub-readable API reference is now generated by `scripts/gen_api_ref.py`.

### Fixed
- `AutoML` on a pure free-text dataset: the cleaning step dropped the text column as an ID
  (every review is unique). Text columns are now kept and embedded.

## [2.2.0] — 2026-11-12

### Added: images taken in hard conditions
- **Weather and lighting** (`media.conditions`):
  - detects fog, rain, snow, low light, glare, motion blur, sensor noise and JPEG damage
    (each scored 0-1 and tagged at 0.5);
  - `condition_report` shows which conditions a dataset covers and flags the rare or missing ones;
  - `apply_condition` simulates all of them, plus shadow and cutout, at severity 1-5;
  - `enhance` restores images: dehaze, low-light brightening, denoise, sharpen.
- **Faces** (`media.faces`, `[vision]` extra):
  - detection;
  - how much of a face is covered, and by what (hair, mask, sunglasses or object), in a per-image
    `occlusion_report`;
  - simulated coverings for training;
  - blurring or pixelating for privacy (`anonymize`, `blur_regions`).
- **Licence plates** (`media.plates`, `[ocr]` extra):
  - detection and OCR, with plate patterns (`IN`, `IN_BH`, `UK`, `EU`, `US`) that fix OCR
    look-alikes;
  - optional restoration before reading;
  - `plate_report`, which pairs each read with the conditions in the image.
- **Robustness benchmark** (`media.benchmark`):
  - `condition_benchmark` re-scores any image model per condition and severity, with face
    coverings included;
  - `condition_augment` builds training sets from the weakest conditions;
  - ready-made predictors for AutoML image classifiers, plate reading and face counting.
- New extras: `vision` (OpenCV 4: OpenCV 5 no longer ships the detector models) and `ocr`
  (RapidOCR; its models are bundled, so nothing is downloaded at run time).
- Image functions also accept numpy arrays, alongside PIL images and paths.

### Added: quantization
- **Models** (`mlpilot.deploy.quantize`, `[onnx]` extra):
  - `quantize_model` writes int8 and fp16 ONNX variants of a model and measures each on held-out
    data (file size, speed, metric change and agreement with the original), then recommends
    one;
  - `export_model(..., format="onnx", quantize="int8" | "uint8" | "fp16")`, `quantize_onnx`
    for any ONNX model, and a `mlpilot quantize` CLI command;
  - models with nothing to quantize (tree ensembles, linear models, k-NN) are reported as
    such rather than exported unchanged.
- **AutoML:** a new opt-in `mlp` model family (scikit-learn neural network), used only when
  named in `include=`. It is the AutoML model family that quantization shrinks.
- **CI/CD:** a `quantization` gate in `gates.yml` (`mode`, `max_drop`, `min_agreement`,
  `required`).
- **Embeddings:**
  - `TextEmbeddings(dtype="float32" | "float16" | "int8")`;
  - `quantize_vectors` / `dequantize_vectors` with a per-dimension int8 scale learned on
    training data.
- **Tables:**
  - `optimize_dtypes` and the `OptimizeDtypes` pipeline step shrink column types without
    changing values (integers by range, floats only when they survive the round trip, text
    to Categorical);
  - the step learns the types on training data and never overflows on new data.

### Fixed
- `save_cleaned_data(quantize=True)` no longer fails on integers above 2.1 billion (it cast
  every `Int64` column to `Int32`).
- `ClipOutliers` no longer fails on small integer columns (`Int8`, `Int16`, `UInt8`, …)
  whose learned fences lie outside the type's range.

## [2.1.0] — 2026-11-09

### Renamed: AutomatedCleaning is now MLPilot
- **Names:**
  - the distribution is `dataspoof-mlpilot` (PyPI refused `mlpilot` as too similar to an existing project);
  - the import is `import mlpilot`, and the CLI is `mlpilot`;
  - `MLPilotWarning` replaces `AutomatedCleaningWarning`, which remains as an alias.
- **Compatibility:**
  - `import automatedcleaning` and pickles that refer to `automatedcleaning.*` classes resolve to
    the same `mlpilot` modules, so models saved by AutomatedCleaning keep loading with the same
    classes;
  - the `AutomatedCleaning` project on PyPI gets a final 2.0.1 that installs `dataspoof-mlpilot`.
- **Unchanged:** the `AC_*` environment variables, the `ac_*` Prometheus metrics and the saved-file
  formats (`dataspoof.*`).
- **Renamed with the library:**
  - the Helm chart (`mlpilot-hub`), the OPA policy package (`data.mlpilot`) and the Prometheus job;
  - the Grafana dashboard file;
  - the MLflow tag prefix and the default OpenLineage namespace.

## [2.0.0] — 2026-11-09

### Breaking
- **Lean core install.** `pip install AutomatedCleaning` now installs only the core
  dependencies. The heavy ones moved to extras:
  - `[nlp]`: nltk
  - `[dashboard]`: plotly, matplotlib, missingno, pyfiglet
  - `[pii]`: presidio
  - `[llm]`: anthropic, langchain-anthropic

  To get what 1.x installed, use `pip install "AutomatedCleaning[all]"`. A feature whose extra
  is missing raises an `ImportError` naming the extra to install.
- `setup.py` was removed. The build is defined only in `pyproject.toml` (maturin).

### Changed
- **No side effects at import.**
  - Importing the library no longer downloads NLTK data, changes the application's warning
    filters, or reconfigures logging.
  - NLTK corpora are downloaded on first use, and never when `AC_OFFLINE` is set. Text cleaning
    falls back to a built-in stopword list when NLTK isn't installed.
- **Typed package.** It ships a `py.typed` marker and stubs for the Rust extension, and passes
  `mypy`.
- **CI** now runs:
  - tests across Linux, macOS and Windows × Python 3.11–3.13 × Polars 1/2;
  - a core-only install test;
  - mypy;
  - pip-audit and cargo-audit.

  Releases publish with PyPI Trusted Publishing, signed build-provenance attestations and a
  CycloneDX SBOM.
- Interactive AI corrections use `ANTHROPIC_API_KEY` when it is set, and the current Claude model.

### Added
- **Hub, the multi-user platform server** (`automatedcleaning.hub`, `[server]` extra):
  - workspaces, with SSO through OIDC and identity-provider group mapping;
  - API tokens and service accounts;
  - four roles (viewer, data scientist, approver, admin);
  - runs and a model registry with immutable, checksummed artifacts on disk, S3, GCS or Azure;
  - two-person production approvals with policy gates;
  - monitoring results;
  - a hash-chained, verifiable and exportable audit log;
  - a web UI, the Python client `HubClient`, and `automatedcleaning hub serve | create-admin`.
- **Hub deployment:** a Docker image with compose (plus PostgreSQL), a Helm chart, and a
  Terraform module for AWS (S3, RDS, Secrets Manager, IAM role, Helm release).
- **Forecasting** (`Forecaster`):
  - multiple series and multi-step horizons;
  - rolling-origin backtests against seasonal-naive;
  - conformal intervals and hierarchical reconciliation.
- **Causal inference** (`estimate_effect`): doubly-robust AIPW with overlap and balance
  diagnostics. **Uplift:** `UpliftModel` and `qini`.
- **Anomaly detection** (`AutoAnomaly`): an ensemble of three detectors with plain-language
  explanations.
- **AutoML:**
  - conformal `predict_interval` and `predict_set`;
  - `search="optuna"`, `imbalance="auto"`, `n_jobs`;
  - `predict_with_proba` and `set_inference_threads`.
- **Serving:**
  - Prometheus `/metrics` and OpenTelemetry tracing;
  - canary and shadow rollouts, and `app_from_registry`;
  - SageMaker, Vertex AI and Azure ML routes and Docker targets;
  - an ASGI app and the `container` entry point;
  - single-row latency down from about 500 ms to about 50 ms.
- **Security:**
  - Ed25519 model signing, verified before unpickling whenever `AC_MODEL_PUBLIC_KEY` is set;
  - `skops` export;
  - signing on registration with `register(..., sign_with=...)`.
- **Monitoring:**
  - PagerDuty and Opsgenie alert handlers;
  - `join_labels` and `Monitor.check_labels` for labels that arrive later;
  - `sql_sink` and `Monitor.on_check`;
  - `SQLSource.insert` and `execute`.
- **Scale:**
  - `transform_file` for files of any size;
  - Spark, Ray and Dask scoring;
  - `to_sql` SQL pushdown of fitted cleaning pipelines.
- **Integrations:** Airflow operators, Prefect tasks and flow, Dagster assets, Kafka stream
  scoring, and plain `integrations.tasks`.
- **MLflow** (`integrations.mlflow`, `[mlflow]` extra):
  - batched, idempotent export of runs and whole trackers;
  - AutoML models logged as pyfunc models with a signature, so they serve with `mlflow models serve`;
  - `export_registry` (stages become aliases) and `load_automl`.
- **DVC** (`integrations.dvc`, `[dvc]` extra): `DVCRepo` (init, remotes, track, push and pull,
  read any revision, checkout, `log_to_run`) and `export_repository` for `DataRepository`
  history.
- **Feast** (`integrations.feast`, `[feast]` extra): `export_to_feast` writes, applies and
  materializes a Feast repository.
- **Data splitting** (`split_data`, `cv_folds`, `check_split`): stratified, grouped and time-ordered
  splits with gaps; every split is leak-checked (shared groups, time overlap, duplicate rows, unseen classes).
- **Model security:** `robustness_report` (noise stability, a minimal adversarial attack,
  feature sensitivity, extreme inputs) and `poisoning_report` (confident-learning label errors,
  conflicting duplicates, backdoor triggers, outliers).
- **Environments** (`Environments`, `environments.yml`): isolated dev / QA / prod registries;
  `release` enforces order, source stage, metric gates, four-eyes approvals and signatures, and
  records provenance on both sides. The registry and Hub gain a `qa` stage.
- **Model CI/CD:** the CLI commands `train`, `gate`, `register`, `promote`, `release`, `latest`,
  `deploy-sagemaker` and `cicd init` (GitHub Actions / GitLab CI pipelines, checked with actionlint).
- **Secrets** (`secretstore`): `vault://` (token, AppRole, Kubernetes; KV v1 and v2), `aws-sm://`,
  `env://` and `file://` references, resolved wherever credentials are read.
- **Open Policy Agent for the Hub** (`hub.policy`): deny-overrides access rules, promotion rules
  and fail-closed behaviour, plus Rego policies with unit tests in `deploy/opa`.
- **Serving:**
  - `POST /feedback` with prediction IDs, live-accuracy metrics and `join_feedback`;
  - hot reload (`watch=`, `POST /admin/reload`, registry-following);
  - live drift, estimated-performance and alert gauges (`monitor=`).
- **Monitoring before labels:** `PerformanceEstimator` (CBPE, direct loss estimation),
  `domain_classifier_drift`, and `estimated_performance` alerts in `Monitor.check`.
- **Grafana + Prometheus** (`deploy/monitoring`): a dashboard, 14 alert rules with `promtool`
  unit tests, and a compose stack.
- **Lineage** (`lineage`): OpenLineage run events with schema, quality and version facets; HTTP
  and file transports; `emit_tracked_run`, `emit_dataset_version`, `LineageGraph`.
- **Catalogs and orchestration:** AWS Glue (catalog tables, partitions, reads, job runs) and Azure
  Data Factory pipeline runs.
- **AWS deployment** (`deploy.aws`): ECR push and blue/green SageMaker endpoints (serverless or
  instances, autoscaling, data capture, rollback alarms); Terraform for SageMaker and ECS Fargate.
- **Evidently** (`integrations.evidently`): reports plus agreement with the built-in drift report.
- **Tests against real infrastructure:** Prometheus, Grafana, Vault, OPA and Marquez in Docker
  (`AC_DOCKER_TESTS=1`); moto for AWS; dedicated CI jobs.
- These three are tested against the real tools (MLflow server and model server, git + DVC
  with a remote, Feast), including in a dedicated CI job.
- **Image and audio data** (`media`):
  - quality audits (corrupt files, exact and near duplicates, blur, exposure, clipping, silence,
    mixed formats);
  - preprocessors (EXIF-aware image resize and normalise; audio resample, trim and level);
  - augmentation;
  - features for AutoML (colour and edge-orientation histograms; MFCC and spectral features).
- **Statistical testing** (`stats`):
  - automatic test selection with assumption checks, effect sizes and confidence intervals;
  - chi-square and Fisher's exact test, correlations;
  - A/B tests, power analysis, multiple-testing correction, `test_all`.
- **Data version control** (`DataRepository`): content-addressed commits, tags, row-level
  diffs, checksum-verified checkout, links to experiment runs, garbage collection.
- **Feature store** (`FeatureStore`, `Entity`, `FeatureView`): point-in-time-correct
  historical joins with TTL, an SQLite online store, `materialize`, schema guards.
- **Documentation site** (MkDocs Material with an API reference), plus `SECURITY.md`,
  `CONTRIBUTING.md` and a versioning policy.

### Removed
- `automatedcleaning/cleaning_update.py`: dead code that nothing imported.

## [1.14.0] — 2026-11-08
- **Ingestion & connectors:**
  - files, globs, HTTP, and S3 / GCS / Azure;
  - any SQL database (bound parameters);
  - Snowflake and BigQuery;
  - REST APIs with five pagination styles;
  - reusable schema inference and incremental loads.
- **Experiment tracking & model registry:** runs, dataset fingerprints, dev → staging →
  production promotion with metric gates, audit history and rollback.
- **Deployment:**
  - batch scoring and a REST API (API keys, prediction log);
  - bundle, pickle and ONNX export;
  - Docker build contexts and a CLI.
- **Monitoring:** data and prediction drift (PSI), accuracy decay, alerts and webhooks, and
  champion-vs-challenger retraining.
- **Insights & reporting:** significance-tested findings, executive reports, and optional
  narratives written by Claude.

## [1.13.0] — 2026-11-06
- **Feature engineering:**
  - dates, out-of-fold target encoding, interactions, aggregations, lags, text embeddings;
  - feature selection and leakage detection.
- **AutoML:** task detection, time-budgeted model search, an ensemble, and AutoCluster.
- **Evaluation & explainability:** metrics with confidence intervals, built-in SHAP, error
  analysis, fairness checks and model cards.

## [1.12.0] — 2026-11-06
- Profiling & data quality: automated EDA, the 0–100 quality score, YAML data contracts, schema
  diffs and quality gates.

## [1.11.0] — 2026-11-05
- Shared `Step` / `Pipeline` core and the stateful cleaning pipeline (JSON save/load, audit
  reports, schema checks).

## [1.10.0] and earlier — 2026-07
- 1.10.0: 8 more data-quality checks in the dashboard.
- 1.9.0: column pickers in the dashboard.
- 1.8.x: the dashboard data-quality panel.
- 1.7.0: the enterprise dashboard redesign.
- 1.6.x: 43 additional cleaning steps and a dependency cleanup.
- 1.5.x: the Rust compute backend.
