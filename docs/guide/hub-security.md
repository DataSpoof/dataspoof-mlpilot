# Hub security and hardening

The Hub holds a company's data, models and prediction endpoints, so it defends each one in layers. This page
lists every control, the setting that turns it on, and a checklist for production.

## Production checklist

Set these before the Hub holds real data:

| Setting | Why |
|---|---|
| TLS: `mlpilot hub serve --ssl-certfile ... --ssl-keyfile ...`, or a TLS proxy with `--forwarded-allow-ips <proxy>` | tokens and data never travel in clear text |
| `AC_HUB_DATABASE_URL=postgresql+psycopg://...` | SQLite is for one machine and trials (the Hub warns at start-up) |
| `AC_HUB_ENCRYPTION_KEY=vault://...` (make one with `mlpilot hub new-key`) | artifacts and datasets are encrypted at rest |
| `AC_HUB_REQUIRE_MFA=1` | approvals, production deploys and admin actions need a second factor |
| `AC_HUB_KERNEL_ISOLATION=required` (Linux with bubblewrap) | notebooks are held in by the operating system, not only by Python |
| `AC_HUB_AUDIT_SINK=syslog+tcp://siem:6514` or `file:///var/log/mlpilot/audit.jsonl` | a copy of the audit log that the Hub can only append to |
| `AC_HUB_ALERT_WEBHOOK=https://...` | security events reach a person straight away |
| OIDC single sign-on (`AC_OIDC_ISSUER`, `AC_OIDC_AUDIENCE`) | people sign in with company accounts, and leaving staff lose access |

## Signing in

- **API tokens** (`ach_...`) are stored only as SHA-256 hashes. Each one expires: 30 days by default, 365 at
  most. The bootstrap admin token lasts 7 days.
- **Scoped tokens** do less than their owner can:
  ```bash
  curl -X POST https://hub/api/tokens -H "Authorization: Bearer $TOKEN" \
       -d '{"name": "dashboard", "scopes": ["read"], "workspace": "risk", "days": 7}'
  ```
  - `read` allows reads only.
  - `write` allows changes.
  - `predict` reaches only the prediction endpoints.
  - `workspace` confines a token to one workspace.
  - A scoped token can never manage tokens, accounts, organisations or the audit log.
- **Notebook kernels and background jobs** get a one-day token for their own workspace only.
- **Browser sessions.** The Console exchanges the token for an `HttpOnly`, `SameSite=Strict` cookie
  (`Secure` over HTTPS), so no script on the page can read a credential.
  - Writes also need the `X-CSRF-Token` header, and an `Origin` that matches the Hub.
  - A session ends after `AC_HUB_SESSION_IDLE_MINUTES` without use (default 60).
  - It also ends `AC_HUB_SESSION_HOURS` after sign-in (default 12).
- **Second factor.** With `AC_HUB_REQUIRE_MFA=1`, the following need a second factor:
  - approving a production promotion;
  - promoting a model or deploying it to production;
  - creating tokens or service accounts for others;
  - changing workspace members.

  Any one of these counts as a second factor:
  - an SSO sign-in whose `amr` claim shows one;
  - a browser session confirmed with an authenticator code (`POST /api/session/mfa`);
  - an `X-MFA-Code` header.

  To enrol an authenticator app, call `POST /api/me/mfa/setup`, then `POST /api/me/mfa/enable` with a code.
  The secrets are encrypted when an encryption key is set, and a code can't be used twice.
- **Four-eyes rule.** A production promotion must be approved by someone other than the person who requested it.

## Rate limits and lockout

| Setting | Default | What it does |
|---|---|---|
| `AC_HUB_RATE_LIMIT` | `600/minute` | requests to `/api/` per caller (credential, else IP address) |
| `AC_HUB_PREDICT_RATE_LIMIT` | `1200/minute` | requests to `/v1/predict/` per caller |
| `AC_HUB_LOCKOUT` | `10/300/900` | 10 failed sign-ins in 300 s lock the address out for 900 s |

Refused requests get `429` with `Retry-After`. Lockouts are written to the audit log and raise an alert.

## HTTPS

`AC_HUB_REQUIRE_HTTPS` controls plain HTTP:

| Value | Plain HTTP is |
|---|---|
| `auto` (default) | refused from other machines and allowed from this one |
| `1` | always refused |
| `0` | always allowed |

`/health` stays open for load-balancer probes. Over HTTPS every response carries
`Strict-Transport-Security` (`AC_HUB_HSTS_SECONDS`, default one year).

`mlpilot hub serve` refuses to listen on a network address without one of:
- TLS;
- a trusted proxy;
- `--allow-http`.

## Prediction endpoints

- **Deployment keys** (`mlp_...`) call exactly one deployment's `POST /v1/predict/<name>` and nothing else.
  - Optionally, a key can be limited to some IP ranges and given a daily record quota.
  - Each key expires, and it can be revoked at any time.
  - Creating one needs `approver` for production deployments, else `data_scientist`.

  ```bash
  curl -X POST https://hub/api/workspaces/risk/console/deployments/loan-default/keys \
       -H "Authorization: Bearer $TOKEN" \
       -d '{"name": "website", "allowed_ips": ["203.0.113.0/24"], "daily_quota": 50000, "days": 90}'
  ```
- **Request limits:**
  - `AC_HUB_MAX_PREDICT_MB` caps the body size (default 10 MB, answered with `413`);
  - `AC_HUB_PREDICT_TIMEOUT_S` caps scoring time (default 30 s, answered with `504`);
  - `AC_HUB_PREDICT_CONCURRENCY` caps concurrent scoring (default 8, answered with `503` when busy);
  - `NaN` and `Infinity` are refused.
- **Giving away less.** These make a model harder to copy or probe:
  - Probabilities are rounded to 3 decimals by default.
  - A deployment's `output` setting can give `{"probabilities": "none"}` (labels only), or `full`.
  - Values outside the training range, and categories the model never saw, are listed in `unusual_inputs`.

## Models can't run code when loaded

Model files are joblib pickles, and unpickling can run any code. MLPilot loads them with an allowlist instead:
- it allows only NumPy, SciPy, scikit-learn, LightGBM, XGBoost, CatBoost, pandas, Polars and MLPilot's own
  model classes;
- it denies functions that read files, run commands or evaluate code, even inside those packages.

A booby-trapped file fails with `UnsafePickleError` before anything runs.

For a model with your own classes, choose one:
- `load_model(path, trusted=True)` for one model;
- `AC_PICKLE_ALLOW=mycompany.models` to allow your package;
- `AC_TRUST_PICKLES=1` to restore the old behaviour.

Models can also be signed. Set `AC_MODEL_PUBLIC_KEY` to refuse unsigned models (`mlpilot.security.sign_model`).

## Data

- **Encryption at rest.** With `AC_HUB_ENCRYPTION_KEY` set, every artifact and dataset is written with
  AES-256-GCM, so a copied disk, backup or bucket shows nothing. To rotate keys, list the new key first and
  the old ones after it.
- **Personal data (DPDP Act 2023).** Every dataset is scanned when it's stored. The scan looks for:
  - Aadhaar numbers (Verhoeff-checked), PANs, phone numbers, emails, card numbers (Luhn-checked) and IP addresses;
  - columns whose names say they hold personal data.

  What each role sees in previews:
  - **viewers** see those columns masked;
  - **data scientists** see Aadhaar, card, account and health columns masked;
  - **approvers and admins** see everything.

  `PUT /api/datasets/{id}/privacy` records the purpose, lawful basis and retention.
  `GET /api/workspaces/{ws}/privacy` lists what's missing or overdue.
  `POST /api/datasets/{id}/mask` makes a masked version: salted hashes, so joins still work.

## Notebooks

| Setting | Effect |
|---|---|
| `AC_HUB_KERNEL_SANDBOX` | `bwrap` (Linux, operating-system boundary) or `guard` (Python guard) |
| `AC_HUB_KERNEL_ISOLATION=required` | refuse to start kernels without `bwrap` |
| `AC_HUB_KERNEL_NETWORK=0` | no network (its own network namespace under `bwrap`) |
| `AC_HUB_KERNEL_MEMORY_MB`, `_CPU_SECONDS`, `_PROCESSES`, `_FILE_MB` | operating-system limits (Linux, macOS) |
| `AC_HUB_KERNEL_CELL_SECONDS` | a longer-running cell is interrupted, and the kernel restarted if it doesn't stop |

Notebook output never shows the kernel's token. Things that look like secrets (keys, tokens, passwords) are
replaced by `[redacted]`.

## Audit and alerts

- **Tamper evidence.** The audit log is hash-chained (`GET /api/audit/verify`), and a broken chain raises an
  alert.
- **Copies elsewhere.** `AC_HUB_AUDIT_SINK` copies every committed entry to a file opened only for appending,
  to syslog (UDP or TCP), or to an HTTPS endpoint, so deleting rows in the database can't hide anything.
- **Alerts.** `AC_HUB_ALERT_WEBHOOK` receives these events (Slack and Teams format):
  - lockouts and wrong second-factor codes;
  - keys and tokens made for others;
  - role changes and production approvals.

## Errors and logs

- Error responses never include stack traces. An unexpected error returns a reference id, and the full
  error, with secrets redacted, goes to the Hub's log.
- Every log line passes through the same redaction.

## Supply chain

The `security` workflow runs on every push and every week. It covers:
- gitleaks over the whole history;
- `npm audit` and a CycloneDX SBOM for the Console;
- the Hub's dependencies resolved to exact versions with hashes (`requirements/hub.in`) and audited with
  pip-audit;
- CodeQL for Python and TypeScript;
- fuzzing of the upload and prediction parsers, which must answer 4xx and never 500;
- an OWASP ZAP baseline scan of a running Hub.

Dependabot keeps the pins current. Run `pre-commit install` to scan each commit for secrets before it's made.

Penetration testing follows the [test plan](pentest-plan.md).
