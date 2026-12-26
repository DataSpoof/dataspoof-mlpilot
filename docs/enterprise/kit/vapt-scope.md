# VAPT scope (for a CERT-In-empanelled auditor)

A scope document to give an independent auditor. The internal [penetration test plan](../../guide/pentest-plan.md)
lists the tests already automated in the test suite. An independent assessment should go beyond them.

## Target
| | |
|---|---|
| Application | MLPilot Hub [version], installed with the production profile (`deploy/production` or Helm) |
| Environment | a dedicated test install, never production, with synthetic data (Solutions sample data) |
| URLs | `https://[test host]/` (Console), `/api/*`, `/v1/predict/*`, `/odata/*`, `/scim/v2/*` |
| Accounts | one per role: viewer, data_scientist, approver, admin; a custom role; a service account; a SCIM token; a deployment key |
| Out of scope | denial-of-service and load testing beyond rate-limit checks; the customer's network; third-party SaaS |

## Test areas (OWASP ASVS L2, OWASP API Top 10, OWASP LLM Top 10 where AI features are on)
1. **Authentication and sessions**
    - token handling;
    - cookie flags and CSRF;
    - session expiry;
    - lockout bypass, including across servers;
    - TOTP enrolment and use.
2. **Authorisation**
    - cross-workspace access (IDOR) on every object type;
    - role and custom-role escalation;
    - scoped-token and deployment-key confinement;
    - four-eyes bypass.
3. **Input handling**
    - uploads: CSV, Excel and Parquet bombs, formula injection in exports;
    - SQL editor and connector settings (SSRF to internal addresses);
    - OData query options;
    - SCIM filters.
4. **Code execution**
    - notebook sandbox escape;
    - malicious model files (pickle);
    - template or report injection (HTML/PDF export).
5. **Data protection**
    - masking bypass (preview, download, OData, notebooks);
    - encryption at rest (are artifacts readable on disk?);
    - secrets in logs and responses.
6. **Infrastructure**
    - TLS configuration;
    - headers (HSTS, CSP);
    - container hardening (non-root, read-only filesystem);
    - Helm defaults.
7. **Audit**
    - tamper evidence of the audit chain;
    - completeness for the actions above.

## Deliverables
- A report with CVSS v3.1 scores, reproduction steps and fixes.
- A retest of the fixed findings.
- A certificate or letter on the auditor's letterhead, for customers.
