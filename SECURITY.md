# Security policy

## Supported versions

| Version | Security fixes |
|---|---|
| 2.x (latest minor) | ✅ |
| 1.14.x | ✅ until 2027-05-08 (six months after 2.0) |
| < 1.14 | ❌ |

## Reporting a vulnerability

Please **don't open a public issue**. Report it privately in either of two ways:
- through GitHub's
  [private vulnerability reporting](https://github.com/DataSpoof/dataspoof-mlpilot/security/advisories/new);
- by email to **dataspoof007@gmail.com**, with "SECURITY" in the subject.

Include the affected version, how to reproduce the problem, and its impact. You'll get:
- an acknowledgement within 3 working days;
- an assessment within 10;
- a fix and advisory, with credit if you want it, for confirmed issues. Critical issues are
  usually fixed within 30 days.

## How releases are protected

- **Signed releases:** wheels are published with PyPI Trusted Publishing (OIDC; no long-lived
  tokens) and carry signed build-provenance attestations. To check one, run
  `gh attestation verify <file> --repo DataSpoof/dataspoof-mlpilot`.
- **Software bill of materials:** every GitHub release includes a CycloneDX SBOM.
- **Dependency audits:** every build checks Python dependencies with `pip-audit` and Rust
  dependencies with `cargo audit`. A weekly `security` workflow runs:
  - gitleaks over the whole history;
  - `npm audit` on the Console;
  - pip-audit on a hash-pinned lock of the Hub's dependencies;
  - CodeQL;
  - parser fuzzing;
  - an OWASP ZAP baseline scan.

## Security properties of the library

- **No unsafe pipeline files:** saved pipelines, data contracts, monitors and registry metadata
  are plain JSON, never pickle.
- **Model files can't run code:** trained models (joblib) are verified against a SHA-256
  checksum, then unpickled through an allowlist of model classes. A file that would call
  `os.system`, `eval` or a file reader is refused before anything runs. Signed models
  (`AC_MODEL_PUBLIC_KEY`) can be required too.
- **Hub:** TLS enforcement, rate limits and lockout, scoped and expiring tokens,
  deployment-only keys, HttpOnly session cookies with CSRF checks, a second factor for
  approvals, encryption at rest, personal-data masking, notebook sandboxing, and an audit
  log streamed off the server. See the
  [Hub security guide](https://github.com/DataSpoof/dataspoof-mlpilot/blob/main/docs/guide/hub-security.md).
- **SQL:** values are always bound as parameters, and identifiers are quoted.
- **Credentials:** passwords and tokens are redacted from reprs, logs and reports.
- **REST API:**
  - optional `X-API-Key` authentication, checked in constant time;
  - request-size limits;
  - internal errors never return details to the caller.
- **API connector:** it never follows a next-page link to a different host, so tokens can't
  leak there.
- **Docker:** generated images run as a non-root user.
- **Privacy:** drift monitors store binned statistics, not rows. LLM features send only
  aggregated findings, never raw data.
