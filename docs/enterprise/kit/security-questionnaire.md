# Security questionnaire: standard answers

Answers to the questions enterprise security teams ask most, for MLPilot installed on the customer's
infrastructure. For a hosted service, add the operational answers for that environment.

| # | Question | Answer |
|---|---|---|
| 1 | Where is our data stored? | On your servers or your cloud account. MLPilot makes no outbound calls with your data. Optional outbound features (LLM summaries, email or WhatsApp delivery, cloud storage) are off until you configure them |
| 2 | Encryption in transit? | HTTPS only (TLS from your proxy or ingress, or the Hub's own certificate). The production profile refuses plain HTTP. HSTS is sent |
| 3 | Encryption at rest? | AES-256-GCM for artifacts and datasets (`AC_HUB_ENCRYPTION_KEY`), with rotatable keys. Database encryption is your PostgreSQL's (TDE or disk encryption) |
| 4 | Authentication? | SSO through OIDC (Azure AD / Entra ID, Okta, Google, Keycloak) or API tokens. Browser sessions use an HttpOnly, Secure, SameSite cookie with CSRF protection and idle and absolute timeouts |
| 5 | MFA? | Required for approvals, production deployments and admin actions (`AC_HUB_REQUIRE_MFA=1`, on in the production profile). It comes from the SSO `amr` claim or the built-in authenticator (TOTP) |
| 6 | Authorisation? | Workspace roles (viewer, data scientist, approver, admin), custom roles with named permissions, scoped tokens (read, write, predict, scim; one workspace), optional OPA policies |
| 7 | Provisioning and deprovisioning? | SCIM 2.0. A user removed in the directory is deactivated at once: sessions end and tokens stop working |
| 8 | Segregation of duties? | Four-eyes approval: the requester can't approve their own production promotion |
| 9 | Audit logging? | Every security-relevant action is recorded in a hash-chained, tamper-evident audit log. It is copied to an external sink (file, syslog, HTTPS/SIEM) as it happens |
| 10 | Brute-force protection? | Rate limits per caller, lockout after repeated failed sign-ins (shared across servers), and alerts |
| 11 | Code execution risks? | Notebooks run in an OS sandbox (required in production) with memory, CPU and process limits, and optionally no network. Model files load through an allowlist, so a malicious pickle can't run code. Models can be signature-verified (Ed25519) |
| 12 | Personal data? | Automatic detection of Aadhaar, PAN, phone, email and card numbers. Masking by role, purpose, lawful basis and retention per dataset. See the [DPDP note](dpdp.md) |
| 13 | Secrets? | Credentials are stored only as references to your vault (HashiCorp Vault, AWS Secrets Manager, env, file). Plain secrets in connector settings are refused |
| 14 | Vulnerability management? | Dependencies are scanned in CI (pip-audit, CodeQL, secret scanning). Releases ship an SBOM (CycloneDX) and signed build provenance. Critical fixes are released within [7] days |
| 15 | Penetration testing? | An internal test plan is public ([pentest plan](../../guide/pentest-plan.md)). An independent CERT-In-empanelled VAPT is [scheduled for ... / report available under NDA]. See the [VAPT scope](vapt-scope.md) |
| 16 | Certifications? | [ISO/IEC 27001: in preparation, see the [readiness note](iso27001-readiness.md)]. SOC 2: [not yet] |
| 17 | Backup and DR? | Checksummed backups with a verified restore; RTO and RPO stated in the [backup guide](../backup-dr.md) |
| 18 | High availability? | Several Hub servers behind a load balancer, with health probes and one scheduler elected through the database ([HA guide](../high-availability.md)) |
| 19 | Incident response? | Customer-side alerts and webhooks. DataSpoof security contact: support@dataspoof.in. Breach notice to customers within [24] hours of confirmation |
| 20 | Source code access? | Open source (MIT) for the core. [Escrow available for Enterprise plans](escrow.md) |
