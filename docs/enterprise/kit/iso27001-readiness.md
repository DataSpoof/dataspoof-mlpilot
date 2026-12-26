# ISO/IEC 27001:2022 readiness

Certification is for **an organisation's information security management system (ISMS)**, not for a
product. This note covers two things:

- how MLPilot's controls help a **customer** meet Annex A controls for the systems they run on it;
- what **DataSpoof** needs in order to get certified.

## Annex A controls MLPilot supports (customer side)

| Control | MLPilot |
|---|---|
| 5.15–5.18 Access control, identity, authentication, access rights | SSO, SCIM, roles and custom roles, scoped tokens, deprovisioning |
| 5.28 Collection of evidence; 8.15 Logging | tamper-evident audit log with an external copy |
| 5.34 Privacy and PII protection | personal-data detection, masking, purpose and retention ([DPDP note](dpdp.md)) |
| 8.2 Privileged access; 8.5 Secure authentication | second factor for admin and approval actions |
| 8.7 Protection against malware | safe model loading; sandboxed notebooks |
| 8.9 Configuration management | the production profile refuses unsafe configurations; Helm values in version control |
| 8.13 Information backup | checksummed backups with verified restore |
| 8.16 Monitoring activities | alerts, lockouts, health probes, Prometheus metrics |
| 8.24 Use of cryptography | AES-256-GCM at rest, TLS in transit, Ed25519 for model and licence signatures |
| 8.25–8.29 Secure development and testing | CI with tests, CodeQL, dependency audit, SBOM, signed provenance |
| 8.32 Change management | model promotion with four-eyes approval; schema migrations recorded |

## DataSpoof's path to certification

| Step | Status |
|---|---|
| Scope (product development, support, any hosted service) and the statement of applicability | [to do] |
| Risk assessment and treatment plan | [to do] |
| Policies: information security, access control, acceptable use, supplier security, incident response, business continuity | [to do] |
| Technical controls in development (CI security scans, signed releases, SBOM) | in place |
| Internal audit and management review | [to do] |
| Stage 1 and stage 2 audits by an accredited certification body | [to do] |

A small team should allow 4–9 months, from the risk assessment to certification.
