# Digital Personal Data Protection Act, 2023: how MLPilot helps

A note for a customer's data protection officer, legal team or auditors. It explains who is responsible for
what under India's DPDP Act, 2023 and the DPDP Rules, 2025, and which MLPilot features support each obligation.
Check the current commencement dates of the Rules' provisions with your counsel.

## Roles

- **MLPilot runs on your servers.** You are the **Data Fiduciary** for the personal data you load into it.
  MLPilot is software you operate.
- **DataSpoof** sees your data only if you give access for support, for example a screen-share or a
  diagnostic bundle you send. When it does, it acts as a **Data Processor** under a
  [data processing agreement](dpa-template.md) and only on your instructions.
- If DataSpoof hosts MLPilot for you, it is your Data Processor for that service, under the same agreement.

## Obligations and the features that support them

| DPDP obligation | MLPilot support |
|---|---|
| Lawful purpose, notice and consent (s. 4–6) | Each dataset records its **purpose** and **lawful basis** (consent, legitimate use ...). The privacy report lists datasets with personal data but no recorded purpose |
| Purpose limitation and data minimisation | Personal-data columns are detected (Aadhaar, PAN, phone, email, card numbers) and **masked by role** in previews, downloads, the Power BI feed and notebooks. One call makes a masked copy for modelling. Models are warned off ID columns |
| Accuracy (s. 8(3)) | Data cleaning (typos, duplicates, invalid values) with a before-and-after report |
| Security safeguards (s. 8(5)) | Encryption at rest (AES-256-GCM), HTTPS only, second factor, role-based access with custom roles, scoped tokens, sandboxed notebooks, safe model loading, a tamper-evident audit log with an external copy |
| Breach intimation (s. 8(6)) | Alerts and the audit log show who accessed what and when, to help you prepare the notice to the Data Protection Board and to affected Data Principals. Notifying them is your responsibility |
| Erasure when the purpose is served, and retention (s. 8(7)) | Retention periods per dataset. The privacy report lists overdue datasets. Old versions can be deleted (`data.delete`); transforms create new versions without the erased records |
| Data Principal rights (s. 11–14): access, correction, erasure, grievance | Find which datasets hold a person's data (personal-data scan, search). Correct or erase through Data Studio transforms. Grievance handling stays in your own process |
| Children's data (s. 9) | Not detected automatically. Record it in the dataset's purpose and restrict the dataset with roles |
| Significant Data Fiduciaries (s. 10): DPIA, audit | The model-risk dossier and the audit log support impact assessments and audits |
| Cross-border transfer (s. 16) | Data stays on the servers you choose. MLPilot makes no outbound calls with your data. Optional features that call out are off by default: AI summaries through an LLM provider, email or WhatsApp delivery, and cloud storage |

## CERT-In Directions (April 2022)

They apply to service providers, intermediaries, data centres and body corporates in India:

- **Keep logs for 180 days in India.** Point `AC_HUB_AUDIT_SINK` at storage in India and retain it for at least 180 days.
- **Report cyber incidents to CERT-In within 6 hours.** Hub alerts (lockouts, policy violations, failed integrity checks) can feed your SOC via the alert webhook.
- **Sync clocks** with NTP servers of NIC or NPL, or servers traceable to them, on the Hub hosts.
