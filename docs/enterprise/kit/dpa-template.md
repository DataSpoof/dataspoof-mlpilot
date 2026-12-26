# Data processing agreement (template)

!!! warning "Template: have it reviewed by a lawyer"
    This is a starting point written by the MLPilot team, not legal advice. Have a qualified lawyer in your
    jurisdiction review and adapt it before you sign or send it. Text in [square brackets] is for you to fill in.

Between **[Customer legal name]** ("Data Fiduciary") and **DataSpoof [legal entity]** ("Data Processor"), as a
schedule to the [Master Services Agreement dated ...].

## 1. Scope and roles
1.1 The Data Processor processes personal data only to provide the services in Annex A: support, hosting or
implementation of MLPilot. It does so only on the Data Fiduciary's documented instructions.

1.2 For on-premises installs, the Data Processor has no access to personal data unless the Data Fiduciary
grants it for a support request. This agreement applies to that access.

## 2. Obligations of the Data Processor
2.1 Process personal data only for the purposes in Annex A and in line with the Digital Personal Data
Protection Act, 2023 and its Rules.

2.2 Make sure everyone who processes the data is bound by confidentiality, and gets access on a need-to-know basis.

2.3 Maintain the security measures in Annex B: reasonable security safeguards to prevent personal data breaches.

2.4 Inform the Data Fiduciary of any personal data breach **without delay and within [24] hours** of becoming
aware of it. Give the information the Data Fiduciary needs to notify the Data Protection Board and the
affected Data Principals.

2.5 Help the Data Fiduciary respond to Data Principals' requests: access, correction, erasure and grievance.

2.6 Not engage another processor without the Data Fiduciary's prior written consent. Bind any such
processor to the same obligations. Current sub-processors are listed in Annex C.

2.7 Not transfer personal data outside India except as the Data Fiduciary allows and the law permits.

2.8 At the end of the services, or on request, delete or return all personal data and confirm this in
writing within [30] days, unless the law requires retention.

2.9 Make available the information needed to show compliance, and allow audits on [30] days' notice,
[once a year].

## 3. Data Fiduciary obligations
The Data Fiduciary:
- has a lawful basis for the processing;
- gives the required notices;
- instructs the Data Processor only lawfully.

## 4. Liability
As set out in the Master Services Agreement, [subject to the cap in clause ...].

## Annex A: processing details
| | |
|---|---|
| Services | [support / hosting / implementation] |
| Categories of Data Principals | [customers, employees, patients ...] |
| Categories of personal data | [contact details, financial data ...] |
| Duration | [term of the agreement] |
| Location | [India: city / data centre] |

## Annex B: security measures
- Support access: through the customer's own remote-session tool, recorded, with named engineers. There is
  no standing remote access.
- DataSpoof laptops: full-disk encryption, endpoint protection, screen lock, second factor on all accounts.
- Hosted services:
    - encryption in transit (TLS 1.2+) and at rest (AES-256);
    - second factor and least privilege for administrators;
    - logging with 180-day retention;
    - backups encrypted and tested;
    - vulnerability patching within [30] days ([7] for critical).

## Annex C: sub-processors
| Name | Service | Location |
|---|---|---|
| [none for on-premises support] | | |
