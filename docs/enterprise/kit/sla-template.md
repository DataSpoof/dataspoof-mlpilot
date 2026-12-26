# Service level agreement (template)

!!! warning "Template: have it reviewed by a lawyer"
    This is a starting point written by the MLPilot team, not legal advice. Have a qualified lawyer in your
    jurisdiction review and adapt it before you sign or send it. Text in [square brackets] is for you to fill in.

## 1. Support levels by plan
| | Starter | Business | Enterprise |
|---|---|---|---|
| Channels | email | email, phone | email, phone, a shared chat channel, named engineer |
| Hours | Mon–Fri 10:00–18:00 IST | Mon–Sat 09:00–21:00 IST | 24×7 for Severity 1, otherwise Mon–Sat 09:00–21:00 IST |
| Severity 1: production down, no workaround | 8 business hours | 2 hours | 1 hour |
| Severity 2: major feature impaired | 1 business day | 8 business hours | 4 hours |
| Severity 3: minor issue, workaround exists | 3 business days | 2 business days | 1 business day |
| Severity 4: question or request | 5 business days | 3 business days | 2 business days |
| Upgrades assistance | documentation | remote help, [2] a year | planned with the customer, every release |
| Health check | – | yearly | quarterly |

The times above are **first response** times. DataSpoof then works on the issue continuously (Severity 1) or
during support hours, until it is resolved or a workaround is in place.

## 2. Availability (hosted service only)
2.1 Monthly availability target: [99.5]% for Business and [99.9]% for Enterprise. Planned maintenance, announced
[48] hours ahead, doesn't count as downtime.

2.2 Service credits, as a share of that month's fee for the hosted service:

| Availability | Credit |
|---|---|
| below target | [5]% |
| below 99.0% | [10]% |
| below 95.0% | [25]% |

Credits are the sole remedy for missing the availability target.

## 3. On-premises installs
For software on the Customer's infrastructure, availability depends on that infrastructure. The response
times above apply. DataSpoof provides the [HA](../high-availability.md) and [backup](../backup-dr.md) designs.

## 4. Exclusions
- Issues caused by the Customer's infrastructure, changes not made by DataSpoof, or unsupported versions.
- Supported versions: the current feature release, the previous one, and any LTS release in its support period.
