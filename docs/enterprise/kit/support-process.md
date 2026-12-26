# Support process

## How to reach us
- **Email:** support@dataspoof.in. Include the plan, the Hub version (Settings → Platform), the severity, and
  what you expected and what happened.
- **Enterprise:** your shared channel and named engineer. For Severity 1, phone [number].

## Severity
| Severity | Meaning | Example |
|---|---|---|
| 1 | Production down or data at risk, no workaround | the Hub doesn't start; predictions fail for all callers |
| 2 | A major feature impaired | scheduled reports don't run; a connector fails |
| 3 | A minor issue with a workaround | a chart renders wrongly |
| 4 | A question or request | how to set up SCIM with Okta |

## What happens
1. **Acknowledge.** You get a ticket number within the first-response time of your plan ([SLA](sla-template.md)).
2. **Diagnose.**
    - We may ask for logs. Logs are redacted; they hold no data rows or secrets.
    - We may ask for `mlpilot hub migrate --status`, or a screen-share.
    - **We never ask for API tokens, passwords or encryption keys.**
3. **Workaround or fix.** For Severity 1 and 2 we look first for a workaround. The fix ships in a patch release.
4. **Close.**
    - You confirm the fix. For Severity 1 you get a short incident report: cause, fix, and how we prevent it next time.
    - **Escalation:** if a ticket isn't moving, write "ESCALATE" in the subject. It goes to the head of support.
      If it is still stuck after [1 business day], it goes to a founder.

## Access to your data
We work on your servers only through your own remote-session tool, with your staff present, and only for
the ticket. If you send us data to reproduce a problem, send a masked copy (Data Lake → masked copy). We
delete it when the ticket closes. See the [DPA](dpa-template.md).

## Security issues
Report vulnerabilities to support@dataspoof.in with "SECURITY" in the subject. We acknowledge within
[24] hours and ship critical fixes within [7] days. See [Security](../../security.md).
