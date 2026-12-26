# Licensing & usage

A licence is a signed text block from DataSpoof that names:

- the customer and the plan;
- the number of **named users** and **live models**;
- any features, the support level, and the expiry date.

The Hub checks the Ed25519 signature offline: no call home, and it works without internet. Any change to
the text breaks the signature.

## Installing a licence

Use any one of these:

- In the Console: Settings → **Licence & usage** → Install a licence. Paste the text. This needs the second factor.
- `AC_HUB_LICENSE`: the text, a file path, or a secret reference (`vault://...`).
- The `LICENSE` key of the Helm chart's secret.

Without a licence the Hub runs as the **Community edition** with no limits.

## What is counted

| Metric | Counts |
|---|---|
| Named users | active people (signed in or invited); not service accounts or deactivated users |
| Live models | distinct models with a deployment that is active, canary or shadow |
| Predictions | requests served this month (reported, not limited) |

Usage is recorded every day. Settings → Licence & usage shows it against the limits, and offers a
**monthly usage report** as CSV. The report has a SHA-256 checksum, so it can be shared for a true-up.
`GET /api/admin/usage-report?month=2026-12&format=json|csv` returns the same report.

## Over the limit, and expiry

- **Soft by default.** Going over a limit shows a warning in Settings and records `license.limit_exceeded`
  in the audit log (once a day). Nothing is blocked.
- **Hard limits:** with `AC_HUB_LICENSE_ENFORCE=1`, adding a user or a live model beyond the limit is
  refused, with a message to contact support.
- **Expiry:**
  1. For 30 days after the expiry date, the licence is in its grace period and keeps working.
  2. After the grace period, the limits and the support level lapse.

  The Hub keeps running in all cases. Your data and models are never locked.

## For DataSpoof: issuing licences

```bash
mlpilot license keygen --out ~/.mlpilot/license-signing-key.pem      # once; keep the private key offline
mlpilot license issue --key ~/.mlpilot/license-signing-key.pem --customer "ABC Finance Pvt Ltd" \
    --plan business --users 50 --models 20 --days 365 --support business --out abc.lic
mlpilot license show abc.lic
```

The public key is built into the Hub (`mlpilot.hub.licensing.PUBLIC_KEYS`). **Never commit or email the
private key.** Keep it in a password manager or hardware token, with an offline backup.
