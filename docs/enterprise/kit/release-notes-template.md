# Release notes: MLPilot [version] ([date])

**Type:** [feature / patch / LTS] · **Supported until:** [date] · **Upgrade from:** [versions]

## Highlights
- [One line per change users will notice: what they can now do, in their words.]

## Before you upgrade
- **Schema changes:** [none / migration vN: what it does]. `mlpilot hub migrate --status` shows what will run.
- **Settings:**
    - [new settings, changed defaults];
    - [anything that now needs action, e.g. "AC_X is required in the production profile"].
- **Breaking changes:** [none / what changed and what to do].
- Take a backup (`mlpilot hub backup`) and upgrade a test copy first.

## Security
- [Fixed vulnerabilities, with CVE and severity where they have one. Credit the reporter if they agree.]

## Fixes
- [Bug: what users saw, and what happens now.]

## Upgrade steps
1. `mlpilot hub backup --out /backups`
2. Compose: set `HUB_IMAGE` to `[version]` in `.env`, then `docker compose up -d`. Helm:
   `helm upgrade mlpilot deploy/helm/mlpilot-hub --set image.tag=[version]` (migrations run in a Job first).
3. Check `/readyz` and Settings → Security posture.

## Checksums and provenance
Wheels and images are signed with build provenance (`gh attestation verify`). The SBOM is attached to the release.
