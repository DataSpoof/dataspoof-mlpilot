# Production install

Three ways to install, from simplest to most scalable. All of them run the Hub with the **production
profile**, which refuses to start unless the essential controls are on.

## The production profile

`AC_HUB_PROFILE=production` turns on, unless you set them yourself:

- `AC_HUB_REQUIRE_MFA=1`: approvals, production deployments and admin actions need a second factor;
- `AC_HUB_REQUIRE_HTTPS=1`: plain HTTP is refused from every address;
- `AC_HUB_KERNEL_ISOLATION=required`: notebooks run only in an operating-system sandbox.

It then checks these controls and **stops with a message naming what is missing** if any fails:

| Control | Needs |
|---|---|
| database | PostgreSQL (not SQLite) |
| encryption_at_rest | `AC_HUB_ENCRYPTION_KEY` (`mlpilot hub new-key`) |
| https | HTTPS required, behind a TLS proxy or with `--ssl-certfile` |
| second_factor | `AC_HUB_REQUIRE_MFA=1` |
| audit_copy | `AC_HUB_AUDIT_SINK`: a copy of the audit log outside the database |
| model_loading | `AC_TRUST_PICKLES` off: model files can't run code when loaded |

Settings → **Security posture** shows the same checks.

## 1. One-command installer (one server)

On a Linux server with Docker:

```bash
sudo sh deploy/install/install.sh --domain mlpilot.company.local            # LAN, Caddy's own CA
sudo sh deploy/install/install.sh --domain mlpilot.company.in --email it@company.in   # public name, Let's Encrypt
```

It does the following:

1. Writes `/opt/mlpilot/.env` with a new database password and encryption key.
2. Starts the stack: Postgres, the Hub, Caddy for HTTPS, and a nightly backup.
3. Waits for `/readyz`.
4. Creates the first admin. The token goes to `/opt/mlpilot/admin-token.txt`, readable by root only and never printed.

Re-running it upgrades in place and keeps the secrets.

**Back up `/opt/mlpilot/.env` somewhere safe.** Without `HUB_ENCRYPTION_KEY` the stored data can't be read.

After the first sign-in:

1. Set up your second factor (Settings).
2. Install the licence.
3. Add people, or connect your directory ([Identity](identity.md)).

## 2. Offline install (no internet on the server)

On a machine with internet:

```bash
sh deploy/install/make-offline-bundle.sh 2.5.0
```

This makes `mlpilot-offline-2.5.0.tar.gz`. It contains:

- the container images (Hub, Postgres, Caddy);
- the compose stack and the installer;
- a Python wheelhouse;
- a `SHA256SUMS` file.

Copy it to the server, then run:

```bash
tar -xzf mlpilot-offline-2.5.0.tar.gz && cd mlpilot-offline-2.5.0
sudo sh install.sh --offline . --domain mlpilot.company.local
```

The installer checks every checksum before loading anything.

For Python-only installs, use the wheelhouse:

```bash
pip install --no-index --find-links wheels "dataspoof-mlpilot[server]"
```

## 3. Kubernetes (Helm)

```bash
helm install mlpilot deploy/helm/mlpilot-hub \
  --set database.existingSecret=mlpilot-db \
  --set secrets.existingSecret=mlpilot-app \
  --set ingress.enabled=true --set ingress.host=mlpilot.company.in \
  --set autoscaling.enabled=true
```

What the chart sets up:

- Two Hub servers by default, with a pod disruption budget.
- An autoscaler, if you enable it.
- Startup and liveness probes on `/livez`, and a readiness probe on `/readyz`.
- A **pre-upgrade migration Job**, so pods never race to migrate.
- Sticky sessions on the ingress, for notebooks.
- A non-root, read-only container.

The secret `mlpilot-db` holds `DATABASE_URL`. The secret `mlpilot-app` holds:

- `ENCRYPTION_KEY`;
- optionally `LICENSE` and `AUDIT_COPY_URL`.

See [High availability](high-availability.md).

## Sizing (starting points)

| Users | Hub servers | Each server | PostgreSQL | Storage |
|---|---|---|---|---|
| up to 25 | 1 | 4 vCPU, 16 GB | same server | 200 GB SSD |
| 25–100 | 2 | 8 vCPU, 32 GB | separate, 4 vCPU, 16 GB | 1 TB, object storage for artifacts |
| 100+ | 3+, autoscaled | 8–16 vCPU, 32–64 GB | managed or HA Postgres | object storage |

Training and notebooks use the most memory. For big jobs, add [compute workers](../guide/workers.md)
rather than making the Hub larger.
