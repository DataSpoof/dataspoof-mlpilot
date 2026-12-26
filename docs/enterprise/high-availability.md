# High availability

Run two or more Hub servers against one PostgreSQL database behind a load balancer. Set
`AC_HUB_REPLICAS` to the number of servers; the Helm chart does this for you.

## What the Hub does when there are several servers

- **One scheduler.** Scheduled reports, retraining and jobs run on the server that holds the `scheduler`
  lease. The lease is a row in the database, renewed every tick. If that server stops, another one takes
  over within `AC_HUB_LEASE_SECONDS` (default 60).
- **Shared sign-in lockout.** Failed sign-ins are counted in the database, so an address locked out on one
  server is locked out on all of them. Each server re-reads lockouts at most every 2 seconds.
- **Rate limits split between servers.** Each server enforces its share of the limit (limit ÷ replicas), so
  the total stays what you configured.
- **Migrations run once.** On PostgreSQL, table creation and upgrades take an advisory lock. Servers that
  start together on a new database don't race: one does the work and the others wait. With the Helm chart,
  migrations run in a Job before the new pods start (`AC_HUB_AUTO_MIGRATE=0` on the pods).

## Load balancer settings

| Setting | Value |
|---|---|
| Health check | `GET /readyz`: 200 when the database answers, the schema is current and the artifact store is writable; 503 otherwise |
| Liveness | `GET /livez`: the process answers. Don't restart servers because the database is down |
| Sticky sessions | On (cookie). A notebook kernel lives on the server that started it |
| Timeouts | 15 minutes for uploads and long requests |
| Forwarded headers | Send `X-Forwarded-For` and `X-Forwarded-Proto`; set `AC_HUB_FORWARDED_ALLOW_IPS` to the balancer's address |

Artifacts must be shared storage: object storage (`s3://`, `gs://`, `az://`) or one network filesystem
mounted on every server.

## The database

PostgreSQL is the single point of failure. Use one of:

- a managed service with a standby (Amazon RDS Multi-AZ, Azure Database for PostgreSQL, Cloud SQL HA);
- Patroni or CloudNativePG on Kubernetes.

Point `AC_HUB_DATABASE_URL` at the service address that fails over.
