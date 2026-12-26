# Upgrades & long-term support

## How upgrades work

The database schema has numbered migrations, recorded in the `schema_migrations` table.

```bash
mlpilot hub migrate --status     # current version, what's pending
mlpilot hub migrate              # apply (SQLite: a backup is taken first, <db>.pre-v<N>.bak)
```

What happens during an upgrade:

- By default the Hub migrates when it starts (`AC_HUB_AUTO_MIGRATE=1`). With several servers, run
  `mlpilot hub migrate` once and start the servers with `AC_HUB_AUTO_MIGRATE=0`. The Helm chart does this
  with a pre-upgrade Job.
- An older Hub refuses to start on a database that a newer version has upgraded. It never writes to a
  schema it doesn't understand.
- On PostgreSQL, migrations hold an advisory lock, so two upgrades can't run at once.

**Before every upgrade:**

1. Take a backup (`mlpilot hub backup`).
2. Read the release notes.
3. Upgrade a test copy first.

## Release types

| | Cadence | Support |
|---|---|---|
| Feature release (2.x) | about every 2 months | until the next feature release |
| **LTS release** (the first feature release of each year, e.g. 2.6 LTS) | yearly | security and critical fixes for **24 months**; upgrade path to the next LTS tested |
| Patch release (2.x.y) | as needed | security and bug fixes only; no schema changes that can't be rolled back |

Customers with an Enterprise plan can stay on an LTS release for its whole life. Each LTS-to-LTS upgrade
is tested by restoring a copy of a real-sized database. See also [Versioning & support](../policies.md).
