# Backup & disaster recovery

```bash
mlpilot hub backup --out /backups            # database + artifacts, with a SHA-256 manifest
mlpilot hub restore /backups/backup-20261226-010000 --overwrite
```

Each backup holds the database (a SQLite snapshot, or `pg_dump --format=custom` for PostgreSQL) and the
artifact store, plus a manifest of checksums.

`restore` **verifies every checksum first**. A backup that was changed or damaged restores nothing.

The production compose stack takes a backup every night and keeps the last 14. Change this with
`BACKUP_HOUR` and `BACKUP_KEEP`.

## Targets

| | Single server (compose, nightly backup) | HA (Helm, managed PostgreSQL with point-in-time recovery) |
|---|---|---|
| **RPO** (data you can lose) | up to 24 hours | about 5 minutes (database); artifacts as your object storage's versioning |
| **RTO** (time to be back) | about 1 hour: new server, install, restore | minutes for a server failure (others carry on); about 1 hour for a lost region |

These targets hold only if you:

- **copy backups off the server**, to another disk or to object storage in another location (a backup on the same disk is not a backup);
- **keep `HUB_ENCRYPTION_KEY` separately**, in a password manager or vault;
- **rehearse the restore** every quarter.

## Restore rehearsal (quarterly)

1. Start an empty Hub on a test server with the same encryption key.
2. Run `mlpilot hub restore <latest backup>`.
3. Check:
   - sign-in works;
   - the workspace list is complete;
   - a model loads;
   - a recent dataset previews;
   - `mlpilot hub migrate --status` reports the schema as current.
4. Record the time taken. That is your measured RTO.

The test suite includes a backup-and-restore round trip, including the check that a tampered backup is refused
(`tests/test_enterprise.py`). It runs on SQLite, and on PostgreSQL in CI.
