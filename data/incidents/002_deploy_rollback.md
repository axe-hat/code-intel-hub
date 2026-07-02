# Incident: Failed Deployment Rollback (2026-02-28)

**Severity:** P2
**Duration:** 90 minutes
**Impact:** User-facing API returned 500 errors for 15% of requests during rollback window
**Root Cause:** Database migration in v2.4.0 was not backward-compatible. Rolling back the application code left the database in a state incompatible with v2.3.x. The migration added a NOT NULL column without a default value.
**Resolution:** Applied a forward-fix migration to add a default value, then rolled back application code successfully. Implemented a migration compatibility check in CI.
**Action Items:** All migrations must be backward-compatible (add columns as nullable, backfill, then add constraint). Add migration rollback testing to CI pipeline. Require migration review for all PRs touching schema.
