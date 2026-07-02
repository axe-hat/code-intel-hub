# Incident: Database Primary Disk Full (2026-02-14)

**Severity:** P1
**Duration:** 35 minutes
**Impact:** All write operations failed. Read replicas continued to serve read traffic, but no new orders, registrations, or updates could be processed.
**Root Cause:** A debug logging statement added in a recent PR was logging full request/response bodies for every API call to the database audit log. This generated 200GB of logs in 3 days, filling the 500GB disk.
**Resolution:** Truncated the audit log table (after backing up to S3), removed the debug logging statement, and increased disk monitoring threshold to alert at 70% (was 90%).
**Action Items:** Code review checklist must include "no debug logging in production" check. Add disk usage prediction alerting (alert if disk will be full within 48 hours at current growth rate). Implement log level configuration without redeployment.
