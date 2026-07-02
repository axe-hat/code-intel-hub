# Incident: Authentication Service Complete Outage (2026-05-10)

**Severity:** P0
**Duration:** 20 minutes
**Impact:** 100% of login attempts failed. Existing sessions continued to work due to JWT-based auth, but no new users could access the platform.
**Root Cause:** SSL certificate for the auth service's Redis cluster expired. The certificate renewal automation had been silently failing for 2 weeks because the renewal service's log volume was full.
**Resolution:** Manually renewed the SSL certificate and restarted the Redis cluster. Cleared the log volume and fixed the log rotation config on the renewal service.
**Action Items:** Add certificate expiry monitoring (alert 30 days before expiry). Set up log rotation on all infrastructure services. Create a runbook for emergency certificate renewal. Audit all certificates and their renewal mechanisms.
