# Incident: Configuration Drift Between Staging and Production (2026-04-30)

**Severity:** P2
**Duration:** 3 hours
**Impact:** New feature (multi-currency checkout) worked in staging but failed in production for non-USD currencies, affecting 18% of international orders.
**Root Cause:** The feature relied on an environment variable `SUPPORTED_CURRENCIES` that was set to `USD,EUR,GBP,JPY` in staging but was missing in production (defaulting to `USD` only). The configuration was added manually to staging but never documented or added to the deployment manifest.
**Resolution:** Added the environment variable to production, verified all currency conversions working. Audited all environment variables across staging and production for drift.
**Action Items:** All configuration changes must go through the deployment manifest (no manual env var changes). Implement config drift detection that compares staging and production configs on every deploy. Add the config checklist to the PR template.
