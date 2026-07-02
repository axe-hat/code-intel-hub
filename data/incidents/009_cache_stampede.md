# Incident: Cache Stampede on Product Catalog (2026-05-22)

**Severity:** P2
**Duration:** 15 minutes
**Impact:** Product listing pages loaded in 8-12 seconds (normal: 200ms). 40% of users abandoned their sessions.
**Root Cause:** The product catalog cache (Redis) TTL was set to exactly 1 hour for all keys. When the cache expired, all product listing queries hit the database simultaneously (thundering herd). The database CPU spiked to 100%, causing cascading slowness.
**Resolution:** Implemented cache jitter (TTL = 1 hour +/- random 0-10 minutes) to spread expiration across time. Added a cache warming background job that refreshes popular products before TTL expiry.
**Action Items:** Audit all cache TTL configurations and add jitter. Implement cache warming for high-traffic keys. Add database CPU alerting at 80%. Consider using a read-through cache pattern instead of manual cache management.
