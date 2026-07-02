# Incident: Third-Party API Rate Limit Exceeded (2026-04-15)

**Severity:** P2
**Duration:** 2 hours
**Impact:** Geocoding service returned errors for 30% of address lookups, affecting shipping cost calculations and delivery estimates.
**Root Cause:** A batch job for address validation was deployed without rate limiting, sending 50 requests/second to the geocoding API (limit: 10/second). The API provider blocked our IP after sustained overuse.
**Resolution:** Contacted the API provider to unblock our IP. Added rate limiting (8 req/s with token bucket) to the geocoding client. Split the batch job to run during off-peak hours.
**Action Items:** All external API integrations must have rate limiting configured. Add rate limit monitoring and alerting. Maintain a registry of all third-party API rate limits. Consider caching geocoding results (addresses rarely change).
