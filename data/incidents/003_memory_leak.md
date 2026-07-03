# Incident: Recommendation Service OOM (2026-04-02)

**Severity:** P1
**Duration:** 30 minutes
**Impact:** Product recommendations unavailable, fallback to static list. ~8% revenue impact estimated.
**Root Cause:** Memory leak in the recommendation engine's caching layer. A dictionary used for in-memory feature caching was never evicted, growing from 200MB to 12GB over 3 days. The garbage collector couldn't reclaim the references because they were held in a global dict.
**Resolution:** Restarted the service (immediate), then deployed a fix using an LRU cache with a 10,000 entry limit and 1-hour TTL. Added memory usage metrics to the service dashboard.
**Action Items:** Add memory usage alerting at 80% of container limit. Review all services for unbounded caches. Implement graceful degradation when recommendation service is unavailable.
**Lessons Learned:** Unbounded in-memory caches are a recurring source of OOM incidents. Always set a max size and TTL on any cache that grows with traffic.
