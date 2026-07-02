# Incident: Intermittent DNS Resolution Failures (2026-01-20)

**Severity:** P2
**Duration:** 4 hours (intermittent)
**Impact:** 5% of inter-service calls failed with DNS resolution errors, causing cascading timeouts across 3 microservices
**Root Cause:** CoreDNS pods in Kubernetes were OOMKilled due to a spike in DNS queries from a misconfigured service that retried failed lookups in a tight loop without backoff.
**Resolution:** Increased CoreDNS memory limits, identified and fixed the retry loop in the notification service (added exponential backoff with jitter), and added DNS query rate limiting.
**Action Items:** Set up DNS query rate monitoring per service. Enforce exponential backoff in all HTTP client libraries. Add CoreDNS to the critical services dashboard with memory and query rate alerts.
