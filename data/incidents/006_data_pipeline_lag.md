# Incident: Analytics Data Pipeline 6-Hour Lag (2026-03-28)

**Severity:** P3
**Duration:** 6 hours
**Impact:** Business dashboards showed stale data. No user-facing impact, but delayed fraud detection and daily reporting.
**Root Cause:** Kafka consumer group rebalance caused by a new deployment with different partition assignment strategy. The rebalance took 45 minutes, during which no messages were consumed. Combined with a backlog from a schema change that increased message size by 4x.
**Resolution:** Fixed the partition assignment strategy to use cooperative rebalancing. Temporarily increased consumer instances to drain the backlog. Optimized message serialization to reduce size.
**Action Items:** Test consumer group rebalance behavior in staging before deploying consumer changes. Add consumer lag monitoring with alerting at 15-minute threshold. Document the Kafka deployment checklist.
