# Incident: Payment Service Timeout (2026-03-15)

**Severity:** P1
**Duration:** 45 minutes
**Impact:** 12% of checkout requests failed with 504 timeout errors
**Root Cause:** Database connection pool exhausted due to a missing index on `orders.user_id`. A marketing campaign drove 3x normal traffic, causing queries to back up and exhaust all 10 connections.
**Resolution:** Added composite index on `orders(user_id, created_at)`, increased pool size from 10 to 25, and deployed a circuit breaker on the payment service.
**Action Items:** Add connection pool monitoring alert at 80% utilization, review all high-traffic tables for missing indexes, implement query timeout at application layer (30s max).
