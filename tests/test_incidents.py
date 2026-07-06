"""Tests for incident report parsing."""

from src.ingestion.incident_loader import parse_incident, load_incidents
from src.config import INCIDENTS_DIR


SAMPLE_INCIDENT = """# Incident: Service Outage (2026-03-15)

**Severity:** P1
**Duration:** 45 minutes
**Impact:** 12% of requests failed
**Root Cause:** Database connection pool exhausted
**Resolution:** Added index and increased pool size
**Action Items:** Add monitoring alerts
"""


def test_parse_incident_title():
    result = parse_incident(SAMPLE_INCIDENT, "test_incident.md")
    assert "Service Outage" in result["metadata"]["name"]


def test_parse_incident_date():
    result = parse_incident(SAMPLE_INCIDENT, "test.md")
    assert result["metadata"]["date"] == "2026-03-15"


def test_parse_incident_severity():
    result = parse_incident(SAMPLE_INCIDENT, "test.md")
    assert result["metadata"]["severity"] == "P1"


def test_parse_incident_root_cause():
    result = parse_incident(SAMPLE_INCIDENT, "test.md")
    assert "connection pool" in result["metadata"]["root_cause"]


def test_parse_incident_fields():
    result = parse_incident(SAMPLE_INCIDENT, "test.md")
    assert result["fields"]["duration"] == "45 minutes"
    assert "12%" in result["fields"]["impact"]
    assert "index" in result["fields"]["resolution"]


def test_load_incidents_from_dir():
    incidents = load_incidents(INCIDENTS_DIR)
    assert len(incidents) == 10
    for inc in incidents:
        assert "text" in inc
        assert "metadata" in inc
        assert inc["metadata"]["type"] == "incident"
