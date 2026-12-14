"""Parse incident report / postmortem markdown files."""

import re
from pathlib import Path
from src.config import INCIDENTS_DIR


def load_incidents(incidents_dir: Path = None) -> list[dict]:
    """Load all incident reports from the incidents directory."""
    if incidents_dir is None:
        incidents_dir = INCIDENTS_DIR

    incidents = []
    if not incidents_dir.exists():
        return incidents

    for file_path in sorted(incidents_dir.glob("*.md")):
        content = file_path.read_text(encoding="utf-8", errors="ignore")
        if not content.strip():
            continue

        parsed = parse_incident(content, file_path.name)
        incidents.append(parsed)

    return incidents


def parse_incident(content: str, filename: str) -> dict:
    """Parse a structured incident report into fields and a chunk."""
    fields = {
        "severity": _extract_field(content, "Severity"),
        "duration": _extract_field(content, "Duration"),
        "impact": _extract_field(content, "Impact"),
        "root_cause": _extract_field(content, "Root Cause"),
        "resolution": _extract_field(content, "Resolution"),
        "action_items": _extract_field(content, "Action Items"),
    }

    title_match = re.match(r"#\s+(?:Incident:\s*)?(.+)", content)
    title = title_match.group(1).strip() if title_match else filename.replace(".md", "")

    date_match = re.search(r"\((\d{4}-\d{2}-\d{2})\)", content)
    date = date_match.group(1) if date_match else ""

    return {
        "text": content.strip(),
        "metadata": {
            "type": "incident",
            "name": title,
            "filename": filename,
            "date": date,
            "severity": fields["severity"],
            "root_cause": fields["root_cause"],
            "chunk_id": f"incident__{filename.replace('.md', '')}",
        },
        "fields": fields,
    }


def _extract_field(content: str, field_name: str) -> str:
    """Extract a **Field:** value from markdown."""
    pattern = rf"\*\*{field_name}:\*\*\s*(.+)"
    match = re.search(pattern, content, re.IGNORECASE)
    return match.group(1).strip() if match else ""
