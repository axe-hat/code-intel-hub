"""Section-aware markdown and text document chunking."""

import re


def chunk_markdown(content: str, source: str, repo: str = "") -> list[dict]:
    """Split markdown content by headers into semantic sections."""
    sections = re.split(r"\n(?=#{1,3}\s)", content)
    chunks = []

    for i, section in enumerate(sections):
        text = section.strip()
        if not text or len(text) < 20:
            continue

        header_match = re.match(r"^(#{1,3})\s+(.+)", text)
        header = header_match.group(2).strip() if header_match else "Introduction"
        level = len(header_match.group(1)) if header_match else 0

        chunks.append({
            "text": text,
            "metadata": {
                "repo": repo,
                "source": source,
                "type": "doc_section",
                "name": header,
                "header_level": level,
                "section_index": i,
                "chunk_id": f"{repo}__{source.replace('/', '_')}__sec_{i}",
            }
        })

    # If no headers found, chunk by paragraphs
    if not chunks:
        return _chunk_by_paragraphs(content, source, repo)

    return chunks


def chunk_text_file(content: str, source: str, repo: str = "") -> list[dict]:
    """Chunk a plain text file by paragraphs."""
    return _chunk_by_paragraphs(content, source, repo)


def _chunk_by_paragraphs(content: str, source: str, repo: str, max_chars: int = 1500) -> list[dict]:
    """Split text into paragraph-based chunks."""
    paragraphs = re.split(r"\n\s*\n", content)
    chunks = []
    current_chunk = []
    current_len = 0

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue

        if current_len + len(para) > max_chars and current_chunk:
            chunks.append({
                "text": "\n\n".join(current_chunk),
                "metadata": {
                    "repo": repo,
                    "source": source,
                    "type": "doc_section",
                    "name": f"section_{len(chunks)}",
                    "chunk_id": f"{repo}__{source.replace('/', '_')}__para_{len(chunks)}",
                }
            })
            current_chunk = []
            current_len = 0

        current_chunk.append(para)
        current_len += len(para)

    if current_chunk:
        chunks.append({
            "text": "\n\n".join(current_chunk),
            "metadata": {
                "repo": repo,
                "source": source,
                "type": "doc_section",
                "name": f"section_{len(chunks)}",
                "chunk_id": f"{repo}__{source.replace('/', '_')}__para_{len(chunks)}",
            }
        })

    return chunks
