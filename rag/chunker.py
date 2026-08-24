def split_text(
    text: str,
    chunk_size: int = 800,
    overlap: int = 100
) -> list[str]:
    """Divide o texto em pedaços (chunks) com sobreposição controlada."""
    if not text or not text.strip():
        return []

    chunks = []
    start = 0
    step = max(1, chunk_size - overlap)

    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start += step

    return chunks