from io import BytesIO
from pathlib import Path
from pypdf import PdfReader


def load_pdf(file_input: str | Path | BytesIO) -> str:
    """Extrai todo o texto legível de um arquivo PDF."""
    reader = PdfReader(file_input)
    pages = []

    for page in reader.pages:
        text = page.extract_text()
        if text:
            pages.append(text.strip())

    return "\n\n".join(pages)


def load_document(file_input, filename: str = "") -> str:
    """Carrega o texto de um documento suportado (PDF ou TXT)."""
    name = filename or getattr(file_input, "name", str(file_input))

    if name.lower().endswith(".pdf"):
        return load_pdf(file_input)
    elif name.lower().endswith(".txt"):
        if hasattr(file_input, "read"):
            content = file_input.read()
            return content.decode("utf-8") if isinstance(content, bytes) else str(content)
        with open(file_input, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    else:
        # Fallback genérico para PDF
        return load_pdf(file_input)
