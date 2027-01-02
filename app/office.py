"""Office document text extraction for DOCX, DOC, PPTX and PPT files."""

from pathlib import Path

from sharepoint2text import ExtractionOptions, read_bytes

OFFICE_EXTENSIONS = frozenset({".doc", ".docx", ".ppt", ".pptx"})
_PRESENTATION_EXTENSIONS = frozenset({".ppt", ".pptx"})


class OfficeExtractionError(ValueError):
    pass


def _presentation_page(unit, fallback: int) -> int:
    number = getattr(unit, "number", None)
    if isinstance(number, int) and not isinstance(number, bool) and number > 0:
        return number
    return fallback


def extract_office_pages(
    source: str, data: bytes, *, max_file_size: int
) -> list[tuple[int | None, str]]:
    """Extract text from an Office file as ``(page, text)`` pairs.

    Older and newer PowerPoint formats keep one unit per slide, so their slide
    number becomes the page metadata. Word formats do not expose reliable page
    boundaries, so all their text is returned as one untitled unit.
    """
    options = ExtractionOptions(
        max_file_size=max_file_size,
        include_images=False,
        include_attachments=False,
    )
    suffix = Path(source).suffix.lower()
    try:
        documents = list(read_bytes(data, filename=source, options=options))
        if suffix in _PRESENTATION_EXTENSIONS:
            pages: list[tuple[int | None, str]] = []
            for document in documents:
                for index, unit in enumerate(document.units, start=1):
                    text = (getattr(unit, "text", "") or "").strip()
                    if not text:
                        continue
                    pages.append((_presentation_page(unit, index), text))
            return pages

        parts: list[str] = []
        for document in documents:
            for unit in document.units:
                text = (getattr(unit, "text", "") or "").strip()
                if text:
                    parts.append(text)
        combined = "\n\n".join(parts).strip()
        return [(None, combined)] if combined else []
    except Exception as exc:
        raise OfficeExtractionError(
            f"Could not read Office document '{source}': {exc}"
        ) from exc
