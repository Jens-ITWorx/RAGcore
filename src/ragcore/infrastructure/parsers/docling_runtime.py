"""The real, packaged Docling backend behind the pinned ``DoclingParser``.

``DoclingParser`` (M2-08) has always been an adapter around a ``DoclingBackend``
protocol nobody implemented — rich-document parsing existed only as a tested
primitive. This module supplies the missing runtime: the installed ``docling``
package, imported lazily (it is heavy), executed in a worker thread (its
conversion API is synchronous and CPU-bound), and mapped deterministically to
``CanonicalBlock``s with page-number source locations.

``docling_backend()`` returns ``None`` when the package is unavailable so
callers (the ingest handler and the upload policy) can agree on whether rich
media types are genuinely supported instead of accepting what they cannot
parse.
"""

from __future__ import annotations

import asyncio
import importlib.metadata
import importlib.util
import os
from functools import lru_cache
from io import BytesIO

from ragcore.infrastructure.parsers.docling import DoclingConversion
from ragcore.ingestion.parsing import CanonicalBlock, CanonicalBlockKind, ParserFailureError

_MAX_BLOCKS = 20_000

_KIND_BY_LABEL = {
    "title": CanonicalBlockKind.HEADING,
    "section_header": CanonicalBlockKind.HEADING,
    "paragraph": CanonicalBlockKind.PARAGRAPH,
    "text": CanonicalBlockKind.PARAGRAPH,
    "list_item": CanonicalBlockKind.LIST,
    "code": CanonicalBlockKind.CODE,
    "formula": CanonicalBlockKind.FORMULA,
    "caption": CanonicalBlockKind.CAPTION,
    "table": CanonicalBlockKind.TABLE,
}
_IGNORED_LABELS = frozenset({"page_header", "page_footer", "picture", "chart"})


class PackagedDoclingBackend:
    """Convert rich documents with the installed ``docling`` package."""

    def __init__(self) -> None:
        self.version = importlib.metadata.version("docling")

    async def convert(self, content: bytes, *, enable_ocr: bool) -> DoclingConversion:
        return await asyncio.to_thread(self._convert_sync, content, enable_ocr)

    def _convert_sync(self, content: bytes, enable_ocr: bool) -> DoclingConversion:
        from docling.datamodel.base_models import ConversionStatus, DocumentStream, InputFormat
        from docling.datamodel.pipeline_options import PdfPipelineOptions
        from docling.document_converter import DocumentConverter, PdfFormatOption

        pdf_options = PdfPipelineOptions()
        pdf_options.do_ocr = enable_ocr
        # In the read-only production container the models are baked into the
        # image; DOCLING_ARTIFACTS_PATH points at them so no runtime download
        # is ever attempted.
        artifacts_path = os.environ.get("DOCLING_ARTIFACTS_PATH")
        if artifacts_path:
            pdf_options.artifacts_path = artifacts_path
        converter = DocumentConverter(
            format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pdf_options)}
        )
        result = converter.convert(
            DocumentStream(name="document", stream=BytesIO(content)),
            raises_on_error=False,
        )
        if result.status not in (ConversionStatus.SUCCESS, ConversionStatus.PARTIAL_SUCCESS):
            raise ParserFailureError("Docling could not convert the document")
        warnings: tuple[str, ...] = (
            ("docling reported a partial conversion",)
            if result.status is ConversionStatus.PARTIAL_SUCCESS
            else ()
        )
        return DoclingConversion(
            blocks=self._blocks(result.document), warnings=warnings
        )

    def _blocks(self, document: object) -> tuple[CanonicalBlock, ...]:
        blocks: list[CanonicalBlock] = []
        for item, _level in document.iterate_items():  # type: ignore[attr-defined]
            label = str(getattr(item, "label", ""))
            if label in _IGNORED_LABELS:
                continue
            kind = _KIND_BY_LABEL.get(label)
            if kind is None:
                continue
            content = self._item_text(item, kind, document)
            if not content.strip():
                continue
            blocks.append(
                CanonicalBlock(
                    kind=kind,
                    structure_path=f"/blocks/{len(blocks):04d}",
                    content=content,
                    source_location=self._location(item),
                    metadata=(
                        {"level": str(getattr(item, "level", 1))}
                        if kind is CanonicalBlockKind.HEADING
                        else {}
                    ),
                )
            )
            if len(blocks) > _MAX_BLOCKS:
                raise ParserFailureError("document produced too many blocks")
        return tuple(blocks)

    @staticmethod
    def _item_text(item: object, kind: CanonicalBlockKind, document: object) -> str:
        if kind is CanonicalBlockKind.TABLE:
            try:
                return str(item.export_to_markdown(doc=document))  # type: ignore[attr-defined]
            except Exception:
                return str(getattr(item, "text", "") or "")
        return str(getattr(item, "text", "") or "")

    @staticmethod
    def _location(item: object) -> dict[str, int | str]:
        pages = sorted(
            {
                int(prov.page_no)
                for prov in getattr(item, "prov", ())
                if getattr(prov, "page_no", None) is not None
            }
        )
        if not pages:
            return {}
        return {"page_start": pages[0], "page_end": pages[-1]}


@lru_cache(maxsize=1)
def docling_available() -> bool:
    """True when the docling package can actually be imported here."""

    return importlib.util.find_spec("docling") is not None


def docling_backend() -> PackagedDoclingBackend | None:
    """A ready backend, or ``None`` when this runtime has no docling install."""

    if not docling_available():
        return None
    return PackagedDoclingBackend()


__all__ = ["PackagedDoclingBackend", "docling_available", "docling_backend"]
