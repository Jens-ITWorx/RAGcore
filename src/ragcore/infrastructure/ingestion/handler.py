"""The ``ingest_upload`` job handler: turn an accepted upload into a
searchable, published document.

This is the canonical indexing pipeline for normal ingestion:

    blob -> content security gate -> parser (text/code/Docling)
         -> structure-aware chunker -> dense embedding -> sparse lexical
         encoding -> Qdrant upsert -> publish

Every point it writes is built by the one canonical ``IndexableChunk`` ->
``build_hybrid_point`` mapping (``infrastructure/indexes/points.py``), the
same construction the authoritative rebuild source uses -- so hybrid
retrieval and provenance are identical for incrementally ingested and
rebuilt content.

Source identity: every document carries its canonical ``source_id`` (the
caller's source UUID, or the space's built-in Uploads source when none was
given) and that exact UUID is what every Qdrant point stores, what
``source_ids`` filters match and what citations refer to. The registry is
told about the source on first use, so a source exists as a record before
any of its documents do.

Index/alias lifecycle: a normal ingest never flips an existing active alias.
It targets the collection the active alias already points at; only on a
genuinely fresh deployment (no alias at all yet) does it bootstrap the
collection and alias once. When the alias points at a different collection
than the active embedding profile implies (a profile migration is underway
or this job raced one), the job retries later instead of writing into -- or
activating -- the wrong collection.

Publication ordering: the version is published in PostgreSQL only *after*
the Qdrant upsert succeeded, so a "published" document is by construction a
searchable one. A crash between upsert and publish is healed by the retry
(the upsert is idempotent, ``publish_validated`` is the idempotent stop).

Terminal failures: when an attempt fails for good (a terminal error, or the
last allowed attempt of a retryable one) the document/version is left in a
real FAILED state carrying a content-free failure code, its retryability and
the job id -- never in a permanent "processing" limbo. Non-final retryable
failures persist nothing, because the next attempt will try again.

Idempotency note: document/version IDs are derived deterministically from
the job's own ID (stable across retries of the *same* job). ``create_document``
and ``create_version`` are skipped when a version with that ID already exists
(a prior attempt that got past those calls but failed later) rather than
re-invoked, since neither is itself idempotent. Parsing/chunking/embedding is
still redone on every attempt before that check -- wasted work but not a
correctness bug.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from uuid import NAMESPACE_URL, UUID, uuid5

import httpx

from ragcore.application.documents import (
    ArtifactRecord,
    ChunkRecord,
    DocumentFailureCode,
    DocumentPublicationService,
    DocumentRecord,
    DocumentVersionRecord,
    DocumentVersionState,
)
from ragcore.application.documents.ports import DocumentRepository
from ragcore.application.jobs import JobContext, JobError, RetryableJobError, TerminalJobError
from ragcore.application.limits import ConcurrencyBudget
from ragcore.application.models.selection import (
    ActiveEmbeddingSelectionProvider,
    EmbeddingSelectionError,
    ResolvedEmbeddingSelection,
)
from ragcore.application.security import ContentSecurityRequest
from ragcore.application.security.ports import ContentSecurityGate, SecurityAuditPort
from ragcore.application.sources import (
    SourceOwnershipConflict,
    SourceRegistry,
    implicit_source_record,
    settled_sync_state,
)
from ragcore.config import Settings
from ragcore.domain.audit import AuditEventType
from ragcore.domain.sources import SourceFingerprint, upload_source_id
from ragcore.infrastructure.blob.filesystem import FilesystemBlobStorage
from ragcore.infrastructure.indexes.points import (
    CONTENT_TYPE_KEY,
    LANGUAGE_KEY,
    TRUST_LEVEL_KEY,
    IndexableChunk,
    build_hybrid_point,
)
from ragcore.infrastructure.models.embedding_factory import (
    EmbeddingAdapterFactory,
    adapter_for_selection,
    create_embedding_adapter_factory,
)
from ragcore.infrastructure.models.persistence import JsonEmbeddingProfileStore
from ragcore.infrastructure.parsers.docling import DoclingParser
from ragcore.infrastructure.parsers.docling_runtime import docling_backend
from ragcore.infrastructure.parsers.publisher import FilesystemArtifactPublisher
from ragcore.infrastructure.parsers.text import CodeParser, TextParser
from ragcore.infrastructure.qdrant.models import CollectionKind, CollectionProfile
from ragcore.infrastructure.qdrant.rebuild import QdrantRebuildStore
from ragcore.infrastructure.security import ContentSecurityGateService
from ragcore.infrastructure.security.content import production_content_security_policy
from ragcore.ingestion.chunking.models import ChunkProfile
from ragcore.ingestion.chunking.service import StructureAwareChunker
from ragcore.ingestion.language import resolve_document_language
from ragcore.ingestion.parsing.models import (
    CanonicalArtifact,
    ParseRequest,
    ParserError,
    ParserTimeoutError,
    UnsupportedParserError,
)
from ragcore.ingestion.parsing.ports import Parser
from ragcore.ingestion.parsing.router import ParserRouter
from ragcore.ingestion.parsing.service import ParsingService
from ragcore.retrieval.sparse import SparseEncoder

logger = logging.getLogger(__name__)

_TRUST_LEVEL_UPLOADED = "user_uploaded"
TRUST_LEVELS = frozenset(
    {"trusted_internal", "trusted_external", "unverified", "user_uploaded", "internet"}
)
_TABLE_MEDIA_TYPES = frozenset(
    {
        "text/csv",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    }
)
_LANGUAGE_SAMPLE_BLOCKS = 40
# Ingestion runs on the background worker, never a request thread; a rich
# document (Docling layout/table models on CPU) legitimately needs minutes,
# so the parse bound only has to rule out an indefinite hang.
_PARSE_TIMEOUT_SECONDS = 300.0
_UNPARSED_PARSER_VERSION = "none"
_UNPARSED_CHUNK_PROFILE = "none"
FAILURE_CODE_KEY = "failure_code"


def build_parser_router() -> ParserRouter:
    """The one production parser set: text, code, and Docling when installed."""

    parsers: list[Parser] = [TextParser(), CodeParser()]
    backend = docling_backend()
    if backend is not None:
        parsers.append(DoclingParser(backend))
    return ParserRouter(parsers)


def _chunk_profile(artifact: CanonicalArtifact, media_type: str) -> ChunkProfile:
    if artifact.extraction_report.normalizer_profile == "code-v1":
        return ChunkProfile.CODE
    if media_type in _TABLE_MEDIA_TYPES:
        return ChunkProfile.TABLE
    return ChunkProfile.PROSE


def _pdf_has_text_layer(content: bytes) -> bool:
    """Cheap heuristic: a born-digital PDF embeds fonts; a bare scan does not."""

    return b"/Font" in content


def _terminal(message: str, code: DocumentFailureCode) -> TerminalJobError:
    return TerminalJobError(message, details={FAILURE_CODE_KEY: code.value})


def _retryable(
    message: str, code: DocumentFailureCode, *, retry_after_seconds: float
) -> RetryableJobError:
    return RetryableJobError(
        message, retry_after_seconds=retry_after_seconds, details={FAILURE_CODE_KEY: code.value}
    )


@dataclass(slots=True)
class _IngestContext:
    """Identity resolved from the job payload, before any work is done."""

    blob_digest: str
    media_type: str
    original_name: str
    space_id: UUID
    workspace_id: UUID
    source_id: UUID
    source_key: str
    external_id: str
    explicit_locale: str | None
    trust_level: str
    source_revision: str | None
    document_id: UUID
    document_version_id: UUID
    version_created: bool = False


class IngestUploadHandler:
    """Security-check, parse, chunk, embed (dense + sparse), index and publish
    one accepted upload."""

    def __init__(
        self,
        *,
        document_repository: DocumentRepository,
        blob_storage: FilesystemBlobStorage,
        artifact_publisher: FilesystemArtifactPublisher,
        embedding_profile_store: JsonEmbeddingProfileStore,
        embedding_adapter_factory: EmbeddingAdapterFactory,
        qdrant_store: QdrantRebuildStore,
        source_registry: SourceRegistry,
        security_gate: ContentSecurityGate,
        embedding_selection_resolver: ActiveEmbeddingSelectionProvider | None = None,
        parser_router: ParserRouter | None = None,
        security_audit: SecurityAuditPort | None = None,
    ) -> None:
        self._documents = document_repository
        self._blobs = blob_storage
        self._artifacts = artifact_publisher
        self._embedding_profiles = embedding_profile_store
        self._embedding_adapter_factory = embedding_adapter_factory
        self._embedding_selection_resolver = embedding_selection_resolver
        self._qdrant = qdrant_store
        self._sources = source_registry
        self._security = security_gate
        self._security_audit = security_audit
        self._parser_router = parser_router or build_parser_router()
        self._sparse_encoder = SparseEncoder()

    async def __call__(self, ctx: JobContext) -> None:
        ingest = self._resolve_context(ctx)
        try:
            await self._run(ctx, ingest)
        except JobError as error:
            await self._record_failure(ctx, ingest, error)
            raise
        except Exception as error:
            typed = _terminal("unexpected handler failure", DocumentFailureCode.UNEXPECTED)
            await self._record_failure(ctx, ingest, typed)
            raise error

    # -- identity -------------------------------------------------------------

    @staticmethod
    def _resolve_context(ctx: JobContext) -> _IngestContext:
        payload = ctx.job.payload
        try:
            blob_digest = str(payload["blob_digest"])
            media_type = str(payload["media_type"])
            original_name = str(payload["original_name"])
            space_id = UUID(str(payload["space_id"]))
            workspace_id = UUID(str(payload["workspace_id"]))
            raw_source_id = payload.get("source_id")
            source_id = UUID(str(raw_source_id)) if raw_source_id else None
        except (KeyError, ValueError, TypeError) as error:
            raise _terminal(
                "ingest_upload payload is malformed", DocumentFailureCode.MALFORMED_REQUEST
            ) from error

        # A caller-supplied source_id is the canonical source identity and the
        # stable key a re-sync of the same external item must land on. Without
        # one the upload belongs to the space's built-in Uploads source, while
        # the dedup key stays the content digest (every ad hoc upload is a new
        # document: there is no external identity to match against).
        if source_id is not None:
            source_key = str(source_id)
        else:
            source_id = upload_source_id(space_id)
            source_key = blob_digest
        external_id = str(payload.get("external_id") or original_name)
        raw_locale = payload.get("locale")
        raw_trust = payload.get("trust_level")
        trust_level = str(raw_trust) if raw_trust in TRUST_LEVELS else _TRUST_LEVEL_UPLOADED
        raw_revision = payload.get("revision")
        revision = str(raw_revision)[:128] if raw_revision else None
        return _IngestContext(
            blob_digest=blob_digest,
            media_type=media_type,
            original_name=original_name,
            space_id=space_id,
            workspace_id=workspace_id,
            source_id=source_id,
            source_key=source_key,
            external_id=external_id,
            explicit_locale=str(raw_locale) if raw_locale else None,
            trust_level=trust_level,
            source_revision=revision,
            document_id=uuid5(NAMESPACE_URL, f"ragcore:document:{ctx.job.id}"),
            document_version_id=uuid5(NAMESPACE_URL, f"ragcore:document-version:{ctx.job.id}"),
        )

    # -- pipeline -------------------------------------------------------------

    async def _run(self, ctx: JobContext, ingest: _IngestContext) -> None:
        await self._ensure_source(ingest)

        try:
            content = await self._read_blob(ingest.blob_digest)
        except FileNotFoundError as error:
            raise _terminal(
                "uploaded blob is no longer present", DocumentFailureCode.BLOB_MISSING
            ) from error

        resolved_selection: ResolvedEmbeddingSelection | None = None
        if self._embedding_selection_resolver is not None:
            try:
                resolved_selection = await self._embedding_selection_resolver.resolve_active()
            except EmbeddingSelectionError as error:
                raise _retryable(
                    "durable embedding selection is unavailable",
                    DocumentFailureCode.NO_EMBEDDING_PROFILE,
                    retry_after_seconds=60.0,
                ) from error
            embedding_profile = resolved_selection.profile
        else:
            active_profile = await self._embedding_profiles.get_active()
            if active_profile is None:
                raise _retryable(
                    "no active embedding profile is configured",
                    DocumentFailureCode.NO_EMBEDDING_PROFILE,
                    retry_after_seconds=300.0,
                )
            embedding_profile = active_profile

        collection_profile = CollectionProfile(
            kind=CollectionKind.DENSE,
            profile=embedding_profile.profile,
            version=embedding_profile.version,
            dimensions=embedding_profile.dimensions,
            model_digest=embedding_profile.model_digest,
            embedding_space_id=embedding_profile.embedding_space_id,
        )
        if resolved_selection is not None:
            try:
                # Prove the selected collection before parse/embed work so a
                # missing collection fails closed without rebuilding or
                # spending model calls against a target that cannot accept data.
                await self._qdrant.verify_existing_selection(collection_profile)
            except Exception as error:
                raise _retryable(
                    "selected index collection could not be verified",
                    DocumentFailureCode.INDEX_PROFILE_MISMATCH,
                    retry_after_seconds=60.0,
                ) from error

        decision = await self._security.inspect(
            ContentSecurityRequest(
                workspace_id=ingest.workspace_id,
                source_id=ingest.source_id,
                content=content,
                declared_media_type=ingest.media_type,
                original_name=ingest.original_name[:255],
                trace_id=(ctx.job.trace_id or str(ctx.job.id))[:128],
                correlation_id=str(ctx.job.id),
            )
        )
        if decision.is_quarantined:
            raise _terminal(
                "content was quarantined by the security gate",
                DocumentFailureCode.SECURITY_QUARANTINED,
            )
        safe_content = decision.release_for_parser()

        parsing = ParsingService(
            self._parser_router, self._artifacts, timeout_seconds=_PARSE_TIMEOUT_SECONDS
        )
        is_pdf = ingest.media_type == "application/pdf"
        request = ParseRequest(
            document_version_id=ingest.document_version_id,
            source_fingerprint=SourceFingerprint(ingest.blob_digest),
            content=safe_content,
            media_type=ingest.media_type,
            original_name=ingest.original_name,
            ocr_required=is_pdf,
            text_layer_present=_pdf_has_text_layer(safe_content) if is_pdf else True,
        )
        try:
            artifact = await parsing.parse_and_publish(request)
        except UnsupportedParserError as error:
            raise _terminal(
                f"no parser supports media type {ingest.media_type!r}",
                DocumentFailureCode.UNSUPPORTED_MEDIA_TYPE,
            ) from error
        except ParserTimeoutError as error:
            # A timeout is usually transient load (model cold-start, CPU
            # contention), not a property of the document -- retry instead of
            # permanently failing the ingest; the attempt budget still bounds it.
            raise _retryable(
                "parsing exceeded its execution timeout",
                DocumentFailureCode.PARSE_TIMEOUT,
                retry_after_seconds=120.0,
            ) from error
        except ParserError as error:
            raise _terminal(
                "document could not be parsed", DocumentFailureCode.PARSE_FAILED
            ) from error

        chunk_profile = _chunk_profile(artifact, ingest.media_type)
        chunking_result = StructureAwareChunker().chunk(artifact, chunk_profile)
        child_chunks = [
            chunk for chunk in chunking_result.chunks if chunk.metadata.get("role") == "child"
        ]
        if not child_chunks:
            raise _terminal(
                "document produced no indexable content",
                DocumentFailureCode.NO_INDEXABLE_CONTENT,
            )

        language = resolve_document_language(
            explicit_locale=ingest.explicit_locale,
            text="\n".join(block.content for block in artifact.blocks[:_LANGUAGE_SAMPLE_BLOCKS]),
        )

        embedder = (
            adapter_for_selection(self._embedding_adapter_factory, resolved_selection)
            if resolved_selection is not None
            else self._embedding_adapter_factory(embedding_profile)
        )
        try:
            vectors = await embedder.embed([chunk.content for chunk in child_chunks])
        except Exception as error:
            raise _retryable(
                "embedding request failed",
                DocumentFailureCode.EMBEDDING_FAILED,
                retry_after_seconds=30.0,
            ) from error

        version = await self._documents.get_version(ingest.document_version_id)
        if version is None:
            await self._ensure_document(ingest)
            version = DocumentVersionRecord(
                id=ingest.document_version_id,
                document_id=ingest.document_id,
                source_fingerprint=ingest.blob_digest,
                content_hash=artifact.content_hash(),
                parser_version=f"{artifact.extraction_report.parser_name}-{artifact.extraction_report.parser_version}",
                chunk_profile_version=chunk_profile.value,
                state=DocumentVersionState.VALIDATED,
                job_id=ctx.job.id,
                source_revision=ingest.source_revision,
            )
            await self._documents.create_version(version)
        else:
            # A prior attempt created the version; the document id it belongs
            # to is authoritative (it may be an existing document's id).
            ingest.document_id = version.document_id
        ingest.version_created = True

        artifact_hash = artifact.content_hash()
        artifact_record = ArtifactRecord(
            id=uuid5(NAMESPACE_URL, f"ragcore:artifact:{ingest.document_version_id}"),
            document_version_id=ingest.document_version_id,
            kind="canonical",
            content_hash=artifact_hash,
            storage_key=str(self._artifacts.path_for(artifact_hash)),
            size_bytes=len(artifact.canonical_json()),
        )
        chunk_records = tuple(
            ChunkRecord(
                id=chunk.id,
                document_version_id=ingest.document_version_id,
                structure_path=chunk.structure_path,
                content_hash=hashlib.sha256(chunk.content.encode("utf-8")).hexdigest(),
                chunk_profile_version=chunk_profile.value,
                content=chunk.content,
                token_count=chunk.token_count,
                parent_id=chunk.parent_id,
                # content_type/language/trust_level round-trip here (rather than a
                # dedicated column) so a later authoritative reindex can rebuild the
                # exact Qdrant payload these chunks were originally indexed with.
                metadata={
                    **dict(chunk.metadata),
                    CONTENT_TYPE_KEY: ingest.media_type,
                    LANGUAGE_KEY: language,
                    TRUST_LEVEL_KEY: ingest.trust_level,
                    "ocr_used": str(artifact.extraction_report.ocr_used).lower(),
                },
            )
            for chunk in chunking_result.chunks
        )
        chunk_metadata = {record.id: record.metadata for record in chunk_records}

        if resolved_selection is None:
            await self._ensure_active_collection(collection_profile)
        points = [
            build_hybrid_point(
                IndexableChunk(
                    workspace_id=ingest.workspace_id,
                    space_id=ingest.space_id,
                    source_id=ingest.source_id,
                    document_id=ingest.document_id,
                    document_version_id=ingest.document_version_id,
                    chunk_id=chunk.id,
                    parent_chunk_id=chunk.parent_id,
                    structure_path=chunk.structure_path,
                    content=chunk.content,
                    parser_version=version.parser_version,
                    metadata=chunk_metadata[chunk.id],
                ),
                dense_vector=vector,
                chunk_profile_version=collection_profile.version,
                embedding_model_digest=embedding_profile.model_digest,
                embedding_space_id=embedding_profile.embedding_space_id,
                sparse_encoder=self._sparse_encoder,
            )
            for chunk, vector in zip(child_chunks, vectors, strict=True)
        ]
        try:
            await self._qdrant.upsert_points(collection_profile, points)
        except Exception as error:
            raise _retryable(
                "indexing the document failed",
                DocumentFailureCode.INDEX_FAILED,
                retry_after_seconds=30.0,
            ) from error

        # Publish only after the content is really searchable: a version that
        # PostgreSQL calls PUBLISHED has, by construction, its points in Qdrant.
        publication = DocumentPublicationService(self._documents)
        await publication.publish_validated(
            ingest.document_version_id, artifacts=(artifact_record,), chunks=chunk_records
        )
        await self._report_to_source(ingest, job_id=ctx.job.id)

    # -- helpers --------------------------------------------------------------

    async def _ensure_source(self, ingest: _IngestContext) -> None:
        """Register the source on first use -- and prove it is this caller's.

        A caller-supplied ``source_id`` is an *assertion of identity*, and the
        upload API accepts it without knowing whether it is already taken. If
        it belongs to another workspace or another knowledge space, continuing
        would attach this document to someone else's source: it would be
        retrievable under their filters and cited as their content. That is a
        security failure, not a configuration mistake, so it is audited and
        the job ends terminally -- no attempt count makes a foreign source id
        become the caller's.
        """

        try:
            await self._sources.ensure_source(
                implicit_source_record(
                    source_id=ingest.source_id,
                    workspace_id=ingest.workspace_id,
                    space_id=ingest.space_id,
                )
            )
        except SourceOwnershipConflict as conflict:
            await self._audit_ownership_conflict(ingest, conflict)
            raise _terminal(
                "the source id belongs to another workspace or knowledge space",
                DocumentFailureCode.SOURCE_OWNERSHIP_CONFLICT,
            ) from conflict

    async def _audit_ownership_conflict(
        self, ingest: _IngestContext, conflict: SourceOwnershipConflict
    ) -> None:
        """Identifier-only, and against the *requesting* workspace: the trail
        belongs to the tenant that made the claim, and must never leak the
        name or content of the source that was claimed."""

        logger.warning("source_ownership_conflict", extra=dict(conflict.audit_details()))
        if self._security_audit is None:
            return
        try:
            await self._security_audit.record(
                workspace_id=conflict.requested_workspace_id,
                event_type=AuditEventType.SECURITY_FAILURE,
                trace_id=str(ingest.source_id),
                resource_type="source",
                resource_id=conflict.source_id,
                details=conflict.audit_details(),
            )
        except Exception:
            # The refusal is what protects the boundary; losing its audit
            # record is logged, never allowed to let the ingest through.
            logger.exception("source_ownership_conflict_not_audited")

    async def _ensure_document(self, ingest: _IngestContext) -> None:
        """Find the document this ingest belongs to (same source + external id)
        or create it; afterwards ``ingest.document_id`` is authoritative."""

        existing = await self._documents.get_document_by_source(
            ingest.workspace_id, ingest.source_key, ingest.external_id
        )
        if existing is not None:
            # Same source_key+external_id as a prior ingest: attach this
            # version to that document instead of inserting a new row,
            # which would violate content.documents' unique constraint on
            # (workspace_id, source_key, external_id). A document the sync
            # had retired but now presents again is reactivated: its new
            # version becomes searchable, the retired ones stay retired.
            ingest.document_id = existing.id
            if existing.source_deleted:
                await self._documents.reactivate_source(existing.id)
            return
        await self._documents.create_document(
            DocumentRecord(
                id=ingest.document_id,
                workspace_id=ingest.workspace_id,
                space_id=ingest.space_id,
                source_key=ingest.source_key,
                external_id=ingest.external_id,
                title=ingest.original_name,
                source_id=ingest.source_id,
            )
        )

    async def _record_failure(
        self, ctx: JobContext, ingest: _IngestContext, error: JobError
    ) -> None:
        """Leave a *final* failure visible on the document: FAILED version with
        a content-free failure code, retryability and the job id."""

        retryable = isinstance(error, RetryableJobError)
        final = not retryable or ctx.attempt_number >= ctx.job.max_attempts
        if not final:
            return
        code = str(error.details.get(FAILURE_CODE_KEY) or DocumentFailureCode.UNEXPECTED.value)
        if code == DocumentFailureCode.SOURCE_OWNERSHIP_CONFLICT.value:
            # Both of the things this method does would themselves cross the
            # boundary the refusal just enforced: recording a failed version
            # creates a document row pointing at the disputed source, and
            # reporting to the registry writes to another tenant's remembered
            # items -- neither is scoped by workspace, because everything that
            # reaches them is supposed to have been proven owned first. The
            # refusal is already in the audit trail; nothing else is owed.
            return
        now = datetime.now(UTC)
        try:
            if ingest.version_created:
                await self._documents.mark_version_failed(
                    ingest.document_version_id,
                    failure_code=code,
                    retryable=retryable,
                    failed_at=now,
                )
                return
            existing = await self._documents.get_version(ingest.document_version_id)
            if existing is not None:
                await self._documents.mark_version_failed(
                    existing.id, failure_code=code, retryable=retryable, failed_at=now
                )
                return
            await self._ensure_document(ingest)
            await self._documents.record_failed_version(
                DocumentVersionRecord(
                    id=ingest.document_version_id,
                    document_id=ingest.document_id,
                    source_fingerprint=ingest.blob_digest,
                    content_hash=ingest.blob_digest,
                    parser_version=_UNPARSED_PARSER_VERSION,
                    chunk_profile_version=_UNPARSED_CHUNK_PROFILE,
                    state=DocumentVersionState.FAILED,
                    job_id=ctx.job.id,
                    source_revision=ingest.source_revision,
                    failure_code=code,
                    failure_retryable=retryable,
                    failed_at=now,
                )
            )
        except Exception:
            # The original failure is what the job records; losing the
            # document-side marker is logged, never allowed to mask it.
            logger.exception(
                "ingest_failure_not_recorded",
                extra={"job_id": str(ctx.job.id), "failure_code": code},
            )
        finally:
            await self._report_to_source(ingest, job_id=ctx.job.id, failure=(code, retryable))

    async def _report_to_source(
        self,
        ingest: _IngestContext,
        *,
        job_id: UUID,
        failure: tuple[str, bool] | None = None,
    ) -> None:
        """Close the loop a sync opened: tell the registry how this child job
        ended, then re-settle the source.

        A sync run only *enqueues* ingestion, so the source it left in
        ``AWAITING_INGEST`` can only be settled from here -- by the jobs that
        actually made (or failed to make) the content searchable. The blob
        digest is the discovered fingerprint by construction: the sync stores
        the acquired bytes under exactly that digest, which is also what keeps
        a late report from applying content that has since changed again.

        An ad hoc upload has no remembered item, so both marks miss and
        nothing is settled -- which is why the summary query only runs when a
        mark actually matched.
        """

        now = datetime.now(UTC)
        try:
            if failure is None:
                matched = await self._sources.mark_item_ingested(
                    ingest.source_id,
                    ingest.external_id,
                    fingerprint=ingest.blob_digest,
                    document_id=ingest.document_id,
                    now=now,
                )
            else:
                code, retryable = failure
                # Which job failed is remembered, not just that one did: an
                # unchanged fingerprint is never re-enqueued by the next sync,
                # so this job id *is* the recovery path an operator needs.
                matched = await self._sources.mark_item_failed(
                    ingest.source_id,
                    ingest.external_id,
                    fingerprint=ingest.blob_digest,
                    failure_code=code,
                    retryable=retryable,
                    now=now,
                    job_id=job_id,
                )
            if not matched:
                return
            summary = await self._sources.summarize_items(ingest.source_id)
            await self._sources.converge_sync_state(
                ingest.source_id,
                settled_sync_state(summary.outcome()),
                now=now,
                successful=summary.successful,
            )
        except Exception:
            # Never let registry bookkeeping change what this job reports: a
            # lost convergence signal is repaired by the next sync, a masked
            # ingest failure is not.
            logger.exception(
                "source_convergence_not_recorded",
                extra={
                    "source_id": str(ingest.source_id),
                    "external_id": ingest.external_id[:256],
                },
            )

    async def _ensure_active_collection(self, profile: CollectionProfile) -> None:
        """Target the active collection; bootstrap once; never flip an alias."""

        try:
            alias_target = await self._qdrant.current_alias_target(profile.alias_name)
        except Exception as error:
            raise _retryable(
                "index alias state could not be read",
                DocumentFailureCode.INDEX_FAILED,
                retry_after_seconds=30.0,
            ) from error
        if alias_target == profile.collection_name:
            return
        if alias_target is not None:
            # The active alias points at a different collection than the active
            # embedding profile implies -- a profile migration is in progress or
            # this job read a stale profile. Never write into (or re-activate)
            # the wrong collection; retry once the migration settles.
            raise _retryable(
                "active index collection does not match the active embedding profile",
                DocumentFailureCode.INDEX_PROFILE_MISMATCH,
                retry_after_seconds=60.0,
            )
        try:
            await self._qdrant.create_shadow(profile)
            await self._qdrant.activate(profile)
        except Exception as error:
            raise _retryable(
                "index collection bootstrap failed",
                DocumentFailureCode.INDEX_FAILED,
                retry_after_seconds=30.0,
            ) from error

    async def _read_blob(self, digest: str) -> bytes:
        path = self._blobs.path_for(digest)
        if not path.exists():
            raise FileNotFoundError(digest)
        return await asyncio.to_thread(path.read_bytes)


def build_ingest_upload_handler(
    *,
    settings: Settings,
    document_repository: DocumentRepository,
    source_registry: SourceRegistry,
    security_audit: SecurityAuditPort,
    embedding_http_client: httpx.AsyncClient,
    qdrant_store: QdrantRebuildStore,
    embedding_concurrency_budget: ConcurrencyBudget | None = None,
    embedding_selection_resolver: ActiveEmbeddingSelectionProvider | None = None,
) -> IngestUploadHandler:
    """Wire every dependency the handler needs from real, configured infrastructure."""

    return IngestUploadHandler(
        document_repository=document_repository,
        blob_storage=FilesystemBlobStorage(settings.blob_root),
        artifact_publisher=FilesystemArtifactPublisher(settings.parsed_root),
        embedding_profile_store=JsonEmbeddingProfileStore(settings.embedding_profiles_path),
        embedding_adapter_factory=create_embedding_adapter_factory(
            settings=settings,
            http_client=embedding_http_client,
            concurrency_budget=embedding_concurrency_budget,
        ),
        qdrant_store=qdrant_store,
        source_registry=source_registry,
        security_gate=ContentSecurityGateService(
            security_audit, policy=production_content_security_policy()
        ),
        security_audit=security_audit,
        embedding_selection_resolver=embedding_selection_resolver,
    )


__all__ = [
    "FAILURE_CODE_KEY",
    "TRUST_LEVELS",
    "IngestUploadHandler",
    "build_ingest_upload_handler",
    "build_parser_router",
]
