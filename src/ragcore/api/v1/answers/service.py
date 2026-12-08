"""Application orchestration for authorized, grounded, citation-validated answers.

Reuses ``/v1/context``'s own executor Protocol and assembler unchanged --
this module never re-implements retrieval. It adds exactly two things after
a ``ContextPackage`` is assembled: (1) a fail-closed rule that a
``not_answerable`` context (which an empty effective scope always produces,
via the same assembler /v1/context already uses) never reaches generation
at all, so a caller can never receive a fabricated answer for a query the
evidence does not support; and (2) grounded prompt construction (M5-04) and
claim/citation validation (M5-05) around whatever :class:`AnswerGenerator`
port is wired in -- the generator itself only has to produce raw provider
text, all prompt-injection and unsupported-claim defenses are already
handled by the modules this composes.

Authorization runs eagerly, before either the sync or the streaming path
does anything else: :meth:`AnswerService.authorize` raises normally (like
Search/Context), so a caller can be rejected before any SSE response has
started and committed to a 200 status. Everything after that point can
still fail (an unavailable context executor, an unavailable or
policy-forbidden generator, an invalid structured answer); the sync path
raises a stable :class:`AnswerApplicationError` for those (matching
Search/Context's own HTTP mapping), while the streaming path turns the same
failures into a terminal ``error`` event instead, since an SSE response
cannot change its HTTP status once it has started.
"""

from __future__ import annotations

import logging
import re
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol
from uuid import UUID, uuid4

from ragcore.api.v1.context.service import ContextExecutionRequest, ContextExecutor, ContextQuery
from ragcore.api.v1.search.service import (
    AuthorizationInputs,
    AuthorizationInputsProvider,
    SearchQuery,
)
from ragcore.application.retrieval.authorization import (
    AuthorizedRetrievalScope,
    RetrievalAuthorizationService,
)
from ragcore.domain.authorization import Principal
from ragcore.domain.citations import Citation
from ragcore.domain.control import KnowledgeSpace, ProviderKind, Role, SpaceOperation
from ragcore.generation.prompts import GroundedPromptBuilder
from ragcore.generation.validation import ClaimCitationValidator, ValidationError
from ragcore.retrieval.context import (
    AnswerabilityStatus,
    ContextAssembler,
    ContextContractError,
    ContextPackage,
)

logger = logging.getLogger(__name__)

_SAFE_CODE = re.compile(r"^[a-z0-9][a-z0-9_]{0,63}$")
_MIN_CLAIM_SIGNIFICANT_WORDS = 3
_MIN_CLAIM_CITATION_OVERLAP = 0.3
_WORD = re.compile(r"[a-z0-9]{3,}")
_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "that",
        "this",
        "with",
        "from",
        "have",
        "are",
        "was",
        "were",
        "been",
        "which",
        "their",
        "its",
        "into",
        "also",
        "such",
        "than",
        "then",
        "these",
        "those",
        "will",
        "can",
        "not",
        "but",
        "you",
        "your",
        "there",
        "here",
        "what",
        "when",
        "where",
        "does",
        "did",
        "over",
        "under",
        "about",
        "would",
        "could",
        "should",
    }
)
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


class AnswerApplicationError(RuntimeError):
    """Stable answer application failure, safe for HTTP mapping."""

    def __init__(self, code: str, message: str = "answer operation failed") -> None:
        if not _SAFE_CODE.fullmatch(code):
            raise ValueError("answer error code must be a safe identifier")
        self.code = code
        super().__init__(message)


class AnswerGenerationError(AnswerApplicationError):
    """Generation failed or its output was rejected *after* context assembled.

    Carries the already-assembled, already-authorized ``ContextPackage`` so a
    caller can still present the retrieved evidence (search stays useful
    when generation is down) without retrieving again. HTTP mapping is
    unchanged: it is still an ``AnswerApplicationError`` with the same code.
    """

    def __init__(self, code: str, package: ContextPackage, *, reason: str | None = None) -> None:
        super().__init__(code, "answer generation failed")
        self.package = package
        # The concrete cause behind ``code`` (e.g. ``unsupported_claim``
        # behind ``validation_retries_exhausted``), for human presentation.
        self.reason = reason if reason and _SAFE_CODE.fullmatch(reason) else code


class AnswerDebugNotAllowedError(AnswerApplicationError):
    def __init__(self) -> None:
        super().__init__("debug_not_allowed", "debug output is restricted")


@dataclass(frozen=True, slots=True)
class AnswerQuery:
    query: SearchQuery
    max_context_tokens: int = 8000
    generation_profile: str = "answer-local-balanced-v1"
    max_retries: int = 1

    def __post_init__(self) -> None:
        if not 0 <= self.max_retries <= 5:
            raise ValueError("max_retries is outside the bounded range")


class AnswerGenerator(Protocol):
    """The only I/O seam this service depends on for text generation."""

    async def generate(
        self, *, prompt: str, generation_profile: str, spaces: tuple[KnowledgeSpace, ...]
    ) -> str: ...


@dataclass(frozen=True, slots=True)
class AnswerClaimData:
    text: str
    citation_ids: tuple[UUID, ...]


@dataclass(frozen=True, slots=True)
class AnswerResult:
    answer_id: UUID
    retrieval_run_id: UUID
    answerability: AnswerabilityStatus
    answer: str
    claims: tuple[AnswerClaimData, ...]
    citations: tuple[Citation, ...]
    degraded: bool = False
    degradation_reasons: tuple[str, ...] = ()


class AnswerEventType(StrEnum):
    RETRIEVAL_METADATA = "retrieval_metadata"
    DONE = "done"
    ERROR = "error"


@dataclass(frozen=True, slots=True)
class AnswerStreamEvent:
    type: AnswerEventType
    data: Mapping[str, object]


@dataclass(frozen=True, slots=True)
class AuthorizedAnswerContext:
    """Opaque proof authorization already ran, passed into ``answer``/``answer_stream``.

    Kept as a separate step (rather than folded into ``answer``/``answer_stream``
    themselves) so a caller -- the HTTP route, in practice -- can authorize
    *before* committing to an SSE response: once a ``StreamingResponse`` has
    started, its status code can no longer change, so authorization failures
    must be raised earlier, while the streaming body itself only ever yields
    a terminal ``error`` event rather than raising.
    """

    inputs: AuthorizationInputs
    scope: AuthorizedRetrievalScope
    retrieval_run_id: UUID

    @property
    def contributing_spaces(self) -> tuple[KnowledgeSpace, ...]:
        return tuple(
            space for space in self.inputs.spaces if space.id in self.scope.effective_space_ids
        )


class AnswerService:
    """Authorize once; assemble grounded context, then a validated answer."""

    def __init__(
        self,
        *,
        authorization: RetrievalAuthorizationService,
        inputs: AuthorizationInputsProvider,
        context_executor: ContextExecutor,
        generator: AnswerGenerator,
        assembler: ContextAssembler | None = None,
        prompt_builder: GroundedPromptBuilder | None = None,
        validator: ClaimCitationValidator | None = None,
    ) -> None:
        self._authorization = authorization
        self._inputs = inputs
        self._context_executor = context_executor
        self._generator = generator
        self._assembler = assembler or ContextAssembler()
        self._prompt_builder = prompt_builder or GroundedPromptBuilder()
        self._validator = validator or ClaimCitationValidator()

    async def authorize(self, principal: Principal, query: AnswerQuery) -> AuthorizedAnswerContext:
        """Raise before anything -- including an SSE response -- has started."""

        if query.query.include_debug and not principal.roles.intersection(
            {Role.PLATFORM_ADMIN, Role.WORKSPACE_ADMIN}
        ):
            raise AnswerDebugNotAllowedError()
        inputs = await self._inputs.load(principal)
        scope = self._authorization.resolve(
            principal=principal,
            spaces=inputs.spaces,
            grants=inputs.grants,
            user_grants=inputs.user_grants,
            application=inputs.application,
            requested_space_ids=query.query.requested_space_ids,
            operation=SpaceOperation.ANSWER,
            provider=ProviderKind.LOCAL,
        )
        return AuthorizedAnswerContext(inputs=inputs, scope=scope, retrieval_run_id=uuid4())

    async def answer(
        self, principal: Principal, query: AnswerQuery, authorized: AuthorizedAnswerContext
    ) -> AnswerResult:
        """Non-streaming path: raises a stable error, or returns a complete result."""

        try:
            package = await self._assemble_context(principal, query, authorized)
        except ContextContractError as error:
            raise AnswerApplicationError("context_contract_violation") from error
        except Exception as error:
            logger.error("answer_context_executor_failed")
            raise AnswerApplicationError("context_unavailable") from error

        if package.answerability is AnswerabilityStatus.NOT_ANSWERABLE:
            return _empty_result(package)

        prompt = self._prompt_builder.build(user_question=query.query.query, context=package)
        try:
            validated = await self._validator.validate_with_retries(
                generate=self._generate_once(query, prompt.text, authorized.contributing_spaces),
                context=package,
                max_retries=query.max_retries,
            )
        except ValidationError as error:
            raise AnswerGenerationError(
                error.code, package, reason=getattr(error, "last_code", None)
            ) from error
        except Exception as error:
            logger.error("answer_generator_failed")
            raise AnswerGenerationError("generation_unavailable", package) from error

        return AnswerResult(
            answer_id=uuid4(),
            retrieval_run_id=package.retrieval_run_id,
            answerability=package.answerability,
            answer=validated.answer,
            claims=_extract_claims(validated.answer, package.citations),
            citations=package.citations,
            degraded=validated.attempt > 1 or package.degraded,
            degradation_reasons=package.degradation_reasons,
        )

    async def answer_stream(
        self, principal: Principal, query: AnswerQuery, authorized: AuthorizedAnswerContext
    ) -> AsyncIterator[AnswerStreamEvent]:
        """Streaming path: a mid-flight failure yields a terminal event, never a raise."""

        try:
            package = await self._assemble_context(principal, query, authorized)
        except ContextContractError:
            yield _error_event("context_contract_violation")
            return
        except Exception:
            logger.error("answer_context_executor_failed")
            yield _error_event("context_unavailable")
            return

        yield _metadata_event(package)

        if package.answerability is AnswerabilityStatus.NOT_ANSWERABLE:
            yield _done_event(package, answer="", claims=(), degraded=package.degraded)
            return

        prompt = self._prompt_builder.build(user_question=query.query.query, context=package)
        try:
            validated = await self._validator.validate_with_retries(
                generate=self._generate_once(query, prompt.text, authorized.contributing_spaces),
                context=package,
                max_retries=query.max_retries,
            )
        except ValidationError as error:
            yield _error_event(error.code)
            return
        except Exception:
            logger.error("answer_generator_failed")
            yield _error_event("generation_unavailable")
            return

        claims = _extract_claims(validated.answer, package.citations)
        yield _done_event(
            package,
            answer=validated.answer,
            claims=claims,
            degraded=validated.attempt > 1 or package.degraded,
        )

    async def _assemble_context(
        self, principal: Principal, query: AnswerQuery, authorized: AuthorizedAnswerContext
    ) -> ContextPackage:
        scope = authorized.scope
        if scope.is_empty:
            return self._assembler.assemble(
                (),
                scope=scope,
                retrieval_run_id=authorized.retrieval_run_id,
                max_context_tokens=query.max_context_tokens,
                profile=query.query.profile,
            )
        result = await self._context_executor.execute(
            ContextExecutionRequest(
                principal=principal,
                query=ContextQuery(query=query.query, max_context_tokens=query.max_context_tokens),
                scope=scope,
                retrieval_run_id=authorized.retrieval_run_id,
            )
        )
        return self._assembler.assemble(
            result.candidates,
            scope=scope,
            retrieval_run_id=authorized.retrieval_run_id,
            max_context_tokens=query.max_context_tokens,
            profile=query.query.profile,
            degraded=result.degraded,
            degradation_reasons=result.degradation_codes,
        )

    def _generate_once(
        self, query: AnswerQuery, prompt_text: str, spaces: tuple[KnowledgeSpace, ...]
    ) -> Callable[[], Awaitable[str]]:
        async def _generate() -> str:
            return await self._generator.generate(
                prompt=prompt_text, generation_profile=query.generation_profile, spaces=spaces
            )

        return _generate


def _empty_result(package: ContextPackage) -> AnswerResult:
    return AnswerResult(
        answer_id=uuid4(),
        retrieval_run_id=package.retrieval_run_id,
        answerability=package.answerability,
        answer="",
        claims=(),
        citations=package.citations,
        degraded=package.degraded,
        degradation_reasons=package.degradation_reasons,
    )


def _metadata_event(package: ContextPackage) -> AnswerStreamEvent:
    return AnswerStreamEvent(
        type=AnswerEventType.RETRIEVAL_METADATA,
        data={
            "retrieval_run_id": str(package.retrieval_run_id),
            "effective_space_ids": [str(space_id) for space_id in package.effective_space_ids],
            "answerability": package.answerability.value,
            "answerability_reasons": list(package.answerability_reasons),
            "degraded": package.degraded,
            "degradation_reasons": list(package.degradation_reasons),
        },
    )


def _done_event(
    package: ContextPackage,
    *,
    answer: str,
    claims: tuple[AnswerClaimData, ...],
    degraded: bool,
) -> AnswerStreamEvent:
    return AnswerStreamEvent(
        type=AnswerEventType.DONE,
        data={
            "answer_id": str(uuid4()),
            "retrieval_run_id": str(package.retrieval_run_id),
            "answerability": package.answerability.value,
            "answer": answer,
            "claims": [
                {"text": claim.text, "citation_ids": [str(cid) for cid in claim.citation_ids]}
                for claim in claims
            ],
            "citations": list(package.citations),
            "degraded": degraded,
            "degradation_reasons": list(package.degradation_reasons),
        },
    )


def _error_event(code: str) -> AnswerStreamEvent:
    return AnswerStreamEvent(type=AnswerEventType.ERROR, data={"code": code})


def _extract_claims(answer: str, citations: tuple[Citation, ...]) -> tuple[AnswerClaimData, ...]:
    """Attribute each answer sentence to whichever citations it overlaps most.

    This is a response-shaping convenience only -- ``ClaimCitationValidator``
    has already rejected the whole answer if any sentence had no meaningful
    support anywhere in the evidence. Every included claim is guaranteed at
    least one citation id: if no single citation clears the overlap
    threshold on its own, the single best-matching citation is still
    attributed, since the aggregate check already proved the sentence is
    grounded in the evidence as a whole.
    """

    if not citations:
        return ()
    claims: list[AnswerClaimData] = []
    for sentence in _split_sentences(answer):
        claim_words = _significant_words(sentence)
        if len(claim_words) < _MIN_CLAIM_SIGNIFICANT_WORDS:
            continue
        scored = [
            (citation.id, _overlap_ratio(claim_words, _significant_words(citation.excerpt)))
            for citation in citations
        ]
        matched = tuple(
            citation_id for citation_id, ratio in scored if ratio >= _MIN_CLAIM_CITATION_OVERLAP
        )
        if not matched:
            matched = (max(scored, key=lambda item: item[1])[0],)
        claims.append(AnswerClaimData(text=sentence, citation_ids=matched))
    return tuple(claims)


def _split_sentences(text: str) -> list[str]:
    sentences = _SENTENCE_SPLIT.split(text.strip())
    return [sentence.strip() for sentence in sentences if sentence.strip()]


def _significant_words(text: str) -> frozenset[str]:
    return frozenset(word for word in _WORD.findall(text.lower()) if word not in _STOPWORDS)


def _overlap_ratio(claim_words: frozenset[str], evidence_words: frozenset[str]) -> float:
    if not claim_words:
        return 0.0
    return len(claim_words & evidence_words) / len(claim_words)


__all__ = [
    "AnswerApplicationError",
    "AnswerClaimData",
    "AnswerDebugNotAllowedError",
    "AnswerEventType",
    "AnswerGenerationError",
    "AnswerGenerator",
    "AnswerQuery",
    "AnswerResult",
    "AnswerService",
    "AnswerStreamEvent",
    "AuthorizedAnswerContext",
]
