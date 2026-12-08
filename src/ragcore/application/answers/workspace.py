"""A thin human-facing adapter around the settled grounded-answer contract.

The workspace adds no retrieval, prompting or validation of its own: every
answer is produced by :class:`~ragcore.api.v1.answers.service.AnswerService`.
What it adds is the one decision a human surface needs and an API client
does not: acting *through* a chosen application. A human's answer scope is
already their own grants ∩ active ∩ policy-compatible spaces. The chosen
application may only ever narrow that -- to the spaces it is itself granted
for answers -- never widen it, so picking an application can never give a
person access their own grants do not.

Outcomes are categorical and explicit: an answer is either grounded, or the
system abstained, or it withheld a generated answer (generation down, or the
output failed claim/citation validation) while still showing the retrieved
evidence, or nothing was searched, or retrieval itself was unavailable.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol
from uuid import UUID

from ragcore.api.v1.answers.service import (
    AnswerApplicationError,
    AnswerClaimData,
    AnswerGenerationError,
    AnswerQuery,
    AnswerService,
)
from ragcore.api.v1.search.service import (
    AuthorizationInputs,
    AuthorizationInputsProvider,
    SearchQuery,
)
from ragcore.application.authorization import AuthorizationService
from ragcore.application.control.spaces import EffectiveSpaceResolver
from ragcore.domain.authorization import Permission, Principal, PrincipalType
from ragcore.domain.citations import Citation
from ragcore.domain.control import (
    Application,
    Grant,
    KnowledgeSpace,
    ProviderKind,
    Scope,
    SpaceOperation,
)
from ragcore.retrieval.context import AnswerabilityStatus

MAX_QUESTION_CHARS = 8000
MAX_SELECTED_SPACES = 50


class AnswerWorkspaceForbidden(AnswerApplicationError):
    """The selection itself is not usable by this principal (stable code, no detail)."""


class AnswerOutcomeState(StrEnum):
    ANSWERED = "answered"
    ABSTAINED = "abstained"
    WITHHELD = "withheld"
    RESTRICTED = "restricted"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True, slots=True)
class AnswerWorkspaceData:
    """The workspace's applications, spaces and application grants."""

    applications: tuple[Application, ...]
    spaces: tuple[KnowledgeSpace, ...]
    grants: tuple[Grant, ...]


class AnswerWorkspaceDirectory(Protocol):
    async def load(self, workspace_id: UUID) -> AnswerWorkspaceData: ...


@dataclass(frozen=True, slots=True)
class AnswerWorkspaceOptions:
    applications: tuple[tuple[UUID, str], ...]
    spaces: tuple[tuple[UUID, str], ...]


@dataclass(frozen=True, slots=True)
class AnswerWorkspaceRequest:
    question: str
    application_id: UUID
    space_ids: tuple[UUID, ...] = ()

    def __post_init__(self) -> None:
        if not self.question.strip() or len(self.question) > MAX_QUESTION_CHARS:
            raise ValueError("question is outside the bounded range")
        if len(self.space_ids) > MAX_SELECTED_SPACES or len(set(self.space_ids)) != len(
            self.space_ids
        ):
            raise ValueError("space selection exceeds its uniqueness or cardinality bound")


@dataclass(frozen=True, slots=True)
class AnswerWorkspaceOutcome:
    state: AnswerOutcomeState
    question: str
    application_id: UUID
    application_name: str
    requested_space_ids: tuple[UUID, ...]
    searched_space_ids: tuple[UUID, ...]
    answerability: AnswerabilityStatus | None
    answer: str
    claims: tuple[AnswerClaimData, ...]
    citations: tuple[Citation, ...]
    degraded: bool
    degradation_reasons: tuple[str, ...]
    withheld_code: str | None
    retrieval_run_id: UUID | None
    used_application_defaults: bool = False


def _usable_application(application: Application, workspace_id: UUID) -> bool:
    return (
        application.active
        and application.workspace_id == workspace_id
        and Scope.ANSWER in application.scopes
    )


class AnswerWorkspaceService:
    """Authorize a human, narrow by the chosen application, then delegate."""

    def __init__(
        self,
        *,
        authorization: AuthorizationService,
        directory: AnswerWorkspaceDirectory,
        inputs: AuthorizationInputsProvider,
        answers: AnswerService,
        resolver: EffectiveSpaceResolver | None = None,
    ) -> None:
        self._authorization = authorization
        self._directory = directory
        self._inputs = inputs
        self._answers = answers
        self._resolver = resolver or EffectiveSpaceResolver()

    def can_use(self, principal: Principal) -> bool:
        return principal.principal_type is PrincipalType.HUMAN and self._authorization.can(
            principal, Permission.ANSWER, resource_workspace_id=principal.workspace_id
        )

    def _authorize(self, principal: Principal) -> None:
        self._authorization.authorize(
            principal, Permission.ANSWER, resource_workspace_id=principal.workspace_id
        )
        if principal.principal_type is not PrincipalType.HUMAN:
            # Service accounts already answer through /v1/answers with their
            # own application; this surface is for people only.
            raise AnswerWorkspaceForbidden("human_principal_required")

    async def _own_answer_spaces(
        self, principal: Principal
    ) -> tuple[AuthorizationInputs, frozenset[UUID]]:
        inputs = await self._inputs.load(principal)
        return inputs, self._resolver.resolve(
            workspace_id=principal.workspace_id,
            spaces=inputs.spaces,
            user_grants=inputs.user_grants,
            user_id=principal.id,
            requested_space_ids=[space.id for space in inputs.spaces],
            operation=SpaceOperation.ANSWER,
            provider=ProviderKind.LOCAL,
        )

    def _offered_applications(
        self, principal: Principal, data: AnswerWorkspaceData, own: frozenset[UUID]
    ) -> tuple[Application, ...]:
        """Usable applications granted at least one space this human may answer from.

        An application that could never produce an answer for this person is
        neither listed nor accepted, so the workspace does not disclose the
        workspace's wider application inventory to people without
        ``APPLICATION_READ``.
        """

        return tuple(
            application
            for application in data.applications
            if _usable_application(application, principal.workspace_id)
            and self._resolver.resolve(
                workspace_id=principal.workspace_id,
                spaces=data.spaces,
                grants=data.grants,
                application=application,
                requested_space_ids=own,
                operation=SpaceOperation.ANSWER,
                provider=ProviderKind.LOCAL,
            )
        )

    async def options(self, principal: Principal) -> AnswerWorkspaceOptions:
        """Usable applications, and only the spaces this human may answer from."""

        self._authorize(principal)
        data = await self._directory.load(principal.workspace_id)
        inputs, own = await self._own_answer_spaces(principal)
        applications = tuple(
            sorted(
                (
                    (application.id, application.name)
                    for application in self._offered_applications(principal, data, own)
                ),
                key=lambda item: item[1].lower(),
            )
        )
        spaces = tuple(
            sorted(
                ((space.id, space.name) for space in inputs.spaces if space.id in own),
                key=lambda item: item[1].lower(),
            )
        )
        return AnswerWorkspaceOptions(applications=applications, spaces=spaces)

    async def ask(
        self, principal: Principal, request: AnswerWorkspaceRequest
    ) -> AnswerWorkspaceOutcome:
        self._authorize(principal)
        data = await self._directory.load(principal.workspace_id)
        _, own = await self._own_answer_spaces(principal)
        application = next(
            (
                candidate
                for candidate in self._offered_applications(principal, data, own)
                if candidate.id == request.application_id
            ),
            None,
        )
        if application is None:
            raise AnswerWorkspaceForbidden("application_not_available")

        # The application narrows: requested ∩ application-granted ∩ active ∩
        # policy. AnswerService then intersects with the human's own grants.
        application_scope = self._resolver.resolve(
            workspace_id=principal.workspace_id,
            spaces=data.spaces,
            grants=data.grants,
            application=application,
            requested_space_ids=request.space_ids,
            operation=SpaceOperation.ANSWER,
            provider=ProviderKind.LOCAL,
        )
        # Explicit selections are echoed back (the operator chose them); when
        # the application's defaults apply, only what was searched is shown,
        # never the defaults this person may not use.
        used_defaults = not request.space_ids
        query = AnswerQuery(
            query=SearchQuery(
                query=request.question,
                requested_space_ids=tuple(sorted(application_scope, key=str)),
            )
        )
        authorized = await self._answers.authorize(principal, query)
        searched = tuple(sorted(authorized.scope.effective_space_ids, key=str))
        requested = searched if used_defaults else request.space_ids

        def outcome(state: AnswerOutcomeState, **values: object) -> AnswerWorkspaceOutcome:
            fields: dict[str, object] = {
                "state": state,
                "question": request.question,
                "application_id": application.id,
                "application_name": application.name,
                "requested_space_ids": requested,
                "searched_space_ids": searched,
                "answerability": None,
                "answer": "",
                "claims": (),
                "citations": (),
                "degraded": False,
                "degradation_reasons": (),
                "withheld_code": None,
                "retrieval_run_id": authorized.retrieval_run_id,
                "used_application_defaults": used_defaults,
            }
            fields.update(values)
            return AnswerWorkspaceOutcome(**fields)  # type: ignore[arg-type]

        if authorized.scope.is_empty:
            return outcome(
                AnswerOutcomeState.RESTRICTED, answerability=AnswerabilityStatus.NOT_ANSWERABLE
            )
        try:
            result = await self._answers.answer(principal, query, authorized)
        except AnswerGenerationError as error:
            package = error.package
            return outcome(
                AnswerOutcomeState.WITHHELD,
                answerability=package.answerability,
                citations=package.citations,
                degraded=True,
                degradation_reasons=package.degradation_reasons,
                withheld_code=error.reason,
            )
        except AnswerApplicationError as error:
            return outcome(AnswerOutcomeState.UNAVAILABLE, withheld_code=error.code)
        state = (
            AnswerOutcomeState.ABSTAINED
            if result.answerability is AnswerabilityStatus.NOT_ANSWERABLE or not result.answer
            else AnswerOutcomeState.ANSWERED
        )
        return outcome(
            state,
            answerability=result.answerability,
            answer=result.answer,
            claims=result.claims,
            citations=result.citations,
            degraded=result.degraded,
            degradation_reasons=result.degradation_reasons,
            retrieval_run_id=result.retrieval_run_id,
        )


__all__ = [
    "MAX_QUESTION_CHARS",
    "AnswerOutcomeState",
    "AnswerWorkspaceData",
    "AnswerWorkspaceDirectory",
    "AnswerWorkspaceForbidden",
    "AnswerWorkspaceOptions",
    "AnswerWorkspaceOutcome",
    "AnswerWorkspaceRequest",
    "AnswerWorkspaceService",
]
