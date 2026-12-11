"""Explain an answer-workspace outcome truthfully, with one next step."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

from ragcore.application.authorization import AuthorizationService
from ragcore.domain.authorization import Permission, Principal
from ragcore.domain.control import Role
from ragcore.retrieval.context import AnswerabilityStatus
from ragcore.web.answer.workspace import AnswerOutcomeState, AnswerWorkspaceOutcome

Tone = Literal["ok", "warn", "error", "info", "neutral"]

_SYSTEM_HEALTH = "/admin/system"
_QUERY_LAB = "/admin/query-lab"
_SPACES = "/admin/control/spaces"
_APPLICATIONS = "/admin/control/applications"
# What each linked screen itself requires (see web/control.py, web/system.py
# and the Query Lab gate), so guidance never offers a page that would 403.
_ACTION_PERMISSIONS = {
    _QUERY_LAB: Permission.RETRIEVAL_INSPECT,
    _SPACES: Permission.SPACE_READ,
    _APPLICATIONS: Permission.APPLICATION_READ,
}
_SYSTEM_ROLES = frozenset({Role.PLATFORM_ADMIN, Role.WORKSPACE_ADMIN, Role.AUDITOR})

# Concrete reasons a generated answer was withheld, in operator language.
# Codes come from the answer service and the claim/citation validator; an
# unknown code is still shown verbatim with a generic explanation.
_WITHHELD_REASONS = {
    "generation_unavailable": (
        "Answer generation is unavailable, so no answer was generated. The retrieved evidence "
        "below is real and still usable."
    ),
    "unsupported_claim": (
        "The generated answer contained a claim not supported by the retrieved evidence, so it "
        "was withheld rather than shown."
    ),
    "unknown_citation": (
        "The generated answer cited evidence outside this answer's context, so it was withheld."
    ),
    "malformed_output": (
        "The generation provider returned output that is not a valid structured answer, so it "
        "was withheld."
    ),
}


@dataclass(frozen=True, slots=True)
class NextAction:
    label: str
    href: str


@dataclass(frozen=True, slots=True)
class AnswerGuidance:
    tone: Tone
    title: str
    message: str
    actions: tuple[NextAction, ...]
    codes: tuple[str, ...] = ()
    is_alert: bool = False


def guidance_for(outcome: AnswerWorkspaceOutcome) -> AnswerGuidance:
    state = outcome.state
    if state is AnswerOutcomeState.ANSWERED:
        partial = outcome.answerability is not AnswerabilityStatus.ANSWERABLE
        conflicting = outcome.answerability is AnswerabilityStatus.CONFLICTING_EVIDENCE
        notes = ["Every claim below links to the citation that supports it."]
        if conflicting:
            notes.append(
                "The retrieved sources disagree; compare the citations before relying on "
                "this answer."
            )
        elif partial:
            notes.append(
                "The evidence only partly supports this question, so the answer covers only "
                "what the citations support."
            )
        if outcome.degraded:
            notes.append("Retrieval fell back from its normal path for this answer.")
        return AnswerGuidance(
            tone="warn" if partial or outcome.degraded else "ok",
            title=(
                "Grounded answer, conflicting evidence"
                if conflicting
                else ("Grounded answer, partly supported" if partial else "Grounded answer")
            ),
            message=" ".join(notes),
            actions=(),
            codes=outcome.degradation_reasons,
        )
    if state is AnswerOutcomeState.ABSTAINED:
        return AnswerGuidance(
            tone="neutral",
            title="No answer",
            message=(
                "The retrieved evidence does not support an answer, so none was generated. "
                "Rephrase the question, choose other spaces, or inspect the retrieval in "
                "Query Lab."
            ),
            actions=(NextAction("Inspect in Query Lab", _QUERY_LAB),),
        )
    if state is AnswerOutcomeState.WITHHELD:
        code = outcome.withheld_code or "generation_unavailable"
        return AnswerGuidance(
            tone="error",
            title="Answer withheld",
            message=_WITHHELD_REASONS.get(
                code, "The generated answer could not be validated, so it was withheld."
            ),
            actions=(NextAction("Check System Health", _SYSTEM_HEALTH),),
            codes=(code, *outcome.degradation_reasons),
            is_alert=True,
        )
    if state is AnswerOutcomeState.RESTRICTED:
        return AnswerGuidance(
            tone="warn",
            title="Nothing searched",
            message=(
                "None of the selected knowledge spaces is granted both to you and to the chosen "
                "application for answers, so nothing was searched."
            ),
            actions=(
                NextAction("Review space grants", _SPACES),
                NextAction("Review applications", _APPLICATIONS),
            ),
            is_alert=True,
        )
    return unavailable_guidance(outcome.withheld_code)


def unavailable_guidance(code: str | None = None) -> AnswerGuidance:
    return AnswerGuidance(
        tone="error",
        title="Answers unavailable",
        message=(
            "The answer service could not complete this request, so there is no evidence and "
            "no answer. Your question is kept in the form; try again later."
        ),
        actions=(NextAction("Check System Health", _SYSTEM_HEALTH),),
        codes=(code,) if code else (),
        is_alert=True,
    )


def forbidden_guidance() -> AnswerGuidance:
    return AnswerGuidance(
        tone="error",
        title="Application not available",
        message=(
            "The selected application is not available to you for answers in this workspace. "
            "Choose one of the listed applications."
        ),
        actions=(NextAction("Review applications", _APPLICATIONS),),
        is_alert=True,
    )


def visible_to(
    guidance: AnswerGuidance, principal: Principal, authorization: AuthorizationService
) -> AnswerGuidance:
    """Keep only next actions whose destination this principal can actually open."""

    def allowed(href: str) -> bool:
        if href == _SYSTEM_HEALTH:
            return bool(principal.roles & _SYSTEM_ROLES)
        permission = _ACTION_PERMISSIONS.get(href)
        return permission is not None and authorization.can(
            principal, permission, resource_workspace_id=principal.workspace_id
        )

    return replace(guidance, actions=tuple(a for a in guidance.actions if allowed(a.href)))


__all__ = [
    "AnswerGuidance",
    "NextAction",
    "forbidden_guidance",
    "guidance_for",
    "unavailable_guidance",
    "visible_to",
]
