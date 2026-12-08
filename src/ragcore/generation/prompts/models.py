"""Typed grounded-prompt contract."""

from __future__ import annotations

from dataclasses import dataclass

MAX_USER_QUESTION_CHARACTERS = 8_000


class PromptContractError(ValueError):
    """Raised when prompt construction input violates a documented invariant."""


@dataclass(frozen=True, slots=True)
class GroundedPrompt:
    """The five documented sections, in the order they must appear.

    Section order is the primary structural control: the system policy and
    application contract are always assembled first, from caller-supplied
    constants that never contain evidence text; nothing after them can
    retroactively edit them because ``text`` is a plain concatenation, never
    a template evidence is substituted back into.
    """

    system: str
    application_contract: str
    user_question: str
    evidence_section: str
    output_schema: str

    def __post_init__(self) -> None:
        for name, value in (
            ("system", self.system),
            ("application_contract", self.application_contract),
            ("user_question", self.user_question),
            ("evidence_section", self.evidence_section),
            ("output_schema", self.output_schema),
        ):
            if not value:
                raise PromptContractError(f"{name} must not be empty")

    @property
    def text(self) -> str:
        """The final prompt string, sections joined in documented order."""

        return "\n\n".join(
            (
                self.system,
                self.application_contract,
                f"User question:\n{self.user_question}",
                self.evidence_section,
                self.output_schema,
            )
        )


__all__ = ["MAX_USER_QUESTION_CHARACTERS", "GroundedPrompt", "PromptContractError"]
