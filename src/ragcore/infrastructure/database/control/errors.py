"""Stable persistence errors for the control-plane repository."""

from __future__ import annotations


class ControlRepositoryError(RuntimeError):
    """Base error for control-plane persistence failures."""


class ControlRepositoryConflict(ControlRepositoryError):
    """Raised when a control-plane uniqueness or reference constraint fails."""


class ControlRepositoryNotFound(ControlRepositoryError):
    """Raised when a requested control-plane entity does not exist."""
