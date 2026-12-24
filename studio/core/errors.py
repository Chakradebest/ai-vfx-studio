"""Errors that are safe and useful to show to a person."""

from __future__ import annotations


class StudioError(Exception):
    """An expected failure with a stable code, a plain message and a suggested next step."""

    def __init__(self, code: str, message: str, hint: str = "", details: dict | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.hint = hint
        self.details = details or {}

    def to_dict(self) -> dict:
        return {"code": self.code, "message": self.message, "hint": self.hint, "details": self.details}

    @classmethod
    def from_dict(cls, d: dict) -> StudioError:
        return cls(d.get("code", "error"), d.get("message", "Unknown error"), d.get("hint", ""), d.get("details"))


class Cancelled(Exception):
    """Raised inside a job when the user cancels. Work finished so far stays on disk."""
