"""Domain errors for indexing and job tracking."""

from __future__ import annotations


class IndexingError(Exception):
    """Base error for Module 3 indexing failures."""


class JobNotFoundError(IndexingError):
    """Raised when a job id does not exist in the tracker."""


class InvalidJobTransitionError(IndexingError):
    """Raised when a job state change is not allowed by the workflow."""
