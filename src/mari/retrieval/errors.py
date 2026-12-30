from __future__ import annotations


class IndexNotReady(ConnectionError):
    """The passage index has not been built. Not retryable until someone builds it."""


class IndexUnavailable(ConnectionError):
    """Qdrant did not answer. Worth retrying."""
