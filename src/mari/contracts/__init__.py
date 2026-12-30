"""Shared contracts. Import from the submodules; every component talks to the others only through these types."""

from .base import SCHEMA_VERSION

__all__ = ["SCHEMA_VERSION"]
