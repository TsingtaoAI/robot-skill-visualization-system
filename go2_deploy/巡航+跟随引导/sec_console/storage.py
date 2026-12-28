"""Compatibility facade for map storage.

Existing callers keep importing Store, ApiError, atomic, and identifier here.
No threads, networking, ROS nodes, or service startup occurs on import.
"""

from .persistence.errors import ApiError, identifier
from .persistence.json_files import atomic
from .persistence.maps import MapRepository

__all__ = ["Store", "ApiError", "atomic", "identifier"]


class Store(MapRepository):
    """Preserve the console's existing public storage entry point."""
