"""Single source of truth for the SDK's own version string.

A separate module (not `__init__.py`) so `client.py` can import it without
a circular import back through the package's own `__init__.py`, which
itself imports from `client.py`.
"""

__version__ = "1.2.1"
