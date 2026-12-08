"""Compatibility proxy for the relocated evaluation utilities.

New code should import from :mod:`evaluation.eval_other_utils`.
"""

from evaluation import eval_other_utils as _implementation
from evaluation.eval_other_utils import *  # noqa: F401,F403


def __getattr__(name):
    """Forward legacy attribute access to the canonical implementation."""
    return getattr(_implementation, name)


def __dir__():
    """Expose canonical implementation attributes to introspection tools."""
    return sorted(set(globals()) | set(dir(_implementation)))
