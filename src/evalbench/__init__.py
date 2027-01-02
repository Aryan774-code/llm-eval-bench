"""evalbench: a small evaluation harness for LLM outputs.

``from evalbench import evaluate`` is the documented way to run an evaluation
from Python. See docs/integration.md.
"""

from typing import TYPE_CHECKING, Any

__version__ = "0.6.1"

__all__ = ["SCHEMA_VERSION", "__version__", "evaluate"]

if TYPE_CHECKING:
    from evalbench.api import evaluate
    from evalbench.runner import SCHEMA_VERSION


def __getattr__(name: str) -> Any:
    # Imported on first use: the other modules import this one for the version.
    if name == "evaluate":
        from evalbench.api import evaluate

        return evaluate
    if name == "SCHEMA_VERSION":
        from evalbench.runner import SCHEMA_VERSION

        return SCHEMA_VERSION
    raise AttributeError(f"module 'evalbench' has no attribute {name!r}")
