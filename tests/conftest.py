"""Shared test set-up: the hypothesis profiles.

``ci`` is used when the ``CI`` environment variable is set, as it is on GitHub
Actions: the examples are derived from the test itself, not from a random
seed, so every run tries the same inputs and a failure can be repeated.
``dev`` is the local default and tries new inputs on every run.
Choose one by hand with ``HYPOTHESIS_PROFILE=ci pytest``.
"""

from __future__ import annotations

import os

from hypothesis import HealthCheck, settings

settings.register_profile(
    "ci",
    derandomize=True,
    deadline=None,
    max_examples=200,
    suppress_health_check=[HealthCheck.too_slow],
)
settings.register_profile("dev", deadline=None, max_examples=100)

settings.register_profile("hunt", deadline=None, max_examples=3000)
settings.load_profile(
    os.environ.get("HYPOTHESIS_PROFILE") or ("ci" if os.environ.get("CI") else "dev")
)
