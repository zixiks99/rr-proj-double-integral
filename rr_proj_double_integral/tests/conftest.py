"""Shared pytest configuration: use a non-interactive matplotlib backend."""

import matplotlib

matplotlib.use("Agg")
