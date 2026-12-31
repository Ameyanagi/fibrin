"""Errors reported to a project author without an internal traceback."""


class FibrinError(Exception):
    """An invalid project, unsupported binding, or failed tool invocation."""
