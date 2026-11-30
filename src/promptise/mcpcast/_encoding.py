"""Content encodings MCPcast reads, so a size cap holds while a body streams.

httpx decodes whatever ``Content-Encoding`` a server sends, one network read
at a time. gzip and deflate inflate a read by at most about a thousand
times; zstd and brotli can inflate one read to gigabytes before any size
check runs. MCPcast asks for gzip or deflate only and refuses a response that
comes back in anything else.
"""

from __future__ import annotations

from collections.abc import Mapping

ACCEPT_ENCODING = "gzip, deflate"
_READABLE = frozenset({"", "identity", "gzip", "x-gzip", "deflate"})


def unreadable_encoding(headers: Mapping[str, str]) -> str | None:
    """The response's ``Content-Encoding`` if MCPcast won't decode it, else ``None``."""
    value = (headers.get("content-encoding") or "").strip()
    codings = {c.strip().lower() for c in value.split(",")}
    return None if codings <= _READABLE else value
