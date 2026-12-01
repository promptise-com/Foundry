"""Which Content-Encodings MCPcast reads (promptise.mcpcast._encoding)."""

from __future__ import annotations

import pytest

from promptise.mcpcast._encoding import ACCEPT_ENCODING, unreadable_encoding


def test_accept_encoding_lists_only_bounded_codings() -> None:
    assert ACCEPT_ENCODING == "gzip, deflate"


@pytest.mark.parametrize(
    "value", [None, "", "identity", "gzip", "GZIP", "x-gzip", "deflate", "gzip, deflate"]
)
def test_readable(value: str | None) -> None:
    headers = {} if value is None else {"content-encoding": value}
    assert unreadable_encoding(headers) is None


@pytest.mark.parametrize("value", ["zstd", "br", "gzip, zstd", "compress", "x-unknown"])
def test_unreadable(value: str) -> None:
    assert unreadable_encoding({"content-encoding": value}) == value
