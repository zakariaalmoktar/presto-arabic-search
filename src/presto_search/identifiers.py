"""Shared validation for competition query and product identifiers."""

from __future__ import annotations

import re

_PRODUCT_ID = re.compile(r"P_[0-9]{6}\Z")
_QUERY_ID = re.compile(r"[0-9]+\Z")


def is_product_id(value: str) -> bool:
    """Return whether a value matches the published competition product-ID format."""

    return _PRODUCT_ID.fullmatch(value) is not None


def is_query_id(value: str) -> bool:
    """Return whether a value matches the published decimal query-ID format."""

    return _QUERY_ID.fullmatch(value) is not None
