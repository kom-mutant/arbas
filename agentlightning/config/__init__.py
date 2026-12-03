# Copyright (c) Microsoft. All rights reserved.

"""Hydra configuration package for Agent Lightning."""

from typing import Any


def redact_secrets(value: Any) -> Any:
    """Copy configuration data, omitting credential fields."""
    if isinstance(value, dict):
        return {
            key: redact_secrets(item)
            for key, item in value.items()
            if str(key).lower() not in {"key", "api_key", "agl_key", "token", "secret", "password", "authorization"}
            and not str(key).lower().endswith(("_api_key", "_token", "_secret", "_password"))
        }
    if isinstance(value, list):
        return [redact_secrets(item) for item in value]
    return value
