"""Operator-owned mapping of Bearer tokens to exact collector versions."""

import hmac
import json
import re
from pathlib import Path

from .collectors import COLLECTORS


TOKEN = re.compile(rb"[a-zA-Z0-9_-]{32,128}")
GRANTS = {f"{name}.v{version}": (name, version) for name, version in COLLECTORS}


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate policy key")
    return result


def load_policy(path: Path) -> dict[bytes, frozenset[tuple[str, int]]]:
    """Never continue using stale grants when a replacement file is invalid."""
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique)
        if not isinstance(data, dict):
            raise ValueError
        policy = {}
        for key, grants in data.items():
            token = key.encode("ascii")
            if not TOKEN.fullmatch(token) or not isinstance(grants, list):
                raise ValueError
            policy[token] = frozenset(GRANTS[item] for item in grants)
        return policy
    except (OSError, KeyError, TypeError, ValueError, RecursionError):
        raise ValueError("invalid or unavailable policy") from None


def authorize(path: Path, headers: list[bytes]) -> frozenset[tuple[str, int]] | None:
    if len(headers) != 1:
        return None
    scheme, _, token = headers[0].partition(b" ")
    if scheme.lower() != b"bearer" or not TOKEN.fullmatch(token):
        return None
    allowed = None
    for known, grants in load_policy(path).items():
        if hmac.compare_digest(known, token):
            allowed = grants
    return allowed
