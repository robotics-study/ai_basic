import json

import pytest

from ai.foundations import export_golden


def assert_close(stored: object, computed: object, where: str) -> None:
    if isinstance(stored, dict):
        assert isinstance(computed, dict) and stored.keys() == computed.keys(), where
        for key in stored:
            assert_close(stored[key], computed[key], f"{where}/{key}")
    elif isinstance(stored, list):
        assert isinstance(computed, list) and len(stored) == len(computed), where
        for i, (a, b) in enumerate(zip(stored, computed, strict=True)):
            assert_close(a, b, f"{where}/{i}")
    elif isinstance(stored, float):
        assert computed == pytest.approx(stored, rel=1e-6, abs=1e-9), where
    else:
        assert computed == stored, where


def test_committed_references_match_the_modules() -> None:
    computed = json.loads(json.dumps(export_golden.golden()))
    assert_close(json.loads(export_golden.TARGET.read_text()), computed, "golden")
