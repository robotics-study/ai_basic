import json

import numpy as np

from ai.vision import export_golden


def flat(value: object) -> list[float]:
    if isinstance(value, dict):
        return [x for v in value.values() for x in flat(v)]
    if isinstance(value, list):
        return [x for v in value for x in flat(v)]
    return [float(value)] if isinstance(value, int | float) else []


def test_the_stored_reference_belongs_to_the_code() -> None:
    stored = json.loads(export_golden.TARGET.read_text())
    np.testing.assert_allclose(flat(export_golden.golden()), flat(stored), atol=1e-7)
