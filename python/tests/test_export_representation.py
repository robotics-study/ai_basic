import json

from test_export_foundations import assert_close

from ai.representation import export_golden


def test_committed_references_match_the_modules() -> None:
    computed = json.loads(json.dumps(export_golden.golden()))
    assert_close(json.loads(export_golden.TARGET.read_text()), computed, "golden")
