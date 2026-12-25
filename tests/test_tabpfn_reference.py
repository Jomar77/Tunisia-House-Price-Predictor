"""#11: the TabPFN reference row is written into metrics.json without touching the rest."""
import pytest

pytest.importorskip("pandas")
from ml.tabpfn_reference import with_reference  # noqa: E402


def test_adds_the_row_and_replaces_an_older_one_of_the_same_name():
    metrics = {"models": {"candidate": {}}, "references": [{"name": "tabpfn_v2", "old": True}, {"name": "x"}]}
    row = {"name": "tabpfn_v2", "overall": {"median_abs_pct_error": 20.0}}
    out = with_reference(metrics, row)
    assert out["references"] == [{"name": "x"}, row]
    assert out["models"] == metrics["models"]


def test_starts_the_list_when_there_is_none():
    assert with_reference({}, {"name": "tabpfn_v2"}) == {"references": [{"name": "tabpfn_v2"}]}
