"""Every script in examples/ must run, so the README never shows broken code."""

from __future__ import annotations

import runpy
from pathlib import Path

import pytest

EXAMPLES = sorted((Path(__file__).parent.parent / "examples").glob("*.py"))


def test_examples_exist():
    assert len(EXAMPLES) >= 5


@pytest.mark.parametrize("script", EXAMPLES, ids=lambda p: p.stem)
def test_example_runs(script, capsys):
    runpy.run_path(str(script), run_name="__main__")
    assert capsys.readouterr().out.strip()


def test_public_api_is_complete():
    import graphwise as gw

    for name in gw.__all__:
        assert hasattr(gw, name), name
    assert gw.__version__.count(".") == 2
