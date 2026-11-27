"""The paste-ready model lists in the CMIP6 catalog page match the shipped catalog."""

import re
from collections import defaultdict
from pathlib import Path

import yaml

from blueearth_cst.projections.resolution import SOURCE_QUALITY_EXCLUSIONS

REPO = Path(__file__).resolve().parents[1]
CATALOG = REPO / "config" / "catalogs" / "cmip6_data.yml"
DOC = REPO / "docs" / "technical-manual" / "catalog-climate-projections.md"


def _experiments_by_model() -> dict[str, set[str]]:
    entries = yaml.safe_load(CATALOG.read_text(encoding="utf-8"))
    found: dict[str, set[str]] = defaultdict(set)
    for name in entries:
        match = re.match(r"cmip6_(.+?)_(historical|ssp\d+)_", name)
        if match and ("cmip6", match.group(1)) not in SOURCE_QUALITY_EXCLUSIONS:
            found[match.group(1)].add(match.group(2))
    return found


def test_documented_model_lists_match_the_catalog():
    blocks = re.findall(
        r"<!-- cmip6-models: ([^>]+?) -->\n```yaml\nmodels: \[([^\]]*)\]\n```",
        DOC.read_text(encoding="utf-8"),
    )
    assert blocks, "no model lists found in the CMIP6 catalog page"
    available = _experiments_by_model()
    for scenarios, listed in blocks:
        required = {"historical", *scenarios.split()}
        expected = sorted(m for m, exps in available.items() if required <= exps)
        assert [m.strip() for m in listed.split(",")] == expected, scenarios
