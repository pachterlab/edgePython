"""edgeR mode: the default fixes edgeR bugs; set_options(edgeR=True) reproduces edgeR.

Reference values in data/edger_mode.json come from data/edger_mode.R, run with
edgeR 5.1.0 (identical in R code to edgeR 5.0 for these functions) on the
counts in data/edger_mode_counts.csv.
"""

import json
import os
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import edgepython as ep
from edgepython.options import edger_mode

DATA = Path(__file__).parent / "data"
REF = json.loads((DATA / "edger_mode.json").read_text())
COUNTS = pd.read_csv(DATA / "edger_mode_counts.csv").values.astype(np.float64)
BATCH = np.array([0, 0, 1, 1, 0, 0, 1, 1])
GROUP = np.array([0, 0, 0, 0, 1, 1, 1, 1])
DESIGN = np.column_stack([np.ones(8), BATCH, GROUP]).astype(np.float64)
DESIGN_GROUP = np.column_stack([np.ones(8), GROUP]).astype(np.float64)


@pytest.fixture(autouse=True)
def _restore_options():
    old = ep.set_options(edgeR=False)
    yield
    ep.set_options(**old)


def _dge():
    return ep.make_dgelist(counts=COUNTS.copy(), group=GROUP)


def _ql_p(fit, coef=None):
    res = ep.glm_ql_ftest(fit) if coef is None else ep.glm_ql_ftest(fit, coef=coef)
    return res['table']['PValue'].values


# ----- the option mechanism -------------------------------------------------

def test_default_is_off():
    assert ep.get_option('edgeR') is False
    assert not edger_mode()


def test_option_context_restores():
    with ep.option_context(edgeR=True):
        assert edger_mode()
    assert not edger_mode()


def test_unknown_option_raises():
    with pytest.raises(KeyError):
        ep.set_options(nonsense=True)


@pytest.mark.parametrize("value,expected", [("1", True), ("TRUE", True), ("0", False), ("", False)])
def test_environment_variable(value, expected):
    code = "import edgepython as ep; print(ep.get_option('edgeR'))"
    env = dict(os.environ, EDGEPYTHON_EDGER=value)
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == str(expected)


# ----- estimate_disp stores the design (edgeR 5.0 does not) -------------------

def test_default_stores_design_and_uses_it():
    d = ep.estimate_disp(_dge(), design=DESIGN)
    np.testing.assert_array_equal(d['design'], DESIGN)
    p_implicit = _ql_p(ep.glm_ql_fit(d))
    p_explicit = _ql_p(ep.glm_ql_fit(d, design=DESIGN), coef=2)
    np.testing.assert_allclose(p_implicit, p_explicit, rtol=0, atol=0)


def test_edger_mode_matches_edger_design_not_stored():
    assert REF['design_stored'] is False
    with ep.option_context(edgeR=True):
        d = ep.estimate_disp(_dge(), design=DESIGN)
        assert d.get('design') is None
        p_implicit = _ql_p(ep.glm_ql_fit(d))
    np.testing.assert_allclose(d['common.dispersion'], REF['common_dispersion'], rtol=1e-6)
    # without a stored design glm_ql_fit falls back to ~group, as edgeR does
    np.testing.assert_allclose(p_implicit, REF['p_implicit'], rtol=1e-6)
    np.testing.assert_allclose(p_implicit, _ql_p(ep.glm_ql_fit(d, design=DESIGN_GROUP)), rtol=0, atol=0)


def test_explicit_design_same_in_both_modes():
    p = {}
    for mode in (False, True):
        with ep.option_context(edgeR=mode):
            d = ep.estimate_disp(_dge(), design=DESIGN)
            p[mode] = _ql_p(ep.glm_ql_fit(d, design=DESIGN), coef=2)
    np.testing.assert_array_equal(p[False], p[True])
    np.testing.assert_allclose(p[False], REF['p_explicit'], rtol=1e-6)


def test_edger_mode_keeps_existing_design():
    dge = _dge()
    dge['design'] = DESIGN_GROUP
    with ep.option_context(edgeR=True):
        d = ep.estimate_disp(dge, design=DESIGN)
    np.testing.assert_array_equal(d['design'], DESIGN_GROUP)


# ----- glm_ql_fit top_proportion (edgeR 5.0 silently ignores it) ----------

def test_top_proportion_used_by_default():
    f0 = ep.glm_ql_fit(COUNTS, design=DESIGN)
    f1 = ep.glm_ql_fit(COUNTS, design=DESIGN, top_proportion=1.0)
    assert f1['top.proportion'] == 1.0
    assert not np.isclose(f0['dispersion'], f1['dispersion'])


def test_top_proportion_ignored_in_edger_mode():
    f0 = ep.glm_ql_fit(COUNTS, design=DESIGN)
    with ep.option_context(edgeR=True):
        with pytest.warns(UserWarning, match="top_proportion is ignored"):
            f1 = ep.glm_ql_fit(COUNTS, design=DESIGN, top_proportion=1.0)
    assert f1['dispersion'] == f0['dispersion']
    np.testing.assert_array_equal(f1['s2.post'], f0['s2.post'])


def test_no_warning_without_top_proportion():
    with ep.option_context(edgeR=True):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            ep.glm_ql_fit(COUNTS, design=DESIGN)


# ----- estimate_disp on zero genes (edgeR stops with an error) ---------------

@pytest.mark.parametrize("mode", [False, True])
def test_empty_input_returns(mode):
    with ep.option_context(edgeR=mode):
        out = ep.estimate_disp(np.zeros((0, 4)), design=DESIGN_GROUP[:4])
    assert 'prior.n' in out


# ----- MCP server flag --------------------------------------------------------

def test_mcp_server_has_edger_flag():
    pytest.importorskip("fastmcp")
    server = Path(__file__).parent.parent / "MCP" / "edgepython_server.py"
    out = subprocess.run([sys.executable, str(server), "--help"], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0
    assert "--edgeR" in out.stdout
