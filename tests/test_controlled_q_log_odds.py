"""Check known logit slopes and exact endpoint handling."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location('controlled_q_log_odds',
    Path(__file__).resolve().parents[1]/'scripts/analyze_controlled_q_log_odds.py')
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


def test_known_logistic_slope_before_absorption():
    t=np.arange(7)
    f=1/(1+np.exp(-(-1.2+.17*t)))
    f=np.r_[f,1.,.8][None,:]  # Ignore later re-entry after first fixation.
    first=analysis.first_endpoint(f)
    np.testing.assert_array_equal(first,[7])
    fit=analysis.fit_prefix(f,first-1)
    np.testing.assert_allclose(fit['slope'],[.17],atol=1e-13)
    np.testing.assert_allclose(fit['intercept'],[-1.2],atol=1e-13)
    np.testing.assert_allclose(fit['secant'],[.17],atol=1e-13)
    np.testing.assert_allclose(fit['r2'],[1.],atol=1e-13)
    with pytest.raises(ValueError,match='boundary'):
        analysis.fit_prefix(f,np.array([8]))


def test_no_finite_slope_for_immediate_absorption_or_boundary_founders():
    f=np.array([[.25,0.,0.],[0.,0.,.2],[1.,1.,1.]])
    first=analysis.first_endpoint(f)
    np.testing.assert_array_equal(first,[1,0,0])
    fit=analysis.fit_prefix(f,first-1)
    assert np.isnan(fit['slope']).all()


def test_constant_interior_frequency_has_zero_slope():
    f=np.full((2,8),.25)
    np.testing.assert_array_equal(analysis.first_endpoint(f),[8,8])
    fit=analysis.fit_prefix(f,np.array([7,3]))
    np.testing.assert_allclose(fit['slope'],0,atol=1e-14)
