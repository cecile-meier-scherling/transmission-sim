"""Endpoint handling and log-odds fits used by the fixed-Q/chi manuscript figure."""

import numpy as np


def first_endpoint(frequency):
    if not np.isfinite(frequency).all() or ((frequency < 0) | (frequency > 1)).any():
        raise ValueError('Invalid allele frequencies')
    boundary = (frequency == 0) | (frequency == 1)
    return np.where(boundary.any(-1), boundary.argmax(-1), frequency.shape[-1])


def fit_prefix(frequency, end):
    """Per-replicate OLS with intercept, stopping at the supplied inclusive end.

    No endpoint corrections. Ends must precede the first boundary. An interval
    shorter than two observations is not estimable and returns NaN.
    """
    f = np.asarray(frequency, dtype=float)
    end = np.asarray(end)
    if end.shape != f.shape[:-1]:
        raise ValueError('One end generation is required per trajectory')
    if np.any(end >= first_endpoint(f)):
        raise ValueError('OLS interval includes or follows a boundary')
    t = np.arange(f.shape[-1], dtype=float)
    valid = t <= end[..., None]
    logit = np.zeros_like(f)
    # Evaluate logs only at finite interior observations; no clipping or pseudocounts.
    logit[valid] = np.log(f[valid])-np.log1p(-f[valid])
    n = end+1
    sx = end*(end+1)/2
    sxx = end*(end+1)*(2*end+1)/6
    sy = logit.sum(-1); sxy = (logit*t).sum(-1)
    with np.errstate(divide='ignore', invalid='ignore'):
        ssx = sxx-sx*sx/n
        covariance = sxy-sx*sy/n
        slope = covariance/ssx
        intercept = (sy-slope*sx)/n
        ssy = (logit*logit).sum(-1)-sy*sy/n
        r2 = covariance*covariance/(ssx*ssy)
        last = np.take_along_axis(logit,np.maximum(end,0)[...,None],axis=-1)[...,0]
        secant = (last-logit[...,0])/end
    usable = end >= 1
    return dict(slope=np.where(usable,slope,np.nan),
                intercept=np.where(usable,intercept,np.nan),
                r2=np.where(usable & (ssy>1e-15),np.clip(r2,0,1),np.nan),
                secant=np.where(usable,secant,np.nan))
