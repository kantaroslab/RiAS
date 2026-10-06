""" This computes the exact probability of collision given robot and 
obstacle information. Robot-robot collision probabilities are computed
by considering relative position as a Gaussian variable, and using
Owen's T-formula for robot-obstacle collision. We also include probability
of failing to reach the goal.
"""

import numpy as np
from scipy.special import ndtr, owens_t

_TAIL = 8.0

_GL = {n: np.polynomial.legendre.leggauss(n) for n in (24, 128)}

def _split_cov(cov):
    sxx = cov[..., 0, 0]
    syy = cov[..., 1, 1]
    sxy = cov[..., 0, 1]
    return sxx, syy, sxy

def _bvn_cdf(h, k, rho):
    h = np.where(h == 0, 1e-300, h)
    k = np.where(k == 0, 1e-300, k)
    q = np.sqrt(1 - rho * rho)
    ah = (k - rho * h) / (h * q)
    ak = (h - rho * k) / (k * q)
    c = np.where(h * k < 0, 0.5, 0.0)
    return 0.5 * (ndtr(h) + ndtr(k)) - owens_t(h, ah) - owens_t(k, ak) - c

def obsatcle_prob_exact(mu, cov, boxes):

    """ Using Owen's T formula to find the exact robot-obstacle collision
    probability. We consider rectangular obstacles
    """
    mu = np.asarray(mu, float)
    cov = np.asarray(cov, float)
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    sxx, syy, sxy = _split_cov(cov)
    sx, sy = np.sqrt(sxx)[..., None], np.sqrt(syy)[..., None]
    rho = np.clip(sxy / np.sqrt(sxx * syy), -0.999999, 0.999999)[..., None]
    mx, my = mu[..., 0:1], mu[..., 1:2]
    x0 = (boxes[:, 0] - boxes[:, 2] - mx) / sx
    x1 = (boxes[:, 0] + boxes[:, 2] - mx) / sx
    y0 = (boxes[:, 1] - boxes[:, 3] - my) / sy
    y1 = (boxes[:, 1] + boxes[:, 3] - my) / sy

    live = (x0 < _TAIL) & (x1 > -_TAIL) & (y0 < _TAIL) & (y1 > -_TAIL)
    p = np.zeros(live.shape)
    if live.any():
        lim = lambda z: np.clip(z[live], -40.0, 40.0)
        r = np.broadcast_to(rho, live.shape)[live]
        a0, a1, b0, b1 = lim(x0), lim(x1), lim(y0), lim(y1)
        p[live] = (_bvn_cdf(a1, b1, r) - _bvn_cdf(a0, b1, r)
                   -_bvn_cdf(a1, b0, r) + _bvn_cdf(a0, b0, r))
    return np.clip(p, 0.0, 1.0)

def outside_prob_exact(mu, cov, bounds):
    x0, y0, x1, y1 = bounds
    box = [((x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2)]
    return 1.0 - obsatcle_prob_exact(mu, cov, box)[..., 0]

def _relative(mu_i, cov_i, mu_j, cov_j):
    d = np.asarray(mu_i, float) - np.asarray(mu_j, float)
    S = np.asarray(cov_i, float) + np.asarray(cov_j, float)
    return d, S

def _eig2(S):
    sxx, syy, sxy = _split_cov(S)
    tr = 0.5 * (sxx + syy)
    det = np.sqrt(np.maximum(0.25 * (sxx - syy) ** 2 + sxy * sxy, 0.0))
    l1, l2 = tr + det, np.maximum(tr - det, 1e-300)
    ang = 0.5 * np.arctan2(2 * sxy, sxx - syy)
    return l1, l2, np.cos(ang), np.sin(ang)

def pair_prob_exact(mu_i, cov_i, mu_j, cov_j, r, n=24):
    """Rotate relative position unto eigenvectors of S: the disk is unchanged
    by rotation and the two coordinates become independent, reducing probability
    to a 1-D integral, making the integrand smooth.
    """
    d, S = _relative(mu_i, cov_i, mu_j, cov_j)
    l1, l2, c, s = _eig2(S)
    live = np.sqrt((d * d).sum(axis=-1)) - r < _TAIL * np.sqrt(l1)
    p = np.zeros(live.shape)
    if not live.any():
        return p
    d, l1, l2, c, s = d[live], l1[live], l2[live], c[live], s[live]
    mu_u = c * d[..., 0] + s * d[..., 1]
    mu_v = -s * d[..., 0] + c * d[..., 1]
    su, sv = np.sqrt(l1)[..., None], np.sqrt(l2)[..., None]
    nodes, weights = _GL[n]
    t = 0.5 * np.pi * nodes
    u = r * np.sin(t)
    half = r * np.cos(t)
    zu = (u - mu_u[..., None]) / su
    dens = np.exp(-0.5 * zu * zu) / (np.sqrt(2 * np.pi) * su)
    cond = ndtr((half - mu_v[..., None])/ sv) - ndtr((-half - mu_v[..., None]) / sv)
    p[live] = 0.5 * np.pi * (dens * cond * half * weights).sum(axis=-1)
    return np.clip(p, 0.0, 1.0)

def goal_miss_prob(mu, cov, goal, tolerance):
    """ We reuse the pair probability class with the goal being a deterministic
    robot and the inter-agent safety distance being the goal tolerance
    """
    mu = np.asarray(mu, float)
    cov = np.asarray(cov, float)
    return 1 - pair_prob_exact(mu, cov, np.asarray(goal, float), np.zeros(cov.shape), r=tolerance, n=128)