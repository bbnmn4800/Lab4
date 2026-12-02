"""Lab: RSSI localisation and swarm source search -- INSTRUCTOR SOLUTION (numpy only)."""
import numpy as np

P0, D0 = -40.0, 1.0            # RSSI at reference distance (dBm, m)
N_TRUE, SIGMA = 2.7, 3.0       # path-loss exponent, shadowing std (dB)
FIELD = 100.0                  # square field side (m)
SRC = np.array([70.0, 60.0])   # true source position (m)
ANCHORS = np.array([[0, 0], [FIELD, 0], [0, FIELD], [FIELD, FIELD]], float)

def rssi(d, n=N_TRUE, p0=P0, sigma=SIGMA, rng=None):
    """Log-distance model with log-normal shadowing: P0 - 10 n log10(d/d0) + N(0, sigma^2)."""
    d = np.maximum(d, 0.5)
    noise = rng.normal(0, sigma, np.shape(d)) if (rng is not None and sigma > 0) else 0.0
    return p0 - 10 * n * np.log10(d / D0) + noise

# ---------------- Task 1: calibration ----------------
def make_calibration_data(m=200, seed=1):
    rng = np.random.default_rng(seed)
    d = rng.uniform(1, 60, m)
    return d, rssi(d, rng=rng)

def fit_path_loss(d, r):
    """Linear regression r = P0 - 10 n * log10(d). Returns (n_hat, p0_hat, sigma_hat)."""
    x = 10 * np.log10(d / D0)
    A = np.column_stack([np.ones_like(x), -x])
    (p0, n), *_ = np.linalg.lstsq(A, r, rcond=None)
    resid = r - A @ np.array([p0, n])
    return n, p0, resid.std(ddof=2)

# ---------------- Task 2: localisation from anchors ----------------
def rssi_to_distance(r, n, p0=P0):
    return D0 * 10 ** ((p0 - r) / (10 * n))

def locate(r, n, anchors=ANCHORS, iters=30):
    """Gauss-Newton least squares on  sum_i (|x - a_i| - d_i)^2."""
    d = rssi_to_distance(r, n)
    x = anchors.mean(axis=0).copy()
    for _ in range(iters):
        diff = x - anchors
        rng_ = np.maximum(np.linalg.norm(diff, axis=1), 1e-6)
        J = diff / rng_[:, None]
        res = rng_ - d
        step, *_ = np.linalg.lstsq(J, -res, rcond=None)
        x = x + step
        if np.linalg.norm(step) < 1e-4:
            break
    return np.clip(x, 0, FIELD)

def localisation_error(sigma, n_assumed, trials=300, seed=2, K=1):
    """K = number of RSSI samples averaged (in dB) per anchor before inversion."""
    rng = np.random.default_rng(seed)
    errs = []
    for _ in range(trials):
        dd = np.linalg.norm(ANCHORS - SRC, axis=1)
        r = np.mean([rssi(dd, sigma=sigma, rng=rng) for _ in range(K)], axis=0)
        errs.append(np.linalg.norm(locate(r, n_assumed) - SRC))
    return float(np.mean(errs)), float(np.median(errs))

# ---------------- Task 3: swarm gradient search ----------------
def run_swarm(N, R, steps=150, step_len=2.0, offs=1.0, sigma=6.0, seed=0, momentum=0.7):
    """N agents; each measures RSSI at 4 points (f,r,b,l) `offs` metres away and forms a gradient.
    R = communication radius: an agent averages the gradients of all agents within R (R=0: no sharing).
    Returns the final distance of every agent to the source (m)."""
    rng = np.random.default_rng(seed)
    pos = rng.uniform(0, FIELD, (N, 2))
    dirs = np.zeros((N, 2))
    ex, ey = np.array([offs, 0.0]), np.array([0.0, offs])
    for t in range(steps):
        g = np.zeros((N, 2))
        for i in range(N):
            g[i, 0] = rssi(np.linalg.norm(pos[i] + ex - SRC), sigma=sigma, rng=rng) - rssi(np.linalg.norm(pos[i] - ex - SRC), sigma=sigma, rng=rng)
            g[i, 1] = rssi(np.linalg.norm(pos[i] + ey - SRC), sigma=sigma, rng=rng) - rssi(np.linalg.norm(pos[i] - ey - SRC), sigma=sigma, rng=rng)
        if R > 0:
            g2 = np.zeros_like(g)
            for i in range(N):
                nb = np.linalg.norm(pos - pos[i], axis=1) <= R
                g2[i] = g[nb].mean(axis=0)
            g = g2
        norm = np.linalg.norm(g, axis=1, keepdims=True)
        unit = g / np.maximum(norm, 1e-9)
        dirs = momentum * dirs + (1 - momentum) * unit
        dn = np.linalg.norm(dirs, axis=1, keepdims=True)
        pos = np.clip(pos + step_len * dirs / np.maximum(dn, 1e-9), 0, FIELD)
    return np.linalg.norm(pos - SRC, axis=1)

def swarm_stats(N, R, seeds=20, tol=8.0, **kw):
    """Fraction of agents ending within `tol` metres of the source, and median final distance."""
    d = np.concatenate([run_swarm(N, R, seed=s, **kw) for s in range(seeds)])
    return float((d < tol).mean()), float(np.median(d))

if __name__ == "__main__":
    d, r = make_calibration_data()
    print("T1 fit n,p0,sigma:", [round(v, 2) for v in fit_path_loss(d, r)])
    print("T2 error mean/median (m):")
    for s in (0, 3, 6, 9):
        for na in (2.0, 2.7, 3.5):
            print("  sigma", s, "n_assumed", na, [round(v, 1) for v in localisation_error(s, na)])
    print("T2b averaging K samples, n correct:")
    for sg in (3, 6):
        for K in (1, 4, 16, 64):
            print("  sigma", sg, "K", K, [round(v, 1) for v in localisation_error(sg, 2.7, K=K)])
    print("T3 fraction of agents within 8 m / median final distance (m), sigma=6, 150 steps:")
    for N in (1, 5, 10, 20):
        for R in (0, 15, 40):
            print("  N", N, "R", R, [round(v, 2) for v in swarm_stats(N, R)])
