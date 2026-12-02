"""
Lab: RSSI Localisation and Swarm Source Search
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")                      # save figures to files, no window needed
import matplotlib.pyplot as plt


# =====================================================================
# 0. SETTINGS
# =====================================================================
P0 = -40.0                     # RSSI at the reference distance (dBm)
D0 = 1.0                       # reference distance (m)
N_TRUE = 2.7                   # true path-loss exponent (used only to simulate)
FIELD = 100.0                  # side of the square field (m)
SOURCE = np.array([70.0, 60.0])            # true source position (m)
ANCHORS = np.array([[0, 0], [FIELD, 0], [0, FIELD], [FIELD, FIELD]], float)

CSV_FILE = "calibration_data.csv"
FIG_DIR = "figures"


# =====================================================================
# 1. RADIO MODEL
# =====================================================================
def rssi(d, n=N_TRUE, p0=P0, sigma=0.0, rng=None):
    """RSSI(d) = P0 - 10 n log10(d/d0) + noise,  noise ~ Normal(0, sigma) in dB.

    `d` may be a single number or an array. Every element gets its own noise.
    """
    d = np.maximum(d, 0.5)                 # avoid log(0) when an agent sits on the source
    clean = p0 - 10 * n * np.log10(d / D0)
    if rng is None or sigma == 0:
        return clean
    return clean + rng.normal(0, sigma, np.shape(d))


def rssi_to_distance(r, n, p0=P0):
    """Invert the model:  d = d0 * 10^((P0 - RSSI) / (10 n))."""
    return D0 * 10 ** ((p0 - r) / (10 * n))


# =====================================================================
# 2. TASK 1 - CALIBRATION
# =====================================================================
def load_calibration(path=CSV_FILE):
    """Read the CSV and return (distance array, rssi array)."""
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    return data[:, 0], data[:, 1]


def fit_path_loss(d, r):
    """Ordinary least squares on  RSSI = P0 - n * x,  with x = 10 log10(d/d0).

    Returns (n_hat, p0_hat, sigma_hat).
    """
    x = 10 * np.log10(d / D0)
    A = np.column_stack([np.ones_like(x), -x])   # columns: [1, -x]  ->  unknowns [P0, n]
    (p0_hat, n_hat), *_ = np.linalg.lstsq(A, r, rcond=None)
    residuals = r - (p0_hat - n_hat * x)
    sigma_hat = residuals.std(ddof=2)              # 2 parameters were fitted
    return n_hat, p0_hat, sigma_hat


def task1():
    print("\n================ TASK 1: calibration ================")
    d, r = load_calibration()
    x = 10 * np.log10(d / D0)

    # --- fit on all points ---
    n_hat, p0_hat, sigma_hat = fit_path_loss(d, r)
    print(f"  n_hat     = {n_hat:6.2f}")
    print(f"  P0_hat    = {p0_hat:6.2f} dBm")
    print(f"  sigma_hat = {sigma_hat:6.2f} dB")

    # --- extension: 50 closest vs 50 farthest points ---
    order = np.argsort(d)
    print("  Extension (subset fits):")
    for name, idx in [("50 closest ", order[:50]), ("50 farthest", order[-50:])]:
        n_s, p0_s, s_s = fit_path_loss(d[idx], r[idx])
        print(f"    {name}: n = {n_s:5.2f}  P0 = {p0_s:6.2f}  sigma = {s_s:4.2f}")

    # --- figure: data, fitted line, +-sigma band ---
    xs = np.linspace(x.min(), x.max(), 100)
    fit = p0_hat - n_hat * xs
    plt.figure(figsize=(7, 4.5))
    plt.scatter(x, r, s=12, alpha=0.6, label="measurements")
    plt.plot(xs, fit, "r", label=f"fit: n={n_hat:.2f}, P0={p0_hat:.1f} dBm")
    plt.fill_between(xs, fit - sigma_hat, fit + sigma_hat, color="r", alpha=0.15,
                     label=f"±σ̂ = ±{sigma_hat:.2f} dB")
    plt.xlabel("x = 10·log10(d / d0)  (dB)")
    plt.ylabel("RSSI (dBm)")
    plt.title("Task 1: path-loss calibration")
    plt.legend()
    plt.grid(alpha=0.3)
    save("task1_calibration.png")

    return n_hat, p0_hat, sigma_hat


# =====================================================================
# 3. TASK 2 - LOCALISATION FROM FOUR ANCHORS
# =====================================================================
def locate(r, n, anchors=ANCHORS, iters=30):
    """Find x minimising  sum_i (|x - a_i| - d_i)^2  by Gauss-Newton."""
    d_est = rssi_to_distance(r, n)
    x = anchors.mean(axis=0).copy()                # start in the middle of the anchors

    for _ in range(iters):
        diff = x - anchors                         # vectors anchor -> x, shape (4, 2)
        ranges = np.maximum(np.linalg.norm(diff, axis=1), 1e-6)
        J = diff / ranges[:, None]                 # Jacobian rows: unit vectors
        res = ranges - d_est                       # residuals
        step, *_ = np.linalg.lstsq(J, -res, rcond=None)   # solve J * step = -res
        x = x + step
        if np.linalg.norm(step) < 1e-4:            # converged
            break

    return np.clip(x, 0, FIELD)


def localisation_error(sigma, n_assumed, trials=300, seed=2, K=1):
    """Mean and median position error (m) over random noise trials.

    K = number of RSSI readings averaged (in dB) per anchor.
    """
    rng = np.random.default_rng(seed)
    true_dist = np.linalg.norm(ANCHORS - SOURCE, axis=1)
    errors = []
    for _ in range(trials):
        readings = rssi(np.tile(true_dist, (K, 1)), sigma=sigma, rng=rng)  # shape (K, 4)
        r = readings.mean(axis=0)
        errors.append(np.linalg.norm(locate(r, n_assumed) - SOURCE))
    return float(np.mean(errors)), float(np.median(errors))


def task2():
    print("\n================ TASK 2: localisation ================")

    # --- step 2: noise-free sanity check ---
    err, _ = localisation_error(sigma=0, n_assumed=N_TRUE, trials=1)
    status = "OK" if err < 0.1 else "FAILED - debug before continuing"
    print(f"  Noise-free check: error = {err:.4f} m  -> {status}")

    # --- steps 3-4: wrong exponent table ---
    sigmas = [0, 3, 6, 9]
    n_values = [2.0, 2.7, 3.5]
    print("  Error mean / median (m):")
    print("  sigma | " + " | ".join(f"n = {n:<12}" for n in n_values))
    for s in sigmas:
        cells = []
        for n in n_values:
            mean, med = localisation_error(s, n)
            cells.append(f"{mean:5.1f} / {med:5.1f}")
        print(f"  {s:5} | " + " | ".join(f"{c:<16}" for c in cells))

    # --- step 5: averaging K readings ---
    Ks = [1, 4, 16, 64]
    plt.figure(figsize=(6, 4.5))
    print("  Averaging (n = 2.7), mean error (m):")
    for s in [3, 6]:
        means = [localisation_error(s, N_TRUE, K=K)[0] for K in Ks]
        slope = np.polyfit(np.log10(Ks), np.log10(means), 1)[0]
        print(f"    sigma = {s}: " + ", ".join(f"K={K}: {m:.2f}" for K, m in zip(Ks, means))
              + f"   (log-log slope = {slope:.2f}, expected -0.5)")
        plt.loglog(Ks, means, "o-", label=f"σ = {s} dB (slope {slope:.2f})")
    # reference line with slope -1/2
    ref = np.array(Ks, float)
    plt.loglog(ref, means[0] * (ref / ref[0]) ** -0.5, "k--", alpha=0.5, label="slope −0.5")
    plt.xlabel("K, readings averaged per anchor")
    plt.ylabel("mean localisation error (m)")
    plt.title("Task 2: error vs number of averaged readings")
    plt.legend()
    plt.grid(alpha=0.3, which="both")
    save("task2_averaging.png")


# =====================================================================
# 4. TASK 3 - SWARM GRADIENT SEARCH
# =====================================================================
def sense_gradient(pos, offs, sigma, rng):
    """Gradient estimate for every agent from its four sensors.

    pos: (N, 2) agent positions.  Each of the 4 readings has its own noise.
        g_x = RSSI(front) - RSSI(back)      front/back  = pos +- (offs, 0)
        g_y = RSSI(right) - RSSI(left)      right/left  = pos +- (0, offs)
    """
    def reading(points):
        return rssi(np.linalg.norm(points - SOURCE, axis=1), sigma=sigma, rng=rng)

    ex = np.array([offs, 0.0])
    ey = np.array([0.0, offs])
    gx = reading(pos + ex) - reading(pos - ex)
    gy = reading(pos + ey) - reading(pos - ey)
    return np.column_stack([gx, gy])


def share_gradient(g, pos, R):
    """Each agent replaces its gradient by the mean over all agents within R (itself included).

    R = 0 means no sharing, so g is returned unchanged.
    """
    if R <= 0:
        return g
    # distance between every pair of agents, shape (N, N)
    pair_dist = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=2)
    neighbours = pair_dist <= R                    # boolean matrix, diagonal is True
    return (neighbours @ g) / neighbours.sum(axis=1, keepdims=True)


def unit(v):
    """Normalise each row of v to length 1 (rows of zeros stay zero)."""
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)


def run_swarm(N, R, steps=150, step_len=2.0, offs=1.0, sigma=6.0, seed=0,
              momentum=0.7, keep_history=False):
    """Simulate N agents. Returns final distance of each agent to the source (m).

    If keep_history=True, also returns the positions at every step, shape (steps+1, N, 2).
    """
    rng = np.random.default_rng(seed)
    pos = rng.uniform(0, FIELD, (N, 2))
    direction = np.zeros((N, 2))
    history = [pos.copy()]

    for _ in range(steps):
        g = sense_gradient(pos, offs, sigma, rng)          # 1. sense
        g = share_gradient(g, pos, R)                      # 2. share with neighbours
        direction = momentum * direction + (1 - momentum) * unit(g)   # 3. smooth
        pos = np.clip(pos + step_len * unit(direction), 0, FIELD)      # 4. move
        if keep_history:
            history.append(pos.copy())

    final_dist = np.linalg.norm(pos - SOURCE, axis=1)
    if keep_history:
        return final_dist, np.array(history)
    return final_dist


def swarm_stats(N, R, seeds=20, tol=8.0, **kw):
    """Fraction of agents within `tol` m of the source, and median final distance."""
    d = np.concatenate([run_swarm(N, R, seed=s, **kw) for s in range(seeds)])
    return float((d < tol).mean()), float(np.median(d))


def mean_distance_curve(N, R, seeds=20, **kw):
    """Mean distance to the source at each iteration, averaged over agents and seeds."""
    curves = []
    for s in range(seeds):
        _, hist = run_swarm(N, R, seed=s, keep_history=True, **kw)
        curves.append(np.linalg.norm(hist - SOURCE, axis=2).mean(axis=1))
    return np.mean(curves, axis=0)


PATH_NS = [1, 5, 10, 20]       # swarm sizes whose paths are plotted
PATH_R = 15                    # sharing radius for those plots (m); a lone robot has no one to share with
TOL = 8.0                      # "reached the source" = closer than this (m)


def plot_robot_paths(ax, N, R, seed=0, label_robots=True):
    """Draw the path of every robot of one swarm run on `ax`. Returns final distances (m)."""
    final, hist = run_swarm(N, R, seed=seed, keep_history=True)
    cmap = plt.cm.tab10 if N <= 10 else plt.cm.tab20
    colors = cmap(np.arange(N) % cmap.N)
    lw, ms = (1.0, 6) if N <= 5 else (0.8, 5)
    for i in range(N):
        label = f"robot {i + 1} ({final[i]:.1f} m)" if label_robots else None
        ax.plot(hist[:, i, 0], hist[:, i, 1], "-", lw=lw, color=colors[i], label=label)
        ax.plot(*hist[0, i], "o", ms=ms, color=colors[i], mec="k", clip_on=False, zorder=4)
        ax.plot(*hist[-1, i], "s", ms=ms, color=colors[i], mec="k", clip_on=False, zorder=4)
    ax.plot([], [], "o", color="w", mec="k", label="start")
    ax.plot([], [], "s", color="w", mec="k", label="end")
    ax.plot(*SOURCE, "r*", ms=15, zorder=5, label="source")
    ax.set_xlim(0, FIELD); ax.set_ylim(0, FIELD)
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    ax.grid(alpha=0.3); ax.set_aspect("equal")
    return final


def swarm_label(N, R):
    return "1 robot (alone)" if N == 1 else f"{N} robots, R = {R} m"


def task3():
    print("\n================ TASK 3: swarm search ================")

    # --- step 1: robot paths for N = 1, 5, 10, 20 (one figure each) ---
    for N in PATH_NS:
        R = PATH_R if N > 1 else 0
        plt.figure(figsize=(8, 6))
        final = plot_robot_paths(plt.gca(), N, R)
        print(f"  {swarm_label(N, R)} (seed 0): {(final < TOL).sum()}/{N} end within "
              f"{TOL:.0f} m, median final distance {np.median(final):.1f} m")
        plt.title(f"Task 3: {swarm_label(N, R)}, σ = 6 dB")
        plt.legend(fontsize=8 if N <= 10 else 7, loc="upper left", bbox_to_anchor=(1.02, 1))
        save(f"Task3_{N}_robot{'s' if N > 1 else ''}.png")

    # --- step 1b: the four swarm sizes side by side ---
    fig, axes = plt.subplots(2, 2, figsize=(11, 11))
    for ax, N in zip(axes.flat, PATH_NS):
        R = PATH_R if N > 1 else 0
        final = plot_robot_paths(ax, N, R, label_robots=False)
        ax.set_title(f"{swarm_label(N, R)}: {(final < TOL).sum()}/{N} within {TOL:.0f} m")
    axes.flat[0].legend(fontsize=9, loc="best")
    fig.suptitle("Task 3: robot paths for different swarm sizes, σ = 6 dB", fontsize=14)
    save("Task3_comparison.png")

    # --- step 2: R = 0 must equal "no sharing" ---
    g = np.random.default_rng(0).normal(size=(5, 2))
    p = np.random.default_rng(1).uniform(0, FIELD, (5, 2))
    print("  Check R=0 leaves gradients unchanged:", np.allclose(share_gradient(g, p, 0), g))

    # --- step 3: table ---
    Ns, Rs = [1, 5, 10, 20], [0, 15, 40]
    results = {}
    print("  Fraction within 8 m / median final distance (m):")
    print("   N  | " + " | ".join(f"R = {R:<11}" for R in Rs))
    for N in Ns:
        cells = []
        for R in Rs:
            frac, med = swarm_stats(N, R)
            results[(N, R)] = (frac, med)
            cells.append(f"{frac:4.2f} / {med:5.1f}")
        print(f"  {N:3} | " + " | ".join(f"{c:<15}" for c in cells))

    # --- step 4: best (N, R) vs a single agent ---
    best = max((k for k in results if k[0] > 1), key=lambda k: (results[k][0], -results[k][1]))
    print(f"  Best setting: N = {best[0]}, R = {best[1]}")
    plt.figure(figsize=(7, 4.5))
    plt.plot(mean_distance_curve(1, 0), label="N = 1 (alone)")
    plt.plot(mean_distance_curve(*best), label=f"N = {best[0]}, R = {best[1]} m")
    plt.xlabel("iteration"); plt.ylabel("mean distance to source (m)")
    plt.title("Task 3: convergence, 20 random starts")
    plt.legend(); plt.grid(alpha=0.3)
    save("task3_convergence.png")


# =====================================================================
# 5. TASK 4 EXPERIMENT
# =====================================================================
# Pick ONE option. Each one sweeps one keyword argument of run_swarm.
EXPERIMENTS = {
    "A": ("sigma",    [2, 4, 6, 9, 12],         "noise σ (dB)"),
    "B": ("offs",     [0.25, 0.5, 1, 2, 4],     "sensor offset δ (m)"),
    "C": ("momentum", [0, 0.5, 0.7, 0.9],       "momentum β"),
}
OPTION = "A"
HYPOTHESIS = "Write your hypothesis here BEFORE running."
SWARM_SETTINGS = [(1, 0), (10, 15)]          # (N, R) pairs to compare


def task4(option=OPTION):
    print(f"\n================ TASK 4: option {option} ================")
    print("  Hypothesis:", HYPOTHESIS)
    param, values, label = EXPERIMENTS[option]

    plt.figure(figsize=(7, 4.5))
    for N, R in SWARM_SETTINGS:
        fractions = []
        for v in values:
            frac, med = swarm_stats(N, R, seeds=20, **{param: v})
            fractions.append(frac)
            print(f"  N={N:2} R={R:2}  {param}={v:<5}  fraction={frac:4.2f}  median={med:5.1f} m")
        plt.plot(values, fractions, "o-", label=f"N = {N}, R = {R} m")
    plt.xlabel(label)
    plt.ylabel("fraction of agents within 8 m")
    plt.ylim(0, 1.05)
    plt.title(f"Task 4 option {option}: 20 random starts per point")
    plt.legend(); plt.grid(alpha=0.3)
    save(f"task4_option{option}.png")


# =====================================================================
# 6. HELPERS AND MAIN
# =====================================================================
def save(filename):
    os.makedirs(FIG_DIR, exist_ok=True)
    path = os.path.join(FIG_DIR, filename)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  [saved {path}]")


def main():
    task1()
    task2()
    task3()
    task4()


if __name__ == "__main__":
    main()