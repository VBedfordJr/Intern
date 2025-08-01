from __future__ import annotations
import math, json, hashlib, pickle, time
from contextlib import suppress
from pathlib import Path
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from typing import Tuple
import numpy as np
import scipy.integrate as si
import fields

# ─────────────────────────── physical defaults ──────────────────────────────
DEFAULT_Q   : float = 1.0
DEFAULT_M   : float = 1.0
DEFAULT_B0  : float = 1.0
DEFAULT_MU0 : float = 1.0
TWOPI       : float = 2.0 * math.pi

# ─────────────────────── Hamiltonian flow RHS (dynamics) ────────────────────

def update(_, y, *, gauge: str = "landau", q: float = DEFAULT_Q,
           m_p: float = DEFAULT_M, B0: float = DEFAULT_B0,
           R0: float | None = None, Ip: float | None = None,
           mu0: float = DEFAULT_MU0, RM: float = 20.0,
           L: float = 1.0):
    x, y_, z, px, py, pz = y
    Ax, Ay, Az = fields.A_vec((x, y_, z), gauge=gauge,
                               B0=B0, R0=R0, Ip=Ip, mu0=mu0,
                               RM=RM, L=L)
    p_mech = np.array([px - q * Ax, py - q * Ay, pz - q * Az])
    v      = p_mech / m_p                              # velocity
    dA     = fields.grad_A((x, y_, z), gauge=gauge,
                            B0=B0, R0=R0, Ip=Ip, mu0=mu0,
                            RM=RM, L=L)
    dp     = (q / m_p) * (p_mech @ dA)                # Lorentz force (∇A)
    return np.array([*v, *dp])

# ───────────────────────────── orbit integrator ─────────────────────────────

def get_orbit(state, *, t_points: int = 256,
              t_span: Tuple[float, float] = (0.0, TWOPI),
              gauge: str = "landau", q: float = DEFAULT_Q,
              m_p: float = DEFAULT_M, B0: float = DEFAULT_B0,
              R0: float | None = None, Ip: float | None = None,
              mu0: float = DEFAULT_MU0, ra: float | None = None,
              RM: float = 20.0, L: float = 1.0,
              update_fn=None, **ivp_kw):
    """Integrate a *single* orbit and return coordinates as (1,6,T)."""
    ivp_kw.setdefault("rtol", 1e-10)
    ivp_kw.setdefault("atol", 1e-12)
    t_eval = np.linspace(*t_span, t_points)
    state  = np.asarray(state, dtype=float)
    rhs    = (update_fn if update_fn is not None else
               lambda t, y: update(t, y, gauge=gauge, q=q, m_p=m_p,
                                     B0=B0, R0=R0, Ip=Ip, mu0=mu0,
                                     RM=RM, L=L))
    sol    = si.solve_ivp(rhs, t_span, state.flatten(), t_eval=t_eval, **ivp_kw)
    return sol.y.reshape(1, 6, t_points), {"t_eval": t_eval, "gauge": gauge}

# ─────────────────────── initial‑state sampler ─────────────────────────────

def random_config(*, R_max: float = 1.5, z_max: float = 1.0,
                  p_mech_max: float = 3.0, ra: float | None = None,
                  gauge: str = "landau", R0: float | None = None,
                  rng=np.random, q: float = 1.602176634e-19,
                  Ip: float | None = None, mu0: float = 1.256637062e-6,
                  B0: float = 1.0, RM: float = 20.0, L: float = 1.0):
    """Return one canonical‑momentum initial state `[x,y,z,px,py,pz]`."""
    if gauge == "tokamak":
        if R0 is None or Ip is None or ra is None:
            raise ValueError("tokamak gauge requires R0, Ip and ra")
        u1, u2, u3 = rng.random(3)
        theta = 2.0 * math.pi * u1
        phi   = 2.0 * math.pi * u2
        r_c   = ra * math.sqrt(u3)
        xc    = r_c * math.cos(theta)
        z     = r_c * math.sin(theta)
        R     = R0 + xc
        x, y  = R * math.cos(phi), R * math.sin(phi)
        Ax, Ay, Az = fields.A_vec((x, y, z), gauge=gauge,
                                   B0=B0, R0=R0, Ip=Ip, mu0=mu0,
                                   RM=RM, L=L)
    else:
        r   = R_max * math.sqrt(rng.random())
        phi = 2.0 * math.tau * rng.random()
        x, y = r * math.cos(phi), r * math.sin(phi)
        z    = (2.0 * rng.random() - 1.0) * z_max
        Ax, Ay, Az = fields.A_vec((x, y, z), gauge=gauge, B0=B0,
                                   RM=RM, L=L)

    p_mech       = (2.0 * rng.random(3) - 1.0) * p_mech_max
    p_magnetic   = q * np.array([Ax, Ay, Az])
    p_canonical  = p_mech + p_magnetic
    return np.array([[x, y, z, *p_canonical]])

# ───────────────── worker for parallel sampling ─────────────────────────────

def _orbit_worker(args):
    (seed, timesteps, t_span, gauge, q, m_p, B0, R0, Ip, mu0,
     R_max, z_max, p_mech_max, ra, RM, L) = args

    rng = np.random.default_rng(seed)
    st, = random_config(rng=rng, gauge=gauge, R0=R0, Ip=Ip, mu0=mu0, q=q,
                        B0=B0, R_max=R_max, z_max=z_max,
                        p_mech_max=p_mech_max, ra=ra,
                        RM=RM, L=L)

    orb, _ = get_orbit(st, t_points=timesteps, t_span=t_span, gauge=gauge,
                       q=q, m_p=m_p, B0=B0, R0=R0, Ip=Ip, mu0=mu0,
                       RM=RM, L=L)

    batch  = orb.transpose(2, 0, 1).reshape(-1, 6)
    deriv  = np.stack([update(None, row, gauge=gauge, q=q, m_p=m_p,
                              B0=B0, R0=R0, Ip=Ip, mu0=mu0,
                              RM=RM, L=L)
                      for row in batch])

    # Return raw, unscaled data
    return batch, deriv

# ───────────────────── dataset generation helpers ──────────────────────────

def sample_orbits(*, timesteps: int = 5000, trials: int = 5000,
                  t_span: Tuple[float, float] = (0.0, 4e-7),
                  gauge: str = "landau", q: float = DEFAULT_Q,
                  m_p: float = DEFAULT_M, B0: float = DEFAULT_B0,
                  R0: float | None = None, Ip: float | None = None,
                  mu0: float = DEFAULT_MU0, R_max: float = 1.5,
                  z_max: float = 1.0, p_mech_max: float = 3.0,
                  ra: float | None = None, rng_seed: int = 0,
                  RM: float = 20.0, L: float = 1.0):
    """Parallel sampling of *trials* random initial states."""
    arg_template = (timesteps, t_span, gauge, q, m_p, B0, R0, Ip, mu0,
                    R_max, z_max, p_mech_max, ra, RM, L)
    worker_args  = [(rng_seed + i, *arg_template) for i in range(trials)]

    coords_list, dcoords_list = [], []
    with ProcessPoolExecutor(max_workers=mp.cpu_count()) as pool:
        for c, d in pool.map(_orbit_worker, worker_args, chunksize=1):
            coords_list.append(c)
            dcoords_list.append(d)

    # Combine and scale
    coords = np.concatenate(coords_list)
    dcoords = np.concatenate(dcoords_list)

    # Compute standardization statistics (mean and std)
    coords_mean = coords.mean(axis=0, dtype=np.float64).astype(np.float32)
    coords_std = coords.std(axis=0, dtype=np.float64).astype(np.float32)
    dcoords_mean = dcoords.mean(axis=0, dtype=np.float64).astype(np.float32)
    dcoords_std = dcoords.std(axis=0, dtype=np.float64).astype(np.float32)

    # Avoid division by zero
    coords_std[coords_std == 0] = 1.0
    dcoords_std[dcoords_std == 0] = 1.0

    scales = dict(
        coords_mean=coords_mean,
        coords_std=coords_std,
        dcoords_mean=dcoords_mean,
        dcoords_std=dcoords_std,
    )

    # Apply standardization
    scaled_coords = (coords - coords_mean) / coords_std
    scaled_dcoords = (dcoords - dcoords_mean) / dcoords_std

    return scaled_coords, scaled_dcoords, scales


def make_dataset(*, test_split: float = 0.2, **kw):
    coords, dcoords, scales = sample_orbits(**kw)
    pivot = int(coords.shape[0] * (1 - test_split))
    # first `pivot` samples → training, rest → test
    return dict(coords=coords[:pivot], dcoords=dcoords[:pivot],
                test_coords=coords[pivot:], test_dcoords=dcoords[pivot:],
                scales=scales)

# ───────────────────────────── cache helpers ────────────────────────────────

def _fingerprint(*, gauge, q, m_p, B0, R0, Ip, mu0, extra: dict) -> str:
    """Return a short deterministic hash of every dataset‑influencing arg."""
    payload = dict(gauge=gauge, q=q, m_p=m_p, B0=B0, R0=R0, Ip=Ip, mu0=mu0)
    payload.update(extra)
    blob = json.dumps(payload, sort_keys=True, default=str).encode()
    return hashlib.md5(blob).hexdigest()[:10]

# ─────────────────────────── public cache loader ───────────────────────────

def get_dataset(experiment_name, save_dir, *, gauge: str = "landau",
                q: float = DEFAULT_Q, m_p: float = DEFAULT_M,
                B0: float = DEFAULT_B0, R0: float | None = None,
                Ip: float | None = None, mu0: float = DEFAULT_MU0, **kw):
    """Load or build‑once‑then‑pickle an orbit dataset.

    All remaining keyword arguments are forwarded to :func:`sample_orbits` and
    therefore influence the fingerprint.
    """
    sig  = _fingerprint(gauge=gauge, q=q, m_p=m_p, B0=B0, R0=R0,
                        Ip=Ip, mu0=mu0, extra=kw)
    path = Path(save_dir) / f"{experiment_name}-orbits-{sig}.pkl"
    lock = path.with_suffix(path.suffix + '.lock')

    # Fast path: pickled dataset exists -------------------------------------
    if path.exists():
        print(f"Loaded dataset → {path}")
        with path.open('rb') as fh:
            return pickle.load(fh)

    # Acquire a cheap lock to guard concurrent builders ---------------------
    try:
        lock.touch(exist_ok=False)
    except FileExistsError:
        # Another process owns the lock – wait until pickle appears
        print(f"Waiting for dataset build → {path}")
        while not path.exists():
            time.sleep(1)
        with path.open('rb') as fh:
            return pickle.load(fh)

    # We own the lock – build once -----------------------------------------
    print(f"Building dataset → {path}")
    try:
        data = make_dataset(gauge=gauge, q=q, m_p=m_p, B0=B0, R0=R0,
                             Ip=Ip, mu0=mu0, **kw)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('wb') as fh:
            pickle.dump(data, fh, protocol=pickle.HIGHEST_PROTOCOL)
    finally:
        with suppress(FileNotFoundError):
            lock.unlink()

    return data
