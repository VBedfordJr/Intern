from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import torch
import time
from mpl_toolkits.mplot3d import Axes3D
from nn_models import MLP
from hnn       import HNN
from data      import get_orbit
import fields
from utils     import from_pickle

# ───────────────────────────── setup ──────────────────────────────
DEVICE   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
FIGS_DIR = "figs"

# figure formatting constants
LABEL_FONTSIZE = 12
TICK_FONTSIZE  = 10
STANDALONE_LW  = 1.5

# ──────────────────────────── CLI ─────────────────────────────────
def cli() -> argparse.Namespace:
    p = argparse.ArgumentParser("Analyze constant-B / tokamak / mirror runs")

    # network hyper-params (must match training)
    p.add_argument("--hidden_dim",  type=int,   default=200)
    p.add_argument("--n_layers",   type=int,   default=2,
                   help="number of hidden layers in the MLP")
    p.add_argument("--learn_rate",  type=float, default=5e-4)
    p.add_argument("--batch_size",  type=int,   default=600)
    p.add_argument("--nonlinearity",           default="tanh")
    p.add_argument("--total_steps", type=int,   default=10_000)

    # geometry / gauge
    p.add_argument("--gauge",
                   choices=["landau", "symmetric", "helical", "tokamak", "mirror"],
                   default="landau")
    p.add_argument("--ra",    type=float, default=None,
                   help="minor radius for tokamak geometry [m]")

    # physics
    p.add_argument("--charge",      type=float, default=1.0)
    p.add_argument("--mass",        type=float, default=1.0)
    p.add_argument("--B0",          type=float, default=1.0)
    p.add_argument("--R0",          type=float, default=None)
    p.add_argument("--Ip",          type=float, default=None)
    p.add_argument("--mu0",         type=float, default=1.0)
    p.add_argument("--p_mech_max",  type=float, default=3.0e-3)

    # mirror-field parameters (only used for gauge=mirror)
    p.add_argument("--RM",          type=float, default=20.0,
                   help="mirror ratio")
    p.add_argument("--L",           type=float, default=1.0,
                   help="mirror half-length L (m)")

    # integration
    p.add_argument("--t_start",        type=float, default=0.0)
    p.add_argument("--t_end",          type=float, default=2e-7)
    p.add_argument("--n_time_points",  type=int,   default=5_000)

    # miscellany
    p.add_argument("--input_dim",   type=int, default=6)
    p.add_argument("--field_type",  default="solenoidal")
    p.add_argument("--name",        default="Bfield")
    p.add_argument("--save_dir",    default=FIGS_DIR)
    p.add_argument("--fig_dir",     default=FIGS_DIR)
    p.add_argument("--n_ring",      type=int,  default=1,
                   help="number of gyro-phases for initial ring")
    p.add_argument("--split_plots", action="store_true",
                   help="save each subplot as its own PNG")
    return p.parse_args()

A = cli()

PARAM_STR = (
    f"h={A.hidden_dim} L={A.n_layers}  lr={A.learn_rate:g}\n"
    f"bs={A.batch_size}  nl={A.nonlinearity}\n"
    f"steps={A.total_steps}  g={A.gauge}"
)

# ───────────────────── helper utilities ──────────────────────────
def tag(baseline: bool) -> str:
    core = "baseline" if baseline else "hnn"
    return (
        f"{core}-h{A.hidden_dim}-L{A.n_layers}-lr{A.learn_rate:g}"
        f"-bs{A.batch_size}-{A.nonlinearity}"
        f"-steps{A.total_steps}-g{A.gauge}"
    )

def load_core(baseline: bool = False) -> Tuple[HNN, dict]:
    """Load a model and its corresponding training scales."""
    out_dim = A.input_dim if baseline else 2
    net = MLP(A.input_dim, A.hidden_dim, out_dim,
              A.nonlinearity, n_layers=A.n_layers)
    mdl = HNN(A.input_dim, net, field_type=A.field_type, baseline=baseline)
    
    model_tag = tag(baseline)
    chk_path = f"{A.save_dir}/{A.name}-orbits-{model_tag}.tar"
    pkl_path = f"{A.save_dir}/{A.name}-orbits-{model_tag}.pkl"

    mdl.load_state_dict(torch.load(chk_path, map_location=DEVICE, weights_only=True))
    
    # Load scales from the pickle file
    saved_data = from_pickle(pkl_path)
    scales = saved_data['scales']

    return mdl.to(DEVICE).eval(), scales


class ScaledModel(torch.nn.Module):
    """Wrap core model with data-driven physical units."""
    def __init__(self, core: HNN, scales: dict):
        super().__init__()
        self.core = core
        
        # Move scales to the correct device and register as buffers
        self.register_buffer('coords_mean', torch.tensor(scales['coords_mean'], dtype=torch.float32))
        self.register_buffer('coords_std', torch.tensor(scales['coords_std'], dtype=torch.float32))
        self.register_buffer('dcoords_mean', torch.tensor(scales['dcoords_mean'], dtype=torch.float32))
        self.register_buffer('dcoords_std', torch.tensor(scales['dcoords_std'], dtype=torch.float32))

    def time_derivative(self, x_dim: torch.Tensor) -> torch.Tensor:
        """
        Takes a tensor in physical units, normalizes it, runs the model,
        and un-normalizes the output back to physical units.
        """
        # Normalize input coordinates to match training distribution
        x_hat = (x_dim - self.coords_mean) / self.coords_std
        x_hat.requires_grad_(True)
        # Get the normalized time derivative from the core model
        dx_hat = self.core.time_derivative(x_hat)
        # Un-normalize the output to get the derivative in physical units
        dx_dim = dx_hat * self.dcoords_std + self.dcoords_mean
        return dx_dim

# Load models and scales
base_core, base_scales = load_core(True)
base_model = ScaledModel(base_core, base_scales).to(DEVICE)

hnn_core, hnn_scales = load_core(False)
hnn_model = ScaledModel(hnn_core, hnn_scales).to(DEVICE)

def rhs(t: float, y_flat: np.ndarray, mdl: ScaledModel) -> np.ndarray:
    y = torch.tensor(y_flat.reshape(1, -1),
                     dtype=torch.float32,
                     device=DEVICE,
                     requires_grad=True)
    return mdl.time_derivative(y).detach().cpu().numpy().ravel()

# ------------------------------------------------------------------
# initial state helpers
def ring_states(
    n: int,
    center: tuple[float, float, float],
    Bmag: float,
    p_perp: float,
    p_par: float = 0.0,
    *,
    gauge: str,
    **field_kwargs: float,
) -> np.ndarray:
    """Return ``n`` ring states around ``center`` with given momenta."""

    phi = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    r_L = p_perp / (A.charge * Bmag)

    x0, y0, z0 = center
    x = x0 + r_L * np.cos(phi)
    y = y0 + r_L * np.sin(phi)
    z = z0 + np.zeros_like(phi)

    p_mx = -p_perp * np.sin(phi)
    p_my = p_perp * np.cos(phi)
    p_mz = p_par * np.ones_like(phi)

    Ax, Ay, Az = fields.A_vec(
        np.vstack([x, y, z]), gauge=gauge, **field_kwargs
    )
    p_can = np.column_stack(
        [p_mx + A.charge * Ax, p_my + A.charge * Ay, p_mz + A.charge * Az]
    )
    return np.column_stack([x, y, z, p_can])


# ───────────────────── initial state ─────────────────────────────
rho = 4.95e-3

if A.gauge == "tokamak" and A.R0 is not None:
    # tokamak geometry — start slightly off-axis
    x0 = A.R0 + 0.4 * (A.ra or 1.0)
    y0 = 0.0
    z0 = 0.0
    Bx, By, Bz = fields.B_vec(
        (x0, y0, z0),
        gauge="tokamak",
        B0=A.B0,
        R0=A.R0,
        Ip=A.Ip,
        mu0=A.mu0,
    )
    Bmag = np.sqrt(Bx ** 2 + By ** 2 + Bz ** 2)
    p_perp = A.charge * Bmag * rho
    p_mech = np.array([0.0, 0.0, p_perp])
    Ax, Ay, Az = fields.A_vec(
        (x0, y0, z0),
        gauge="tokamak",
        B0=A.B0,
        R0=A.R0,
        Ip=A.Ip,
        mu0=A.mu0,
    )
    p_can = p_mech + A.charge * np.array([Ax, Ay, Az])
    state0 = np.array([[x0, y0, z0, *p_can]])
else:
    # symmetric/landau/helical/mirror geometries – ring about origin
    x0 = y0 = z0 = 0.0
    Bx, By, Bz = fields.B_vec(
        (x0, y0, z0),
        gauge=A.gauge,
        B0=A.B0,
        R0=A.R0,
        Ip=A.Ip,
        mu0=A.mu0,
        RM=A.RM,
        L=A.L,
    )
    Bmag = np.sqrt(Bx ** 2 + By ** 2 + Bz ** 2)
    p_perp = A.charge * Bmag * rho
    state0 = ring_states(
        A.n_ring,
        (x0, y0, z0),
        Bmag,
        p_perp,
        p_perp,
        gauge=A.gauge,
        B0=A.B0,
        R0=A.R0,
        Ip=A.Ip,
        mu0=A.mu0,
        RM=A.RM,
        L=A.L,
    )[:1]

print(f"Initial state: {state0}")

# ─────────────────── orbit generation ────────────────────────────
common = dict(gauge=A.gauge,
              q=A.charge,
              m_p=A.mass,
              B0=A.B0,
              R0=A.R0,
              Ip=A.Ip,
              mu0=A.mu0,
              ra=A.ra,
              RM=A.RM,
              L=A.L)

start = time.time()
truth, meta = get_orbit(state0,
                        t_points=A.n_time_points,
                        t_span=(A.t_start, A.t_end),
                        **common)
print(f"Truth orbit computation took {time.time() - start:.4f} seconds")

start = time.time()
base_orb, _ = get_orbit(state0,
                        t_points=A.n_time_points,
                        t_span=(A.t_start, A.t_end),
                        update_fn=lambda t, y: rhs(t, y, base_model),
                        **common)
print(f"Base model orbit computation took {time.time() - start:.4f} seconds")

start = time.time()
hnn_orb, _  = get_orbit(state0,
                        t_points=A.n_time_points,
                        t_span=(A.t_start, A.t_end),
                        update_fn=lambda t, y: rhs(t, y, hnn_model),
                        **common)
print(f"HNN model orbit computation took {time.time() - start:.4f} seconds")


t_eval = meta["t_eval"]

# ───────────────── energy helper ─────────────────────────────────
def mech_energy(orb: np.ndarray) -> np.ndarray:
    A_comp = np.stack(fields.A_vec(orb[0, 0:3],
                                   gauge=A.gauge,
                                   B0=A.B0,
                                   R0=A.R0,
                                   Ip=A.Ip,
                                   mu0=A.mu0,
                                   RM=A.RM,
                                   L=A.L),
                      axis=0)
    vel = (orb[0, 3:6] - A.charge * A_comp) / A.mass
    return 0.5 * A.mass * np.sum(vel * vel, axis=0)

def _extent(data: np.ndarray, pad_ratio: float = 0.05) -> tuple[float, float]:
    """Return min/max limits padded by ``pad_ratio`` of the span."""
    lo, hi = float(data.min()), float(data.max())
    span = hi - lo
    pad = pad_ratio * span if span > 0.0 else pad_ratio
    return lo - pad, hi + pad

def _format_axes(ax: plt.Axes) -> None:
    """Set consistent label and tick font sizes on ``ax``."""
    ax.xaxis.label.set_fontsize(LABEL_FONTSIZE)
    ax.yaxis.label.set_fontsize(LABEL_FONTSIZE)
    if isinstance(ax, Axes3D):
        ax.zaxis.label.set_fontsize(LABEL_FONTSIZE)
    ax.tick_params(labelsize=TICK_FONTSIZE)

def _copy_axis_contents(src: plt.Axes, dst: plt.Axes, *, lw_factor: float = 1.0) -> None:
    """Clone lines/labels/limits from ``src`` into ``dst``."""
    if isinstance(src, Axes3D):
        for ln in src.lines:
            x, y, z = ln._verts3d
            dst.plot(x, y, z,
                     ls=ln.get_linestyle(),
                     lw=ln.get_linewidth() * lw_factor,
                     c=ln.get_color(),
                     marker=ln.get_marker(),
                     label=ln.get_label())
        dst.set_zlabel(src.get_zlabel())
        dst.set_zlim(*src.get_zlim())
    else:
        for ln in src.lines:
            dst.plot(ln.get_xdata(), ln.get_ydata(),
                     ls=ln.get_linestyle(),
                     lw=ln.get_linewidth() * lw_factor,
                     c=ln.get_color(),
                     marker=ln.get_marker(),
                     label=ln.get_label())
    dst.set_xlabel(src.get_xlabel(), fontsize=LABEL_FONTSIZE)
    dst.set_ylabel(src.get_ylabel(), fontsize=LABEL_FONTSIZE)
    dst.set_xlim(*src.get_xlim())
    dst.set_ylim(*src.get_ylim())
    if src.get_legend() is not None:
        dst.legend(frameon=src.legend_.get_frame_on(), loc=src.legend_._loc)
    if hasattr(src, "get_aspect") and src.get_aspect() == "equal":
        dst.set_aspect("equal", adjustable="box")
    _format_axes(dst)

def _save_subplots(fig: plt.Figure, axes: dict[str, plt.Axes], prefix: str) -> None:
    """Save copies of ``axes`` as stand-alone figures without titles."""
    if not A.split_plots:
        return
    for name, ax in axes.items():
        if isinstance(ax, Axes3D):
            new_fig = plt.figure()
            new_ax = new_fig.add_subplot(1, 1, 1, projection="3d")
        else:
            new_fig, new_ax = plt.subplots()
        _copy_axis_contents(ax, new_ax, lw_factor=STANDALONE_LW)
        if not new_ax.get_xlabel():
            new_ax.set_xlabel("time [s]")
        _format_axes(new_ax)
        new_fig.tight_layout()
        new_fig.savefig(out_dir / f"{prefix}_{name}.png",dpi=300, bbox_inches='tight')
        plt.close(new_fig)

# ─────────────────── output directory ───────────────────────────
out_dir = Path(A.fig_dir)
out_dir.mkdir(parents=True, exist_ok=True)

# ──────────────────────── plotting ──────────────────────────────
# Combined predictions figure (truth + baseline + HNN)
fig_pred = plt.figure(figsize=(11, 8))
ax_pred_xy   = fig_pred.add_subplot(2, 2, 1)
ax_pred_eng  = fig_pred.add_subplot(2, 2, 2)
ax_pred_xyz  = fig_pred.add_subplot(2, 2, 3, projection="3d")
ax_pred_zvr  = fig_pred.add_subplot(2, 2, 4)

# 2-D XY orbit
ax_pred_xy.plot(truth[0, 0], truth[0, 1], "k-",  lw=2, label="truth")
ax_pred_xy.plot(base_orb[0, 0], base_orb[0, 1], "--", lw=1.3, label="baseline")
ax_pred_xy.plot(hnn_orb[0, 0],  hnn_orb[0, 1], "-.", lw=1.3, label="HNN")
ax_pred_xy.set_aspect("equal")
ax_pred_xy.set_xlabel("x [m]"); ax_pred_xy.set_ylabel("y [m]")
ax_pred_xy.set_title("Orbit XY")
ax_pred_xy.legend()

# energy drift
for lab, orb in [("truth", truth), ("baseline", base_orb), ("HNN", hnn_orb)]:
    ax_pred_eng.plot(t_eval,
                     mech_energy(orb) - mech_energy(orb)[0],
                     label=lab)
ax_pred_eng.set_xlabel("time [s]"); ax_pred_eng.set_ylabel("ΔE [J]")
ax_pred_eng.set_title("Energy Drift")
ax_pred_eng.legend()

# 3-D orbit
ax_pred_xyz.plot(*truth[0, 0:3], "k-",  lw=2)
ax_pred_xyz.plot(*base_orb[0, 0:3], "--", lw=1.3)
ax_pred_xyz.plot(*hnn_orb[0, 0:3], "-.", lw=1.3)
ax_pred_xyz.set_xlabel("x [m]"); ax_pred_xyz.set_ylabel("y [m]"); ax_pred_xyz.set_zlabel("z [m]")
ax_pred_xyz.set_title("3-D Orbit")

# Z vs R
for lab, orb, sty in [("truth", truth, "k-"),
                      ("baseline", base_orb, "--"),
                      ("HNN", hnn_orb, "-.")]:
    R = np.sqrt(orb[0, 0]**2 + orb[0, 1]**2)
    Z = orb[0, 2]
    ax_pred_zvr.plot(R, Z, sty, lw=2 if lab == "truth" else 1.3, label=lab)
ax_pred_zvr.set_xlabel("R = √(x² + y²) [m]"); ax_pred_zvr.set_ylabel("z [m]")
ax_pred_zvr.set_title("Z vs R Orbit")
ax_pred_zvr.legend()

# constrain axes to truth extents
ax_pred_xy.set_xlim(*_extent(truth[0, 0]))
ax_pred_xy.set_ylim(*_extent(truth[0, 1]))
_truth_energy = mech_energy(truth) - mech_energy(truth)[0]
ax_pred_eng.set_xlim(t_eval[0], t_eval[-1])
ax_pred_eng.set_ylim(*_extent(_truth_energy))
ax_pred_xyz.set_xlim(*_extent(truth[0, 0]))
ax_pred_xyz.set_ylim(*_extent(truth[0, 1]))
ax_pred_xyz.set_zlim(*_extent(truth[0, 2]))
_R_truth = np.sqrt(truth[0, 0]**2 + truth[0, 1]**2)
ax_pred_zvr.set_xlim(*_extent(_R_truth))
ax_pred_zvr.set_ylim(*_extent(truth[0, 2]))

fig_pred.suptitle(f"Predictions\n{PARAM_STR}")
for ax in fig_pred.get_axes():
    _format_axes(ax)
fig_pred.tight_layout(rect=[0, 0, 1, 0.95])
fig_pred.savefig(out_dir / "predictions.png",dpi=300, bbox_inches='tight')
_save_subplots(fig_pred,
               {"xy": ax_pred_xy, "eng": ax_pred_eng,
                "xyz": ax_pred_xyz, "zvr": ax_pred_zvr},
               "predictions")
plt.close(fig_pred)

# Truth-only figure
fig_truth = plt.figure(figsize=(11, 8))
ax_truth_xy  = fig_truth.add_subplot(2, 2, 1)
ax_truth_eng = fig_truth.add_subplot(2, 2, 2)
ax_truth_xyz = fig_truth.add_subplot(2, 2, 3, projection="3d")
ax_truth_zvr = fig_truth.add_subplot(2, 2, 4)

# XY orbit
ax_truth_xy.plot(truth[0, 0], truth[0, 1], "k-", lw=2)
ax_truth_xy.set_aspect("equal")
ax_truth_xy.set_xlabel("x [m]"); ax_truth_xy.set_ylabel("y [m]")
ax_truth_xy.set_title("Orbit XY")

# energy drift
ax_truth_eng.plot(t_eval,
                  mech_energy(truth) - mech_energy(truth)[0],
                  label="truth")
ax_truth_eng.set_xlabel("time [s]"); ax_truth_eng.set_ylabel("ΔE [J]")
ax_truth_eng.set_title("Energy Drift")

# 3-D orbit
ax_truth_xyz.plot(*truth[0, 0:3], "k-", lw=2)
ax_truth_xyz.set_xlabel("x [m]"); ax_truth_xyz.set_ylabel("y [m]"); ax_truth_xyz.set_zlabel("z [m]")
ax_truth_xyz.set_title("3-D Orbit")

# Z vs R
R_truth = np.sqrt(truth[0, 0]**2 + truth[0, 1]**2)
Z_truth = truth[0, 2]
ax_truth_zvr.plot(R_truth, Z_truth, "k-", lw=2)
ax_truth_zvr.set_xlabel("R = √(x² + y²) [m]"); ax_truth_zvr.set_ylabel("z [m]")
ax_truth_zvr.set_title("Z vs R Orbit")

fig_truth.suptitle(f"Truth\n{PARAM_STR}")
for ax in fig_truth.get_axes():
    _format_axes(ax)
fig_truth.tight_layout(rect=[0, 0, 1, 0.95])
fig_truth.savefig(out_dir / "truth.png",dpi=300, bbox_inches='tight')
_save_subplots(fig_truth,
               {"xy": ax_truth_xy, "eng": ax_truth_eng,
                "xyz": ax_truth_xyz, "zvr": ax_truth_zvr},
               "truth")
plt.close(fig_truth)

# position, canonical/mechanical/magnetic momenta & velocity vs time
fig, axes = plt.subplots(3, 5,
                         figsize=(14.5, 7.8),
                         sharex=True)

styles = [("truth", truth, "k-"),
          ("baseline", base_orb, "--"),
          ("HNN", hnn_orb, "-.")]

labels_pos  = ["x [m]", "y [m]", "z [m]"]
labels_can  = [r"$p_x^{\mathrm{can}}$ [kg m/s]",  r"$p_y^{\mathrm{can}}$ [kg m/s]",  r"$p_z^{\mathrm{can}}$ [kg m/s]"]
labels_mech = [r"$p_x^{\mathrm{mech}}$ [kg m/s]", r"$p_y^{\mathrm{mech}}$ [kg m/s]", r"$p_z^{\mathrm{mech}}$ [kg m/s]"]
labels_mag  = [r"$p_x^{\mathrm{mag}}$ [kg m/s]",  r"$p_y^{\mathrm{mag}}$ [kg m/s]",  r"$p_z^{\mathrm{mag}}$ [kg m/s]"]
labels_vel  = [r"$v_x$ [m/s]", r"$v_y$ [m/s]", r"$v_z$ [m/s]"]

for row, k in enumerate(range(3)):
    # position column
    for lab, orb, sty in styles:
        axes[row, 0].plot(t_eval, orb[0, k], sty, lw=1.2,
                          label=lab if row == 0 else None)
    axes[row, 0].set_ylabel(labels_pos[row])
    axes[row, 0].set_title("position")

    # momenta + velocity columns
    for lab, orb, sty in styles:
        A_xyz = np.stack(fields.A_vec(orb[0, 0:3],
                                      gauge=A.gauge,
                                      B0=A.B0,
                                      R0=A.R0,
                                      Ip=A.Ip,
                                      mu0=A.mu0,
                                      RM=A.RM,
                                      L=A.L),
                         axis=0)
        p_can  = orb[0, 3 + k]
        p_mag  = A.charge * A_xyz[k]
        p_mech = p_can - p_mag
        v_comp = p_mech / A.mass

        axes[row, 1].plot(t_eval, p_can,  sty, lw=1.2,
                          label=lab if row == 0 else None)
        axes[row, 2].plot(t_eval, p_mech, sty, lw=1.2)
        axes[row, 3].plot(t_eval, p_mag,  sty, lw=1.2)
        axes[row, 4].plot(t_eval, v_comp, sty, lw=1.2)

    axes[row, 1].set_ylabel(labels_can[row])
    axes[row, 2].set_ylabel(labels_mech[row])
    axes[row, 3].set_ylabel(labels_mag[row])
    axes[row, 4].set_ylabel(labels_vel[row])

    # use truth to set consistent limits
    A_truth = np.stack(fields.A_vec(truth[0, 0:3],
                                   gauge=A.gauge,
                                   B0=A.B0,
                                   R0=A.R0,
                                   Ip=A.Ip,
                                   mu0=A.mu0,
                                   RM=A.RM,
                                   L=A.L),
                       axis=0)
    p_can_truth  = truth[0, 3 + k]
    p_mag_truth  = A.charge * A_truth[k]
    p_mech_truth = p_can_truth - p_mag_truth
    v_truth      = p_mech_truth / A.mass
    truth_arrays = [truth[0, k], p_can_truth, p_mech_truth, p_mag_truth, v_truth]
    for col, arr in enumerate(truth_arrays):
        axes[row, col].set_ylim(*_extent(arr))
        axes[row, col].set_xlim(t_eval[0], t_eval[-1])

for ax in axes[-1, :]:
    ax.set_xlabel("time [s]")

axes[0, 1].set_title("canonical")
axes[0, 2].set_title("mechanical")
axes[0, 3].set_title("magnetic")
axes[0, 4].set_title("velocity")
axes[0, 0].legend(frameon=False, loc="upper right")

fig.suptitle(f"Position, Momentum & Velocity vs Time\n{PARAM_STR}", y=0.97)
for ax in fig.get_axes():
    _format_axes(ax)
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig(out_dir / "ps_predictions.png",dpi=300, bbox_inches='tight')
_save_subplots(fig,
               {f"r{r}_c{c}": ax for r, row in enumerate(axes)
                for c, ax in enumerate(row)},
               "ps_predictions")
plt.close(fig)

# Phase-space truth-only figure
fig_truth_ps, axes_t = plt.subplots(3, 5,
                                    figsize=(14.5, 7.8),
                                    sharex=True)

truth_styles = [("truth", truth, "k-")]

for row, k in enumerate(range(3)):
    # position column
    for lab, orb, sty in truth_styles:
        axes_t[row, 0].plot(t_eval, orb[0, k], sty, lw=1.2,
                            label=lab if row == 0 else None)
    axes_t[row, 0].set_ylabel(labels_pos[row])
    axes_t[row, 0].set_title("position")

    # momenta + velocity columns
    for lab, orb, sty in truth_styles:
        A_xyz = np.stack(fields.A_vec(orb[0, 0:3],
                                      gauge=A.gauge,
                                      B0=A.B0,
                                      R0=A.R0,
                                      Ip=A.Ip,
                                      mu0=A.mu0,
                                      RM=A.RM,
                                      L=A.L),
                         axis=0)
        p_can  = orb[0, 3 + k]
        p_mag  = A.charge * A_xyz[k]
        p_mech = p_can - p_mag
        v_comp = p_mech / A.mass

        axes_t[row, 1].plot(t_eval, p_can,  sty, lw=1.2,
                            label=lab if row == 0 else None)
        axes_t[row, 2].plot(t_eval, p_mech, sty, lw=1.2)
        axes_t[row, 3].plot(t_eval, p_mag,  sty, lw=1.2)
        axes_t[row, 4].plot(t_eval, v_comp, sty, lw=1.2)

    axes_t[row, 1].set_ylabel(labels_can[row])
    axes_t[row, 2].set_ylabel(labels_mech[row])
    axes_t[row, 3].set_ylabel(labels_mag[row])
    axes_t[row, 4].set_ylabel(labels_vel[row])

for ax in axes_t[-1, :]:
    ax.set_xlabel("time [s]")

axes_t[0, 1].set_title("canonical")
axes_t[0, 2].set_title("mechanical")
axes_t[0, 3].set_title("magnetic")
axes_t[0, 4].set_title("velocity")
axes_t[0, 0].legend(frameon=False, loc="upper right")

fig_truth_ps.suptitle(f"Position, Momentum & Velocity vs Time\n{PARAM_STR}", y=0.97)
for ax in fig_truth_ps.get_axes():
    _format_axes(ax)
fig_truth_ps.tight_layout(rect=[0, 0, 1, 0.94])
fig_truth_ps.savefig(out_dir / "ps_truth.png",dpi=300, bbox_inches='tight')
_save_subplots(fig_truth_ps,
               {f"r{r}_c{c}": ax for r, row in enumerate(axes_t)
                for c, ax in enumerate(row)},
               "ps_truth")
plt.close(fig_truth_ps)

print(f"Figures saved to {out_dir}")