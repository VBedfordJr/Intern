import argparse
import os
import time
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")          # head-less execution
import matplotlib.pyplot as plt
from nn_models import MLP
from hnn       import HNN
from data      import get_dataset
from utils     import L2_loss, to_pickle
from fields      import A_vec

def none_or_float(v):
    v = str(v).lower()
    return None if v == "none" else float(v)


def get_args():
    p = argparse.ArgumentParser()

    # network and optimiser
    p.add_argument("--input_dim",  type=int,   default=6)
    p.add_argument("--hidden_dim", type=int,   default=200)
    p.add_argument("--n_layers",  type=int,   default=2,
                   help="number of hidden layers in the MLP")
    p.add_argument("--learn_rate", type=float, default=5e-4)
    p.add_argument("--batch_size", type=int,   default=600)
    p.add_argument("--nonlinearity", default="tanh")
    p.add_argument("--total_steps", type=int,  default=10_000)
    p.add_argument("--print_every", type=int,  default=200)

    # dataset hyper-parameters
    p.add_argument("--timesteps", type=int,   default=32)
    p.add_argument("--trials",    type=int,   default=8_000)
    p.add_argument("--R_max",     type=float, default=1.5)
    p.add_argument("--z_max",     type=float, default=1.0)
    p.add_argument("--p_mech_max",     type=float, default=3.0e-3)
    p.add_argument("--ra",        type=float, default=None,
                   help="Tokamak minor radius (m)")

    # user-controlled time span for sample_orbits
    p.add_argument("--t_start", type=float, default=0.0,
                   help="start of t_span forwarded to sample_orbits")
    p.add_argument("--t_end",   type=float, default=4e-7,
                   help="end   of t_span forwarded to sample_orbits")

    # physics
    p.add_argument("--charge", type=float, default=1.0)
    p.add_argument("--mass",   type=float, default=1.0)
    p.add_argument("--B0",     type=float, default=1.0)
    p.add_argument("--R0",     type=none_or_float, default=None,
                   help="Tokamak major radius (m)")
    p.add_argument("--Ip",     type=none_or_float, default=None,
                   help="Tokamak total toroidal current (A)")
    p.add_argument("--mu0",    type=float, default=1.0,
                   help="Permeability constant μ₀ (H m⁻¹)")
    p.add_argument("--RM",     type=float, default=20.0,
                   help="mirror ratio B_max/B_min (for mirror gauge)")
    p.add_argument("--L",      type=float, default=1.0,
                   help="mirror half-length (for mirror gauge)")

    # misc
    p.add_argument("--name",       default="Bfield")
    p.add_argument("--gauge",      default="landau")
    p.add_argument("--field_type", default="solenoidal")
    p.add_argument("--baseline",   action="store_true")
    p.add_argument("--verbose",    action="store_true")
    p.add_argument("--seed",       type=int,   default=0)
    p.add_argument("--save_dir",   default="figs")

    return p.parse_args()


def build_tag(a):
    core = "baseline" if a.baseline else "hnn"
    return (f"{core}-h{a.hidden_dim}-L{a.n_layers}-lr{a.learn_rate:g}"
            f"-bs{a.batch_size}-{a.nonlinearity}"
            f"-steps{a.total_steps}-g{a.gauge}")


def train(args):
    start_train = time.time()
    print(f"[TIME] Training started at 0.000s")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # model and optimiser
    t_model = time.time()
    out_dim = args.input_dim if args.baseline else 2
    net = MLP(args.input_dim, args.hidden_dim, out_dim,
              args.nonlinearity, n_layers=args.n_layers)
    model = HNN(args.input_dim, net,
                field_type=args.field_type,
                baseline=args.baseline)
    opt = torch.optim.Adam(model.parameters(),
                           args.learn_rate, weight_decay=1e-4)
    print(f"[TIME] Model ready at {time.time() - start_train:.3f}s "
          f"(init {time.time() - t_model:.3f}s)")

    # dataset
    t_data = time.time()
    data = get_dataset(
        args.name, args.save_dir,
        gauge=args.gauge, q=args.charge, m_p=args.mass,
        B0=args.B0, R0=args.R0, Ip=args.Ip, mu0=args.mu0,
        timesteps=args.timesteps, trials=args.trials,
        R_max=args.R_max, z_max=args.z_max, p_mech_max=args.p_mech_max,
        ra=args.ra,
        t_span=(args.t_start, args.t_end),
        RM=args.RM, L=args.L,
    )
    scales = data['scales']
    print(f"[TIME] Dataset loaded at {time.time() - start_train:.3f}s "
          f"(load {time.time() - t_data:.3f}s)")

    # ───────────────────────────────────────────────────────────────
    # 3-D diagnostic plots: ALL training orbits, full time series
    # ---------------------------------------------------------------
    # reshape back to (n_orbit, timesteps, 6)
    n_orbit = data["coords"].shape[0] // args.timesteps
    C_hat   = data["coords"].reshape(n_orbit, args.timesteps, 6)

    # un-normalize to physical units for plotting
    coords_mean = scales['coords_mean']
    coords_std  = scales['coords_std']
    physical_coords = C_hat * coords_std + coords_mean
    
    pos_xyz = physical_coords[:, :, 0:3]          # (n, t, 3)
    p_can   = physical_coords[:, :, 3:6]          # (n, t, 3)

    # vector potential for every point (flatten ↔ reshape)
    Ax, Ay, Az = A_vec(
        pos_xyz.reshape(-1, 3).T,
        gauge=args.gauge, B0=args.B0,
        R0=args.R0, Ip=args.Ip, mu0=args.mu0,
        RM=args.RM, L=args.L,
    )
    A_all  = np.vstack([Ax, Ay, Az]).T.reshape(n_orbit, args.timesteps, 3)

    p_mech = p_can - args.charge * A_all
    vel    = p_mech / args.mass

    def _plot3(ax, arr, title, lblx, lbly, lblz):
        for o in range(n_orbit):
            ax.plot(arr[o, :, 0], arr[o, :, 1], arr[o, :, 2],
                    lw=0.7, alpha=0.35)
        ax.set_xlabel(lblx); ax.set_ylabel(lbly); ax.set_zlabel(lblz)
        ax.set_title(title)

    fig = plt.figure(figsize=(11.5, 9.0))
    axs = [fig.add_subplot(221, projection="3d"),
        fig.add_subplot(222, projection="3d"),
        fig.add_subplot(223, projection="3d"),
        fig.add_subplot(224, projection="3d")]

    _plot3(axs[0], pos_xyz, "x–y–z",      "x",  "y",   "z")
    _plot3(axs[1], p_can,   "canonical p", r"$p_x$", r"$p_y$", r"$p_z$")
    _plot3(axs[2], p_mech,  "mechanical p", r"$p_x^{\mathrm{mech}}$",
                                            r"$p_y^{\mathrm{mech}}$",
                                            r"$p_z^{\mathrm{mech}}$")
    _plot3(axs[3], vel,     "velocity",    r"$v_x$", r"$v_y$", r"$v_z$")

    fig.suptitle("Training data – full time series of all orbits", y=0.93)
    fig.tight_layout(rect=[0, 0, 1, 0.9])
    plot_path = f"{args.save_dir}/dataset_diagnostics_3d.png"
    fig.savefig(plot_path, dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f"[TIME] Saved 3-D dataset plot → {plot_path}")

    # additional phase-space histograms ---------------------------------
    flat = [
        pos_xyz[:, :, 0].ravel(), pos_xyz[:, :, 1].ravel(), pos_xyz[:, :, 2].ravel(),
        p_can[:, :, 0].ravel(),   p_can[:, :, 1].ravel(),   p_can[:, :, 2].ravel(),
        p_mech[:, :, 0].ravel(),  p_mech[:, :, 1].ravel(),  p_mech[:, :, 2].ravel(),
        vel[:, :, 0].ravel(),     vel[:, :, 1].ravel(),     vel[:, :, 2].ravel(),
    ]
    titles = [
        "x", "y", "z",
        "$p_x$", "$p_y$", "$p_z$",
        "$p_x^{\\mathrm{mech}}$", "$p_y^{\\mathrm{mech}}$", "$p_z^{\\mathrm{mech}}$",
        "$v_x$", "$v_y$", "$v_z$",
    ]
    fig_hist, axs_hist = plt.subplots(3, 4, figsize=(12, 9))
    for dat, ax, ttl in zip(flat, axs_hist.ravel(), titles):
        ax.hist(dat, bins=64, color="C0", alpha=0.7)
        ax.set_title(ttl, fontsize=9)
    fig_hist.tight_layout()
    hist_path = f"{args.save_dir}/ps_hist.png"
    fig_hist.savefig(hist_path, dpi=180, bbox_inches='tight')
    plt.close(fig_hist)
    print(f"[TIME] Saved histogram plot → {hist_path}")
    # ───────────────────────────────────────────────────────────────

    # tensors
    t_tensors = time.time()
    x      = torch.tensor(data["coords"],      dtype=torch.float32,
                          requires_grad=True)
    dxdt   = torch.tensor(data["dcoords"], dtype=torch.float32)
    test_x = torch.tensor(data["test_coords"], dtype=torch.float32,
                          requires_grad=True)
    test_d = torch.tensor(data["test_dcoords"], dtype=torch.float32)
    print(f"[TIME] Tensors ready at {time.time() - start_train:.3f}s "
          f"(prep {time.time() - t_tensors:.3f}s)")

    stats = {"train_loss": [], "test_loss": []}
    last_print = time.time()

    # training loop
    for step in range(args.total_steps + 1):
        idx = torch.randint(0, x.shape[0], (args.batch_size,))
        loss = L2_loss(dxdt[idx], model.time_derivative(x[idx]))
        loss.backward()
        grad = torch.cat([p.grad.flatten() for p in model.parameters()])
        opt.step()
        opt.zero_grad()

        tidx = torch.randint(0, test_x.shape[0], (args.batch_size,))
        t_loss = L2_loss(test_d[tidx], model.time_derivative(test_x[tidx]))

        stats["train_loss"].append(loss.item())
        stats["test_loss"].append(t_loss.item())

        if step % args.print_every == 0:
            now = time.time()
            dt = now - last_print
            tot = now - start_train
            print(f"[{step:5d}] train {loss:.3e}  test {t_loss:.3e}  "
                  f"|g|² {grad @ grad:.3e}  step {dt:.3f}s  total {tot:.3f}s")
            last_print = now

    # final report
    final_time = time.time()
    print(f"[TIME] Training completed in {final_time - start_train:.3f}s")
    print(f"final train {np.mean(stats['train_loss'][-100:]):.3e}   "
          f"final test {np.mean(stats['test_loss'][-100:]):.3e}")

    return model, stats, scales


if __name__ == "__main__":
    script_start = time.time()
    args = get_args()
    print(f"[TIME] CLI parsed in {time.time() - script_start:.3f}s")

    mdl, st, scales = train(args)

    # save outputs
    t_save = time.time()
    tag = build_tag(args)
    os.makedirs(args.save_dir, exist_ok=True)
    
    output_data = {'stats': st, 'scales': scales}

    torch.save(mdl.state_dict(), f"{args.save_dir}/{args.name}-orbits-{tag}.tar")
    to_pickle(output_data, f"{args.save_dir}/{args.name}-orbits-{tag}.pkl")
    print(f"[TIME] Saved artefacts in {time.time() - script_start:.3f}s "
          f"(save {time.time() - t_save:.3f}s)")
