import itertools
from pathlib import Path
import shutil
import subprocess
import sys

# ─────────────── USER SETTINGS ───────────────
TIMESTEPS       = 50           # sample_orbits timesteps sent to train.py
T_SPAN          = (0.0, 2e-7)   # (t_start, t_end) for train.py
T_SPAN_ANALYSE  = (0.0, 1e-7)   # (t_start, t_end) for diagnostics (analyze.py)
n_time_points   = 500           # number of diagnostic evaluation points
R_MAX, Z_MAX    = 0.05, 0.1     # spatial limits for the dataset
P_MECH_MAX      = 1.0e-20       # max p_mech = m v
RM              = 1.5        # mirror ratio for mirror gauge
L               = 1.0           # mirror half-length
DRY             = False         # True → only print commands
SKIP_EXISTING   = False         # True → skip run if checkpoint exists
FIG_ROOT        = "figs"        # single scratch directory
TRIALS          = 500          # orbits to generate in train.py
SPLIT_PLOTS     = True          # True → save individual subplots
FIELD_TYPE      = "solenoidal"  # field decomposition (full/solenoidal/conservative)
# ──────────────────────────────────────────────

# hyper‑parameter grid
PARAM_GRID = dict(
    hidden_dim   =[64],
    n_layers     =[2],
    learn_rate   =[1e-4],
    batch_size   =[64],
    nonlinearity =["tanh"],
    total_steps  =[30000],
    gauge        =["mirror"],
)

# invariant physics flags
FIELD_FLAGS: list[str] = [
    "--B0",     "3.0",
    "--R0",     "3.0",
    "--ra",     "1.0",
    "--Ip",     "5e7",
    "--mu0",    "1.256637062e-6",
    "--mass",   "3.343583772e-27",
    "--charge", "1.602176634e-19",
    "--p_mech_max",  str(P_MECH_MAX),
]

EXPERIMENT = "Bfield"  # identifier used by train.py / analyze.py

# helpers
def build_tag(baseline: bool, *, hidden_dim, n_layers, learn_rate,
              batch_size, nonlinearity, total_steps, gauge) -> str:
    core = "baseline" if baseline else "hnn"
    return (f"{core}-h{hidden_dim}-L{n_layers}-lr{learn_rate:g}"
            f"-bs{batch_size}-{nonlinearity}"
            f"-steps{total_steps}-g{gauge}")

def dataset_flags() -> list[str]:
    return [
        "--timesteps",  str(TIMESTEPS),
        "--trials",     str(TRIALS),
        "--R_max",      str(R_MAX),
        "--z_max",      str(Z_MAX),
        "--p_mech_max", str(P_MECH_MAX),
        "--RM",         str(RM),
        "--L",          str(L),
        "--t_start",    str(T_SPAN[0]),
        "--t_end",      str(T_SPAN[1]),
    ]

# main loop
def main() -> None:
    hp_keys, hp_vals = list(PARAM_GRID.keys()), list(PARAM_GRID.values())
    grid = list(itertools.product(*hp_vals))
    print(f"▶  {len(grid)} hyper‑parameter points\n")

    width = shutil.get_terminal_size().columns

    for hp_tuple in grid:
        hp = dict(zip(hp_keys, hp_tuple))

        # TRAIN (baseline & HNN)
        for baseline in (True, False):
            tag  = build_tag(baseline, **hp)
            ckpt = Path(FIG_ROOT) / f"{EXPERIMENT}-orbits-{tag}.tar"
            if SKIP_EXISTING and ckpt.exists():
                print("✓", ckpt.name, "exists — skipping")
                continue

            cmd_train = [
                sys.executable, "train.py",
                "--hidden_dim",   str(hp["hidden_dim"]),
                "--n_layers",    str(hp["n_layers"]),
                "--learn_rate",   str(hp["learn_rate"]),
                "--batch_size",   str(hp["batch_size"]),
                "--nonlinearity", hp["nonlinearity"],
                "--total_steps",  str(hp["total_steps"]),
                "--gauge",        hp["gauge"],
                "--field_type",   FIELD_TYPE,
                "--name",         EXPERIMENT,
                *( ["--baseline"] if baseline else [] ),
                *FIELD_FLAGS,
                *dataset_flags(),
            ]
            print("• TRAIN :", " ".join(cmd_train))
            if not DRY:
                subprocess.run(cmd_train, check=True)

        # ANALYSE
        fig_dir = Path(FIG_ROOT).expanduser().resolve() / (
            f"h{hp['hidden_dim']}_L{hp['n_layers']}_lr{hp['learn_rate']}"
            f"_bs{hp['batch_size']}_{hp['nonlinearity']}"
            f"_steps{hp['total_steps']}_g{hp['gauge']}")
        fig_dir.mkdir(parents=True, exist_ok=True)

        cmd_analyse = [
            sys.executable, "analyze.py",
            "--hidden_dim",   str(hp["hidden_dim"]),
            "--n_layers",    str(hp["n_layers"]),
            "--learn_rate",   str(hp["learn_rate"]),
            "--batch_size",   str(hp["batch_size"]),
            "--nonlinearity", hp["nonlinearity"],
            "--total_steps",  str(hp["total_steps"]),
            "--gauge",        hp["gauge"],
            "--field_type",   FIELD_TYPE,
            "--name",         EXPERIMENT,
            "--fig_dir",      str(fig_dir),
        "--t_start",      str(T_SPAN_ANALYSE[0]),
        "--t_end",        str(T_SPAN_ANALYSE[1]),
        "--n_time_points",      str(n_time_points),
        *FIELD_FLAGS,
        "--RM",         str(RM),
        "--L",          str(L),
        *( ["--split_plots"] if SPLIT_PLOTS else [] ),
        ]
        print("• ANALYSE:", " ".join(cmd_analyse))
        if not DRY:
            subprocess.run(cmd_analyse, check=True)

        print("-" * width)

if __name__ == "__main__":
    main()
