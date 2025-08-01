import math
import numpy as np
from typing import Tuple

def _arr(a):
    """Convert to ndarray, keep shape."""
    return np.asarray(a, dtype=float)

def A_vec(
    q_xyz,
    *,
    gauge = "landau",
    B0 = 1.0,
    R0 = None,
    Ip= None,
    mu0 = 1.0,
    RM = 20.0,
    L = 1.0,
):
    if gauge in ("landau", "symmetric", "helical"):
        return A_const(q_xyz, gauge=gauge, B0=B0)
    elif gauge == "tokamak":
        if R0 is None or Ip is None:
            raise ValueError("tokamak gauge requires R0 and Ip")
        return A_tokamak(*q_xyz, R0, Ip, B0, mu0)
    elif gauge == "mirror":
        return A_mirror(q_xyz, B_min=B0, R_M=RM, L=L)
    raise ValueError(f"unknown gauge '{gauge}'")

def grad_A(
    q_xyz,
    *,
    gauge = "landau",
    B0= 1.0,
    R0 = None,
    Ip = None,
    mu0 = 1.0,
    RM= 20.0,
    L= 1.0,
) -> np.ndarray:
    x, y, z = q_xyz
    M = np.zeros((3, 3))
    if gauge == "landau":
        M[1, 0] = B0
        return M
    if gauge == "symmetric":
        M[0, 1] = -0.5 * B0
        M[1, 0] = 0.5 * B0
        return M
    if gauge == "helical":
        M[0, 1] = -0.5 * B0
        M[0, 2] = 0.5 * B0
        M[1, 0] = 0.5 * B0
        M[2, 0] = 0.5 * B0
        return M
    if gauge == "tokamak":
        if R0 is None or Ip is None:
            raise ValueError("tokamak gauge requires R0 and Ip")
        CI = mu0 * Ip / (2.0 * math.pi * R0)
        x2, y2 = x * x, y * y
        R2 = x2 + y2
        R3 = R2 ** 1.5
        R4 = R2 ** 2.0
        M[0, 0] = CI * x * y / R3 - 2.0 * CI * R0 * x * y / R4
        M[0, 1] = -CI / R3 + CI * y2 / R3 + CI * R0 * (1.0 / R2 - 2.0 * y2 / R4)
        M[1, 0] = CI / R3 - CI * x2 / R3 + CI * R0 * (-1.0 / R2 + 2.0 * x2 / R4)
        M[1, 1] = -CI * x * y / R3 + 2.0 * CI * R0 * x * y / R4
        M[2, 0] = -B0 * R0 * x / R2
        M[2, 1] = -B0 * R0 * y / R2
        return M
    if gauge == "mirror":
        x, y, z = q_xyz
        Bz = B0 * (1.0 + (RM - 1.0) * (z / L)**2)
        dBdz = 2.0 * B0 * (RM - 1.0) * z / (L * L)
        M = np.zeros((3, 3))
        # ∂Ax/∂y, ∂Ax/∂z
        M[0, 1] = -0.5 * Bz
        M[0, 2] = -0.5 * y * dBdz
        # ∂Ay/∂x, ∂Ay/∂z
        M[1, 0] =  0.5 * Bz
        M[1, 2] =  0.5 * x * dBdz
        return M
    raise ValueError(f"unknown gauge '{gauge}'")

def A_const(q_xyz, *, gauge: str, B0: float) -> Tuple[np.ndarray, ...]:
    x, y, z = q_xyz
    zeros = np.zeros_like(x)
    if gauge == "landau":
        return zeros, B0 * x, zeros
    if gauge == "symmetric":
        return -0.5 * B0 * y, 0.5 * B0 * x, zeros
    if gauge == "helical":
        return 0.5 * B0 * (-y + z), 0.5 * B0 * x, 0.5 * B0 * x
    raise ValueError(gauge)

def A_mirror(q_xyz, *, B_min: float, R_M: float, L: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    x, y, z = q_xyz
    Bz = B_min * (1.0 + (R_M - 1.0) * (z / L)**2)
    Ax = -0.5 * Bz * y
    Ay =  0.5 * Bz * x
    Az = np.zeros_like(Ax)
    return Ax, Ay, Az

def A_tokamak(x, y, z, R0, Ip, B0, mu0=1.0):
    x, y, z = _arr(x), _arr(y), _arr(z)
    R = np.hypot(x, y)
    if np.any(R == 0):
        raise ZeroDivisionError("R = 0 on tokamak axis")
    coeff  = mu0 * Ip / (2.0 * math.pi)
    factor = 1.0 - R0 / R
    Ax = -coeff * y / R * factor
    Ay =  coeff * x / R * factor
    Az = -B0 * R0 * np.log(R / R0)
    return Ax, Ay, Az

def B_vec(q_xyz,
          *,
          gauge= "landau",
          B0= 1.0,
          R0 = None,
          Ip = None,
          mu0 = 1.0,
          RM= 20.0,
          L= 1.0):
    if gauge in ("landau", "symmetric", "helical"):
        return B_const(q_xyz, B0=B0)
    if gauge == "tokamak":
        if R0 is None or Ip is None:
            raise ValueError("tokamak gauge requires R0 and Ip")
        return B_tokamak(*q_xyz, R0, Ip, B0, mu0)
    if gauge == "mirror":
        return B_mirror(q_xyz, B_min=B0, R_M=RM, L=L)
    raise ValueError(f"unknown gauge '{gauge}'")

def B_const(q_xyz, *, B0: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Uniform field (0,0,B0)."""
    x, y, z = q_xyz  # noqa: F841  (unused x,y,z)
    zeros = np.zeros_like(x)
    return zeros, zeros, B0 * np.ones_like(x)

def B_mirror(q_xyz,
                    *,
                    B_min: float,
                    R_M: float,
                    L: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    x, y, z = _arr(q_xyz[0]), _arr(q_xyz[1]), _arr(q_xyz[2])

    # axial component
    Bz = B_min * (1.0 + (R_M - 1.0) * (z / L)**2)
    # radial component from ∇·B = 0  ⇒  Br = −½ r ∂Bz/∂z
    dBdz = 2.0 * B_min * (R_M - 1.0) * z / (L * L)
    Bx = -0.5 * x * dBdz
    By = -0.5 * y * dBdz
    return Bx, By, Bz

def B_tokamak(q_xyz, R0, Ip, B0, mu0: float = 1.0):
    x, y, z = _arr(q_xyz[0]), _arr(q_xyz[1]), _arr(q_xyz[2])
    R = np.hypot(x, y)
    if np.any(R == 0):
        raise ZeroDivisionError("R = 0 on tokamak axis")
    Bphi   = B0 * R0 / R
    Btheta = mu0 * Ip / (2.0 * math.pi / R)
    Bx = -Bphi * y / R
    By =  Bphi * x / R
    Bz =  Btheta
    return Bx, By, Bz