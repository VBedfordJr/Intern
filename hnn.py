import torch
from nn_models import MLP
from utils import rk4

class HNN(torch.nn.Module):
    """Learn arbitrary vector fields that are sums of conservative and solenoidal fields.

    This version registers the permutation tensor *M* as a buffer so that
    calling ``model.to(device)`` moves *all* internal tensors (parameters **and**
    buffers) to the chosen device. That fixes mixed‑device errors when training
    on GPU.
    """

    def __init__(self, input_dim, differentiable_model, *, field_type='solenoidal',
                 baseline=False, assume_canonical_coords=True):
        super().__init__()
        self.baseline = baseline
        self.differentiable_model = differentiable_model
        self.assume_canonical_coords = assume_canonical_coords
        # ------------------------------------------------------------------
        # Register permutation tensor so it follows .to(<device>) like weights
        # ------------------------------------------------------------------
        M = self._build_permutation_tensor(input_dim)
        self.register_buffer('M', M)  # buffer, not a trainable parameter
        self.field_type = field_type

    # ------------------------------------------------------------------
    # forward / dynamics
    # ------------------------------------------------------------------
    def forward(self, x):
        if self.baseline:
            return self.differentiable_model(x)
        y = self.differentiable_model(x)
        assert y.dim() == 2 and y.shape[1] == 2, (
            "Output tensor should have shape [batch_size, 2]")
        return y.split(1, 1)  # F1, F2

    def rk4_time_derivative(self, x, dt):
        return rk4(fun=self.time_derivative, y0=x, t=0, dt=dt)

    def time_derivative(self, x, t=None, *, separate_fields=False):
        # Baseline: directly predict full vector field
        if self.baseline:
            return self.differentiable_model(x)

        # HNN: predict two scalars, build ∇F₁ and ∇F₂
        F1, F2 = self.forward(x)

        conservative_field = torch.zeros_like(x)
        solenoidal_field  = torch.zeros_like(x)

        if self.field_type != 'solenoidal':
            dF1 = torch.autograd.grad(F1.sum(), x, create_graph=True)[0]
            conservative_field = torch.matmul(dF1, torch.eye(self.M.size(0), device=x.device))

        if self.field_type != 'conservative':
            dF2 = torch.autograd.grad(F2.sum(), x, create_graph=True)[0]
            # self.M already on same device because it's a registered buffer
            solenoidal_field = torch.matmul(dF2, self.M.t())

        return (conservative_field + solenoidal_field if not separate_fields
                else [conservative_field, solenoidal_field])

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def _build_permutation_tensor(self, n):
        """Return a (n × n) permutation tensor M."""
        if self.assume_canonical_coords:
            M = torch.eye(n)
            M = torch.cat([M[n // 2:], -M[: n // 2]])
        else:
            M = torch.ones(n, n)
            M *= 1 - torch.eye(n)
            M[::2] *= -1
            M[:, ::2] *= -1
            for i in range(n):
                for j in range(i + 1, n):
                    M[i, j] *= -1
        return M


class PixelHNN(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim, autoencoder, *,
                 field_type='solenoidal', nonlinearity='tanh', baseline=False):
        super().__init__()
        self.autoencoder = autoencoder
        self.baseline = baseline

        output_dim = input_dim if baseline else 2
        nn_model = MLP(input_dim, hidden_dim, output_dim, nonlinearity)
        self.hnn = HNN(input_dim, differentiable_model=nn_model,
                       field_type=field_type, baseline=baseline)

    # ------------------------------------------------------------------
    # encode → dynamics → decode pipeline
    # ------------------------------------------------------------------
    def encode(self, x):
        return self.autoencoder.encode(x)

    def decode(self, z):
        return self.autoencoder.decode(z)

    def time_derivative(self, z, *, separate_fields=False):
        return self.hnn.time_derivative(z, separate_fields=separate_fields)

    def forward(self, x):
        z = self.encode(x)
        z_next = z + self.time_derivative(z)
        return self.decode(z_next)
