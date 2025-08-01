import torch
from utils import choose_nonlinearity

class MLP(torch.nn.Module):
  '''Just a salt-of-the-earth MLP'''
  def __init__(self, input_dim, hidden_dim, output_dim, nonlinearity='tanh',*, n_layers=2):
    super(MLP, self).__init__()
    self.linear1 = torch.nn.Linear(input_dim, hidden_dim)
    self.linear2 = torch.nn.Linear(hidden_dim, hidden_dim)
    self.linear3 = torch.nn.Linear(hidden_dim, output_dim, bias=None)

    for l in [self.linear1, self.linear2, self.linear3]:
      torch.nn.init.orthogonal_(l.weight) # use a principled initialization

    self.nonlinearity = choose_nonlinearity(nonlinearity)

  def forward(self, x, separate_fields=False):
    h = self.nonlinearity( self.linear1(x) )
    h = self.nonlinearity( self.linear2(h) )
    return self.linear3(h)

'''
class MLP(torch.nn.Module):
    """Simple fully connected network with a variable number of hidden layers."""

    def __init__(self, input_dim, hidden_dim, output_dim,
                 nonlinearity='tanh', *, n_layers=2):
        super().__init__()
        self.nonlinearity = choose_nonlinearity(nonlinearity)

        self.linears = torch.nn.ModuleList()
        self.linears.append(torch.nn.Linear(input_dim, hidden_dim))
        for _ in range(n_layers - 1):
            self.linears.append(torch.nn.Linear(hidden_dim, hidden_dim))
        self.out = torch.nn.Linear(hidden_dim, output_dim, bias=None)

        for layer in [*self.linears, self.out]:
            torch.nn.init.orthogonal_(layer.weight)

    def forward(self, x, separate_fields=False):
        h = x
        for layer in self.linears:
            h = self.nonlinearity(layer(h))
        return self.out(h)
'''

class MLPAutoencoder(torch.nn.Module):
    """A salt-of-the-earth MLP Autoencoder with residual connections."""

    def __init__(self, input_dim, hidden_dim, latent_dim, nonlinearity='tanh'):
        super().__init__()
        self.linear1 = torch.nn.Linear(input_dim, hidden_dim)
        self.linear2 = torch.nn.Linear(hidden_dim, hidden_dim)
        self.linear3 = torch.nn.Linear(hidden_dim, hidden_dim)
        self.linear4 = torch.nn.Linear(hidden_dim, latent_dim)

        self.linear5 = torch.nn.Linear(latent_dim, hidden_dim)
        self.linear6 = torch.nn.Linear(hidden_dim, hidden_dim)
        self.linear7 = torch.nn.Linear(hidden_dim, hidden_dim)
        self.linear8 = torch.nn.Linear(hidden_dim, input_dim)

        for l in [self.linear1, self.linear2, self.linear3, self.linear4,
                  self.linear5, self.linear6, self.linear7, self.linear8]:
            torch.nn.init.orthogonal_(l.weight)

        self.nonlinearity = choose_nonlinearity(nonlinearity)

    def encode(self, x):
        h = self.nonlinearity(self.linear1(x))
        h = h + self.nonlinearity(self.linear2(h))
        h = h + self.nonlinearity(self.linear3(h))
        return self.linear4(h)

    def decode(self, z):
        h = self.nonlinearity(self.linear5(z))
        h = h + self.nonlinearity(self.linear6(h))
        h = h + self.nonlinearity(self.linear7(h))
        return self.linear8(h)

    def forward(self, x):
        z = self.encode(x)
        x_hat = self.decode(z)
        return x_hat
