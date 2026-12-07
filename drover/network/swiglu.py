from torch import nn
import torch.nn.functional as F
import torch

class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ffn: int, init_weights: bool = True):
        super().__init__()
        hidden_dim = int(2 * d_ffn / 3)
        self.w1 = nn.Linear(d_model, hidden_dim, bias=True)
        self.w2 = nn.Linear(d_model, hidden_dim, bias=True)
        self.w3 = nn.Linear(hidden_dim, d_model, bias=True)
        if init_weights:
            nn.init.xavier_uniform_(self.w1.weight)
            nn.init.xavier_uniform_(self.w2.weight)
            nn.init.xavier_uniform_(self.w3.weight)
            # Biases are normal initialized with std=1e-6
            nn.init.normal_(self.w1.bias, std=1e-6)
            nn.init.normal_(self.w2.bias, std=1e-6)
            nn.init.normal_(self.w3.bias, std=1e-6)


    def forward(self, x: torch.Tensor):
        return self.w3(F.silu(self.w1(x)) * self.w2(x))
