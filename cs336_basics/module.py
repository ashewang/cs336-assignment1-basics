import torch
import torch.nn.functional as F

class LinearClass(torch.nn.Module):
    def __init__(self, in_features, out_features, device=None, dtype=None):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = torch.nn.Parameter(torch.randn(out_features, in_features, device=device, dtype=dtype))
        self.bias = torch.nn.Parameter(torch.randn(out_features, device=device, dtype=dtype))
        self.device = device
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.weight.T + self.bias


class EmbeddingClass(torch.nn.Module):
    def __init__(self, num_embeddings, embedding_dim, device=None, dtype=None):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.device = device
        self.dtype = dtype
        self.weight = torch.nn.Parameter(torch.randn(num_embeddings, embedding_dim, device=device, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.weight[x]

class RMSNormClass(torch.nn.Module):
    def __init__(self, d_model, eps=1e-5, device=None, dtype=None):
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.device = device
        self.dtype = dtype
        self.weight = torch.nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        reversed_squared_norm = (x.pow(2).mean(dim=-1, keepdim=True) + self.eps).rsqrt()
        return x * reversed_squared_norm * self.weight

class SwiGLUClass(torch.nn.Module):
    def __init__(self, d_model: int, d_ff: int | None = None, device=None, dtype=None):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff if d_ff is not None else int(8 * d_model / 3)
        self.device = device
        self.dtype = dtype
        self.w1 = torch.nn.Parameter(torch.randn(d_model, self.d_ff, device=device, dtype=dtype))
        self.w2 = torch.nn.Parameter(torch.randn(self.d_ff, d_model, device=device, dtype=dtype))
        self.w3 = torch.nn.Parameter(torch.randn(self.d_ff, d_model, device=device, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        gate = F.silu(x @ self.w1.T)
        value = x @ self.w3.T
        hidden = gate * value
        return hidden @ self.w2.T