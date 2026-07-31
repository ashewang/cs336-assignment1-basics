import math
import torch
from torch import Tensor
import torch.nn.functional as F
from jaxtyping import Bool, Float, Int
import numpy as np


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
        self.w1 = LinearClass(d_model, d_ff, device=device, dtype=dtype)
        self.w2 = LinearClass(d_ff, d_model, device=device, dtype=dtype)
        self.w3 = LinearClass(d_model, d_ff, device=device, dtype=dtype)


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = F.silu(self.w1(x))
        value = self.w3(x)
        hidden = gate * value
        return self.w2(hidden)


class RotaryPositionalEmbedding(torch.nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None):
        super().__init__()
        self.theta = theta
        self.d_k = d_k # Dimension of query and key vectors
        self.max_seq_len = max_seq_len
        self.device = device

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.shape[-2]

        positions = torch.arange(seq_len, device=x.device)
        dim_indices = torch.arange(0, self.d_k, 2, device=x.device)

        inv_freq = 1.0 / (self.theta ** (dim_indices / self.d_k)) 
        angles = positions[:, None] * inv_freq[None, :]

        sin = angles.sin()
        cos = angles.cos()
        x_even = x[..., :, 0::2]
        x_odd = x[..., :, 1::2]
        out_even = x_even * cos - x_odd * sin
        out_odd = x_even * sin + x_odd * cos
        out = torch.empty_like(x)
        out[..., :, 0::2] = out_even
        out[..., :, 1::2] = out_odd
        return out

def softmax(in_features: Float[Tensor, " ..."], dim: int) -> Float[Tensor, " ..."]:
    shifted = in_features - in_features.max(dim=dim, keepdim=True).values
    exp = torch.exp(shifted)
    denom = exp.sum(dim=dim, keepdim=True)
    return exp / denom

def scaled_dot_product_attention(Q, K, V, mask=None):
    d_k = Q.shape[-1]
    scores = Q @ K.transpose(-2, -1) / d_k**0.5
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))
    return softmax(scores, dim=-1) @ V

class MultiHeadAttention(torch.nn.Module):
    def __init__(self, d_model: int, num_heads: int, device=None, dtype=None):
        super().__init__()
        self.d_model = d_model
        self.n_heads = num_heads
        self.device = device
        self.dtype = dtype
        self.wq = torch.nn.Linear(d_model, d_model, bias=False, device=device, dtype=dtype)
        self.wk = torch.nn.Linear(d_model, d_model, bias=False, device=device, dtype=dtype)
        self.wv = torch.nn.Linear(d_model, d_model, bias=False, device=device, dtype=dtype)
        self.wo = torch.nn.Linear(d_model, d_model, bias=False, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, d_model = x.shape

        Q = self.wq(x)
        K = self.wk(x)
        V = self.wv(x)

        Q = Q.view(batch_size, seq_len, self.n_heads, d_model // self.n_heads).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.n_heads, d_model // self.n_heads).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.n_heads, d_model // self.n_heads).transpose(1, 2)

        mask = torch.tril(torch.ones(seq_len, seq_len, device=x.device))

        out = scaled_dot_product_attention(Q, K, V, mask)
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model)
        return self.wo(out)

class MultiHeadAttentionWithRoPE(torch.nn.Module):
    def __init__(self, d_model: int, num_heads: int, theta: float, max_seq_len: int, device=None, dtype=None):
        super().__init__()
        self.d_model = d_model
        self.n_heads = num_heads
        self.head_dim = d_model // num_heads
        self.device = device
        self.dtype = dtype
        self.wq = torch.nn.Linear(d_model, d_model, bias=False, device=device, dtype=dtype)
        self.wk = torch.nn.Linear(d_model, d_model, bias=False, device=device, dtype=dtype)
        self.wv = torch.nn.Linear(d_model, d_model, bias=False, device=device, dtype=dtype)
        self.wo = torch.nn.Linear(d_model, d_model, bias=False, device=device, dtype=dtype)

        self.rope = RotaryPositionalEmbedding(
            theta=theta,
            d_k=self.head_dim,
            max_seq_len=max_seq_len,
            device=device,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, d_model = x.shape

        Q = self.wq(x)
        K = self.wk(x)
        V = self.wv(x)

        Q = Q.view(batch_size, seq_len, self.n_heads, d_model // self.n_heads).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.n_heads, d_model // self.n_heads).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.n_heads, d_model // self.n_heads).transpose(1, 2)

        Q = self.rope(Q)
        K = self.rope(K)
        mask = torch.tril(torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool))
        out = scaled_dot_product_attention(Q, K, V, mask)
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        return self.wo(out)

class TransformerBlock(torch.nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, theta: float, max_seq_len: int, device=None, dtype=None):
        super().__init__()
        self.ln1 = RMSNormClass(d_model, device=device, dtype=dtype)
        self.attn = MultiHeadAttentionWithRoPE(d_model, num_heads, theta, max_seq_len, device=device, dtype=dtype)
        self.ln2 = RMSNormClass(d_model, device=device, dtype=dtype)
        self.ffn = SwiGLUClass(d_model, d_ff, device=device, dtype=dtype)
    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class TransformerLM(torch.nn.Module):
    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        d_ff: int,
        rope_theta: float,
        device=None,
        dtype=None,
    ):
        super().__init__()

        self.token_embeddings = EmbeddingClass(
            vocab_size,
            d_model,
            device=device,
            dtype=dtype,
        )

        self.layers = torch.nn.ModuleList([
            TransformerBlock(
                d_model=d_model,
                num_heads=num_heads,
                d_ff=d_ff,
                theta=rope_theta,
                max_seq_len=context_length,
                device=device,
                dtype=dtype,
            )
            for _ in range(num_layers)
        ])

        self.ln_final = RMSNormClass(
            d_model,
            device=device,
            dtype=dtype,
        )

        self.lm_head = LinearClass(
            d_model,
            vocab_size,
            device=device,
            dtype=dtype,
        )

    def forward(self, input_ids):
        x = self.token_embeddings(input_ids)

        for layer in self.layers:
            x = layer(x)

        x = self.ln_final(x)

        logits = self.lm_head(x)

        return logits


def cross_entropy_loss(logits, targets):
    max_logits = logits.max(dim=-1, keepdim=True).values

    shifted = logits - max_logits

    logsumexp = max_logits.squeeze(-1) + torch.log(torch.exp(shifted).sum(dim=-1))
    target_logits = torch.gather(
        logits,
        dim=-1,
        index=targets.unsqueeze(-1),
    ).squeeze(-1)
    losses = logsumexp - target_logits
    return losses.mean()


class AdamW(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        defaults = {
            'lr': lr,
            'betas': betas,
            'eps': eps,
            'weight_decay': weight_decay,
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        
        for group in self.param_groups:
            lr = group['lr']
            beta1, beta2 = group['betas']
            eps = group['eps']
            weight_decay = group['weight_decay']

            for p in group['params']:
                if p.grad is None:
                    continue

                grad = p.grad
                state = self.state[p]

                if len(state) == 0:
                    state['step'] = 0
                    state['m'] = torch.zeros_like(p)
                    state['v'] = torch.zeros_like(p)
                
                state['step'] += 1
                t = state['step']
                m = state['m']
                v = state['v']

                m.mul_(beta1).add_(grad, alpha=1 - beta1)
                v.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

                lr_t = lr * (1 - beta2**t)**0.5 / (1 - beta1**t)

                if weight_decay != 0:
                    p.add_(p, alpha= -lr * weight_decay)
                p.addcdiv_(m, v.sqrt().add(eps), value=-lr_t)

        return loss

def get_lr_cosine_schedule(
    t: int,
    alpha_max: float,
    alpha_min: float,
    t_warmup: int,
    cosine_cycle_iters: int,
    ) -> float:
    if t < t_warmup:
        return alpha_max * t / t_warmup
    if t <= cosine_cycle_iters:
        progress = (t - t_warmup) / (cosine_cycle_iters - t_warmup)
        cosine = 0.5 * (1 + math.cos(math.pi * progress))
        return alpha_min + cosine * (alpha_max - alpha_min)
    return alpha_min

def gradient_clipping(parameters, max_l2_norm: float) -> None:
    grads = []
    for p in parameters:
        if p.grad is not None:
            grads.append(p.grad)
    if len(grads) == 0:
        return
    total_norm_squared = sum(torch.sum(g ** 2) for g in grads)
    total_norm = torch.sqrt(total_norm_squared)
    if total_norm > max_l2_norm:
        scale = max_l2_norm / (total_norm + 1e-6)
        for g in grads:
            g.mul_(scale)

def get_batch(dataset, batch_size: int, context_length: int, device: str):
    max_start = len(dataset) - context_length - 1
    starts = np.random.randint(0, max_start + 1, size=batch_size)
    x_batch = np.stack([
        dataset[start : start + context_length]
        for start in starts
    ])
    y_batch = np.stack([
        dataset[start + 1 : start + context_length + 1]
        for start in starts
    ])
    x_tensor = torch.tensor(x_batch, dtype=torch.long, device=device)
    y_tensor = torch.tensor(y_batch, dtype=torch.long, device=device)
    return x_tensor, y_tensor