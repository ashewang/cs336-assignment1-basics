import math
import os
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

def save_checkpoint(model, optimizer, iteration, out):
    checkpoint = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "iteration": iteration,
    }
    torch.save(checkpoint, out)

def load_checkpoint(src, model, optimizer):
    checkpoint = torch.load(src)
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    return checkpoint["iteration"]

def estimate_validation_loss(model, valid_data, args):
    model.eval()
    losses = []
    with torch.no_grad():
        for _ in range(args.eval_iters):
            x, y = get_batch(
                valid_data,
                batch_size=args.batch_size,
                context_length=args.context_length,
                device=args.device,
            )
            logits = model(x)
            loss = cross_entropy_loss(logits, y)
            losses.append(loss)
    model.train()
    return torch.stack(losses).mean().item()

def load_token_array(path: str):
    if path.endswith(".npy"):
        return np.load(path, mmap_mode="r")

    if path.endswith(".txt"):
        cache_path = f"{path}.tokens.npy"
        if not os.path.exists(cache_path):
            with open(path, "rb") as f:
                data = f.read()
            tokens = np.frombuffer(data, dtype=np.uint8).astype(np.int64)
            np.save(cache_path, tokens)
        return np.load(cache_path, mmap_mode="r")

    raise ValueError(f"Unsupported data file type: {path}")

def train(args):
    device = args.device

    train_data = load_token_array(args.train_data)
    valid_data = load_token_array(args.valid_data)

    model = TransformerLM(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        rope_theta=args.rope_theta,
        device=device,
        dtype=torch.float32,
    )

    optimizer = AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    start_iter = 0
    if args.resume_from is not None:
        start_iter = load_checkpoint(args.resume_from, model, optimizer)

    logger = ExperimentLogger(args.log_dir, vars(args))
    model.train()

    for iteration in range(start_iter, args.max_iters):
        x, y = get_batch(
            train_data,
            batch_size=args.batch_size,
            context_length=args.context_length,
            device=device,
        )

        logits = model(x)
        loss = cross_entropy_loss(logits, y)

        optimizer.zero_grad()
        loss.backward()

        gradient_clipping(model.parameters(), args.max_grad_norm)

        optimizer.step()

        if iteration % args.log_interval == 0:
            logger.log(
                iteration,
                train_loss=loss.item(),
                lr=optimizer.param_groups[0]["lr"],
                tokens_processed=(iteration + 1) * args.batch_size * args.context_length,
            )

        if iteration % args.eval_interval == 0:
            val_loss = estimate_validation_loss(
                model,
                valid_data,
                args,
            )
            logger.log(iteration, val_loss=val_loss)

        if iteration % args.save_interval == 0:
            save_checkpoint(
                model,
                optimizer,
                iteration,
                args.checkpoint_path,
            )
            logger.log(iteration, checkpoint_path=args.checkpoint_path)


def _get_token_id(tokenizer, token: str) -> int:
    if token in tokenizer.vocab:
        return tokenizer.vocab[token]
    token_bytes = token.encode("utf-8")
    if token_bytes in tokenizer.vocab:
        return tokenizer.vocab[token_bytes]
    raise KeyError(f"Token not found in vocab: {token}")
def apply_temperature_and_top_p(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_p: float | None = None,
) -> torch.Tensor:
    if temperature == 0:
        probs = torch.zeros_like(logits)
        probs[torch.argmax(logits)] = 1.0
        return probs
    logits = logits / temperature
    probs = torch.softmax(logits, dim=-1)
    if top_p is None:
        return probs
    sorted_probs, sorted_indices = torch.sort(probs, descending=True)
    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
    remove = cumulative_probs > top_p
    remove[1:] = remove[:-1].clone()
    remove[0] = False
    keep = ~remove
    filtered_probs = torch.zeros_like(probs)
    filtered_probs[sorted_indices[keep]] = sorted_probs[keep]
    filtered_probs = filtered_probs / filtered_probs.sum()
    return filtered_probs
def generate(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int,
    context_length: int,
    temperature: float = 1.0,
    top_p: float | None = None,
    eos_token: str = "<|endoftext|>",
    device: str = "cpu",
) -> str:
    model.eval()
    token_ids = tokenizer.encode(prompt)
    eos_id = _get_token_id(tokenizer, eos_token)
    for _ in range(max_new_tokens):
        context_ids = token_ids[-context_length:]
        x = torch.tensor(
            [context_ids],
            dtype=torch.long,
            device=device,
        )
        with torch.no_grad():
            logits = model(x)
        next_token_logits = logits[0, -1, :]
        probs = apply_temperature_and_top_p(
            next_token_logits,
            temperature=temperature,
            top_p=top_p,
        )
        next_token_id = torch.multinomial(probs, num_samples=1).item()
        token_ids.append(next_token_id)
        if next_token_id == eos_id:
            break
    return tokenizer.decode(token_ids)

import json
import time
from pathlib import Path
class ExperimentLogger:
    def __init__(self, log_dir: str, config: dict):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.log_dir / "metrics.jsonl"
        self.config_path = self.log_dir / "config.json"
        self.start_time = time.time()
        with open(self.config_path, "w") as f:
            json.dump(config, f, indent=2)
    def log(self, step: int, **metrics):
        record = {
            "step": step,
            "wall_time_sec": time.time() - self.start_time,
            **metrics,
        }
        with open(self.metrics_path, "a") as f:
            f.write(json.dumps(record) + "\n")
        print(record)

if __name__ == "__main__":
    import argparse
    def parse_args():
        parser = argparse.ArgumentParser()
        parser.add_argument("--train_data", type=str, required=True)
        parser.add_argument("--valid_data", type=str, required=True)
        parser.add_argument("--checkpoint_path", type=str, default="checkpoint.pt")
        parser.add_argument("--resume_from", type=str, default=None)
        parser.add_argument("--vocab_size", type=int, required=True)
        parser.add_argument("--context_length", type=int, default=128)
        parser.add_argument("--d_model", type=int, default=128)
        parser.add_argument("--num_layers", type=int, default=2)
        parser.add_argument("--num_heads", type=int, default=4)
        parser.add_argument("--d_ff", type=int, default=256)
        parser.add_argument("--rope_theta", type=float, default=10000.0)
        parser.add_argument("--batch_size", type=int, default=4)
        parser.add_argument("--lr", type=float, default=3e-4)
        parser.add_argument("--weight_decay", type=float, default=0.01)
        parser.add_argument("--max_iters", type=int, default=100)
        parser.add_argument("--max_grad_norm", type=float, default=1.0)
        parser.add_argument("--log_interval", type=int, default=10)
        parser.add_argument("--eval_interval", type=int, default=50)
        parser.add_argument("--eval_iters", type=int, default=5)
        parser.add_argument("--save_interval", type=int, default=100)
        parser.add_argument("--log_dir", type=str, default="runs/debug")
        parser.add_argument("--device", type=str, default="cpu")
        return parser.parse_args()
    args = parse_args()
    train(args)