"""AdamW with 4bpp/lossy EntroPack-compressed optimizer states."""

import math

import torch

from .compression import compress, decompress
from .schemes import LatticeRANSConfig

_BUCKET = 2**29
_WIDTH = 1024
_FLOOR = 1e-8


class EntroPackAdamW(torch.optim.Optimizer):
    """AdamW whose momentum buffers are stored as EntroPack compressed tensors."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2, target_bpp=4.0):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))
        self.config = LatticeRANSConfig(target_bpp=target_bpp, execution_backend="cuda", prob_bits=9)
        self.buckets = []
        for group in self.param_groups:
            bucket = None
            for param in group["params"]:
                if not param.numel():
                    continue
                if bucket is None or bucket["group"] is not group or bucket["dtype"] != param.dtype or bucket["device"] != param.device or (bucket["params"] and bucket["numel"] + param.numel() > _BUCKET):
                    bucket = {"group": group, "dtype": param.dtype, "device": param.device, "numel": 0, "params": [], "m": None, "v": None}
                    self.buckets.append(bucket)
                bucket["params"].append((param, bucket["numel"], param.numel()))
                bucket["numel"] += param.numel()
        for bucket in self.buckets:
            bucket["size"] = (bucket["numel"] + _WIDTH - 1) // _WIDTH * _WIDTH
        self._step = 0

    def _decode(self, bucket, key):
        value = bucket[key]
        if value is None:
            return torch.zeros(bucket["size"], dtype=bucket["dtype"], device=bucket["device"])
        return decompress(value, self.config).reshape(-1)

    def _encode(self, value):
        return compress(value.view(-1, _WIDTH), self.config)

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        self._step += 1
        for bucket in self.buckets:
            if not any(param.grad is not None for param, _, _ in bucket["params"]):
                continue
            m, v = self._decode(bucket, "m"), self._decode(bucket, "v").clamp_min_(_FLOOR)
            group = bucket["group"]
            beta1, beta2 = group["betas"]
            params, grads, means, sq = [], [], [], []
            for param, offset, numel in bucket["params"]:
                if param.grad is None:
                    continue
                params.append(param)
                grads.append(param.grad)
                means.append(m[offset : offset + numel].view_as(param))
                sq.append(v[offset : offset + numel].view_as(param))
            if group["weight_decay"]:
                torch._foreach_mul_(params, 1 - group["lr"] * group["weight_decay"])
            torch._foreach_lerp_(means, grads, 1 - beta1)
            torch._foreach_mul_(sq, beta2)
            torch._foreach_addcmul_(sq, grads, grads, value=1 - beta2)
            bias1, bias2 = 1 - beta1**self._step, 1 - beta2**self._step
            denom = torch._foreach_sqrt(sq)
            torch._foreach_div_(denom, math.sqrt(bias2))
            torch._foreach_add_(denom, group["eps"])
            torch._foreach_addcdiv_(params, means, denom, value=-group["lr"] / bias1)
            bucket["m"], bucket["v"] = self._encode(m), self._encode(v)
        return loss


class EntroPackAdamW2bpp(EntroPackAdamW):
    def __init__(self, *args, **kwargs):
        kwargs["target_bpp"] = 2.0
        super().__init__(*args, **kwargs)


class EntroPackAdamW4bpp(EntroPackAdamW):
    def __init__(self, *args, **kwargs):
        kwargs["target_bpp"] = 4.0
        super().__init__(*args, **kwargs)


class EntroPackAdamW8bpp(EntroPackAdamW):
    def __init__(self, *args, **kwargs):
        kwargs["target_bpp"] = 8.0
        super().__init__(*args, **kwargs)
