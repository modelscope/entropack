"""Custom-op wrappers that keep a compressed linear opaque to torch.compile.

Dynamo sees one node per layer instead of the decode, quantization and GEMM internals, so a
graph is shared by every layer of the same shape and the backend has nothing to compile inside.
"""

import dataclasses
import json

import torch

from ..compression import CompressedTensor, decompress
from ..registry import get_scheme

__all__ = ["decode_codes", "w8a8_linear", "decode_config_payload"]


def decode_config_payload(config) -> str:
    return json.dumps(dataclasses.asdict(config), sort_keys=True)


def _static_layer(cls, **attrs):
    # The op runs eagerly, so the layer's own methods can be reused verbatim; only the attributes
    # they read are needed, not a constructed module with allocated parameters.
    layer = cls.__new__(cls)
    object.__setattr__(layer, "__dict__", attrs)
    return layer


def _container(blob):
    # Reused across calls: the codecs cache parsed layout on the buffer views, so rebuilding the
    # container every forward would re-parse it on every layer of every step.
    container = getattr(blob, "_entropack_container", None)
    if container is None:
        container = CompressedTensor.unpack(blob)
        blob._entropack_container = container
    return container


@torch.library.custom_op("entropack::decode_codes", mutates_args=())
def decode_codes(blob: torch.Tensor, config: str, code_dtype: torch.dtype, shape: list[int]) -> torch.Tensor:
    container = _container(blob)
    scheme = get_scheme(container.compress_method)
    restored = scheme.decode(
        container.buffers, shape=container.shape, dtype=container.encoded_dtype,
        config=scheme.make_config(json.loads(config)),
    )
    return restored.to(code_dtype)


@decode_codes.register_fake
def _(blob, config, code_dtype, shape):
    return torch.empty(shape, dtype=code_dtype, device=blob.device)


@torch.library.custom_op("entropack::w8a8_linear", mutates_args=())
def w8a8_linear(
    x: torch.Tensor, codes: torch.Tensor, weight_scale: torch.Tensor, bias: torch.Tensor | None,
    flavor: str, convrot_group: int,
) -> torch.Tensor:
    from .linear import CompressedFP8Linear, CompressedINT8Linear

    cls = CompressedINT8Linear if flavor == "int8" else CompressedFP8Linear
    layer = _static_layer(
        cls, bias=bias, weight_quant_scale=weight_scale,
        out_features=codes.shape[0], in_features=codes.shape[1],
        use_convrot=bool(convrot_group), _convrot_group=convrot_group or None,
    )
    return cls._forward8(layer, x, codes)


@w8a8_linear.register_fake
def _(x, codes, weight_scale, bias, flavor, convrot_group):
    return x.new_empty((*x.shape[:-1], weight_scale.shape[0]))