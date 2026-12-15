"""Custom ops that keep entropy decoding and the W8A8 matmul opaque to torch.compile.

The codecs read their packed header with a device sync and import their kernels lazily, neither of
which Dynamo can trace. Behind ops, decode and the low-precision matmul are one node each, shared by
every layer of the same shape, while the dense matmul stays in the graph for the backend to fuse.
"""

import dataclasses

import torch

from ..compression import CompressedTensor, decompress

__all__ = ["decode_codes", "w8a8_linear", "traced_decode", "mark_packed_dynamic"]


def mark_packed_dynamic(weight):
    """A compiler hint, inert without torch.compile.

    Only entropy-coded lengths vary per weight; raw sizes follow the logical shape, and slicing its
    buffers constrains the length anyway. Re-apply after a load or migration replaces the tensor.
    """
    if weight.compress_method != "raw":
        torch._dynamo.mark_dynamic(weight.entropack_quant_state, 0)


def _container(blob):
    # Reused across calls: the codecs cache parsed layout on the buffer views, so rebuilding the
    # container every forward would re-parse it on every layer of every step. detach() shares the
    # storage but gives the container its own tensor object, so the cache does not form a cycle.
    container = getattr(blob, "_entropack_container", None)
    if container is None:
        container = CompressedTensor.unpack(blob.detach())
        blob._entropack_container = container
    return container


@torch.library.custom_op("entropack::decode_codes", mutates_args=())
def decode_codes(blob: torch.Tensor, code_dtype: torch.dtype, shape: list[int],
                 threads_per_block: int | None, l2_prefetch: bool) -> torch.Tensor:
    container = _container(blob)
    scheme = container.scheme
    # Only decode options travel through the graph: encode-only fields would make every rate setting
    # compile its own graph. Custom schemes see just the options they declare.
    options = {"execution_backend": "cuda", "threads_per_block": threads_per_block, "l2_prefetch": l2_prefetch}
    declared = {field.name for field in dataclasses.fields(scheme.config_cls)}
    config = scheme.make_config({name: value for name, value in options.items() if name in declared})
    return decompress(container, config).to(code_dtype).contiguous()


@decode_codes.register_fake
def _(blob, code_dtype, shape, threads_per_block, l2_prefetch):
    return torch.empty(shape, dtype=code_dtype, device=blob.device)


def _static_layer(cls, **attrs):
    # The op runs eagerly, so the layer's own methods can be reused verbatim; only the attributes
    # they read are needed, not a constructed module with allocated parameters.
    layer = cls.__new__(cls)
    object.__setattr__(layer, "__dict__", attrs)
    return layer


@torch.library.custom_op("entropack::w8a8_linear", mutates_args=())
def w8a8_linear(x: torch.Tensor, codes: torch.Tensor, weight_scale: torch.Tensor,
                bias: torch.Tensor | None, convrot_group: int) -> torch.Tensor:
    from .linear import CompressedFP8Linear, CompressedINT8Linear

    cls = {torch.int8: CompressedINT8Linear, torch.float8_e4m3fn: CompressedFP8Linear}.get(codes.dtype)
    if cls is None:
        raise TypeError(f"w8a8_linear expects int8 or float8_e4m3fn codes, got {codes.dtype}")
    layer = _static_layer(
        cls, bias=bias, weight_quant_scale=weight_scale,
        out_features=codes.shape[0], in_features=codes.shape[1],
        use_convrot=bool(convrot_group), _convrot_group=convrot_group or None,
    )
    return cls._forward8(layer, x, codes).contiguous()


@w8a8_linear.register_fake
def _(x, codes, weight_scale, bias, convrot_group):
    return x.new_empty((*x.shape[:-1], codes.shape[0]))

def traced_decode(layer, device, dtype):
    """The stored values in ``dtype``, for a traced call only.

    raw needs no decode: its values are the stored buffer, a plain view. Entropy decoding sits behind
    an op so the codec's header sync and lazy imports stay out of the graph. Only plain tensors move.
    """
    weight = layer._packed_params["weight"]
    if weight.compress_method == "raw":
        return weight.buffers["data"].to(device=device, dtype=dtype)
    config = layer.config
    return decode_codes(
        weight.entropack_quant_state.to(device=device), dtype,
        [layer.out_features, layer.in_features],
        getattr(config, "threads_per_block", None), getattr(config, "l2_prefetch", True),
    )
