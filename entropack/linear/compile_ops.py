"""Keep entropy decoding and W8A8 opaque to torch.compile while leaving dense F.linear in the graph."""

from dataclasses import fields

import torch

from ..compression import CompressedTensor, decompress

__all__ = ["decode_codes", "w8a8_linear", "traced_decode", "traced_w8a8", "mark_packed_dynamic"]


def mark_packed_dynamic(weight):
    """Entropy-coded weights of the same shape can have different packed lengths."""
    if weight.compress_method != "raw":
        torch._dynamo.mark_dynamic(weight.entropack_quant_state, 0)
    else:
        torch._dynamo.mark_static(weight.buffers["data"])


def _container(packed):
    # Reuse layout caches on buffer views. detach() shares storage without a cycle back to packed.
    container = getattr(packed, "_entropack_container", None)
    if container is None:
        container = CompressedTensor.unpack(packed.detach())
        packed._entropack_container = container
    return container


@torch.library.custom_op("entropack::decode_codes", mutates_args=(), tags=(torch.Tag.cudagraph_unsafe,))
def decode_codes(packed: torch.Tensor, code_dtype: torch.dtype, shape: list[int],
                 threads_per_block: int | None, l2_prefetch: bool) -> torch.Tensor:
    container = _container(packed)
    scheme = container.scheme
    # An op takes typed primitives, so the decode options are named instead of passing the config:
    # encode-only fields reaching the graph would compile one graph per rate setting. These two are
    # the union of what the built-in decoders read; a scheme declaring others does not receive them.
    options = {"execution_backend": "cuda", "threads_per_block": threads_per_block, "l2_prefetch": l2_prefetch}
    config = scheme.make_config({f.name: options[f.name] for f in fields(scheme.config_cls) if f.name in options})
    return decompress(container, config).to(code_dtype).contiguous()


@decode_codes.register_fake
def _(packed, code_dtype, shape, threads_per_block, l2_prefetch):
    return torch.empty(shape, dtype=code_dtype, device=packed.device)


@torch.library.custom_op("entropack::w8a8_linear", mutates_args=())
def w8a8_linear(x: torch.Tensor, codes: torch.Tensor, weight_scale: torch.Tensor,
                bias: torch.Tensor | None, convrot_group: int) -> torch.Tensor:
    from .linear import CompressedFP8Linear, CompressedINT8Linear

    cls = {torch.int8: CompressedINT8Linear, torch.float8_e4m3fn: CompressedFP8Linear}.get(codes.dtype)
    if cls is None:
        raise TypeError(f"w8a8_linear expects int8 or float8_e4m3fn codes, got {codes.dtype}")

    # Passing codes lets _forward8 reuse the GEMM implementation without a registered weight.
    layer = cls.__new__(cls)
    vars(layer).update(
        bias=bias, weight_quant_scale=weight_scale,
        out_features=codes.shape[0], in_features=codes.shape[1],
        use_convrot=bool(convrot_group), _convrot_group=convrot_group or None,
    )
    return layer._forward8(x, codes).contiguous()


@w8a8_linear.register_fake
def _(x, codes, weight_scale, bias, convrot_group):
    return x.new_empty((*x.shape[:-1], codes.shape[0]))


def traced_decode(layer, device, dtype):
    """Read raw values directly or decode packed bytes on the target device."""
    weight = layer._packed_params["weight"]
    if weight.compress_method == "raw":
        return weight.buffers["data"].to(device=device, dtype=dtype)
    # df11 keeps its decode geometry in the packed layout, so guarding its config would split the
    # graph across layers that differ only in thread count.
    config = None if weight.compress_method == "dfloat11" else layer.config
    return decode_codes(
        weight.entropack_quant_state.to(device=device), dtype,
        [layer.out_features, layer.in_features],
        getattr(config, "threads_per_block", None), getattr(config, "l2_prefetch", True),
    )


def traced_w8a8(layer, x):
    # Subclasses may override codes() with an eager-only decoder.
    return w8a8_linear(
        x, traced_decode(layer, x.device, layer.code_dtype),
        layer._scale(x.device), layer._bias_on(x.device),
        getattr(layer, "_convrot_group", None) or 0,
    )
