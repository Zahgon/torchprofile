from __future__ import annotations

from math import prod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .ir import Node


def _addmm(node: Node) -> int:
    # [n, p] = aten::addmm([n, p], [n, m], [m, p], *, *)
    pass


def _addmv(node: Node) -> int:
    # [n] = aten::addmv([n], [n, m], [m], *, *)
    pass


def _bmm(node: Node) -> int:
    # [b, n, p] = aten::bmm([b, n, m], [b, m, p])
    pass


def _baddbmm(node: Node) -> int:
    # [b, n, p] = aten::baddbmm([b, n, p], [b, n, m], [b, m, p])
    pass


def _matmul(node: Node) -> int:
    pass


def _mul(node: Node) -> int:
    pass


def _convolution(node: Node) -> int:
    pass


def _norm(node: Node) -> int:
    pass


def _avg_pool_or_mean(node: Node) -> int:
    pass


def _leaky_relu(node: Node) -> int:
    pass


def _upsample_bilinear2d(node: Node) -> int:
    pass


def _lstm(node: Node) -> int:
    # input[0]: (seq_len, batch, input_size) or (batch, seq_len, input_size)
    # output[0]: (*, num_directions * hidden_size)
    # output[1] (h_n): (num_layers * num_directions, batch, hidden_size)
    pass


def _einsum(node: Node) -> int:
    pass


def _grid_sampler(node: Node) -> int:
    # Bilinear: 4 MACs, nearest: 0, bicubic: 16 MACs per output element
    pass


def _scaled_dot_product_attention(node: Node) -> int:
    # Q: (batch, *heads, seq_q, head_dim)
    # K: (batch, *heads, seq_kv, head_dim)
    # V: (batch, *heads, seq_kv, head_dim_v)
    pass


# Operator -> handler function. None means recognized but zero MACs.
HANDLER_MAP = {
    "aten::scaled_dot_product_attention": _scaled_dot_product_attention,
    "aten::lstm": _lstm,
    "aten::einsum": _einsum,
    "aten::grid_sampler": _grid_sampler,
    "aten::addmm": _addmm,
    "aten::addmv": _addmv,
    "aten::bmm": _bmm,
    "aten::baddbmm": _baddbmm,
    "aten::linear": _matmul,
    "aten::matmul": _matmul,
    "aten::mul": _mul,
    "aten::mul_": _mul,
    "aten::_convolution": _convolution,
    "aten::batch_norm": _norm,
    "aten::instance_norm": _norm,
    "aten::layer_norm": _norm,
    "aten::group_norm": _norm,
    "aten::adaptive_avg_pool1d": _avg_pool_or_mean,
    "aten::adaptive_avg_pool2d": _avg_pool_or_mean,
    "aten::adaptive_avg_pool3d": _avg_pool_or_mean,
    "aten::avg_pool1d": _avg_pool_or_mean,
    "aten::avg_pool2d": _avg_pool_or_mean,
    "aten::avg_pool3d": _avg_pool_or_mean,
    "aten::mean": _avg_pool_or_mean,
    "aten::leaky_relu": _leaky_relu,
    "aten::upsample_bilinear2d": _upsample_bilinear2d,
}

_ZERO_COST_OPS = (
    "aten::abs",
    "aten::adaptive_max_pool1d",
    "aten::adaptive_max_pool2d",
    "aten::adaptive_max_pool3d",
    "aten::add",
    "aten::add_",
    "aten::alpha_dropout",
    "aten::arange",
    "aten::cat",
    "aten::chunk",
    "aten::clamp",
    "aten::clone",
    "aten::constant_pad_nd",
    "aten::contiguous",
    "aten::copy_",
    "aten::cos",
    "aten::detach",
    "aten::div",
    "aten::div_",
    "aten::dropout",
    "aten::dropout_",
    "aten::embedding",
    "aten::eq",
    "aten::expand",
    "aten::feature_dropout",
    "aten::fft_fft",
    "aten::flatten",
    "aten::floor",
    "aten::floor_divide",
    "aten::gather",
    "aten::ge",
    "aten::gelu",
    "aten::gt",
    "aten::hardtanh",
    "aten::hardtanh_",
    "aten::imag",
    "aten::index",
    "aten::int",
    "aten::le",
    "aten::log2",
    "aten::log_softmax",
    "aten::lt",
    "aten::max",
    "aten::max_pool1d",
    "aten::max_pool1d_with_indices",
    "aten::max_pool2d",
    "aten::max_pool2d_with_indices",
    "aten::max_pool3d",
    "aten::max_pool3d_with_indices",
    "aten::max_unpool1d",
    "aten::max_unpool2d",
    "aten::max_unpool3d",
    "aten::ne",
    "aten::neg",
    "aten::permute",
    "aten::pow",
    "aten::real",
    "aten::reciprocal",
    "aten::reflection_pad1d",
    "aten::reflection_pad2d",
    "aten::reflection_pad3d",
    "aten::relu",
    "aten::relu_",
    "aten::replication_pad1d",
    "aten::replication_pad2d",
    "aten::replication_pad3d",
    "aten::reshape",
    "aten::rsub",
    "aten::rsqrt",
    "aten::scalarimplicit",
    "aten::select",
    "aten::sigmoid",
    "aten::sign",
    "aten::silu",
    "aten::sin",
    "aten::size",
    "aten::slice",
    "aten::softmax",
    "aten::softshrink",
    "aten::split",
    "aten::split_with_sizes",
    "aten::sqrt",
    "aten::squeeze",
    "aten::stack",
    "aten::sub",
    "aten::sum",
    "aten::t",
    "aten::tanh",
    "aten::threshold",
    "aten::to",
    "aten::transpose",
    "aten::unflatten",
    "aten::unfold",
    "aten::unsqueeze",
    "aten::upsample_nearest2d",
    "aten::view",
    "aten::zeros",
    "prim::constant",
    "prim::listconstruct",
    "prim::listunpack",
    "prim::numtotensor",
    "prim::tupleconstruct",
)

HANDLER_MAP.update(dict.fromkeys(_ZERO_COST_OPS))
