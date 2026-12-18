"""Shared min/max fake quantization for OSE branches."""

import torch


def affine_minmax_qparams(xmin, xmax, n_bits):
    qmax = 2 ** n_bits - 1
    scale = (xmax - xmin).clamp(min=1e-5) / max(qmax, 1)
    zero = torch.round(0 - xmin / scale).clamp(0, qmax)
    return scale, zero


def apply_fake_quant_qparams(x, n_bits, scale, zero=None, symmetric=False):
    dtype = x.dtype
    x_float = x.float()
    if symmetric:
        qmin = -(2 ** (n_bits - 1))
        qmax = 2 ** (n_bits - 1) - 1
        x_int = torch.round(x_float / scale).clamp(qmin, qmax)
        return (x_int * scale).to(dtype)
    qmin = 0
    qmax = 2 ** n_bits - 1
    x_int = (torch.round(x_float / scale) + zero).clamp(qmin, qmax)
    return ((x_int - zero) * scale).to(dtype)


def fake_quant(x, n_bits, dim, symmetric=False):
    x_float = x.float()
    if symmetric:
        qmax = 2 ** (n_bits - 1) - 1
        if dim is None:
            scale = x_float.abs().amax().clamp(min=1e-5) / max(qmax, 1)
        else:
            scale = x_float.abs().amax(dim=dim, keepdim=True).clamp(min=1e-5) / max(qmax, 1)
        return apply_fake_quant_qparams(x, n_bits, scale, symmetric=True)
    if dim is None:
        xmin = x_float.amin()
        xmax = x_float.amax()
    else:
        xmin = x_float.amin(dim=dim, keepdim=True)
        xmax = x_float.amax(dim=dim, keepdim=True)
    scale, zero = affine_minmax_qparams(xmin, xmax, n_bits)
    return apply_fake_quant_qparams(x, n_bits, scale, zero, symmetric=False)

