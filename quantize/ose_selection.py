"""Quantization-error-aware input column scores for a linear projection."""

from functools import partial

import torch

from quantize.ose_fake_quant import fake_quant
from quantize.quantizer import UniformAffineQuantizer


@torch.no_grad()
def compute_qerror_score(weight, second_moment, low_quantize, high_quantize):
    reference = weight.float()
    low_error = (reference - low_quantize(weight).float()).square_().sum(dim=0)
    high_error = (reference - high_quantize(weight).float()).square_().sum(dim=0)
    return second_moment.to(reference) * (low_error - high_error)


def compute_mse_qerror_score(weight, second_moment, weight_params, high_bits):
    low = UniformAffineQuantizer(**weight_params, shape=weight.shape, rotate=False)
    high = partial(fake_quant, n_bits=high_bits, dim=1, symmetric=low.symmetric)
    # mse_tensor depends only on weights. The quantizer expects an input-shaped argument.
    return compute_qerror_score(weight, second_moment, partial(low, act=weight[:0]), high)
