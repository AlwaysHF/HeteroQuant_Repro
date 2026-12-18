import torch
import torch.nn as nn
import torch.nn.functional as F
from quantize.quantizer import UniformAffineQuantizer
import time


class QuantLinear(nn.Module):
    """
    Quantized Module that can perform quantized convolution or normal convolution.
    To activate quantization, please use set_quant_state function.
    """
    def __init__(
        self,
        org_module: nn.Linear,
        weight_quant_params: dict = {},
        act_quant_params: dict = {},
        model_name="QuantLinear",
        disable_input_quant=False,
        rotate=True,
    ):
        super().__init__()
        self.fwd_kwargs = dict()
        self.fwd_func = F.linear
        self.register_buffer('weight',org_module.weight)
        self.register_buffer("main_act_indices", None)
        if org_module.bias is not None:
            self.register_buffer('bias',org_module.bias)
        else:
            self.bias = None
        self.in_features = org_module.in_features
        self.out_features = org_module.out_features
        # de-activate the quantized forward default
        self.use_weight_quant = False
        self.use_act_quant = False
        # initialize quantizer
        self.weight_quantizer = UniformAffineQuantizer(**weight_quant_params,shape=org_module.weight.shape,rotate=rotate,model_name=model_name+".weight_quantizer")
        if not disable_input_quant:
            self.act_quantizer = UniformAffineQuantizer(**act_quant_params,rotate=rotate,model_name=model_name+".act_quantizer")
        else:
            self.act_quantizer = None
        self.model_name = model_name

        self.disable_input_quant = disable_input_quant
        self.use_temporary_parameter = False
        self.init_duquant_params = torch.tensor(not (rotate is True and weight_quant_params['quant_method'] == 'duquant'))


    def isolate_ose_activation(self, ose_indices):
        if self.act_quantizer.act_group_size is not None:
            raise ValueError("Gate/Up activation isolation requires ungrouped activation quantization")
        is_main = torch.ones(self.in_features, dtype=torch.bool, device=ose_indices.device)
        is_main[ose_indices] = False
        self.main_act_indices = is_main.nonzero(as_tuple=True)[0]

    def _quantize_input(self, x, quantize):
        if self.main_act_indices is None:
            return quantize(x)
        main = quantize(x.index_select(-1, self.main_act_indices))
        return main.new_zeros(x.shape).index_copy_(-1, self.main_act_indices, main)

    def forward(self, input: torch.Tensor, *, input_quantized=False):
        if self.use_act_quant and not self.disable_input_quant and not input_quantized:
            input = self._quantize_input(input, self.act_quantizer)
        if self.use_temporary_parameter:
            weight = self.temp_weight
            bias = self.temp_bias
        elif self.use_weight_quant:
            if self.weight_quantizer.rotate is True and not self.init_duquant_params:
                self.weight_quantizer.copy_duquant_params(self.act_quantizer)
                self.init_duquant_params = torch.tensor(1)
            weight = self.weight_quantizer(self.weight, input)
            bias = self.bias
        else:
            weight = self.weight
            bias = self.bias
        out = self.fwd_func(input, weight, bias, **self.fwd_kwargs)

        return out

    def set_quant_state(self, weight_quant: bool = False, act_quant: bool = False):
        self.use_weight_quant = weight_quant
        self.use_act_quant = act_quant

    def copy_quantizers_duquant_params(self, proj):
        if self.weight_quantizer.rotate is not True:
            return
        assert proj.init_duquant_params
        self.init_duquant_params = torch.tensor(1)
        self.weight_quantizer.copy_duquant_params(proj.weight_quantizer)
        self.act_quantizer.copy_duquant_params(proj.act_quantizer)


