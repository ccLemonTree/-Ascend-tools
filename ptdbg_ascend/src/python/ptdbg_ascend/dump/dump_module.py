import torch.nn as nn
from ..common.utils import print_error_log, DumpException
from .dump import acc_cmp_dump
from ..hook_module.register_hook import restore_api, api_modularity


def module_dump(module, dump_name):
    if not isinstance(module, nn.Module):
        print_error_log("The parameter:module in module_dump is not a Module subclass.")
        raise DumpException(DumpException.INVALID_PARAM_ERROR)
    if not isinstance(module, str):
        print_error_log("The parameter:dump_name in module_dump is not a str type.")
        raise DumpException(DumpException.INVALID_PARAM_ERROR)

    restore_api()
    module.register_forward_hook(acc_cmp_dump(dump_name + "forward"))
    module.register_backward_hook(acc_cmp_dump(dump_name + "backward"))


def module_dump_end():
    api_modularity()