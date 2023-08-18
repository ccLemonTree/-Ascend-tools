import os
import torch
import time
import torch.nn as nn
import torch_npu
from datetime import datetime
from torch.utils._python_dispatch import TorchDispatchMode
from ..compare.acc_compare import cosine_similarity
from .compare import compare_data

blacklistOps = [
    'detach.default', 'to.dtype_layout', '_to_copy.default',
    'max_pool2d_with_indices_backward.default', #error
    'ones_like.default'
]

def data_to_cpu(data, deep, data_cpu):
    list_cpu = []
    if isinstance(data, torch.Tensor):
        tensor_copy = data.cpu()
        if tensor_copy.dtype in [torch.float16, torch.half]:
            tensor_copy = tensor_copy.float()
        
        if deep == 0:
            data_cpu.append(tensor_copy)
        return tensor_copy
    elif isinstance(data, list):
        for v in data:
            list_cpu.append(data_to_cpu(v, deep+1, data_cpu))
        if deep == 0:
            data_cpu.append(list_cpu)
        return list_cpu
    elif isinstance(data, tuple):
        for v in data:
            list_cpu.append(data_to_cpu(v, deep+1, data_cpu))
        tuple_cpu = tuple(list_cpu)
        if deep == 0:
            data_cpu.append(tuple_cpu)
        return tuple_cpu
    elif isinstance(data, dict):
        dict_cpu = {}
        for k, v in data.items():
	        dict_cpu[k] = data_to_cpu(v, deep+1, data_cpu)
        if deep == 0:
            data_cpu.append(dict_cpu)
        return dict_cpu
    else:
        return data

def print_shape(x, space):
    if isinstance(x, (tuple, list)) and x:
        for i, item in enumerate(x):
            print(" " * space, type(x))
            print_shape(item, space + 4)
        return
    elif isinstance(x, torch.Tensor):
        print(" " * space, type(x), x.shape)
    else :
        print(" " * space, type(x))
    return

class ptdbg_dispatch(TorchDispatchMode):
    def __init__(self, fname="ptdbg"):
        super(ptdbg_dispatch, self).__init__()
    
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        global blacklistOps
        if func.__name__ not in blacklistOps:
            #print(func.__name__)
            a=datetime.now()
            cpu_args = []
            cpu_kwargs = []
            data_to_cpu(args, 0, cpu_args)
            data_to_cpu(kwargs, 0, cpu_kwargs)
            cpu_args = cpu_args[0]
            cpu_kwargs = cpu_kwargs[0]
            cpu_out = func(*cpu_args, **cpu_kwargs)
            b=datetime.now() 
            print("end",func.__name__, "time=", b-a)
        
        npu_out = func(*args, **kwargs)
        
        if func.__name__ not in blacklistOps:
            npu_out_cpu = []
            data_to_cpu(npu_out, 0, npu_out_cpu)
            npu_out_cpu = npu_out_cpu[0]

            compare_data(cpu_out, npu_out_cpu)

        return npu_out