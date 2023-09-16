#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
# Copyright (C) 2019-2020. Huawei Technologies Co., Ltd. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""

import functools
import os

import torch
import torch.distributed as dist

from . import wrap_torch, wrap_functional, wrap_tensor, wrap_vf, wrap_distributed
from .hook_module import HOOKModule
from .wrap_functional import remove_dropout
from ..common.utils import check_file_or_directory_path, print_error_log, CompareException, Const, \
    print_info_log, print_warn_log, get_process_rank
from ..dump.utils import make_dump_dirs, DumpUtil
from ..overflow_check.utils import OverFlowUtil

try:
    import torch_npu
except ImportError:
    is_gpu = True
else:
    is_gpu = False
    from . import wrap_npu_custom

make_dir_flag = True

tensor_ori_attr = {}
torch_ori_attr = {}
functional_ori_attr = {}
distributed_ori_attr = {}
vf_ori_attr = {}
torch_npu_ori_attr = {}
tensor_hook_attr = {}
torch_hook_attr = {}
functional_hook_attr = {}
distributed_hook_attr = {}
vf_hook_attr = {}
torch_npu_hook_attr = {}


def store_api_attr(ori_api_group, hook_api_group, ori_attr, hook_attr):
    for attr_name in dir(hook_api_group):
        if attr_name.startswith("wrap_"):
            hook_attr[attr_name] = getattr(hook_api_group, attr_name)
            try:
                ori_attr[attr_name] = getattr(ori_api_group, attr_name[5:])
            except AttributeError:
                print_warn_log("This torch package has no attribute %s" % attr_name[5:])


def set_hook_attr(ori_api_group, hook_api_group, hook_attr):
    for attr_name in dir(hook_api_group):
        if attr_name.startswith("wrap_"):
            setattr(ori_api_group, attr_name[5:], hook_attr.get(attr_name))


def set_ori_attr(ori_api_group, hook_api_group, ori_attr):
    for attr_name in dir(hook_api_group):
        if attr_name.startswith("wrap_"):
            setattr(ori_api_group, attr_name[5:], ori_attr.get(attr_name))


def initialize_hook(hook):
    # pytorch tensor api
    wrap_tensor.wrap_tensor_ops_and_bind(hook)
    global tensor_ori_attr
    global tensor_hook_attr
    store_api_attr(torch.Tensor, wrap_tensor.HOOKTensor, tensor_ori_attr, tensor_hook_attr)

    # pytorch torch api
    wrap_torch.wrap_torch_ops_and_bind(hook)
    global torch_ori_attr
    global torch_hook_attr
    store_api_attr(torch, wrap_torch.HOOKTorchOP, torch_ori_attr, torch_hook_attr)

    # pytorch functional api
    wrap_functional.wrap_functional_ops_and_bind(hook)
    global functional_ori_attr
    global functional_hook_attr
    store_api_attr(torch.nn.functional, wrap_functional.HOOKFunctionalOP, functional_ori_attr, functional_hook_attr)

    # pytorch distributed api
    wrap_distributed.wrap_distributed_ops_and_bind(hook)
    global distributed_ori_attr
    global distributed_hook_attr
    store_api_attr(dist, wrap_distributed.HOOKDistributedOP, distributed_ori_attr, distributed_hook_attr)

    # pytorch _VF api
    wrap_vf.wrap_vf_ops_and_bind(hook)
    global vf_ori_attr
    global vf_hook_attr
    store_api_attr(torch._VF, wrap_vf.HOOKVfOP, vf_ori_attr, vf_hook_attr)

    if not is_gpu:
        wrap_npu_custom.wrap_npu_ops_and_bind(hook)
        global torch_npu_ori_attr
        global torch_npu_hook_attr
        store_api_attr(torch_npu, wrap_npu_custom.HOOKNpuOP, torch_npu_ori_attr, torch_npu_hook_attr)


def api_modularity():
    set_hook_attr(torch.Tensor, wrap_tensor.HOOKTensor, tensor_hook_attr)
    set_hook_attr(torch, wrap_torch.HOOKTorchOP, torch_ori_attr)
    set_hook_attr(torch.nn.functional, wrap_functional.HOOKFunctionalOP, functional_ori_attr)
    set_hook_attr(dist, wrap_distributed.HOOKDistributedOP, distributed_ori_attr)
    set_hook_attr(torch._VF, wrap_vf.HOOKVfOP, vf_ori_attr)
    if not is_gpu:
        set_hook_attr(torch_npu, wrap_npu_custom.HOOKNpuOP, torch_npu_ori_attr)


def restore_api():
    set_ori_attr(torch.Tensor, wrap_tensor.HOOKTensor, tensor_ori_attr)
    set_ori_attr(torch, wrap_torch.HOOKTorchOP, torch_ori_attr)
    set_ori_attr(torch.nn.functional, wrap_functional.HOOKFunctionalOP, functional_ori_attr)
    set_ori_attr(dist, wrap_distributed.HOOKDistributedOP, distributed_ori_attr)
    set_ori_attr(torch._VF, wrap_vf.HOOKVfOP, vf_ori_attr)
    if not is_gpu:
        set_ori_attr(torch_npu, wrap_npu_custom.HOOKNpuOP, torch_npu_ori_attr)


def add_clear_overflow(func, pid):
    first_module = True
    def clear_overflow_wrapper(*args, **kwargs):
        child_pid = os.getpid()
        if pid != child_pid:
            return func(*args, **kwargs)
        nonlocal first_module
        if first_module:
            torch_npu._C._clear_overflow_npu()
            first_module = False
        return func(*args, **kwargs)
    return clear_overflow_wrapper


def register_hook(model, hook, **kwargs):
    print_info_log("Please disable dataloader shuffle before running the program.")
    OverFlowUtil.overflow_nums = kwargs.get('overflow_nums', 1)
    dump_mode, dump_config_file = init_dump_config(kwargs)
    if dump_mode == 'acl':
        DumpUtil.dump_switch_mode = dump_mode
        DumpUtil.dump_config = dump_config_file
    register_hook_core(hook, **kwargs)


def register_hook_core(hook, **kwargs):
    global make_dir_flag

    pid = os.getpid()
    need_clear = True
    if make_dir_flag:
        make_dump_dirs()
        make_dir_flag = False
    hook_name = hook.__name__

    if "overflow_check" in hook_name and not is_gpu:
        if hasattr(torch_npu._C, "_enable_overflow_npu"):
            torch_npu._C._enable_overflow_npu()
            print_info_log("Enable overflow function success.")
        else:
            print_warn_log("Api '_enable_overflow_npu' is not exist, "
                           "the overflow detection function on milan platform maybe not work! "
                           "please check the version of software torch_npu.")
        # In NPU scene, clear the overflow flag before overflow detection
        if need_clear:
            HOOKModule.__init__ = add_clear_overflow(HOOKModule.__init__, pid)
    elif "acc_cmp_dump" in hook_name:
        remove_dropout()

    print_info_log("Start mounting the {} hook function to the model.".format(hook_name))
    hook = functools.partial(hook, dump_step=0, pid=pid)
    print_info_log("The {} hook function is successfully mounted to the model.".format(hook_name))

    initialize_hook(hook)
    api_modularity()


def init_dump_config(kwargs):
    dump_mode = kwargs.get('dump_mode', "api")
    dump_config = kwargs.get('dump_config')
    dump_config_file = ''
    if dump_mode not in Const.SUPPORT_DUMP_MODE:
        print_error_log("dump_mode only support %s" % Const.SUPPORT_DUMP_MODE)
        raise CompareException(CompareException.INVALID_PARAM_ERROR)
    if dump_mode == "acl":
        if dump_config is None:
            print_error_log("dump_mode is acl mode, dump_config must be configured.")
            raise CompareException(CompareException.INVALID_PARAM_ERROR)
        dump_config_file = os.path.realpath(dump_config)
        check_file_or_directory_path(dump_config_file)
        if not dump_config.endswith(".json"):
            print_error_log("dump_config must be configure json file.")
            raise CompareException(CompareException.INVALID_PARAM_ERROR)
    return dump_mode, dump_config_file
