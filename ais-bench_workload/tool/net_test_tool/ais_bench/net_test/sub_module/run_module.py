# Copyright (c) 2024-2024 Huawei Technologies Co., Ltd.
#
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

import argparse
from abc import abstractmethod, ABCMeta
from ais_bench.net_test.sub_module.base_sub_module import BaseSubmodule
from ais_bench.net_test.common.args_check import (
    arg_check_positive_integer, arg_check_nonnegative_integer, arg_check_bytes_format,
    arg_check_device_count_range, arg_check_device_id_range,
)
from ais_bench.net_test.common.utils import multiprocess_run
from ais_bench.net_test.common.logger import logger
from ais_bench.net_test.ssh.ssh_operation import remote_exec
from ais_bench.net_test.common.consts import RUN_MODE_NAME, REMOTE_NODE_INFO_NAME, OP_TASK, OP_CMD_HELP_INFO


class BaseRunMode(metaclass=ABCMeta):
    def __init__(self) -> None:
        self.name = ""

    @abstractmethod
    def __call__(self, args, hostfile_info):
        raise NotImplementedError


class FullRun(BaseRunMode):
    def __init__(self) -> None:
        self.name = RUN_MODE_NAME.FULL
        self.hostfile_info = {}

    def __call__(self, args, hostfile_info: dict):
        self.hostfile_info = hostfile_info
        args_dict_list = self._gen_full_args_dict_list(args)
        multiprocess_run(self._remote_run_py_backend_cmd, args_dict_list)

    def _gen_full_args_dict_list(self, args):
        args_dict_list = []
        for node_id, node_info in self.hostfile_info.items():
            args_dict = {
                REMOTE_NODE_INFO_NAME.NODE_ID: node_id,
                REMOTE_NODE_INFO_NAME.NODE_INFO: node_info,
                REMOTE_NODE_INFO_NAME.CMD: self._gen_cmd_per_node(node_id, args),
                REMOTE_NODE_INFO_NAME.SSH_KEY_PATH: args.ssh_key_path,
            }
            args_dict_list.append(args_dict)
        return args_dict_list

    def _refresh_npus_for_node(self, node_id, args):
        for i, arg in enumerate(args.op_cmds):
            if arg == "--npus":
                if args.op_cmds[i + 1].isdigit():
                    args.op_cmds[i + 1] = self.hostfile_info.get(node_id).device_count
                else:
                    args.op_cmds.insert(i + 1, self.hostfile_info.get(node_id).device_count)

    def _gen_cmd_per_node(self, node_id, args) -> str:
        root_rank_node_ip = self.hostfile_info.get(0).ip
        self._refresh_npus_for_node(node_id, args) # 单个节点使用的npu以device_count为准
        cmd = f"{args.python} -m ais_bench.net_test_bkd --server_ip {root_rank_node_ip} " + \
            f" --server_port {args.link_port} --rank_size {args.rank_size} --node_id {node_id} --op_task"
        for value in args.op_cmds:
            cmd = cmd + " " + value
        cmd = f"source {args.env_script_path};" + cmd # activate CANN dependency of nodes
        return cmd

    def _remote_run_py_backend_cmd(self, args_dict):
        """
            args_dict: (node_id, node_info, cmd, ssh_key_path),
        """
        logger.info(f"node id:{args_dict[REMOTE_NODE_INFO_NAME.NODE_ID]}, " + \
            f"server ip:{args_dict[REMOTE_NODE_INFO_NAME.NODE_INFO].ip} start running...")
        logger.debug(f"All node related info: {args_dict}")
        remote_exec(
            args_dict[REMOTE_NODE_INFO_NAME.NODE_ID],
            args_dict[REMOTE_NODE_INFO_NAME.NODE_INFO],
            args_dict[REMOTE_NODE_INFO_NAME.CMD],
            args_dict[REMOTE_NODE_INFO_NAME.SSH_KEY_PATH]
        )


RUN_MODE_SWITCH = {
    RUN_MODE_NAME.FULL: FullRun,
}


class RunModeFactory:
    @staticmethod
    def get(module_name, **kwargs):
        if RUN_MODE_SWITCH.get(module_name.strip()) is not None:
            logger.debug(f"create module: {module_name} success!")
            return RUN_MODE_SWITCH.get(module_name.strip())(**kwargs)
        else:
            raise KeyError(f"sub module {module_name} is not supported. " + \
                         f"Currently only {', '.join(list(module_name.keys()))} are supported.")


class RunModule(BaseSubmodule):
    def __init__(self, name) -> None:
        super().__init__(name)
        self.run_mode_factory = RunModeFactory()

    def add_sub_arguments(self, subparsers):
        self.parser = subparsers.add_parser(
            self.name,
            help=f"run net test",
            usage='%(prog)s [optional arguments] [op task] [op cmds]',
            epilog="op task:\n" + f"{OP_TASK}   " + "op cmd:\n" + OP_CMD_HELP_INFO,
        )
        super().add_base_arguments()
        # 运行任务选择
        self.parser.add_argument(
            "--run_mode",
            "-rm",
            type=str,
            default=RUN_MODE_NAME.FULL,
            choices=[RUN_MODE_NAME.FULL],
            help="run mode, 'full' means run all nodes"
        )

    def exec(self, args):
        self._init_before_exec(args)
        run_mode_instance = self.run_mode_factory.get(args.run_mode)
        run_mode_instance(args, self.hostfile_info)

    def _init_before_exec(self, args):
        self._get_hostfile_content(args.hostfile)

