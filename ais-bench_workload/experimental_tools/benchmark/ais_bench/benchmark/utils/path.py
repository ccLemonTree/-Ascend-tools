# coding=utf-8

# Copyright (c) 2024 Huawei Technologies Co., Ltd
# All rights reserved.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import re
import stat
from typing import Tuple


class PathCheck(object):

    @classmethod
    def check_path_full(cls, path: str, is_support_root: bool = True) -> Tuple[bool, str]:
        # 检查路径是否合法
        ret, infos = cls.check_path_valid(path)
        if not ret:
            return ret, infos

        # 检查是否为软链接
        ret, infos = cls.check_path_link(path)
        if not ret:
            return ret, infos

        # 检查路径是否存在
        ret, infos = cls.check_path_exists(path)
        if not ret:
            return ret, infos

        # 检查路径属组
        return cls.check_path_owner_group_valid(path, is_support_root)

    @classmethod
    def check_cert_path(cls, path: str) -> Tuple[bool, str]:
        ret, infos = cls.check_path_full(path)
        if not ret:
            return ret, infos

        # 检查mode
        ret1, _ = cls.check_path_mode(0o400, path)
        ret2, _ = cls.check_path_mode(0o600, path)
        if ret1 or ret2:
            return True, ""
        return False, "Cert path mode should be 600 or 400."

    @classmethod
    def check_path_valid(cls, path: str) -> Tuple[bool, str]:
        if not path:
            return False, "The path is empty."
        if len(path) > 1024:
            return False, " The length of path exceeds 1024 characters."

        pattern_name = re.compile(r"[^0-9a-zA-Z_./-]")
        match_name = pattern_name.findall(path)
        if match_name or ".." in path:
            return False, "The path contains special characters."

        return True, ""

    @classmethod
    def check_path_exists(cls, path: str) -> Tuple[bool, str]:
        if not os.path.exists(path):
            return False, "The path is not exists."
        return True, ""

    @classmethod
    def check_path_link(cls, path: str) -> Tuple[bool, str]:
        if os.path.islink(os.path.normpath(path)):
            return False, "The path is a soft link."
        return True, ""

    @classmethod
    def check_path_mode(cls, mode: int, path: str) -> Tuple[bool, str]:
        cur_stat = os.stat(path)
        cur_mode = stat.S_IMODE(cur_stat.st_mode)
        if cur_mode != mode:
            return False, "Check the path mode failed."
        return True, ""

    @classmethod
    def check_path_owner_group_valid(cls, path: str, is_support_root: bool = True) -> Tuple[bool, str]:
        cur_user_id = os.getuid()
        cur_user_grp_id = os.getgid()

        file_info = os.stat(path)
        file_user_id = file_info.st_uid
        file_user_grp_id = file_info.st_gid

        flag = file_user_id == cur_user_id and file_user_grp_id == cur_user_grp_id
        if is_support_root:
            flag = flag or (file_user_id == 0 and file_user_grp_id == 0)
        if flag:
            return True, ""
        return False, "Check the path owner and group failed."