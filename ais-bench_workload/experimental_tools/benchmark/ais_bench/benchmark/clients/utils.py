#!/usr/bin/env python3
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
import sys
import re
import stat
import threading
from dataclasses import dataclass
from urllib.parse import quote, urlparse
import rapidjson as json

from ais_bench.benchmark.utils import get_logger
from ais_bench.benchmark.utils.path import PathCheck

logger = get_logger()

@dataclass
class NumberRange:
    name: str
    value: tuple[int, float]
    lower: tuple[int, float] = None
    upper: tuple[int, float] = None
    lower_inclusive: bool = True
    upper_inclusive: bool = True


class AisBenchClientException(Exception):
    def __init__(self, message):
        super().__init__()
        if len(message) == 0 or len(message) > 512000:
            logger.error("The length of message should be in range[1, 512000], \
                but got {}".format(len(message)))
        self._error_message = message

    def get_message(self):
        return self._error_message
    

def raise_error(message):
    logger.error(message)
    raise AisBenchClientException(message=message) from None

def _check_variable_type(variable_map: {}, types: ()):
    for name, val in variable_map.items():
        if not isinstance(val, types):
            raise_error(f"The {name}'s type should be {types} but got {type(val)}")


def _check_directory_permissions(cur_path):
    cur_stat = os.stat(cur_path)
    cur_mode = stat.S_IMODE(cur_stat.st_mode)
    if cur_mode != 0o700:
        raise_error("The permission of ssl directory should be 700")


def validate_model_string(model_name, model_version=""):
    if len(model_name) > 1000:
        raise_error("The length of model name should be no more than 1000!")
    if len(model_version) > 1000:
        raise_error("The length of model version should be no more than 1000!")
    pattern = r"^[a-zA-Z_0-9.\-\\/]+$"
    if not isinstance(model_name, str) or not re.match(pattern, model_name):
        raise_error("Model name should be a string and valid!")
    if not isinstance(model_version, str) or (
        model_version != "" and not re.match(pattern, model_version)
    ):
        raise_error("Model version should be a string and valid!")


def check_password(password):
    min_pass_len = 8
    if len(password) < min_pass_len:
        raise_error("The length of password must be >= 8.")

    # uppercase, lowercase, digit, symbol
    types = [0, 0, 0, 0]
    special_characters = set("~!@#$%^&*()-_=+\\|[{}];:'\",<.>/? ")
    for char in password:
        if char.isupper():
            types[0] = 1
        elif char.islower():
            types[1] = 1
        elif char.isdigit():
            types[2] = 1
        elif char in special_characters:
            types[3] = 1
        else:
            raise_error("Password check failed.")

    # 检查是否至少包括两种类型的字符
    if sum(types) < 2:
        raise_error("Password check failed.")


def check_type(name, value, types):
    if not isinstance(value, types):
        raise_error(f"Parameter {name} should have type {types}, but got {type(value)}.")


def check_range(param: NumberRange):
    name, value = param.name, param.value
    lower, upper = param.lower, param.upper
    lower_inclusive, upper_inclusive = param.lower_inclusive, param.upper_inclusive
    # 构造区间的字符串表示
    lower_bound = '[' if lower_inclusive else '('
    upper_bound = ']' if upper_inclusive else ')'
    lower_str = str(lower) if lower is not None else '-inf'
    upper_str = str(upper) if upper is not None else '+inf'

    # 构造完整区间表示字符串
    interval_str = f"{lower_bound}{lower_str}, {upper_str}{upper_bound}"

    # 检查下限
    if lower is not None:
        lt = (lower_inclusive and value < lower)
        le = (not lower_inclusive and value <= lower)
        if le or lt:
            raise_error(f"Parameter {name} is {value}, not within the required range {interval_str}")
    # 检查上限
    if upper is not None:
        gt = (upper_inclusive and value > upper)
        ge = (not upper_inclusive and value >= upper)
        if gt or ge:
            raise_error(f"Parameter {name} is {value}, not within the required range {interval_str}")


def check_sampling_params(params):
    float_min = -float('inf')
    float_max = float('inf')
    int32_min = -2147483647
    int32_max = 2147483647
    int64_min = -18446744073709551615
    int64_max = 18446744073709551615
    if not params:
        return False, "Sampling parameter is empty, default value will be used"
    for key, value in params.items():
        if key == "temperature":
            check_type(key, value, (int, float))
            check_range(NumberRange(name=key, value=value, lower=float_min, upper=float_max))
        elif key == "top_k":
            check_type(key, value, (int,))
            check_range(NumberRange(name=key, value=value, lower=int32_min, upper=int32_max))
        elif key == "top_p":
            check_type(key, value, (int, float))
            check_range(NumberRange(name=key, value=value, lower=float_min, upper=float_max))
        elif key == "typical_p":
            check_type(key, value, (int, float))
            check_range(NumberRange(name=key, value=value, lower=float_min, upper=float_max))
        elif key == "seed":
            check_type(key, value, (int,))
            check_range(NumberRange(name=key, value=value, lower=int64_min, upper=int64_max))
        elif key == "repetition_penalty":
            check_type(key, value, (int, float))
            check_range(NumberRange(name=key, value=value, lower=float_min, upper=float_max))
        elif key == "watermark":
            check_type(key, value, (bool,))
        elif key == "truncate":
            check_type(key, value, (int,))
            check_range(NumberRange(name=key, value=value, lower=int32_min, upper=int32_max))
        elif key == "details":
            check_type(key, value, (bool,))
        elif key == "stream":
            check_type(key, value, (bool,))
        elif key == "do_sample":
            check_type(key, value, (bool,))
        elif key == "max_tokens":
            check_type(key, value, (int,))
            check_range(NumberRange(name=key, value=value, lower=int32_min, upper=int32_max))
        elif key == "max_new_tokens":
            check_type(key, value, (int,))
            check_range(NumberRange(name=key, value=value, lower=int32_min, upper=int32_max))
        elif key == "presence_penalty":
            check_type(key, value, (int, float))
            check_range(NumberRange(name=key, value=value, lower=float_min, upper=float_max))
        elif key == "frequency_penalty":
            check_type(key, value, (int, float))
            check_range(NumberRange(name=key, value=value, lower=float_min, upper=float_max))
        elif key == "include_stop_str_in_output":
            check_type(key, value, (bool,))
        elif key == "skip_special_tokens":
            check_type(key, value, (bool,))
        elif key == "ignore_eos":
            check_type(key, value, (bool,))
        elif key == "priority":
            check_type(key, value, (int,))
            check_range(NumberRange(name=key, value=value, lower=int32_min, upper=int32_max))
        elif key == "timeout":
            check_type(key, value, (int,))
            check_range(NumberRange(name=key, value=value, lower=int64_min, upper=int64_max))
        elif key == "firstTokenCost":
            check_type(key, value, (int,))
            check_range(NumberRange(name=key, value=value, lower=int64_min, upper=int64_max))
        elif key == "decodeTime":
            check_type(key, value, (list,))
        else:
            logger.warning(f"Maybe parameter {key} is not supported, please check it.")
    return True, ""

class ThreadSafeFactory:
    @staticmethod
    def make_threadsafe_instance(type_name, *instance_args, **instance_kwargs):
        class TreadSafeCls(type_name):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self._lock = threading.Lock()

            def __getattr__(self, name):
                with self._lock:
                    attr = getattr(super(), name)

                def wrapper(*args, **kwargs):
                    with self._lock:
                        return attr(*args, **kwargs)
                return wrapper

        return TreadSafeCls(*instance_args, **instance_kwargs)