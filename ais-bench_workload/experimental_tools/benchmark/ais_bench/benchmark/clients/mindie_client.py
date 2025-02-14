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
import numpy as np

from ais_bench.benchmark.clients.base_client import AisBenchStreamClient
from ais_bench.benchmark.clients.utils import (raise_error, ThreadSafeFactory, check_sampling_params, 
                                                validate_model_string,  _check_variable_type, check_response)


class MindieStreamClient(AisBenchStreamClient):
    @staticmethod
    def validate_input(inputs):
        if not isinstance(inputs, np.ndarray):
            raise_error("[MIE02E000102] After data preprocess input token should be a ndarray!")
        if inputs.shape[-1] < 1 or inputs.shape[-1] > 512000:
            raise_error("[MIE02E000102] The length of prompt should be in range [1, 512000], "
                        "but got {}!".format(inputs.shape[-1]))

    @staticmethod
    def preprocess_cur_line(cur_line: str) -> str:
        if cur_line == "engine callback timeout.":
            raise_error(f"[MIE02E000407] Engine time out. The tokens generation might be incomplete.")
        return cur_line

    def request_uri(self, model_name: str) -> str:
        return "/infer"

    def construct_request_body(
        self,
        model_name,
        inputs,
        request_id: str = "",
        parameters: dict = None,
        outputs=None
    ) -> dict:
        return {
            "input_id": inputs[0].tolist(),
            "stream": True,
            "parameters": parameters,
        }

    def process_stream_line(self, json_content: dict) -> dict:
        token_str = "token"
        return {
            token_str: json_content[token_str]
        }
