#!/usr/bin/env python3
# coding=utf-8
# Copyright (c) 2025 Huawei Technologies Co., Ltd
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
import ctypes
import getpass
import json
import os
import sys
import time
import urllib.parse
import re
import uuid
import requests
from abc import abstractmethod, ABC
from ssl import create_default_context, Purpose
from typing import Dict, List, Optional, Union

from ais_bench.benchmark.utils import get_logger
from ais_bench.benchmark.clients.utils import (raise_error, ThreadSafeFactory, check_sampling_params, 
                                                validate_model_string,  _check_variable_type, check_response)


def _stream_data_split(stream_data_line):
    stream_data_line = stream_data_line.lstrip("data:").rstrip("\n\0")
    stream_data_line = re.sub(r'\}\s*data:{', '} ,{', stream_data_line)
    stream_data_line = '[' + stream_data_line + ']'
    json_obj_arr = json.loads(stream_data_line)
    return json_obj_arr



class AisBenchBaseClient(ABC):
    def __init__(
        self,
        url,
        is_stream:bool,
        timeout=1000.0,
    ):
        self.logger = get_logger()
        self.model_name = None
        if timeout <= 0:
            raise_error("Timeout should be more than 0!")
        self._common_url = url
        self.base_url = self.request_uri(self.model_name)
        self.is_stream = is_stream
        self._timeout = timeout
        self.header = {'Content-Type': 'application/json',}

    def __del__(self):
        self.close()

    @staticmethod
    def validate_input(inputs):
        if not isinstance(inputs, str) and not isinstance(inputs, list):
            raise_error("[MIE02E000002] The prompt should be a string or a list!")
        if len(inputs) < 1 or len(inputs) > 512000:
            raise_error(" The length of prompt should be in range [1, 512000], but got {}!".format(len(inputs)))

    @staticmethod
    def validate_output(outputs):
        if outputs is not None and len(outputs) != 1:
            raise_error("The size of requested outputs only supports 1")

    @abstractmethod
    def construct_request_body(self, data:dict, is_stream:bool,
                                generation_kwargs: Optional[Dict] = None) -> dict:
        pass

    @abstractmethod
    def process_response(self, response, last_time_point):
        pass

    def request_uri(self, model_name: str) -> str:
        return ""

    def request(
        self,
        data: dict = dict(),
        uri = None,
        generation_kwargs: Optional[Dict] = None,
    ):
        self.validate_input(data)
        check_sampling_params(generation_kwargs)
        response = None
        request_body = self.construct_request_body(data, self.is_stream, generation_kwargs)
        response = self.process_response(
            requests.post(uri, request_body, method, is_stream),
        )
        return response



    def _get(self, request_uri):
        try:
            response = requests.get(
                request_uri, timeout=self._timeout )
        except requests.exceptions.Timeout:
            raise_error("The get http request timeout.")
        except requests.exceptions.RequestException as err:
            raise_error("Request failed and the reason is {}.".format(err))
        return response

    def _post(self, request_uri, request_body):
        try:
            response = requests.post(request_uri, body=json.dumps(request_body),timeout=self._timeout)
        except requests.exceptions.Timeout:
            raise_error("POST request timeout occurred.")
        except requests.exceptions.RequestException as err:
            raise_error("Request failed and the reason is {}.".format(err))
        return response


class AisBenchStreamClient(AisBenchBaseClient, ABC):
    @staticmethod
    def preprocess_cur_line(cur_line: str) -> str:
        return cur_line

    @abstractmethod
    def process_stream_line(self, json_content: dict) -> dict:
        pass

    def process_response(self, response):
        for byte_line in response.stream():
            if byte_line == b"\n":
                continue
            cur_line = self.preprocess_cur_line(byte_line.decode())
            try:
                for json_content in _stream_data_split(cur_line):
                    response_dict = self.process_stream_line(json_content)
                    yield response_dict
            except Exception as error:
                raise_error(f"Request failed and the reason is {error}, response from server is: {cur_line}")