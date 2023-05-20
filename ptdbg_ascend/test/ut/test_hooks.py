# coding=utf-8

import unittest
from unittest import mock
from ptdbg_ascend.hooks import hooks


def mock_common():
    version_mock = mock.Mock()
    version_mock.__version__ = "2.1"
    common_mock = mock.Mock()
    common_mock.version = version_mock
    return common_mock


class TestUtilsMethods(unittest.TestCase):

    @mock.patch("ptdbg_ascend.common", mock_common(), create=True)
    def test_set_dump_switch_only_set_switch_as_on(self):
        dump_count = hooks.DumpCount
        dump_util = hooks.DumpUtil
        switch_on = "ON"
        mode_all = "all"
        hooks.set_dump_switch(switch_on)
        self.assertEqual(dump_util.dump_switch, switch_on)
        self.assertEqual(dump_util.dump_switch_mode, mode_all)
        self.assertTrue(dump_util.dump_init_enable)
        self.assertEqual(dump_util.dump_switch_scope, [])
        self.assertEqual(dump_util.dump_api_list, [])
        self.assertEqual(dump_util.dump_filter_switch, switch_on)
        self.assertEqual(dump_count, 0)

    @mock.patch("ptdbg_ascend.common", mock_common(), create=True)
    def test_set_dump_switch_mode_is_list(self):
        scope_list = ["Tensor_permute_1_forward", "Tensor_transpose_2_forward"]
        dump_util = hooks.DumpUtil
        hooks.set_dump_switch("ON", mode="list", scope=scope_list)
        self.assertEqual(dump_util.dump_switch_mode, "list")
        self.assertEqual(dump_util.dump_switch_scope, scope_list)
