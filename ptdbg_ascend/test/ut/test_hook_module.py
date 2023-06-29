# coding=utf-8
import unittest
from ptdbg_ascend.dump import utils as hooks

class TestUtilsMethods(unittest.TestCase):
    def test_call(self):
        dump_util = hooks.DumpUtil
        dump_util.dump_switch = "ON"
        dump_util.dump_switch_mode = "all"
        dump_util.dump_init_enable = True
        dump_util.dump_switch_scope = []
        dump_util.dump_api_list = []
        dump_util.dump_filter_switch = "ON"
        dump_util.dump_count = 0
        self.assertEqual(dump_util.dump_switch, "ON")
        self.assertEqual(dump_util.dump_switch_mode, "all")
        self.assertTrue(dump_util.dump_init_enable)
        self.assertEqual(dump_util.dump_switch_scope, [])
        self.assertEqual(dump_util.dump_api_list, [])
        self.assertEqual(dump_util.dump_filter_switch, "ON")
        self.assertEqual(dump_util.dump_count, 0)

    def test_initialize_hook_when_tensor_is_hooked(self):
        dump_util = hooks.DumpUtil
        dump_util.initialize_hook("Tensor")
        self.assertEqual(dump_util.dump_switch, "ON")
        self.assertEqual(dump_util.dump_switch_mode, "all")
        self.assertTrue(dump_util.dump_init_enable)
        self.assertEqual(dump_util.dump_switch_scope, ["Tensor"])
        self.assertEqual(dump_util.dump_api_list, [])
        self.assertEqual(dump_util.dump_filter_switch, "ON")
        self.assertEqual(dump_util.dump_count, 0)

    def test_initialize_hook_when_torch_is_hooked(self):
        dump_util = hooks.DumpUtil
        dump_util.initialize_hook("torch")
        self.assertEqual(dump_util.dump_switch, "ON")
        self.assertEqual(dump_util.dump_switch_mode, "all")
        self.assertTrue(dump_util.dump_init_enable)
        self.assertEqual(dump_util.dump_switch_scope, ["torch"])
        self.assertEqual(dump_util.dump_api_list, [])
        self.assertEqual(dump_util.dump_filter_switch, "ON")
        self.assertEqual(dump_util.dump_count, 0)

    def test_initialize_hook_when_functional_is_hooked(self):
        dump_util = hooks.DumpUtil
        dump_util.initialize_hook("functional")
        self.assertEqual(dump_util.dump_switch, "ON")
        self.assertEqual(dump_util.dump_switch_mode, "all")
        self.assertTrue(dump_util.dump_init_enable)
        self.assertEqual(dump_util.dump_switch_scope, ["functional"])
        self.assertEqual(dump_util.dump_api_list, [])
        self.assertEqual(dump_util.dump_filter_switch, "ON")
        self.assertEqual(dump_util.dump_count, 0)

    def test_initialize_hook_when_vf_is_hooked(self):
        dump_util = hooks.DumpUtil
        dump_util.initialize_hook("vf")
        self.assertEqual(dump_util.dump_switch, "ON")
        self.assertEqual(dump_util.dump_switch_mode, "all")
        self.assertTrue(dump_util.dump_init_enable)
        self.assertEqual(dump_util.dump_switch_scope, ["vf"])
        self.assertEqual(dump_util.dump_api_list, [])
        self.assertEqual(dump_util.dump_filter_switch, "ON")
        self.assertEqual(dump_util.dump_count, 0)

    def test_initialize_hook_when_npuOp_is_hooked(self):
        dump_util = hooks.DumpUtil
        dump_util.initialize_hook("npuOp")
        self.assertEqual(dump_util.dump_switch, "ON")
        self.assertEqual(dump_util.dump_switch_mode, "all")
        self.assertTrue(dump_util.dump_init_enable)
        self.assertEqual(dump_util.dump_switch_scope, ["npuOp"])
        self.assertEqual(dump_util.dump_api_list, [])
        self.assertEqual(dump_util.dump_filter_switch, "ON")
        self.assertEqual(dump_util.dump_count, 0)

    def test_register_hook(self):
        dump_util = hooks.DumpUtil
        dump_util.register_hook("Tensor", "permute", "forward")
        self.assertEqual(dump_util.dump_switch, "ON")
        self.assertEqual(dump_util.dump_switch_mode, "all")
        self.assertTrue(dump_util.dump_init_enable)
        self.assertEqual(dump_util.dump_switch_scope, ["Tensor"])
        self.assertEqual(dump_util.dump_api_list, [])
        self.assertEqual(dump_util.dump_filter_switch, "ON")
        self.assertEqual(dump_util.dump_count, 0)

    def test_init_dump_config(self):
        dump_util = hooks.DumpUtil
        dump_util.init_dump_config()
        self.assertEqual(dump_util.dump_switch, "OFF")
        self.assertEqual(dump_util.dump_switch_mode, "all")
        self.assertFalse(dump_util.dump_init_enable)
        self.assertEqual(dump_util.dump_switch_scope, [])
        self.assertEqual(dump_util.dump_api_list, [])
        self.assertEqual(dump_util.dump_filter_switch, "OFF")
        self.assertEqual(dump_util.dump_count, 0)

    def test_wrap_functional_ops_and_bind(self):
        dump_util = hooks.DumpUtil
        dump_util.wrap_functional_ops_and_bind()
        self.assertEqual(dump_util.dump_switch, "ON")
        self.assertEqual(dump_util.dump_switch_mode, "all")
        self.assertTrue(dump_util.dump_init_enable)
        self.assertEqual(dump_util.dump_switch_scope, ["functional"])
        self.assertEqual(dump_util.dump_api_list, [])
        self.assertEqual(dump_util.dump_filter_switch, "ON")
        self.assertEqual(dump_util.dump_count, 0)

    def test_get_functional_ops(self):
        dump_util = hooks.DumpUtil
        ops = dump_util.get_functional_ops()
        self.assertEqual(ops, [])

    def test_get_tensor_ops(self):
        dump_util = hooks.DumpUtil
        ops = dump_util.get_tensor_ops()
        self.assertEqual(ops, [])
    
    def test_wrap_tensor_ops_and_bind(self):
        dump_util = hooks.DumpUtil
        dump_util.wrap_tensor_ops_and_bind()
        self.assertEqual(dump_util.dump_switch, "ON")
        self.assertEqual(dump_util.dump_switch_mode, "all")
        self.assertTrue(dump_util.dump_init_enable)
        self.assertEqual(dump_util.dump_switch_scope, ["Tensor"])
        self.assertEqual(dump_util.dump_api_list, [])
        self.assertEqual(dump_util.dump_filter_switch, "ON")
        self.assertEqual(dump_util.dump_count, 0)

    def test_get_torch_ops(self):
        dump_util = hooks.DumpUtil
        ops = dump_util.get_torch_ops()
        self.assertEqual(ops, [])

    def test_wrap_torch_ops_and_bind(self):
        dump_util = hooks.DumpUtil
        dump_util.wrap_torch_ops_and_bind()
        self.assertEqual(dump_util.dump_switch, "ON")
        self.assertEqual(dump_util.dump_switch_mode, "all")
        self.assertTrue(dump_util.dump_init_enable)
        self.assertEqual(dump_util.dump_switch_scope, ["torch"])
        self.assertEqual(dump_util.dump_api_list, [])
        self.assertEqual(dump_util.dump_filter_switch, "ON")
        self.assertEqual(dump_util.dump_count, 0)

    def test_get_vf_ops(self):
        dump_util = hooks.DumpUtil
        ops = dump_util.get_vf_ops()
        self.assertEqual(ops, [])

    def test_wrap_vf_ops_and_bind(self):
        dump_util = hooks.DumpUtil
        dump_util.wrap_vf_ops_and_bind()
        self.assertEqual(dump_util.dump_switch, "ON")
        self.assertEqual(dump_util.dump_switch_mode, "all")
        self.assertTrue(dump_util.dump_init_enable)
        self.assertEqual(dump_util.dump_switch_scope, ["vf"])
        self.assertEqual(dump_util.dump_api_list, [])
        self.assertEqual(dump_util.dump_filter_switch, "ON")
        self.assertEqual(dump_util.dump_count, 0)