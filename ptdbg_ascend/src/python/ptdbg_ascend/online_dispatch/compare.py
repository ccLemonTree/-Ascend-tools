import numpy as np
import pandas as pd
import torch
from ..compare.acc_compare import cosine_similarity, get_max_abs_err
from ..advisor.advisor import Advisor
from ..common.utils import check_compare_param, add_time_as_suffix, \
    print_warn_log, print_error_log, CompareException, Const, CompareConst, format_value

def compare_data(n_value, b_value):
    if isinstance(n_value, torch.Tensor) and isinstance(b_value, torch.Tensor):
        n_value = n_value.numpy()
        b_value = b_value.numpy()
    

 
    # 使用compare_by_op函数进行比较
    cos_sim, max_abs_err, err_msg = compare(n_value, b_value)

    # 创建一个DataFrame来保存结果
    result_df = pd.DataFrame({
        "cosine_similarity": [cos_sim],
        "max_absolute_error": [max_abs_err],
        "error_message": [err_msg]
    })

    # 将结果保存到CSV文件中
    result_df.to_csv("result.csv", index=False) 


def compare(n_value, b_value):
    if len(n_value.shape) == 0:
        if n_value.dtype == bool:
            n_value = n_value.astype(float)
            b_value = b_value.astype(float)
        max_abs_err, _ = get_max_abs_err(n_value, b_value)
        return "unsupported", max_abs_err, "This is type of scalar data, can not compare."
    if n_value.size == 0:
        return "unsupported", 0, "This is empty data, can not compare."
    if n_value.shape != b_value.shape:
        return CompareConst.SHAPE_UNMATCH, CompareConst.SHAPE_UNMATCH, "Shape of NPU and bench Tensor do not match. Skipped."
    if n_value.dtype != b_value.dtype:
        print_warn_log("Dtype of NPU and bench Tensor do not match")
        err_msg = " Dtype of NPU and bench Tensor do not match."
    else:
        err_msg = ""
    n_value = n_value.reshape(-1).astype(float)
    b_value = b_value.reshape(-1).astype(float)

    n_inf = np.isinf(n_value)
    b_inf = np.isinf(b_value)
    n_nan = np.isnan(n_value)
    b_nan = np.isnan(b_value) 
    if np.any(n_inf) or np.any(b_inf) or np.any(n_nan) or np.any(b_nan):
        if np.array_equal(n_inf, b_inf) and np.array_equal(n_nan, b_nan):
            n_value[n_inf] = 0
            b_value[b_inf] = 0
            n_value[n_nan] = 0
            b_value[b_nan] = 0
        else:
            return float('-inf'), float('inf'), "The position of inf/nan in NPU and bench Tensor do not match."
    cos_sim, message = cosine_similarity(n_value, b_value)
    err_msg += message
    max_abs_err, _ = get_max_abs_err(n_value, b_value)
    return cos_sim, max_abs_err, err_msg

