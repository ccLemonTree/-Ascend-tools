# ptdbg_ascend
# **PyTorch Model Accuracy Analyzer and Overflow/Underflow Detection Tool User Guide**

## **Application Scenarios**

It is time- and labor-consuming to locate an operator accuracy issue occurred during the debugging of a model or an operator. To simply the process, the Model Accuracy Analyzer tool is developed.  

Model Accuracy Analyzer injects hooks into PyTorch models to trace the inputs and outputs of forward and backward propagation of operators in computational graphs to check for computation accuracy errors, thereby accurately locating accuracy issues.  

The main application scenarios are as follows:

- The accuracy of a model decreases when it is ported from a CPU (or GPU) to an NPU. Model Accuracy Analyzer can compare the operator computation values on the NPU with those on the CPU (or GPU) to locate the issue.  
- The accuracy of a model decreases during each model, operator, or device iteration. Model Accuracy Analyzer can compare the operator computation values before and after an iteration to locate the issue.  

## **Exceptions**
1. The current dump operation checks whether the tensors are of the floating-point type, because only the floating-point type can be dumped.  
2. Only operators in the backward call link can be dumped. If operators are not in the link, only forward dump data can be obtained.  

## **Basic Principle of Model Accuracy Analyzer**

A commonly applicable method is to mount hooks to a model. When the model is propagated forward on the CPU, the hooks can trace and dump the input and output values of each layer. When the model is propagated backward, the hooks can trace and dump the gradient input and output values of each layer. Similarly, when the model is computed on the NPU, the corresponding data is recorded in the same way. By comparing the dumped values, Model Accuracy Analyzer calculates the cosine similarity and root mean squared error (RMSE) to locate and check the accuracy issues of NPU operators.  

Model Accuracy Analyzer dump data description: In actual application scenarios, a network model is usually large. Dumping the network-wide full data is time-consuming and the generated dump data file is large. Therefore, by default, we use only some network parameters and statistics for data dump to improve the efficiency. To dump full data, set the **sample** parameter in the **register_hook** function to **False** (the default value is **True**).  

![Figure 1](https://gitee.com/yanhuiling/pytorch/raw/v1.8.1-3.0.rc3/docs/en/PyTorch%20Model%20Accuracy%20Analyzer%20User%20Guide/figures/module_compare.png)  

Figure 1 shows the basic logic of accuracy comparison, which is simple and clear but has many problems.  

1. A large number of variables need to be controlled to ensure that the model structure parameters are consistent.
2. The same model computation process on different hardware devices may call different bottom-layer operators. As a result, the NPU operators may not match.  
3. The computation errors between the NPU and CPU/GPU may accumulate with model execution. As a result, the computation accuracies of the same operator cannot be matched for comparison due to the large input data difference.  
4. This comparison mechanism uses the API input and output on the GPU/CPU as the benchmark data for comparison. However, the corresponding benchmark data cannot be found for self-developed NPU APIs. Therefore, this mechanism does not support data dump and comparison in this scenario.  

The following figure shows the possible symptom of problem 2.  

![Figure 2](https://gitee.com/yanhuiling/pytorch/raw/v1.8.1-3.0.rc3/docs/en/PyTorch%20Model%20Accuracy%20Analyzer%20User%20Guide/figures/op_compare.png)

Because operators may be fused, incorrect matching or matching failures may occur when operators are matched one by one. For example, in figure 2, NPU operators **npu_op_1** and **npu_op_2** cannot match **cpu_op_k**, so they are skipped and the matching starts from **npu_op_3** and **cpu_op_3**.

### **Operator Matching Conditions**

Check whether two operators running on the CPU and NPU are the same.  

1. The names of the two operators are the same.  
2. The numbers of input and output tensors of the two operators and the shapes of each tensor are the same.  

If the preceding two conditions are met, the operators are considered as the same operator and can be successfully matched for accuracy comparison.  

### **Computation Accuracy Evaluation Metrics**

During computation accuracy matching, the computation results of the CPU or GPU operators must be accurate by default. The generated result .csv file contains the following attributes:
| Name  | NPU Tensor Dtype | Bench Tensor Dtype | NPU Tensor Shape | Bench Tensor Shape | Cosine | RMSE  | MAPE  |
| :---: | :--------------: | :----------------: | :--------------: | :----------------: | :----: | :---: | :---: |

Name, Dtype, and Shape describe the basic features of an operator. Cosine (cosine similarity), RMSE (root mean square error), and MAPE (mean absolute percentage error) are main accuracy evaluation metrics.

1. Cosine similarity (determines the similarity by calculating the cosine values of two vectors):

$$
   \Large
   cos(\theta) = \frac{\sum_{i=1}^{n} (\hat{y_{i}} \times y_{i})}
   {\sqrt{\sum_{i=1}^{n}\hat{y_{i}}} \times \sqrt{\sum_{i=1}^{n}y_{i}^{2}}}
$$
When the cosine angle is closer to 1, the two calculated tensors are more similar. In this process, NAN may exist because one of the vectors may be 0.

2. RMSE:

$$
    \Large
    RMSE = \sqrt{\frac{1}{n} \sum_{i=1}^{n} (\hat{y_{i}} - y_{i})^{2}}
$$
When the RMSE is closer to 0, the calculated mean error is smaller.

3. MAPE:

$$
    \Large 
    MAPE = \frac{1}{n} \sum_{i=1}^{n}|\frac{\hat{y_{i}} - y_{i}}{y_{i}}|
$$
MAPE measures the percentage of the computation error. The closer to 0, the better. However, if the actual computation result contains 0, the computation cannot be performed.


## Environment Setup

Prepare a Linux OS and install PyTorch 1.8 or PyTorch 1.11 on it.

- Linux OS

## Installation

### Installation from the Source Code

You can build the **ptdbg_ascend** software package from the source code and install it on an AI computing environment with NPUs or GPUs.  
> **ptdbg_ascend** has a strict version mapping with PyTorch. Before building from source code, ensure that [PyTorch 1.8 or 1.11](https://www.pytorch.org) has been correctly installed.

#### Download the source code.

```
git clone https://gitee.com/ascend/tools.git
cd tools/ptdbg_ascend
```

#### Configure the installation environment.

```BASH
bash ./configure
```

By default, the following interactive session window is displayed after you run the preceding command.  
> Your session may be different.

```BASH
Please specify the location of python with available pytorch v1.8/v1.11 site-packages installed. [Default is /usr/bin/python3]
(You can make this quiet by set env [ADAPTER_TARGET_PYTHON_PATH]):
```

Here, you are required to enter the path of the Python interpreter where PyTorch 1.8 or 1.11 is installed. If the default path is correct, press **Enter**. Otherwise, enter a correct Python interpreter path.  
> You can set the environment variable of **ADAPTER_TARGET_PYTHON_PATH** to block the pop-up of the interactive window. In this case, ensure that the Python interpreter path is valid; or you will also be required to enter a correct path.  

After you enter the path, it takes several seconds to check that your path is valid. After the configuration is complete, the following information is displayed:  
```BASH
Configuration finished
```

#### Configure CMake.

> Depending on your network conditions, it may take several minutes to download dependencies of **ptdbg_ascend** to complete the configuration.  

```
mkdir build
cd build
cmake ..
```

#### Execute compilation.

> Set a proper number of concurrent compilations according to the actual compilation environment to accelerate the compilation.

```BASH
make -j8
```

After the compilation is complete, the installation package is generated in the following path:

```
./ptdbg_ascend/dist/ptdbg_ascend-0.1-py3-none-any.whl
```

#### Perform installation.

Continue your execution.

```BASH
make install
```

Install **ptdbg_ascend** to the Python interpreter directory specified during configuration, or use **pip3** to install **ptdbg_ascend** to your desired location.

```
pip3 install ./ptdbg_ascend/dist/ptdbg_ascend-0.1-py3-none-any.whl --upgrade --force-reinstall
```

#### Interface Functions

Interface functions are used in dump configuration. See the following table:

| Function              | Description                                                                                                |
|-----------------|---------------------------------------------------------------------------------------------------|
| set_dump_path   | Sets the dump file path (including the file name). An example is **/var/log/dump/npu_dump.pkl**.  |
| set_dump_switch | Sets the dump range. This function is disabled by default if not set. The first parameter can be **ON** or **OFF**. To control the range of operators to be dumped, the second and third parameters are required, which are disabled by default.                         |
| seed_all        | Fixes the random number. Its parameter is the random number seed, which is defaulted to **1234**.                                                                         |
| register_hook   | Registers the dump callback function. For example, register the accuracy comparison hook using **register_hook(model, acc_cmp_dump)**.                                    |
| compare         | Functions as a comparison interface to compare the dump files of the GPU, CPU, and NPU. The third parameter is the directory for storing the comparison result.<br/>The file name is automatically generated with a timestamp and is in **compare_result_timestamp.csv** format. |
| parse           | Prints the stack and statistics information of a specified API (if available in the .pkl file). The first parameter is the .pkl file name, and the second parameter is the prefix of the API to be extracted, for example, **21_Torch_norm**.                 |

#### How to Use
(1) **seed_all** and **set_dump_path** are called at the beginning of the **main** function for training to avoid incomplete fixing of random numbers.  
(2) If the model is large and the dump is slow, you can locate an accuracy issue by using a two-step method from a coarse granularity to a fine granularity.  
   Step 1: Use downsampling dump to perform network-wide comparison to quickly locate possible issue points.  
        Downsampling dump dumps the sampled data and complete data statistics, including dtype, shape, max, min, and mean.  
   Step 2: Find the start point/start point range of the accuracy issue based on network-wide comparison, and then dump the complete data by specifying an API or API range for accurate analysis.  
(3) To control dump within a specified range, use the following method:  
```
# After the start range of the issue is preliminarily determined, you can dump the full data of a single API or a small range of APIs as follows:  
# Implementation mode: Use the second and third parameters of set_dump_switch to control the dump range.  

# Example 1: Specify an API or API list for dump.  
set_dump_switch("ON", mode=2, scope=["1478_Tensor_permute", "1484_Tensor_transpose", "1792_Torch_relue"])

# Example 2: Specify a range for dump. In this example, all APIs between 1000_Tensor_abs to 1484_Tensor_transpose_forward are dumped.  
set_dump_switch("ON", mode=3, scope=["1000_Tensor_abs", "1484_Tensor_transpose_forward"])

# Example 3: In stack mode, only stack information is dumped. In this example, stack information of all APIs between 1000_Tensor_abs to 1484_Tensor_transpose_forward" is dumped.  
set_dump_switch("ON", mode=4, scope=["1000_Tensor_abs", "1484_Tensor_transpose_forward"])
```
(4) Store dump data as follows:  
Accuracy comparison dump scenario  
Assume that the configured dump file name is **npu_dump.pkl**. The dump result consists of two parts:  
* The **npu_dump.** file contains the API name, dtype, shape, and statistics (max, min, mean) information of the dump data.  
* The **npu_dump_timestamp** folder contains dump data in NumPy format.  

The differences between the results of network-wide dump and range-specific dump are as follows:  
* For range-specific dump, **npu_dump.pkl** also contains the stack information.  

Overflow/Underflow detection dump scenario  
You do not need to configure the dump file name because it will be automatically generated in the current directory.  
* The .pkl file for overflow/underflow detection is named in the format of **Overflow_info_{timestamp}.pkl**. The timestamp varies each time the overflow/underflow occurs.  
  The .pkl file contains the API name, dtype, and shape information of the dump data (excluding the max, min, and mean statistics).  
* The dump data is complete tensor data and is stored in **Overflow_info_{timestamp}** in NumPy format.  

#### Scenario-Specific Examples
#### Scenario 1: Accuracy Issue Analysis in Training Scenarios
Step 1: Perform network-wide comparison in sampling mode to preliminarily locate the exception range.  
Dump data. Dump NPU and GPU/CPU data in downsampling mode. The sampling steps of the two comparison parties must be the same. The following uses the NPU as an example (GPU/CPU dump is basically the same):  
```
from ptdbg_ascend import *

# Fix random numbers before the main function starts.  
seed_all()
# Set the dump path (including the file name).
set_dump_path("./npu_dump.pkl")

...

# Register the hook function for accuracy comparison dump.  
# The first parameter is the model object, and the second parameter is the hook function for accuracy comparison dump, which must be set to acc_cmp_dump. This function is imported from ptdbg_ascend.
# The third parameter is the sampling step of dump.
# Sampling rules for data dump:
     Range of each tensor dump: (256 (front) + numbers obtained based on the sampling step + 256 (tail)). The max, min, mean values of the tensor are also dumped.
     Sampling step configuration: The value is an integer ranging from 1 to 100. The default value is 1, indicating full dump (no sampling).

# For example, if the sampling step is 2 (that is, sampling at an interval of one point), the sampling rate is 50%.
register_hook(model, acc_cmp_dump, dump_step=2)

...

# The dump function is disabled by default. Enable it.
# If dump is performed only in a specific step, enable the dump function before the iteration for dump starts and disable the function after the step ends.
set_dump_switch("ON")

...

# Disable the dump function after the step for dump ends.
set_dump_switch("OFF")

...

```

Compare the dump data.<br/>
```
from ptdbg_ascend import *

...

# After data dump is complete, compare the dumped NPU and GPU/CPU data. The directory in the second parameter of compare must be an existing directory.
Comparison example:
dump_result_param={
"npu_pkl_path": "./npu_dump.pkl",
"bench_pkl_path": "./gpu_dump.pkl",
"npu_dump_data_dir": "./npu_dump_20230104_13434",
"bench_dump_data_dir": "./gpu_dump_20230104_132544"
}
compare(dump_result_param, "./output", True)
```
Step 2: Narrow down the range for analysis.  
      You can also compare accuracies by dumping complete data within a specified API range.  
      During range-specific dump, the stack information is also dumped to help locate the API calling point.  
      The sample code contains only the settings that need to be adjusted based on the first step.  
```
# Set the dump path (including the file name). If the dump path is not reset, the network-wide dump data will be overwritten.  
set_dump_path("./npu_dump_scope.pkl")

...

# Register the hook function for accuracy comparison dump, and adjust dump_step to 1 to perform full dump.  
register_hook(model, acc_cmp_dump, dump_step=1)

...

# Use set_dump_switch to control the dump range.  
# Example 1: Specify an API or API list for dump.  
set_dump_switch("ON", mode=2, scope=["1478_Tensor_permute", "1484_Tensor_transpose", "1792_Torch_relue"])
# Example 2: Specify a range for dump. In this example, all APIs between 1000_Tensor_abs to 1484_Tensor_transpose_forward are dumped.  
set_dump_switch("ON", mode=3, scope=["1000_Tensor_abs", "1484_Tensor_transpose_forward"])
...
```
Analysis after range-specific dump  
You can compare the complete dump data, analyze the code based on the stack information, or reproduce the issue on a single API model.

#### Scenario 2: Extraction of Stack Information or Dump Data Statistics of a Specified API
Information about range-specific dump may contain multiple APIs, and the .pkl file is not intuitive. You can use the parse interface to clearly display the stack information and dump data statistics of a specified API.  
```
from ptdbg_ascend import *

# Extract the stack information and data statistics of API Torch_batch_normal of the 21st call from the dump information.
parse("./npu_dump.pkl", "21_Torch_batch_normal")
```

#### Scenario 3: Overflow/Underflow Detection Analysis (Available Only in NPU Scenarios)
##### 1. Dump API-level data when an API overflow/underflow is detected.

```
from ptdbg_ascend import *

# Fix random numbers at the start position of the main function.
seed_all()

...

# Register the hook for overflow/underflow detection.
# The first parameter is the model object, and the second parameter is the hook function for accuracy comparison dump, which must be set to overflow_check. This function is imported from ptdbg_ascend.
# The third parameter is the number of overflow/underflow detection times. For example, if it is set to 3, the training stops when the third overflow/underflow is detected.

# Example: Exit after the second overflow/underflow is detected.
register_hook(model, overflow_check, overflow_nums=2)

...
```
##### 2. Dump ACL-level data when an API overflow/underflow is detected.
```
from ptdbg_ascend import *

# Fix random numbers at the start position of the main function.
seed_all()

...

# Register the hook for overflow/underflow detection.
# The first parameter is the model object, and the second parameter is the hook function for accuracy comparison dump, which must be set to overflow_check. This function is imported from ptdbg_ascend.
# The third parameter is the number of overflow/underflow detection times. For example, if it is set to 3, the training stops when the third overflow/underflow is detected. By default, this parameter is not set. Once an overflow/underflow is detected, the training stops.
# The fourth parameter is dump_mode, which controls the mode for dumping the overflow/underflow API. The default value is api. To further dump ACL data, set dump_mode to acl.
# The fifth parameter is dump_config, which indicates the ACL dump configuration file. When dump_mode is set to acl, this parameter is mandatory. Example: dump_config='/home/xxx/dump.json'

# Example: Exit after one overflow/underflow is detected, and dump data of the overflow/underflow API by the ACL granularity.
register_hook(model, overflow_check, dump_mode='acl', dump_config='/home/xxx/dump.json')

...
```
##### Configuration example of dump.json
```
{
 "dump":
 {
         "dump_list":[],
         "dump_path":"/home/HwHiAiUser/dump/output",
         "dump_mode":"all",
         "dump_op_switch":"on"
 }
}
```
##### dump.json parameters
| Field              | Remarks                                                                                                |
|-----------------|---------------------------------------------------------------------------------------------------|
| dump_list   | Operator model whose data is to be dumped. Leave this parameter empty.                                         |
| dump_path   | Directory where dump data files are stored in the operating environment. The value can be an absolute path or a relative path. <br>* An absolute path starts with a slash (/), for example, **/home/HwHiAiUser/output**.<br>* A relative path starts with a directory name, for example, **output**. <br>For example, if **dump_path** is set to **/home/HwHiAiUser/output**, the dump data files are generated under the **/home/HwHiAiUser/output** directory in the operating environment. |
| dump_mode   | Data dump mode. The options as follows:<br>* **output** (default): dumps operator outputs.<br>* **input**: dumps operator inputs.<br>*  **all**: dumps both operator inputs and outputs.|
| dump_op_switch   | Data dump switch of a single-operator model. The options are as follows: <br>* **off** (default): disables single-operator model dump. <br>* **on**: enables single-operator model dump.|

##### Dump path description
The collected dump data is generated in the *{dump_path}/{time}/{deviceid}/{model_id}* directory, for example, **/home/HwHiAiUser/output/20200808163566/0/0**.
```
├── 20230131172437
│   └── 1
│       ├── 0
│       │   ├── Add.Add.45.0.1675157077183551
│       │   ├── Cast.trans_Cast_0.31.0.1675157077159449
│       │   ├── Cast.trans_Cast_5.43.0.1675157077180129
│       │   ├── MatMul.MatMul.39.0.1675157077172961
│       │   ├── Mul.Mul.29.0.1675157077155731
│       │   ├── NPUAllocFloatStatus.NPUAllocFloatStatus.24.0.1675157077145262
│       │   ├── TransData.trans_TransData_1.33.0.1675157077162791
│       │   └── TransData.trans_TransData_4.41.0.1675157077176648
│       ├── 1701737061
│       │   └── Cast.trans_Cast_2.35.0.1675157077166214
│       ├── 25
│       │   └── NPUClearFloatStatus.NPUClearFloatStatus.26.0.1675157077150342
│       └── 68
│           └── TransData.trans_TransData_3.37.0.1675157077169473
```
##### Precautions
Principle: Enable the ACL dump mode for the overflow/underflow phase, and execute the overflow/underflow API again and dump its data.
* For a forward overflow/underflow API, you can accurately execute it again based on the preceding principle to obtain all of its ACL data.  
* In backward scenarios, due to the torch backward automation mechanism, only loss.backward (backward entry) can be executed again. Therefore, the ACL data of the entire backward process is obtained.

## Contributions Welcome

Before pushing your code, ensure that the basic function test and network test have been completed.

## Release Notes

For details about the release notes, see [RELEASE](RELEASE.md).
