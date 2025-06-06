# 用户配置参数
AISBench Benchmark 支持通过 [**命令行参数（CLI）**](#命令行参数
) 和 [**配置常量文件**](#配置常量文件参数) 两种方式，自定义推理模式和评测流程。

## 命令行参数

命令行参数 `[OPTIONS]` 的基本调用格式：
```bash
ais_bench [OPTIONS]
```
### 参数说明
根据执行场景，命令行参数分为三大类：

- 公共参数
- 精度测评参数（仅在 `--mode` 为 `all、infer、eval` 或 `viz` 时生效）
- 性能测评参数（仅在 `--mode` 为 `perf` 或 `perf_viz` 时生效）

`精度测评参数`只有在`--mode`参数指定为`"all", "infer", "eval", "viz"`时生效，`性能测评参数`只有在`--mode`参数指定为`"perf", "perf_viz"`时生效，`公共参数`则不区分任务执行模式，在所有模式下均可指定。

### 公共参数
适用于所有模式，可同时与精度或性能参数联合使用。
| 参数| 说明| 示例|
| ---- | ---- | ----|
| `--models`| 指定模型配置名称。可传入多个；与 `--config` 二选一。详情参考[支持的模型](./models.md#支持的模型)| `--models vllm_api_general`  |
| `--datasets`   | 指定数据集配置名称。可传入多个；与 `--config` 二选一。详情参考[支持的数据集类型](./datasets.md#支持数据集类型)| `--datasets gsm8k_gen`    |
| `--summarizer` | 指定结果汇总策略。详情参考[支持的数据集类型](./summarizer.md#支持的结果汇总任务) | `--summarizer medium`|
| `--mode` 或 `-m`| 运行模式，可选：`all`、`infer`、`eval`、`viz`、`perf`、`perf_viz`；默认 `all`。<br>详细请见 [运行模式说明](./mode.md)。 | `--mode infer`<br>`-m all`|
| `--work-dir` 或 `-w`     | 指定评测工作目录，用于保存输出结果。默认 `outputs/default`。| `--work-dir /path/to/work`<br>`-w /path/to/work` |
| `--config-dir` | 定制配置文件所在目录，默认 `ais_bench/benchmark/configs`。    | `--config-dir /xxx/xxx`   |
| `--debug` | 开启 Debug 模式，日志会打印到终端。    | `--debug`   |
| `--dry-run`    | 开启 Dry Run 模式，仅打印命令，不执行任务。  | `--dry-run` |
| `--max-workers-per-gpu` | 预留参数，暂不支持。 | `--max-workers-per-gpu 1` |
| `--merge-ds`   | 开启同类数据集合并推理（同一任务多数据集一起跑）。| `--merge-ds`|

### 精度测评参数
仅在模式为 `all、infer、eval` 或 `viz` 时有效。
| 参数| 说明  | 示例|
| ---- | ---- | ---- |
| `--reuse` 或 `-r`| 指定已有工作目录下的时间戳，继续执行并覆盖原有结果。若不加参，则自动选取 `--work-dir` 下最新时间戳。| `--reuse 20250126_144254`<br>`-r 20250126_144254` |
| `--max-num-workers`   | 并行任务数，范围 `[1, CPU 核数]`，默认 `1`。在 Continuous Batch 或性能模式下无效。  | `--max-num-workers 2` |
| `--dump-eval-details` | 导出精度评测过程日志细节。  | `--dump-eval-details` |
| `--dump-extract-rate` | 导出评测速度统计信息。    | `--dump-extract-rate` |
| `--disable-cb`  | 关闭 Continous Batch 推理（仅对服务化 API 类型模型生效）。开启 CB 时会并发多个进程，单进程并发上限 500。<br>禁用后恢复单进程模式，且 `--max-num-workers` 生效。 | `--disable-cb`  |

### 性能测评参数
仅在模式为 `perf` 或 `perf_viz` 时有效。
| 参数| 说明| 示例 |
| ---- | ---- | ---- |
| `--num-prompts` | 指定数据集评测条数，整型，默认全量数据集。 | `--num-prompts 500` |


## 配置常量文件参数

部分全局常量不区分任务类型，推荐保持默认；如需自定义，可编辑常量文件：[`global_consts.py`](../../ais_bench/benchmark/global_consts.py)配置。
当前支持的参数配置如下：
| 参数| 说明| 可配置范围 |
| ---- | ---- | ---- |
|`WORKERS_NUM`|请求发送所用的进程数。 默认为0， 根据用户配置的请求最大并发数自动分配|[0, cpu核数]|