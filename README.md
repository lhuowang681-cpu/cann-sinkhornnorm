# SinkhornNorm · AscendC 决赛算子

使用 AscendC 融合 logits 切分、sigmoid 门控、稳定 softmax 与固定轮数的行列归一化，单次调用启动一个 kernel，输出 FP32 的 `pre`、`post`、`comb`。

**西南赛区决赛第七名。** 历史正式公开评测点耗时 **32.96 → 28.73 µs，延迟下降 12.83%**。该数据属于保留的平台基线，最后整合版没有自身正式分数。详见[性能与成绩](docs/PERFORMANCE.md)。

| 目录 | 内容 |
| --- | --- |
| `src/current/` | 最后采用的完整整合版，包含自主 G8 调度组件和通用回退 |
| `src/platform-baseline/` | 有正式 Pass 回执的历史基线 |
| `harness/` | FP32 CPU 参考、生成器、检查、CANN 构建及完整 Task A/B |
| `problem/` | 原始题面与计算约束 |
| `docs/` | 性能说明和脱敏后的关键证据 |

小矩阵采用合批、向量布局和尾批调度，较大矩阵按资源选择驻留、分块与因子表示。Host 负责形状、资源与启动计划，Device 完成计算，保留实际 `2I−1` 次归一化和题面 eps 位置。

## 使用

CPU 参考依赖 Python、NumPy、PyTorch；设备构建需要 Linux、Ascend NPU、CANN 9.0.0、ASC 编译器及 CMake。两个源码目录均有本地 harness 桥接文件。

```bash
pip install -r requirements.txt
# 只生成清单，不连接设备
python harness/h.py plan --suite quick --cores 40 --out quick52.json

# 在已配置的 NPU 主机执行，环境值按实际设备填写
export CANN_SDK_ROOT=/path/to/ascend-toolkit
export NPU_ARCH=dav-2201
python harness/h.py build --src src/current
# 使用上一命令的 BUILD_DIR 与实际物理 device 编号
python harness/h.py quick --build-dir /path/to/BUILD_DIR --device 0 --checker local_strict
```

赛事单文件为对应目录的 `kernel.asc`，需由平台入口提供 `TensorGroupInfo` 类型；本地桥接已包含该定义。仓库不含登录、SSH 或平台自动提交配置。

历史整合版通过 22 项严格检查、quick52、15 个本地代表点完整 Task 和官方样例。有限回归不证明全部输入域；零或极小 eps、极端输入存在历史严格诊断限制。本次依据既有证据整理，未重新执行测试。

初赛：[AddRmsNormBias](https://github.com/lhuowang681-cpu/cann-addrmsnormbias)。

