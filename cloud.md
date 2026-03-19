# SimAI 项目上下文速览（供 AI 助手快速参考）

> 本文件用于在后续对话中帮助 AI 助手快速理解 SimAI 项目的全貌与用户的研究目标，避免重复探索代码库。

---

## 1. 项目概述

**SimAI** 是阿里巴巴开发的、专用于模拟大型 AI 数据中心通信性能的仿真框架。其核心目标是：在真实部署前，对大语言模型（LLM）训练/推理时的集体通信（AllReduce、AllToAll 等）在不同网络拓扑、路由算法、硬件配置下进行性能预测与分析。

**代码库路径：** `/home/runner/work/SimAI/SimAI`

**主要子目录：**
```
aicb/                          # AI Compute Benchmark（子模块）
SimCCL/                        # Simplified Collective Communication Library（子模块）
astra-sim-alibabacloud/        # 核心模拟引擎（主体代码在此）
  astra-sim/                   # 系统层、工作负载层、网络前端接口
    system/                    # Sys.cc / MockNcclGroup.cc 等
    workload/                  # Workload.cc
    network_frontend/
      ns3/                     # NS-3 详细网络模拟后端
      analytical/              # 解析模型后端（LogGP，极快）
      phynet/                  # 物理 RDMA 流量注入后端
  inputs/
    config/SimAI.conf          # NS-3 仿真主配置文件
    topo/gen_Topo_Template.py  # 拓扑生成脚本
ns-3-alibabacloud/             # NS-3 网络模拟器（子模块）
vidur-alibabacloud/            # 多请求推理调度模拟器
example/
  workload_analytical.txt      # 训练工作负载示例（1791行）
  microAllReduce.txt           # AllReduce 微基准示例
  busbw.yaml                   # 总线带宽配置
scripts/build.sh               # 构建脚本
```

---

## 2. 四大核心组件详解

### 2.1 AICB（AI Compute Benchmark）
- **位置：** `aicb/`（子模块）
- **职责：** 根据真实 GPU 性能 Profile，为指定 LLM 模型（含 MoE 架构）生成训练/推理工作负载描述文件。
- **支持模型：** DeepSeek-V3-671B、Qwen3-MoE-235B、Qwen3-Next-80B 等 MoE 模型，以及 LLaMA 系列密集模型。
- **支持并行策略：** TP（张量并行）、DP（数据并行）、PP（流水线并行）、EP（专家并行）。
- **输出：** 工作负载文本文件，每行描述一个 Transformer 层的集体通信操作及计算时间。
- **MoE 特有操作：** `ALLTOALL_EP`（专家路由）、`ALLGATHER_DP_EP`、`REDUCESCATTER_DP_EP`。

**工作负载文件格式示例：**
```
HYBRID_TRANSFORMER_FWD_IN_BCKWD model_parallel_NPU_group: 2 ep: 16 pp: 12 ...
1789
embedding_layer  -1 556000 ALLREDUCE 16777216 1 NONE 0 1 NONE 0 1
mlp_moelayer     -1 1 ALLTOALL_EP 100663296 1 ALLTOALL_EP 100663296 1 NONE 0 100
```

### 2.2 SimCCL（Simplified Collective Communication Library）
- **位置：** `SimCCL/`（子模块）
- **职责：** 将集体通信操作（AllReduce、AllGather、ReduceScatter、AllToAll 等）分解为点对点流（P2P flows）。
- **算法：** Ring、DoubleBinaryTree、HalvingDoubling、AllToAll 等。
- **输出：** 具体的发送方→接收方流描述（sender, receiver, flow_size, tag）。
- **在 astra-sim 中的位置：** `astra-sim/system/MockNcclGroup.cc` 实现了类似 NCCL 的集体算法分解。

### 2.3 astra-sim-alibabacloud（核心仿真系统层）
- **位置：** `astra-sim-alibabacloud/astra-sim/`
- **职责：** 离散事件仿真引擎，协调工作负载执行、集体通信调度与网络后端。
- **核心文件：**
  - `system/Sys.hh / Sys.cc`：主调度器，管理通信流、并行度、事件队列。
  - `workload/Workload.cc`：解析 AICB 工作负载文件，驱动仿真进度。
  - `network_frontend/`：三种网络后端的抽象接口（`AstraNetworkAPI`）。
- **网络后端选择：**
  - `NS3`：精确包级仿真（慢，精度高）
  - `Analytical`：LogGP 解析模型（快，设计空间探索）
  - `PhyNet`：物理 RDMA 流量注入（用于真实集群）
- **关键接口：** `sim_send()`, `sim_recv()`, `sim_schedule()`, `sim_get_time()`

### 2.4 ns-3-alibabacloud（网络仿真器）
- **位置：** `ns-3-alibabacloud/`（子模块）
- **职责：** 提供精确的包级网络仿真，支持 RDMA、QCN 拥塞控制、PFC 流量控制、交换机建模。
- **集成方式：** astra-sim 通过 `network_frontend/ns3/entry.h` 中的 `SendFlow()` 函数向 NS-3 注入流。
- **支持特性：** NVSwitch（GPU 互联）、ASW/PSW/DSW（数据中心交换机层次）、静态 IPv4 路由、QCN、DCTCP、PFC、NVLS。
- **输出：** FCT（流完成时间）、包级 trace、PFC 日志、队列长度监控、带宽监控。

---

## 3. 组件协作流程

```
[AICB] 生成工作负载文件（.txt）
    ↓ 输入
[astra-sim Workload 层] 解析并驱动仿真进度
    ↓ 调用
[astra-sim System 层 (Sys.cc)] 集体通信调度与分解
    ↓ 调用 SimCCL/MockNcclGroup
[点对点流列表] （sender, receiver, size, tag）
    ↓ 调用 AstraNetworkAPI::sim_send/sim_recv
[NS-3 Backend / entry.h::SendFlow()]
    ↓ 注入
[ns-3-alibabacloud 网络仿真器]
    ↓ 输出
[FCT、延迟、吞吐量指标]
```

---

## 4. 现有拓扑支持情况

**拓扑生成脚本：** `astra-sim-alibabacloud/inputs/topo/gen_Topo_Template.py`

**已支持拓扑：**
| 拓扑名称 | 说明 |
|---------|------|
| Spectrum-X | 阿里巴巴高性能互联 |
| AlibabaHPN | 阿里巴巴 HPN 架构 |
| Rail_Optimized_SingleToR | 单 ToR 机架优化 |
| Rail_Optimized_DualToR_SinglePlane | 双 ToR 单平面 |
| DCN+ | 数据中心网络增强版 |

**拓扑文件格式：**
```
# 第1行：nodes gpu_per_server nv_switches total_switches links gpu_type
# 第2行：所有交换机节点 ID 列表
# 后续行：每条链路
src_id dst_id bandwidth_bps latency_ns error_rate
```

**目前尚不支持：** Dragonfly、Fat-Tree、BCube 等 HPC 经典拓扑（需手动添加）。

---

## 5. 用户研究目标（重要背景）

用户希望研究：**带有光交换机（OCS, Optical Circuit Switch）的 Dragonfly 网络在大语言模型 MoE 下的性能表现。**

**实验计划（分两阶段）：**
1. **阶段一：** 实现不带 OCS 的普通 Dragonfly 网络，测试其在 MoE 工作负载下的性能基准。
2. **阶段二：** 在 Dragonfly 基础上引入 OCS 模型，对比有/无光交换机时的性能差异。

**关键技术要素：**
- Dragonfly 拓扑结构与路由（UGAL、最短路径路由）
- MoE 工作负载（AICB 生成，ALLTOALL_EP 为核心操作）
- 流模型注入（SimCCL 分解 → ns-3 SendFlow）
- OCS 模型（电路重配置延迟、带宽建模）

---

## 6. 关键配置文件

| 文件 | 用途 |
|------|------|
| `astra-sim-alibabacloud/inputs/config/SimAI.conf` | NS-3 仿真主参数（QCN、PFC、流文件路径等） |
| `example/busbw.yaml` | 解析模型总线带宽参数 |
| `example/workload_analytical.txt` | 训练工作负载示例 |
| `example/microAllReduce.txt` | AllReduce 微基准 |

**SimAI.conf 关键参数：**
```
ENABLE_QCN 1
USE_DYNAMIC_PFC_THRESHOLD 1
PACKET_PAYLOAD_SIZE 9000
FLOW_FILE flow1.txt
FCT_OUTPUT_FILE fct.txt
TRACE_OUTPUT_FILE trace.txt
PFC_OUTPUT_FILE pfc.txt
```

---

## 7. 构建与运行命令

```bash
# 构建 NS-3 后端
./scripts/build.sh -c ns3

# 构建解析后端
./scripts/build.sh -c analytical

# 运行解析模拟（快速）
./bin/SimAI_analytical -w example/workload_analytical.txt \
  -g 9216 -g_p_s 8 -r test- -busbw example/busbw.yaml

# 生成拓扑文件
python3 ./astra-sim-alibabacloud/inputs/topo/gen_Topo_Template.py \
  -topo Spectrum-X -g 128 -gt A100 -bw 100Gbps -nvbw 2400Gbps

# 运行 NS-3 详细仿真
AS_SEND_LAT=3 AS_NVLS_ENABLE=1 ./bin/SimAI_simulator \
  -t 16 -w ./example/microAllReduce.txt \
  -n ./Spectrum-X_128g_8gps_100Gbps_A100 \
  -c astra-sim-alibabacloud/inputs/config/SimAI.conf
```

---

## 8. 后续任务提示

当用户继续提交以下任务时，请参考对应章节：

| 任务 | 参考位置 |
|------|---------|
| 添加 Dragonfly 拓扑 | `gen_Topo_Template.py`，参考 Spectrum-X 实现 |
| 配置 Dragonfly 路由 | `ns3/entry.h`，全局路由管理器 `GlobalRouteManager` |
| 获取 MoE 工作负载 | `aicb/` 子模块，ALLTOALL_EP 操作 |
| 流模型注入 NS-3 | `network_frontend/ns3/entry.h::SendFlow()` |
| 添加 OCS 模型 | 在 `ns-3-alibabacloud/` 中添加新节点类型或 `network_frontend/` 新后端 |

---

*本文件由 GitHub Copilot 自动生成，生成时间：2026-03-19*
