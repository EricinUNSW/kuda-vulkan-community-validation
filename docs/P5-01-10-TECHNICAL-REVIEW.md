# KUDA P5-01～P5-10 阶段性技术成果与突破评估

**报告范围：** P5-01 至 P5-10  
**报告性质：** 阶段性技术复盘，不是部署记录汇编  
**评估口径：** 区分已经实现的机制、测试脚本规定的验证、当前可直接查阅的运行结果，以及尚未证明的性能结论。

---

## 一、执行摘要

P5-01～P5-10 并不是单纯的环境部署、依赖安装或硬件识别阶段。它们构成了 KUDA 从“能够在 Linux 上构建和运行”走向“能够通过统一 KUDA API 驱动非 CUDA GPU 执行计算”的第一段实质性技术路线。

这一阶段最重要的进展有三项：

1. **建立 Vulkan 后端并接入 KUDA API。** P5-01 先用独立 Vulkan 程序证明硬件计算路径可用；P5-02 再把 Vulkan 设备、上下文、内存、模块和 Kernel Launch 接入 KUDA 后端接口。这是从“Vulkan 能算”跨到“KUDA 能通过 Vulkan 调度 GPU”的关键一步。
2. **从单 Kernel 走向 GPU 内部算子链。** P5-03 将后端扩展到 VectorAdd、GEMM、ReLU，并验证 GEMM→ReLU 的 GPU 连续执行；P5-04 将算子集合扩展到七个，覆盖 RMSNorm、RoPE、SiLU、Softmax 等 Transformer 常见算子。
3. **开始优化提交路径，而不只是优化 Shader。** P5-06、P5-07、P5-08 分别研究命令资源复用、Descriptor 复用和运行时策略选择；P5-09 引入显式分组提交，把多次 Kernel Dispatch 记录进同一个 Vulkan Command Buffer，再统一提交和等待。

P5-10 则把注意力转向内存拓扑：早期后端选择内存时优先满足 `HOST_VISIBLE | HOST_COHERENT`，但并不优先选择 `DEVICE_LOCAL`。这为后续研究 GPU-local memory、staging 和传输路径提供了直接的问题线索。

**总体判断：P5-01～P5-10 已经出现非平凡的架构成果。** 最有分量的不是某个单独算子跑通，而是 KUDA 已经形成了一个可通过 KUDA API 驱动 Vulkan Compute 的实验性后端，并且开始具备跨厂商运行、算子链执行和批量提交的雏形。

但必须限定成果边界：这仍是一个实验性 Vulkan BSP，不等于完整 CUDA Driver API 兼容层，也不等于已经具备生产级 Transformer 训练或推理能力。早期 Shader 使用固定 ABI 和受信任的 SPIR-V 注册表；常规 Launch 是同步路径；Stream/Event 仍有大量不支持项；P5-10 尚未完成内存策略改造。

---

## 二、阶段总览

| 阶段 | 核心工作 | 技术性质 | 主要意义 |
|---|---|---|---|
| P5-01 | Host 构建补丁验证、独立 Vulkan VectorAdd 探针 | 构建与硬件计算打通 | 证明 Linux Host 构建路径和 Vulkan 硬件计算路径可用 |
| P5-02 | KUDA Vulkan BSP 初版 | 后端架构 | 将 Vulkan 设备和计算能力接入 KUDA API |
| P5-03 | 多 Shader 注册表、GEMM→ReLU | 算子执行模型 | 从单 Kernel 扩展到 GPU 内连续多 Kernel |
| P5-04 | 七 Kernel Transformer 算子集合 | 计算能力扩展 | 形成初步 AI 算子链 |
| P5-05 | Vulkan Validation、同步验证、性能基线 | 正确性与工程审计 | 检查资源、同步和边界问题，建立基线 |
| P5-05a/b | ASan/Vulkan Loader 最小复现与私有 Loader 调查 | 工具链问题定位 | 区分 KUDA 代码问题和外部 Loader/驱动路径问题 |
| P5-06 | Command Pool、Command Buffer、Fence 复用 | 提交开销优化 | 避免每次 Launch 都创建和销毁命令资源 |
| P5-07 | Descriptor Pool / Descriptor Set 复用 | 绑定资源优化 | 减少每次 Launch 的 Descriptor 创建成本 |
| P5-08 | Transient/Persistent/Auto Descriptor 策略 | 策略选择 | 同一后端二进制比较不同厂商上的 Descriptor 策略 |
| P5-09 | 显式 Grouped Submission | 执行模型优化 | 多次 Dispatch 录制为一组，减少 Queue Submit/Wait 次数 |
| P5-10 | GPU Memory Topology 调查 | 瓶颈定位 | 识别早期内存分配策略与 GPU-local memory 的关系 |

---

## 三、逐阶段技术分析

### P5-01：从 Host 构建验证到真实 Vulkan 硬件计算

P5-01 同时处理了两个不同层次的问题。

**第一层：KUDA Host 构建路径。**

脚本对 `0001-kuda-host-build.patch` 执行 `git apply --check` 和实际应用，然后分别构建 Release 与启用 Sanitizer 的 Debug 配置，并运行 CTest。其目标是验证 Host 构建不再依赖额外的 `KUDA_SOURCE_DIR` 覆盖参数。

需要说明：当前可查阅材料包含 P5-01 验证脚本，但没有单独保留该补丁的完整 Diff。因此本报告能确认其验证目标和构建流程，不能据此断言补丁具体修改了哪些 CMake 细节。

**第二层：独立 Vulkan 硬件计算探针。**

脚本生成并编译一个 Vulkan Compute VectorAdd：

- GLSL 编译为 SPIR-V；
- 使用 `spirv-val` 验证 SPIR-V；
- 枚举物理设备并按 Vendor ID 选择 NVIDIA 或 AMD；
- 创建 Compute Queue、Storage Buffer、Descriptor、Pipeline、Command Buffer 和 Fence；
- Dispatch 后等待完成；
- 对 257 个结果逐项检查。

这一步的重要性在于：它不是 CPU 模拟，也不是仅仅调用 `vulkaninfo` 查看设备，而是实际建立 Vulkan 计算管线并执行 GPU 工作。

**阶段评价：** P5-01 是硬件计算入口的验证，不是最终后端。它证明 Vulkan 可以作为 KUDA 跨厂商 GPU 路径的候选执行接口。

### P5-02：建立真正接入 KUDA API 的 Vulkan 后端

P5-02 是前十阶段最关键的基础架构节点。

它不再使用独立 Vulkan Probe，而是生成实验性 `backend_vulkan.c`，并将其作为 KUDA Backend Provider 接入现有 KUDA Core。

从脚本中的后端实现可以看到，初版已经覆盖以下环节：

- Vulkan Instance 创建和 Physical Device 枚举；
- Compute Queue Family 选择；
- Device、Queue 和 Context 生命周期；
- 设备属性与内存 Heap 信息映射；
- KUDA Allocation 到 Vulkan Buffer/Device Memory 的映射；
- 用合成的 `CUdeviceptr` 地址空间表示分配，并对地址范围进行检查；
- 固定 Shader ABI、模块加载、Descriptor 绑定、Pipeline 创建；
- `kuLaunchKernel` 对应的 Vulkan Dispatch；
- Queue/Fence 等待和资源清理。

初版只支持一个固定 ABI 的 VectorAdd Shader。它没有宣称能够任意加载 PTX、Cubin 或任意 SPIR-V，也没有实现完整 CUDA Driver API。

此外，脚本明确将 Stream 和 Event 的若干操作返回为 `NOT_SUPPORTED`。这意味着初版执行模型仍以同步 Launch 为主。

**真正的突破：** KUDA 的 API 层与具体 GPU 执行后端开始分离。应用通过 KUDA API 发起工作，后端则把工作翻译成 Vulkan Compute 操作。这是跨厂商运行时架构的起点。

### P5-03：从单 Kernel 到多模块、GPU 内连续计算

P5-03 将 Shader 注册表扩展为三个操作：

- `vec_add`
- `gemm`
- `relu`

每个 Shader 都有明确的逻辑 ABI，包括 Buffer 数量、Scalar 数量和对应操作类型。后端据此创建模块、Pipeline Layout、Descriptor Layout，并在 Launch 时进行参数和 Buffer 范围检查。

本阶段的关键测试不是分别执行三个孤立 Kernel，而是验证：

**GEMM → ReLU**

测试明确要求两个 GPU Kernel 之间不执行 Host Readback，也不插入 CPU 参考计算。也就是说，GEMM 的输出留在 GPU 可访问的 Buffer 中，随后由 ReLU 继续处理。

脚本覆盖了多组矩阵尺寸，并检查：

- GEMM 输出；
- ReLU 输出；
- 负值和正值是否都被覆盖；
- Buffer Guard 是否被越界写破坏；
- 非法 Shader、非法函数名和非法参数是否返回预期错误；
- Context 销毁时资源是否被清理。

**阶段评价：** P5-03 的价值在于证明 KUDA 后端可以承载多模块执行，并允许多个 GPU Kernel 直接构成数据依赖链。它开始接近实际计算图的执行需求，而不再只是单算子 Demo。

### P5-04：扩展为七个 AI/Transformer 常见算子

P5-04 将 Shader 注册表扩展到七个操作：

1. VectorAdd
2. GEMM
3. ReLU
4. RMSNorm
5. Softmax
6. SiLU
7. RoPE

测试中构造了一个连续的 Transformer 常见算子链：

**RMSNorm → RoPE → SiLU → Softmax**

每个阶段的中间数据在 GPU Buffer 中传递，最终结果再回读验证。

测试覆盖三组形状：

- 1 × 2
- 7 × 66
- 65 × 130

验证方式包括：

- CPU FP64 参考计算；
- FP32 GPU 结果误差检查；
- Buffer Guard；
- 非法参数检查；
- Softmax 数值稳定性测试。

其中 Softmax 使用减去行最大值的形式，避免直接对较大正数求指数时发生溢出。

这里必须强调一个边界：**七个算子可用，不等于完整 Transformer 已经可用。**

例如 P5-04 的 GEMM 是按输出元素逐项计算，并在 Shader 内循环累加 K 维；它还不是针对 Tensor Core、Shared Memory Tiling 或高吞吐矩阵乘法进行优化的实现。RMSNorm 和 Softmax 也属于功能性原型，而不是成熟的高性能算子库。

**阶段评价：** P5-04 已经把 KUDA Vulkan 后端从通用计算样例推进到具有 AI 算子意义的执行原型。

### P5-05：正确性、同步和性能基线审计

P5-05 是前面几个阶段的工程质量审计。

可直接查阅的运行记录表明：

- CPU Backend Smoke Tests 通过；
- API Regression 共 131 项检查通过；
- NVIDIA 与 AMD 的 Vulkan 测试均启用了 Validation Layer 和 Synchronization Validation；
- `test_vulkan`、`test_chain`、`test_transformer`、`test_isolation` 四类 GPU 测试在两种 GPU 路径上均未报告 Vulkan Validation Error 或 Warning；
- Context Isolation、Copy Bounds、Offsets、Stale Addresses 测试通过 135 项检查；
- Transformer 算子链与数值参考检查通过。

运行记录中的 Transformer 最大绝对误差处于约 \(10^{-7}\) 量级，具体数值随算子和设备略有变化。

P5-05 还建立了同步 Launch 的初始性能基线。运行日志中的 P50 结果如下：

| 设备 | 元素数 | Launch P50 |
|---|---:|---:|
| NVIDIA | 1 | 524.788 μs |
| NVIDIA | 4,099 | 525.974 μs |
| NVIDIA | 262,144 | 699.320 μs |
| AMD | 1 | 144.851 μs |
| AMD | 4,099 | 146.039 μs |
| AMD | 262,144 | 203.028 μs |

这些是 CPU 观察到的同步 Launch 路径延迟，不是纯 GPU Kernel 执行时间。它们包含了后端的提交和等待等开销，不能直接拿来当作算子本身的 GPU 执行时间。

**阶段评价：** P5-05 的价值在于建立了可审计的正确性和同步验证基线，并且揭示了一个重要事实：对于小 Kernel，Launch/Submit/Wait 的固定成本可能占据显著比例。

### P5-05a / P5-05b：定位 Sanitizer 与 Vulkan Loader 问题

这两个子阶段不是新的 GPU 计算能力，而是针对 P5-05 中 ASan 报错展开的工具链调查。

P5-05 的 Sanitizer 运行出现了 `heap-use-after-free`。调用栈落在系统 `libvulkan.so` 的 `vkCreateInstance` 路径中，而不是直接落在 KUDA 的 Kernel 参数、Buffer 管理或算子代码中。

P5-05a 进一步构造了独立的 Vulkan Loader 最小复现程序。该程序不经过 KUDA 后端，也能在 Sanitizer 环境下复现相同调用路径上的问题。

P5-05b 则尝试构建独立的 Vulkan Headers 和 Vulkan Loader，并让 KUDA 测试程序链接到私有 Loader。Release 版本的最小复现可以运行，但 ASan/LeakSanitizer 仍然报告外部 D-Bus 或驱动相关分配泄漏；系统安装的 Vulkan Loader 保持未修改状态。

这部分工作的结论应当谨慎表述：

- 已经把问题缩小到 Vulkan Loader/驱动初始化路径附近；
- 独立最小复现降低了“问题一定来自 KUDA 后端”的可能性；
- 私有 Loader 的 Release 运行通过；
- Sanitizer 下的外部泄漏问题仍未完全闭环；
- 不能把这一调查描述为已经彻底修复 Vulkan Loader 的内存安全问题。

**阶段评价：** 这是有价值的工程排障工作，但不是 KUDA 计算能力突破。

### P5-06：复用 Command Pool、Command Buffer 和 Fence

P5-05 的同步 Launch 路径中，每次 Launch 都会创建和销毁一组 Vulkan 命令资源。

P5-06 开始将以下对象提升为 Context 级资源：

- `VkCommandPool`
- `VkCommandBuffer`
- `VkFence`

后续 Launch 复用这些对象，在前一次同步执行完成后重置 Command Pool 和 Fence，再记录和提交下一次 Dispatch。

这项优化的本质是减少 Host 侧 Vulkan 对象创建、销毁和分配的固定成本。

它仍然依赖同步执行假设：前一个 Dispatch 已经完成，资源才可以安全重置和复用。因此这不是异步 Stream 执行模型。

脚本还规定了 NVIDIA、AMD 上的回归测试和三种数据规模的重复基准测试。

**阶段评价：** 这是从“功能正确”转向“降低调度固定开销”的第一步。

### P5-07：复用 Descriptor Pool 和 Descriptor Set

P5-07 在 P5-06 的基础上继续优化 Descriptor 生命周期。

此前每次 Launch 都会创建 Descriptor Pool、分配 Descriptor Set，并在结束时销毁 Pool。

P5-07 将 Descriptor Pool 和 Descriptor Set 放到 Module 生命周期中：

- 每个 Module 持有自己的 Descriptor Pool；
- 每个 Module 持有可复用的 Descriptor Set；
- Module 释放时统一释放 Descriptor Pool；
- Launch 时更新 Descriptor 绑定并继续使用已有对象。

这一步有一个重要的同步细节：在更新 Descriptor Set 之前，必须先确保旧命令不再引用它。脚本因此要求在更新绑定前重置此前的 Command Pool。

阶段测试还专门加入了 Module 生命周期循环：反复加载和卸载模块，执行 128 轮 Add/ReLU 链，累计验证 1,024 次 Launch，并检查输出和 Guard。

**阶段评价：** P5-07 不只是“缓存一个对象”，而是在建立 Vulkan Pipeline、Descriptor 和 Module 之间更明确的资源所有权关系。

### P5-08：Transient / Persistent / Auto Descriptor 策略

P5-08 不再假设 Persistent Descriptor 一定优于 Transient Descriptor，而是将两种路径放在同一个后端二进制中比较。

策略包括：

- `transient`：每次 Launch 临时创建 Descriptor；
- `persistent`：跨 Launch 复用 Descriptor；
- `auto`：由后端根据当前 GPU 选择策略。

脚本中记录的初步自动策略是：

- NVIDIA：Transient；
- AMD：Persistent。

该策略来自前期两种 GPU 的实验观察，明确属于实验性策略，而不是对所有 NVIDIA 或 AMD GPU 都成立的通用规律。

测试设计包括：

- 同一个后端二进制；
- NVIDIA、AMD 分别运行；
- Vulkan Validation；
- 进程内策略切换；
- 三轮 A/B/B/A 顺序；
- 三种元素规模；
- 对六个 Run-level P50 结果计算中位数和 Spread。

**阶段评价：** P5-08 的技术意义在于开始承认不同 GPU/驱动上的最优后端策略可能不同，并将策略选择变成可测试的运行时决策。

但当前可查阅材料没有保留 P5-08 的完整最终运行日志和数值 CSV。因此本报告不声称 Transient 或 Persistent 在某个设备上实际快了多少，也不将上述 Vendor 规则视为已充分验证的普遍规律。

### P5-09：显式 Grouped Submission——前十阶段最重要的执行模型改进

P5-09 引入了一个实验性扩展接口：

- `kuda_vk_batch_begin(ctx)`
- `kuda_vk_batch_end(ctx)`

在两者之间，普通 `kuLaunchKernel` 不再立刻独立提交并等待，而是将 Dispatch 记录到同一个 Vulkan Command Buffer 中。

脚本定义的上限是每组 256 次 Launch。

在组内，后端为每个 Dispatch 分配独立 Descriptor Set，并在 Kernel 之间插入 Compute-to-Compute Memory Barrier，以确保前一个 Shader 的写入对后一个 Shader 的读取/写入可见。

在结束时：

1. 插入 Compute 到 Host 的最终可见性 Barrier；
2. 结束 Command Buffer 录制；
3. 一次 Queue Submit；
4. 一次 Fence Wait；
5. 关闭 Batch 状态。

为了维持资源生命周期正确性，脚本还规定：

- Host 侧同步内存操作会先结束活动 Batch；
- Module Unload 会先结束活动 Batch；
- Context Synchronize 和 Context Destroy 会处理活动 Batch；
- 嵌套 Begin、没有 Begin 的 End、超过 256 次 Dispatch 都有明确错误路径；
- 普通同步 Launch 在 Batch 之外保持原有语义。

测试专门覆盖了同一个 Module 在一组内使用不同输出 Buffer 的情况，避免多个 Dispatch 错误地共享同一个 Descriptor Set。

性能测试设计则将 256 次 Dispatch 作为一个完整序列，比较：

- 256 次独立同步 Launch；
- 256 次记录后一次性提交的 Grouped Launch。

每种模式还规定了多轮重复测量。

**这项工作的意义非常大。** 它开始改变 KUDA 后端的执行组织方式：不再把每次 Kernel Launch 都强制映射为一次 Vulkan Queue Submit + Wait，而是允许应用显式表达一个提交组。

这比单纯减少几次内存分配更接近运行时架构层面的改进。

不过，它仍是一个同步的实验性 Batch 扩展，不是完整 CUDA Stream，也不是异步图执行系统；`batch_end` 仍然等待整组完成。

此外，当前可查阅材料包含 P5-09 的完整脚本和生成逻辑，但没有保留最终运行输出中的完整 `grouped-benchmark-summary.csv`。因此本报告不虚构其具体加速倍数。

### P5-10：GPU 内存拓扑调查

P5-10 的重点不是马上修改内存分配器，而是先弄清楚当前分配策略实际选择了什么。

脚本首先检查 `backend_batch.c` 中的 `mem_alloc`：

- 检查 Vulkan Buffer Memory Requirements；
- 要求 `HOST_VISIBLE`；
- 要求 `HOST_COHERENT`；
- 在兼容类型中采用第一个符合条件的类型；
- 没有优先选择 `DEVICE_LOCAL`。

随后脚本生成独立 Vulkan Memory Probe，对 NVIDIA 和 AMD 分别创建 1 MiB Storage Buffer，枚举：

- Memory Heap；
- Memory Type；
- Buffer 兼容的 Memory Type Bits；
- `DEVICE_LOCAL`；
- `HOST_VISIBLE`；
- `HOST_COHERENT`；
- `HOST_CACHED`；
- 当前选择类型；
- 是否存在同时满足 Host Mapped 与 Device Local 的候选类型。

最后，P5-10 重新运行已知的 Grouped Submission 基准，作为内存拓扑调查时的参考。

这一阶段的核心发现是一个设计层面的风险：

**KUDA 的早期 GPU Buffer 虽然能被 GPU 作为 Storage Buffer 访问，但分配策略首先考虑 CPU 映射和一致性，并没有把 GPU 本地性作为优先目标。**

在某些 GPU 上，这可能意味着 GPU 访问的数据并不位于最适合 GPU 高带宽访问的本地内存路径中。

但要注意：P5-10 本身是诊断和基线复测阶段，不是内存策略优化阶段。当前可查阅材料没有保留 P5-10 的完整内存类型输出和最终分组基准 CSV，因此不能在本报告中填入具体 Memory Type Index 或声称某一厂商一定存在某种内存类型。

**阶段评价：** P5-10 将问题从“Kernel 提交是否够快”进一步推进到“Buffer 究竟分配在哪里、GPU 访问这些 Buffer 的路径是什么”。这是后续内存策略研究的重要前置工作。

---

## 四、前十阶段真正的非平凡突破

### 1. KUDA API 与 Vulkan Compute 后端之间形成了真实连接

这是 P5-02 的核心成果。

在此之前，独立 Vulkan Probe 只能证明 Vulkan 本身可以执行计算；在 P5-02 之后，KUDA API 可以通过实验性 Backend Provider 调用 Vulkan 后端完成设备初始化、内存分配、模块加载和 Kernel Launch。

这意味着 KUDA 开始具备一种重要能力：

**同一套上层 KUDA API，可以通过不同 Backend Provider 接入不同 GPU 执行环境。**

它不是 CUDA 二进制兼容，但它确实是跨厂商运行时架构的雏形。

### 2. GPU 内连续算子执行已经出现

P5-03 的 GEMM→ReLU 和 P5-04 的 RMSNorm→RoPE→SiLU→Softmax，证明了 GPU Buffer 可以作为算子之间的中间数据载体。

这一点对 AI Runtime 尤其重要，因为实际 Transformer 并不是一个 Kernel，而是一系列具有数据依赖的算子。

虽然当前算子还没有达到高性能实现水平，但执行链路已经从“一个 Kernel 的功能证明”走向“多个 Kernel 的工作流证明”。

### 3. 提交开销开始被当成一等性能问题

P5-05 的同步 Launch 基线揭示了 Launch 路径存在明显固定成本。

P5-06 和 P5-07 分别复用命令资源与 Descriptor 资源，P5-08 开始按设备选择策略，P5-09 则从根本上改变提交粒度。

其中 P5-09 最值得关注：

- 单次 Dispatch 不再必须对应单次 Queue Submit；
- 多个 Dispatch 可以被记录在同一个 Command Buffer；
- 组内通过 Barrier 保持数据依赖；
- 结束时统一提交和等待。

这已经不只是局部代码微调，而是执行模型的变化。

### 4. 内存分配策略开始从“能用”转向“适合 GPU”

P5-10 发现早期分配器首先选择 Host Visible、Host Coherent 的兼容内存，并没有优先考虑 Device Local。

这个问题值得重视，因为跨厂商 GPU Runtime 的难点不只是能不能创建 Buffer，而是：

- CPU 是否能直接映射；
- GPU 是否能高带宽访问；
- 是否需要 Staging；
- CPU Copy 与 GPU Copy 的成本如何权衡；
- 不同 GPU 的 Memory Type 组合是否一致。

P5-10 的贡献是把这个问题明确化，并建立了可复测的内存拓扑探针。

---

## 五、必须明确的技术边界

P5-01～P5-10 的成果有价值，但不能把实验性后端描述成成熟 CUDA 替代品。

| 能力 | P5-01～P5-10 状态 |
|---|---|
| Linux Host 构建路径 | 有独立构建验证流程 |
| Vulkan Compute 硬件执行 | 已建立实际路径 |
| KUDA API 接入 Vulkan | 已实现实验性 BSP |
| 多 Shader 注册表 | 已覆盖七个固定 ABI 算子 |
| GPU 内连续算子执行 | 已有测试链 |
| Vulkan Validation | P5-05 运行记录覆盖 NVIDIA、AMD |
| Command/Descriptor 复用 | 已形成候选实现和测试 |
| 显式 Grouped Submission | 已形成实验性 API 和测试设计 |
| 任意 PTX/Cubin 加载 | 未证明 |
| 完整 CUDA Driver API 兼容 | 未实现 |
| 完整 Stream/Event 异步语义 | 未实现 |
| 通用多线程执行安全 | 未证明 |
| 生产级高性能 GEMM | 未实现 |
| 完整 Transformer 推理 | 未实现 |
| GPU-local 优先内存策略 | P5-10 仍处于调查阶段 |

尤其需要注意：

1. 初期后端使用受信任的固定 SPIR-V Shader Registry，不是通用 CUDA Kernel 二进制加载器。
2. 初期分配策略要求 Host Visible 和 Host Coherent，GPU 本地内存优先级并未得到充分处理。
3. 普通 Launch 是同步执行路径，Stream/Event 的支持范围有限。
4. P5-04 的七个算子是 Transformer 常见算子原型，不是完整 Transformer 模型。
5. P5-09 的 Batch 是同步组提交，不应被称为完整异步 Stream 或 CUDA Graph。

---

## 六、证据完整性与性能结论的可信边界

本报告刻意区分源码、测试设计和最终运行结果。

| 阶段 | 当前可直接查阅的材料 | 本报告可以确认的内容 |
|---|---|---|
| P5-01～P5-04 | 阶段脚本与生成代码 | 可确认实现目标、接口结构、测试设计；P5-04 的实际测试结果另有 P5-05 日志佐证 |
| P5-05 | 完整运行输出片段 | 可确认 CPU Regression、Vulkan Validation、算子正确性和同步 Launch 基线 |
| P5-05a/b | 最小复现与私有 Loader 运行输出 | 可确认 ASan 问题复现路径及私有 Loader 的 Release/ASan 结果 |
| P5-06～P5-10 | 阶段脚本、代码生成逻辑、测试和基准设计 | 可确认优化机制和测试方案；当前材料未保留完整最终运行 CSV，故不引用具体性能倍数 |

这意味着：

- P5-01～P5-04 的代码路线可以复盘，但各阶段独立的最终 `run.log` 并非全部可查。
- P5-05 有足够的运行日志支持具体正确性和性能基线结论。
- P5-06～P5-10 可以分析实现机制和实验设计，但不应凭脚本中的预期输出格式编造实际性能结果。
- P5-10 的 Memory Type Index、Heap Size 和 Grouped Benchmark 具体结果，仍需从用户本机 `RUN_DIR` 中的日志或 CSV 补齐。

这是本报告的证据边界，不是对阶段工作的否定。

---

## 七、最终评价

如果只看 P5-01～P5-10，KUDA 已经完成了从 Host 构建和 Vulkan 试验，走向实验性跨厂商 GPU Runtime 的第一轮架构探索。

其技术主线可以概括为：

**构建可用 → Vulkan 硬件计算 → KUDA Backend 接入 → 多 Kernel GPU 工作流 → Transformer 常见算子 → 正确性审计 → 命令资源复用 → Descriptor 策略 → 分组提交 → 内存拓扑诊断。**

其中最重要的三个节点是：

1. **P5-02：** KUDA API 真正接入 Vulkan Compute 后端。
2. **P5-03/P5-04：** GPU 内部多算子链和 AI 常见算子集合形成。
3. **P5-09：** 多次 Kernel Dispatch 开始以组为单位提交，执行模型不再局限于逐次同步提交。

P5-06～P5-08 是 P5-09 的铺垫：先把每次 Launch 的资源创建成本降下来，再把多个 Launch 的提交成本合并。

P5-10 则指出了另一个更深层的问题：即使提交路径得到优化，内存位置和数据搬运路径仍可能决定整体性能。

**因此，前十阶段绝不是“光顾着验证部署”。它们实际上完成了 KUDA 的第一代 Vulkan 计算后端、初步 AI 算子链，以及一轮执行调度架构优化。**

不过，这些成果目前最准确的定位仍然是：**有真实硬件执行、有跨厂商验证、有架构探索价值的研究型 Runtime 原型。** 要进一步证明其竞争力，仍需更完整的设备覆盖、通用内存模型、异步执行语义、优化后的 AI Kernel，以及可重复的端到端性能数据。

---

## 附录：本报告使用的主要材料

- `kuda-p5-01.sh`
- `kuda-p5-02.sh`
- `kuda-p5-03.sh`
- `kuda-p5-04.sh`
- `kuda-p5-05.sh`
- P5-05 运行输出：CPU Regression、NVIDIA/AMD Vulkan Validation、Transformer 数值检查和同步 Launch Benchmark
- `kuda-p5-05a.sh` 及其运行输出
- `kuda-p5-05b.sh` 及其运行输出
- `kuda-p5-06.sh`
- `kuda-p5-07.sh`
- `kuda-p5-08.sh`
- `kuda-p5-09-reviewed.sh`
- `kuda-p5-10.sh`

**范围说明：** 本报告止于 P5-10，不引用 P5-11 及之后阶段的成果来反向拔高前十阶段。