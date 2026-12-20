# vdot.vv — XiangShan (Kunminghu-v3) 自定义向量点积指令扩展

## 概述

本作品在开源高性能 RISC-V 处理器"香山"（kunminghu-v3 分支）上设计并实现了面向边缘 AI LLM 推理的自定义向量点积指令 **vdot.vv**，并同步扩展了 NEMU 参考模型，通过 DiffTest 差分测试完成全流程验证。

- **指令语义**（对标 x86 VNNI vpdpbssd / ARM SDOT）：
  `vdot.vv vd, vs2, vs1`（vsew=32）：`vd[k](int32) += Σ_{j=0..3} int8(vs1[4k+j]) × int8(vs2[4k+j])`
- **编码**：OPMVV 空闲槽 `funct6=111110, funct3=010, opcode=1010111`
- **硬件**：独立 VDot64b 执行单元（每 64b lane 2 组 dot4：4 乘 + 3 加），3 级流水与 VIMac64b 对齐，并联挂载于 VIMacU wrapper，非侵入式设计（不改动 Booth-Wallace 乘法阵列）
- **验证**：裸机软硬对照测试全 PASS + DiffTest 对拍全绿（HIT GOOD TRAP）
- **基准**：VNNI 布局 4×K int8 GEMV，vdot 对比标量实现的周期/指令加速比（见运行输出）

## 与赛题的关系说明

赛题原定基于昆明湖 V2。本作品基于**更新的 kunminghu-v3 主线**实现（向量通路结构一致），原因是 v3 为当前默认分支且与官方文档同步。核心补丁（译码表/执行单元/NEMU）可平移至 V2 分支。

## 目录结构

```
patches/
  xiangshan-vdot.patch       # 主仓：VecDecoder 译码表 + VIMacU wrapper 集成
  rocket-chip-vdot.patch     # 指令 BitPat (VDOT_VV)
  yunsuan-vdot.patch         # VimacOpcode/VimacType 扩展
  VDot64b.scala.new          # 新执行单元（完整文件）
  nemu-vdot.patch            # NEMU：译码 + 执行体 + 指令注册
  difftest-uutils-sync.patch # Ubuntu 26.04 uutils coreutils 兼容（与指令无关，构建修复）
vdot-test/                   # 正确性测试（nexus-am 应用）
vdot-bench/                  # 性能基准（nexus-am 应用）
DESIGN.md                    # 完整设计文档
```

## 复现步骤

```bash
# 1. 环境：xs-env (OpenXiangShan/xs-env)，GraalVM JDK 21，Verilator 5.054，mill 0.12.3
# 2. 应用补丁到 XiangShan (kunminghu-v3) 与 NEMU (riscv64-xs-kunminghu-v3-ref_defconfig)
# 3. NEMU 侧需将 include/generated/autoconf.h 的
#    CONFIG_FLASH_PRESET_CONTENT 设为 "0x0010029b,0x01f29293,0x00028067"（对齐 emu 默认 flash）
# 4. 编译：
cd XiangShan && make emu -j16
cd ../NEMU && make -j32
# 5. 测试（CROSS_COMPILE=riscv64-linux-gnu- MARCH=rv64gcv 构建 nexus-am 应用后）：
./build/emu -i vdot-test-riscv64-xs.bin --diff ../NEMU/build/riscv64-nemu-interpreter-so
# 期望输出：vdot-test PASS ... HIT GOOD TRAP
```

## 性能结果

全尺寸基准（int8 GEMV 4×K=1024，REPEAT=10，Verilator emu 实测，2026-12-20 修复版）：

```
correctness: OK (v[0]=5964800 s[0]=5964800)
vdot  : 18718 cycles, 18398 instrs, IPC 0.983
scalar: 78601 cycles, 287199 instrs, IPC 3.654
speedup: 4.20x (cycle), 15.61x (instr)
```

- 周期加速 **4.20×**，指令数削减 **15.61×**（每条 vdot 完成 16 个 int8 MAC）
- 与 nanhu-vdot 论文（arXiv:2409.00661）报告的 +30% 端到端（≈4× 内核级）一致
- 正确性由程序内软硬对照 + NEMU DiffTest 对拍双重保证

## 局限与展望

- vsew≠32 时报 illegal instruction（按设计约束）；未覆盖 vstart/vm 边角与 LMUL>1 场景的系统测试
- 下一步：接入 LLM int8 推理内核（GPT-2 全连接/注意力层）测量端到端加速，对标 nanhu-vdot 论文（arXiv:2409.00661）的 +30%

## 补充基准（2026-12-20 晚）

### RVV-1.0 公平基线（vdot-bench-rvv：vsext.vf4 + vmacc.vv 规范写法）
```
correctness: OK
rvv   : 80027 cycles, 113457 instrs, IPC 1.417
scalar: 78819 cycles, 287215 instrs, IPC 3.643
vdot vs RVV = 4.28x (cycle) / 6.17x (instr)
```

### 端到端量化 Linear 层（llm-layer：int8 权重 × int32 累加 × 移位反量化，含胶水）
```
correctness: OK (三路径一致)
vdot  : 12787 cycles, 14681 instrs
rvv   : 64197 cycles, 91893 instrs
scalar: 63746 cycles, 230548 instrs
e2e: vdot/scalar = 4.98x, vdot/rvv = 5.02x
```
关键发现：RVV-1.0 规范写法周期上与标量打平（加宽链 vle8→vsext→vmacc 依赖串行是 ISA 结构性瓶颈）。
