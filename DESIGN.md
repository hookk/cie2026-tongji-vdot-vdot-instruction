# vdot.vv 自定义指令实现设计（CIE 赛题练兵 / kunminghu-v3）

日期：2026-12-20 | 状态：已完成（DiffTest 全绿）

## 0. 关键修复：vdot 的 oldVd 依赖与 ignoreOldVd 优化冲突（根因）

**现象**：连续 vdot.vv 累加同一 vd 时，第 2 条起 oldVd 读到陈旧值（0），单发正确。

**根因**（波形级定位）：Kunminghu-v3 发射队列对向量指令的 src(2)（oldVd）有一项
`ignoreOldVd` 优化（`EntryBundles.EntryRegCommonConnect` + `NewDispatch`）：
当 `!vpu.isDependOldVd && vta/vma 使能` 时，将 oldVd 依赖直接标记就绪（视为无关）。
该优化对 vmul 这类"完全覆写 vd"的指令合法；`isDependOldVd` 标志由译码器
`DecodeUnit.scala` 的 **vmaInsts（向量乘加指令表）** 等模式列表置位——vmacc 全家在列。
**vdot.vv（vd += dot4）依赖 oldVd 但不在 vmaInsts 中**，被误判为"不依赖 oldVd"，
在生产者（前序 vmacc/vdot）尚未发射时即被发射，读到陈旧物理寄存器值。

**修复**（一行）：`DecodeUnit.scala` vmaInsts 增加 `VDOT_VV`，使 vdot 正确声明 oldVd 依赖。
见 `patches/decodeunit-vdot.patch`。

**方法论**：行为判别矩阵（生产者类型 × 间隔）+ EMU_TRACE 波形（入队 psrc/srcType/srcState
全对、15 个写回唤醒端口无 p60 匹配）+ 反向判别（vmacc 消费者全过）逐层收窄至发射队列表项，
最终在 EntryRegCommonConnect 的 ignoreOldVd 分支找到根因。

## 1. 指令定义

**vdot.vv vd, vs2, vs1** — int8 分组点积累加（VNNI/ARM-SDOT 风格）

- 编码：OPMVV 空间 `funct6=111110, funct3=010, opcode=1010111`
  `VDOT_VV = BitPat("b111110???????????010?????1010111")`
  （funct6=111110 在 rocket-chip Instructions.scala 的 OPMVV 已用清单中空闲；实施时需复核 011xxx 段）
- 语义：`vd[k](int32) += Σ_{j=0..3} int8(vs1[16k/4+j]) * int8(vs2[16k/4+j])`
  - 约束 vsew=32（SEW 指**目的**元素宽度，源视为 e8 打包），其余 vsew → illegal
  - VLEN=128, LMUL=1: vd 4×i32, vs1/vs2 各 16×i8, 单 uop；LMUL>1 按 uop 切分（VEC_VVV）
  - vm/vta/vma 遵循 RVV 规则（作用于 e32 元素，由 Mgu 处理）
- 动机：int8 GEMM k-loop 一条指令完成 4 MAC（对标 x86 VNNI vpdpbssd / ARM SDOT；AMX 版已在 /tmp/amx_test.c 验证过同语义）

## 2. RTL 修改清单（XiangShan kunminghu-v3）

| # | 文件 | 修改 |
|---|---|---|
| 1 | `rocket-chip/src/main/scala/rocket/Instructions.scala` | 加 `VDOT_VV` BitPat（复核空闲 funct6） |
| 2 | `yunsuan/.../encoding/Opcode/VimacOpcode.scala` | 加 `vdot = "b111"`（空闲）+ `isDot()` |
| 3 | `yunsuan/.../yunsuan/package.scala` VimacType | 加 `def vdot = LiteralCat(0.U(2), S, S, S, FMT.VVV, VimacOpcode.vdot)` |
| 4 | 新文件 `yunsuan/.../vector/vectorIMAC/VDot64b.scala` | 每 64b: 2×dot4 单元（4 乘+3 加）累加 oldVd 的两个 32b half；匹配 VIMac64b 流水（fire→S1→S2） |
| 5 | `backend/fu/wrapper/VIMacU.scala` | 加 isDot 路径：源类型强制 e8-signed/dest e32（vsew≠32 → illegal）；输出 Mux(isDot, vdotOut, vimacOut)；vxsat 恒 0 |
| 6 | `backend/decode/VecDecoder.scala` opmvv 表 | `VDOT_VV -> OPMVV(T, FuType.vimac, VimacType.vdot, F, T, F, UopSplitType.VEC_VVV)` |

关键细节：
- VIMac64b 是 Booth-Wallace 结构（295 行），**不侵入**——vdot 走独立 VDot64b 并联，输出选择器切走
- VIMacU wrapper 中 VIMacSrcTypeModule 对 vdot 特判：vs2Type/vs1Type = (sign=1, e8)，vdType = e32，widen=0（类型关系由 vdot 语义内定）
- Mgu 复用（尾部/掩码按 e32 处理），`io.info.eew` 输出对 vdot 强制 e32

## 3. NEMU 修改清单

- `nemu/src/isa/riscv/decode.c`（或 rvv decode 表）：加 vdot 编码
- `nemu/src/isa/riscv/execute/`：rvv 执行引擎加 vdot 语义（e8 打包×4 累加 e32）
- difftest 前置问题：本地 NEMU 与 emu 的 bootrom 对拍在第 2 条指令分叉（t0），需先解决——可能需用与 bundled .so 同源提交或修 flash preset 匹配。**阶段三攻克**

## 4. 软件测试

- nexus-am 裸机 C 测试：`vdot_test.c` — `.insn` 内嵌汇编（编码手算）对比软件参考实现
- 基准：int8 GEMM 内核（4×k 矩阵×向量），vdot 版 vs vmacc 标量版对比周期数

## 5. 实施顺序

1. RTL 全部 6 处修改 → `make verilog`（~20min）→ `make emu -j16`（~45min，sync 补丁已就位）
2. 测试程序（--no-diff 先跑通）
3. NEMU 扩展 + bootrom 对拍问题 → difftest 全绿
4. 性能对比 + 沉淀

## 6. 参考文献

- nanhu-vdot 论文：arXiv:2409.00661（custom-0 标量版、VDOTU 8×8bit、GPT-2 +30%）
- 本设计差异：走向量通路（RVV 编码空间）而非 custom-0；dot4 语义（VNNI 对齐）而非整寄存器 8 元素点积
