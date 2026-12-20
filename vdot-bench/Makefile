NAME = vdot-bench
SRCS = vdot_bench.c
# 禁止编译器自动向量化：向量指令只允许来自内联汇编
# （编译器生成的向量代码可能出现在 mstatus.VS 使能之前，导致 illegal trap）
CFLAGS += -fno-tree-vectorize -fno-tree-slp-vectorize
include $(AM_HOME)/Makefile.app
