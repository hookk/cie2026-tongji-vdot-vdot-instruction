// vdot chain test: 8 consecutive vdot.vv into the same vd, print v1 after each.
// Purpose: localize the chained-accumulation bug seen in vdot-bench.
#include <am.h>
#include <klib.h>

#define VDOT_WORD 0xfa21a0d7  // vdot.vv v1, v2, v3

static int8_t A[16];  // vs2 source, refreshed per step
static int8_t B[16];  // vs1 source, refreshed per step
static int32_t v1now[4];
static int32_t expect[4];

static void enable_vs(void) {
  asm volatile("li t0, 0x600\n\tcsrs mstatus, t0" ::: "t0", "memory");
}

static void run_step(void) {
  int8_t *pa = A, *pb = B;
  int32_t *pr = v1now;
  asm volatile(
    "vsetivli x0, 4, e32, m1, ta, ma\n\t"
    "vle32.v v2, (%0)\n\t"
    "vle32.v v3, (%1)\n\t"
    ".word 0xfa21a0d7\n\t"      // vdot.vv v1, v2, v3  (no reset of v1!)
    "vse32.v v1, (%2)\n\t"
    : : "r"(pa), "r"(pb), "r"(pr)
    : "v1", "v2", "v3", "memory");
}

int main(void) {
  enable_vs();
  // zero v1 once
  asm volatile(
    "vsetivli x0, 4, e32, m1, ta, ma\n\t"
    "vmv.v.i v1, 0\n\t" ::: "v1");
  for (int r = 0; r < 4; r++) expect[r] = 0;

  for (int step = 0; step < 8; step++) {
    for (int i = 0; i < 16; i++) {
      A[i] = (int8_t)((step + 1) * 3 + i);
      B[i] = (int8_t)((step + 1) * 5 - i);
    }
    // software reference
    for (int k = 0; k < 4; k++) {
      int32_t s = expect[k];
      for (int j = 0; j < 4; j++)
        s += (int32_t)A[4 * k + j] * (int32_t)B[4 * k + j];
      expect[k] = s;
    }
    run_step();
    // nop 滑橇: 把下一个 vdot 的 oldVd 读取推到任何旁路窗口之外 (~800 cycles)
    for (volatile int i = 0; i < 200; i++) asm volatile("addi x0, x0, 0");
    int ok = 1;
    for (int r = 0; r < 4; r++) if (v1now[r] != expect[r]) ok = 0;
    printf("step %d: v1=[%d,%d,%d,%d] expect=[%d,%d,%d,%d] %s\n",
           step, v1now[0], v1now[1], v1now[2], v1now[3],
           expect[0], expect[1], expect[2], expect[3],
           ok ? "OK" : "MISMATCH");
  }
  printf("chain-test DONE\n");
  return 0;
}
