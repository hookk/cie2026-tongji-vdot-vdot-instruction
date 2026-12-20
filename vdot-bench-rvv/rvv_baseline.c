// vdot-bench-rvv: RVV-1.0 baseline (vsext.vf4 + vmacc.vv) for the same int8 GEMV.
// Fair comparison: same 4xK int8 GEMV, K=1024, REPEAT=10, rdcycle/rdinstret.
// This is what standard RVV (no custom instructions) costs: per 4 int8 MACs
// it needs 2 loads + 2 sign-extends + 1 vmacc (vs vdot: 2 loads + 1 vdot).
#include <am.h>
#include <klib.h>

#define K 1024
#define REPEAT 10

static int8_t w[4][K] __attribute__((aligned(64)));
static int8_t x[K] __attribute__((aligned(64)));
static int32_t out[4] __attribute__((aligned(64)));
static int32_t out_s[4] __attribute__((aligned(64)));

static void enable_vs(void) {
  asm volatile("li t0, 0x600\n\tcsrs mstatus, t0" ::: "t0", "memory");
}

// RVV-1.0 baseline: per-row accumulation with elementwise vmacc over K,
// final reduction via vredsum. Layout: no pre-transformation needed
// (this is RVV's structural advantage vs VNNI layouts).
static void kernel_rvv(void) {
  for (int r = 0; r < 4; r++) {
    int8_t *pw = w[r], *px = x;
    long chunks = K / 4;  // 4 int8 -> 4 e32 lanes per vmacc
    asm volatile(
      "vsetivli x0, 4, e32, m1, ta, ma\n\t"
      "vmv.v.i v1, 0\n\t"
      "vmv.v.i v7, 0\n\t"
      "1:\n\t"
      "vsetivli x0, 4, e8, m1, ta, ma\n\t"
      "vle8.v v2, (%1)\n\t"          // x chunk: 4 int8
      "vle8.v v3, (%0)\n\t"          // w chunk: 4 int8
      "addi %0, %0, 4\n\t"
      "addi %1, %1, 4\n\t"
      "vsetivli x0, 4, e32, m1, ta, ma\n\t"
      "vsext.vf4 v4, v2\n\t"          // widen x  e8 -> e32
      "vsext.vf4 v5, v3\n\t"          // widen w  e8 -> e32
      "vmacc.vv v1, v4, v5\n\t"       // v1[k] += x[k]*w[k] (e32)
      "addi %2, %2, -1\n\t"
      "bnez %2, 1b\n\t"
      "vredsum.vs v6, v1, v7\n\t"     // sum 4 lanes; seed = v7 (zero, NOT v1!)
      "vmv.x.s %3, v6\n\t"            // extract
      : "+r"(pw), "+r"(px), "+r"(chunks), "=r"(out[r])
      :
      : "v1", "v2", "v3", "v4", "v5", "v6", "memory");
  }
}

// scalar reference (same as vdot-bench)
static void kernel_scalar(void) {
  for (int r = 0; r < 4; r++) {
    int32_t s = 0;
    for (int k = 0; k < K; k++) s += (int32_t)w[r][k] * (int32_t)x[k];
    out_s[r] = s;
  }
}

int main(void) {
  enable_vs();
  for (int r = 0; r < 4; r++)
    for (int k = 0; k < K; k++) {
      w[r][k] = (int8_t)((k * 7 + 3 + r * 5) & 0x7f);
      x[k] = (int8_t)((k * 3 + 1 + r) & 0x7f);
    }
  // warmup + correctness
  kernel_rvv();
  kernel_scalar();
  for (int r = 0; r < 4; r++)
    if (out[r] != out_s[r]) {
      printf("MISMATCH r%d: rvv=%d scalar=%d\n", r, out[r], out_s[r]);
      goto bench;
    }
  printf("correctness: OK (v[0]=%d s[0]=%d)\n", out[0], out_s[0]);

bench:
  {
    unsigned long c0 = 0, c1 = 0, i0 = 0, i1 = 0;
    unsigned long best_c = ~0UL, best_i = ~0UL;
    asm volatile("rdcycle %0\n\trdinstret %1" : "=r"(c0), "=r"(i0));
    for (int t = 0; t < REPEAT; t++) kernel_rvv();
    asm volatile("rdcycle %0\n\trdinstret %1" : "=r"(c1), "=r"(i1));
    best_c = c1 - c0; best_i = i1 - i0;
    printf("rvv   : %lu cycles, %lu instrs, IPC %d.%03d\n", best_c, best_i,
           (int)(best_i / (best_c ? best_c : 1)),
           (int)((best_i * 1000 / (best_c ? best_c : 1)) % 1000));

    c0 = 0; c1 = 0; i0 = 0; i1 = 0;
    asm volatile("rdcycle %0\n\trdinstret %1" : "=r"(c0), "=r"(i0));
    for (int t = 0; t < REPEAT; t++) kernel_scalar();
    asm volatile("rdcycle %0\n\trdinstret %1" : "=r"(c1), "=r"(i1));
    printf("scalar: %lu cycles, %lu instrs, IPC %d.%03d\n", c1 - c0, i1 - i0,
           (int)((i1 - i0) / (c1 - c0)),
           (int)(((i1 - i0) * 1000 / (c1 - c0)) % 1000));
    printf("rvv speedup vs scalar: %d.%02dx (cycle)\n",
           (int)((c1 - c0) / best_c), (int)(((c1 - c0) * 100 / best_c) % 100));
  }
  printf("rvv-baseline DONE\n");
  return 0;
}
