// llm-layer: end-to-end quantized linear layer benchmark (scalar vs RVV vs vdot).
// Simulates the dominant compute block of LLM inference:
//   Y[M][N] = (X[M][K]_int8 * W[N][K]_int8) >> 8   (int8 weights, int32 accum,
//   shift-dequant) — including the dequant/store glue, the metric where the
//   nanhu-vdot paper reports ~+30% end-to-end (vs our kernel-level 4.2x).
#include <am.h>
#include <klib.h>

#define M 4     // tokens
#define N 32    // outputs
#define K 256   // reduction dim
#define SCALE_SHIFT 8

static int8_t W[N][K] __attribute__((aligned(64)));
static int8_t X[M][K] __attribute__((aligned(64)));
static int32_t Y_s[M][N], Y_v[M][N], Y_r[M][N];
// VNNI prepacked layouts (offline weight prepack, as real engines do):
static int8_t X_rep[M][4 * K] __attribute__((aligned(64)));  // x chunk replicated x4 per 16B
static int8_t W_ilv[N][4 * K] __attribute__((aligned(64)));  // 4 W rows interleaved per 16B

static void enable_vs(void) {
  asm volatile("li t0, 0x600\n\tcsrs mstatus, t0" ::: "t0", "memory");
}

static void linear_scalar(void) {
  for (int m = 0; m < M; m++)
    for (int n = 0; n < N; n++) {
      int32_t s = 0;
      for (int k = 0; k < K; k++) s += (int32_t)X[m][k] * (int32_t)W[n][k];
      Y_s[m][n] = s >> SCALE_SHIFT;
    }
}

static void linear_vdot(void) {
  for (int m = 0; m < M; m++)
    for (int nb = 0; nb < N / 4; nb++) {
      int8_t *px = X_rep[m], *pw = W_ilv[nb * 4];
      long cnt = K / 4;
      int32_t *py = &Y_v[m][nb * 4];
      asm volatile(
        "vsetivli x0, 4, e32, m1, ta, ma\n\t"
        "vmv.v.i v1, 0\n\t"
        "1:\n\t"
        "vle32.v v2, (%0)\n\t"
        "vle32.v v3, (%1)\n\t"
        "addi %0, %0, 16\n\t"
        "addi %1, %1, 16\n\t"
        ".word 0xfa21a0d7\n\t"      // vdot.vv v1, v2, v3
        "addi %2, %2, -1\n\t"
        "bnez %2, 1b\n\t"
        "vsrl.vi v1, v1, 8\n\t"     // dequant: >> 8 (vectorized)
        "vse32.v v1, (%3)\n\t"
        : "+r"(px), "+r"(pw), "+r"(cnt)
        : "r"(py)
        : "v1", "v2", "v3", "memory");
    }
}

static void linear_rvv(void) {
  for (int m = 0; m < M; m++)
    for (int n = 0; n < N; n++) {
      int8_t *px = X[m], *pw = W[n];
      long chunks = K / 4;
      int32_t acc;
      asm volatile(
        "vsetivli x0, 4, e32, m1, ta, ma\n\t"
        "vmv.v.i v1, 0\n\t"
        "vmv.v.i v7, 0\n\t"
        "1:\n\t"
        "vsetivli x0, 4, e8, m1, ta, ma\n\t"
        "vle8.v v2, (%1)\n\t"
        "vle8.v v3, (%0)\n\t"
        "addi %0, %0, 4\n\t"
        "addi %1, %1, 4\n\t"
        "vsetivli x0, 4, e32, m1, ta, ma\n\t"
        "vsext.vf4 v4, v2\n\t"
        "vsext.vf4 v5, v3\n\t"
        "vmacc.vv v1, v4, v5\n\t"
        "addi %2, %2, -1\n\t"
        "bnez %2, 1b\n\t"
        "vredsum.vs v6, v1, v7\n\t"
        "vsrl.vi v6, v6, 8\n\t"
        "vmv.x.s %3, v6\n\t"
        : "+r"(pw), "+r"(px), "+r"(chunks), "=r"(acc)
        :
        : "v1", "v2", "v3", "v4", "v5", "v6", "v7", "memory");
      Y_r[m][n] = acc;
    }
}

// VNNI prepack. vdot lane j computes sum_c dot4(x[4c..4c+3], W[n0+j][4c..4c+3]):
//   vs2 (x side): each 16B chunk = x[4c..4c+3] replicated 4x
//   vs1 (W side): each 16B chunk lane j = W[n0+j][4c..4c+3]
static void prepack(void) {
  for (int m = 0; m < M; m++)
    for (int c = 0; c < K / 4; c++)
      for (int j = 0; j < 4; j++)
        for (int q = 0; q < 4; q++)
          X_rep[m][16 * c + 4 * j + q] = X[m][4 * c + q];
  for (int nb = 0; nb < N / 4; nb++)
    for (int c = 0; c < K / 4; c++)
      for (int j = 0; j < 4; j++)
        for (int q = 0; q < 4; q++)
          W_ilv[nb * 4][16 * c + 4 * j + q] = W[nb * 4 + j][4 * c + q];
}

int main(void) {
  enable_vs();
  for (int n = 0; n < N; n++)
    for (int k = 0; k < K; k++) W[n][k] = (int8_t)(((k * 5 + n * 3 + 1) & 0x7f) - 0x10);
  for (int m = 0; m < M; m++)
    for (int k = 0; k < K; k++) X[m][k] = (int8_t)(((k * 3 + m * 7 + 2) & 0x7f) - 0x20);
  prepack();

  linear_scalar();
  linear_vdot();
  linear_rvv();

  int ok = 1;
  for (int m = 0; m < M && ok; m++)
    for (int n = 0; n < N; n++)
      if (Y_s[m][n] != Y_v[m][n] || Y_s[m][n] != Y_r[m][n]) {
        printf("MISMATCH m%d n%d: s=%d vdot=%d rvv=%d\n", m, n, Y_s[m][n], Y_v[m][n], Y_r[m][n]);
        ok = 0; break;
      }
  printf("correctness: %s\n", ok ? "OK" : "MISMATCH");

  unsigned long c0, c1, i0, i1;
  asm volatile("rdcycle %0\n\trdinstret %1" : "=r"(c0), "=r"(i0));
  linear_vdot();
  asm volatile("rdcycle %0\n\trdinstret %1" : "=r"(c1), "=r"(i1));
  unsigned long cv = c1 - c0, iv = i1 - i0;
  printf("vdot  : %lu cycles, %lu instrs\n", cv, iv);

  asm volatile("rdcycle %0\n\trdinstret %1" : "=r"(c0), "=r"(i0));
  linear_rvv();
  asm volatile("rdcycle %0\n\trdinstret %1" : "=r"(c1), "=r"(i1));
  unsigned long cr = c1 - c0, ir = i1 - i0;
  printf("rvv   : %lu cycles, %lu instrs\n", cr, ir);

  asm volatile("rdcycle %0\n\trdinstret %1" : "=r"(c0), "=r"(i0));
  linear_scalar();
  asm volatile("rdcycle %0\n\trdinstret %1" : "=r"(c1), "=r"(i1));
  unsigned long cs = c1 - c0, is = i1 - i0;
  printf("scalar: %lu cycles, %lu instrs\n", cs, is);

  printf("e2e speedup: vdot/scalar=%d.%02dx  vdot/rvv=%d.%02dx (cycle)\n",
         (int)(cs / cv), (int)((cs * 100 / cv) % 100),
         (int)(cr / cv), (int)((cr * 100 / cv) % 100));
  printf("llm-layer DONE\n");
  return 0;
}
