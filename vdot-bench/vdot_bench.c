// vdot.vv performance benchmark: int8 GEMV (4 rows x K) on XiangShan VDot extension
//
// VNNI-style layout:
//   vs1 (x replicated)   chunk j = [x[j..j+3], x[j..j+3], x[j..j+3], x[j..j+3]]
//   vs2 (W interleaved)  chunk j = [W0[j..j+3], W1[j..j+3], W2[j..j+3], W3[j..j+3]]
// Each vdot.vv instruction then performs 4 rows x 4 elements = 16 int8 MACs,
// with vd lane k accumulating row k's dot product.
//
// Baseline: scalar C loop (same computation, same data, int32 accumulators).

#include <am.h>
#include <klib.h>

#define K 1024
#define REPEAT 10

static int8_t w[4][K] __attribute__((aligned(64)));        // row-major weights
static int8_t x[K] __attribute__((aligned(64)));           // input vector
static int8_t x_rep[4 * K] __attribute__((aligned(64)));   // x replicated x4 per 16-byte chunk
static int8_t w_ilv[4 * K] __attribute__((aligned(64)));   // W rows interleaved per 16-byte chunk
static int32_t out_v[4];
static int32_t out_s[4];

static uint64_t cycle0, cycle1, instr0, instr1;

static inline uint64_t rdcycle64(void) {
  uint64_t c;
  asm volatile("rdcycle %0" : "=r"(c));
  return c;
}
static inline uint64_t rdinstret64(void) {
  uint64_t c;
  asm volatile("rdinstret %0" : "=r"(c));
  return c;
}

static void init(void) {
  for (int j = 0; j < K; j++) {
    x[j] = (int8_t)(j * 7 + 3);
    for (int r = 0; r < 4; r++) w[r][j] = (int8_t)(j * (r + 1) - r * 5 + 1);
  }
  for (int c = 0; c < K / 4; c++) {
    for (int r = 0; r < 4; r++) {
      for (int b = 0; b < 4; b++) {
        x_rep[c * 16 + r * 4 + b] = x[c * 4 + b];
        w_ilv[c * 16 + r * 4 + b] = w[r][c * 4 + b];
      }
    }
  }
}

static void kernel_vdot(void) {
  for (int rep = 0; rep < REPEAT; rep++) {
    int8_t *px = x_rep, *pw = w_ilv;
    long cnt = K / 4;  // 16-byte chunks, each covering 4 K-elements x 4 rows
    // 注意: 数据本就是 16 字节块, 用 e32 视图加载(vl=4)与 e8 视图(vl=16)字节完全相同,
    // 从而避免循环内反复切换 SEW
    asm volatile(
      "vsetivli x0, 4, e32, m1, ta, ma\n\t"
      "vmv.v.i v1, 0\n\t"
      "1:\n\t"
      "vle32.v v2, (%0)\n\t"
      "vle32.v v3, (%1)\n\t"
      "addi %0, %0, 16\n\t"
      "addi %1, %1, 16\n\t"
      ".word 0xfa21a0d7\n\t"              // vdot.vv v1, v2, v3
      "addi %2, %2, -1\n\t"
      "bnez %2, 1b\n\t"
      : "+r"(px), "+r"(pw), "+r"(cnt)
      :
      : "v1", "v2", "v3", "memory");
    // horizontal sum of the 4 lane accumulators
    int32_t lanes[4];
    asm volatile(
      "vsetivli x0, 4, e32, m1, ta, ma\n\t"
      "vse32.v v1, (%0)\n\t"
      : : "r"(lanes) : "memory");
    out_v[0] += lanes[0]; out_v[1] += lanes[1];
    out_v[2] += lanes[2]; out_v[3] += lanes[3];
  }
}

static void kernel_scalar(void) {
  for (int rep = 0; rep < REPEAT; rep++) {
    for (int r = 0; r < 4; r++) {
      int32_t s = 0;
      for (int j = 0; j < K; j++)
        s += (int32_t)w[r][j] * (int32_t)x[j];
      out_s[r] += s;
    }
  }
}

int main(void) {
  init();
  asm volatile("csrs mstatus, %0" :: "r"(0x600) : "memory"); // enable VS

  // warm-up + correctness check (single pass via REPEAT=1 semantics already)
  kernel_scalar();
  kernel_vdot();
  int pass = 1;
  for (int r = 0; r < 4; r++) {
    // out_v accumulated REPEAT times, out_s too — both should match
    if (out_v[r] != out_s[r]) pass = 0;
  }
  printf("correctness: %s (v[0]=%d s[0]=%d)\n", pass ? "OK" : "MISMATCH", out_v[0], out_s[0]);

  // timed runs (fresh accumulators)
  for (int r = 0; r < 4; r++) { out_v[r] = 0; out_s[r] = 0; }
  cycle0 = rdcycle64(); instr0 = rdinstret64();
  kernel_vdot();
  cycle1 = rdcycle64(); instr1 = rdinstret64();
  uint64_t cyc_v = cycle1 - cycle0, ins_v = instr1 - instr0;

  cycle0 = rdcycle64(); instr0 = rdinstret64();
  kernel_scalar();
  cycle1 = rdcycle64(); instr1 = rdinstret64();
  uint64_t cyc_s = cycle1 - cycle0, ins_s = instr1 - instr0;

  printf("vdot  : %lu cycles, %lu instrs, IPC %.3f\n", cyc_v, ins_v, (double)ins_v / cyc_v);
  printf("scalar: %lu cycles, %lu instrs, IPC %.3f\n", cyc_s, ins_s, (double)ins_s / cyc_s);
  printf("speedup: %.2fx (cycle), %.2fx (instr)\n",
         (double)cyc_s / cyc_v, (double)ins_s / ins_v);
  printf("MACs per vdot instruction: 16\n");
  printf("vdot-test-bench DONE\n");
  return 0;
}
