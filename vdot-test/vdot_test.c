// vdot.vv custom instruction test for XiangShan (kunminghu-v3 + VDot extension)
// Semantics: vdot.vv vd, vs2, vs1  (vsew=32)
//   vd[k] (int32) += sum_{j=0..3} int8(vs2[4k+j]) * int8(vs1[4k+j])
// Encoding: funct6=111110, vm=1, funct3=010, opcode=1010111
//   vdot.vv v1, v2, v3  ->  0xfa21a0d7

#include <am.h>
#include <klib.h>

#define N 16  // 16 int8 elements per vector register (VLEN=128, m1)

int8_t a[N] = { 1, -2, 3, -4, 5, -6, 7, -8, 9, -10, 11, -12, 13, -14, 15, -16 };
int8_t b[N] = { -1, 3, -5, 7, -9, 11, -13, 15, -17, 19, -21, 23, -25, 27, -29, 31 };
int32_t hw[4];
int32_t sw[4];

static void enable_vector_state(void) {
  // mstatus.VS (bits 10:9) = Dirty (0b11) so that vector instructions are legal
  asm volatile("li t0, 0x600\n\tcsrs mstatus, t0" ::: "t0", "memory");
}

static void run_vdot(void) {
  int8_t *pa = a, *pb = b;
  int32_t *pr = hw;
  asm volatile(
    "vsetivli x0, 16, e8, m1, ta, ma\n\t"
    "vle8.v v2, (%0)\n\t"
    "vle8.v v3, (%1)\n\t"
    "vsetivli x0, 4, e32, m1, ta, ma\n\t"
    "vmv.v.i v1, 0\n\t"
    ".word 0xfa21a0d7\n\t"      // vdot.vv v1, v2, v3
    "vse32.v v1, (%2)\n\t"
    : : "r"(pa), "r"(pb), "r"(pr)
    : "v1", "v2", "v3", "memory");
}

static void run_reference(void) {
  for (int k = 0; k < 4; k++) {
    int32_t s = 0;
    for (int j = 0; j < 4; j++)
      s += (int32_t)a[4 * k + j] * (int32_t)b[4 * k + j];
    sw[k] = s;
  }
}

int main(void) {
  enable_vector_state();
  run_reference();
  run_vdot();

  int pass = 1;
  for (int k = 0; k < 4; k++) {
    if (hw[k] != sw[k]) pass = 0;
    printf("  group %d: hw=%d sw=%d %s\n", k, hw[k], sw[k],
           hw[k] == sw[k] ? "OK" : "MISMATCH");
  }
  if (pass) {
    printf("vdot-test PASS\n");
  } else {
    printf("vdot-test FAIL\n");
  }
  return 0;
}
