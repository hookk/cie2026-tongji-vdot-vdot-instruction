// Discriminator test: is vdot's oldVd read ALWAYS zero, or only after a vdot producer?
// Case A: v1 written by vmv.v.v (move)     -> vdot : expect moveVal + dot4
// Case B: v1 written by vmacc.vv            -> vdot : expect vmaccVal + dot4
// Case C: v1 written by another vdot        -> vdot : expect vdotVal + dot4 (known broken)
#include <am.h>
#include <klib.h>

static int32_t out[4];

// dot4 per lane k: bytes of B-lane k (4 signed bytes: 1,2,3,4 / 5,6,7,8 / ...) times
// a FIXED byte pattern taken from A lane? We make software reference explicit instead.

static void enable_vs(void) {
  asm volatile("li t0, 0x600\n\tcsrs mstatus, t0" ::: "t0", "memory");
}

// Software reference for one vdot: lane k = init[k] + sum_{j=0..3} s2b[4k+j]*s1b[4k+j]
// where s2b = bytes of the 16-byte region src2, s1b = bytes of src1.
static int32_t dot4_ref(const int8_t *s2, const int8_t *s1) {
  int32_t s = 0;
  for (int j = 0; j < 4; j++) s += (int32_t)s2[j] * (int32_t)s1[j];
  return s;
}

int main(void) {
  enable_vs();

  // Source vectors: v2 = bytes (1,2,3,4 | 5,6,7,8 | 9,10,11,12 | 13,14,15,16)
  //                 v3 = bytes (2,2,2,2 | 3,3,3,3 | 4,4,4,4 | 5,5,5,5)
  // lane0 dot4 = 1*2+2*2+3*2+4*2 = 20, lane1 = (5+6+7+8)*3=78, lane2=132, lane3=190
  static int8_t s2[16], s1[16];
  for (int i = 0; i < 16; i++) { s2[i] = i + 1; s1[i] = (i / 4) + 2; }
  int32_t d[4];
  for (int k = 0; k < 4; k++) d[k] = dot4_ref(&s2[4*k], &s1[4*k]);

  // ---------- Case A: vmv.v.v writes v1 = v4 (nonzero), then vdot ----------
  for (int i = 0; i < 4; i++) out[i] = 0x100 + i;  // v4 = 256,257,258,259
  int32_t *ps2 = (int32_t*)s2, *ps1 = (int32_t*)s1, *po = out;
  asm volatile(
    "vsetivli x0, 4, e32, m1, ta, ma\n\t"
    "vle32.v v2, (%0)\n\t"
    "vle32.v v3, (%1)\n\t"
    "vle32.v v4, (%2)\n\t"
    "vmv.v.v v1, v4\n\t"
    ".word 0xfa21a0d7\n\t"        // vdot.vv v1, v2, v3
    "vse32.v v1, (%3)\n\t"
    : : "r"(ps2), "r"(ps1), "r"(po), "r"(po)
    : "v1", "v2", "v3", "v4", "memory");
  {
    int ok = 1;
    for (int k = 0; k < 4; k++) if (out[k] != 0x100 + k + d[k]) ok = 0;
    printf("A vmv-producer : got[%d,%d,%d,%d] want[%d,%d,%d,%d] %s\n",
      out[0], out[1], out[2], out[3],
      0x100+0+d[0], 0x100+1+d[1], 0x100+2+d[2], 0x100+3+d[3],
      ok ? "OK" : "MISMATCH");
  }

  // ---------- Case B: vmacc.vv writes v1, then vdot ----------
  // vmacc: v1[k] += v5[k]*v3[k] elementwise e32. v5 = 10,20,30,40; v3 lanes as e32:
  int32_t v3e32[4];  for (int k = 0; k < 4; k++) v3e32[k] = ps1[k]; // v3 lanes as ints
  // NOTE: vmacc e32: v1[k] = v4? simpler: reset v1 = 0 first via vmv.v.i
  asm volatile(
    "vsetivli x0, 4, e32, m1, ta, ma\n\t"
    "vle32.v v5, (%0)\n\t"
    "vmv.v.i v1, 0\n\t"
    ".word 0xb651a0d7\n\t"         // vmacc.vv v1, v5, v3
    "vsetivli x0, 3, e32, m1, ta, ma\n\t"  // vl=3 < vlmax: defeat the VL-is-vlmax fast path
    ".word 0xfa21a0d7\n\t"        // vdot.vv v1, v2, v3
    "vse32.v v1, (%1)\n\t"
    : : "r"((int32_t*)(int32_t[]){10,20,30,40}), "r"(po)
    : "v1", "v2", "v3", "v5", "memory");
  // NOTE: with vl=3, lane 3 is tail (ta => agnostic). Compare only lanes 0-2 below.
  // nop sled AFTER the asm does not help; the sled must be BETWEEN producer and consumer
  {
    int32_t want[4];
    for (int k = 0; k < 4; k++) want[k] = (int32_t[]){10,20,30,40}[k] * v3e32[k] + d[k];
    int ok = 1;
    for (int k = 0; k < 4; k++) if (out[k] != want[k]) ok = 0;
    printf("B vmacc-producer: got[%d,%d,%d,%d] want[%d,%d,%d,%d] %s\n",
      out[0], out[1], out[2], out[3], want[0], want[1], want[2], want[3],
      ok ? "OK" : "MISMATCH");
  }

  // ---------- Case B2: same as B but with a NOP sled BETWEEN vmacc and vdot ----------
  asm volatile(
    "vsetivli x0, 4, e32, m1, ta, ma\n\t"
    "vle32.v v5, (%0)\n\t"
    "vmv.v.i v1, 0\n\t"
    ".word 0xb651a0d7\n\t"         // vmacc.vv v1, v5, v3
    : : "r"((int32_t*)(int32_t[]){10,20,30,40})
    : "v1", "v5", "memory");
  for (volatile int i = 0; i < 30; i++) asm volatile("addi x0, x0, 0");
  asm volatile(
    "vsetivli x0, 4, e32, m1, ta, ma\n\t"
    ".word 0xfa21a0d7\n\t"        // vdot.vv v1, v2, v3
    "vse32.v v1, (%1)\n\t"
    : : "r"((int32_t*)(int32_t[]){10,20,30,40}), "r"(po)
    : "v1", "v2", "v3", "memory");
  {
    int32_t want[4];
    for (int k = 0; k < 4; k++) want[k] = (int32_t[]){10,20,30,40}[k] * v3e32[k] + d[k];
    int ok = 1;
    for (int k = 0; k < 4; k++) if (out[k] != want[k]) ok = 0;
    printf("B2 vmacc+sled    : got[%d,%d,%d,%d] want[%d,%d,%d,%d] %s\n",
      out[0], out[1], out[2], out[3], want[0], want[1], want[2], want[3],
      ok ? "OK" : "MISMATCH");
  }

  // ---------- Case C: chained vdot (known broken) ----------
  asm volatile(
    "vsetivli x0, 4, e32, m1, ta, ma\n\t"
    "vmv.v.i v1, 0\n\t"
    ".word 0xfa21a0d7\n\t"        // vdot #1: v1 = d
    ".word 0xfa21a0d7\n\t"        // vdot #2: v1 = d + d
    "vse32.v v1, (%0)\n\t"
    : : "r"(po)
    : "v1", "v2", "v3", "memory");
  {
    int ok = 1;
    for (int k = 0; k < 4; k++) if (out[k] != 2 * d[k]) ok = 0;
    printf("C vdot-producer : got[%d,%d,%d,%d] want[%d,%d,%d,%d] %s\n",
      out[0], out[1], out[2], out[3], 2*d[0], 2*d[1], 2*d[2], 2*d[3],
      ok ? "OK" : "MISMATCH");
  }

  printf("oldvd-discriminator DONE\n");
  return 0;
}
