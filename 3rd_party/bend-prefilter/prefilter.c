
// Imports
// =======

// The Objective-C headers take #include: a build (-o) reads an
// #import as the framework of an effect.

#pragma clang fp contract(off)

#ifdef __CUDACC_RTC__
#define BEND_RTC 1
#endif

#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
#elif !BEND_RTC
#ifdef __APPLE__
#define _DARWIN_UNLIMITED_SELECT
#else
#define _GNU_SOURCE
#endif
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <unistd.h>
#include <signal.h>
#include <sys/mman.h>
#include <time.h>
#include <poll.h>
#include <sys/select.h>
#include <fcntl.h>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
#ifdef __OBJC__
#include <Metal/Metal.h>
#include <Foundation/Foundation.h>
#elif BEND_CUDA
#include <cuda.h>
#include <nvrtc.h>
#include <sys/stat.h>
#endif
#endif

// Dialect
// =======

// Metal needs coherent(device) (MSL 3.2), or M1-class parts lose stores
// across threadgroups; CUDA lanes hand off through a32 and FENCE. The
// preserve_* attributes need clang 19+ and an optimized build. A segment is
// a case of the device's switch, or a host preserve_none function entered
// by musttail.

#ifdef __METAL_VERSION__
#if __METAL_VERSION__ >= 320
#define DEV     coherent(device) device
#else
#define DEV     device
#endif
#define THR     thread
#define TG      threadgroup
#define INLINE  inline
#define OUTLINE static
#define CONSTV  constant
#define DEVICE  1
#define FENCE() atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst)
#define BAR()   threadgroup_barrier(mem_flags::mem_threadgroup)
#define BARD()  threadgroup_barrier(mem_flags::mem_device \
  | mem_flags::mem_threadgroup)
#else
#define DEV
#define THR
#define TG
#define INLINE  static inline
#define CONSTV  static const
#ifdef BEND_RTC
#define OUTLINE FAR
#define DEVICE  1
#define clz(x)  (u32)__clz((int)(x))
#define popcount(x) (u32)__popc(x)
#define FENCE() __threadfence()
#define BAR()   __syncthreads()
#define BARD()  { __threadfence(); __syncthreads(); }
#else
#if __has_attribute(preserve_none) && __has_attribute(preserve_most) \
  && __OPTIMIZE__
#define PRESERVE(A) __attribute__((A))
#else
#define PRESERVE(A)
#endif
#define OUTLINE FAR __attribute__((cold)) PRESERVE(preserve_most)
#define DEVICE  0
#define clz(x)  (u32)__builtin_clz(x)
#define popcount(x) (u32)__builtin_popcount(x)
#define FENCE() ((void)0)
#endif
#endif
#define FAR static __attribute__((noinline))

// The device inlines a spin once per caller, so a long one is a call there.
// The host lets clang decide, but for a long F32 loop (emit_native).
#if DEVICE
#define DFAR       FAR
#define LOCK(l)
#define UNLOCK(l)
#define WL_CASE(F) case F: {
#define WL_OPEN    {
#define WL_JMP(F)  { fid = (F); break; }
#define WL_DYN     WL_JMP
#else
#define DFAR       INLINE
#define LOCK(l)    while (__atomic_exchange_n(&(l), 1, __ATOMIC_ACQUIRE)) {}
#define UNLOCK(l)  __atomic_store_n(&(l), 0, __ATOMIC_RELEASE)
#define WL_FN      FAR PRESERVE(preserve_none) Term
#define WL_CASE(F) WL_FN WL_##F(WL_SIG) {
#define WL_OPEN    { WL_BANK u32 rn;
#define WL_JMP(F)  __attribute__((musttail)) return WL_##F(WL_ALL)
#define WL_DYN(F)  __attribute__((musttail)) return wl_tab[F](WL_ALL)
#endif
#define WL_SPIN     for (u32 wpoll = 0;;) { if (err_spun(e, &wpoll)) { return 0; }
#define WL_SPUN     } break;
#define WL_AGAIN(F) continue

#define LANE_STEP (DEVICE ? (long)CUBE : 1)
#define STK(I)    sp[(long)(I) * LANE_STEP]

#define WL_RETN(N)  { rn = (N); sp -= LANE_STEP; WL_DYN((u32)STK(0)); }
#define WL_CONT     STK(-3)
#define WL_IDX      STK(-2)
#define WL_POPN(N)  sp -= (N) * LANE_STEP
#define WL_PUSHN(N) sp += (N) * LANE_STEP
#define WL_FRAME(T) \
  u64 wtl = task_tail(T); \
  STK(0) = e.mem[wtl]; \
  STK(1) = (e.mem[wtl + 1] >> 32) & 0xFFFF; \
  STK(2) = FID_EXIT; \
  WL_PUSHN(3);
#define WL_ARGS(A, N) \
  for (u32 wi = 0; wi < (N); wi += 1) { \
    STK(wi) = e.mem[(A) + wi]; \
  } \
  WL_PUSHN(N);
#define WL_ROOM(N) \
  if (DEVICE && sp + (N) * CUBE >= e.mem + STAT_OFF + CUBE) { \
    err_post(e.mem, ERR_DEEP); \
    return 0; \
  }

// Types
// =====

#ifdef __METAL_VERSION__
typedef ulong u64;
typedef uint  u32;
typedef uchar u8;
#elif BEND_RTC
typedef unsigned long long u64;
typedef unsigned int       u32;
typedef unsigned char      u8;
#else
typedef uint64_t u64;
typedef uint32_t u32;
typedef uint8_t  u8;
#endif
typedef unsigned short u16;
typedef float f32;

typedef u64 Term;

typedef struct {
  DEV u64* mem;
  DEV u64* alc;
#if DEVICE
  THR u32* stop;
#endif
} Env;

typedef struct {
  u64 off;
  u32 rd;
  u32 wr;
  u32 top;
} Bank;

#if DEVICE
typedef u32 u32a;
#else
typedef u32 __attribute__((may_alias)) u32a;
#endif

// Constants
// =========

#define TAG_PAK 1ull
#define TAG_CTR 2ull
#define TAG_CLO 3ull
#define TAG_BUF 4ull
#define TAG_TSK 5ull
#define TAG_ARR 6ull

#define TERM_HOLE (~0ull)
#define LOC_MASK  ((1ull << 40) - 1)
#define RFC_BIT   (1ull << 63)
#define RFC_CNT   ((1u << 24) - 1)
#define NAT_IMM   ((1ull << 48) - 1)

enum { ERR_RING = 1, ERR_TAGS, ERR_HEAP, ERR_FIDS, ERR_NATS, ERR_RFCS,
  ERR_DEEP, ERR_ARRS, ERR_CNTS };

#define LINE      16
#define PAGE_BITS 7
#define PAGE_LEN  (1ull << PAGE_BITS)
#define CUBE_T    128
#define CUBE      ((u64)CUBE_T * CUBE_T)
#define CUBE_G    (1u << CUBE_LOG)
#define LANES     ((u64)CUBE_T << CUBE_LOG)
#define RING_LEN  (1ull << (17 - CUBE_LOG))
#define STAK_LEN  (1ull << 11)
#define NCLS      8
#define NCLS_ALL  32
#define IO_HELP   64

#define TG_HOLD   2304
#define CHUNK     256
#define CAP_WORDS 32768
#define QUANTUM   (DEVICE ? PAGE_LEN \
  : KEEP_WORDS < 32 * PAGE_LEN ? KEEP_WORDS : 32 * PAGE_LEN)
#define RING_WORDS ((1ull << 10) + 2)

#define H_BUMP       0
#define H_CAP        1
#define H_CURSOR     LINE
#define H_FRONT      (H_CURSOR + 1)
#define H_GROUPS     (H_CURSOR + 2)
#define H_ROOT_DONE  (2 * LINE)
#define H_ERROR_CODE (3 * LINE)
#define H_ROOT_WORD  (4 * LINE)
#define H_BANK       (H_ROOT_WORD + WL_RESW)

#define PAGE_UP(n) (((n) + PAGE_LEN - 1) & ~(PAGE_LEN - 1))
#define ALC_OFF  PAGE_UP(H_BANK + 3 * NCLS_ALL)
#define RING_OFF (ALC_OFF + CUBE * 2 * NCLS_ALL)
#define STAK_OFF (RING_OFF + CUBE * RING_WORDS)
#define STAT_OFF (STAK_OFF + CUBE * STAK_LEN)
#define HEAP_OFF (STAT_OFF + PAGE_UP(STAT_LEN))

// Globals
// =======

// The bag is 2^CUBE_LOG groups of CUBE_T lanes (a -D constant on the
// device).

#if !DEVICE

static u64*    CORPUS;
static u64    ALC[CUBE_T][3 * NCLS_ALL] __attribute__((aligned(128)));
static u32    KEEP_WORDS;
static u32    CUBE_LOG = 7;
static u32    bank_lock;

static u32             pool_size;
static u32             pool_row;
static u32             pool_done;
static pthread_mutex_t pool_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  pool_wake = PTHREAD_COND_INITIALIZER;
static pthread_cond_t  pool_join = PTHREAD_COND_INITIALIZER;

#if BEND_METAL || BEND_CUDA
#pragma clang diagnostic ignored "-Wc23-extensions"
static const char BEND_SRC[] = {
#embed __FILE__
, 0 };
#endif

#ifdef __OBJC__
static id<MTLDevice>               gpu_dev;
static id<MTLCommandQueue>         gpu_que;
static id<MTLComputePipelineState> gpu_pso;
static id<MTLBuffer>               gpu_buf;
static id<MTLComputeCommandEncoder> gpu_enc;
#elif BEND_CUDA
static CUdevice   gpu_dev;
static CUmodule   gpu_lib;
static CUfunction gpu_pso;
static CUdeviceptr gpu_front;
#endif
static bool io_gpu;
static DEV Term*  io_stk;

static const char* CLI_HELP =
  "usage: %s [+RTS options -RTS] [arguments]\n"
  "  --threads N       worker threads, 1 to 128 (default: the CPU count)\n"
  "  --gpu on|off|4GB  run ! calls on the GPU, over this much of its memory\n"
  "                    (default: on if present, over 2GB on Metal)\n"
  "  --gpu-build       write the GPU program and exit\n"
  "  --help            show this text\n";

static Term f32_show(Env e, Term x);
static Term f32_read(Env e, Term s);
static bool corpus_grow(u64* H, u64 need);

#else

#define KEEP_WORDS CHUNK
#define f32_show(e, x) (err_post(e.mem, ERR_FIDS), 0)
#define f32_read(e, s) (err_post(e.mem, ERR_FIDS), 0)
#define corpus_grow(H, n) (*e.stop = 1, false)

#endif

// Tables
// ======

typedef struct { u8 ar, resw, bangs, nofk; } Fid;
typedef struct { u8 ar, hot; u16 spine; } Cid;

#define CID_Tuple 0
#define CID_SNil 1
#define CID_SCon 2
#define CID_WCon 3
#define CID_Emit 4
#define CID_Halt 5
#define CID_Exit 6
#define CID_Fail 7
#define CID_Done 8
#define CID_Ready 9
#define CID_Wait 10
#define CID_None 11
#define CID_Some 12
#define CID_False 13
#define CID_True 14
#define CID_Unit 15
#define CID_Chr 16
#define CID_Nil 17
#define CID_Con 18
#define CID_Opts 19
#define CID_pf_fasta_Parsed 20
#define CID_pf_fasta_RawNil 21
#define CID_pf_fasta_RawCon 22
#define CID_pf_fasta_FA 23
#define CID_RSum 24
#define CID_pf_fasta_Raw 25
#define CID_pf_fasta_PLNil 26
#define CID_pf_fasta_PLCon 27
#define CID_pf_fasta_RB 28
#define CID_pf_fasta_Pc 29
#define CID_pf_core_Cfg 30
#define CID_pf_num_DV 31
#define CID_pf_num_Thr 32
#define CID_pf_num_Dec 33
#define CID_Run 34
#define CID_pf_core_STNil 35
#define CID_pf_core_STLeaf 36
#define CID_pf_core_STNode 37
#define CID_pf_core_LY 38
#define CID_pf_fasta_SegNil 39
#define CID_pf_fasta_SegCon 40
#define CID_pf_num_W2 41
#define CID_pf_num_DVal 42
#define CID_pf_num_DS 43
#define CID_pf_core_FP 44
#define CID_pf_core_SLNil 45
#define CID_pf_core_SLCon 46
#define CID_WA 47
#define CID_pf_core_PR 48
#define CID_pf_fasta_CTNil 49
#define CID_pf_fasta_CTLeaf 50
#define CID_pf_fasta_CTNode 51
#define CID_pf_fasta_PT 52
#define CID_pf_num_QR 53
#define CID_pf_num_G6 54
#define CID_WF 55
#define CID_pf_core_RB 56
#define CID_pf_core_BS 57
#define CID_pf_core_DTNil 58
#define CID_pf_core_DTLeaf 59
#define CID_pf_core_DTNode 60
#define CID_pf_core_BR 61
#define CID_pf_core_BTNil 62
#define CID_pf_core_BTLeaf 63
#define CID_pf_core_BTNode 64
#define CID_pf_fasta_CONil 65
#define CID_pf_fasta_COLeaf 66
#define CID_pf_fasta_CONode 67
#define CID_pf_fasta_PS 68
#define CID_pf_num_FS 69
#define CID_pf_num_W3 70
#define CID_pf_core_HT 71
#define CID_pf_core_RTNil 72
#define CID_pf_core_RTLeaf 73
#define CID_pf_core_RTNode 74
#define CID_pf_core_BNil 75
#define CID_pf_core_BCon 76
#define CID_pf_core_SW 77
#define CID_pf_core_CS 78
#define CID_pf_fasta_CR 79
#define CID_pf_core_CO 80
#define CID_pf_core_GONil 81
#define CID_pf_core_GOLeaf 82
#define CID_pf_core_GONode 83
#define CID_pf_core_GTNil 84
#define CID_pf_core_GTLeaf 85
#define CID_pf_core_GTNode 86
#define CID_pf_core_GNil 87
#define CID_pf_core_GCon 88
#define CID_pf_core_BLNil 89
#define CID_pf_core_BLCon 90
#define CID_pf_core_PF 91
#define CID_pf_core_Blk 92
#define CID_pf_core_XS 93
#define CID_pf_fasta_SP 94
#define CID_pf_core_GOut 95
#define CID_pf_sel_SE 96
#define CID_pf_core_CX 97
#define CID_pf_core_SS 98
#define CID_pf_core_AD 99
#define CID_pf_core_WW 100
#define CID_pf_core_FO 101
#define CID_pf_core_EF 102
#define CID_pf_core_HX 103
#define CID_pf_sel_RA 104
#define CID_pf_core_AP 105
#define CID_pf_core_CC 106
#define CID_pf_core_RC 107
#define CID_pf_core_RS 108
#define CID_pf_core_SC 109
#define CID_pf_core_GE 110
#define CID_pf_core_RS2 111
#define CID_pf_core_SB 112
#define CID_pf_core_FR 113
#define CID_pf_core_SN 114
#define CID_pf_sel_RO 115
#define CID_pf_core_HP 116
#define CID_pf_sel_RW 117
#define CID_pf_core_IS 118
#define CID_pf_sel_EO 119
#define CID_pf_core_R4A 120
#define CID_pf_core_RH 121
#define CID_pf_sel_TS 122
#define CID_pf_num_Ani 123
#define CID_pf_sel_SH 124
#define CID_pf_core_EM 125
#define CID_IO_args 126
#define CID_IO_print_err 127
#define CID_IO_now 128
#define CID_IO_get_env 129
#define CID_File_open 130
#define CID_File_close 131
#define CID_File_read_bytes 132
#define CID_File_write_bytes 133
#define FID_pf_num_exp2 0
#define FID_pf_num_exp2_k1 1
#define FID_pf_num_sci_e 2
#define FID_pf_num_sci_e_k1 3
#define FID_pf_num_sci_e_k3 4
#define FID_pf_fasta_take 5
#define FID_pf_fasta_take_k1 6
#define FID_pf_fasta_app 7
#define FID_pf_fasta_app_k1 8
#define FID_pf_core_zipcons 9
#define FID_pf_core_zipcons_k1 10
#define FID_pf_core_par_apply 11
#define FID_pf_core_par_apply_k1 12
#define FID_pf_core_par_apply_k2 13
#define FID_pf_core_par_apply_j0 14
#define FID_bytes_rows 15
#define FID_bytes_rows_k1 16
#define FID_pf_core_gq_new 17
#define FID_pf_core_gq_new_k1 18
#define FID_pf_core_bt_flat 19
#define FID_pf_core_bt_flat_k1 20
#define FID_pf_core_transpose 21
#define FID_pf_core_transpose_k1 22
#define FID_pf_core_gq_tree 23
#define FID_pf_core_gq_tree_k1 24
#define FID_pf_core_gq_tree_c3 25
#define FID_pf_core_gq_tree_k5 26
#define FID_pf_core_gq_tree_c6 27
#define FID_pf_core_gq_tree_k7 28
#define FID_pf_core_par_groups 29
#define FID_pf_core_par_groups_k1 30
#define FID_pf_core_par_groups_k2 31
#define FID_pf_core_par_groups_j0 32
#define FID_pf_core_collect 33
#define FID_pf_core_collect_k1 34
#define FID_pf_fasta_chunk_task 35
#define FID_pf_fasta_chunk_task_k1 36
#define FID_rt_list 37
#define FID_rt_list_k1 38
#define FID_pf_core_par_final 39
#define FID_pf_core_par_final_c0 40
#define FID_pf_core_par_final_k2 41
#define FID_pf_core_par_final_k3 42
#define FID_pf_core_par_final_j1 43
#define FID_pf_core_bs_passed 44
#define FID_pf_core_bs_passed_k1 45
#define FID_pf_core_bs_passed_k3 46
#define FID_pf_core_bs_passed_k5 47
#define FID_pf_core_bs_passed_k7 48
#define FID_pf_core_bs_passed_c9 49
#define FID_pf_core_bs_passed_k11 50
#define FID_pf_core_bs_passed_k13 51
#define FID_pf_core_bs_passed_k15 52
#define FID_pf_core_bs_passed_k17 53
#define FID_pf_core_bs_passed_k19 54
#define FID_pf_core_bs_passed_c20 55
#define FID_pf_core_bs_passed_k22 56
#define FID_pf_core_bs_passed_k23 57
#define FID_U32_show_go 58
#define FID_pf_fasta_ap 59
#define FID_pf_fasta_par_chunks 60
#define FID_pf_fasta_par_chunks_k1 61
#define FID_pf_fasta_par_chunks_k3 62
#define FID_pf_fasta_par_chunks_k4 63
#define FID_pf_fasta_par_chunks_j2 64
#define FID_pf_fasta_co_fold 65
#define FID_pf_fasta_co_fold_k1 66
#define FID_pf_fasta_co_fold_k3 67
#define FID_pf_fasta_co_fold_k5 68
#define FID_pf_core_apply 69
#define FID_write_rows 70
#define FID_write_rows_c0 71
#define FID_write_rows_c1 72
#define FID_write_rows_k3 73
#define FID_write_rows_k5 74
#define FID_write_rows_c6 75
#define FID_write_rows_c7 76
#define FID_pf_core_br_fin 77
#define FID_pf_core_br_fin_k1 78
#define FID_pf_core_dt_build 79
#define FID_pf_core_dt_build_k1 80
#define FID_pf_core_dt_build_k3 81
#define FID_pass_io 82
#define FID_pass_io_c0 83
#define FID_pass_io_c1 84
#define FID_pass_io_c2 85
#define FID_pass_io_k4 86
#define FID_pass_io_c5 87
#define FID_pass_io_c6 88
#define FID_pass_io_k8 89
#define FID_pass_io_c9 90
#define FID_pass_io_c10 91
#define FID_pass_io_k12 92
#define FID_pass_io_k14 93
#define FID_pass_io_k16 94
#define FID_pass_io_k18 95
#define FID_pass_io_k20 96
#define FID_pass_io_k22 97
#define FID_pass_io_k24 98
#define FID_pass_io_k26 99
#define FID_pass_io_c27 100
#define FID_pass_io_c28 101
#define FID_pf_fasta_ct_tree 102
#define FID_pf_fasta_ct_tree_k1 103
#define FID_pf_fasta_ct_tree_c3 104
#define FID_pf_fasta_ct_tree_k5 105
#define FID_pf_fasta_ct_tree_c6 106
#define FID_pf_fasta_ct_tree_k7 107
#define FID_pf_core_build_st 108
#define FID_pf_core_build_st_c1 109
#define FID_pf_core_build_st_k2 110
#define FID_pf_core_build_st_k4 111
#define FID_pf_core_build_st_c6 112
#define FID_pf_core_build_st_k8 113
#define FID_pf_core_build_st_c9 114
#define FID_pf_core_build_st_k10 115
#define FID_pf_core_par_pass 116
#define FID_pf_core_par_pass_k1 117
#define FID_pf_core_par_pass_k2 118
#define FID_pf_core_par_pass_j0 119
#define FID_batch_loop 120
#define FID_batch_loop_c0 121
#define FID_batch_loop_k2 122
#define FID_batch_loop_k4 123
#define FID_batch_loop_c5 124
#define FID_batch_loop_c6 125
#define FID_batch_loop_c7 126
#define FID_batch_loop_c8 127
#define FID_batch_loop_k10 128
#define FID_batch_loop_c11 129
#define FID_batch_loop_c12 130
#define FID_batch_loop_k14 131
#define FID_batch_loop_k16 132
#define FID_batch_loop_c17 133
#define FID_batch_loop_c18 134
#define FID_batch_loop_c19 135
#define FID_batch_loop_c20 136
#define FID_batch_loop_k22 137
#define FID_batch_loop_k24 138
#define FID_batch_loop_k26 139
#define FID_batch_loop_k28 140
#define FID_batch_loop_c29 141
#define FID_batch_loop_c30 142
#define FID_batch_loop_k32 143
#define FID_names_line 144
#define FID_pf_num_dec_g 145
#define FID_pf_num_dec_g_k1 146
#define FID_pf_num_dec_g_k3 147
#define FID_pf_num_dec_g_k5 148
#define FID_pf_num_dec_g_k7 149
#define FID_pf_num_dec_g_k9 150
#define FID_U32_show 151
#define FID_bytes_app 152
#define FID_bytes_app_k1 153
#define FID_pf_fasta_fa_batch 154
#define FID_pf_fasta_fa_batch_k1 155
#define FID_pf_fasta_fa_batch_k3 156
#define FID_tree_of 157
#define FID_tree_of_k1 158
#define FID_pf_core_count_pass 159
#define FID_pf_core_count_pass_k1 160
#define FID_Nat_show_fin 161
#define FID_pf_fasta_rb_loop 162
#define FID_pf_fasta_rb_loop_c0 163
#define FID_pf_fasta_rb_loop_c1 164
#define FID_pf_fasta_rb_loop_c2 165
#define FID_pf_fasta_rb_loop_c3 166
#define FID_pf_fasta_rb_loop_c4 167
#define FID_pf_fasta_rb_loop_c5 168
#define FID_pf_fasta_rb_loop_c6 169
#define FID_pf_fasta_rb_loop_k8 170
#define FID_U32_read_go 171
#define FID_IO_pure 172
#define FID_pf_fasta_fa_loop 173
#define FID_pf_fasta_fa_loop_c0 174
#define FID_pf_fasta_fa_loop_c1 175
#define FID_pf_fasta_fa_loop_c2 176
#define FID_pf_fasta_fa_loop_k4 177
#define FID_pf_fasta_fa_loop_c5 178
#define FID_pf_fasta_fa_loop_c6 179
#define FID_pf_fasta_fa_loop_c7 180
#define FID_pf_fasta_fa_loop_c8 181
#define FID_pf_fasta_fa_loop_c9 182
#define FID_pf_fasta_fa_loop_c10 183
#define FID_pf_fasta_fa_loop_k12 184
#define FID_pf_fasta_fa_loop_c13 185
#define FID_pf_fasta_fa_loop_k15 186
#define FID_pf_fasta_fa_loop_k17 187
#define FID_U32_read 188
#define FID_ms_since 189
#define FID_String_append 190
#define FID_String_append_k1 191
#define FID_pf_fasta_read_fasta 192
#define FID_pf_fasta_read_fasta_c0 193
#define FID_pf_fasta_read_fasta_c1 194
#define FID_pf_fasta_read_fasta_k3 195
#define FID_pf_fasta_read_fasta_c4 196
#define FID_pf_fasta_read_fasta_c5 197
#define FID_pf_fasta_read_fasta_c6 198
#define FID_u32_or 199
#define FID_u32_or_k1 200
#define FID_is_flag 201
#define FID_is_flag_k1 202
#define FID_is_flag_k3 203
#define FID_String_eq 204
#define FID_set_opt 205
#define FID_set_opt_k1 206
#define FID_set_opt_k3 207
#define FID_set_opt_k5 208
#define FID_set_opt_k7 209
#define FID_set_opt_k9 210
#define FID_set_opt_k11 211
#define FID_set_opt_k13 212
#define FID_set_opt_k15 213
#define FID_parse_args 214
#define FID_parse_args_k1 215
#define FID_IO_bind 216
#define FID_IO_bind_c0 217
#define FID_IO_bind_k2 218
#define FID_main 219
#define FID_main_c0 220
#define FID_main_c1 221
#define FID_main_k3 222
#define FID_main_k5 223
#define FID_main_k7 224
#define FID_main_c8 225
#define FID_main_c9 226
#define FID_main_k11 227
#define FID_main_c12 228
#define FID_main_c13 229
#define FID_main_c14 230
#define FID_main_c15 231
#define FID_main_c16 232
#define FID_main_c17 233
#define FID_main_k19 234
#define FID_main_k21 235
#define FID_main_c22 236
#define FID_main_c23 237
#define FID_main_k25 238
#define FID_main_k27 239
#define FID_main_k29 240
#define FID_main_k31 241
#define FID_main_k33 242
#define FID_main_k35 243
#define FID_main_k37 244
#define FID_main_k39 245
#define FID_main_k41 246
#define FID_main_k43 247
#define FID_main_k45 248
#define FID_main_k47 249
#define FID_main_k49 250
#define FID_main_c50 251
#define FID_main_c51 252
#define FID_main_k53 253
#define FID_main_c54 254
#define FID_main_c55 255
#define FID_main_c56 256
#define FID_main_c57 257
#define FID_main_k59 258
#define FID_main_c60 259
#define FID_main_c61 260
#define FID_main_k63 261
#define FID_main_c64 262
#define FID_main_c65 263
#define FID_IO_args 264
#define FID_IO_print_err 265
#define FID_IO_now 266
#define FID_IO_get_env 267
#define FID_File_open 268
#define FID_File_close 269
#define FID_File_read_bytes 270
#define FID_File_write_bytes 271
#define FID_spin_put_c0 272
#define FID_spin_put_c1 273
#define FID_spin_log_if_c0 274
#define FID_spin_wrote_c0 275
#define FID_spin_wrote_c1 276
#define FID_spin_IO_try_c0 277
#define FID_spin_IO_try_c1 278
#define FID_spin_IO_pass_c0 279
#define FID_spin_IO_pass_c1 280
#define FID_IO_emit 281
#define FID_Clo_apply 282
#define FID_EXIT 283
#define FID_ENTER 284
CONSTV Fid FID_T[] = { { 1, 0, 0, 1 }, { 2, 1, 0, 1 }, { 2, 0, 0, 1 }, { 2, 1, 0, 1 }, { 1, 1, 0, 1 }, { 2, 0, 0, 1 }, { 2, 1, 0, 1 }, { 2, 0, 0, 1 }, { 2, 1, 0, 1 }, { 2, 0, 0, 1 }, { 6, 1, 0, 1 }, { 2, 0, 0, 0 }, { 3, 1, 0, 0 }, { 2, 1, 0, 1 }, { 2, 0, 0, 1 }, { 2, 0, 0, 1 }, { 2, 1, 0, 1 }, { 1, 0, 0, 1 }, { 1, 1, 0, 1 }, { 2, 0, 0, 1 }, { 2, 1, 0, 1 }, { 2, 0, 0, 1 }, { 2, 1, 0, 1 }, { 2, 0, 0, 0 }, { 3, 2, 0, 0 }, { 2, 0, 0, 0 }, { 3, 2, 0, 0 }, { 2, 0, 0, 1 }, { 1, 1, 0, 1 }, { 9, 0, 0, 0 }, { 10, 1, 0, 0 }, { 2, 1, 0, 1 }, { 2, 0, 0, 1 }, { 4, 0, 0, 1 }, { 4, 2, 0, 1 }, { 2, 0, 0, 1 }, { 6, 1, 0, 1 }, { 2, 0, 0, 1 }, { 2, 1, 0, 1 }, { 9, 0, 0, 0 }, { 10, 0, 0, 0 }, { 10, 1, 0, 0 }, { 2, 1, 0, 1 }, { 2, 0, 0, 1 }, { 14, 0, 0, 0 }, { 14, 1, 0, 0 }, { 15, 1, 0, 0 }, { 14, 1, 0, 0 }, { 15, 2, 0, 0 }, { 14, 0, 0, 0 }, { 14, 1, 0, 0 }, { 15, 2, 0, 0 }, { 9, 1, 0, 0 }, { 8, 1, 0, 0 }, { 8, 2, 0, 0 }, { 7, 0, 0, 0 }, { 6, 1, 0, 1 }, { 1, 1, 0, 1 }, { 3, 0, 0, 1 }, { 2, 0, 0, 0 }, { 2, 0, 0, 0 }, { 6, 6, 0, 1 }, { 3, 1, 0, 0 }, { 2, 1, 0, 1 }, { 2, 0, 0, 1 }, { 4, 0, 0, 1 }, { 7, 1, 0, 1 }, { 2, 1, 0, 1 }, { 4, 2, 0, 1 }, { 2, 0, 0, 0 }, { 3, 0, 0, 0 }, { 3, 0, 0, 0 }, { 2, 0, 0, 0 }, { 5, 1, 0, 0 }, { 4, 1, 0, 0 }, { 5, 0, 0, 0 }, { 3, 0, 0, 0 }, { 14, 0, 0, 0 }, { 2, 1, 0, 1 }, { 7, 0, 0, 1 }, { 9, 1, 0, 1 }, { 2, 1, 0, 1 }, { 28, 0, 0, 0 }, { 5, 0, 0, 0 }, { 29, 0, 0, 0 }, { 29, 0, 0, 0 }, { 30, 2, 0, 0 }, { 31, 0, 0, 0 }, { 31, 0, 0, 0 }, { 31, 4, 0, 0 }, { 32, 0, 0, 0 }, { 32, 0, 0, 0 }, { 32, 1, 0, 0 }, { 32, 1, 0, 0 }, { 31, 1, 0, 0 }, { 31, 1, 0, 0 }, { 30, 1, 0, 0 }, { 30, 1, 0, 0 }, { 29, 1, 0, 0 }, { 29, 1, 0, 0 }, { 30, 0, 0, 0 }, { 29, 0, 0, 0 }, { 2, 0, 0, 0 }, { 3, 2, 0, 0 }, { 2, 0, 0, 0 }, { 3, 2, 0, 0 }, { 2, 0, 0, 1 }, { 1, 1, 0, 1 }, { 4, 0, 0, 0 }, { 3, 0, 0, 1 }, { 1, 1, 0, 1 }, { 6, 2, 0, 0 }, { 5, 0, 0, 0 }, { 3, 2, 0, 0 }, { 2, 0, 0, 1 }, { 1, 1, 0, 1 }, { 17, 0, 0, 0 }, { 19, 2, 0, 0 }, { 4, 2, 0, 1 }, { 4, 0, 0, 1 }, { 31, 0, 0, 0 }, { 4, 0, 0, 0 }, { 37, 1, 0, 0 }, { 31, 1, 0, 0 }, { 32, 0, 0, 0 }, { 31, 0, 0, 0 }, { 35, 0, 0, 0 }, { 35, 0, 0, 0 }, { 33, 2, 0, 0 }, { 34, 0, 0, 0 }, { 34, 0, 0, 0 }, { 33, 1, 0, 0 }, { 33, 1, 0, 0 }, { 34, 0, 0, 0 }, { 33, 0, 0, 0 }, { 28, 0, 0, 0 }, { 29, 0, 0, 0 }, { 5, 1, 0, 0 }, { 5, 1, 0, 0 }, { 6, 1, 0, 0 }, { 4, 1, 0, 0 }, { 5, 0, 0, 0 }, { 4, 0, 0, 0 }, { 4, 1, 0, 0 }, { 2, 0, 0, 1 }, { 5, 0, 0, 1 }, { 2, 1, 0, 1 }, { 4, 1, 0, 1 }, { 2, 1, 0, 1 }, { 2, 1, 0, 1 }, { 2, 1, 0, 1 }, { 1, 0, 0, 1 }, { 2, 0, 0, 1 }, { 2, 1, 0, 1 }, { 4, 0, 0, 0 }, { 5, 2, 0, 0 }, { 4, 1, 0, 1 }, { 2, 0, 0, 0 }, { 2, 2, 0, 1 }, { 18, 0, 0, 0 }, { 2, 2, 0, 1 }, { 4, 0, 0, 1 }, { 3, 0, 0, 0 }, { 3, 0, 0, 0 }, { 4, 0, 0, 0 }, { 3, 0, 0, 0 }, { 2, 0, 0, 0 }, { 3, 0, 0, 0 }, { 3, 0, 0, 0 }, { 3, 0, 0, 0 }, { 4, 1, 0, 0 }, { 2, 0, 0, 1 }, { 2, 0, 0, 0 }, { 5, 0, 0, 0 }, { 4, 0, 0, 0 }, { 3, 0, 0, 0 }, { 3, 0, 0, 0 }, { 5, 1, 0, 0 }, { 6, 0, 0, 0 }, { 5, 0, 0, 0 }, { 3, 0, 0, 0 }, { 4, 0, 0, 0 }, { 6, 0, 0, 0 }, { 5, 0, 0, 0 }, { 2, 2, 0, 0 }, { 3, 0, 0, 0 }, { 5, 1, 0, 0 }, { 3, 2, 0, 0 }, { 1, 0, 0, 1 }, { 2, 0, 0, 1 }, { 2, 0, 0, 1 }, { 2, 1, 0, 1 }, { 2, 0, 0, 0 }, { 3, 0, 0, 0 }, { 2, 0, 0, 0 }, { 2, 1, 0, 0 }, { 3, 0, 0, 0 }, { 2, 0, 0, 0 }, { 4, 0, 0, 0 }, { 2, 0, 0, 1 }, { 3, 2, 0, 1 }, { 3, 0, 0, 1 }, { 3, 1, 0, 1 }, { 2, 1, 0, 1 }, { 2, 0, 0, 1 }, { 10, 0, 0, 1 }, { 11, 1, 0, 1 }, { 12, 1, 0, 1 }, { 13, 1, 0, 1 }, { 14, 1, 0, 1 }, { 15, 1, 0, 1 }, { 16, 1, 0, 1 }, { 17, 1, 0, 1 }, { 18, 1, 0, 1 }, { 9, 0, 0, 1 }, { 9, 8, 0, 1 }, { 3, 0, 0, 0 }, { 3, 0, 0, 0 }, { 2, 1, 0, 0 }, { 0, 0, 0, 0 }, { 1, 0, 0, 0 }, { 1, 0, 0, 0 }, { 8, 8, 0, 0 }, { 9, 1, 0, 0 }, { 9, 1, 0, 0 }, { 10, 0, 0, 0 }, { 10, 0, 0, 0 }, { 11, 1, 0, 0 }, { 12, 0, 0, 0 }, { 11, 0, 0, 0 }, { 14, 0, 0, 0 }, { 14, 0, 0, 0 }, { 15, 0, 0, 0 }, { 15, 0, 0, 0 }, { 16, 1, 0, 0 }, { 16, 1, 0, 0 }, { 17, 0, 0, 0 }, { 13, 0, 0, 0 }, { 27, 1, 0, 0 }, { 27, 1, 0, 0 }, { 30, 1, 0, 0 }, { 30, 1, 0, 0 }, { 30, 1, 0, 0 }, { 30, 1, 0, 0 }, { 30, 1, 0, 0 }, { 30, 1, 0, 0 }, { 30, 1, 0, 0 }, { 29, 1, 0, 0 }, { 29, 1, 0, 0 }, { 30, 1, 0, 0 }, { 29, 1, 0, 0 }, { 30, 0, 0, 0 }, { 29, 0, 0, 0 }, { 29, 1, 0, 0 }, { 30, 0, 0, 0 }, { 28, 0, 0, 0 }, { 29, 0, 0, 0 }, { 29, 0, 0, 0 }, { 25, 1, 0, 0 }, { 26, 0, 0, 0 }, { 25, 0, 0, 0 }, { 1, 1, 0, 0 }, { 2, 0, 0, 0 }, { 1, 0, 0, 1 }, { 1, 0, 0, 1 }, { 2, 0, 0, 1 }, { 1, 0, 0, 1 }, { 2, 0, 0, 1 }, { 3, 0, 0, 1 }, { 2, 0, 0, 1 }, { 3, 0, 0, 1 }, { 3, 0, 0, 1 }, { 3, 0, 0, 0 }, { 1, 0, 0, 1 }, { 1, 0, 0, 0 }, { 1, 0, 0, 1 }, { 2, 0, 0, 0 }, { 2, 0, 0, 0 }, { 1, 0, 0, 1 }, { 2, 0, 0, 0 }, { 3, 0, 0, 1 }, { 1, 0, 0, 1 }, { 2, 0, 0, 0 } };
CONSTV Cid CID_T[] = { { 2, 0, 0 }, { 0, 1, 0 }, { 2, 1, 0 }, { 2, 1, 0 }, { 1, 0, 0 }, { 2, 0, 0 }, { 1, 0, 0 }, { 1, 0, 0 }, { 1, 0, 0 }, { 1, 0, 0 }, { 1, 0, 0 }, { 0, 0, 0 }, { 1, 0, 0 }, { 0, 1, 0 }, { 0, 1, 0 }, { 0, 0, 0 }, { 1, 1, 0 }, { 0, 1, 0 }, { 2, 1, 0 }, { 8, 0, 0 }, { 3, 0, 0 }, { 0, 0, 0 }, { 4, 0, 0 }, { 2, 0, 0 }, { 2, 0, 0 }, { 3, 0, 0 }, { 0, 0, 0 }, { 4, 0, 0 }, { 3, 0, 0 }, { 3, 0, 0 }, { 13, 0, 0 }, { 4, 0, 0 }, { 3, 0, 0 }, { 5, 0, 0 }, { 24, 0, 0 }, { 0, 0, 0 }, { 4, 0, 0 }, { 2, 0, 0 }, { 4, 0, 0 }, { 0, 0, 0 }, { 3, 0, 0 }, { 2, 0, 0 }, { 3, 0, 0 }, { 7, 0, 0 }, { 6, 0, 0 }, { 0, 0, 0 }, { 3, 0, 0 }, { 3, 0, 0 }, { 2, 0, 0 }, { 0, 0, 0 }, { 1, 0, 0 }, { 2, 0, 0 }, { 13, 0, 0 }, { 5, 0, 0 }, { 3, 0, 0 }, { 2, 0, 0 }, { 5, 0, 0 }, { 4, 0, 0 }, { 0, 0, 0 }, { 5, 0, 0 }, { 2, 0, 0 }, { 2, 0, 0 }, { 0, 0, 0 }, { 1, 0, 0 }, { 2, 0, 0 }, { 0, 0, 0 }, { 6, 0, 0 }, { 2, 0, 0 }, { 12, 0, 0 }, { 7, 0, 0 }, { 3, 0, 0 }, { 3, 0, 0 }, { 0, 0, 0 }, { 1, 0, 0 }, { 2, 0, 0 }, { 0, 0, 0 }, { 4, 0, 0 }, { 5, 0, 0 }, { 3, 0, 0 }, { 6, 0, 0 }, { 2, 0, 0 }, { 0, 0, 0 }, { 2, 0, 0 }, { 2, 0, 0 }, { 0, 0, 0 }, { 2, 0, 0 }, { 2, 0, 0 }, { 0, 0, 0 }, { 3, 0, 0 }, { 0, 0, 0 }, { 2, 0, 0 }, { 3, 0, 0 }, { 3, 0, 0 }, { 3, 0, 0 }, { 3, 0, 0 }, { 2, 0, 0 }, { 2, 0, 0 }, { 4, 0, 0 }, { 5, 0, 0 }, { 3, 0, 0 }, { 2, 0, 0 }, { 5, 0, 0 }, { 2, 0, 0 }, { 4, 0, 0 }, { 6, 0, 0 }, { 5, 0, 0 }, { 3, 0, 0 }, { 3, 0, 0 }, { 8, 0, 0 }, { 4, 0, 0 }, { 5, 0, 0 }, { 4, 0, 0 }, { 4, 0, 0 }, { 5, 0, 0 }, { 12, 0, 0 }, { 3, 0, 0 }, { 7, 0, 0 }, { 4, 0, 0 }, { 3, 0, 0 }, { 3, 0, 0 }, { 5, 0, 0 }, { 4, 0, 0 }, { 2, 0, 0 }, { 4, 0, 0 }, { 3, 0, 0 }, { 3, 0, 0 }, { 1, 0, 0 }, { 2, 0, 0 }, { 1, 0, 0 }, { 2, 0, 0 }, { 3, 0, 0 }, { 2, 0, 0 }, { 3, 0, 0 }, { 3, 0, 0 } };
#define STAT_LEN 652
#define WL_RESW 8
#define BANGS 0
#define WL_BANK Term r0, r1, r2, r3, r4, r5, rp, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15, r16, r17, r18, r19, r20, r21, r22, r23, r24, r25, r26, r27, r28, r29, r30, r31, r32, r33, r34;
#define WL_LOAD(A, N) do { if ((N) <= 0) break; r0 = e.mem[(A) + 0]; if ((N) <= 1) break; r1 = e.mem[(A) + 1]; if ((N) <= 2) break; r2 = e.mem[(A) + 2]; if ((N) <= 3) break; r3 = e.mem[(A) + 3]; if ((N) <= 4) break; r4 = e.mem[(A) + 4]; if ((N) <= 5) break; r5 = e.mem[(A) + 5]; if ((N) <= 6) break; r6 = e.mem[(A) + 6]; if ((N) <= 7) break; r7 = e.mem[(A) + 7]; if ((N) <= 8) break; r8 = e.mem[(A) + 8]; if ((N) <= 9) break; r9 = e.mem[(A) + 9]; if ((N) <= 10) break; r10 = e.mem[(A) + 10]; if ((N) <= 11) break; r11 = e.mem[(A) + 11]; if ((N) <= 12) break; r12 = e.mem[(A) + 12]; if ((N) <= 13) break; r13 = e.mem[(A) + 13]; if ((N) <= 14) break; r14 = e.mem[(A) + 14]; if ((N) <= 15) break; r15 = e.mem[(A) + 15]; if ((N) <= 16) break; r16 = e.mem[(A) + 16]; if ((N) <= 17) break; r17 = e.mem[(A) + 17]; if ((N) <= 18) break; r18 = e.mem[(A) + 18]; if ((N) <= 19) break; r19 = e.mem[(A) + 19]; if ((N) <= 20) break; r20 = e.mem[(A) + 20]; if ((N) <= 21) break; r21 = e.mem[(A) + 21]; if ((N) <= 22) break; r22 = e.mem[(A) + 22]; if ((N) <= 23) break; r23 = e.mem[(A) + 23]; if ((N) <= 24) break; r24 = e.mem[(A) + 24]; if ((N) <= 25) break; r25 = e.mem[(A) + 25]; if ((N) <= 26) break; r26 = e.mem[(A) + 26]; if ((N) <= 27) break; r27 = e.mem[(A) + 27]; if ((N) <= 28) break; r28 = e.mem[(A) + 28]; if ((N) <= 29) break; r29 = e.mem[(A) + 29]; if ((N) <= 30) break; r30 = e.mem[(A) + 30]; if ((N) <= 31) break; r31 = e.mem[(A) + 31]; if ((N) <= 32) break; r32 = e.mem[(A) + 32]; if ((N) <= 33) break; r33 = e.mem[(A) + 33]; if ((N) <= 34) break; r34 = e.mem[(A) + 34]; } while (0);
#define WL_LAST(X) switch (war) { case 0: r0 = (X); break; case 1: r1 = (X); break; case 2: r2 = (X); break; case 3: r3 = (X); break; case 4: r4 = (X); break; case 5: r5 = (X); break; case 6: r6 = (X); break; case 7: r7 = (X); break; case 8: r8 = (X); break; case 9: r9 = (X); break; case 10: r10 = (X); break; case 11: r11 = (X); break; case 12: r12 = (X); break; case 13: r13 = (X); break; case 14: r14 = (X); break; case 15: r15 = (X); break; case 16: r16 = (X); break; case 17: r17 = (X); break; case 18: r18 = (X); break; case 19: r19 = (X); break; case 20: r20 = (X); break; case 21: r21 = (X); break; case 22: r22 = (X); break; case 23: r23 = (X); break; case 24: r24 = (X); break; case 25: r25 = (X); break; case 26: r26 = (X); break; case 27: r27 = (X); break; case 28: r28 = (X); break; case 29: r29 = (X); break; case 30: r30 = (X); break; case 31: r31 = (X); break; case 32: r32 = (X); break; case 33: r33 = (X); break; case 34: r34 = (X); break; }
#define WL_SAVE(V) (V)[0] = r0; (V)[1] = r1; (V)[2] = r2; (V)[3] = r3; (V)[4] = r4; (V)[5] = r5; (V)[6] = r6; (V)[7] = r7;
#define WL_TAKE(V) r0 = (V)[0]; r1 = (V)[1]; r2 = (V)[2]; r3 = (V)[3]; r4 = (V)[4]; r5 = (V)[5]; r6 = (V)[6]; r7 = (V)[7];
#define WL_SIG Env e, DEV Term* sp, u32 seq, u32 rn, Term r0, Term r1, Term r2, Term r3, Term r4, Term r5, Term rp, Term r6, Term r7, Term r8, Term r9, Term r10, Term r11, Term r12, Term r13, Term r14, Term r15, Term r16, Term r17, Term r18, Term r19, Term r20, Term r21, Term r22, Term r23, Term r24, Term r25, Term r26, Term r27, Term r28, Term r29, Term r30, Term r31, Term r32, Term r33, Term r34
#define WL_ALL e, sp, seq, rn, r0, r1, r2, r3, r4, r5, rp, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15, r16, r17, r18, r19, r20, r21, r22, r23, r24, r25, r26, r27, r28, r29, r30, r31, r32, r33, r34
#define WL_TABLE WL_X(FID_pf_num_exp2) WL_X(FID_pf_num_exp2_k1) WL_X(FID_pf_num_sci_e) WL_X(FID_pf_num_sci_e_k1) WL_X(FID_pf_num_sci_e_k3) WL_X(FID_pf_fasta_take) WL_X(FID_pf_fasta_take_k1) WL_X(FID_pf_fasta_app) WL_X(FID_pf_fasta_app_k1) WL_X(FID_pf_core_zipcons) WL_X(FID_pf_core_zipcons_k1) WL_X(FID_pf_core_par_apply) WL_X(FID_pf_core_par_apply_k1) WL_X(FID_pf_core_par_apply_k2) WL_X(FID_pf_core_par_apply_j0) WL_X(FID_bytes_rows) WL_X(FID_bytes_rows_k1) WL_X(FID_pf_core_gq_new) WL_X(FID_pf_core_gq_new_k1) WL_X(FID_pf_core_bt_flat) WL_X(FID_pf_core_bt_flat_k1) WL_X(FID_pf_core_transpose) WL_X(FID_pf_core_transpose_k1) WL_X(FID_pf_core_gq_tree) WL_X(FID_pf_core_gq_tree_k1) WL_X(FID_pf_core_gq_tree_c3) WL_X(FID_pf_core_gq_tree_k5) WL_X(FID_pf_core_gq_tree_c6) WL_X(FID_pf_core_gq_tree_k7) WL_X(FID_pf_core_par_groups) WL_X(FID_pf_core_par_groups_k1) WL_X(FID_pf_core_par_groups_k2) WL_X(FID_pf_core_par_groups_j0) WL_X(FID_pf_core_collect) WL_X(FID_pf_core_collect_k1) WL_X(FID_pf_fasta_chunk_task) WL_X(FID_pf_fasta_chunk_task_k1) WL_X(FID_rt_list) WL_X(FID_rt_list_k1) WL_X(FID_pf_core_par_final) WL_X(FID_pf_core_par_final_c0) WL_X(FID_pf_core_par_final_k2) WL_X(FID_pf_core_par_final_k3) WL_X(FID_pf_core_par_final_j1) WL_X(FID_pf_core_bs_passed) WL_X(FID_pf_core_bs_passed_k1) WL_X(FID_pf_core_bs_passed_k3) WL_X(FID_pf_core_bs_passed_k5) WL_X(FID_pf_core_bs_passed_k7) WL_X(FID_pf_core_bs_passed_c9) WL_X(FID_pf_core_bs_passed_k11) WL_X(FID_pf_core_bs_passed_k13) WL_X(FID_pf_core_bs_passed_k15) WL_X(FID_pf_core_bs_passed_k17) WL_X(FID_pf_core_bs_passed_k19) WL_X(FID_pf_core_bs_passed_c20) WL_X(FID_pf_core_bs_passed_k22) WL_X(FID_pf_core_bs_passed_k23) WL_X(FID_U32_show_go) WL_X(FID_pf_fasta_ap) WL_X(FID_pf_fasta_par_chunks) WL_X(FID_pf_fasta_par_chunks_k1) WL_X(FID_pf_fasta_par_chunks_k3) WL_X(FID_pf_fasta_par_chunks_k4) WL_X(FID_pf_fasta_par_chunks_j2) WL_X(FID_pf_fasta_co_fold) WL_X(FID_pf_fasta_co_fold_k1) WL_X(FID_pf_fasta_co_fold_k3) WL_X(FID_pf_fasta_co_fold_k5) WL_X(FID_pf_core_apply) WL_X(FID_write_rows) WL_X(FID_write_rows_c0) WL_X(FID_write_rows_c1) WL_X(FID_write_rows_k3) WL_X(FID_write_rows_k5) WL_X(FID_write_rows_c6) WL_X(FID_write_rows_c7) WL_X(FID_pf_core_br_fin) WL_X(FID_pf_core_br_fin_k1) WL_X(FID_pf_core_dt_build) WL_X(FID_pf_core_dt_build_k1) WL_X(FID_pf_core_dt_build_k3) WL_X(FID_pass_io) WL_X(FID_pass_io_c0) WL_X(FID_pass_io_c1) WL_X(FID_pass_io_c2) WL_X(FID_pass_io_k4) WL_X(FID_pass_io_c5) WL_X(FID_pass_io_c6) WL_X(FID_pass_io_k8) WL_X(FID_pass_io_c9) WL_X(FID_pass_io_c10) WL_X(FID_pass_io_k12) WL_X(FID_pass_io_k14) WL_X(FID_pass_io_k16) WL_X(FID_pass_io_k18) WL_X(FID_pass_io_k20) WL_X(FID_pass_io_k22) WL_X(FID_pass_io_k24) WL_X(FID_pass_io_k26) WL_X(FID_pass_io_c27) WL_X(FID_pass_io_c28) WL_X(FID_pf_fasta_ct_tree) WL_X(FID_pf_fasta_ct_tree_k1) WL_X(FID_pf_fasta_ct_tree_c3) WL_X(FID_pf_fasta_ct_tree_k5) WL_X(FID_pf_fasta_ct_tree_c6) WL_X(FID_pf_fasta_ct_tree_k7) WL_X(FID_pf_core_build_st) WL_X(FID_pf_core_build_st_c1) WL_X(FID_pf_core_build_st_k2) WL_X(FID_pf_core_build_st_k4) WL_X(FID_pf_core_build_st_c6) WL_X(FID_pf_core_build_st_k8) WL_X(FID_pf_core_build_st_c9) WL_X(FID_pf_core_build_st_k10) WL_X(FID_pf_core_par_pass) WL_X(FID_pf_core_par_pass_k1) WL_X(FID_pf_core_par_pass_k2) WL_X(FID_pf_core_par_pass_j0) WL_X(FID_batch_loop) WL_X(FID_batch_loop_c0) WL_X(FID_batch_loop_k2) WL_X(FID_batch_loop_k4) WL_X(FID_batch_loop_c5) WL_X(FID_batch_loop_c6) WL_X(FID_batch_loop_c7) WL_X(FID_batch_loop_c8) WL_X(FID_batch_loop_k10) WL_X(FID_batch_loop_c11) WL_X(FID_batch_loop_c12) WL_X(FID_batch_loop_k14) WL_X(FID_batch_loop_k16) WL_X(FID_batch_loop_c17) WL_X(FID_batch_loop_c18) WL_X(FID_batch_loop_c19) WL_X(FID_batch_loop_c20) WL_X(FID_batch_loop_k22) WL_X(FID_batch_loop_k24) WL_X(FID_batch_loop_k26) WL_X(FID_batch_loop_k28) WL_X(FID_batch_loop_c29) WL_X(FID_batch_loop_c30) WL_X(FID_batch_loop_k32) WL_X(FID_names_line) WL_X(FID_pf_num_dec_g) WL_X(FID_pf_num_dec_g_k1) WL_X(FID_pf_num_dec_g_k3) WL_X(FID_pf_num_dec_g_k5) WL_X(FID_pf_num_dec_g_k7) WL_X(FID_pf_num_dec_g_k9) WL_X(FID_U32_show) WL_X(FID_bytes_app) WL_X(FID_bytes_app_k1) WL_X(FID_pf_fasta_fa_batch) WL_X(FID_pf_fasta_fa_batch_k1) WL_X(FID_pf_fasta_fa_batch_k3) WL_X(FID_tree_of) WL_X(FID_tree_of_k1) WL_X(FID_pf_core_count_pass) WL_X(FID_pf_core_count_pass_k1) WL_X(FID_Nat_show_fin) WL_X(FID_pf_fasta_rb_loop) WL_X(FID_pf_fasta_rb_loop_c0) WL_X(FID_pf_fasta_rb_loop_c1) WL_X(FID_pf_fasta_rb_loop_c2) WL_X(FID_pf_fasta_rb_loop_c3) WL_X(FID_pf_fasta_rb_loop_c4) WL_X(FID_pf_fasta_rb_loop_c5) WL_X(FID_pf_fasta_rb_loop_c6) WL_X(FID_pf_fasta_rb_loop_k8) WL_X(FID_U32_read_go) WL_X(FID_IO_pure) WL_X(FID_pf_fasta_fa_loop) WL_X(FID_pf_fasta_fa_loop_c0) WL_X(FID_pf_fasta_fa_loop_c1) WL_X(FID_pf_fasta_fa_loop_c2) WL_X(FID_pf_fasta_fa_loop_k4) WL_X(FID_pf_fasta_fa_loop_c5) WL_X(FID_pf_fasta_fa_loop_c6) WL_X(FID_pf_fasta_fa_loop_c7) WL_X(FID_pf_fasta_fa_loop_c8) WL_X(FID_pf_fasta_fa_loop_c9) WL_X(FID_pf_fasta_fa_loop_c10) WL_X(FID_pf_fasta_fa_loop_k12) WL_X(FID_pf_fasta_fa_loop_c13) WL_X(FID_pf_fasta_fa_loop_k15) WL_X(FID_pf_fasta_fa_loop_k17) WL_X(FID_U32_read) WL_X(FID_ms_since) WL_X(FID_String_append) WL_X(FID_String_append_k1) WL_X(FID_pf_fasta_read_fasta) WL_X(FID_pf_fasta_read_fasta_c0) WL_X(FID_pf_fasta_read_fasta_c1) WL_X(FID_pf_fasta_read_fasta_k3) WL_X(FID_pf_fasta_read_fasta_c4) WL_X(FID_pf_fasta_read_fasta_c5) WL_X(FID_pf_fasta_read_fasta_c6) WL_X(FID_u32_or) WL_X(FID_u32_or_k1) WL_X(FID_is_flag) WL_X(FID_is_flag_k1) WL_X(FID_is_flag_k3) WL_X(FID_String_eq) WL_X(FID_set_opt) WL_X(FID_set_opt_k1) WL_X(FID_set_opt_k3) WL_X(FID_set_opt_k5) WL_X(FID_set_opt_k7) WL_X(FID_set_opt_k9) WL_X(FID_set_opt_k11) WL_X(FID_set_opt_k13) WL_X(FID_set_opt_k15) WL_X(FID_parse_args) WL_X(FID_parse_args_k1) WL_X(FID_IO_bind) WL_X(FID_IO_bind_c0) WL_X(FID_IO_bind_k2) WL_X(FID_main) WL_X(FID_main_c0) WL_X(FID_main_c1) WL_X(FID_main_k3) WL_X(FID_main_k5) WL_X(FID_main_k7) WL_X(FID_main_c8) WL_X(FID_main_c9) WL_X(FID_main_k11) WL_X(FID_main_c12) WL_X(FID_main_c13) WL_X(FID_main_c14) WL_X(FID_main_c15) WL_X(FID_main_c16) WL_X(FID_main_c17) WL_X(FID_main_k19) WL_X(FID_main_k21) WL_X(FID_main_c22) WL_X(FID_main_c23) WL_X(FID_main_k25) WL_X(FID_main_k27) WL_X(FID_main_k29) WL_X(FID_main_k31) WL_X(FID_main_k33) WL_X(FID_main_k35) WL_X(FID_main_k37) WL_X(FID_main_k39) WL_X(FID_main_k41) WL_X(FID_main_k43) WL_X(FID_main_k45) WL_X(FID_main_k47) WL_X(FID_main_k49) WL_X(FID_main_c50) WL_X(FID_main_c51) WL_X(FID_main_k53) WL_X(FID_main_c54) WL_X(FID_main_c55) WL_X(FID_main_c56) WL_X(FID_main_c57) WL_X(FID_main_k59) WL_X(FID_main_c60) WL_X(FID_main_c61) WL_X(FID_main_k63) WL_X(FID_main_c64) WL_X(FID_main_c65) WL_X(FID_IO_args) WL_X(FID_IO_print_err) WL_X(FID_IO_now) WL_X(FID_IO_get_env) WL_X(FID_File_open) WL_X(FID_File_close) WL_X(FID_File_read_bytes) WL_X(FID_File_write_bytes) WL_X(FID_spin_put_c0) WL_X(FID_spin_put_c1) WL_X(FID_spin_log_if_c0) WL_X(FID_spin_wrote_c0) WL_X(FID_spin_wrote_c1) WL_X(FID_spin_IO_try_c0) WL_X(FID_spin_IO_try_c1) WL_X(FID_spin_IO_pass_c0) WL_X(FID_spin_IO_pass_c1) WL_X(FID_IO_emit) WL_X(FID_Clo_apply) WL_X(FID_EXIT)
#define MAIN_FID FID_main
#define BLK_SHR 0

#define TAB_AT(T, S, I) T[S < I ? S : I]

#define fid_arity(x) FID_T[x].ar
#define fid_resw(x)  FID_T[x].resw
#define fid_nofk(x)  FID_T[x].nofk
#define cid_arity(x) CID_T[x].ar

// A32
// ===

// C11's atomics on every lane; a device FENCE releases or acquires.
// Metal's loads read through a volatile local, or the M1 and M2 pipeline
// builds die. A weak CAS may fail with the cell still x: a32_cmpx loops.

#define A32_LOOP(k, x) \
  INLINE u32 a32_##k(DEV u32* p, u32 v) { \
    u32 o = a32_load(p); \
    while (!a32_cas(p, &o, x)) {} \
    return o; \
  }

#ifdef __METAL_VERSION__

INLINE DEV atomic_uint* A32(DEV u32* p) {
  return (DEV atomic_uint*)p;
}

INLINE TG atomic_uint* A32(TG u32* p) {
  return (TG atomic_uint*)p;
}

#define a32_load(p) \
  ({ volatile thread u32 _a32v = atomic_load_explicit(A32(p), RLX); _a32v; })

#else

#define a32_load(p) atomic_load_explicit(A32(p), RLX)

#ifdef BEND_RTC

__device__ u64 dev_front;
#define A32(p) (p)
#define atomic_load_explicit(p, o)     (*(volatile u32*)(p))
#define atomic_store_explicit(p, v, o) (*(volatile u32*)(p) = (v))
#define atomic_fetch_add_explicit(p, v, o) atomicAdd((u32*)(p), v)
#define atomic_fetch_sub_explicit(p, v, o) atomicSub((u32*)(p), v)
#define atomic_fetch_and_explicit(p, v, o) atomicAnd((u32*)(p), v)
#define atomic_fetch_or_explicit(p, v, o) atomicOr((u32*)(p), v)
#define atomic_fetch_xor_explicit(p, v, o) atomicXor((u32*)(p), v)
#define atomic_fetch_min_explicit(p, v, o) atomicMin((u32*)(p), v)
#define atomic_fetch_max_explicit(p, v, o) atomicMax((u32*)(p), v)
#define atomic_compare_exchange_weak_explicit(p, e, v, s, f) a32_swp(p, e, v)

INLINE bool a32_swp(DEV u32* p, u32* e, u32 v) {
  u32 x = *e;
  *e = atomicCAS((u32*)p, x, v);
  return *e == x;
}

#else

#define A32(p) ((_Atomic u32*)(p))
#define atomic_fetch_min_explicit __c11_atomic_fetch_min
#define atomic_fetch_max_explicit __c11_atomic_fetch_max

#endif

#endif

#define RLX memory_order_relaxed

#if DEVICE
#define REL RLX
#define ACQ RLX
#define ACR RLX
#define a32_acq(p) FENCE()
#define w64_load(p) (*(p))
#else
#define REL memory_order_release
#define ACQ memory_order_acquire
#define ACR memory_order_acq_rel
#define a32_acq(p) ((void)a32_load_acq(p))
#define w64_load(p) atomic_load_explicit((_Atomic u64*)(p), RLX)
#endif

#define a32_store(p, v)     atomic_store_explicit(A32(p), v, RLX)
#define a32_add(p, v) atomic_fetch_add_explicit(A32(p), v, RLX)
#define a32_sub(p, v) atomic_fetch_sub_explicit(A32(p), v, RLX)
#define a32_and(p, v) atomic_fetch_and_explicit(A32(p), v, RLX)
#define a32_or(p, v) atomic_fetch_or_explicit(A32(p), v, RLX)
#define a32_xor(p, v) atomic_fetch_xor_explicit(A32(p), v, RLX)
#define a32_min(p, v) atomic_fetch_min_explicit(A32(p), v, RLX)
#define a32_max(p, v) atomic_fetch_max_explicit(A32(p), v, RLX)
#define a32_sub_rel(p, v)   (FENCE(), atomic_fetch_sub_explicit(A32(p), v, REL))
#define a32_store_rel(p, v) (FENCE(), atomic_store_explicit(A32(p), v, REL))
#define a32_at(H, word)     ((DEV u32*)&(H)[word])

INLINE u32 a32_load_acq(DEV u32* p) {
  u32 v = DEVICE ? a32_load(p) : atomic_load_explicit(A32(p), ACQ);
  FENCE();
  return v;
}

INLINE bool a32_cas(DEV u32* p, THR u32* e, u32 v) {
  FENCE();
  bool ok = atomic_compare_exchange_weak_explicit(A32(p), e, v, ACR, ACQ);
  FENCE();
  return ok;
}

A32_LOOP(exch, v)

INLINE u32 a32_cmpx(DEV u32* p, u32 x, u32 v) {
  u32 o = x;
  while (!a32_cas(p, &o, v) && o == x) {}
  return o;
}

// Err
// ===

#if DEVICE

INLINE void err_post(DEV u64* H, u32 code) {
  a32_cmpx(a32_at(H, H_ERROR_CODE), 0, code);
}

#define err_spun(e, n) (*e.stop || (++*n & 4095) == 0 && err_seen(e.mem))

#else

static const char* ERR_TEXT[] = { "",
  "runtime fail-stop",
  "runtime fail-stop",
  "out of memory: run again with a bigger span, as in +RTS --gpu 8GB",
  "a function the device does not hold",
  "a Nat past the largest immediate 2^48-1",
  "runtime fail-stop",
  "memory fault (machine stack overflow?)",
  "an array past the deepest block class 31 (depth + log2 words per cell)",
  "a value has more than 2^24-1 live copies: keep fewer alive at once, or build it again for some of them (each build counts its own copies)",
  "expected a Nat host number: an integer from 0 to 2^53" };

// First failure wins; others wait a second for it to terminate.
FAR int err_claim(void) {
  static _Atomic uintptr_t first;
  uintptr_t self = (uintptr_t)pthread_self(), seen = 0;
  if (atomic_compare_exchange_strong(&first, &seen, self)) return 1;
  struct timespec t = { seen != self, 0 };
  while (nanosleep(&t, &t)) {}
  return 0;
}

OUTLINE void err_fail(const char* msg) {
  if (err_claim()) fflush(stdout);
  fprintf(stderr, "bend: %s\n", msg);
  _exit(1);
}

static void err_post(u64* H, u32 code) {
  err_fail(ERR_TEXT[code]);
}

#define err_spun(e, n) 0

// Flush if free, report the fault, then re-raise its signal.
static void err_trap(int sig) {
  static const char line[] = "bend: memory fault (machine stack overflow?)\n";
  if (err_claim() && ftrylockfile(stdout) == 0) fflush(stdout);
  if (write(2, line, sizeof line - 1)) {}
  signal(sig, SIG_DFL);
  raise(sig);
}

#endif

#define err_seen(H)    (DEVICE && a32_load(a32_at(H, H_ERROR_CODE)) != 0)

#if __METAL_VERSION__ >= 320
#define err_peek(H) *(volatile DEV u32*)a32_at(H, H_ERROR_CODE)
#else
#define err_peek err_seen
#endif

#ifdef __METAL_VERSION__
INLINE f32 atan2_c99(f32 y, f32 x) {
  return y == 0.0f && x == x
    ? copysign(signbit(x) ? M_PI_F : 0.0f, y) : atan2(y, x);
}
#define sqrt  precise::sqrt
#define exp   precise::exp
#define log   precise::log
#define log2  precise::log2
#define log10 precise::log10
#define sin   fast::sin
#define cos   fast::cos
#define tan   fast::tan
#define pow   precise::pow
#define fmod  precise::fmod
#define atan2 atan2_c99
#define U32_QUO(a, b) \
  ((a) / 2 / (b) * 2 + ((a) - (a) / 2 / (b) * 2 * (b) >= (b)))
#else
#define U32_QUO(a, b) ((a) / (b))
#endif

#define U32_BIN(a, o, b) ((u64)((u32)(a) o (u32)(b)))

INLINE u64 u32_pow(u32 a, u64 n) {
  u32 r = 1;
  for (; n; n >>= 1, a *= a) {
    if (n & 1) r *= a;
  }
  return r;
}

INLINE f32 f32_unbox(u64 x) {
  union { u32 u; f32 f; } p = { (u32)x };
  return p.f;
}

INLINE u64 f32_rewrap(f32 x) {
  union { f32 f; u32 u; } p = { x };
  return p.u;
}

INLINE u64 f32_to_u32(u64 a) {
  f32 v = f32_unbox(a);
  return v >= 0.0f && v < 4294967296.0f ? (u32)v : 0;
}

INLINE u64 nat_chk(Env e, u64 n) {
  if (n > NAT_IMM) {
    err_post(e.mem, ERR_NATS);
    return NAT_IMM;
  }
  return n;
}

INLINE u64 nat_mul(Env e, u64 a, u64 b) {
  return nat_chk(e, (a | b) >> 32 && b && a > NAT_IMM / b
    ? NAT_IMM + 1 : a * b);
}

INLINE u64 map_msb_u(u64 n, u32 x) {
  u64 w = x ? 32 - clz(x) : 0;
  return n < w ? n : w;
}

A32_LOOP(fadd, f32_rewrap(f32_unbox(o) + f32_unbox(v)))

// Bank
// ====

// A stack of exact generations per class. The host pops and pushes at rd;
// a device pass pops below rd and pushes above top, compacted after it.

#define bank_at(H, c) ((DEV Bank*)((H) + H_BANK) + (c))

INLINE u64 bank_pop(DEV u64* H, u32 c) {
  DEV Bank* b = bank_at(H, c);
  u64 got = 0;
  LOCK(bank_lock);
  u32 t = a32_sub(&b->rd, 1);
  if ((int)t > 0) {
    got = H[b->off + t - 1];
  } else {
    a32_add(&b->rd, 1);
  }
  if (!DEVICE) {
    b->wr = b->top = b->rd;
  }
  UNLOCK(bank_lock);
  return got;
}

INLINE void bank_push(DEV u64* H, u32 c, u64 head) {
  DEV Bank* b = bank_at(H, c);
  LOCK(bank_lock);
  H[b->off + a32_add(&b->wr, 1)] = head;
  if (!DEVICE) {
    b->rd = b->top = b->wr;
  }
  UNLOCK(bank_lock);
}

// Heap
// ====

// Lanes keep a free chain and word count per class. Host chains reaching
// KEEP_WORDS replace COLD and bank old COLD; blocks >= CAP_WORDS >=
// KEEP_WORDS go straight to the bank. A miss takes COLD, the bank or fresh
// memory. Devices bank at dev_cut.

#define ALC_AT(e, i)   (e).alc[(i) * LANE_STEP]
#define ALC_LEN(e, c)  ALC_AT(e, NCLS_ALL + (c))
#define ALC_COLD(e, c) ALC_AT(e, 2 * NCLS_ALL + (c))
#define KEEP(c)        (KEEP_WORDS >> (c) ? KEEP_WORDS >> (c) : 1)

INLINE u32 cls_fit(u32 words) {
  return words > 1 ? 32 - clz(words - 1) : 0;
}

OUTLINE void heap_hand(Env e, u32 cls) {
  bool large = (1ull << cls) >= CAP_WORDS;
  u64 cold = large ? ALC_AT(e, cls) : ALC_COLD(e, cls);
  if (cold) {
    bank_push(e.mem, cls, cold);
  }
  ALC_COLD(e, cls) = large ? 0 : ALC_AT(e, cls);
  ALC_AT(e, cls)   = ALC_LEN(e, cls) = 0;
}

OUTLINE u64 heap_alloc_miss(Env e, u32 cls) {
  DEV u64* H = e.mem;
  u64  got = 0;
  if (!DEVICE) {
    got = ALC_COLD(e, cls);
    ALC_COLD(e, cls) = 0;
  }
  if (!got) {
    got = bank_pop(H, cls);
  }
  u32 n = got ? KEEP(cls) : cls < NCLS ? QUANTUM >> cls : 1;
  if (!got) {
    u32 pages = (n << cls) >> PAGE_BITS;
    u32 p     = a32_add(a32_at(H, H_BUMP), pages);
    if ((u64)p + pages > a32_load_acq(a32_at(H, H_CAP))
      && !corpus_grow(H, (u64)p + pages)) {
      err_post(H, ERR_HEAP);
      return HEAP_OFF;
    }
    got = HEAP_OFF + ((u64)p << PAGE_BITS);
    for (u32 i = 1; i <= n; i += 1) {
      H[got + ((u64)(i - 1) << cls)] = i < n ? got + ((u64)i << cls) : 0;
    }
  }
  ALC_AT(e, cls)  = H[got];
  ALC_LEN(e, cls) = (u64)(n - 1) << cls;
  return got;
}

INLINE u64 heap_alloc(Env e, u32 cls) {
  u64 h = ALC_AT(e, cls);
  if (h) {
    ALC_AT(e, cls)   = e.mem[h];
    ALC_LEN(e, cls) -= 1ull << cls;
    return h;
  }
  return heap_alloc_miss(e, cls);
}

INLINE void heap_free(Env e, u32 cls, u64 loc) {
  if (err_peek(e.mem)) {
    return;
  }
#ifdef BEND_POISON
  for (u64 i = 1; i < 1ull << cls; i += 1) {
    e.mem[loc + i] = RFC_BIT | TAG_CTR << 56 | LOC_MASK;
  }
#endif
  e.mem[loc]       = ALC_AT(e, cls);
  ALC_AT(e, cls)   = loc;
  ALC_LEN(e, cls) += 1ull << cls;
  if (!DEVICE && ALC_LEN(e, cls) >= KEEP_WORDS) {
    heap_hand(e, cls);
  }
}

INLINE void spare_free(Env e, u32 cls, u64 loc) {
  if (loc >= HEAP_OFF) {
    heap_free(e, cls, loc);
  }
}

// Term
// ====

#define term_make(tag, aux, loc) \
  (((u64)(tag) << 56) | ((u64)(aux) << 40) | (u64)(loc))

#define term_ctr(cid, loc) term_make(TAG_CTR, cid, loc)
#define term_pak(cid, loc) term_make(TAG_PAK, cid, loc)
#define term_clo(fid, loc) term_make(TAG_CLO, fid, loc)
#define term_tsk(fid, loc) term_make(TAG_TSK, fid, loc)

INLINE Term term_blk(bool arr, u32 cls, u64 loc) {
  return term_make(arr ? TAG_ARR : TAG_BUF, cls, loc);
}

INLINE u64 term_tag(Term t) {
  return (t >> 56) & 0x7f;
}

INLINE bool term_rfc(Term t) {
  return (t & RFC_BIT) != 0;
}

INLINE u32 term_aux(Term t) {
  return (t >> 40) & 0xFFFF;
}

INLINE u64 term_loc(Term t) {
  return t & LOC_MASK;
}

INLINE bool term_triv(Term t) {
  return term_tag(t) <= TAG_PAK || t == TERM_HOLE || term_loc(t) < HEAP_OFF;
}

OUTLINE Term rfc_wrap(Env e, Term t, u32 cnt) {
  if (term_tag(t) == TAG_CLO || term_tag(t) == TAG_TSK) {
    err_post(e.mem, ERR_RFCS);
    return t;
  }
  u64 r = heap_alloc(e, 0);
  e.mem[r] = (term_loc(t) << 24) | cnt;
  return (t & ~LOC_MASK) | RFC_BIT | r;
}

INLINE Term rfc_seal(Env e, Term t) {
  u64 g = term_tag(t);
  return !term_rfc(t) && (g == TAG_CTR
    || BLK_SHR && (g == TAG_ARR || g == TAG_BUF)) ? rfc_wrap(e, t, 1) : t;
}

INLINE void rfc_bump(Env e, u64 r, u32 k) {
  u32 c = a32_add(a32_at(e.mem, r), k);
  if ((c & RFC_CNT) >= RFC_CNT - k) {
    err_post(e.mem, ERR_CNTS);
  }
}

INLINE Term term_keep(Env e, Term t, u32 k) {
  if (term_rfc(t)) {
    rfc_bump(e, term_loc(t), k);
    return t;
  }
  if (term_triv(t)) {
    return t;
  }
  return rfc_wrap(e, t, 1 + k);
}

// A redirect cell holds its target's loc over a 24-bit count, which only
// atomic adds on the low word change: the loc bits never do. The host reads
// the cell in one relaxed 64-bit load; the device's plain load may tear into
// two halves with the same loc. Shared fields stay fixed, so ctr_take
// copies them before acquiring.
INLINE u64 term_peek(DEV u64* H, Term t) {
  return term_rfc(t) ? w64_load(&H[term_loc(t)]) >> 24 : term_loc(t);
}

// Base's Map.bit on the key in place: a char is a presence bit, 32 code bits
INLINE u64 map_bit(Env e, Term key, u64 pos) {
  for (u64 i = pos / 33; term_aux(key) == CID_SCon; i -= 1) {
    u64 at = term_peek(e.mem, key), off = pos % 33;
    if (i == 0) {
      return off == 0 || ((u32)e.mem[at] >> (32 - off) & 1);
    }
    key = e.mem[at + 1];
  }
  return 0;
}

#define blk_shr(t) (BLK_SHR && term_rfc(t))

#define blk_loc(H, a) (BLK_SHR ? term_peek(H, a) : term_loc(a))

INLINE u32 blk_cls(Term t) {
  return term_aux(t) & 31;
}

INLINE u32 blk_wcls(bool arr, u32 c) {
  return arr ? c : c == 0 ? 0 : c - 1;
}

INLINE u32 blk_span(Term t) {
  return blk_wcls(term_tag(t) == TAG_ARR, blk_cls(t));
}

// A node is freed before its last live child, its spine swapped last. An end
// over 255 goes in its trivial last cell.
FAR void term_drop(Env e, Term t) {
  DEV u64* H = e.mem;
  u64  cur = 0;
  Term c0  = 0;
  u32  step = 0;
  for (;;) {
    if (!term_triv(t) && term_rfc(t)) {
      u64      r = term_loc(t);
      DEV u32* p = a32_at(H, r);
      if ((a32_sub_rel(p, 1) & RFC_CNT) != 1) {
        t = 0;
      } else {
        a32_acq(p);
        t = (t & ~(RFC_BIT | LOC_MASK)) | (H[r] >> 24);
        heap_free(e, 0, r);
      }
    }
    if (!term_triv(t)) {
      u64 tag = term_tag(t);
      if (tag == TAG_BUF) {
        heap_free(e, blk_span(t), term_loc(t));
      } else {
        u32 aux = term_aux(t);
        u64 loc = term_loc(t);
        u32 n = tag == TAG_ARR ? 0 : tag == TAG_CTR ? cid_arity(aux)
          : fid_arity(aux) - (tag == TAG_CLO),
          cls = tag == TAG_ARR ? 64 | blk_cls(t)
          : n > 247 ? 64 | (n - 240)
          : cls_fit(tag == TAG_TSK ? n + 2 : n),
          w = cls < 64 ? n : 1u << (cls & 63),
          d = tag == TAG_CTR ? CID_T[aux].spine : 0, m = w;
        if (d) {
          u64 end = loc + w - 1;
          Term f = H[end - d];
          H[end - d] = H[end];
          H[end] = f;
        }
        while (m && term_triv(H[loc + m - 1])) --m;
        if (m < 256) {
          n   = m;
          cls &= 63;
        } else if (m < w) {
          H[loc + w - 1] = m;
        }
        c0 = m ? H[loc] : 0;
        H[loc] = cur;
        cur = loc | ((u64)n << 48) | ((u64)cls << 56);
      }
    }
    for (;;) {
      if (err_spun(e, &step) || cur == 0) {
        return;
      }
      u64  loc = cur & LOC_MASK;
      u32  i   = (u8)(cur >> 40);
      u32  n   = (u8)(cur >> 48);
      u32  cls = (u32)(cur >> 56);
      bool arr = cls > 63;
      u32  j   = i;
      if (arr) {
        cls &= 63;
        n   = 1u << cls;
        Term z = H[loc + (i > 1 ? 1 : n - 1)];
        n = i > 1 ? z >> 32 : term_triv(z) ? (u32)z : n;
        j = i > 1 ? (u32)z : i;
      }
      Term c = j == 0 ? c0 : H[loc + j];
      if (j + 1 >= n) {
        cur = H[loc];
        heap_free(e, cls, loc);
      } else {
        if (arr && j) {
          H[loc + 1] = (u64)n << 32 | (j + 1);
        }
        if (!arr || i < 2) {
          cur += 1ull << 40;
        }
      }
      if (!term_triv(c)) {
        t = c;
        break;
      }
    }
  }
}

INLINE void term_sink(Env e, Term t) {
  if (!term_triv(t)) {
    term_drop(e, t);
  }
}

// Inlined, M1 Metal runs wrong (#1954).
FAR u64 span_fade(Env e, Term t, u64 src, u32 n) {
  DEV u32* c = a32_at(e.mem, term_loc(t));
  if ((a32_load(c) & RFC_CNT) == 1) {
    a32_acq(c);
    heap_free(e, 0, term_loc(t));
    return src;
  }
  for (u32 j = 0; j < n; j += 1) {
    Term f = e.mem[src + j];
    if (term_rfc(f)) {
      rfc_bump(e, term_loc(f), 1);
    } else if (!term_triv(f)) {
      err_post(e.mem, ERR_RFCS);
    }
  }
  term_drop(e, t);
  return 0;
}

#define COPY(D, S, N) for (u64 i_ = 0, n_ = (N); i_ != n_; i_ += 1) (D)[i_] = (S)[i_]

INLINE u64 ctr_take(Env e, Term t, u32 n, THR Term* out) {
  u64 src = term_peek(e.mem, t);
  COPY(out, e.mem + src, n);
  return term_rfc(t) ? span_fade(e, t, src, n) : src;
}

INLINE Term term_word(Env e, Term w) {
  u32 x = 0;
  Term t = w;
  for (u32 i = 0; i < 32 && term_aux(t) == CID_WCon; i += 1) {
    u64 l = term_peek(e.mem, t);
    x |= (u32)(e.mem[l] & 1) << i;
    t = e.mem[l + 1];
  }
  term_sink(e, w);
  return x;
}

// Blk
// ===

// A block owns one allocation in its class (an ARR 2^c Terms, a BUF 2^c
// u32). Matching ANode is blk_half twice (the high call frees the source).

#define BLK_ALLOC(n, w) \
  u64 n = heap_alloc(e, w); \
  if (err_seen(e.mem)) { \
    return term_blk(0, 0, n); \
  }

INLINE DEV u32a* blk_ptr(DEV u64* H, u64 loc, u32 i) {
  return (DEV u32a*)(H + loc) + i;
}

INLINE Term blk_read(DEV u64* H, bool arr, u64 loc, u32 i) {
  if (arr) {
    return H[loc + i];
  }
  return (u64)*blk_ptr(H, loc, i);
}

INLINE void blk_write(DEV u64* H, bool arr, u64 loc, u32 i, Term v) {
  if (arr) {
    H[loc + i] = v;
  } else {
    *blk_ptr(H, loc, i) = (u32)v;
  }
}

INLINE u32 blk_at(Term a, u64 i, u32 lgs) {
  return ((u32)i & (u32)((1ull << (blk_cls(a) - lgs)) - 1)) << lgs;
}

INLINE Term blk_keep(Env e, u64 at) {
  Term w = e.mem[at];
  Term v = term_keep(e, w, 1);
  if (v != w) {
    e.mem[at] = v;
  }
  return v;
}

INLINE void blk_fill(Env e, u64 dst, u64 src, u64 n, bool keep) {
  COPY(e.mem + dst, e.mem + src, n);
  for (u64 j = 0, k; keep && j != n; j += k) {
    Term w = e.mem[dst + j];
    for (k = 1; j + k != n && e.mem[dst + j + k] == w; k += 1) {}
    if ((e.mem[dst + j] = term_keep(e, w, k)) != w) {
      e.mem[src + j] = e.mem[dst + j];
    }
  }
}

INLINE void blk_free(Env e, Term t) {
  blk_shr(t) ? term_drop(e, t) : heap_free(e, blk_span(t), term_loc(t));
}

OUTLINE Term blk_copy(Env e, Term a) {
  bool arr = term_tag(a) == TAG_ARR;
  u32 cls = blk_span(a);
  BLK_ALLOC(dst, cls)
  blk_fill(e, dst, blk_loc(e.mem, a), 1ull << cls, arr);
  return term_blk(arr, blk_cls(a), dst);
}

INLINE Term blk_node(Env e, Term l, Term r) {
  DEV u64* H = e.mem;
  bool arr = term_tag(l) == TAG_ARR;
  u32 c = blk_cls(l);
  if (c != blk_cls(r) || c + 1 >= NCLS_ALL) {
    err_post(H, ERR_TAGS);
    return l;
  }
  u64 pl = blk_loc(H, l);
  u64 pr = blk_loc(H, r);
  BLK_ALLOC(n, arr ? c + 1 : c)
  if (!arr && c == 0) {
    H[n] = (u64)*blk_ptr(H, pl, 0) | ((u64)*blk_ptr(H, pr, 0) << 32);
  } else {
    u64 cw = 1ull << blk_span(l);
    blk_fill(e, n, pl, cw, arr && blk_shr(l));
    blk_fill(e, n + cw, pr, cw, arr && blk_shr(r));
  }
  blk_free(e, l);
  blk_free(e, r);
  return term_blk(arr, c + 1, n);
}

INLINE Term blk_half(Env e, Term a, u32 hi) {
  DEV u64* H = e.mem;
  bool arr = term_tag(a) == TAG_ARR;
  u32 c = blk_cls(a);
  if (c == 0) {
    err_post(H, ERR_TAGS);
    return a;
  }
  c -= 1;
  u32 cw = blk_wcls(arr, c);
  u64 src = blk_loc(H, a);
  BLK_ALLOC(n, cw)
  if (!arr && c == 0) {
    H[n] = (u64)*blk_ptr(H, src, hi);
  } else {
    blk_fill(e, n, src + ((u64)hi << cw), 1ull << cw, arr && blk_shr(a));
  }
  if (hi) {
    blk_free(e, a);
  }
  return term_blk(arr, c, n);
}

INLINE Term blk_new(Env e, bool arr, u64 d, u32 lgs, u32 n, THR Term* v) {
  DEV u64* H = e.mem;
  if (d > 31 - lgs) {
    err_post(H, ERR_ARRS);
    d = 0;
  }
  u32 c = (u32)d + lgs;
  BLK_ALLOC(l, blk_wcls(arr, c))
  for (u32 j = 0; arr && d > 0 && j < n; j += 1) {
    if (d >= 24 && !term_triv(v[j])) {
      err_post(H, ERR_CNTS);
      n = 0;
    }
    v[j] = term_keep(e, v[j], (1u << d) - 1);
  }
  for (u32 i = 0; i != 1u << c; i += 1u << lgs) {
    for (u32 j = 0; j != 1u << lgs; j += 1) {
      blk_write(H, arr, l, i + j, j < n ? v[j] : 0);
    }
  }
  return term_blk(arr, c, l);
}

// Ring
// ====

#define ring_word(H, r, w) ((H) + RING_OFF + (w) * LANES + (r))
#define ring_slot(H, r, p) ring_word(H, r, (p) & (RING_LEN - 1))
#define ring_get(H, r)     ((DEV u32*)ring_word(H, r, RING_LEN))
#define ring_put(H, r)     ((DEV u32*)ring_word(H, r, RING_LEN + 1))
#define ring_held(H, r)    (ring_put(H, r) + 1)

INLINE u32 ring_lap(u32 pos) {
  return ~(u32)(pos / RING_LEN) & 1;
}

INLINE void ring_push(DEV u64* H, u32 r, Term tsk) {
  u32 pos = a32_add(ring_put(H, r), 1);
  if (pos - a32_load_acq(ring_get(H, r)) >= RING_LEN) {
    err_post(H, ERR_RING);
    return;
  }
  DEV u32* lo = (DEV u32*)ring_slot(H, r, pos);
  a32_store(lo, (u32)tsk);
  a32_store_rel(lo + 1, (u32)(tsk >> 32) | (ring_lap(pos) << 31));
}

INLINE u32 ring_flip(u32 i) {
  return (i % CUBE_T << CUBE_LOG) + i / CUBE_T;
}

// A turn's five dispatches (x, y, z) sit at H_GROUPS, before H_ROOT_DONE.
typedef char turn_fits[H_GROUPS + 8 <= H_ROOT_DONE ? 1 : -1];

#define TURN_ROWS(at) ((at) % 4 == 0 ? 1 : CUBE_G)

INLINE u32 turn_groups(u64 f, u32 at) {
  return f != 0 && (at == 2 ? f >= CUBE_T : at == 1 ? f < LANES
    : at == 4 || f < CUBE_T) ? TURN_ROWS(at) : 0;
}

INLINE void turn_set(DEV u64* H, u64 f) {
  H[H_FRONT] = f;
#ifdef BEND_RTC
  dev_front = f;
#endif
  for (u32 i = 0; i < 15; i += 1) {
    ((DEV u32*)(H + H_GROUPS))[i] = i % 3 ? 1 : turn_groups(f, i / 3);
  }
}

#define turn_take(H) a32_exch(a32_at(H, H_CURSOR), 0)

#define ring_pick(b, s, c) ((b) + (s) * (a32_add(c, 1) & (CUBE_T - 1)))

// Task
// ====

INLINE u64 task_node(Env e, u32 fid, Term cont, u32 idx, u32 rem) {
  u32 ar  = fid_arity(fid);
  u64 loc = heap_alloc(e, cls_fit(ar + 2));
  for (u32 i = 0; rem && i < ar; i += 1) {
    e.mem[loc + i] = TERM_HOLE;
  }
  e.mem[loc + ar]     = cont;
  e.mem[loc + ar + 1] = ((u64)idx << 32) | rem;
  return loc;
}

INLINE u64 task_tail(Term t) {
  return term_loc(t) + fid_arity(term_aux(t));
}

INLINE Term task_deliver(DEV u64* H, Term cont, u32 idx, THR Term* v, u32 n) {
  u64 at = cont == TERM_HOLE ? H_ROOT_WORD : term_loc(cont) + idx;
  for (u32 j = 0; j < WL_RESW; j += 1) {
    if (j < n) {
      H[at + j] = v[j];
    }
  }
  if (cont == TERM_HOLE) {
    a32_store_rel(a32_at(H, H_ROOT_DONE), n + 1);
    return 0;
  }
  DEV u32* c = a32_at(H, task_tail(cont) + 1);
  if (a32_sub_rel(c, 1) == 1) {
    a32_acq(c);
    return cont;
  }
  return 0;
}

INLINE void task_deal(DEV u64* H, Term join, u32 base, u32 stride, TG u32* cur) {
  u64 loc = term_loc(join);
  u32 ar  = fid_arity(term_aux(join));
  u32 g   = 0;
  if (stride == 0) {
    g = a32_add(a32_at(H, H_CURSOR), (u32)H[loc + ar + 1]);
  }
  for (u32 i = 0; i < ar; i += 1) {
    Term k = H[loc + i];
    if (term_tag(k) == TAG_TSK) {
      H[loc + i] = TERM_HOLE;
      ring_push(H, stride != 0 ? ring_pick(base, stride, cur)
        : ring_flip(g & (u32)(LANES - 1)), k);
      g += 1;
    }
  }
}

// Root
// ====

INLINE bool root_done(DEV u64* H) {
  return a32_load_acq(a32_at(H, H_ROOT_DONE)) != 0;
}

static u32 root_take(DEV u64* H, THR Term* v) {
  u32 n = a32_load_acq(a32_at(H, H_ROOT_DONE)) - 1;
  COPY(v, H + H_ROOT_WORD, n);
  a32_store(a32_at(H, H_ROOT_DONE), 0);
  return n;
}

// Spins
// =====

CONSTV u64 STAT_IMG[] = { 48ull, term_pak(CID_SNil, 0), 45ull, term_pak(CID_SNil, 0), 43ull, term_pak(CID_SNil, 0), 101ull, term_pak(CID_SNil, 0), 46ull, term_pak(CID_SNil, 0), 48ull, term_ctr(CID_SCon, STAT_OFF + 8), 10ull, term_pak(CID_Nil, 0), 32ull, term_pak(CID_SNil, 0), 121ull, term_ctr(CID_SCon, STAT_OFF + 14), 108ull, term_ctr(CID_SCon, STAT_OFF + 16), 112ull, term_ctr(CID_SCon, STAT_OFF + 18), 112ull, term_ctr(CID_SCon, STAT_OFF + 20), 97ull, term_ctr(CID_SCon, STAT_OFF + 22), 43ull, term_ctr(CID_SCon, STAT_OFF + 24), 115ull, term_ctr(CID_SCon, STAT_OFF + 26), 112ull, term_ctr(CID_SCon, STAT_OFF + 28), 117ull, term_ctr(CID_SCon, STAT_OFF + 30), 111ull, term_ctr(CID_SCon, STAT_OFF + 32), 114ull, term_ctr(CID_SCon, STAT_OFF + 34), 103ull, term_ctr(CID_SCon, STAT_OFF + 36), 32ull, term_ctr(CID_SCon, STAT_OFF + 38), 116ull, term_ctr(CID_SCon, STAT_OFF + 14), 99ull, term_ctr(CID_SCon, STAT_OFF + 42), 97ull, term_ctr(CID_SCon, STAT_OFF + 44), 114ull, term_ctr(CID_SCon, STAT_OFF + 46), 116ull, term_ctr(CID_SCon, STAT_OFF + 48), 120ull, term_ctr(CID_SCon, STAT_OFF + 50), 101ull, term_ctr(CID_SCon, STAT_OFF + 52), 32ull, term_ctr(CID_SCon, STAT_OFF + 54), 58ull, term_ctr(CID_SCon, STAT_OFF + 56), 115ull, term_ctr(CID_SCon, STAT_OFF + 14), 115ull, term_ctr(CID_SCon, STAT_OFF + 60), 97ull, term_ctr(CID_SCon, STAT_OFF + 62), 112ull, term_ctr(CID_SCon, STAT_OFF + 64), 100ull, term_pak(CID_SNil, 0), 101ull, term_ctr(CID_SCon, STAT_OFF + 68), 108ull, term_ctr(CID_SCon, STAT_OFF + 70), 105ull, term_ctr(CID_SCon, STAT_OFF + 72), 97ull, term_ctr(CID_SCon, STAT_OFF + 74), 102ull, term_ctr(CID_SCon, STAT_OFF + 76), 32ull, term_ctr(CID_SCon, STAT_OFF + 78), 101ull, term_ctr(CID_SCon, STAT_OFF + 80), 116ull, term_ctr(CID_SCon, STAT_OFF + 82), 105ull, term_ctr(CID_SCon, STAT_OFF + 84), 114ull, term_ctr(CID_SCon, STAT_OFF + 86), 119ull, term_ctr(CID_SCon, STAT_OFF + 88), 108ull, term_ctr(CID_SCon, STAT_OFF + 14), 97ull, term_ctr(CID_SCon, STAT_OFF + 92), 110ull, term_ctr(CID_SCon, STAT_OFF + 94), 105ull, term_ctr(CID_SCon, STAT_OFF + 96), 102ull, term_ctr(CID_SCon, STAT_OFF + 98), 58ull, term_ctr(CID_SCon, STAT_OFF + 14), 110ull, term_ctr(CID_SCon, STAT_OFF + 102), 111ull, term_ctr(CID_SCon, STAT_OFF + 104), 105ull, term_ctr(CID_SCon, STAT_OFF + 106), 116ull, term_ctr(CID_SCon, STAT_OFF + 108), 99ull, term_ctr(CID_SCon, STAT_OFF + 110), 97ull, term_ctr(CID_SCon, STAT_OFF + 112), 114ull, term_ctr(CID_SCon, STAT_OFF + 114), 102ull, term_ctr(CID_SCon, STAT_OFF + 116), 32ull, term_ctr(CID_SCon, STAT_OFF + 118), 104ull, term_ctr(CID_SCon, STAT_OFF + 102), 116ull, term_ctr(CID_SCon, STAT_OFF + 122), 103ull, term_ctr(CID_SCon, STAT_OFF + 124), 110ull, term_ctr(CID_SCon, STAT_OFF + 126), 101ull, term_ctr(CID_SCon, STAT_OFF + 128), 108ull, term_ctr(CID_SCon, STAT_OFF + 130), 45ull, term_ctr(CID_SCon, STAT_OFF + 132), 114ull, term_ctr(CID_SCon, STAT_OFF + 134), 101ull, term_ctr(CID_SCon, STAT_OFF + 136), 109ull, term_ctr(CID_SCon, STAT_OFF + 138), 107ull, term_ctr(CID_SCon, STAT_OFF + 140), 44ull, term_pak(CID_Nil, 0), 119ull, term_pak(CID_SNil, 0), 69ull, term_pak(CID_SNil, 0), 77ull, term_ctr(CID_SCon, STAT_OFF + 148), 73ull, term_ctr(CID_SCon, STAT_OFF + 150), 84ull, term_ctr(CID_SCon, STAT_OFF + 152), 95ull, term_ctr(CID_SCon, STAT_OFF + 154), 70ull, term_ctr(CID_SCon, STAT_OFF + 156), 80ull, term_ctr(CID_SCon, STAT_OFF + 158), 114ull, term_pak(CID_SNil, 0), 100ull, term_ctr(CID_SCon, STAT_OFF + 14), 97ull, term_ctr(CID_SCon, STAT_OFF + 164), 101ull, term_ctr(CID_SCon, STAT_OFF + 166), 114ull, term_ctr(CID_SCon, STAT_OFF + 168), 83ull, term_pak(CID_SNil, 0), 84ull, term_ctr(CID_SCon, STAT_OFF + 172), 82ull, term_ctr(CID_SCon, STAT_OFF + 174), 45ull, term_ctr(CID_SCon, STAT_OFF + 176), 32ull, term_ctr(CID_SCon, STAT_OFF + 178), 78ull, term_ctr(CID_SCon, STAT_OFF + 180), 32ull, term_ctr(CID_SCon, STAT_OFF + 182), 115ull, term_ctr(CID_SCon, STAT_OFF + 184), 100ull, term_ctr(CID_SCon, STAT_OFF + 186), 97ull, term_ctr(CID_SCon, STAT_OFF + 188), 101ull, term_ctr(CID_SCon, STAT_OFF + 190), 114ull, term_ctr(CID_SCon, STAT_OFF + 192), 104ull, term_ctr(CID_SCon, STAT_OFF + 194), 116ull, term_ctr(CID_SCon, STAT_OFF + 196), 45ull, term_ctr(CID_SCon, STAT_OFF + 198), 45ull, term_ctr(CID_SCon, STAT_OFF + 200), 32ull, term_ctr(CID_SCon, STAT_OFF + 202), 83ull, term_ctr(CID_SCon, STAT_OFF + 204), 84ull, term_ctr(CID_SCon, STAT_OFF + 206), 82ull, term_ctr(CID_SCon, STAT_OFF + 208), 43ull, term_ctr(CID_SCon, STAT_OFF + 210), 32ull, term_ctr(CID_SCon, STAT_OFF + 212), 93ull, term_ctr(CID_SCon, STAT_OFF + 214), 48ull, term_ctr(CID_SCon, STAT_OFF + 216), 32ull, term_ctr(CID_SCon, STAT_OFF + 218), 115ull, term_ctr(CID_SCon, STAT_OFF + 220), 113ull, term_ctr(CID_SCon, STAT_OFF + 222), 101ull, term_ctr(CID_SCon, STAT_OFF + 224), 115ull, term_ctr(CID_SCon, STAT_OFF + 226), 45ull, term_ctr(CID_SCon, STAT_OFF + 228), 120ull, term_ctr(CID_SCon, STAT_OFF + 230), 97ull, term_ctr(CID_SCon, STAT_OFF + 232), 109ull, term_ctr(CID_SCon, STAT_OFF + 234), 45ull, term_ctr(CID_SCon, STAT_OFF + 236), 45ull, term_ctr(CID_SCon, STAT_OFF + 238), 91ull, term_ctr(CID_SCon, STAT_OFF + 240), 32ull, term_ctr(CID_SCon, STAT_OFF + 242), 93ull, term_ctr(CID_SCon, STAT_OFF + 244), 49ull, term_ctr(CID_SCon, STAT_OFF + 246), 32ull, term_ctr(CID_SCon, STAT_OFF + 248), 110ull, term_ctr(CID_SCon, STAT_OFF + 250), 111ull, term_ctr(CID_SCon, STAT_OFF + 252), 105ull, term_ctr(CID_SCon, STAT_OFF + 254), 116ull, term_ctr(CID_SCon, STAT_OFF + 256), 99ull, term_ctr(CID_SCon, STAT_OFF + 258), 97ull, term_ctr(CID_SCon, STAT_OFF + 260), 114ull, term_ctr(CID_SCon, STAT_OFF + 262), 102ull, term_ctr(CID_SCon, STAT_OFF + 264), 45ull, term_ctr(CID_SCon, STAT_OFF + 266), 115ull, term_ctr(CID_SCon, STAT_OFF + 268), 114ull, term_ctr(CID_SCon, STAT_OFF + 270), 101ull, term_ctr(CID_SCon, STAT_OFF + 272), 109ull, term_ctr(CID_SCon, STAT_OFF + 274), 107ull, term_ctr(CID_SCon, STAT_OFF + 276), 45ull, term_ctr(CID_SCon, STAT_OFF + 278), 45ull, term_ctr(CID_SCon, STAT_OFF + 280), 91ull, term_ctr(CID_SCon, STAT_OFF + 282), 32ull, term_ctr(CID_SCon, STAT_OFF + 284), 93ull, term_ctr(CID_SCon, STAT_OFF + 286), 48ull, term_ctr(CID_SCon, STAT_OFF + 288), 32ull, term_ctr(CID_SCon, STAT_OFF + 290), 101ull, term_ctr(CID_SCon, STAT_OFF + 292), 122ull, term_ctr(CID_SCon, STAT_OFF + 294), 105ull, term_ctr(CID_SCon, STAT_OFF + 296), 115ull, term_ctr(CID_SCon, STAT_OFF + 298), 45ull, term_ctr(CID_SCon, STAT_OFF + 300), 104ull, term_ctr(CID_SCon, STAT_OFF + 302), 99ull, term_ctr(CID_SCon, STAT_OFF + 304), 116ull, term_ctr(CID_SCon, STAT_OFF + 306), 97ull, term_ctr(CID_SCon, STAT_OFF + 308), 98ull, term_ctr(CID_SCon, STAT_OFF + 310), 45ull, term_ctr(CID_SCon, STAT_OFF + 312), 45ull, term_ctr(CID_SCon, STAT_OFF + 314), 91ull, term_ctr(CID_SCon, STAT_OFF + 316), 32ull, term_ctr(CID_SCon, STAT_OFF + 318), 93ull, term_ctr(CID_SCon, STAT_OFF + 320), 55ull, term_ctr(CID_SCon, STAT_OFF + 322), 46ull, term_ctr(CID_SCon, STAT_OFF + 324), 48ull, term_ctr(CID_SCon, STAT_OFF + 326), 32ull, term_ctr(CID_SCon, STAT_OFF + 328), 116ull, term_ctr(CID_SCon, STAT_OFF + 330), 110ull, term_ctr(CID_SCon, STAT_OFF + 332), 101ull, term_ctr(CID_SCon, STAT_OFF + 334), 100ull, term_ctr(CID_SCon, STAT_OFF + 336), 105ull, term_ctr(CID_SCon, STAT_OFF + 338), 45ull, term_ctr(CID_SCon, STAT_OFF + 340), 110ull, term_ctr(CID_SCon, STAT_OFF + 342), 105ull, term_ctr(CID_SCon, STAT_OFF + 344), 109ull, term_ctr(CID_SCon, STAT_OFF + 346), 45ull, term_ctr(CID_SCon, STAT_OFF + 348), 45ull, term_ctr(CID_SCon, STAT_OFF + 350), 91ull, term_ctr(CID_SCon, STAT_OFF + 352), 32ull, term_ctr(CID_SCon, STAT_OFF + 354), 93ull, term_ctr(CID_SCon, STAT_OFF + 356), 48ull, term_ctr(CID_SCon, STAT_OFF + 358), 50ull, term_ctr(CID_SCon, STAT_OFF + 360), 32ull, term_ctr(CID_SCon, STAT_OFF + 362), 115ull, term_ctr(CID_SCon, STAT_OFF + 364), 114ull, term_ctr(CID_SCon, STAT_OFF + 366), 101ull, term_ctr(CID_SCon, STAT_OFF + 368), 109ull, term_ctr(CID_SCon, STAT_OFF + 370), 107ull, term_ctr(CID_SCon, STAT_OFF + 372), 45ull, term_ctr(CID_SCon, STAT_OFF + 374), 110ull, term_ctr(CID_SCon, STAT_OFF + 376), 105ull, term_ctr(CID_SCon, STAT_OFF + 378), 109ull, term_ctr(CID_SCon, STAT_OFF + 380), 45ull, term_ctr(CID_SCon, STAT_OFF + 382), 45ull, term_ctr(CID_SCon, STAT_OFF + 384), 91ull, term_ctr(CID_SCon, STAT_OFF + 386), 32ull, term_ctr(CID_SCon, STAT_OFF + 388), 93ull, term_ctr(CID_SCon, STAT_OFF + 390), 53ull, term_ctr(CID_SCon, STAT_OFF + 392), 50ull, term_ctr(CID_SCon, STAT_OFF + 394), 32ull, term_ctr(CID_SCon, STAT_OFF + 396), 107ull, term_ctr(CID_SCon, STAT_OFF + 398), 45ull, term_ctr(CID_SCon, STAT_OFF + 400), 91ull, term_ctr(CID_SCon, STAT_OFF + 402), 32ull, term_ctr(CID_SCon, STAT_OFF + 404), 116ull, term_ctr(CID_SCon, STAT_OFF + 406), 120ull, term_ctr(CID_SCon, STAT_OFF + 408), 116ull, term_ctr(CID_SCon, STAT_OFF + 410), 46ull, term_ctr(CID_SCon, STAT_OFF + 412), 114ull, term_ctr(CID_SCon, STAT_OFF + 414), 116ull, term_ctr(CID_SCon, STAT_OFF + 416), 108ull, term_ctr(CID_SCon, STAT_OFF + 418), 102ull, term_ctr(CID_SCon, STAT_OFF + 420), 32ull, term_ctr(CID_SCon, STAT_OFF + 422), 111ull, term_ctr(CID_SCon, STAT_OFF + 424), 45ull, term_ctr(CID_SCon, STAT_OFF + 426), 32ull, term_ctr(CID_SCon, STAT_OFF + 428), 97ull, term_ctr(CID_SCon, STAT_OFF + 430), 116ull, term_ctr(CID_SCon, STAT_OFF + 432), 115ull, term_ctr(CID_SCon, STAT_OFF + 434), 97ull, term_ctr(CID_SCon, STAT_OFF + 436), 102ull, term_ctr(CID_SCon, STAT_OFF + 438), 46ull, term_ctr(CID_SCon, STAT_OFF + 440), 110ull, term_ctr(CID_SCon, STAT_OFF + 442), 105ull, term_ctr(CID_SCon, STAT_OFF + 444), 32ull, term_ctr(CID_SCon, STAT_OFF + 446), 105ull, term_ctr(CID_SCon, STAT_OFF + 448), 45ull, term_ctr(CID_SCon, STAT_OFF + 450), 32ull, term_ctr(CID_SCon, STAT_OFF + 452), 100ull, term_ctr(CID_SCon, STAT_OFF + 454), 110ull, term_ctr(CID_SCon, STAT_OFF + 456), 101ull, term_ctr(CID_SCon, STAT_OFF + 458), 98ull, term_ctr(CID_SCon, STAT_OFF + 460), 45ull, term_ctr(CID_SCon, STAT_OFF + 462), 98ull, term_ctr(CID_SCon, STAT_OFF + 464), 100ull, term_ctr(CID_SCon, STAT_OFF + 466), 45ull, term_ctr(CID_SCon, STAT_OFF + 468), 114ull, term_ctr(CID_SCon, STAT_OFF + 470), 101ull, term_ctr(CID_SCon, STAT_OFF + 472), 109ull, term_ctr(CID_SCon, STAT_OFF + 474), 107ull, term_ctr(CID_SCon, STAT_OFF + 476), 32ull, term_ctr(CID_SCon, STAT_OFF + 478), 58ull, term_ctr(CID_SCon, STAT_OFF + 480), 101ull, term_ctr(CID_SCon, STAT_OFF + 482), 103ull, term_ctr(CID_SCon, STAT_OFF + 484), 97ull, term_ctr(CID_SCon, STAT_OFF + 486), 115ull, term_ctr(CID_SCon, STAT_OFF + 488), 117ull, term_ctr(CID_SCon, STAT_OFF + 490), 105ull, term_pak(CID_SNil, 0), 45ull, term_ctr(CID_SCon, STAT_OFF + 494), 110ull, term_pak(CID_SNil, 0), 105ull, term_ctr(CID_SCon, STAT_OFF + 498), 45ull, term_ctr(CID_SCon, STAT_OFF + 500), 45ull, term_ctr(CID_SCon, STAT_OFF + 502), 111ull, term_pak(CID_SNil, 0), 45ull, term_ctr(CID_SCon, STAT_OFF + 506), 116ull, term_pak(CID_SNil, 0), 117ull, term_ctr(CID_SCon, STAT_OFF + 510), 111ull, term_ctr(CID_SCon, STAT_OFF + 512), 45ull, term_ctr(CID_SCon, STAT_OFF + 514), 45ull, term_ctr(CID_SCon, STAT_OFF + 516), 107ull, term_pak(CID_SNil, 0), 45ull, term_ctr(CID_SCon, STAT_OFF + 520), 45ull, term_ctr(CID_SCon, STAT_OFF + 522), 115ull, term_pak(CID_SNil, 0), 114ull, term_ctr(CID_SCon, STAT_OFF + 526), 101ull, term_ctr(CID_SCon, STAT_OFF + 528), 109ull, term_ctr(CID_SCon, STAT_OFF + 530), 107ull, term_ctr(CID_SCon, STAT_OFF + 532), 45ull, term_ctr(CID_SCon, STAT_OFF + 534), 110ull, term_ctr(CID_SCon, STAT_OFF + 536), 105ull, term_ctr(CID_SCon, STAT_OFF + 538), 109ull, term_ctr(CID_SCon, STAT_OFF + 540), 45ull, term_ctr(CID_SCon, STAT_OFF + 542), 45ull, term_ctr(CID_SCon, STAT_OFF + 544), 110ull, term_ctr(CID_SCon, STAT_OFF + 510), 101ull, term_ctr(CID_SCon, STAT_OFF + 548), 100ull, term_ctr(CID_SCon, STAT_OFF + 550), 105ull, term_ctr(CID_SCon, STAT_OFF + 552), 45ull, term_ctr(CID_SCon, STAT_OFF + 554), 110ull, term_ctr(CID_SCon, STAT_OFF + 556), 105ull, term_ctr(CID_SCon, STAT_OFF + 558), 109ull, term_ctr(CID_SCon, STAT_OFF + 560), 45ull, term_ctr(CID_SCon, STAT_OFF + 562), 45ull, term_ctr(CID_SCon, STAT_OFF + 564), 122ull, term_ctr(CID_SCon, STAT_OFF + 6), 105ull, term_ctr(CID_SCon, STAT_OFF + 568), 115ull, term_ctr(CID_SCon, STAT_OFF + 570), 45ull, term_ctr(CID_SCon, STAT_OFF + 572), 104ull, term_ctr(CID_SCon, STAT_OFF + 574), 99ull, term_ctr(CID_SCon, STAT_OFF + 576), 116ull, term_ctr(CID_SCon, STAT_OFF + 578), 97ull, term_ctr(CID_SCon, STAT_OFF + 580), 98ull, term_ctr(CID_SCon, STAT_OFF + 582), 45ull, term_ctr(CID_SCon, STAT_OFF + 584), 45ull, term_ctr(CID_SCon, STAT_OFF + 586), 111ull, term_ctr(CID_SCon, STAT_OFF + 498), 105ull, term_ctr(CID_SCon, STAT_OFF + 590), 116ull, term_ctr(CID_SCon, STAT_OFF + 592), 99ull, term_ctr(CID_SCon, STAT_OFF + 594), 97ull, term_ctr(CID_SCon, STAT_OFF + 596), 114ull, term_ctr(CID_SCon, STAT_OFF + 598), 102ull, term_ctr(CID_SCon, STAT_OFF + 600), 45ull, term_ctr(CID_SCon, STAT_OFF + 602), 115ull, term_ctr(CID_SCon, STAT_OFF + 604), 114ull, term_ctr(CID_SCon, STAT_OFF + 606), 101ull, term_ctr(CID_SCon, STAT_OFF + 608), 109ull, term_ctr(CID_SCon, STAT_OFF + 610), 107ull, term_ctr(CID_SCon, STAT_OFF + 612), 45ull, term_ctr(CID_SCon, STAT_OFF + 614), 45ull, term_ctr(CID_SCon, STAT_OFF + 616), 113ull, term_ctr(CID_SCon, STAT_OFF + 526), 101ull, term_ctr(CID_SCon, STAT_OFF + 620), 115ull, term_ctr(CID_SCon, STAT_OFF + 622), 45ull, term_ctr(CID_SCon, STAT_OFF + 624), 120ull, term_ctr(CID_SCon, STAT_OFF + 626), 97ull, term_ctr(CID_SCon, STAT_OFF + 628), 109ull, term_ctr(CID_SCon, STAT_OFF + 630), 45ull, term_ctr(CID_SCon, STAT_OFF + 632), 45ull, term_ctr(CID_SCon, STAT_OFF + 634), 53ull, term_pak(CID_SNil, 0), 50ull, term_ctr(CID_SCon, STAT_OFF + 638), 50ull, term_ctr(CID_SCon, STAT_OFF + 0), 55ull, term_pak(CID_SNil, 0), 46ull, term_ctr(CID_SCon, STAT_OFF + 644), 48ull, term_ctr(CID_SCon, STAT_OFF + 646), 49ull, term_pak(CID_SNil, 0) };

INLINE Term spin_pf_core_em_r(Env e, THR Term* o, Term r0, u32 r1, u32 r2, u32 r3, Term r4, u32 r5);
INLINE Term spin_pf_num_mulhi(Env e, THR Term* o, u32 r0, u32 r1);
INLINE Term spin_pf_num_b2u(Env e, THR Term* o, u32 r0);
INLINE Term spin_pf_num_add64(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3);
INLINE Term spin_pf_num_mulfx(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3);
INLINE Term spin_pf_num_div_small(Env e, THR Term* o, u32 r0, u32 r1, u32 r2);
INLINE Term spin_pf_core_em_step(Env e, THR Term* o, u32 r0, u32 r1, Term r2, Term r3, u32 r4);
INLINE Term spin_pf_core_rec_put(Env e, THR Term* o, Term r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5);
INLINE Term spin_pf_num_lt64(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3);
INLINE Term spin_pf_num_w2hi(Env e, THR Term* o, u32 r0, u32 r1);
INLINE Term spin_pf_num_w2lo(Env e, THR Term* o, u32 r0, u32 r1);
INLINE Term spin_pf_num_shl1(Env e, THR Term* o, u32 r0, u32 r1);
INLINE Term spin_pf_num_sub64(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3);
INLINE Term spin_pf_core_em_go(Env e, THR Term* o, Term r0, u32 r1, u32 r2, Term r3, Term r4, u32 r5);
INLINE Term spin_pf_core_emit_fin(Env e, THR Term* o, Term r0, Term r1, Term r2, Term r3, u32 r4, u32 r5, u32 r6, Term r7, Term r8, u32 r9);
INLINE Term spin_pf_sel_better(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5);
INLINE Term spin_pf_sel_sh_move(Env e, THR Term* o, u32 r0, u32 r1, Term r2, u32 r3, u32 r4, u32 r5, u32 r6);
INLINE Term spin_pf_core_b2u(Env e, THR Term* o, u32 r0);
INLINE Term spin_pf_num_eln2(Env e, THR Term* o, u32 r0);
INLINE Term spin_pf_num_frac64(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3);
INLINE Term spin_pf_num_atanh2(Env e, THR Term* o, u32 r0, u32 r1);
INLINE Term spin_pf_num_w3sub2(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4);
INLINE Term spin_pf_num_w3add2(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4);
INLINE Term spin_pf_core_emit_r(Env e, THR Term* o, Term r0, Term r1, Term r2, Term r3, Term r4, u32 r5, u32 r6, u32 r7, Term r8, u32 r9);
INLINE Term spin_pf_core_ht_put(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, Term r3);
INLINE Term spin_pf_core_rh_fin(Env e, THR Term* o, Term r0, u32 r1, u32 r2, u32 r3, Term r4, u32 r5, u32 r6, u32 r7, u32 r8, u32 r9);
INLINE Term spin_pf_num_mul64lo(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3);
INLINE Term spin_pf_core_rec_get(Env e, THR Term* o, Term r0, u32 r1);
INLINE Term spin_pf_sel_sh_cmp(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, Term r4, u32 r5, u32 r6, u32 r7, u32 r8);
INLINE Term spin_pf_core_ndigits(Env e, THR Term* o, u32 r0);
INLINE Term spin_pf_core_put_digits(Env e, THR Term* o, Term r0, u32 r1, Term r2);
INLINE Term spin_pf_num_shl64(Env e, THR Term* o, u32 r0, u32 r1, u32 r2);
INLINE Term spin_Bool_not(Env e, THR Term* o, u32 r0);
INLINE Term spin_pf_num_ln_ratio_fin(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5);
INLINE Term spin_pf_num_sel(Env e, THR Term* o, u32 r0, u32 r1, u32 r2);
INLINE Term spin_pf_core_bump(Env e, THR Term* o, u32 r0, u32 r1, Term r2);
INLINE Term spin_pf_core_rb_base(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5);
INLINE Term spin_pf_core_emit_if(Env e, THR Term* o, u32 r0, Term r1, Term r2, Term r3, Term r4, Term r5, Term r6, u32 r7, u32 r8, u32 r9);
INLINE Term spin_pf_core_rh_v(Env e, THR Term* o, Term r0, u32 r1, u32 r2, u32 r3, Term r4, u32 r5);
INLINE Term spin_pf_num_fmix_step(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3);
INLINE Term spin_pf_num_fmix_fin(Env e, THR Term* o, u32 r0, u32 r1);
INLINE Term spin_pf_core_rg4(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, Term r3, u32 r4);
INLINE Term spin_pf_sel_sh_step(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, Term r3, u32 r4, u32 r5);
INLINE Term spin_U32_min(Env e, THR Term* o, u32 r0, u32 r1);
INLINE Term spin_pf_core_sel(Env e, THR Term* o, u32 r0, u32 r1, u32 r2);
INLINE Term spin_pf_core_put_num(Env e, THR Term* o, u32 r0, Term r1);
DFAR Term spin_pf_num_bitlen64(Env e, THR Term* o, u32 r0, u32 r1);
INLINE Term spin_pf_num_ln_ratio_norm(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7);
INLINE Term spin_Bool_and(Env e, THR Term* o, u32 r0, u32 r1);
INLINE Term spin_pf_num_ani_x_w(Env e, THR Term* o, u32 r0, u32 r1);
INLINE Term spin_pf_core_put_entry(Env e, THR Term* o, u32 r0, u32 r1, Term r2);
INLINE Term spin_pf_core_is_swap(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, Term r6, u32 r7, u32 r8, u32 r9, u32 r10);
INLINE Term spin_pf_core_sn_mode(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, u32 r9, Term r10, Term r11, Term r12, Term r13, Term r14, Term r15);
INLINE Term spin_pf_core_rh_k(Env e, THR Term* o, u32 r0, Term r1, u32 r2, u32 r3, u32 r4, Term r5);
INLINE Term spin_pf_num_fmix64(Env e, THR Term* o, u32 r0, u32 r1);
INLINE Term spin_pf_num_xor64(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3);
INLINE Term spin_pf_core_rg3(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, Term r3, u32 r4);
INLINE Term spin_pf_sel_sh_go(Env e, THR Term* o, Term r0, u32 r1, u32 r2, u32 r3, Term r4, u32 r5, u32 r6);
INLINE Term spin_pf_sel_sh_fin(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, Term r6, u32 r7, u32 r8);
INLINE Term spin_pf_num_mul32(Env e, THR Term* o, u32 r0, u32 r1);
INLINE Term spin_pf_num_eq64(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3);
INLINE Term spin_pf_sel_ts_ins(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, Term r6);
INLINE Term spin_pf_num_ln_ratio(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3);
INLINE Term spin_pf_num_div3_small(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3);
INLINE Term spin_pf_num_ani_of(Env e, THR Term* o, u32 r0, u32 r1, u32 r2);
INLINE Term spin_pf_num_ani_ge(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6);
INLINE Term spin_pf_num_ani_x(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3);
INLINE Term spin_pf_core_fr_keep(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, Term r6);
INLINE Term spin_pf_core_is_cmp(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, Term r5, u32 r6, u32 r7, u32 r8, u32 r9);
INLINE Term spin_pf_core_uc_if(Env e, THR Term* o, u32 r0, u32 r1, Term r2);
INLINE Term spin_pf_core_rowblk(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5);
INLINE Term spin_pf_core_sn_blk(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, Term r8, Term r9, Term r10, Term r11, Term r12, Term r13, u32 r14);
INLINE Term spin_pf_core_sn_set(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, Term r5, Term r6, Term r7, Term r8, Term r9, Term r10, u32 r11, u32 r12, u32 r13, u32 r14, u32 r15, u32 r16);
INLINE Term spin_pf_core_rh_rd(Env e, THR Term* o, Term r0, u32 r1, u32 r2, Term r3, u32 r4);
INLINE Term spin_pf_num_minhash_fin(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3);
INLINE Term spin_pf_core_rg2(Env e, THR Term* o, u32 r0, u32 r1, Term r2, u32 r3);
INLINE Term spin_pf_sel_ts_keep(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, Term r7);
INLINE Term spin_pf_sel_eo_r(Env e, THR Term* o, Term r0, u32 r1, Term r2, u32 r3, u32 r4, u32 r5, u32 r6);
INLINE Term spin_pf_core_fp_k(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5);
INLINE Term spin_pf_num_ani(Env e, THR Term* o, u32 r0, u32 r1, u32 r2);
INLINE Term spin_pf_core_fr_ani(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, u32 r9, u32 r10, u32 r11, u32 r12, Term r13);
INLINE Term spin_pf_core_is_b(Env e, THR Term* o, u32 r0, Term r1, u32 r2, u32 r3, u32 r4, u32 r5);
INLINE Term spin_pf_core_sn_new(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, u32 r9, u32 r10, u32 r11, u32 r12, Term r13, Term r14, Term r15, Term r16, Term r17, Term r18);
INLINE Term spin_pf_core_hp_empty(Env e, THR Term* o, u32 r0, Term r1, u32 r2, u32 r3, u32 r4, u32 r5);
INLINE Term spin_pf_core_rh_step(Env e, THR Term* o, Term r0, Term r1, u32 r2, u32 r3);
INLINE Term spin_pf_core_put_at(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, Term r4, Term r5, u32 r6);
INLINE Term spin_pf_num_rotl31(Env e, THR Term* o, u32 r0, u32 r1);
INLINE Term spin_pf_num_minhash_mid(Env e, THR Term* o, u32 r0, u32 r1, u32 r2);
INLINE Term spin_pf_core_rg1(Env e, THR Term* o, u32 r0, Term r1, u32 r2);
INLINE Term spin_pf_sel_ts_full(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, Term r7, u32 r8, u32 r9, u32 r10, u32 r11);
INLINE Term spin_pf_sel_rw_fin(Env e, THR Term* o, Term r0, u32 r1, Term r2, u32 r3);
INLINE Term spin_pf_sel_eo_step(Env e, THR Term* o, Term r0, Term r1, u32 r2);
INLINE Term spin_pf_core_fr_u(Env e, THR Term* o, Term r0, Term r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, u32 r9, u32 r10, u32 r11, Term r12, u32 r13);
INLINE Term spin_pf_core_mix(Env e, THR Term* o, u32 r0, u32 r1);
INLINE Term spin_pf_core_sub_of(Env e, THR Term* o, u32 r0, u32 r1, u32 r2);
INLINE Term spin_pf_core_sc_5(Env e, THR Term* o, Term r0, Term r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, Term r8, u32 r9);
INLINE Term spin_pf_core_is_step(Env e, THR Term* o, Term r0, u32 r1, u32 r2);
INLINE Term spin_pf_core_sn_3(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, Term r6, Term r7, Term r8, Term r9, Term r10, u32 r11, u32 r12, u32 r13, u32 r14, u32 r15, u32 r16, u32 r17, u32 r18, Term r19, u32 r20);
INLINE Term spin_pf_core_hp_hit(Env e, THR Term* o, u32 r0, u32 r1, Term r2, u32 r3, u32 r4, u32 r5, u32 r6);
INLINE Term spin_pf_core_shl(Env e, THR Term* o, u32 r0, u32 r1);
INLINE Term spin_pf_core_rh_go(Env e, THR Term* o, Term r0, Term r1, Term r2, u32 r3, u32 r4);
INLINE Term spin_pf_core_rh_tab(Env e, THR Term* o, Term r0, Term r1, u32 r2, u32 r3);
INLINE Term spin_pf_core_sample_ok(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, u32 r9, u32 r10, u32 r11, u32 r12, u32 r13, u32 r14, u32 r15);
INLINE Term spin_pf_core_act_fill(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, Term r4, Term r5, u32 r6);
INLINE Term spin_pf_num_minhash(Env e, THR Term* o, u32 r0, u32 r1, u32 r2);
INLINE Term spin_pf_sel_rw_e(Env e, THR Term* o, Term r0, u32 r1, u32 r2, u32 r3, Term r4, u32 r5, u32 r6, u32 r7, u32 r8);
INLINE Term spin_pf_sel_eo_go(Env e, THR Term* o, Term r0, Term r1, Term r2, u32 r3);
INLINE Term spin_pf_sel_ro_of(Env e, THR Term* o, Term r0, Term r1, Term r2, u32 r3);
INLINE Term spin_pf_core_fp_mink(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5);
INLINE Term spin_pf_core_fr_c(Env e, THR Term* o, u32 r0, Term r1, Term r2, Term r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, u32 r9, u32 r10, u32 r11, u32 r12, u32 r13);
INLINE Term spin_pf_core_ge_2(Env e, THR Term* o, Term r0, u32 r1, u32 r2, u32 r3, u32 r4, Term r5, u32 r6);
INLINE Term spin_pf_core_sc_4(Env e, THR Term* o, Term r0, Term r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, Term r8, u32 r9);
INLINE Term spin_pf_core_ins_go(Env e, THR Term* o, Term r0, Term r1, u32 r2, u32 r3);
INLINE Term spin_pf_core_is_fin(Env e, THR Term* o, Term r0, u32 r1, u32 r2);
INLINE Term spin_pf_core_sn_2(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, Term r6, Term r7, Term r8, Term r9, Term r10, u32 r11, u32 r12, u32 r13, u32 r14, u32 r15, u32 r16, u32 r17, Term r18, u32 r19);
INLINE Term spin_pf_core_split_go(Env e, THR Term* o, Term r0, u32 r1, u32 r2, u32 r3, u32 r4, Term r5, Term r6, Term r7);
INLINE Term spin_pf_core_split_fin(Env e, THR Term* o, u32 r0, u32 r1, Term r2, Term r3, Term r4);
INLINE Term spin_pf_core_hp_rd(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, Term r4, u32 r5);
INLINE Term spin_pf_core_shr(Env e, THR Term* o, u32 r0, u32 r1);
INLINE Term spin_pf_core_ht_grow(Env e, THR Term* o, u32 r0, u32 r1, Term r2);
INLINE Term spin_pf_core_act_count(Env e, THR Term* o, u32 r0, u32 r1, Term r2, Term r3, u32 r4);
INLINE Term spin_pf_core_act_fill_in(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, u32 r9, u32 r10, u32 r11, u32 r12, u32 r13, u32 r14, u32 r15, u32 r16, u32 r17, Term r18, Term r19, u32 r20);
INLINE Term spin_pf_sel_rw_step(Env e, THR Term* o, u32 r0, Term r1, Term r2, u32 r3, u32 r4);
INLINE Term spin_pf_core_rs_go(Env e, THR Term* o, Term r0, u32 r1, u32 r2, Term r3);
INLINE Term spin_pf_sel_row_sorted(Env e, THR Term* o, Term r0, u32 r1, Term r2);
INLINE Term spin_pf_core_dig(Env e, THR Term* o, u32 r0, u32 r1);
INLINE Term spin_pf_core_rs_p(Env e, THR Term* o, Term r0, Term r1, u32 r2, u32 r3, u32 r4, u32 r5, Term r6, u32 r7);
INLINE Term spin_pf_core_fr_v(Env e, THR Term* o, Term r0, Term r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, u32 r9, u32 r10, Term r11, u32 r12);
INLINE Term spin_pf_core_ge_s(Env e, THR Term* o, Term r0, u32 r1, u32 r2, u32 r3, u32 r4, Term r5, u32 r6);
INLINE Term spin_pf_core_sc_3(Env e, THR Term* o, Term r0, Term r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, Term r7, u32 r8);
INLINE Term spin_pf_core_sn_1(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, Term r6, Term r7, Term r8, Term r9, Term r10, u32 r11, u32 r12, u32 r13, u32 r14, u32 r15, u32 r16, Term r17, u32 r18);
INLINE Term spin_Bool_pick(Env e, THR Term* o, u32 r0, Term r1, Term r2);
INLINE Term spin_pf_fasta_depth(Env e, THR Term* o, u32 r0);
INLINE Term spin_pf_core_arr_new(Env e, THR Term* o, u32 r0);
INLINE Term spin_pf_core_sn_go(Env e, THR Term* o, Term r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, Term r7, Term r8, Term r9, Term r10, Term r11, Term r12, u32 r13, u32 r14, u32 r15, u32 r16, u32 r17, u32 r18);
INLINE Term spin_pf_core_gt_split(Env e, THR Term* o, u32 r0, Term r1, Term r2, Term r3, Term r4, Term r5, Term r6, u32 r7, u32 r8, u32 r9, u32 r10, u32 r11, u32 r12);
INLINE Term spin_pf_core_h_slot(Env e, THR Term* o, u32 r0, u32 r1);
INLINE Term spin_pf_core_hp_go(Env e, THR Term* o, Term r0, u32 r1, Term r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7);
INLINE Term spin_pf_core_ht_chk(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, Term r3);
INLINE Term spin_pf_core_top_bits(Env e, THR Term* o, u32 r0, u32 r1);
INLINE Term spin_pf_core_act_k(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, u32 r9, u32 r10, u32 r11, u32 r12, u32 r13, u32 r14, u32 r15, u32 r16, u32 r17, u32 r18, u32 r19, Term r20, Term r21, u32 r22);
INLINE Term spin_pf_sel_rw_go(Env e, THR Term* o, Term r0, u32 r1, Term r2, Term r3, u32 r4, u32 r5);
INLINE Term spin_pf_sel_row_done(Env e, THR Term* o, Term r0, Term r1, u32 r2, u32 r3);
INLINE Term spin_pf_core_rs_v(Env e, THR Term* o, Term r0, Term r1, u32 r2, u32 r3, u32 r4, Term r5, u32 r6);
INLINE Term spin_pf_core_fr_in(Env e, THR Term* o, u32 r0, Term r1, Term r2, Term r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, u32 r9, u32 r10, u32 r11, u32 r12, u32 r13);
INLINE Term spin_pf_core_ge_lo(Env e, THR Term* o, Term r0, u32 r1, u32 r2, u32 r3, Term r4, u32 r5);
INLINE Term spin_pf_core_sc_2(Env e, THR Term* o, Term r0, Term r1, u32 r2, u32 r3, u32 r4, u32 r5, Term r6, u32 r7);
INLINE Term spin_pf_core_sb_r(Env e, THR Term* o, Term r0, u32 r1, u32 r2, Term r3, u32 r4);
INLINE Term spin_pf_core_sn_step(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, Term r6, Term r7, Term r8, Term r9, Term r10, Term r11, u32 r12, u32 r13, u32 r14, u32 r15, u32 r16, u32 r17);
INLINE Term spin_pf_core_prefix(Env e, THR Term* o, u32 r0, Term r1);
INLINE Term spin_pf_core_gt_pass2(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, Term r8, Term r9, Term r10, u32 r11);
INLINE Term spin_pf_core_ht_added(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, Term r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8);
INLINE Term spin_pf_core_act(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, u32 r9, u32 r10, u32 r11, u32 r12, u32 r13, u32 r14, u32 r15, Term r16, Term r17, u32 r18);
INLINE Term spin_pf_sel_row_select(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, Term r3, Term r4);
INLINE Term spin_pf_sel_ra_fin(Env e, THR Term* o, Term r0, Term r1, Term r2, u32 r3, Term r4, Term r5, Term r6);
INLINE Term spin_pf_core_hx_v(Env e, THR Term* o, Term r0, u32 r1, u32 r2, u32 r3, Term r4, u32 r5);
INLINE Term spin_pf_core_rs_k(Env e, THR Term* o, Term r0, Term r1, u32 r2, u32 r3, Term r4, u32 r5);
INLINE Term spin_pf_core_fr_k(Env e, THR Term* o, Term r0, Term r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, u32 r9, u32 r10, Term r11, u32 r12);
INLINE Term spin_pf_core_ge_1(Env e, THR Term* o, Term r0, u32 r1, u32 r2, u32 r3, Term r4, u32 r5);
INLINE Term spin_pf_core_sc_1(Env e, THR Term* o, Term r0, Term r1, u32 r2, u32 r3, u32 r4, Term r5, u32 r6);
INLINE Term spin_pf_core_sb_step(Env e, THR Term* o, Term r0, Term r1, u32 r2, u32 r3);
INLINE Term spin_pf_core_gt_pass1(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, Term r8, Term r9, Term r10, Term r11, Term r12, Term r13, u32 r14, u32 r15, u32 r16, u32 r17, u32 r18, u32 r19);
INLINE Term spin_pf_core_ht_add(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, Term r4);
INLINE Term spin_pf_core_act_if(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, u32 r9, u32 r10, u32 r11, u32 r12, u32 r13, u32 r14, u32 r15, u32 r16, Term r17, Term r18, u32 r19);
INLINE Term spin_pf_sel_ra_swap(Env e, THR Term* o, Term r0, Term r1, Term r2, Term r3, u32 r4, u32 r5, u32 r6, Term r7, u32 r8);
INLINE Term spin_pf_core_hx_k(Env e, THR Term* o, u32 r0, Term r1, u32 r2, u32 r3, u32 r4, Term r5);
INLINE Term spin_pf_core_rc_r(Env e, THR Term* o, Term r0, u32 r1, u32 r2, Term r3, u32 r4);
INLINE Term spin_pf_core_rs_step(Env e, THR Term* o, u32 r0, Term r1, Term r2, Term r3, u32 r4);
INLINE Term spin_pf_core_fr_go(Env e, THR Term* o, Term r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, u32 r9, Term r10, Term r11, Term r12, u32 r13);
INLINE Term spin_pf_core_fo_fin(Env e, THR Term* o, Term r0, u32 r1, u32 r2, Term r3, Term r4, Term r5, u32 r6);
INLINE Term spin_pf_core_ge_step(Env e, THR Term* o, Term r0, Term r1, u32 r2, u32 r3, u32 r4);
INLINE Term spin_pf_core_cc_r(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, Term r3, Term r4, u32 r5);
INLINE Term spin_pf_core_sc_step(Env e, THR Term* o, u32 r0, u32 r1, Term r2, Term r3, Term r4, u32 r5);
INLINE Term spin_pf_core_sb_go(Env e, THR Term* o, Term r0, Term r1, Term r2, u32 r3, u32 r4);
INLINE Term spin_pf_core_sb_fin(Env e, THR Term* o, Term r0, Term r1, u32 r2, u32 r3);
INLINE Term spin_pf_core_gt_sorted(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, Term r8);
INLINE Term spin_pf_core_ap_r(Env e, THR Term* o, u32 r0, u32 r1, Term r2, u32 r3, Term r4, u32 r5);
INLINE Term spin_pf_fasta_copy(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, Term r3, Term r4);
INLINE Term spin_pf_core_split_c(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, Term r5, Term r6, Term r7, Term r8);
INLINE Term spin_pf_core_ext_word(Env e, THR Term* o, Term r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, u32 r9, u32 r10, u32 r11, u32 r12, u32 r13, u32 r14, u32 r15, u32 r16, u32 r17, u32 r18, u32 r19, u32 r20, u32 r21, u32 r22, u32 r23, u32 r24, u32 r25, Term r26, Term r27, u32 r28);
INLINE Term spin_pf_sel_se_put(Env e, THR Term* o, Term r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, Term r6, u32 r7);
INLINE Term spin_pf_sel_ra_1(Env e, THR Term* o, Term r0, Term r1, Term r2, Term r3, u32 r4, u32 r5, Term r6, u32 r7);
INLINE Term spin_pf_core_hx_rd(Env e, THR Term* o, Term r0, u32 r1, u32 r2, Term r3, u32 r4);
INLINE Term spin_pf_core_rc_step(Env e, THR Term* o, u32 r0, Term r1, Term r2, u32 r3);
INLINE Term spin_pf_core_rs2_go(Env e, THR Term* o, Term r0, u32 r1, Term r2, Term r3, Term r4, u32 r5);
INLINE Term spin_pf_core_rs_fin(Env e, THR Term* o, Term r0, Term r1, Term r2, u32 r3);
INLINE Term spin_pf_core_fo_r(Env e, THR Term* o, Term r0, Term r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, u32 r9, u32 r10, u32 r11, Term r12, u32 r13);
INLINE Term spin_pf_core_ge_go(Env e, THR Term* o, Term r0, Term r1, Term r2, u32 r3, u32 r4, u32 r5);
INLINE Term spin_pf_core_ge_fin(Env e, THR Term* o, Term r0, Term r1, u32 r2, u32 r3, u32 r4);
INLINE Term spin_pf_core_cc_step(Env e, THR Term* o, u32 r0, u32 r1, Term r2, Term r3, u32 r4);
INLINE Term spin_pf_core_sc_go(Env e, THR Term* o, Term r0, u32 r1, u32 r2, Term r3, Term r4, Term r5, u32 r6);
INLINE Term spin_pf_core_gt_scattered(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, Term r9, Term r10, Term r11, u32 r12);
INLINE Term spin_pf_core_ap_step(Env e, THR Term* o, Term r0, u32 r1, u32 r2, Term r3, u32 r4);
INLINE Term spin_pf_core_ad_r(Env e, THR Term* o, Term r0, u32 r1, Term r2, u32 r3);
INLINE Term spin_String_reverse_go(Env e, THR Term* o, Term r0, Term r1);
INLINE Term spin_pf_fasta_drop_cr_if(Env e, THR Term* o, u32 r0, u32 r1, Term r2);
INLINE Term spin_pf_fasta_seg_reverse(Env e, THR Term* o, Term r0, Term r1);
INLINE Term spin_pf_fasta_bytes_reverse(Env e, THR Term* o, Term r0, Term r1);
INLINE Term spin_pf_core_split_r(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, Term r4, Term r5, Term r6, u32 r7);
INLINE Term spin_pf_core_ext_seg(Env e, THR Term* o, Term r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, u32 r9, u32 r10, u32 r11, u32 r12, u32 r13, u32 r14, u32 r15, u32 r16, u32 r17, u32 r18, u32 r19, u32 r20, u32 r21, u32 r22, u32 r23, u32 r24, u32 r25, u32 r26, Term r27, Term r28, u32 r29, Term r30, u32 r31);
INLINE Term spin_pf_sel_se_add(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, Term r5, Term r6);
INLINE Term spin_pf_sel_ra_step(Env e, THR Term* o, u32 r0, Term r1, Term r2, Term r3, Term r4, Term r5, u32 r6);
INLINE Term spin_pf_core_hx_step(Env e, THR Term* o, Term r0, Term r1, u32 r2, u32 r3);
INLINE Term spin_pf_core_rc_go(Env e, THR Term* o, Term r0, u32 r1, Term r2, Term r3, u32 r4);
INLINE Term spin_pf_core_rx_counted(Env e, THR Term* o, u32 r0, u32 r1, Term r2, Term r3, Term r4, u32 r5);
INLINE Term spin_pf_core_fo_step(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, Term r8, Term r9, Term r10, u32 r11, u32 r12);
INLINE Term spin_pf_core_gather_blk(Env e, THR Term* o, u32 r0, u32 r1, Term r2, Term r3, u32 r4);
INLINE Term spin_U32_max(Env e, THR Term* o, u32 r0, u32 r1);
INLINE Term spin_pf_core_cc_go(Env e, THR Term* o, Term r0, u32 r1, u32 r2, Term r3, Term r4, u32 r5);
INLINE Term spin_pf_core_gt_counted(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, u32 r9, Term r10, Term r11, u32 r12);
INLINE Term spin_pf_core_ap_go(Env e, THR Term* o, Term r0, Term r1, u32 r2, u32 r3, Term r4, u32 r5);
INLINE Term spin_pf_core_ap_fin(Env e, THR Term* o, Term r0, u32 r1, u32 r2, Term r3, u32 r4);
INLINE Term spin_pf_core_ad_step(Env e, THR Term* o, Term r0, Term r1, u32 r2);
INLINE Term spin_String_reverse(Env e, THR Term* o, Term r0);
INLINE Term spin_pf_fasta_drop_cr(Env e, THR Term* o, Term r0);
INLINE Term spin_pf_fasta_push_full(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, Term r3, Term r4, u32 r5, u32 r6, Term r7, u32 r8, u32 r9, Term r10, Term r11, u32 r12);
INLINE Term spin_pf_fasta_shr(Env e, THR Term* o, u32 r0, u32 r1);
INLINE Term spin_pf_fasta_sel(Env e, THR Term* o, u32 r0, u32 r1, u32 r2);
INLINE Term spin_pf_fasta_seg_keep(Env e, THR Term* o, u32 r0, u32 r1, Term r2, Term r3, u32 r4, u32 r5, Term r6, u32 r7, u32 r8, Term r9, Term r10, u32 r11);
INLINE Term spin_pf_fasta_finish_copy(Env e, THR Term* o, u32 r0, Term r1, u32 r2, Term r3, u32 r4, u32 r5, Term r6, Term r7, u32 r8, Term r9, Term r10);
INLINE Term spin_pf_core_split_step(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, Term r4, Term r5, Term r6);
INLINE Term spin_pf_core_blks_rev(Env e, THR Term* o, Term r0, Term r1);
INLINE Term spin_pf_core_seg_run(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, u32 r9, u32 r10, u32 r11, u32 r12, u32 r13, u32 r14, u32 r15, Term r16, Term r17, Term r18, u32 r19);
INLINE Term spin_pf_sel_sc_row(Env e, THR Term* o, Term r0, u32 r1, Term r2, Term r3);
INLINE Term spin_pf_sel_ra_go(Env e, THR Term* o, Term r0, u32 r1, Term r2, Term r3, Term r4, Term r5, Term r6, u32 r7);
INLINE Term spin_pf_sel_ra_rows(Env e, THR Term* o, Term r0, Term r1, Term r2, Term r3, Term r4, u32 r5);
INLINE Term spin_pf_core_bump_at(Env e, THR Term* o, u32 r0, u32 r1, Term r2, u32 r3);
INLINE Term spin_pf_core_pf_r(Env e, THR Term* o, u32 r0, u32 r1, Term r2, u32 r3);
INLINE Term spin_pf_core_hx_go(Env e, THR Term* o, Term r0, Term r1, Term r2, u32 r3, u32 r4);
INLINE Term spin_pf_core_hx_e(Env e, THR Term* o, Term r0, Term r1, u32 r2, u32 r3);
INLINE Term spin_pf_core_rx_pass(Env e, THR Term* o, u32 r0, u32 r1, Term r2, Term r3);
INLINE Term spin_pf_core_ef_e(Env e, THR Term* o, Term r0, Term r1);
INLINE Term spin_pf_core_fo_go(Env e, THR Term* o, Term r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, Term r9, Term r10, Term r11, u32 r12, u32 r13);
INLINE Term spin_pf_core_fo_rows(Env e, THR Term* o, Term r0, Term r1, Term r2, u32 r3, u32 r4);
INLINE Term spin_pf_core_gq_cons(Env e, THR Term* o, u32 r0, u32 r1, Term r2, u32 r3, Term r4, Term r5);
INLINE Term spin_pf_core_gather(Env e, THR Term* o, Term r0, Term r1, u32 r2);
INLINE Term spin_pf_core_gt_gathered(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, Term r9, u32 r10);
INLINE Term spin_pf_core_ap_blks(Env e, THR Term* o, Term r0, u32 r1, u32 r2, Term r3);
INLINE Term spin_pf_core_dt_join(Env e, THR Term* o, Term r0, Term r1);
INLINE Term spin_pf_core_ad_go(Env e, THR Term* o, Term r0, Term r1, Term r2, u32 r3);
INLINE Term spin_pf_core_ad_fin(Env e, THR Term* o, Term r0, Term r1, u32 r2);
INLINE Term spin_pf_num_zeros(Env e, THR Term* o, Term r0, Term r1);
INLINE Term spin_pf_num_str_split(Env e, THR Term* o, Term r0, Term r1, Term r2);
INLINE Term spin_pf_fasta_set_mode(Env e, THR Term* o, u32 r0, u32 r1, Term r2, Term r3, u32 r4, u32 r5, u32 r6, Term r7, u32 r8, u32 r9, Term r10, Term r11, u32 r12);
INLINE Term spin_pf_fasta_name_end(Env e, THR Term* o, u32 r0, Term r1, Term r2, u32 r3, u32 r4, u32 r5, Term r6, u32 r7, u32 r8, Term r9, Term r10, u32 r11);
INLINE Term spin_pf_fasta_name_push(Env e, THR Term* o, u32 r0, u32 r1, Term r2, Term r3, u32 r4, u32 r5, u32 r6, Term r7, u32 r8, u32 r9, Term r10, Term r11, u32 r12);
INLINE Term spin_pf_fasta_push_base(Env e, THR Term* o, u32 r0, u32 r1, Term r2, Term r3, u32 r4, u32 r5, u32 r6, Term r7, u32 r8, u32 r9, Term r10, Term r11, u32 r12);
INLINE Term spin_pf_fasta_seg_close(Env e, THR Term* o, u32 r0, Term r1, Term r2, u32 r3, u32 r4, u32 r5, Term r6, u32 r7, u32 r8, Term r9, Term r10, u32 r11);
INLINE Term spin_pf_fasta_bump_len(Env e, THR Term* o, u32 r0, Term r1, Term r2, u32 r3, u32 r4, u32 r5, Term r6, u32 r7, u32 r8, Term r9, Term r10, u32 r11);
INLINE Term spin_pf_fasta_finish(Env e, THR Term* o, u32 r0, Term r1, Term r2, u32 r3, u32 r4, u32 r5, Term r6, u32 r7, u32 r8, Term r9, Term r10, u32 r11);
INLINE Term spin_pf_fasta_finish_closed(Env e, THR Term* o, u32 r0, Term r1, Term r2, u32 r3, u32 r4, u32 r5, Term r6, u32 r7, u32 r8, Term r9, Term r10, u32 r11);
INLINE Term spin_pf_fasta_drop(Env e, THR Term* o, Term r0, Term r1);
INLINE Term spin_pf_fasta_sel_list(Env e, THR Term* o, u32 r0, Term r1, Term r2);
INLINE Term spin_pf_fasta_piece(Env e, THR Term* o, u32 r0, u32 r1, Term r2);
INLINE Term spin_pf_fasta_piece_all(Env e, THR Term* o, u32 r0, Term r1);
INLINE Term spin_pf_core_sl_rev(Env e, THR Term* o, Term r0, Term r1);
INLINE Term spin_pf_core_ext_segs(Env e, THR Term* o, Term r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, u32 r9, u32 r10, u32 r11, u32 r12, u32 r13, u32 r14, Term r15, Term r16, Term r17, u32 r18);
INLINE Term spin_pf_core_sw_done(Env e, THR Term* o, Term r0, Term r1, Term r2, Term r3, Term r4, Term r5, u32 r6);
INLINE Term spin_pf_sel_sc_rows(Env e, THR Term* o, Term r0, u32 r1, Term r2, Term r3);
INLINE Term spin_pf_sel_sel_scattered(Env e, THR Term* o, u32 r0, u32 r1, Term r2, Term r3, Term r4);
INLINE Term spin_pf_core_pf_step(Env e, THR Term* o, Term r0, u32 r1, u32 r2);
INLINE Term spin_pf_fasta_copy_go(Env e, THR Term* o, Term r0, u32 r1, u32 r2, Term r3, Term r4, u32 r5);
INLINE Term spin_pf_core_ht_records(Env e, THR Term* o, u32 r0, u32 r1, Term r2);
INLINE Term spin_pf_core_rx_sort(Env e, THR Term* o, u32 r0, Term r1);
INLINE Term spin_pf_core_block_sorted(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, Term r4, Term r5, u32 r6, u32 r7, u32 r8, u32 r9, u32 r10, u32 r11);
INLINE Term spin_pf_core_group_task(Env e, THR Term* o, u32 r0, Term r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, u32 r9);
INLINE Term spin_pf_core_got_join(Env e, THR Term* o, Term r0, Term r1);
INLINE Term spin_pf_core_arr_add(Env e, THR Term* o, u32 r0, Term r1, Term r2);
INLINE Term spin_pf_num_shr(Env e, THR Term* o, u32 r0, u32 r1);
INLINE Term spin_pf_num_shl(Env e, THR Term* o, u32 r0, u32 r1);
INLINE Term spin_pf_num_w2sel(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4);
INLINE Term spin_pf_fasta_class_of(Env e, THR Term* o, u32 r0);
INLINE Term spin_pf_fasta_step_seq(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, Term r5, Term r6, u32 r7, u32 r8, u32 r9, Term r10, u32 r11, u32 r12, Term r13, Term r14, u32 r15);
INLINE Term spin_pf_fasta_step_name(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, Term r4, Term r5, u32 r6, u32 r7, u32 r8, Term r9, u32 r10, u32 r11, Term r12, Term r13, u32 r14);
INLINE Term spin_pf_fasta_step_if(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, Term r3, Term r4, u32 r5, u32 r6, u32 r7, Term r8, u32 r9, u32 r10, Term r11, Term r12, u32 r13);
INLINE Term spin_pf_fasta_splits(Env e, THR Term* o, Term r0, u32 r1, u32 r2, u32 r3, u32 r4);
INLINE Term spin_pf_core_cs_r(Env e, THR Term* o, u32 r0, Term r1, u32 r2, Term r3, u32 r4);
INLINE Term spin_pf_core_sw_go(Env e, THR Term* o, Term r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, u32 r9, u32 r10, u32 r11, u32 r12, u32 r13, u32 r14, Term r15, Term r16, Term r17, Term r18, u32 r19);
INLINE Term spin_pf_core_leaf_filled(Env e, THR Term* o, u32 r0, u32 r1, Term r2, u32 r3, Term r4, Term r5, Term r6, Term r7, u32 r8);
INLINE Term spin_pf_core_sw_step(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, u32 r9, u32 r10, u32 r11, u32 r12, u32 r13, Term r14, Term r15, Term r16, Term r17, u32 r18);
INLINE Term spin_pf_sel_sel_copied(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, Term r3, Term r4, Term r5);
INLINE Term spin_pf_sel_cnt_row(Env e, THR Term* o, Term r0, u32 r1, Term r2);
INLINE Term spin_pf_core_pf_go(Env e, THR Term* o, Term r0, Term r1, u32 r2, u32 r3);
INLINE Term spin_pf_core_pf_fin(Env e, THR Term* o, Term r0, u32 r1, u32 r2);
INLINE Term spin_put(Env e, THR Term* o, Term r0, Term r1);
INLINE Term spin_pf_core_block_rows(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, Term r5, Term r6, u32 r7, u32 r8, u32 r9, u32 r10, u32 r11, u32 r12);
INLINE Term spin_pf_core_rt_join(Env e, THR Term* o, Term r0, Term r1);
INLINE Term spin_pf_num_ds_digit_k(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, Term r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8);
INLINE Term spin_pf_num_w3shl1(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3);
INLINE Term spin_pf_num_shr64(Env e, THR Term* o, u32 r0, u32 r1, u32 r2);
INLINE Term spin_pf_fasta_table_go(Env e, THR Term* o, Term r0, u32 r1, Term r2);
INLINE Term spin_pf_fasta_step_mode(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, Term r6, Term r7, u32 r8, u32 r9, u32 r10, Term r11, u32 r12, u32 r13, Term r14, Term r15, u32 r16);
INLINE Term spin_pf_fasta_final_if(Env e, THR Term* o, u32 r0, u32 r1, Term r2, Term r3, u32 r4, u32 r5, u32 r6, Term r7, u32 r8, u32 r9, Term r10, Term r11, u32 r12);
INLINE Term spin_pf_fasta_co_join(Env e, THR Term* o, Term r0, Term r1);
INLINE Term spin_pf_core_sl_take(Env e, THR Term* o, Term r0, Term r1, Term r2);
INLINE Term spin_pf_core_leaf_counted(Env e, THR Term* o, u32 r0, u32 r1, Term r2, Term r3, Term r4, Term r5, u32 r6);
INLINE Term spin_pf_core_cfg_p(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, u32 r9, u32 r10, u32 r11, u32 r12);
INLINE Term spin_pf_core_cs_go(Env e, THR Term* o, Term r0, u32 r1, u32 r2, Term r3, Term r4, u32 r5);
INLINE Term spin_pf_core_leaf_fill(Env e, THR Term* o, u32 r0, u32 r1, Term r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, u32 r9, u32 r10, u32 r11, u32 r12, u32 r13, u32 r14, u32 r15, u32 r16, Term r17, Term r18, u32 r19);
INLINE Term spin_pf_sel_cnt_rows(Env e, THR Term* o, Term r0, u32 r1, Term r2);
INLINE Term spin_pf_sel_sel_total(Env e, THR Term* o, u32 r0, u32 r1, Term r2, Term r3, u32 r4);
INLINE Term spin_rows_rev(Env e, THR Term* o, Term r0, Term r1);
INLINE Term spin_pf_core_bound(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5);
INLINE Term spin_pf_core_cfg_pass(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, u32 r9, u32 r10, u32 r11, u32 r12, u32 r13);
INLINE Term spin_log_if(Env e, THR Term* o, u32 r0, Term r1);
INLINE Term spin_IO_die(Env e, THR Term* o, u32 r0, Term r1, Term r2);
INLINE Term spin_rev_onto(Env e, THR Term* o, Term r0, Term r1);
INLINE Term spin_pf_num_ds_digit(Env e, THR Term* o, u32 r0, u32 r1, Term r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7);
INLINE Term spin_pf_num_ds_dot(Env e, THR Term* o, u32 r0, Term r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6);
INLINE Term spin_pf_num_ds_e(Env e, THR Term* o, u32 r0, Term r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6);
INLINE Term spin_pf_num_ds_sign(Env e, THR Term* o, u32 r0, u32 r1, Term r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7);
INLINE Term spin_pf_num_ds_bad(Env e, THR Term* o, u32 r0, Term r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6);
INLINE Term spin_pf_num_pow10(Env e, THR Term* o, Term r0, u32 r1, u32 r2);
INLINE Term spin_pf_num_bitdiv_step(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7);
INLINE Term spin_pf_num_fth_go(Env e, THR Term* o, Term r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, u32 r9);
INLINE Term spin_pf_num_fth_round(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8);
INLINE Term spin_pf_fasta_shl(Env e, THR Term* o, u32 r0, u32 r1);
INLINE Term spin_pf_fasta_table(Env e, THR Term* o);
INLINE Term spin_pf_fasta_get_mode(Env e, THR Term* o, u32 r0, Term r1, Term r2, u32 r3, u32 r4, u32 r5, Term r6, u32 r7, u32 r8, Term r9, Term r10, u32 r11);
INLINE Term spin_pf_fasta_step_at(Env e, THR Term* o, u32 r0, u32 r1, Term r2, Term r3, u32 r4, u32 r5, u32 r6, Term r7, u32 r8, u32 r9, Term r10, Term r11, u32 r12, u32 r13, Term r14, u32 r15);
INLINE Term spin_pf_fasta_chunk_pair(Env e, THR Term* o, u32 r0, Term r1, Term r2, u32 r3, u32 r4, u32 r5, Term r6, u32 r7, u32 r8, Term r9, Term r10, u32 r11, Term r12);
INLINE Term spin_pf_fasta_final_m(Env e, THR Term* o, u32 r0, Term r1, Term r2, u32 r3, u32 r4, u32 r5, Term r6, u32 r7, u32 r8, Term r9, Term r10, u32 r11, u32 r12);
INLINE Term spin_pf_fasta_pc_of(Env e, THR Term* o, u32 r0, Term r1, Term r2, u32 r3, u32 r4, u32 r5, Term r6, u32 r7, u32 r8, Term r9, Term r10, u32 r11);
INLINE Term spin_pf_core_leaf_pass(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, Term r3, Term r4, u32 r5, u32 r6, u32 r7, u32 r8, u32 r9, u32 r10, u32 r11, u32 r12, u32 r13, u32 r14, u32 r15, u32 r16, u32 r17, u32 r18, u32 r19, u32 r20);
INLINE Term spin_pf_core_pr_join(Env e, THR Term* o, Term r0, Term r1, Term r2, Term r3);
INLINE Term spin_pf_sel_select(Env e, THR Term* o, u32 r0, u32 r1, Term r2);
INLINE Term spin_close_wf(Env e, THR Term* o, Term r0, Term r1);
INLINE Term spin_pf_core_rb_make(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3);
INLINE Term spin_run_maxs(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, u32 r9, u32 r10, u32 r11, u32 r12, u32 r13, u32 r14, u32 r15, u32 r16, u32 r17, u32 r18, u32 r19, u32 r20, u32 r21, u32 r22, u32 r23);
INLINE Term spin_wrote(Env e, THR Term* o, Term r0, u32 r1, u32 r2, Term r3);
INLINE Term spin_names_rev(Env e, THR Term* o, Term r0, Term r1);
INLINE Term spin_pf_num_strip_zeros(Env e, THR Term* o, Term r0);
INLINE Term spin_pf_num_g6_go(Env e, THR Term* o, Term r0, u32 r1, u32 r2, u32 r3, u32 r4);
INLINE Term spin_pf_num_ds_char(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, Term r6, u32 r7, u32 r8, u32 r9, u32 r10, u32 r11);
INLINE Term spin_pf_num_u32_rev(Env e, THR Term* o, Term r0, Term r1);
INLINE Term spin_pf_num_dv_scale(Env e, THR Term* o, Term r0, u32 r1, u32 r2, u32 r3);
INLINE Term spin_pf_num_bitdiv(Env e, THR Term* o, Term r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7);
INLINE Term spin_pf_num_qr_low(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4);
INLINE Term spin_pf_num_frac_threshold(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3);
INLINE Term spin_lr_ok(Env e, THR Term* o, u32 r0, u32 r1);
INLINE Term spin_pf_fasta_depth_go(Env e, THR Term* o, Term r0, u32 r1, u32 r2, u32 r3);
INLINE Term spin_Nat_show_put(Env e, THR Term* o, Term r0, Term r1);
INLINE Term spin_pf_fasta_ps_fresh(Env e, THR Term* o, u32 r0, u32 r1);
INLINE Term spin_pf_fasta_feed(Env e, THR Term* o, Term r0, Term r1, u32 r2, Term r3, Term r4, u32 r5, u32 r6, u32 r7, Term r8, u32 r9, u32 r10, Term r11, Term r12, u32 r13, Term r14);
INLINE Term spin_pf_fasta_pc_fin(Env e, THR Term* o, u32 r0, Term r1, Term r2, u32 r3, u32 r4, u32 r5, Term r6, u32 r7, u32 r8, Term r9, Term r10, u32 r11, Term r12);
INLINE Term spin_pf_fasta_cl_rev(Env e, THR Term* o, Term r0, Term r1);
INLINE Term spin_tree_fst(Env e, THR Term* o, Term r0, Term r1);
INLINE Term spin_pf_core_pr_st(Env e, THR Term* o, Term r0, Term r1);
INLINE Term spin_pf_num_dec_parse(Env e, THR Term* o, Term r0);
INLINE Term spin_str_bytes(Env e, THR Term* o, Term r0, Term r1);
INLINE Term spin_IO_try(Env e, THR Term* o, Term r0);
INLINE Term spin_is_done(Env e, THR Term* o, u32 r0, Term r1, Term r2);
INLINE Term spin_run_n(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, u32 r9, u32 r10, u32 r11, u32 r12, u32 r13, u32 r14, u32 r15, u32 r16, u32 r17, u32 r18, u32 r19, u32 r20, u32 r21, u32 r22, u32 r23);
INLINE Term spin_pf_num_ds_go(Env e, THR Term* o, Term r0, u32 r1, Term r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7);
INLINE Term spin_pf_num_ds_fin(Env e, THR Term* o, u32 r0, Term r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6);
INLINE Term spin_pf_num_digits_val(Env e, THR Term* o, Term r0, u32 r1, u32 r2, u32 r3, u32 r4);
INLINE Term spin_pf_num_dv_make(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5);
INLINE Term spin_pf_num_dec_value(Env e, THR Term* o, u32 r0, Term r1, u32 r2, u32 r3, u32 r4);
INLINE Term spin_pf_num_thr_of(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3);
INLINE Term spin_cfg_mk(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7);
INLINE Term spin_lr_go(Env e, THR Term* o, Term r0, u32 r1, u32 r2, u32 r3);
INLINE Term spin_pf_fasta_blen(Env e, THR Term* o, Term r0, u32 r1);
INLINE Term spin_pf_fasta_raws_onto(Env e, THR Term* o, Term r0, Term r1);
INLINE Term spin_pf_fasta_names_onto(Env e, THR Term* o, Term r0, Term r1);
INLINE Term spin_pf_fasta_raws_reverse(Env e, THR Term* o, Term r0, Term r1);
INLINE Term spin_lp_of(Env e, THR Term* o, u32 r0);
INLINE Term spin_lr_of(Env e, THR Term* o, u32 r0);
INLINE Term spin_cfg_of(Env e, THR Term* o, u32 r0, Term r1);
INLINE Term spin_cfg_bits(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, u32 r9, u32 r10, u32 r11, u32 r12, u32 r13, u32 r14);
INLINE Term spin_pf_fasta_pl_go(Env e, THR Term* o, Term r0, Term r1, Term r2, u32 r3);
INLINE Term spin_IO_pass(Env e, THR Term* o, u32 r0, Term r1, Term r2);
INLINE Term spin_raws_sum(Env e, THR Term* o, Term r0, Term r1, u32 r2);
INLINE Term spin_pf_fasta_fa_parsed(Env e, THR Term* o, u32 r0, Term r1, Term r2);
INLINE Term spin_Maybe_default(Env e, THR Term* o, u32 r0, Term r1, Term r2);
INLINE Term spin_Char_is_eq(Env e, THR Term* o, u32 r0, u32 r1);
INLINE Term spin_pick_s(Env e, THR Term* o, u32 r0, Term r1, Term r2);
INLINE Term spin_drop1(Env e, THR Term* o, Term r0);

INLINE Term spin_pf_core_em_r(Env e, THR Term* o, Term r0, u32 r1, u32 r2, u32 r3, Term r4, u32 r5) {
  Term _e_0 = r0;
  u32 _j_0 = r1;
  u32 _base_0 = r2;
  u32 _pos_0 = r3;
  Term _r_0 = r4;
  u32 _r_1 = r5;
  for (;;) {
    Term _at_0 = blk_loc(e.mem, _e_0);
    Term _at_1 = blk_at(_e_0, U32_BIN(_pos_0, +, _j_0), 0);
    u32 _c_0 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
    blk_write(e.mem, 0, _at_0, _at_1 + 0, U32_BIN(_base_0, +, _r_1));
    o[0] = _r_0;
    o[1] = _e_0;
    o[2] = U32_BIN(_j_0, +, 1ull);
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_mulhi(Env e, THR Term* o, u32 r0, u32 r1) {
  u32 _x_0 = r0;
  u32 _y_0 = r1;
  for (;;) {
    u32 _xl_0 = U32_BIN(_x_0, &, 65535ull);
    u32 _xh_0 = (16ull >= 32 ? 0 : U32_BIN(_x_0, >>, 16ull));
    u32 _yl_0 = U32_BIN(_y_0, &, 65535ull);
    u32 _yh_0 = (16ull >= 32 ? 0 : U32_BIN(_y_0, >>, 16ull));
    u32 _ll_0 = U32_BIN(_xl_0, *, _yl_0);
    u32 _lh_0 = U32_BIN(_xl_0, *, _yh_0);
    u32 _hl_0 = U32_BIN(_xh_0, *, _yl_0);
    u32 _hh_0 = U32_BIN(_xh_0, *, _yh_0);
    u32 _mid_0 = U32_BIN(_lh_0, +, _hl_0);
    Term _o_0[1];
    if (spin_pf_num_b2u(e, _o_0, U32_BIN(_mid_0, <, _lh_0)) == 0) {
      return 0;
    }
    Term _a_0 = (16ull >= 32 ? 0 : U32_BIN(_mid_0, <<, 16ull));
    u32 _lo_0 = U32_BIN(_ll_0, +, _a_0);
    Term _o_1[1];
    if (spin_pf_num_b2u(e, _o_1, U32_BIN(_lo_0, <, _ll_0)) == 0) {
      return 0;
    }
    Term _a_1 = (16ull >= 32 ? 0 : U32_BIN(_mid_0, >>, 16ull));
    Term _a_2 = U32_BIN(_hh_0, +, _a_1);
    Term _a_3 = (16ull >= 32 ? 0 : U32_BIN((u32)_o_0[0], <<, 16ull));
    Term _a_4 = U32_BIN(_a_2, +, _a_3);
    o[0] = U32_BIN(_a_4, +, (u32)_o_1[0]);
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_b2u(Env e, THR Term* o, u32 r0) {
  u32 _c_0 = r0;
  for (;;) {
    Term _o_0[1];
    if (spin_pf_num_sel(e, _o_0, _c_0, 1ull, 0ull) == 0) {
      return 0;
    }
    o[0] = (u32)_o_0[0];
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_add64(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3) {
  u32 _a_0 = r0;
  u32 _a_1 = r1;
  u32 _b_0 = r2;
  u32 _b_1 = r3;
  for (;;) {
    u32 _lo_0 = U32_BIN(_a_1, +, _b_1);
    Term _o_0[1];
    if (spin_pf_num_b2u(e, _o_0, U32_BIN(_lo_0, <, _a_1)) == 0) {
      return 0;
    }
    Term _a_2 = U32_BIN(_a_0, +, _b_0);
    o[0] = U32_BIN(_a_2, +, (u32)_o_0[0]);
    o[1] = _lo_0;
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_mulfx(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3) {
  u32 _a_0 = r0;
  u32 _a_1 = r1;
  u32 _b_0 = r2;
  u32 _b_1 = r3;
  for (;;) {
    u32 _hll_0 = U32_BIN(_a_0, *, _b_1);
    u32 _lhl_0 = U32_BIN(_a_1, *, _b_0);
    Term _o_0[1];
    if (spin_pf_num_mulhi(e, _o_0, _a_1, _b_1) == 0) {
      return 0;
    }
    u32 _s1_0 = U32_BIN(_hll_0, +, _lhl_0);
    Term _o_1[1];
    if (spin_pf_num_b2u(e, _o_1, U32_BIN(_s1_0, <, _hll_0)) == 0) {
      return 0;
    }
    u32 _s2_0 = U32_BIN(_s1_0, +, (u32)_o_0[0]);
    Term _o_2[1];
    if (spin_pf_num_b2u(e, _o_2, U32_BIN(_s2_0, <, _s1_0)) == 0) {
      return 0;
    }
    Term _o_3[1];
    if (spin_pf_num_mulhi(e, _o_3, _a_0, _b_0) == 0) {
      return 0;
    }
    Term _o_4[1];
    if (spin_pf_num_mulhi(e, _o_4, _a_0, _b_1) == 0) {
      return 0;
    }
    Term _o_5[1];
    if (spin_pf_num_mulhi(e, _o_5, _a_1, _b_0) == 0) {
      return 0;
    }
    Term _o_6[2];
    if (spin_pf_num_add64(e, _o_6, 0ull, (u32)_o_5[0], 0ull, U32_BIN((u32)_o_1[0], +, (u32)_o_2[0])) == 0) {
      return 0;
    }
    Term _o_7[2];
    if (spin_pf_num_add64(e, _o_7, 0ull, (u32)_o_4[0], (u32)_o_6[0], (u32)_o_6[1]) == 0) {
      return 0;
    }
    Term _o_8[2];
    if (spin_pf_num_add64(e, _o_8, (u32)_o_3[0], U32_BIN(_a_0, *, _b_0), (u32)_o_7[0], (u32)_o_7[1]) == 0) {
      return 0;
    }
    o[0] = (u32)_o_8[0];
    o[1] = (u32)_o_8[1];
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_div_small(Env e, THR Term* o, u32 r0, u32 r1, u32 r2) {
  u32 _a_0 = r0;
  u32 _a_1 = r1;
  u32 _m_0 = r2;
  for (;;) {
    u32 _d3_0 = (16ull >= 32 ? 0 : U32_BIN(_a_0, >>, 16ull));
    u32 _q3_0 = ((u32)(_m_0) == 0 ? 0 : (u64)U32_QUO((u32)(_d3_0), (u32)(_m_0)));
    Term _a_2 = ((u32)(_m_0) == 0 ? _d3_0 : U32_BIN(_d3_0, -, U32_QUO((u32)(_d3_0), (u32)(_m_0)) * _m_0));
    Term _a_3 = (16ull >= 32 ? 0 : U32_BIN(_a_2, <<, 16ull));
    Term _a_4 = U32_BIN(_a_0, &, 65535ull);
    u32 _t2_0 = U32_BIN(_a_3, |, _a_4);
    u32 _q2_0 = ((u32)(_m_0) == 0 ? 0 : (u64)U32_QUO((u32)(_t2_0), (u32)(_m_0)));
    Term _a_5 = ((u32)(_m_0) == 0 ? _t2_0 : U32_BIN(_t2_0, -, U32_QUO((u32)(_t2_0), (u32)(_m_0)) * _m_0));
    Term _a_6 = (16ull >= 32 ? 0 : U32_BIN(_a_5, <<, 16ull));
    Term _a_7 = (16ull >= 32 ? 0 : U32_BIN(_a_1, >>, 16ull));
    u32 _t1_0 = U32_BIN(_a_6, |, _a_7);
    u32 _q1_0 = ((u32)(_m_0) == 0 ? 0 : (u64)U32_QUO((u32)(_t1_0), (u32)(_m_0)));
    Term _a_8 = ((u32)(_m_0) == 0 ? _t1_0 : U32_BIN(_t1_0, -, U32_QUO((u32)(_t1_0), (u32)(_m_0)) * _m_0));
    Term _a_9 = (16ull >= 32 ? 0 : U32_BIN(_a_8, <<, 16ull));
    Term _a_10 = U32_BIN(_a_1, &, 65535ull);
    u32 _t0_0 = U32_BIN(_a_9, |, _a_10);
    u32 _q0_0 = ((u32)(_m_0) == 0 ? 0 : (u64)U32_QUO((u32)(_t0_0), (u32)(_m_0)));
    Term _a_11 = (16ull >= 32 ? 0 : U32_BIN(_q3_0, <<, 16ull));
    Term _a_12 = (16ull >= 32 ? 0 : U32_BIN(_q1_0, <<, 16ull));
    o[0] = U32_BIN(_a_11, |, _q2_0);
    o[1] = U32_BIN(_a_12, |, _q0_0);
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_em_step(Env e, THR Term* o, u32 r0, u32 r1, Term r2, Term r3, u32 r4) {
  u32 _base_0 = r0;
  u32 _pos_0 = r1;
  Term _st_0 = r2;
  Term _st_1 = r3;
  u32 _st_2 = r4;
  for (;;) {
    Term _at_0 = blk_loc(e.mem, _st_0);
    Term _at_1 = blk_at(_st_0, _st_2, 0);
    u32 _c_0 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
    Term _o_0[3];
    if (spin_pf_core_em_r(e, _o_0, _st_1, _st_2, _base_0, _pos_0, _st_0, _c_0) == 0) {
      return 0;
    }
    o[0] = _o_0[0];
    o[1] = _o_0[1];
    o[2] = (u32)_o_0[2];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_rec_put(Env e, THR Term* o, Term r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5) {
  Term _a_0 = r0;
  u32 _i_0 = r1;
  u32 _x0_0 = r2;
  u32 _x1_0 = r3;
  u32 _x2_0 = r4;
  u32 _x3_0 = r5;
  for (;;) {
    u32 _o_0 = (2ull >= 32 ? 0 : U32_BIN(_i_0, <<, 2ull));
    Term _at_0 = blk_loc(e.mem, _a_0);
    Term _at_1 = blk_at(_a_0, _o_0, 0);
    u32 _c_0 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
    blk_write(e.mem, 0, _at_0, _at_1 + 0, _x0_0);
    Term _at_2 = blk_loc(e.mem, _a_0);
    Term _at_3 = blk_at(_a_0, U32_BIN(_o_0, +, 1ull), 0);
    u32 _c_1 = blk_read(e.mem, 0, _at_2, _at_3 + 0);
    blk_write(e.mem, 0, _at_2, _at_3 + 0, _x1_0);
    Term _at_4 = blk_loc(e.mem, _a_0);
    Term _at_5 = blk_at(_a_0, U32_BIN(_o_0, +, 2ull), 0);
    u32 _c_2 = blk_read(e.mem, 0, _at_4, _at_5 + 0);
    blk_write(e.mem, 0, _at_4, _at_5 + 0, _x2_0);
    Term _at_6 = blk_loc(e.mem, _a_0);
    Term _at_7 = blk_at(_a_0, U32_BIN(_o_0, +, 3ull), 0);
    u32 _c_3 = blk_read(e.mem, 0, _at_6, _at_7 + 0);
    blk_write(e.mem, 0, _at_6, _at_7 + 0, _x3_0);
    o[0] = _a_0;
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_lt64(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3) {
  u32 _a_0 = r0;
  u32 _a_1 = r1;
  u32 _b_0 = r2;
  u32 _b_1 = r3;
  for (;;) {
    Term _o_0[1];
    if (spin_Bool_and(e, _o_0, U32_BIN(_a_0, ==, _b_0), U32_BIN(_a_1, <, _b_1)) == 0) {
      return 0;
    }
    Term _a_2 = U32_BIN(_a_0, <, _b_0);
    o[0] = ((_a_2) | ((u32)_o_0[0]));
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_w2hi(Env e, THR Term* o, u32 r0, u32 r1) {
  u32 _a_0 = r0;
  u32 _a_1 = r1;
  for (;;) {
    o[0] = _a_0;
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_w2lo(Env e, THR Term* o, u32 r0, u32 r1) {
  u32 _a_0 = r0;
  u32 _a_1 = r1;
  for (;;) {
    o[0] = _a_1;
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_shl1(Env e, THR Term* o, u32 r0, u32 r1) {
  u32 _a_0 = r0;
  u32 _a_1 = r1;
  for (;;) {
    Term _a_2 = (1ull >= 32 ? 0 : U32_BIN(_a_0, <<, 1ull));
    Term _a_3 = (31ull >= 32 ? 0 : U32_BIN(_a_1, >>, 31ull));
    o[0] = U32_BIN(_a_2, |, _a_3);
    o[1] = (1ull >= 32 ? 0 : U32_BIN(_a_1, <<, 1ull));
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_sub64(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3) {
  u32 _a_0 = r0;
  u32 _a_1 = r1;
  u32 _b_0 = r2;
  u32 _b_1 = r3;
  for (;;) {
    Term _o_0[1];
    if (spin_pf_num_b2u(e, _o_0, U32_BIN(_a_1, <, _b_1)) == 0) {
      return 0;
    }
    Term _a_2 = U32_BIN(_a_0, -, _b_0);
    o[0] = U32_BIN(_a_2, -, (u32)_o_0[0]);
    o[1] = U32_BIN(_a_1, -, _b_1);
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_em_go(Env e, THR Term* o, Term r0, u32 r1, u32 r2, Term r3, Term r4, u32 r5) {
  Term _n_0 = r0;
  u32 _base_0 = r1;
  u32 _pos_0 = r2;
  Term _st_0 = r3;
  Term _st_1 = r4;
  u32 _st_2 = r5;
  WL_SPIN
    if (_n_0 == 0) {
      o[0] = _st_0;
      o[1] = _st_1;
      o[2] = _st_2;
    } else {
      Term _p_0 = (_n_0 - 1);
      Term _o_0[3];
      if (spin_pf_core_em_step(e, _o_0, _base_0, _pos_0, _st_0, _st_1, _st_2) == 0) {
        return 0;
      }
      r0 = _p_0;
      r1 = _base_0;
      r2 = _pos_0;
      r3 = _o_0[0];
      r4 = _o_0[1];
      r5 = (u32)_o_0[2];
      _n_0 = r0;
      _base_0 = r1;
      _pos_0 = r2;
      _st_0 = r3;
      _st_1 = r4;
      _st_2 = r5;
      WL_AGAIN(spin_pf_core_em_go);
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_emit_fin(Env e, THR Term* o, Term r0, Term r1, Term r2, Term r3, u32 r4, u32 r5, u32 r6, Term r7, Term r8, u32 r9) {
  Term _a_0 = r0;
  Term _uc_0 = r1;
  Term _tb_0 = r2;
  Term _rc_0 = r3;
  u32 _blk_0 = r4;
  u32 _pos_0 = r5;
  u32 _gn_0 = r6;
  Term _st_0 = r7;
  Term _st_1 = r8;
  u32 _st_2 = r9;
  for (;;) {
    Term _at_0 = blk_loc(e.mem, _rc_0);
    Term _at_1 = blk_at(_rc_0, _blk_0, 0);
    u32 _c_0 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
    blk_write(e.mem, 0, _at_0, _at_1 + 0, U32_BIN(_pos_0, +, _gn_0));
    o[0] = _a_0;
    o[1] = _uc_0;
    o[2] = _tb_0;
    o[3] = _rc_0;
    o[4] = _st_1;
    o[5] = _st_0;
    o[6] = 0ull;
    o[7] = 0ull;
    o[8] = 0ull;
    o[9] = 0;
    o[10] = 0ull;
    o[11] = 0ull;
  break;
  }
  return 1;
}

INLINE Term spin_pf_sel_better(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5) {
  u32 _ni_0 = r0;
  u32 _nc_0 = r1;
  u32 _nm_0 = r2;
  u32 _oi_0 = r3;
  u32 _oc_0 = r4;
  u32 _om_0 = r5;
  for (;;) {
    Term _o_0[2];
    if (spin_pf_num_mul32(e, _o_0, _nc_0, _om_0) == 0) {
      return 0;
    }
    Term _o_1[2];
    if (spin_pf_num_mul32(e, _o_1, _oc_0, _nm_0) == 0) {
      return 0;
    }
    Term _o_2[1];
    if (spin_pf_num_lt64(e, _o_2, (u32)_o_1[0], (u32)_o_1[1], (u32)_o_0[0], (u32)_o_0[1]) == 0) {
      return 0;
    }
    Term _o_3[1];
    if (spin_pf_num_eq64(e, _o_3, (u32)_o_0[0], (u32)_o_0[1], (u32)_o_1[0], (u32)_o_1[1]) == 0) {
      return 0;
    }
    Term _o_4[1];
    if (spin_Bool_and(e, _o_4, (u32)_o_3[0], U32_BIN(_ni_0, <, _oi_0)) == 0) {
      return 0;
    }
    o[0] = (((u32)_o_2[0]) | ((u32)_o_4[0]));
  break;
  }
  return 1;
}

INLINE Term spin_pf_sel_sh_move(Env e, THR Term* o, u32 r0, u32 r1, Term r2, u32 r3, u32 r4, u32 r5, u32 r6) {
  u32 _mv_0 = r0;
  u32 _pos_0 = r1;
  Term _o_0 = r2;
  u32 _o_1 = r3;
  u32 _o_2 = r4;
  u32 _o_3 = r5;
  u32 _o_4 = r6;
  for (;;) {
    if (_mv_0 == 1) {
      Term _o_5[1];
      if (spin_pf_core_rec_put(e, _o_5, _o_0, _pos_0, _o_1, _o_2, _o_3, _o_4) == 0) {
        return 0;
      }
      o[0] = _o_5[0];
      o[1] = U32_BIN(_pos_0, -, 1ull);
      o[2] = 1;
    } else {
      o[0] = _o_0;
      o[1] = _pos_0;
      o[2] = 0;
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_b2u(Env e, THR Term* o, u32 r0) {
  u32 _c_0 = r0;
  for (;;) {
    Term _o_0[1];
    if (spin_pf_core_sel(e, _o_0, _c_0, 1ull, 0ull) == 0) {
      return 0;
    }
    o[0] = (u32)_o_0[0];
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_eln2(Env e, THR Term* o, u32 r0) {
  u32 _e_0 = r0;
  for (;;) {
    u32 _lo_0 = U32_BIN(_e_0, *, 3520035243ull);
    Term _o_0[1];
    if (spin_pf_num_mulhi(e, _o_0, _e_0, 2977044471ull) == 0) {
      return 0;
    }
    Term _o_1[1];
    if (spin_pf_num_mulhi(e, _o_1, _e_0, 3520035243ull) == 0) {
      return 0;
    }
    Term _o_2[2];
    if (spin_pf_num_add64(e, _o_2, (u32)_o_0[0], U32_BIN(_e_0, *, 2977044471ull), 0ull, (u32)_o_1[0]) == 0) {
      return 0;
    }
    Term _o_3[1];
    if (spin_pf_num_w2hi(e, _o_3, (u32)_o_2[0], (u32)_o_2[1]) == 0) {
      return 0;
    }
    Term _o_4[1];
    if (spin_pf_num_w2lo(e, _o_4, (u32)_o_2[0], (u32)_o_2[1]) == 0) {
      return 0;
    }
    o[0] = (u32)_o_3[0];
    o[1] = (u32)_o_4[0];
    o[2] = _lo_0;
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_frac64(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3) {
  u32 _num_0 = r0;
  u32 _num_1 = r1;
  u32 _den_0 = r2;
  u32 _den_1 = r3;
  for (;;) {
    Term _o_0[5];
    if (spin_pf_num_bitdiv(e, _o_0, 64ull, _den_0, _den_1, 0ull, 0ull, 0ull, _num_0, _num_1) == 0) {
      return 0;
    }
    Term _o_1[2];
    if (spin_pf_num_qr_low(e, _o_1, (u32)_o_0[0], (u32)_o_0[1], (u32)_o_0[2], (u32)_o_0[3], (u32)_o_0[4]) == 0) {
      return 0;
    }
    o[0] = (u32)_o_1[0];
    o[1] = (u32)_o_1[1];
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_atanh2(Env e, THR Term* o, u32 r0, u32 r1) {
  u32 _s_0 = r0;
  u32 _s_1 = r1;
  for (;;) {
    Term _o_0[2];
    if (spin_pf_num_mulfx(e, _o_0, _s_0, _s_1, _s_0, _s_1) == 0) {
      return 0;
    }
    Term _o_1[2];
    if (spin_pf_num_mulfx(e, _o_1, _s_0, _s_1, (u32)_o_0[0], (u32)_o_0[1]) == 0) {
      return 0;
    }
    u32 _a_0 = U32_BIN(3ull, +, 2ull);
    Term _o_2[2];
    if (spin_pf_num_div_small(e, _o_2, (u32)_o_1[0], (u32)_o_1[1], 3ull) == 0) {
      return 0;
    }
    Term _o_3[2];
    if (spin_pf_num_add64(e, _o_3, _s_0, _s_1, (u32)_o_2[0], (u32)_o_2[1]) == 0) {
      return 0;
    }
    Term _o_4[2];
    if (spin_pf_num_mulfx(e, _o_4, (u32)_o_1[0], (u32)_o_1[1], (u32)_o_0[0], (u32)_o_0[1]) == 0) {
      return 0;
    }
    u32 _a_1 = U32_BIN(_a_0, +, 2ull);
    Term _o_5[2];
    if (spin_pf_num_div_small(e, _o_5, (u32)_o_4[0], (u32)_o_4[1], _a_0) == 0) {
      return 0;
    }
    Term _o_6[2];
    if (spin_pf_num_add64(e, _o_6, (u32)_o_3[0], (u32)_o_3[1], (u32)_o_5[0], (u32)_o_5[1]) == 0) {
      return 0;
    }
    Term _o_7[2];
    if (spin_pf_num_mulfx(e, _o_7, (u32)_o_4[0], (u32)_o_4[1], (u32)_o_0[0], (u32)_o_0[1]) == 0) {
      return 0;
    }
    u32 _a_2 = U32_BIN(_a_1, +, 2ull);
    Term _o_8[2];
    if (spin_pf_num_div_small(e, _o_8, (u32)_o_7[0], (u32)_o_7[1], _a_1) == 0) {
      return 0;
    }
    Term _o_9[2];
    if (spin_pf_num_add64(e, _o_9, (u32)_o_6[0], (u32)_o_6[1], (u32)_o_8[0], (u32)_o_8[1]) == 0) {
      return 0;
    }
    Term _o_10[2];
    if (spin_pf_num_mulfx(e, _o_10, (u32)_o_7[0], (u32)_o_7[1], (u32)_o_0[0], (u32)_o_0[1]) == 0) {
      return 0;
    }
    u32 _a_3 = U32_BIN(_a_2, +, 2ull);
    Term _o_11[2];
    if (spin_pf_num_div_small(e, _o_11, (u32)_o_10[0], (u32)_o_10[1], _a_2) == 0) {
      return 0;
    }
    Term _o_12[2];
    if (spin_pf_num_add64(e, _o_12, (u32)_o_9[0], (u32)_o_9[1], (u32)_o_11[0], (u32)_o_11[1]) == 0) {
      return 0;
    }
    Term _o_13[2];
    if (spin_pf_num_mulfx(e, _o_13, (u32)_o_10[0], (u32)_o_10[1], (u32)_o_0[0], (u32)_o_0[1]) == 0) {
      return 0;
    }
    u32 _a_4 = U32_BIN(_a_3, +, 2ull);
    Term _o_14[2];
    if (spin_pf_num_div_small(e, _o_14, (u32)_o_13[0], (u32)_o_13[1], _a_3) == 0) {
      return 0;
    }
    Term _o_15[2];
    if (spin_pf_num_add64(e, _o_15, (u32)_o_12[0], (u32)_o_12[1], (u32)_o_14[0], (u32)_o_14[1]) == 0) {
      return 0;
    }
    Term _o_16[2];
    if (spin_pf_num_mulfx(e, _o_16, (u32)_o_13[0], (u32)_o_13[1], (u32)_o_0[0], (u32)_o_0[1]) == 0) {
      return 0;
    }
    u32 _a_5 = U32_BIN(_a_4, +, 2ull);
    Term _o_17[2];
    if (spin_pf_num_div_small(e, _o_17, (u32)_o_16[0], (u32)_o_16[1], _a_4) == 0) {
      return 0;
    }
    Term _o_18[2];
    if (spin_pf_num_add64(e, _o_18, (u32)_o_15[0], (u32)_o_15[1], (u32)_o_17[0], (u32)_o_17[1]) == 0) {
      return 0;
    }
    Term _o_19[2];
    if (spin_pf_num_mulfx(e, _o_19, (u32)_o_16[0], (u32)_o_16[1], (u32)_o_0[0], (u32)_o_0[1]) == 0) {
      return 0;
    }
    u32 _a_6 = U32_BIN(_a_5, +, 2ull);
    Term _o_20[2];
    if (spin_pf_num_div_small(e, _o_20, (u32)_o_19[0], (u32)_o_19[1], _a_5) == 0) {
      return 0;
    }
    Term _o_21[2];
    if (spin_pf_num_add64(e, _o_21, (u32)_o_18[0], (u32)_o_18[1], (u32)_o_20[0], (u32)_o_20[1]) == 0) {
      return 0;
    }
    Term _o_22[2];
    if (spin_pf_num_mulfx(e, _o_22, (u32)_o_19[0], (u32)_o_19[1], (u32)_o_0[0], (u32)_o_0[1]) == 0) {
      return 0;
    }
    u32 _a_7 = U32_BIN(_a_6, +, 2ull);
    Term _o_23[2];
    if (spin_pf_num_div_small(e, _o_23, (u32)_o_22[0], (u32)_o_22[1], _a_6) == 0) {
      return 0;
    }
    Term _o_24[2];
    if (spin_pf_num_add64(e, _o_24, (u32)_o_21[0], (u32)_o_21[1], (u32)_o_23[0], (u32)_o_23[1]) == 0) {
      return 0;
    }
    Term _o_25[2];
    if (spin_pf_num_mulfx(e, _o_25, (u32)_o_22[0], (u32)_o_22[1], (u32)_o_0[0], (u32)_o_0[1]) == 0) {
      return 0;
    }
    u32 _a_8 = U32_BIN(_a_7, +, 2ull);
    Term _o_26[2];
    if (spin_pf_num_div_small(e, _o_26, (u32)_o_25[0], (u32)_o_25[1], _a_7) == 0) {
      return 0;
    }
    Term _o_27[2];
    if (spin_pf_num_add64(e, _o_27, (u32)_o_24[0], (u32)_o_24[1], (u32)_o_26[0], (u32)_o_26[1]) == 0) {
      return 0;
    }
    Term _o_28[2];
    if (spin_pf_num_mulfx(e, _o_28, (u32)_o_25[0], (u32)_o_25[1], (u32)_o_0[0], (u32)_o_0[1]) == 0) {
      return 0;
    }
    u32 _a_9 = U32_BIN(_a_8, +, 2ull);
    Term _o_29[2];
    if (spin_pf_num_div_small(e, _o_29, (u32)_o_28[0], (u32)_o_28[1], _a_8) == 0) {
      return 0;
    }
    Term _o_30[2];
    if (spin_pf_num_add64(e, _o_30, (u32)_o_27[0], (u32)_o_27[1], (u32)_o_29[0], (u32)_o_29[1]) == 0) {
      return 0;
    }
    Term _o_31[2];
    if (spin_pf_num_mulfx(e, _o_31, (u32)_o_28[0], (u32)_o_28[1], (u32)_o_0[0], (u32)_o_0[1]) == 0) {
      return 0;
    }
    u32 _a_10 = U32_BIN(_a_9, +, 2ull);
    Term _o_32[2];
    if (spin_pf_num_div_small(e, _o_32, (u32)_o_31[0], (u32)_o_31[1], _a_9) == 0) {
      return 0;
    }
    Term _o_33[2];
    if (spin_pf_num_add64(e, _o_33, (u32)_o_30[0], (u32)_o_30[1], (u32)_o_32[0], (u32)_o_32[1]) == 0) {
      return 0;
    }
    Term _o_34[2];
    if (spin_pf_num_mulfx(e, _o_34, (u32)_o_31[0], (u32)_o_31[1], (u32)_o_0[0], (u32)_o_0[1]) == 0) {
      return 0;
    }
    u32 _a_11 = U32_BIN(_a_10, +, 2ull);
    Term _o_35[2];
    if (spin_pf_num_div_small(e, _o_35, (u32)_o_34[0], (u32)_o_34[1], _a_10) == 0) {
      return 0;
    }
    Term _o_36[2];
    if (spin_pf_num_add64(e, _o_36, (u32)_o_33[0], (u32)_o_33[1], (u32)_o_35[0], (u32)_o_35[1]) == 0) {
      return 0;
    }
    Term _o_37[2];
    if (spin_pf_num_mulfx(e, _o_37, (u32)_o_34[0], (u32)_o_34[1], (u32)_o_0[0], (u32)_o_0[1]) == 0) {
      return 0;
    }
    u32 _a_12 = U32_BIN(_a_11, +, 2ull);
    Term _o_38[2];
    if (spin_pf_num_div_small(e, _o_38, (u32)_o_37[0], (u32)_o_37[1], _a_11) == 0) {
      return 0;
    }
    Term _o_39[2];
    if (spin_pf_num_add64(e, _o_39, (u32)_o_36[0], (u32)_o_36[1], (u32)_o_38[0], (u32)_o_38[1]) == 0) {
      return 0;
    }
    Term _o_40[2];
    if (spin_pf_num_mulfx(e, _o_40, (u32)_o_37[0], (u32)_o_37[1], (u32)_o_0[0], (u32)_o_0[1]) == 0) {
      return 0;
    }
    u32 _a_13 = U32_BIN(_a_12, +, 2ull);
    Term _o_41[2];
    if (spin_pf_num_div_small(e, _o_41, (u32)_o_40[0], (u32)_o_40[1], _a_12) == 0) {
      return 0;
    }
    Term _o_42[2];
    if (spin_pf_num_add64(e, _o_42, (u32)_o_39[0], (u32)_o_39[1], (u32)_o_41[0], (u32)_o_41[1]) == 0) {
      return 0;
    }
    Term _o_43[2];
    if (spin_pf_num_mulfx(e, _o_43, (u32)_o_40[0], (u32)_o_40[1], (u32)_o_0[0], (u32)_o_0[1]) == 0) {
      return 0;
    }
    u32 _a_14 = U32_BIN(_a_13, +, 2ull);
    Term _o_44[2];
    if (spin_pf_num_div_small(e, _o_44, (u32)_o_43[0], (u32)_o_43[1], _a_13) == 0) {
      return 0;
    }
    Term _o_45[2];
    if (spin_pf_num_add64(e, _o_45, (u32)_o_42[0], (u32)_o_42[1], (u32)_o_44[0], (u32)_o_44[1]) == 0) {
      return 0;
    }
    Term _o_46[2];
    if (spin_pf_num_mulfx(e, _o_46, (u32)_o_43[0], (u32)_o_43[1], (u32)_o_0[0], (u32)_o_0[1]) == 0) {
      return 0;
    }
    Term _o_47[2];
    if (spin_pf_num_div_small(e, _o_47, (u32)_o_46[0], (u32)_o_46[1], _a_14) == 0) {
      return 0;
    }
    Term _o_48[2];
    if (spin_pf_num_add64(e, _o_48, (u32)_o_45[0], (u32)_o_45[1], (u32)_o_47[0], (u32)_o_47[1]) == 0) {
      return 0;
    }
    Term _o_49[2];
    if (spin_pf_num_shl1(e, _o_49, (u32)_o_48[0], (u32)_o_48[1]) == 0) {
      return 0;
    }
    o[0] = (u32)_o_49[0];
    o[1] = (u32)_o_49[1];
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_w3sub2(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4) {
  u32 _a_0 = r0;
  u32 _a_1 = r1;
  u32 _a_2 = r2;
  u32 _b_0 = r3;
  u32 _b_1 = r4;
  for (;;) {
    Term _o_0[2];
    if (spin_pf_num_sub64(e, _o_0, _a_1, _a_2, _b_0, _b_1) == 0) {
      return 0;
    }
    Term _o_1[1];
    if (spin_pf_num_lt64(e, _o_1, _a_1, _a_2, _b_0, _b_1) == 0) {
      return 0;
    }
    Term _o_2[1];
    if (spin_pf_num_b2u(e, _o_2, (u32)_o_1[0]) == 0) {
      return 0;
    }
    Term _o_3[1];
    if (spin_pf_num_w2hi(e, _o_3, (u32)_o_0[0], (u32)_o_0[1]) == 0) {
      return 0;
    }
    Term _o_4[1];
    if (spin_pf_num_w2lo(e, _o_4, (u32)_o_0[0], (u32)_o_0[1]) == 0) {
      return 0;
    }
    o[0] = U32_BIN(_a_0, -, (u32)_o_2[0]);
    o[1] = (u32)_o_3[0];
    o[2] = (u32)_o_4[0];
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_w3add2(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4) {
  u32 _a_0 = r0;
  u32 _a_1 = r1;
  u32 _a_2 = r2;
  u32 _b_0 = r3;
  u32 _b_1 = r4;
  for (;;) {
    Term _o_0[2];
    if (spin_pf_num_add64(e, _o_0, _a_1, _a_2, _b_0, _b_1) == 0) {
      return 0;
    }
    Term _o_1[1];
    if (spin_pf_num_lt64(e, _o_1, (u32)_o_0[0], (u32)_o_0[1], _b_0, _b_1) == 0) {
      return 0;
    }
    Term _o_2[1];
    if (spin_pf_num_b2u(e, _o_2, (u32)_o_1[0]) == 0) {
      return 0;
    }
    Term _o_3[1];
    if (spin_pf_num_w2hi(e, _o_3, (u32)_o_0[0], (u32)_o_0[1]) == 0) {
      return 0;
    }
    Term _o_4[1];
    if (spin_pf_num_w2lo(e, _o_4, (u32)_o_0[0], (u32)_o_0[1]) == 0) {
      return 0;
    }
    o[0] = U32_BIN(_a_0, +, (u32)_o_2[0]);
    o[1] = (u32)_o_3[0];
    o[2] = (u32)_o_4[0];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_emit_r(Env e, THR Term* o, Term r0, Term r1, Term r2, Term r3, Term r4, u32 r5, u32 r6, u32 r7, Term r8, u32 r9) {
  Term _a_0 = r0;
  Term _uc_0 = r1;
  Term _tb_0 = r2;
  Term _e_0 = r3;
  Term _g_0 = r4;
  u32 _blk_0 = r5;
  u32 _base_0 = r6;
  u32 _gn_0 = r7;
  Term _r_0 = r8;
  u32 _r_1 = r9;
  for (;;) {
    Term _o_0[3];
    if (spin_pf_core_em_go(e, _o_0, ((u64)(_gn_0)), _base_0, _r_1, _g_0, _e_0, 0ull) == 0) {
      return 0;
    }
    Term _o_1[12];
    if (spin_pf_core_emit_fin(e, _o_1, _a_0, _uc_0, _tb_0, _r_0, _blk_0, _r_1, _gn_0, _o_0[0], _o_0[1], (u32)_o_0[2]) == 0) {
      return 0;
    }
    o[0] = _o_1[0];
    o[1] = _o_1[1];
    o[2] = _o_1[2];
    o[3] = _o_1[3];
    o[4] = _o_1[4];
    o[5] = _o_1[5];
    o[6] = (u32)_o_1[6];
    o[7] = (u32)_o_1[7];
    o[8] = (u32)_o_1[8];
    o[9] = (u32)_o_1[9];
    o[10] = (u32)_o_1[10];
    o[11] = (u32)_o_1[11];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_ht_put(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, Term r3) {
  u32 _key_0 = r0;
  u32 _d_0 = r1;
  u32 _lg_0 = r2;
  Term _a_0 = r3;
  for (;;) {
    Term _o_0[1];
    if (spin_pf_core_h_slot(e, _o_0, _key_0, _lg_0) == 0) {
      return 0;
    }
    Term _o_1[1];
    if (spin_pf_core_shl(e, _o_1, 1ull, _lg_0) == 0) {
      return 0;
    }
    u32 _mask_0 = U32_BIN((u32)_o_1[0], -, 1ull);
    Term _o_2[1];
    if (spin_pf_core_shl(e, _o_2, 1ull, _lg_0) == 0) {
      return 0;
    }
    Term _o_3[7];
    if (spin_pf_core_hp_go(e, _o_3, ((u64)((u32)_o_2[0])), 1, _a_0, _key_0, _d_0, (u32)_o_0[0], _mask_0, 0) == 0) {
      return 0;
    }
    o[0] = (u32)_o_3[0];
    o[1] = _o_3[1];
    o[2] = (u32)_o_3[2];
    o[3] = (u32)_o_3[3];
    o[4] = (u32)_o_3[4];
    o[5] = (u32)_o_3[5];
    o[6] = (u32)_o_3[6];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_rh_fin(Env e, THR Term* o, Term r0, u32 r1, u32 r2, u32 r3, Term r4, u32 r5, u32 r6, u32 r7, u32 r8, u32 r9) {
  Term _old_0 = r0;
  u32 _lg_0 = r1;
  u32 _i_0 = r2;
  u32 _hp_0 = r3;
  Term _hp_1 = r4;
  u32 _hp_2 = r5;
  u32 _hp_3 = r6;
  u32 _hp_4 = r7;
  u32 _hp_5 = r8;
  u32 _hp_6 = r9;
  for (;;) {
    o[0] = _old_0;
    o[1] = _hp_1;
    o[2] = _lg_0;
    o[3] = U32_BIN(_i_0, +, 1ull);
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_mul64lo(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3) {
  u32 _a_0 = r0;
  u32 _a_1 = r1;
  u32 _b_0 = r2;
  u32 _b_1 = r3;
  for (;;) {
    Term _o_0[1];
    if (spin_pf_num_mulhi(e, _o_0, _a_1, _b_1) == 0) {
      return 0;
    }
    Term _a_2 = U32_BIN(_a_0, *, _b_1);
    Term _a_3 = U32_BIN((u32)_o_0[0], +, _a_2);
    Term _a_4 = U32_BIN(_a_1, *, _b_0);
    o[0] = U32_BIN(_a_3, +, _a_4);
    o[1] = U32_BIN(_a_1, *, _b_1);
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_rec_get(Env e, THR Term* o, Term r0, u32 r1) {
  Term _a_0 = r0;
  u32 _i_0 = r1;
  for (;;) {
    u32 _o_0 = (2ull >= 32 ? 0 : U32_BIN(_i_0, <<, 2ull));
    Term _at_0 = blk_loc(e.mem, _a_0);
    Term _at_1 = blk_at(_a_0, _o_0, 0);
    u32 _c_0 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
    Term _o_1[5];
    if (spin_pf_core_rg1(e, _o_1, _o_0, _a_0, _c_0) == 0) {
      return 0;
    }
    o[0] = _o_1[0];
    o[1] = (u32)_o_1[1];
    o[2] = (u32)_o_1[2];
    o[3] = (u32)_o_1[3];
    o[4] = (u32)_o_1[4];
  break;
  }
  return 1;
}

INLINE Term spin_pf_sel_sh_cmp(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, Term r4, u32 r5, u32 r6, u32 r7, u32 r8) {
  u32 _it_0 = r0;
  u32 _c_0 = r1;
  u32 _mn_0 = r2;
  u32 _pos_0 = r3;
  Term _o_0 = r4;
  u32 _o_1 = r5;
  u32 _o_2 = r6;
  u32 _o_3 = r7;
  u32 _o_4 = r8;
  for (;;) {
    Term _o_5[1];
    if (spin_pf_sel_better(e, _o_5, _it_0, _c_0, _mn_0, _o_1, _o_2, _o_3) == 0) {
      return 0;
    }
    Term _o_6[3];
    if (spin_pf_sel_sh_move(e, _o_6, (u32)_o_5[0], _pos_0, _o_0, _o_1, _o_2, _o_3, _o_4) == 0) {
      return 0;
    }
    o[0] = _o_6[0];
    o[1] = (u32)_o_6[1];
    o[2] = (u32)_o_6[2];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_ndigits(Env e, THR Term* o, u32 r0) {
  u32 _v_0 = r0;
  for (;;) {
    Term _o_0[1];
    if (spin_pf_core_b2u(e, _o_0, U32_BIN(_v_0, >=, 10ull)) == 0) {
      return 0;
    }
    Term _o_1[1];
    if (spin_pf_core_b2u(e, _o_1, U32_BIN(_v_0, >=, 100ull)) == 0) {
      return 0;
    }
    Term _a_0 = U32_BIN(1ull, +, (u32)_o_0[0]);
    Term _o_2[1];
    if (spin_pf_core_b2u(e, _o_2, U32_BIN(_v_0, >=, 1000ull)) == 0) {
      return 0;
    }
    Term _a_1 = U32_BIN(_a_0, +, (u32)_o_1[0]);
    Term _o_3[1];
    if (spin_pf_core_b2u(e, _o_3, U32_BIN(_v_0, >=, 10000ull)) == 0) {
      return 0;
    }
    Term _a_2 = U32_BIN(_a_1, +, (u32)_o_2[0]);
    Term _o_4[1];
    if (spin_pf_core_b2u(e, _o_4, U32_BIN(_v_0, >=, 100000ull)) == 0) {
      return 0;
    }
    Term _a_3 = U32_BIN(_a_2, +, (u32)_o_3[0]);
    Term _o_5[1];
    if (spin_pf_core_b2u(e, _o_5, U32_BIN(_v_0, >=, 1000000ull)) == 0) {
      return 0;
    }
    Term _a_4 = U32_BIN(_a_3, +, (u32)_o_4[0]);
    Term _o_6[1];
    if (spin_pf_core_b2u(e, _o_6, U32_BIN(_v_0, >=, 10000000ull)) == 0) {
      return 0;
    }
    Term _a_5 = U32_BIN(_a_4, +, (u32)_o_5[0]);
    Term _o_7[1];
    if (spin_pf_core_b2u(e, _o_7, U32_BIN(_v_0, >=, 100000000ull)) == 0) {
      return 0;
    }
    Term _a_6 = U32_BIN(_a_5, +, (u32)_o_6[0]);
    Term _o_8[1];
    if (spin_pf_core_b2u(e, _o_8, U32_BIN(_v_0, >=, 1000000000ull)) == 0) {
      return 0;
    }
    Term _a_7 = U32_BIN(_a_6, +, (u32)_o_7[0]);
    o[0] = U32_BIN(_a_7, +, (u32)_o_8[0]);
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_put_digits(Env e, THR Term* o, Term r0, u32 r1, Term r2) {
  Term _fuel_0 = r0;
  u32 _v_0 = r1;
  Term _xs_0 = r2;
  WL_SPIN
    if (_fuel_0 == 0) {
      o[0] = _xs_0;
    } else {
      Term _p_0 = (_fuel_0 - 1);
      Term _a_0 = ((u32)(10ull) == 0 ? _v_0 : U32_BIN(_v_0, -, U32_QUO((u32)(_v_0), (u32)(10ull)) * 10ull));
      u64 _nd_0 = heap_alloc(e, 1);
      e.mem[_nd_0 + 0] = rfc_seal(e, U32_BIN(_a_0, +, 48ull));
      e.mem[_nd_0 + 1] = rfc_seal(e, _xs_0);
      r0 = _p_0;
      r1 = ((u32)(10ull) == 0 ? 0 : (u64)U32_QUO((u32)(_v_0), (u32)(10ull)));
      r2 = term_ctr(CID_Con, _nd_0);
      _fuel_0 = r0;
      _v_0 = r1;
      _xs_0 = r2;
      WL_AGAIN(spin_pf_core_put_digits);
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_shl64(Env e, THR Term* o, u32 r0, u32 r1, u32 r2) {
  u32 _a_0 = r0;
  u32 _a_1 = r1;
  u32 _s_0 = r2;
  for (;;) {
    Term _o_0[1];
    if (spin_pf_num_shl(e, _o_0, _a_1, U32_BIN(_s_0, -, 32ull)) == 0) {
      return 0;
    }
    Term _o_1[1];
    if (spin_pf_num_shl(e, _o_1, _a_0, _s_0) == 0) {
      return 0;
    }
    Term _o_2[1];
    if (spin_pf_num_shr(e, _o_2, _a_1, U32_BIN(32ull, -, _s_0)) == 0) {
      return 0;
    }
    Term _o_3[1];
    if (spin_pf_num_shl(e, _o_3, _a_1, _s_0) == 0) {
      return 0;
    }
    Term _o_4[2];
    if (spin_pf_num_w2sel(e, _o_4, U32_BIN(_s_0, ==, 0ull), _a_0, _a_1, U32_BIN((u32)_o_1[0], |, (u32)_o_2[0]), (u32)_o_3[0]) == 0) {
      return 0;
    }
    Term _o_5[2];
    if (spin_pf_num_w2sel(e, _o_5, U32_BIN(_s_0, >=, 32ull), (u32)_o_0[0], 0ull, (u32)_o_4[0], (u32)_o_4[1]) == 0) {
      return 0;
    }
    o[0] = (u32)_o_5[0];
    o[1] = (u32)_o_5[1];
  break;
  }
  return 1;
}

INLINE Term spin_Bool_not(Env e, THR Term* o, u32 r0) {
  u32 _b_0 = r0;
  for (;;) {
    if (_b_0 == 0) {
      o[0] = 1;
    } else {
      o[0] = 0;
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_ln_ratio_fin(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5) {
  u32 _e_0 = r0;
  u32 _d_0 = r1;
  u32 _d_1 = r2;
  u32 _bb_0 = r3;
  u32 _bb_1 = r4;
  u32 _up_0 = r5;
  for (;;) {
    if (_up_0 == 1) {
      Term _o_0[2];
      if (spin_pf_num_shl1(e, _o_0, _bb_0, _bb_1) == 0) {
        return 0;
      }
      Term _o_1[3];
      if (spin_pf_num_eln2(e, _o_1, U32_BIN(_e_0, +, 1ull)) == 0) {
        return 0;
      }
      Term _o_2[2];
      if (spin_pf_num_sub64(e, _o_2, (u32)_o_0[0], (u32)_o_0[1], _d_0, _d_1) == 0) {
        return 0;
      }
      Term _o_3[2];
      if (spin_pf_num_add64(e, _o_3, (u32)_o_0[0], (u32)_o_0[1], _d_0, _d_1) == 0) {
        return 0;
      }
      Term _o_4[2];
      if (spin_pf_num_frac64(e, _o_4, (u32)_o_2[0], (u32)_o_2[1], (u32)_o_3[0], (u32)_o_3[1]) == 0) {
        return 0;
      }
      Term _o_5[2];
      if (spin_pf_num_atanh2(e, _o_5, (u32)_o_4[0], (u32)_o_4[1]) == 0) {
        return 0;
      }
      Term _o_6[3];
      if (spin_pf_num_w3sub2(e, _o_6, (u32)_o_1[0], (u32)_o_1[1], (u32)_o_1[2], (u32)_o_5[0], (u32)_o_5[1]) == 0) {
        return 0;
      }
      o[0] = (u32)_o_6[0];
      o[1] = (u32)_o_6[1];
      o[2] = (u32)_o_6[2];
    } else {
      Term _o_7[3];
      if (spin_pf_num_eln2(e, _o_7, _e_0) == 0) {
        return 0;
      }
      Term _o_8[2];
      if (spin_pf_num_sub64(e, _o_8, _d_0, _d_1, _bb_0, _bb_1) == 0) {
        return 0;
      }
      Term _o_9[2];
      if (spin_pf_num_add64(e, _o_9, _d_0, _d_1, _bb_0, _bb_1) == 0) {
        return 0;
      }
      Term _o_10[2];
      if (spin_pf_num_frac64(e, _o_10, (u32)_o_8[0], (u32)_o_8[1], (u32)_o_9[0], (u32)_o_9[1]) == 0) {
        return 0;
      }
      Term _o_11[2];
      if (spin_pf_num_atanh2(e, _o_11, (u32)_o_10[0], (u32)_o_10[1]) == 0) {
        return 0;
      }
      Term _o_12[3];
      if (spin_pf_num_w3add2(e, _o_12, (u32)_o_7[0], (u32)_o_7[1], (u32)_o_7[2], (u32)_o_11[0], (u32)_o_11[1]) == 0) {
        return 0;
      }
      o[0] = (u32)_o_12[0];
      o[1] = (u32)_o_12[1];
      o[2] = (u32)_o_12[2];
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_sel(Env e, THR Term* o, u32 r0, u32 r1, u32 r2) {
  u32 _c_0 = r0;
  u32 _a_0 = r1;
  u32 _b_0 = r2;
  for (;;) {
    if (_c_0 == 1) {
      o[0] = _a_0;
    } else {
      o[0] = _b_0;
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_bump(Env e, THR Term* o, u32 r0, u32 r1, Term r2) {
  u32 _i_0 = r0;
  u32 _d_0 = r1;
  Term _a_0 = r2;
  for (;;) {
    Term _at_0 = blk_loc(e.mem, _a_0);
    Term _at_1 = blk_at(_a_0, _i_0, 0);
    u32 _c_0 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
    Term _o_0[1];
    if (spin_pf_core_bump_at(e, _o_0, _i_0, _d_0, _a_0, _c_0) == 0) {
      return 0;
    }
    o[0] = _o_0[0];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_rb_base(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5) {
  u32 _b_0 = r0;
  u32 _rb_0 = r1;
  u32 _rb_1 = r2;
  u32 _rb_2 = r3;
  u32 _rb_3 = r4;
  u32 _rb_4 = r5;
  for (;;) {
    Term _a_0 = U32_BIN(_b_0, -, _rb_0);
    Term _a_1 = ((u32)(_rb_2) == 0 ? _a_0 : U32_BIN(_a_0, -, U32_QUO((u32)(_a_0), (u32)(_rb_2)) * _rb_2));
    o[0] = U32_BIN(_a_1, *, _rb_3);
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_emit_if(Env e, THR Term* o, u32 r0, Term r1, Term r2, Term r3, Term r4, Term r5, Term r6, u32 r7, u32 r8, u32 r9) {
  u32 _go_0 = r0;
  Term _a_0 = r1;
  Term _uc_0 = r2;
  Term _tb_0 = r3;
  Term _rc_0 = r4;
  Term _e_0 = r5;
  Term _g_0 = r6;
  u32 _blk_0 = r7;
  u32 _base_0 = r8;
  u32 _gn_0 = r9;
  for (;;) {
    if (_go_0 == 1) {
      Term _at_0 = blk_loc(e.mem, _rc_0);
      Term _at_1 = blk_at(_rc_0, _blk_0, 0);
      u32 _c_0 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
      Term _o_0[12];
      if (spin_pf_core_emit_r(e, _o_0, _a_0, _uc_0, _tb_0, _e_0, _g_0, _blk_0, _base_0, _gn_0, _rc_0, _c_0) == 0) {
        return 0;
      }
      o[0] = _o_0[0];
      o[1] = _o_0[1];
      o[2] = _o_0[2];
      o[3] = _o_0[3];
      o[4] = _o_0[4];
      o[5] = _o_0[5];
      o[6] = (u32)_o_0[6];
      o[7] = (u32)_o_0[7];
      o[8] = (u32)_o_0[8];
      o[9] = (u32)_o_0[9];
      o[10] = (u32)_o_0[10];
      o[11] = (u32)_o_0[11];
    } else {
      o[0] = _a_0;
      o[1] = _uc_0;
      o[2] = _tb_0;
      o[3] = _rc_0;
      o[4] = _e_0;
      o[5] = _g_0;
      o[6] = 0ull;
      o[7] = 0ull;
      o[8] = 0ull;
      o[9] = 0;
      o[10] = 0ull;
      o[11] = 0ull;
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_rh_v(Env e, THR Term* o, Term r0, u32 r1, u32 r2, u32 r3, Term r4, u32 r5) {
  Term _a_0 = r0;
  u32 _lg_0 = r1;
  u32 _i_0 = r2;
  u32 _k_0 = r3;
  Term _r_0 = r4;
  u32 _r_1 = r5;
  for (;;) {
    Term _o_0[7];
    if (spin_pf_core_ht_put(e, _o_0, _k_0, _r_1, _lg_0, _a_0) == 0) {
      return 0;
    }
    Term _o_1[4];
    if (spin_pf_core_rh_fin(e, _o_1, _r_0, _lg_0, _i_0, (u32)_o_0[0], _o_0[1], (u32)_o_0[2], (u32)_o_0[3], (u32)_o_0[4], (u32)_o_0[5], (u32)_o_0[6]) == 0) {
      return 0;
    }
    o[0] = _o_1[0];
    o[1] = _o_1[1];
    o[2] = (u32)_o_1[2];
    o[3] = (u32)_o_1[3];
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_fmix_step(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3) {
  u32 _k_0 = r0;
  u32 _k_1 = r1;
  u32 _m_0 = r2;
  u32 _m_1 = r3;
  for (;;) {
    Term _a_0 = (1ull >= 32 ? 0 : U32_BIN(_k_0, >>, 1ull));
    Term _o_0[2];
    if (spin_pf_num_mul64lo(e, _o_0, _k_0, U32_BIN(_k_1, ^, _a_0), _m_0, _m_1) == 0) {
      return 0;
    }
    o[0] = (u32)_o_0[0];
    o[1] = (u32)_o_0[1];
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_fmix_fin(Env e, THR Term* o, u32 r0, u32 r1) {
  u32 _b_0 = r0;
  u32 _b_1 = r1;
  for (;;) {
    Term _a_0 = (1ull >= 32 ? 0 : U32_BIN(_b_0, >>, 1ull));
    o[0] = _b_0;
    o[1] = U32_BIN(_b_1, ^, _a_0);
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_rg4(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, Term r3, u32 r4) {
  u32 _x0_0 = r0;
  u32 _x1_0 = r1;
  u32 _x2_0 = r2;
  Term _r_0 = r3;
  u32 _r_1 = r4;
  for (;;) {
    o[0] = _r_0;
    o[1] = _x0_0;
    o[2] = _x1_0;
    o[3] = _x2_0;
    o[4] = _r_1;
  break;
  }
  return 1;
}

INLINE Term spin_pf_sel_sh_step(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, Term r3, u32 r4, u32 r5) {
  u32 _it_0 = r0;
  u32 _c_0 = r1;
  u32 _mn_0 = r2;
  Term _st_0 = r3;
  u32 _st_1 = r4;
  u32 _st_2 = r5;
  for (;;) {
    if (_st_2 == 1) {
      Term _o_0[5];
      if (spin_pf_core_rec_get(e, _o_0, _st_0, U32_BIN(_st_1, -, 1ull)) == 0) {
        return 0;
      }
      Term _o_1[3];
      if (spin_pf_sel_sh_cmp(e, _o_1, _it_0, _c_0, _mn_0, _st_1, _o_0[0], (u32)_o_0[1], (u32)_o_0[2], (u32)_o_0[3], (u32)_o_0[4]) == 0) {
        return 0;
      }
      o[0] = _o_1[0];
      o[1] = (u32)_o_1[1];
      o[2] = (u32)_o_1[2];
    } else {
      o[0] = _st_0;
      o[1] = _st_1;
      o[2] = 0;
    }
  break;
  }
  return 1;
}

INLINE Term spin_U32_min(Env e, THR Term* o, u32 r0, u32 r1) {
  u32 _a_0 = r0;
  u32 _b_0 = r1;
  for (;;) {
    Term _o_0[1];
    if (spin_Bool_pick(e, _o_0, U32_BIN(_a_0, <, _b_0), _a_0, _b_0) == 0) {
      return 0;
    }
    o[0] = _o_0[0];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_sel(Env e, THR Term* o, u32 r0, u32 r1, u32 r2) {
  u32 _c_0 = r0;
  u32 _a_0 = r1;
  u32 _b_0 = r2;
  for (;;) {
    if (_c_0 == 1) {
      o[0] = _a_0;
    } else {
      o[0] = _b_0;
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_put_num(Env e, THR Term* o, u32 r0, Term r1) {
  u32 _v_0 = r0;
  Term _xs_0 = r1;
  for (;;) {
    Term _o_0[1];
    if (spin_pf_core_ndigits(e, _o_0, _v_0) == 0) {
      return 0;
    }
    Term _o_1[1];
    if (spin_pf_core_put_digits(e, _o_1, ((u64)((u32)_o_0[0])), _v_0, _xs_0) == 0) {
      return 0;
    }
    o[0] = _o_1[0];
  break;
  }
  return 1;
}

DFAR Term spin_pf_num_bitlen64(Env e, THR Term* o, u32 r0, u32 r1) {
  u32 _a_0 = r0;
  u32 _a_1 = r1;
  for (;;) {
    u32 _a_2 = (1ull >= 32 ? 0 : U32_BIN(_a_0, >>, 1ull));
    Term _o_0[1];
    if (spin_pf_num_b2u(e, _o_0, U32_BIN(_a_0, !=, 0ull)) == 0) {
      return 0;
    }
    u32 _a_3 = U32_BIN(0ull, +, (u32)_o_0[0]);
    u32 _a_4 = (1ull >= 32 ? 0 : U32_BIN(_a_2, >>, 1ull));
    Term _o_1[1];
    if (spin_pf_num_b2u(e, _o_1, U32_BIN(_a_2, !=, 0ull)) == 0) {
      return 0;
    }
    u32 _a_5 = U32_BIN(_a_3, +, (u32)_o_1[0]);
    u32 _a_6 = (1ull >= 32 ? 0 : U32_BIN(_a_4, >>, 1ull));
    Term _o_2[1];
    if (spin_pf_num_b2u(e, _o_2, U32_BIN(_a_4, !=, 0ull)) == 0) {
      return 0;
    }
    u32 _a_7 = U32_BIN(_a_5, +, (u32)_o_2[0]);
    u32 _a_8 = (1ull >= 32 ? 0 : U32_BIN(_a_6, >>, 1ull));
    Term _o_3[1];
    if (spin_pf_num_b2u(e, _o_3, U32_BIN(_a_6, !=, 0ull)) == 0) {
      return 0;
    }
    u32 _a_9 = U32_BIN(_a_7, +, (u32)_o_3[0]);
    u32 _a_10 = (1ull >= 32 ? 0 : U32_BIN(_a_8, >>, 1ull));
    Term _o_4[1];
    if (spin_pf_num_b2u(e, _o_4, U32_BIN(_a_8, !=, 0ull)) == 0) {
      return 0;
    }
    u32 _a_11 = U32_BIN(_a_9, +, (u32)_o_4[0]);
    u32 _a_12 = (1ull >= 32 ? 0 : U32_BIN(_a_10, >>, 1ull));
    Term _o_5[1];
    if (spin_pf_num_b2u(e, _o_5, U32_BIN(_a_10, !=, 0ull)) == 0) {
      return 0;
    }
    u32 _a_13 = U32_BIN(_a_11, +, (u32)_o_5[0]);
    u32 _a_14 = (1ull >= 32 ? 0 : U32_BIN(_a_12, >>, 1ull));
    Term _o_6[1];
    if (spin_pf_num_b2u(e, _o_6, U32_BIN(_a_12, !=, 0ull)) == 0) {
      return 0;
    }
    u32 _a_15 = U32_BIN(_a_13, +, (u32)_o_6[0]);
    u32 _a_16 = (1ull >= 32 ? 0 : U32_BIN(_a_14, >>, 1ull));
    Term _o_7[1];
    if (spin_pf_num_b2u(e, _o_7, U32_BIN(_a_14, !=, 0ull)) == 0) {
      return 0;
    }
    u32 _a_17 = U32_BIN(_a_15, +, (u32)_o_7[0]);
    u32 _a_18 = (1ull >= 32 ? 0 : U32_BIN(_a_16, >>, 1ull));
    Term _o_8[1];
    if (spin_pf_num_b2u(e, _o_8, U32_BIN(_a_16, !=, 0ull)) == 0) {
      return 0;
    }
    u32 _a_19 = U32_BIN(_a_17, +, (u32)_o_8[0]);
    u32 _a_20 = (1ull >= 32 ? 0 : U32_BIN(_a_18, >>, 1ull));
    Term _o_9[1];
    if (spin_pf_num_b2u(e, _o_9, U32_BIN(_a_18, !=, 0ull)) == 0) {
      return 0;
    }
    u32 _a_21 = U32_BIN(_a_19, +, (u32)_o_9[0]);
    u32 _a_22 = (1ull >= 32 ? 0 : U32_BIN(_a_20, >>, 1ull));
    Term _o_10[1];
    if (spin_pf_num_b2u(e, _o_10, U32_BIN(_a_20, !=, 0ull)) == 0) {
      return 0;
    }
    u32 _a_23 = U32_BIN(_a_21, +, (u32)_o_10[0]);
    u32 _a_24 = (1ull >= 32 ? 0 : U32_BIN(_a_22, >>, 1ull));
    Term _o_11[1];
    if (spin_pf_num_b2u(e, _o_11, U32_BIN(_a_22, !=, 0ull)) == 0) {
      return 0;
    }
    u32 _a_25 = U32_BIN(_a_23, +, (u32)_o_11[0]);
    u32 _a_26 = (1ull >= 32 ? 0 : U32_BIN(_a_24, >>, 1ull));
    Term _o_12[1];
    if (spin_pf_num_b2u(e, _o_12, U32_BIN(_a_24, !=, 0ull)) == 0) {
      return 0;
    }
    u32 _a_27 = U32_BIN(_a_25, +, (u32)_o_12[0]);
    u32 _a_28 = (1ull >= 32 ? 0 : U32_BIN(_a_26, >>, 1ull));
    Term _o_13[1];
    if (spin_pf_num_b2u(e, _o_13, U32_BIN(_a_26, !=, 0ull)) == 0) {
      return 0;
    }
    u32 _a_29 = U32_BIN(_a_27, +, (u32)_o_13[0]);
    u32 _a_30 = (1ull >= 32 ? 0 : U32_BIN(_a_28, >>, 1ull));
    Term _o_14[1];
    if (spin_pf_num_b2u(e, _o_14, U32_BIN(_a_28, !=, 0ull)) == 0) {
      return 0;
    }
    u32 _a_31 = U32_BIN(_a_29, +, (u32)_o_14[0]);
    u32 _a_32 = (1ull >= 32 ? 0 : U32_BIN(_a_30, >>, 1ull));
    Term _o_15[1];
    if (spin_pf_num_b2u(e, _o_15, U32_BIN(_a_30, !=, 0ull)) == 0) {
      return 0;
    }
    u32 _a_33 = U32_BIN(_a_31, +, (u32)_o_15[0]);
    u32 _a_34 = (1ull >= 32 ? 0 : U32_BIN(_a_32, >>, 1ull));
    Term _o_16[1];
    if (spin_pf_num_b2u(e, _o_16, U32_BIN(_a_32, !=, 0ull)) == 0) {
      return 0;
    }
    u32 _a_35 = U32_BIN(_a_33, +, (u32)_o_16[0]);
    u32 _a_36 = (1ull >= 32 ? 0 : U32_BIN(_a_34, >>, 1ull));
    Term _o_17[1];
    if (spin_pf_num_b2u(e, _o_17, U32_BIN(_a_34, !=, 0ull)) == 0) {
      return 0;
    }
    u32 _a_37 = U32_BIN(_a_35, +, (u32)_o_17[0]);
    u32 _a_38 = (1ull >= 32 ? 0 : U32_BIN(_a_36, >>, 1ull));
    Term _o_18[1];
    if (spin_pf_num_b2u(e, _o_18, U32_BIN(_a_36, !=, 0ull)) == 0) {
      return 0;
    }
    u32 _a_39 = U32_BIN(_a_37, +, (u32)_o_18[0]);
    u32 _a_40 = (1ull >= 32 ? 0 : U32_BIN(_a_38, >>, 1ull));
    Term _o_19[1];
    if (spin_pf_num_b2u(e, _o_19, U32_BIN(_a_38, !=, 0ull)) == 0) {
      return 0;
    }
    u32 _a_41 = U32_BIN(_a_39, +, (u32)_o_19[0]);
    u32 _a_42 = (1ull >= 32 ? 0 : U32_BIN(_a_40, >>, 1ull));
    Term _o_20[1];
    if (spin_pf_num_b2u(e, _o_20, U32_BIN(_a_40, !=, 0ull)) == 0) {
      return 0;
    }
    u32 _a_43 = U32_BIN(_a_41, +, (u32)_o_20[0]);
    u32 _a_44 = (1ull >= 32 ? 0 : U32_BIN(_a_42, >>, 1ull));
    Term _o_21[1];
    if (spin_pf_num_b2u(e, _o_21, U32_BIN(_a_42, !=, 0ull)) == 0) {
      return 0;
    }
    u32 _a_45 = U32_BIN(_a_43, +, (u32)_o_21[0]);
    u32 _a_46 = (1ull >= 32 ? 0 : U32_BIN(_a_44, >>, 1ull));
    Term _o_22[1];
    if (spin_pf_num_b2u(e, _o_22, U32_BIN(_a_44, !=, 0ull)) == 0) {
      return 0;
    }
    u32 _a_47 = U32_BIN(_a_45, +, (u32)_o_22[0]);
    u32 _a_48 = (1ull >= 32 ? 0 : U32_BIN(_a_46, >>, 1ull));
    Term _o_23[1];
    if (spin_pf_num_b2u(e, _o_23, U32_BIN(_a_46, !=, 0ull)) == 0) {
      return 0;
    }
    u32 _a_49 = U32_BIN(_a_47, +, (u32)_o_23[0]);
    u32 _a_50 = (1ull >= 32 ? 0 : U32_BIN(_a_48, >>, 1ull));
    Term _o_24[1];
    if (spin_pf_num_b2u(e, _o_24, U32_BIN(_a_48, !=, 0ull)) == 0) {
      return 0;
    }
    u32 _a_51 = U32_BIN(_a_49, +, (u32)_o_24[0]);
    u32 _a_52 = (1ull >= 32 ? 0 : U32_BIN(_a_50, >>, 1ull));
    Term _o_25[1];
    if (spin_pf_num_b2u(e, _o_25, U32_BIN(_a_50, !=, 0ull)) == 0) {
      return 0;
    }
    u32 _a_53 = U32_BIN(_a_51, +, (u32)_o_25[0]);
    u32 _a_54 = (1ull >= 32 ? 0 : U32_BIN(_a_52, >>, 1ull));
    Term _o_26[1];
    if (spin_pf_num_b2u(e, _o_26, U32_BIN(_a_52, !=, 0ull)) == 0) {
      return 0;
    }
    u32 _a_55 = U32_BIN(_a_53, +, (u32)_o_26[0]);
    u32 _a_56 = (1ull >= 32 ? 0 : U32_BIN(_a_54, >>, 1ull));
    Term _o_27[1];
    if (spin_pf_num_b2u(e, _o_27, U32_BIN(_a_54, !=, 0ull)) == 0) {
      return 0;
    }
    u32 _a_57 = U32_BIN(_a_55, +, (u32)_o_27[0]);
    u32 _a_58 = (1ull >= 32 ? 0 : U32_BIN(_a_56, >>, 1ull));
    Term _o_28[1];
    if (spin_pf_num_b2u(e, _o_28, U32_BIN(_a_56, !=, 0ull)) == 0) {
      return 0;
    }
    u32 _a_59 = U32_BIN(_a_57, +, (u32)_o_28[0]);
    u32 _a_60 = (1ull >= 32 ? 0 : U32_BIN(_a_58, >>, 1ull));
    Term _o_29[1];
    if (spin_pf_num_b2u(e, _o_29, U32_BIN(_a_58, !=, 0ull)) == 0) {
      return 0;
    }
    u32 _a_61 = U32_BIN(_a_59, +, (u32)_o_29[0]);
    u32 _a_62 = (1ull >= 32 ? 0 : U32_BIN(_a_60, >>, 1ull));
    Term _o_30[1];
    if (spin_pf_num_b2u(e, _o_30, U32_BIN(_a_60, !=, 0ull)) == 0) {
      return 0;
    }
    u32 _a_63 = U32_BIN(_a_61, +, (u32)_o_30[0]);
    Term _o_31[1];
    if (spin_pf_num_b2u(e, _o_31, U32_BIN(_a_62, !=, 0ull)) == 0) {
      return 0;
    }
    u32 _a_64 = U32_BIN(_a_63, +, (u32)_o_31[0]);
    u32 _a_65 = (1ull >= 32 ? 0 : U32_BIN(_a_1, >>, 1ull));
    Term _o_32[1];
    if (spin_pf_num_b2u(e, _o_32, U32_BIN(_a_1, !=, 0ull)) == 0) {
      return 0;
    }
    u32 _a_66 = U32_BIN(0ull, +, (u32)_o_32[0]);
    u32 _a_67 = (1ull >= 32 ? 0 : U32_BIN(_a_65, >>, 1ull));
    Term _o_33[1];
    if (spin_pf_num_b2u(e, _o_33, U32_BIN(_a_65, !=, 0ull)) == 0) {
      return 0;
    }
    u32 _a_68 = U32_BIN(_a_66, +, (u32)_o_33[0]);
    u32 _a_69 = (1ull >= 32 ? 0 : U32_BIN(_a_67, >>, 1ull));
    Term _o_34[1];
    if (spin_pf_num_b2u(e, _o_34, U32_BIN(_a_67, !=, 0ull)) == 0) {
      return 0;
    }
    u32 _a_70 = U32_BIN(_a_68, +, (u32)_o_34[0]);
    u32 _a_71 = (1ull >= 32 ? 0 : U32_BIN(_a_69, >>, 1ull));
    Term _o_35[1];
    if (spin_pf_num_b2u(e, _o_35, U32_BIN(_a_69, !=, 0ull)) == 0) {
      return 0;
    }
    u32 _a_72 = U32_BIN(_a_70, +, (u32)_o_35[0]);
    u32 _a_73 = (1ull >= 32 ? 0 : U32_BIN(_a_71, >>, 1ull));
    Term _o_36[1];
    if (spin_pf_num_b2u(e, _o_36, U32_BIN(_a_71, !=, 0ull)) == 0) {
      return 0;
    }
    u32 _a_74 = U32_BIN(_a_72, +, (u32)_o_36[0]);
    u32 _a_75 = (1ull >= 32 ? 0 : U32_BIN(_a_73, >>, 1ull));
    Term _o_37[1];
    if (spin_pf_num_b2u(e, _o_37, U32_BIN(_a_73, !=, 0ull)) == 0) {
      return 0;
    }
    u32 _a_76 = U32_BIN(_a_74, +, (u32)_o_37[0]);
    u32 _a_77 = (1ull >= 32 ? 0 : U32_BIN(_a_75, >>, 1ull));
    Term _o_38[1];
    if (spin_pf_num_b2u(e, _o_38, U32_BIN(_a_75, !=, 0ull)) == 0) {
      return 0;
    }
    u32 _a_78 = U32_BIN(_a_76, +, (u32)_o_38[0]);
    u32 _a_79 = (1ull >= 32 ? 0 : U32_BIN(_a_77, >>, 1ull));
    Term _o_39[1];
    if (spin_pf_num_b2u(e, _o_39, U32_BIN(_a_77, !=, 0ull)) == 0) {
      return 0;
    }
    u32 _a_80 = U32_BIN(_a_78, +, (u32)_o_39[0]);
    u32 _a_81 = (1ull >= 32 ? 0 : U32_BIN(_a_79, >>, 1ull));
    Term _o_40[1];
    if (spin_pf_num_b2u(e, _o_40, U32_BIN(_a_79, !=, 0ull)) == 0) {
      return 0;
    }
    u32 _a_82 = U32_BIN(_a_80, +, (u32)_o_40[0]);
    u32 _a_83 = (1ull >= 32 ? 0 : U32_BIN(_a_81, >>, 1ull));
    Term _o_41[1];
    if (spin_pf_num_b2u(e, _o_41, U32_BIN(_a_81, !=, 0ull)) == 0) {
      return 0;
    }
    u32 _a_84 = U32_BIN(_a_82, +, (u32)_o_41[0]);
    u32 _a_85 = (1ull >= 32 ? 0 : U32_BIN(_a_83, >>, 1ull));
    Term _o_42[1];
    if (spin_pf_num_b2u(e, _o_42, U32_BIN(_a_83, !=, 0ull)) == 0) {
      return 0;
    }
    u32 _a_86 = U32_BIN(_a_84, +, (u32)_o_42[0]);
    u32 _a_87 = (1ull >= 32 ? 0 : U32_BIN(_a_85, >>, 1ull));
    Term _o_43[1];
    if (spin_pf_num_b2u(e, _o_43, U32_BIN(_a_85, !=, 0ull)) == 0) {
      return 0;
    }
    u32 _a_88 = U32_BIN(_a_86, +, (u32)_o_43[0]);
    u32 _a_89 = (1ull >= 32 ? 0 : U32_BIN(_a_87, >>, 1ull));
    Term _o_44[1];
    if (spin_pf_num_b2u(e, _o_44, U32_BIN(_a_87, !=, 0ull)) == 0) {
      return 0;
    }
    u32 _a_90 = U32_BIN(_a_88, +, (u32)_o_44[0]);
    u32 _a_91 = (1ull >= 32 ? 0 : U32_BIN(_a_89, >>, 1ull));
    Term _o_45[1];
    if (spin_pf_num_b2u(e, _o_45, U32_BIN(_a_89, !=, 0ull)) == 0) {
      return 0;
    }
    u32 _a_92 = U32_BIN(_a_90, +, (u32)_o_45[0]);
    u32 _a_93 = (1ull >= 32 ? 0 : U32_BIN(_a_91, >>, 1ull));
    Term _o_46[1];
    if (spin_pf_num_b2u(e, _o_46, U32_BIN(_a_91, !=, 0ull)) == 0) {
      return 0;
    }
    u32 _a_94 = U32_BIN(_a_92, +, (u32)_o_46[0]);
    u32 _a_95 = (1ull >= 32 ? 0 : U32_BIN(_a_93, >>, 1ull));
    Term _o_47[1];
    if (spin_pf_num_b2u(e, _o_47, U32_BIN(_a_93, !=, 0ull)) == 0) {
      return 0;
    }
    u32 _a_96 = U32_BIN(_a_94, +, (u32)_o_47[0]);
    u32 _a_97 = (1ull >= 32 ? 0 : U32_BIN(_a_95, >>, 1ull));
    Term _o_48[1];
    if (spin_pf_num_b2u(e, _o_48, U32_BIN(_a_95, !=, 0ull)) == 0) {
      return 0;
    }
    u32 _a_98 = U32_BIN(_a_96, +, (u32)_o_48[0]);
    u32 _a_99 = (1ull >= 32 ? 0 : U32_BIN(_a_97, >>, 1ull));
    Term _o_49[1];
    if (spin_pf_num_b2u(e, _o_49, U32_BIN(_a_97, !=, 0ull)) == 0) {
      return 0;
    }
    u32 _a_100 = U32_BIN(_a_98, +, (u32)_o_49[0]);
    u32 _a_101 = (1ull >= 32 ? 0 : U32_BIN(_a_99, >>, 1ull));
    Term _o_50[1];
    if (spin_pf_num_b2u(e, _o_50, U32_BIN(_a_99, !=, 0ull)) == 0) {
      return 0;
    }
    u32 _a_102 = U32_BIN(_a_100, +, (u32)_o_50[0]);
    u32 _a_103 = (1ull >= 32 ? 0 : U32_BIN(_a_101, >>, 1ull));
    Term _o_51[1];
    if (spin_pf_num_b2u(e, _o_51, U32_BIN(_a_101, !=, 0ull)) == 0) {
      return 0;
    }
    u32 _a_104 = U32_BIN(_a_102, +, (u32)_o_51[0]);
    u32 _a_105 = (1ull >= 32 ? 0 : U32_BIN(_a_103, >>, 1ull));
    Term _o_52[1];
    if (spin_pf_num_b2u(e, _o_52, U32_BIN(_a_103, !=, 0ull)) == 0) {
      return 0;
    }
    u32 _a_106 = U32_BIN(_a_104, +, (u32)_o_52[0]);
    u32 _a_107 = (1ull >= 32 ? 0 : U32_BIN(_a_105, >>, 1ull));
    Term _o_53[1];
    if (spin_pf_num_b2u(e, _o_53, U32_BIN(_a_105, !=, 0ull)) == 0) {
      return 0;
    }
    u32 _a_108 = U32_BIN(_a_106, +, (u32)_o_53[0]);
    u32 _a_109 = (1ull >= 32 ? 0 : U32_BIN(_a_107, >>, 1ull));
    Term _o_54[1];
    if (spin_pf_num_b2u(e, _o_54, U32_BIN(_a_107, !=, 0ull)) == 0) {
      return 0;
    }
    u32 _a_110 = U32_BIN(_a_108, +, (u32)_o_54[0]);
    u32 _a_111 = (1ull >= 32 ? 0 : U32_BIN(_a_109, >>, 1ull));
    Term _o_55[1];
    if (spin_pf_num_b2u(e, _o_55, U32_BIN(_a_109, !=, 0ull)) == 0) {
      return 0;
    }
    u32 _a_112 = U32_BIN(_a_110, +, (u32)_o_55[0]);
    u32 _a_113 = (1ull >= 32 ? 0 : U32_BIN(_a_111, >>, 1ull));
    Term _o_56[1];
    if (spin_pf_num_b2u(e, _o_56, U32_BIN(_a_111, !=, 0ull)) == 0) {
      return 0;
    }
    u32 _a_114 = U32_BIN(_a_112, +, (u32)_o_56[0]);
    u32 _a_115 = (1ull >= 32 ? 0 : U32_BIN(_a_113, >>, 1ull));
    Term _o_57[1];
    if (spin_pf_num_b2u(e, _o_57, U32_BIN(_a_113, !=, 0ull)) == 0) {
      return 0;
    }
    u32 _a_116 = U32_BIN(_a_114, +, (u32)_o_57[0]);
    u32 _a_117 = (1ull >= 32 ? 0 : U32_BIN(_a_115, >>, 1ull));
    Term _o_58[1];
    if (spin_pf_num_b2u(e, _o_58, U32_BIN(_a_115, !=, 0ull)) == 0) {
      return 0;
    }
    u32 _a_118 = U32_BIN(_a_116, +, (u32)_o_58[0]);
    u32 _a_119 = (1ull >= 32 ? 0 : U32_BIN(_a_117, >>, 1ull));
    Term _o_59[1];
    if (spin_pf_num_b2u(e, _o_59, U32_BIN(_a_117, !=, 0ull)) == 0) {
      return 0;
    }
    u32 _a_120 = U32_BIN(_a_118, +, (u32)_o_59[0]);
    u32 _a_121 = (1ull >= 32 ? 0 : U32_BIN(_a_119, >>, 1ull));
    Term _o_60[1];
    if (spin_pf_num_b2u(e, _o_60, U32_BIN(_a_119, !=, 0ull)) == 0) {
      return 0;
    }
    u32 _a_122 = U32_BIN(_a_120, +, (u32)_o_60[0]);
    u32 _a_123 = (1ull >= 32 ? 0 : U32_BIN(_a_121, >>, 1ull));
    Term _o_61[1];
    if (spin_pf_num_b2u(e, _o_61, U32_BIN(_a_121, !=, 0ull)) == 0) {
      return 0;
    }
    u32 _a_124 = U32_BIN(_a_122, +, (u32)_o_61[0]);
    u32 _a_125 = (1ull >= 32 ? 0 : U32_BIN(_a_123, >>, 1ull));
    Term _o_62[1];
    if (spin_pf_num_b2u(e, _o_62, U32_BIN(_a_123, !=, 0ull)) == 0) {
      return 0;
    }
    u32 _a_126 = U32_BIN(_a_124, +, (u32)_o_62[0]);
    Term _o_63[1];
    if (spin_pf_num_b2u(e, _o_63, U32_BIN(_a_125, !=, 0ull)) == 0) {
      return 0;
    }
    u32 _a_127 = U32_BIN(_a_126, +, (u32)_o_63[0]);
    Term _o_64[1];
    if (spin_pf_num_sel(e, _o_64, U32_BIN(_a_0, !=, 0ull), U32_BIN(32ull, +, _a_64), _a_127) == 0) {
      return 0;
    }
    o[0] = (u32)_o_64[0];
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_ln_ratio_norm(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7) {
  u32 _e_0 = r0;
  u32 _d_0 = r1;
  u32 _d_1 = r2;
  u32 _n_0 = r3;
  u32 _n_1 = r4;
  u32 _bb_0 = r5;
  u32 _bb_1 = r6;
  u32 _low_0 = r7;
  for (;;) {
    if (_low_0 == 1) {
      u32 _e2_0 = U32_BIN(_e_0, -, 1ull);
      Term _o_0[2];
      if (spin_pf_num_shl64(e, _o_0, _n_0, _n_1, _e2_0) == 0) {
        return 0;
      }
      Term _o_1[2];
      if (spin_pf_num_shl1(e, _o_1, _d_0, _d_1) == 0) {
        return 0;
      }
      Term _o_2[2];
      if (spin_pf_num_shl1(e, _o_2, (u32)_o_0[0], (u32)_o_0[1]) == 0) {
        return 0;
      }
      Term _o_3[2];
      if (spin_pf_num_add64(e, _o_3, (u32)_o_0[0], (u32)_o_0[1], (u32)_o_2[0], (u32)_o_2[1]) == 0) {
        return 0;
      }
      Term _o_4[1];
      if (spin_pf_num_lt64(e, _o_4, (u32)_o_1[0], (u32)_o_1[1], (u32)_o_3[0], (u32)_o_3[1]) == 0) {
        return 0;
      }
      Term _o_5[1];
      if (spin_Bool_not(e, _o_5, (u32)_o_4[0]) == 0) {
        return 0;
      }
      Term _o_6[3];
      if (spin_pf_num_ln_ratio_fin(e, _o_6, _e2_0, _d_0, _d_1, (u32)_o_0[0], (u32)_o_0[1], (u32)_o_5[0]) == 0) {
        return 0;
      }
      o[0] = (u32)_o_6[0];
      o[1] = (u32)_o_6[1];
      o[2] = (u32)_o_6[2];
    } else {
      Term _o_7[2];
      if (spin_pf_num_shl1(e, _o_7, _d_0, _d_1) == 0) {
        return 0;
      }
      Term _o_8[2];
      if (spin_pf_num_shl1(e, _o_8, _bb_0, _bb_1) == 0) {
        return 0;
      }
      Term _o_9[2];
      if (spin_pf_num_add64(e, _o_9, _bb_0, _bb_1, (u32)_o_8[0], (u32)_o_8[1]) == 0) {
        return 0;
      }
      Term _o_10[1];
      if (spin_pf_num_lt64(e, _o_10, (u32)_o_7[0], (u32)_o_7[1], (u32)_o_9[0], (u32)_o_9[1]) == 0) {
        return 0;
      }
      Term _o_11[1];
      if (spin_Bool_not(e, _o_11, (u32)_o_10[0]) == 0) {
        return 0;
      }
      Term _o_12[3];
      if (spin_pf_num_ln_ratio_fin(e, _o_12, _e_0, _d_0, _d_1, _bb_0, _bb_1, (u32)_o_11[0]) == 0) {
        return 0;
      }
      o[0] = (u32)_o_12[0];
      o[1] = (u32)_o_12[1];
      o[2] = (u32)_o_12[2];
    }
  break;
  }
  return 1;
}

INLINE Term spin_Bool_and(Env e, THR Term* o, u32 r0, u32 r1) {
  u32 _a_0 = r0;
  u32 _b_0 = r1;
  for (;;) {
    if (_a_0 == 0) {
      o[0] = 0;
    } else {
      o[0] = _b_0;
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_ani_x_w(Env e, THR Term* o, u32 r0, u32 r1) {
  u32 _w_0 = r0;
  u32 _w_1 = r1;
  for (;;) {
    Term _o_0[1];
    if (spin_pf_num_mulhi(e, _o_0, _w_1, 1000000ull) == 0) {
      return 0;
    }
    Term _o_1[1];
    if (spin_pf_num_mulhi(e, _o_1, _w_0, 1000000ull) == 0) {
      return 0;
    }
    u32 _p2l_0 = U32_BIN(_w_0, *, 1000000ull);
    u32 _m1_0 = U32_BIN(_p2l_0, +, (u32)_o_0[0]);
    Term _o_2[1];
    if (spin_pf_num_b2u(e, _o_2, U32_BIN(_m1_0, <, _p2l_0)) == 0) {
      return 0;
    }
    u32 _m2_0 = U32_BIN(_m1_0, +, 2147483648ull);
    Term _o_3[1];
    if (spin_pf_num_b2u(e, _o_3, U32_BIN(_m2_0, <, _m1_0)) == 0) {
      return 0;
    }
    Term _a_0 = U32_BIN((u32)_o_1[0], +, (u32)_o_2[0]);
    o[0] = U32_BIN(_a_0, +, (u32)_o_3[0]);
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_put_entry(Env e, THR Term* o, u32 r0, u32 r1, Term r2) {
  u32 _j_0 = r0;
  u32 _x_0 = r1;
  Term _xs_0 = r2;
  for (;;) {
    u32 _one_0 = U32_BIN(_x_0, >=, 1000000ull);
    Term _o_0[1];
    if (spin_pf_core_sel(e, _o_0, _one_0, 0ull, _x_0) == 0) {
      return 0;
    }
    u64 _nd_0 = heap_alloc(e, 1);
    e.mem[_nd_0 + 0] = rfc_seal(e, 44ull);
    e.mem[_nd_0 + 1] = rfc_seal(e, _xs_0);
    Term _a_0 = term_ctr(CID_Con, _nd_0);
    u32 _a_1 = ((u32)(10ull) == 0 ? 0 : (u64)U32_QUO((u32)((u32)_o_0[0]), (u32)(10ull)));
    Term _a_2 = ((u32)(10ull) == 0 ? (u32)_o_0[0] : U32_BIN((u32)_o_0[0], -, U32_QUO((u32)((u32)_o_0[0]), (u32)(10ull)) * 10ull));
    u64 _nd_1 = heap_alloc(e, 1);
    e.mem[_nd_1 + 0] = rfc_seal(e, U32_BIN(_a_2, +, 48ull));
    e.mem[_nd_1 + 1] = rfc_seal(e, _a_0);
    Term _a_3 = term_ctr(CID_Con, _nd_1);
    u32 _a_4 = ((u32)(10ull) == 0 ? 0 : (u64)U32_QUO((u32)(_a_1), (u32)(10ull)));
    Term _a_5 = ((u32)(10ull) == 0 ? _a_1 : U32_BIN(_a_1, -, U32_QUO((u32)(_a_1), (u32)(10ull)) * 10ull));
    u64 _nd_2 = heap_alloc(e, 1);
    e.mem[_nd_2 + 0] = rfc_seal(e, U32_BIN(_a_5, +, 48ull));
    e.mem[_nd_2 + 1] = rfc_seal(e, _a_3);
    Term _a_6 = term_ctr(CID_Con, _nd_2);
    u32 _a_7 = ((u32)(10ull) == 0 ? 0 : (u64)U32_QUO((u32)(_a_4), (u32)(10ull)));
    Term _a_8 = ((u32)(10ull) == 0 ? _a_4 : U32_BIN(_a_4, -, U32_QUO((u32)(_a_4), (u32)(10ull)) * 10ull));
    u64 _nd_3 = heap_alloc(e, 1);
    e.mem[_nd_3 + 0] = rfc_seal(e, U32_BIN(_a_8, +, 48ull));
    e.mem[_nd_3 + 1] = rfc_seal(e, _a_6);
    Term _a_9 = term_ctr(CID_Con, _nd_3);
    u32 _a_10 = ((u32)(10ull) == 0 ? 0 : (u64)U32_QUO((u32)(_a_7), (u32)(10ull)));
    Term _a_11 = ((u32)(10ull) == 0 ? _a_7 : U32_BIN(_a_7, -, U32_QUO((u32)(_a_7), (u32)(10ull)) * 10ull));
    u64 _nd_4 = heap_alloc(e, 1);
    e.mem[_nd_4 + 0] = rfc_seal(e, U32_BIN(_a_11, +, 48ull));
    e.mem[_nd_4 + 1] = rfc_seal(e, _a_9);
    Term _a_12 = term_ctr(CID_Con, _nd_4);
    u32 _a_13 = ((u32)(10ull) == 0 ? 0 : (u64)U32_QUO((u32)(_a_10), (u32)(10ull)));
    Term _a_14 = ((u32)(10ull) == 0 ? _a_10 : U32_BIN(_a_10, -, U32_QUO((u32)(_a_10), (u32)(10ull)) * 10ull));
    u64 _nd_5 = heap_alloc(e, 1);
    e.mem[_nd_5 + 0] = rfc_seal(e, U32_BIN(_a_14, +, 48ull));
    e.mem[_nd_5 + 1] = rfc_seal(e, _a_12);
    Term _a_15 = term_ctr(CID_Con, _nd_5);
    Term _a_16 = ((u32)(10ull) == 0 ? _a_13 : U32_BIN(_a_13, -, U32_QUO((u32)(_a_13), (u32)(10ull)) * 10ull));
    u64 _nd_6 = heap_alloc(e, 1);
    e.mem[_nd_6 + 0] = rfc_seal(e, U32_BIN(_a_16, +, 48ull));
    e.mem[_nd_6 + 1] = rfc_seal(e, _a_15);
    Term _a_17 = term_ctr(CID_Con, _nd_6);
    Term _o_1[1];
    if (spin_pf_core_sel(e, _o_1, _one_0, 49ull, 48ull) == 0) {
      return 0;
    }
    u64 _nd_7 = heap_alloc(e, 1);
    e.mem[_nd_7 + 0] = rfc_seal(e, 46ull);
    e.mem[_nd_7 + 1] = rfc_seal(e, _a_17);
    u64 _nd_8 = heap_alloc(e, 1);
    e.mem[_nd_8 + 0] = rfc_seal(e, (u32)_o_1[0]);
    e.mem[_nd_8 + 1] = rfc_seal(e, term_ctr(CID_Con, _nd_7));
    u64 _nd_9 = heap_alloc(e, 1);
    e.mem[_nd_9 + 0] = rfc_seal(e, 58ull);
    e.mem[_nd_9 + 1] = rfc_seal(e, term_ctr(CID_Con, _nd_8));
    Term _o_2[1];
    if (spin_pf_core_put_num(e, _o_2, _j_0, term_ctr(CID_Con, _nd_9)) == 0) {
      return 0;
    }
    o[0] = _o_2[0];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_is_swap(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, Term r6, u32 r7, u32 r8, u32 r9, u32 r10) {
  u32 _sw_0 = r0;
  u32 _j_0 = r1;
  u32 _a0_0 = r2;
  u32 _a1_0 = r3;
  u32 _a2_0 = r4;
  u32 _a3_0 = r5;
  Term _b_0 = r6;
  u32 _b_1 = r7;
  u32 _b_2 = r8;
  u32 _b_3 = r9;
  u32 _b_4 = r10;
  for (;;) {
    if (_sw_0 == 1) {
      Term _o_0[1];
      if (spin_pf_core_rec_put(e, _o_0, _b_0, U32_BIN(_j_0, -, 1ull), _b_1, _b_2, _b_3, _b_4) == 0) {
        return 0;
      }
      Term _o_1[1];
      if (spin_pf_core_rec_put(e, _o_1, _o_0[0], _j_0, _a0_0, _a1_0, _a2_0, _a3_0) == 0) {
        return 0;
      }
      o[0] = _o_1[0];
      o[1] = U32_BIN(_j_0, -, 1ull);
      o[2] = 1;
    } else {
      o[0] = _b_0;
      o[1] = _j_0;
      o[2] = 0;
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_sn_mode(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, u32 r9, Term r10, Term r11, Term r12, Term r13, Term r14, Term r15) {
  u32 _p1_0 = r0;
  u32 _inb_0 = r1;
  u32 _s_0 = r2;
  u32 _gn_0 = r3;
  u32 _rb_0 = r4;
  u32 _rb_1 = r5;
  u32 _rb_2 = r6;
  u32 _rb_3 = r7;
  u32 _rb_4 = r8;
  u32 _blk_0 = r9;
  Term _a_0 = r10;
  Term _uc_0 = r11;
  Term _tb_0 = r12;
  Term _rc_0 = r13;
  Term _e_0 = r14;
  Term _g_0 = r15;
  for (;;) {
    if (_p1_0 == 1) {
      if (_inb_0 == 1) {
        Term _o_0[1];
        if (spin_pf_core_bump(e, _o_0, U32_BIN(_blk_0, +, 1ull), _gn_0, _rc_0) == 0) {
          return 0;
        }
        o[0] = _a_0;
        o[1] = _uc_0;
        o[2] = _tb_0;
        o[3] = _o_0[0];
        o[4] = _e_0;
        o[5] = _g_0;
        o[6] = 0ull;
        o[7] = 0ull;
        o[8] = 0ull;
        o[9] = 0;
        o[10] = 0ull;
        o[11] = 0ull;
      } else {
        o[0] = _a_0;
        o[1] = _uc_0;
        o[2] = _tb_0;
        o[3] = _rc_0;
        o[4] = _e_0;
        o[5] = _g_0;
        o[6] = 0ull;
        o[7] = 0ull;
        o[8] = 0ull;
        o[9] = 0;
        o[10] = 0ull;
        o[11] = 0ull;
      }
    } else {
      if (_inb_0 == 1) {
        Term _at_0 = blk_loc(e.mem, _g_0);
        Term _at_1 = blk_at(_g_0, _gn_0, 0);
        u32 _c_0 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
        blk_write(e.mem, 0, _at_0, _at_1 + 0, _s_0);
        Term _o_1[1];
        if (spin_pf_core_rb_base(e, _o_1, _s_0, _rb_0, _rb_1, _rb_2, _rb_3, _rb_4) == 0) {
          return 0;
        }
        Term _o_2[12];
        if (spin_pf_core_emit_if(e, _o_2, U32_BIN(_gn_0, >, 0ull), _a_0, _uc_0, _tb_0, _rc_0, _e_0, _g_0, _blk_0, (u32)_o_1[0], _gn_0) == 0) {
          return 0;
        }
        o[0] = _o_2[0];
        o[1] = _o_2[1];
        o[2] = _o_2[2];
        o[3] = _o_2[3];
        o[4] = _o_2[4];
        o[5] = _o_2[5];
        o[6] = (u32)_o_2[6];
        o[7] = (u32)_o_2[7];
        o[8] = (u32)_o_2[8];
        o[9] = (u32)_o_2[9];
        o[10] = (u32)_o_2[10];
        o[11] = (u32)_o_2[11];
      } else {
        Term _at_2 = blk_loc(e.mem, _g_0);
        Term _at_3 = blk_at(_g_0, _gn_0, 0);
        u32 _c_1 = blk_read(e.mem, 0, _at_2, _at_3 + 0);
        blk_write(e.mem, 0, _at_2, _at_3 + 0, _s_0);
        o[0] = _a_0;
        o[1] = _uc_0;
        o[2] = _tb_0;
        o[3] = _rc_0;
        o[4] = _e_0;
        o[5] = _g_0;
        o[6] = 0ull;
        o[7] = 0ull;
        o[8] = 0ull;
        o[9] = 0;
        o[10] = 0ull;
        o[11] = 0ull;
      }
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_rh_k(Env e, THR Term* o, u32 r0, Term r1, u32 r2, u32 r3, u32 r4, Term r5) {
  u32 _occ_0 = r0;
  Term _a_0 = r1;
  u32 _lg_0 = r2;
  u32 _i_0 = r3;
  u32 _k_0 = r4;
  Term _old_0 = r5;
  for (;;) {
    if (_occ_0 == 1) {
      Term _a_1 = (1ull >= 32 ? 0 : U32_BIN(_i_0, <<, 1ull));
      Term _at_0 = blk_loc(e.mem, _old_0);
      Term _at_1 = blk_at(_old_0, U32_BIN(_a_1, +, 1ull), 0);
      u32 _c_0 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
      Term _o_0[4];
      if (spin_pf_core_rh_v(e, _o_0, _a_0, _lg_0, _i_0, _k_0, _old_0, _c_0) == 0) {
        return 0;
      }
      o[0] = _o_0[0];
      o[1] = _o_0[1];
      o[2] = (u32)_o_0[2];
      o[3] = (u32)_o_0[3];
    } else {
      o[0] = _old_0;
      o[1] = _a_0;
      o[2] = _lg_0;
      o[3] = U32_BIN(_i_0, +, 1ull);
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_fmix64(Env e, THR Term* o, u32 r0, u32 r1) {
  u32 _k_0 = r0;
  u32 _k_1 = r1;
  for (;;) {
    Term _o_0[2];
    if (spin_pf_num_fmix_step(e, _o_0, _k_0, _k_1, 4283543511ull, 3981806797ull) == 0) {
      return 0;
    }
    Term _o_1[2];
    if (spin_pf_num_fmix_step(e, _o_1, (u32)_o_0[0], (u32)_o_0[1], 3301882366ull, 444984403ull) == 0) {
      return 0;
    }
    Term _o_2[2];
    if (spin_pf_num_fmix_fin(e, _o_2, (u32)_o_1[0], (u32)_o_1[1]) == 0) {
      return 0;
    }
    o[0] = (u32)_o_2[0];
    o[1] = (u32)_o_2[1];
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_xor64(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3) {
  u32 _a_0 = r0;
  u32 _a_1 = r1;
  u32 _b_0 = r2;
  u32 _b_1 = r3;
  for (;;) {
    o[0] = U32_BIN(_a_0, ^, _b_0);
    o[1] = U32_BIN(_a_1, ^, _b_1);
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_rg3(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, Term r3, u32 r4) {
  u32 _o_0 = r0;
  u32 _x0_0 = r1;
  u32 _x1_0 = r2;
  Term _r_0 = r3;
  u32 _r_1 = r4;
  for (;;) {
    Term _at_0 = blk_loc(e.mem, _r_0);
    Term _at_1 = blk_at(_r_0, U32_BIN(_o_0, +, 3ull), 0);
    u32 _c_0 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
    Term _o_1[5];
    if (spin_pf_core_rg4(e, _o_1, _x0_0, _x1_0, _r_1, _r_0, _c_0) == 0) {
      return 0;
    }
    o[0] = _o_1[0];
    o[1] = (u32)_o_1[1];
    o[2] = (u32)_o_1[2];
    o[3] = (u32)_o_1[3];
    o[4] = (u32)_o_1[4];
  break;
  }
  return 1;
}

INLINE Term spin_pf_sel_sh_go(Env e, THR Term* o, Term r0, u32 r1, u32 r2, u32 r3, Term r4, u32 r5, u32 r6) {
  Term _n_0 = r0;
  u32 _it_0 = r1;
  u32 _c_0 = r2;
  u32 _mn_0 = r3;
  Term _st_0 = r4;
  u32 _st_1 = r5;
  u32 _st_2 = r6;
  WL_SPIN
    if (_n_0 == 0) {
      o[0] = _st_0;
      o[1] = _st_1;
      o[2] = _st_2;
    } else {
      Term _p_0 = (_n_0 - 1);
      Term _o_0[3];
      if (spin_pf_sel_sh_step(e, _o_0, _it_0, _c_0, _mn_0, _st_0, _st_1, _st_2) == 0) {
        return 0;
      }
      r0 = _p_0;
      r1 = _it_0;
      r2 = _c_0;
      r3 = _mn_0;
      r4 = _o_0[0];
      r5 = (u32)_o_0[1];
      r6 = (u32)_o_0[2];
      _n_0 = r0;
      _it_0 = r1;
      _c_0 = r2;
      _mn_0 = r3;
      _st_0 = r4;
      _st_1 = r5;
      _st_2 = r6;
      WL_AGAIN(spin_pf_sel_sh_go);
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_sel_sh_fin(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, Term r6, u32 r7, u32 r8) {
  u32 _it_0 = r0;
  u32 _c_0 = r1;
  u32 _mn_0 = r2;
  u32 _x_0 = r3;
  u32 _tn_0 = r4;
  u32 _nmax_0 = r5;
  Term _st_0 = r6;
  u32 _st_1 = r7;
  u32 _st_2 = r8;
  for (;;) {
    Term _o_0[1];
    if (spin_pf_core_rec_put(e, _o_0, _st_0, _st_1, _it_0, _c_0, _mn_0, _x_0) == 0) {
      return 0;
    }
    Term _o_1[1];
    if (spin_U32_min(e, _o_1, U32_BIN(_tn_0, +, 1ull), _nmax_0) == 0) {
      return 0;
    }
    o[0] = _o_0[0];
    o[1] = (u32)_o_1[0];
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_mul32(Env e, THR Term* o, u32 r0, u32 r1) {
  u32 _x_0 = r0;
  u32 _y_0 = r1;
  for (;;) {
    Term _o_0[1];
    if (spin_pf_num_mulhi(e, _o_0, _x_0, _y_0) == 0) {
      return 0;
    }
    o[0] = (u32)_o_0[0];
    o[1] = U32_BIN(_x_0, *, _y_0);
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_eq64(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3) {
  u32 _a_0 = r0;
  u32 _a_1 = r1;
  u32 _b_0 = r2;
  u32 _b_1 = r3;
  for (;;) {
    Term _o_0[1];
    if (spin_Bool_and(e, _o_0, U32_BIN(_a_0, ==, _b_0), U32_BIN(_a_1, ==, _b_1)) == 0) {
      return 0;
    }
    o[0] = (u32)_o_0[0];
  break;
  }
  return 1;
}

INLINE Term spin_pf_sel_ts_ins(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, Term r6) {
  u32 _it_0 = r0;
  u32 _c_0 = r1;
  u32 _mn_0 = r2;
  u32 _x_0 = r3;
  u32 _tn_0 = r4;
  u32 _nmax_0 = r5;
  Term _t_0 = r6;
  for (;;) {
    Term _o_0[1];
    if (spin_U32_min(e, _o_0, _tn_0, U32_BIN(_nmax_0, -, 1ull)) == 0) {
      return 0;
    }
    Term _o_1[3];
    if (spin_pf_sel_sh_go(e, _o_1, ((u64)((u32)_o_0[0])), _it_0, _c_0, _mn_0, _t_0, (u32)_o_0[0], 1) == 0) {
      return 0;
    }
    Term _o_2[2];
    if (spin_pf_sel_sh_fin(e, _o_2, _it_0, _c_0, _mn_0, _x_0, _tn_0, _nmax_0, _o_1[0], (u32)_o_1[1], (u32)_o_1[2]) == 0) {
      return 0;
    }
    o[0] = _o_2[0];
    o[1] = (u32)_o_2[1];
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_ln_ratio(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3) {
  u32 _d_0 = r0;
  u32 _d_1 = r1;
  u32 _n_0 = r2;
  u32 _n_1 = r3;
  for (;;) {
    Term _o_0[1];
    if (spin_pf_num_bitlen64(e, _o_0, _d_0, _d_1) == 0) {
      return 0;
    }
    Term _o_1[1];
    if (spin_pf_num_bitlen64(e, _o_1, _n_0, _n_1) == 0) {
      return 0;
    }
    u32 _e_0 = U32_BIN((u32)_o_0[0], -, (u32)_o_1[0]);
    Term _o_2[2];
    if (spin_pf_num_shl64(e, _o_2, _n_0, _n_1, _e_0) == 0) {
      return 0;
    }
    Term _o_3[1];
    if (spin_pf_num_lt64(e, _o_3, _d_0, _d_1, (u32)_o_2[0], (u32)_o_2[1]) == 0) {
      return 0;
    }
    Term _o_4[3];
    if (spin_pf_num_ln_ratio_norm(e, _o_4, _e_0, _d_0, _d_1, _n_0, _n_1, (u32)_o_2[0], (u32)_o_2[1], (u32)_o_3[0]) == 0) {
      return 0;
    }
    o[0] = (u32)_o_4[0];
    o[1] = (u32)_o_4[1];
    o[2] = (u32)_o_4[2];
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_div3_small(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3) {
  u32 _a_0 = r0;
  u32 _a_1 = r1;
  u32 _a_2 = r2;
  u32 _m_0 = r3;
  for (;;) {
    u32 _qi_0 = ((u32)(_m_0) == 0 ? 0 : (u64)U32_QUO((u32)(_a_0), (u32)(_m_0)));
    u32 _ri_0 = ((u32)(_m_0) == 0 ? _a_0 : U32_BIN(_a_0, -, U32_QUO((u32)(_a_0), (u32)(_m_0)) * _m_0));
    Term _a_3 = (16ull >= 32 ? 0 : U32_BIN(_ri_0, <<, 16ull));
    Term _a_4 = (16ull >= 32 ? 0 : U32_BIN(_a_1, >>, 16ull));
    u32 _d3_0 = U32_BIN(_a_3, |, _a_4);
    u32 _q3_0 = ((u32)(_m_0) == 0 ? 0 : (u64)U32_QUO((u32)(_d3_0), (u32)(_m_0)));
    Term _a_5 = ((u32)(_m_0) == 0 ? _d3_0 : U32_BIN(_d3_0, -, U32_QUO((u32)(_d3_0), (u32)(_m_0)) * _m_0));
    Term _a_6 = (16ull >= 32 ? 0 : U32_BIN(_a_5, <<, 16ull));
    Term _a_7 = U32_BIN(_a_1, &, 65535ull);
    u32 _t2_0 = U32_BIN(_a_6, |, _a_7);
    u32 _q2_0 = ((u32)(_m_0) == 0 ? 0 : (u64)U32_QUO((u32)(_t2_0), (u32)(_m_0)));
    Term _a_8 = ((u32)(_m_0) == 0 ? _t2_0 : U32_BIN(_t2_0, -, U32_QUO((u32)(_t2_0), (u32)(_m_0)) * _m_0));
    Term _a_9 = (16ull >= 32 ? 0 : U32_BIN(_a_8, <<, 16ull));
    Term _a_10 = (16ull >= 32 ? 0 : U32_BIN(_a_2, >>, 16ull));
    u32 _t1_0 = U32_BIN(_a_9, |, _a_10);
    u32 _q1_0 = ((u32)(_m_0) == 0 ? 0 : (u64)U32_QUO((u32)(_t1_0), (u32)(_m_0)));
    Term _a_11 = ((u32)(_m_0) == 0 ? _t1_0 : U32_BIN(_t1_0, -, U32_QUO((u32)(_t1_0), (u32)(_m_0)) * _m_0));
    Term _a_12 = (16ull >= 32 ? 0 : U32_BIN(_a_11, <<, 16ull));
    Term _a_13 = U32_BIN(_a_2, &, 65535ull);
    u32 _t0_0 = U32_BIN(_a_12, |, _a_13);
    u32 _q0_0 = ((u32)(_m_0) == 0 ? 0 : (u64)U32_QUO((u32)(_t0_0), (u32)(_m_0)));
    Term _a_14 = (16ull >= 32 ? 0 : U32_BIN(_q3_0, <<, 16ull));
    Term _a_15 = (16ull >= 32 ? 0 : U32_BIN(_q1_0, <<, 16ull));
    o[0] = _qi_0;
    o[1] = U32_BIN(_a_14, |, _q2_0);
    o[2] = U32_BIN(_a_15, |, _q0_0);
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_ani_of(Env e, THR Term* o, u32 r0, u32 r1, u32 r2) {
  u32 _z_0 = r0;
  u32 _z_1 = r1;
  u32 _z_2 = r2;
  for (;;) {
    Term _o_0[1];
    if (spin_Bool_and(e, _o_0, U32_BIN(_z_1, ==, 0ull), U32_BIN(_z_2, ==, 0ull)) == 0) {
      return 0;
    }
    Term _o_1[1];
    if (spin_Bool_and(e, _o_1, U32_BIN(_z_0, ==, 0ull), (u32)_o_0[0]) == 0) {
      return 0;
    }
    Term _o_2[1];
    if (spin_Bool_not(e, _o_2, (u32)_o_0[0]) == 0) {
      return 0;
    }
    Term _o_3[1];
    if (spin_Bool_and(e, _o_3, U32_BIN(_z_0, ==, 1ull), (u32)_o_2[0]) == 0) {
      return 0;
    }
    Term _a_0 = U32_BIN(_z_0, >, 1ull);
    Term _o_4[2];
    if (spin_pf_num_sub64(e, _o_4, 0ull, 0ull, _z_1, _z_2) == 0) {
      return 0;
    }
    o[0] = (u32)_o_1[0];
    o[1] = (((u32)_o_3[0]) | (_a_0));
    o[2] = (u32)_o_4[0];
    o[3] = (u32)_o_4[1];
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_ani_ge(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6) {
  u32 _a_0 = r0;
  u32 _a_1 = r1;
  u32 _a_2 = r2;
  u32 _a_3 = r3;
  u32 _t_one_0 = r4;
  u32 _t_fx_0 = r5;
  u32 _t_fx_1 = r6;
  for (;;) {
    if (_a_0 == 1) {
      o[0] = 1;
    } else {
      if (_a_1 == 1) {
        o[0] = 0;
      } else {
        if (_t_one_0 == 1) {
          o[0] = 0;
        } else {
          Term _o_0[1];
          if (spin_pf_num_lt64(e, _o_0, _a_2, _a_3, _t_fx_0, _t_fx_1) == 0) {
            return 0;
          }
          Term _o_1[1];
          if (spin_Bool_not(e, _o_1, (u32)_o_0[0]) == 0) {
            return 0;
          }
          o[0] = (u32)_o_1[0];
        }
      }
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_ani_x(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3) {
  u32 _a_0 = r0;
  u32 _a_1 = r1;
  u32 _a_2 = r2;
  u32 _a_3 = r3;
  for (;;) {
    if (_a_0 == 1) {
      o[0] = 1000000ull;
    } else {
      Term _o_0[1];
      if (spin_pf_num_ani_x_w(e, _o_0, _a_2, _a_3) == 0) {
        return 0;
      }
      o[0] = (u32)_o_0[0];
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_fr_keep(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, Term r6) {
  u32 _ok_0 = r0;
  u32 _raw_0 = r1;
  u32 _a_0 = r2;
  u32 _c_0 = r3;
  u32 _mn_0 = r4;
  u32 _x_0 = r5;
  Term _row_0 = r6;
  for (;;) {
    if (_ok_0 == 1) {
      if (_raw_0 == 0) {
        Term _o_0[1];
        if (spin_pf_core_put_entry(e, _o_0, U32_BIN(_a_0, +, 1ull), _x_0, _row_0) == 0) {
          return 0;
        }
        o[0] = _o_0[0];
      } else {
        u64 _nd_0 = heap_alloc(e, 1);
        e.mem[_nd_0 + 0] = rfc_seal(e, _x_0);
        e.mem[_nd_0 + 1] = rfc_seal(e, _row_0);
        u64 _nd_1 = heap_alloc(e, 1);
        e.mem[_nd_1 + 0] = rfc_seal(e, _mn_0);
        e.mem[_nd_1 + 1] = rfc_seal(e, term_ctr(CID_Con, _nd_0));
        u64 _nd_2 = heap_alloc(e, 1);
        e.mem[_nd_2 + 0] = rfc_seal(e, _c_0);
        e.mem[_nd_2 + 1] = rfc_seal(e, term_ctr(CID_Con, _nd_1));
        u64 _nd_3 = heap_alloc(e, 1);
        e.mem[_nd_3 + 0] = rfc_seal(e, _a_0);
        e.mem[_nd_3 + 1] = rfc_seal(e, term_ctr(CID_Con, _nd_2));
        o[0] = term_ctr(CID_Con, _nd_3);
      }
    } else {
      o[0] = _row_0;
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_is_cmp(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, Term r5, u32 r6, u32 r7, u32 r8, u32 r9) {
  u32 _j_0 = r0;
  u32 _a0_0 = r1;
  u32 _a1_0 = r2;
  u32 _a2_0 = r3;
  u32 _a3_0 = r4;
  Term _b_0 = r5;
  u32 _b_1 = r6;
  u32 _b_2 = r7;
  u32 _b_3 = r8;
  u32 _b_4 = r9;
  for (;;) {
    Term _o_0[1];
    if (spin_Bool_and(e, _o_0, U32_BIN(_a0_0, ==, _b_1), U32_BIN(_a1_0, >, _b_2)) == 0) {
      return 0;
    }
    Term _a_0 = U32_BIN(_a0_0, >, _b_1);
    Term _o_1[3];
    if (spin_pf_core_is_swap(e, _o_1, ((_a_0) | ((u32)_o_0[0])), _j_0, _a0_0, _a1_0, _a2_0, _a3_0, _b_0, _b_1, _b_2, _b_3, _b_4) == 0) {
      return 0;
    }
    o[0] = _o_1[0];
    o[1] = (u32)_o_1[1];
    o[2] = (u32)_o_1[2];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_uc_if(Env e, THR Term* o, u32 r0, u32 r1, Term r2) {
  u32 _c_0 = r0;
  u32 _s_0 = r1;
  Term _uc_0 = r2;
  for (;;) {
    if (_c_0 == 1) {
      Term _o_0[1];
      if (spin_pf_core_bump(e, _o_0, _s_0, 1ull, _uc_0) == 0) {
        return 0;
      }
      o[0] = _o_0[0];
    } else {
      o[0] = _uc_0;
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_rowblk(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5) {
  u32 _b_0 = r0;
  u32 _rb_0 = r1;
  u32 _rb_1 = r2;
  u32 _rb_2 = r3;
  u32 _rb_3 = r4;
  u32 _rb_4 = r5;
  for (;;) {
    Term _a_0 = U32_BIN(_b_0, <, _rb_0);
    Term _a_1 = U32_BIN(_b_0, >=, _rb_1);
    Term _a_2 = U32_BIN(_b_0, -, _rb_0);
    Term _o_0[1];
    if (spin_U32_min(e, _o_0, _rb_4, ((u32)(_rb_2) == 0 ? 0 : (u64)U32_QUO((u32)(_a_2), (u32)(_rb_2)))) == 0) {
      return 0;
    }
    Term _o_1[1];
    if (spin_pf_core_sel(e, _o_1, ((_a_0) | (_a_1)), 4294967295ull, (u32)_o_0[0]) == 0) {
      return 0;
    }
    o[0] = (u32)_o_1[0];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_sn_blk(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, Term r8, Term r9, Term r10, Term r11, Term r12, Term r13, u32 r14) {
  u32 _mode_0 = r0;
  u32 _s_0 = r1;
  u32 _gn_0 = r2;
  u32 _rb_0 = r3;
  u32 _rb_1 = r4;
  u32 _rb_2 = r5;
  u32 _rb_3 = r6;
  u32 _rb_4 = r7;
  Term _a_0 = r8;
  Term _uc_0 = r9;
  Term _rc_0 = r10;
  Term _e_0 = r11;
  Term _g_0 = r12;
  Term _r_0 = r13;
  u32 _r_1 = r14;
  for (;;) {
    Term _o_0[12];
    if (spin_pf_core_sn_mode(e, _o_0, U32_BIN(_mode_0, ==, 0ull), U32_BIN(_r_1, !=, 4294967295ull), _s_0, _gn_0, _rb_0, _rb_1, _rb_2, _rb_3, _rb_4, _r_1, _a_0, _uc_0, _r_0, _rc_0, _e_0, _g_0) == 0) {
      return 0;
    }
    o[0] = _o_0[0];
    o[1] = _o_0[1];
    o[2] = _o_0[2];
    o[3] = _o_0[3];
    o[4] = _o_0[4];
    o[5] = _o_0[5];
    o[6] = (u32)_o_0[6];
    o[7] = (u32)_o_0[7];
    o[8] = (u32)_o_0[8];
    o[9] = (u32)_o_0[9];
    o[10] = (u32)_o_0[10];
    o[11] = (u32)_o_0[11];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_sn_set(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, Term r5, Term r6, Term r7, Term r8, Term r9, Term r10, u32 r11, u32 r12, u32 r13, u32 r14, u32 r15, u32 r16) {
  u32 _i_0 = r0;
  u32 _hi_0 = r1;
  u32 _lo_0 = r2;
  u32 _ls_0 = r3;
  u32 _gn_0 = r4;
  Term _st_0 = r5;
  Term _st_1 = r6;
  Term _st_2 = r7;
  Term _st_3 = r8;
  Term _st_4 = r9;
  Term _st_5 = r10;
  u32 _st_6 = r11;
  u32 _st_7 = r12;
  u32 _st_8 = r13;
  u32 _st_9 = r14;
  u32 _st_10 = r15;
  u32 _st_11 = r16;
  for (;;) {
    o[0] = _st_0;
    o[1] = _st_1;
    o[2] = _st_2;
    o[3] = _st_3;
    o[4] = _st_4;
    o[5] = _st_5;
    o[6] = U32_BIN(_i_0, +, 1ull);
    o[7] = _hi_0;
    o[8] = _lo_0;
    o[9] = 1;
    o[10] = _ls_0;
    o[11] = _gn_0;
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_rh_rd(Env e, THR Term* o, Term r0, u32 r1, u32 r2, Term r3, u32 r4) {
  Term _a_0 = r0;
  u32 _lg_0 = r1;
  u32 _i_0 = r2;
  Term _r_0 = r3;
  u32 _r_1 = r4;
  for (;;) {
    Term _o_0[4];
    if (spin_pf_core_rh_k(e, _o_0, U32_BIN(_r_1, !=, 0ull), _a_0, _lg_0, _i_0, _r_1, _r_0) == 0) {
      return 0;
    }
    o[0] = _o_0[0];
    o[1] = _o_0[1];
    o[2] = (u32)_o_0[2];
    o[3] = (u32)_o_0[3];
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_minhash_fin(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3) {
  u32 _h1_0 = r0;
  u32 _h1_1 = r1;
  u32 _h2_0 = r2;
  u32 _h2_1 = r3;
  for (;;) {
    Term _o_0[2];
    if (spin_pf_num_fmix64(e, _o_0, _h1_0, _h1_1) == 0) {
      return 0;
    }
    Term _o_1[2];
    if (spin_pf_num_fmix64(e, _o_1, _h2_0, _h2_1) == 0) {
      return 0;
    }
    Term _o_2[2];
    if (spin_pf_num_add64(e, _o_2, (u32)_o_0[0], (u32)_o_0[1], (u32)_o_1[0], (u32)_o_1[1]) == 0) {
      return 0;
    }
    Term _o_3[2];
    if (spin_pf_num_add64(e, _o_3, (u32)_o_1[0], (u32)_o_1[1], (u32)_o_2[0], (u32)_o_2[1]) == 0) {
      return 0;
    }
    Term _o_4[2];
    if (spin_pf_num_xor64(e, _o_4, (u32)_o_2[0], (u32)_o_2[1], (u32)_o_3[0], (u32)_o_3[1]) == 0) {
      return 0;
    }
    o[0] = (u32)_o_4[0];
    o[1] = (u32)_o_4[1];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_rg2(Env e, THR Term* o, u32 r0, u32 r1, Term r2, u32 r3) {
  u32 _o_0 = r0;
  u32 _x0_0 = r1;
  Term _r_0 = r2;
  u32 _r_1 = r3;
  for (;;) {
    Term _at_0 = blk_loc(e.mem, _r_0);
    Term _at_1 = blk_at(_r_0, U32_BIN(_o_0, +, 2ull), 0);
    u32 _c_0 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
    Term _o_1[5];
    if (spin_pf_core_rg3(e, _o_1, _o_0, _x0_0, _r_1, _r_0, _c_0) == 0) {
      return 0;
    }
    o[0] = _o_1[0];
    o[1] = (u32)_o_1[1];
    o[2] = (u32)_o_1[2];
    o[3] = (u32)_o_1[3];
    o[4] = (u32)_o_1[4];
  break;
  }
  return 1;
}

INLINE Term spin_pf_sel_ts_keep(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, Term r7) {
  u32 _ok_0 = r0;
  u32 _it_0 = r1;
  u32 _c_0 = r2;
  u32 _mn_0 = r3;
  u32 _x_0 = r4;
  u32 _tn_0 = r5;
  u32 _nmax_0 = r6;
  Term _t_0 = r7;
  for (;;) {
    if (_ok_0 == 1) {
      Term _o_0[2];
      if (spin_pf_sel_ts_ins(e, _o_0, _it_0, _c_0, _mn_0, _x_0, _tn_0, _nmax_0, _t_0) == 0) {
        return 0;
      }
      o[0] = _o_0[0];
      o[1] = (u32)_o_0[1];
    } else {
      o[0] = _t_0;
      o[1] = _tn_0;
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_sel_eo_r(Env e, THR Term* o, Term r0, u32 r1, Term r2, u32 r3, u32 r4, u32 r5, u32 r6) {
  Term _out_0 = r0;
  u32 _j_0 = r1;
  Term _r_0 = r2;
  u32 _r_1 = r3;
  u32 _r_2 = r4;
  u32 _r_3 = r5;
  u32 _r_4 = r6;
  for (;;) {
    Term _o_0[1];
    if (spin_pf_core_put_entry(e, _o_0, U32_BIN(_r_1, +, 1ull), _r_4, _out_0) == 0) {
      return 0;
    }
    o[0] = _r_0;
    o[1] = _o_0[0];
    o[2] = _j_0;
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_fp_k(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5) {
  u32 _p_0 = r0;
  u32 _p_1 = r1;
  u32 _p_2 = r2;
  u32 _p_3 = r3;
  u32 _p_4 = r4;
  u32 _p_5 = r5;
  for (;;) {
    o[0] = _p_1;
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_ani(Env e, THR Term* o, u32 r0, u32 r1, u32 r2) {
  u32 _c_0 = r0;
  u32 _m_0 = r1;
  u32 _k_0 = r2;
  for (;;) {
    u32 _n_0 = (31ull >= 32 ? 0 : U32_BIN(_c_0, >>, 31ull));
    u32 _n_1 = (1ull >= 32 ? 0 : U32_BIN(_c_0, <<, 1ull));
    Term _o_0[2];
    if (spin_pf_num_add64(e, _o_0, 0ull, _c_0, 0ull, _m_0) == 0) {
      return 0;
    }
    Term _o_1[3];
    if (spin_pf_num_ln_ratio(e, _o_1, (u32)_o_0[0], (u32)_o_0[1], _n_0, _n_1) == 0) {
      return 0;
    }
    Term _o_2[3];
    if (spin_pf_num_div3_small(e, _o_2, (u32)_o_1[0], (u32)_o_1[1], (u32)_o_1[2], _k_0) == 0) {
      return 0;
    }
    Term _o_3[4];
    if (spin_pf_num_ani_of(e, _o_3, (u32)_o_2[0], (u32)_o_2[1], (u32)_o_2[2]) == 0) {
      return 0;
    }
    o[0] = (u32)_o_3[0];
    o[1] = (u32)_o_3[1];
    o[2] = (u32)_o_3[2];
    o[3] = (u32)_o_3[3];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_fr_ani(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, u32 r9, u32 r10, u32 r11, u32 r12, Term r13) {
  u32 _a_0 = r0;
  u32 _c_0 = r1;
  u32 _mn_0 = r2;
  u32 _p_0 = r3;
  u32 _p_1 = r4;
  u32 _p_2 = r5;
  u32 _p_3 = r6;
  u32 _p_4 = r7;
  u32 _p_5 = r8;
  u32 _an_0 = r9;
  u32 _an_1 = r10;
  u32 _an_2 = r11;
  u32 _an_3 = r12;
  Term _row_0 = r13;
  for (;;) {
    Term _o_0[1];
    if (spin_pf_num_ani_ge(e, _o_0, _an_0, _an_1, _an_2, _an_3, _p_2, _p_3, _p_4) == 0) {
      return 0;
    }
    Term _o_1[1];
    if (spin_pf_num_ani_x(e, _o_1, _an_0, _an_1, _an_2, _an_3) == 0) {
      return 0;
    }
    Term _o_2[1];
    if (spin_pf_core_fr_keep(e, _o_2, (u32)_o_0[0], U32_BIN(_p_5, !=, 0ull), _a_0, _c_0, _mn_0, (u32)_o_1[0], _row_0) == 0) {
      return 0;
    }
    o[0] = _o_2[0];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_is_b(Env e, THR Term* o, u32 r0, Term r1, u32 r2, u32 r3, u32 r4, u32 r5) {
  u32 _j_0 = r0;
  Term _a_0 = r1;
  u32 _a_1 = r2;
  u32 _a_2 = r3;
  u32 _a_3 = r4;
  u32 _a_4 = r5;
  for (;;) {
    Term _o_0[5];
    if (spin_pf_core_rec_get(e, _o_0, _a_0, _j_0) == 0) {
      return 0;
    }
    Term _o_1[3];
    if (spin_pf_core_is_cmp(e, _o_1, _j_0, _a_1, _a_2, _a_3, _a_4, _o_0[0], (u32)_o_0[1], (u32)_o_0[2], (u32)_o_0[3], (u32)_o_0[4]) == 0) {
      return 0;
    }
    o[0] = _o_1[0];
    o[1] = (u32)_o_1[1];
    o[2] = (u32)_o_1[2];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_sn_new(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, u32 r9, u32 r10, u32 r11, u32 r12, Term r13, Term r14, Term r15, Term r16, Term r17, Term r18) {
  u32 _isnew_0 = r0;
  u32 _mode_0 = r1;
  u32 _i_0 = r2;
  u32 _hi_0 = r3;
  u32 _lo_0 = r4;
  u32 _s_0 = r5;
  u32 _gn_0 = r6;
  u32 _ls_0 = r7;
  u32 _rb_0 = r8;
  u32 _rb_1 = r9;
  u32 _rb_2 = r10;
  u32 _rb_3 = r11;
  u32 _rb_4 = r12;
  Term _a_0 = r13;
  Term _uc_0 = r14;
  Term _tb_0 = r15;
  Term _rc_0 = r16;
  Term _e_0 = r17;
  Term _g_0 = r18;
  for (;;) {
    if (_isnew_0 == 1) {
      Term _o_0[1];
      if (spin_pf_core_uc_if(e, _o_0, U32_BIN(_mode_0, ==, 0ull), _s_0, _uc_0) == 0) {
        return 0;
      }
      Term _o_1[1];
      if (spin_pf_core_rowblk(e, _o_1, _s_0, _rb_0, _rb_1, _rb_2, _rb_3, _rb_4) == 0) {
        return 0;
      }
      Term _o_2[12];
      if (spin_pf_core_sn_blk(e, _o_2, _mode_0, _s_0, _gn_0, _rb_0, _rb_1, _rb_2, _rb_3, _rb_4, _a_0, _o_0[0], _rc_0, _e_0, _g_0, _tb_0, (u32)_o_1[0]) == 0) {
        return 0;
      }
      Term _o_3[12];
      if (spin_pf_core_sn_set(e, _o_3, _i_0, _hi_0, _lo_0, _s_0, U32_BIN(_gn_0, +, 1ull), _o_2[0], _o_2[1], _o_2[2], _o_2[3], _o_2[4], _o_2[5], (u32)_o_2[6], (u32)_o_2[7], (u32)_o_2[8], (u32)_o_2[9], (u32)_o_2[10], (u32)_o_2[11]) == 0) {
        return 0;
      }
      o[0] = _o_3[0];
      o[1] = _o_3[1];
      o[2] = _o_3[2];
      o[3] = _o_3[3];
      o[4] = _o_3[4];
      o[5] = _o_3[5];
      o[6] = (u32)_o_3[6];
      o[7] = (u32)_o_3[7];
      o[8] = (u32)_o_3[8];
      o[9] = (u32)_o_3[9];
      o[10] = (u32)_o_3[10];
      o[11] = (u32)_o_3[11];
    } else {
      o[0] = _a_0;
      o[1] = _uc_0;
      o[2] = _tb_0;
      o[3] = _rc_0;
      o[4] = _e_0;
      o[5] = _g_0;
      o[6] = U32_BIN(_i_0, +, 1ull);
      o[7] = _hi_0;
      o[8] = _lo_0;
      o[9] = 1;
      o[10] = _ls_0;
      o[11] = _gn_0;
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_hp_empty(Env e, THR Term* o, u32 r0, Term r1, u32 r2, u32 r3, u32 r4, u32 r5) {
  u32 _e_0 = r0;
  Term _a_0 = r1;
  u32 _key_0 = r2;
  u32 _d_0 = r3;
  u32 _i_0 = r4;
  u32 _mask_0 = r5;
  for (;;) {
    if (_e_0 == 1) {
      u32 _o_0 = (1ull >= 32 ? 0 : U32_BIN(_i_0, <<, 1ull));
      Term _at_0 = blk_loc(e.mem, _a_0);
      Term _at_1 = blk_at(_a_0, _o_0, 0);
      u32 _c_0 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
      blk_write(e.mem, 0, _at_0, _at_1 + 0, _key_0);
      Term _at_2 = blk_loc(e.mem, _a_0);
      Term _at_3 = blk_at(_a_0, U32_BIN(_o_0, +, 1ull), 0);
      u32 _c_1 = blk_read(e.mem, 0, _at_2, _at_3 + 0);
      blk_write(e.mem, 0, _at_2, _at_3 + 0, _d_0);
      o[0] = 0;
      o[1] = _a_0;
      o[2] = _key_0;
      o[3] = _d_0;
      o[4] = _i_0;
      o[5] = _mask_0;
      o[6] = 1;
    } else {
      Term _a_1 = U32_BIN(_i_0, +, 1ull);
      o[0] = 1;
      o[1] = _a_0;
      o[2] = _key_0;
      o[3] = _d_0;
      o[4] = U32_BIN(_a_1, &, _mask_0);
      o[5] = _mask_0;
      o[6] = 0;
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_rh_step(Env e, THR Term* o, Term r0, Term r1, u32 r2, u32 r3) {
  Term _st_0 = r0;
  Term _st_1 = r1;
  u32 _st_2 = r2;
  u32 _st_3 = r3;
  for (;;) {
    Term _at_0 = blk_loc(e.mem, _st_0);
    Term _at_1 = blk_at(_st_0, (1ull >= 32 ? 0 : U32_BIN(_st_3, <<, 1ull)), 0);
    u32 _c_0 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
    Term _o_0[4];
    if (spin_pf_core_rh_rd(e, _o_0, _st_1, _st_2, _st_3, _st_0, _c_0) == 0) {
      return 0;
    }
    o[0] = _o_0[0];
    o[1] = _o_0[1];
    o[2] = (u32)_o_0[2];
    o[3] = (u32)_o_0[3];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_put_at(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, Term r4, Term r5, u32 r6) {
  u32 _khi_0 = r0;
  u32 _klo_0 = r1;
  u32 _q_0 = r2;
  u32 _s_0 = r3;
  Term _out_0 = r4;
  Term _r_0 = r5;
  u32 _r_1 = r6;
  for (;;) {
    Term _at_0 = blk_loc(e.mem, _out_0);
    Term _at_1 = blk_at(_out_0, _r_1, 0);
    u32 _c_0 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
    blk_write(e.mem, 0, _at_0, _at_1 + 0, _khi_0);
    Term _at_2 = blk_loc(e.mem, _out_0);
    Term _at_3 = blk_at(_out_0, U32_BIN(_r_1, +, 1ull), 0);
    u32 _c_1 = blk_read(e.mem, 0, _at_2, _at_3 + 0);
    blk_write(e.mem, 0, _at_2, _at_3 + 0, _klo_0);
    Term _at_4 = blk_loc(e.mem, _out_0);
    Term _at_5 = blk_at(_out_0, U32_BIN(_r_1, +, 2ull), 0);
    u32 _c_2 = blk_read(e.mem, 0, _at_4, _at_5 + 0);
    blk_write(e.mem, 0, _at_4, _at_5 + 0, _s_0);
    Term _at_6 = blk_loc(e.mem, _r_0);
    Term _at_7 = blk_at(_r_0, _q_0, 0);
    u32 _c_3 = blk_read(e.mem, 0, _at_6, _at_7 + 0);
    blk_write(e.mem, 0, _at_6, _at_7 + 0, U32_BIN(_r_1, +, 3ull));
    o[0] = _out_0;
    o[1] = _r_0;
    o[2] = _s_0;
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_rotl31(Env e, THR Term* o, u32 r0, u32 r1) {
  u32 _a_0 = r0;
  u32 _a_1 = r1;
  for (;;) {
    Term _a_2 = (31ull >= 32 ? 0 : U32_BIN(_a_0, <<, 31ull));
    Term _a_3 = (1ull >= 32 ? 0 : U32_BIN(_a_1, >>, 1ull));
    Term _a_4 = (31ull >= 32 ? 0 : U32_BIN(_a_1, <<, 31ull));
    Term _a_5 = (1ull >= 32 ? 0 : U32_BIN(_a_0, >>, 1ull));
    o[0] = U32_BIN(_a_2, |, _a_3);
    o[1] = U32_BIN(_a_4, |, _a_5);
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_minhash_mid(Env e, THR Term* o, u32 r0, u32 r1, u32 r2) {
  u32 _h_0 = r0;
  u32 _h_1 = r1;
  u32 _kd4_0 = r2;
  for (;;) {
    u32 _c_0 = 0ull;
    u32 _c_1 = U32_BIN(42ull, ^, _kd4_0);
    Term _a_0 = U32_BIN(_h_1, ^, 42ull);
    Term _o_0[2];
    if (spin_pf_num_add64(e, _o_0, _h_0, U32_BIN(_a_0, ^, _kd4_0), _c_0, _c_1) == 0) {
      return 0;
    }
    Term _o_1[2];
    if (spin_pf_num_add64(e, _o_1, _c_0, _c_1, (u32)_o_0[0], (u32)_o_0[1]) == 0) {
      return 0;
    }
    Term _o_2[2];
    if (spin_pf_num_minhash_fin(e, _o_2, (u32)_o_0[0], (u32)_o_0[1], (u32)_o_1[0], (u32)_o_1[1]) == 0) {
      return 0;
    }
    o[0] = (u32)_o_2[0];
    o[1] = (u32)_o_2[1];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_rg1(Env e, THR Term* o, u32 r0, Term r1, u32 r2) {
  u32 _o_0 = r0;
  Term _r_0 = r1;
  u32 _r_1 = r2;
  for (;;) {
    Term _at_0 = blk_loc(e.mem, _r_0);
    Term _at_1 = blk_at(_r_0, U32_BIN(_o_0, +, 1ull), 0);
    u32 _c_0 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
    Term _o_1[5];
    if (spin_pf_core_rg2(e, _o_1, _o_0, _r_1, _r_0, _c_0) == 0) {
      return 0;
    }
    o[0] = _o_1[0];
    o[1] = (u32)_o_1[1];
    o[2] = (u32)_o_1[2];
    o[3] = (u32)_o_1[3];
    o[4] = (u32)_o_1[4];
  break;
  }
  return 1;
}

INLINE Term spin_pf_sel_ts_full(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, Term r7, u32 r8, u32 r9, u32 r10, u32 r11) {
  u32 _full_0 = r0;
  u32 _it_0 = r1;
  u32 _c_0 = r2;
  u32 _mn_0 = r3;
  u32 _x_0 = r4;
  u32 _tn_0 = r5;
  u32 _nmax_0 = r6;
  Term _o_0 = r7;
  u32 _o_1 = r8;
  u32 _o_2 = r9;
  u32 _o_3 = r10;
  u32 _o_4 = r11;
  for (;;) {
    if (_full_0 == 1) {
      Term _o_5[1];
      if (spin_pf_sel_better(e, _o_5, _it_0, _c_0, _mn_0, _o_1, _o_2, _o_3) == 0) {
        return 0;
      }
      Term _o_6[2];
      if (spin_pf_sel_ts_keep(e, _o_6, (u32)_o_5[0], _it_0, _c_0, _mn_0, _x_0, _tn_0, _nmax_0, _o_0) == 0) {
        return 0;
      }
      o[0] = _o_6[0];
      o[1] = (u32)_o_6[1];
    } else {
      Term _o_7[2];
      if (spin_pf_sel_ts_ins(e, _o_7, _it_0, _c_0, _mn_0, _x_0, _tn_0, _nmax_0, _o_0) == 0) {
        return 0;
      }
      o[0] = _o_7[0];
      o[1] = (u32)_o_7[1];
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_sel_rw_fin(Env e, THR Term* o, Term r0, u32 r1, Term r2, u32 r3) {
  Term _e_0 = r0;
  u32 _i_0 = r1;
  Term _ts_0 = r2;
  u32 _ts_1 = r3;
  for (;;) {
    o[0] = _e_0;
    o[1] = _ts_0;
    o[2] = _ts_1;
    o[3] = U32_BIN(_i_0, +, 1ull);
  break;
  }
  return 1;
}

INLINE Term spin_pf_sel_eo_step(Env e, THR Term* o, Term r0, Term r1, u32 r2) {
  Term _st_0 = r0;
  Term _st_1 = r1;
  u32 _st_2 = r2;
  for (;;) {
    u32 _j_0 = U32_BIN(_st_2, -, 1ull);
    Term _o_0[5];
    if (spin_pf_core_rec_get(e, _o_0, _st_0, _j_0) == 0) {
      return 0;
    }
    Term _o_1[3];
    if (spin_pf_sel_eo_r(e, _o_1, _st_1, _j_0, _o_0[0], (u32)_o_0[1], (u32)_o_0[2], (u32)_o_0[3], (u32)_o_0[4]) == 0) {
      return 0;
    }
    o[0] = _o_1[0];
    o[1] = _o_1[1];
    o[2] = (u32)_o_1[2];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_fr_u(Env e, THR Term* o, Term r0, Term r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, u32 r9, u32 r10, u32 r11, Term r12, u32 r13) {
  Term _e_0 = r0;
  Term _row_0 = r1;
  u32 _a_0 = r2;
  u32 _c_0 = r3;
  u32 _ub_0 = r4;
  u32 _p_0 = r5;
  u32 _p_1 = r6;
  u32 _p_2 = r7;
  u32 _p_3 = r8;
  u32 _p_4 = r9;
  u32 _p_5 = r10;
  u32 _j_0 = r11;
  Term _r_0 = r12;
  u32 _r_1 = r13;
  for (;;) {
    Term _o_0[1];
    if (spin_U32_min(e, _o_0, _r_1, _ub_0) == 0) {
      return 0;
    }
    Term _o_1[1];
    if (spin_pf_core_fp_k(e, _o_1, _p_0, _p_1, _p_2, _p_3, _p_4, _p_5) == 0) {
      return 0;
    }
    Term _o_2[4];
    if (spin_pf_num_ani(e, _o_2, _c_0, (u32)_o_0[0], (u32)_o_1[0]) == 0) {
      return 0;
    }
    Term _o_3[1];
    if (spin_pf_core_fr_ani(e, _o_3, _a_0, _c_0, (u32)_o_0[0], _p_0, _p_1, _p_2, _p_3, _p_4, _p_5, (u32)_o_2[0], (u32)_o_2[1], (u32)_o_2[2], (u32)_o_2[3], _row_0) == 0) {
      return 0;
    }
    o[0] = U32_BIN(_j_0, >, 0ull);
    o[1] = _e_0;
    o[2] = _r_0;
    o[3] = _o_3[0];
    o[4] = _j_0;
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_mix(Env e, THR Term* o, u32 r0, u32 r1) {
  u32 _hi_0 = r0;
  u32 _lo_0 = r1;
  for (;;) {
    Term _a_0 = (16ull >= 32 ? 0 : U32_BIN(_lo_0, >>, 16ull));
    Term _a_1 = U32_BIN(_hi_0, ^, _a_0);
    Term _a_2 = U32_BIN(_a_1, *, 2246822519ull);
    Term _a_3 = U32_BIN(_lo_0, ^, _a_2);
    u32 _h_0 = U32_BIN(_a_3, *, 2654435761ull);
    Term _a_4 = (15ull >= 32 ? 0 : U32_BIN(_h_0, >>, 15ull));
    o[0] = U32_BIN(_h_0, ^, _a_4);
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_sub_of(Env e, THR Term* o, u32 r0, u32 r1, u32 r2) {
  u32 _h_0 = r0;
  u32 _lb_0 = r1;
  u32 _ls_0 = r2;
  for (;;) {
    Term _o_0[1];
    if (spin_pf_core_shl(e, _o_0, _h_0, _lb_0) == 0) {
      return 0;
    }
    Term _o_1[1];
    if (spin_pf_core_shr(e, _o_1, (u32)_o_0[0], U32_BIN(32ull, -, _ls_0)) == 0) {
      return 0;
    }
    Term _o_2[1];
    if (spin_pf_core_sel(e, _o_2, U32_BIN(_ls_0, ==, 0ull), 0ull, (u32)_o_1[0]) == 0) {
      return 0;
    }
    o[0] = (u32)_o_2[0];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_sc_5(Env e, THR Term* o, Term r0, Term r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, Term r8, u32 r9) {
  Term _w4_0 = r0;
  Term _w5_0 = r1;
  u32 _i_0 = r2;
  u32 _sub_0 = r3;
  u32 _hi_0 = r4;
  u32 _lo_0 = r5;
  u32 _s_0 = r6;
  u32 _h_0 = r7;
  Term _r_0 = r8;
  u32 _r_1 = r9;
  for (;;) {
    u32 _o_0 = (2ull >= 32 ? 0 : U32_BIN(_r_1, <<, 2ull));
    Term _at_0 = blk_loc(e.mem, _w5_0);
    Term _at_1 = blk_at(_w5_0, _o_0, 0);
    u32 _c_0 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
    blk_write(e.mem, 0, _at_0, _at_1 + 0, _hi_0);
    Term _at_2 = blk_loc(e.mem, _w5_0);
    Term _at_3 = blk_at(_w5_0, U32_BIN(_o_0, +, 1ull), 0);
    u32 _c_1 = blk_read(e.mem, 0, _at_2, _at_3 + 0);
    blk_write(e.mem, 0, _at_2, _at_3 + 0, _lo_0);
    Term _at_4 = blk_loc(e.mem, _w5_0);
    Term _at_5 = blk_at(_w5_0, U32_BIN(_o_0, +, 2ull), 0);
    u32 _c_2 = blk_read(e.mem, 0, _at_4, _at_5 + 0);
    blk_write(e.mem, 0, _at_4, _at_5 + 0, _s_0);
    Term _at_6 = blk_loc(e.mem, _w5_0);
    Term _at_7 = blk_at(_w5_0, U32_BIN(_o_0, +, 3ull), 0);
    u32 _c_3 = blk_read(e.mem, 0, _at_6, _at_7 + 0);
    blk_write(e.mem, 0, _at_6, _at_7 + 0, _h_0);
    Term _at_8 = blk_loc(e.mem, _r_0);
    Term _at_9 = blk_at(_r_0, _sub_0, 0);
    u32 _c_4 = blk_read(e.mem, 0, _at_8, _at_9 + 0);
    blk_write(e.mem, 0, _at_8, _at_9 + 0, U32_BIN(_r_1, +, 1ull));
    o[0] = _w4_0;
    o[1] = _w5_0;
    o[2] = _r_0;
    o[3] = U32_BIN(_i_0, +, 1ull);
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_is_step(Env e, THR Term* o, Term r0, u32 r1, u32 r2) {
  Term _st_0 = r0;
  u32 _st_1 = r1;
  u32 _st_2 = r2;
  for (;;) {
    if (_st_2 == 1) {
      Term _o_0[5];
      if (spin_pf_core_rec_get(e, _o_0, _st_0, U32_BIN(_st_1, -, 1ull)) == 0) {
        return 0;
      }
      Term _o_1[3];
      if (spin_pf_core_is_b(e, _o_1, _st_1, _o_0[0], (u32)_o_0[1], (u32)_o_0[2], (u32)_o_0[3], (u32)_o_0[4]) == 0) {
        return 0;
      }
      o[0] = _o_1[0];
      o[1] = (u32)_o_1[1];
      o[2] = (u32)_o_1[2];
    } else {
      o[0] = _st_0;
      o[1] = _st_1;
      o[2] = 0;
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_sn_3(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, Term r6, Term r7, Term r8, Term r9, Term r10, u32 r11, u32 r12, u32 r13, u32 r14, u32 r15, u32 r16, u32 r17, u32 r18, Term r19, u32 r20) {
  u32 _mode_0 = r0;
  u32 _rb_0 = r1;
  u32 _rb_1 = r2;
  u32 _rb_2 = r3;
  u32 _rb_3 = r4;
  u32 _rb_4 = r5;
  Term _uc_0 = r6;
  Term _tb_0 = r7;
  Term _rc_0 = r8;
  Term _e_0 = r9;
  Term _g_0 = r10;
  u32 _i_0 = r11;
  u32 _phi_0 = r12;
  u32 _plo_0 = r13;
  u32 _valid_0 = r14;
  u32 _ls_0 = r15;
  u32 _gn_0 = r16;
  u32 _hi_0 = r17;
  u32 _lo_0 = r18;
  Term _r_0 = r19;
  u32 _r_1 = r20;
  for (;;) {
    Term _o_0[1];
    if (spin_Bool_and(e, _o_0, _valid_0, U32_BIN(_hi_0, ==, _phi_0)) == 0) {
      return 0;
    }
    Term _o_1[1];
    if (spin_Bool_and(e, _o_1, (u32)_o_0[0], U32_BIN(_lo_0, ==, _plo_0)) == 0) {
      return 0;
    }
    Term _o_2[1];
    if (spin_pf_core_sel(e, _o_2, (u32)_o_1[0], _gn_0, 0ull) == 0) {
      return 0;
    }
    Term _o_3[1];
    if (spin_pf_core_sel(e, _o_3, (u32)_o_1[0], _ls_0, 4294967295ull) == 0) {
      return 0;
    }
    Term _o_4[12];
    if (spin_pf_core_sn_new(e, _o_4, U32_BIN(_r_1, !=, (u32)_o_3[0]), _mode_0, _i_0, _hi_0, _lo_0, _r_1, (u32)_o_2[0], (u32)_o_3[0], _rb_0, _rb_1, _rb_2, _rb_3, _rb_4, _r_0, _uc_0, _tb_0, _rc_0, _e_0, _g_0) == 0) {
      return 0;
    }
    o[0] = _o_4[0];
    o[1] = _o_4[1];
    o[2] = _o_4[2];
    o[3] = _o_4[3];
    o[4] = _o_4[4];
    o[5] = _o_4[5];
    o[6] = (u32)_o_4[6];
    o[7] = (u32)_o_4[7];
    o[8] = (u32)_o_4[8];
    o[9] = (u32)_o_4[9];
    o[10] = (u32)_o_4[10];
    o[11] = (u32)_o_4[11];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_hp_hit(Env e, THR Term* o, u32 r0, u32 r1, Term r2, u32 r3, u32 r4, u32 r5, u32 r6) {
  u32 _hit_0 = r0;
  u32 _k_0 = r1;
  Term _a_0 = r2;
  u32 _key_0 = r3;
  u32 _d_0 = r4;
  u32 _i_0 = r5;
  u32 _mask_0 = r6;
  for (;;) {
    if (_hit_0 == 1) {
      Term _a_1 = (1ull >= 32 ? 0 : U32_BIN(_i_0, <<, 1ull));
      Term _o_0[1];
      if (spin_pf_core_bump(e, _o_0, U32_BIN(_a_1, +, 1ull), _d_0, _a_0) == 0) {
        return 0;
      }
      o[0] = 0;
      o[1] = _o_0[0];
      o[2] = _key_0;
      o[3] = _d_0;
      o[4] = _i_0;
      o[5] = _mask_0;
      o[6] = 0;
    } else {
      Term _o_1[7];
      if (spin_pf_core_hp_empty(e, _o_1, U32_BIN(_k_0, ==, 0ull), _a_0, _key_0, _d_0, _i_0, _mask_0) == 0) {
        return 0;
      }
      o[0] = (u32)_o_1[0];
      o[1] = _o_1[1];
      o[2] = (u32)_o_1[2];
      o[3] = (u32)_o_1[3];
      o[4] = (u32)_o_1[4];
      o[5] = (u32)_o_1[5];
      o[6] = (u32)_o_1[6];
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_shl(Env e, THR Term* o, u32 r0, u32 r1) {
  u32 _x_0 = r0;
  u32 _s_0 = r1;
  for (;;) {
    Term _a_0 = ((u64)(_s_0));
    o[0] = (_a_0 >= 32 ? 0 : U32_BIN(_x_0, <<, _a_0));
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_rh_go(Env e, THR Term* o, Term r0, Term r1, Term r2, u32 r3, u32 r4) {
  Term _n_0 = r0;
  Term _st_0 = r1;
  Term _st_1 = r2;
  u32 _st_2 = r3;
  u32 _st_3 = r4;
  WL_SPIN
    if (_n_0 == 0) {
      o[0] = _st_0;
      o[1] = _st_1;
      o[2] = _st_2;
      o[3] = _st_3;
    } else {
      Term _p_0 = (_n_0 - 1);
      Term _o_0[4];
      if (spin_pf_core_rh_step(e, _o_0, _st_0, _st_1, _st_2, _st_3) == 0) {
        return 0;
      }
      r0 = _p_0;
      r1 = _o_0[0];
      r2 = _o_0[1];
      r3 = (u32)_o_0[2];
      r4 = (u32)_o_0[3];
      _n_0 = r0;
      _st_0 = r1;
      _st_1 = r2;
      _st_2 = r3;
      _st_3 = r4;
      WL_AGAIN(spin_pf_core_rh_go);
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_rh_tab(Env e, THR Term* o, Term r0, Term r1, u32 r2, u32 r3) {
  Term _st_0 = r0;
  Term _st_1 = r1;
  u32 _st_2 = r2;
  u32 _st_3 = r3;
  for (;;) {
    term_sink(e, _st_0);
    o[0] = _st_1;
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_sample_ok(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, u32 r9, u32 r10, u32 r11, u32 r12, u32 r13, u32 r14, u32 r15) {
  u32 _usef_0 = r0;
  u32 _hi_0 = r1;
  u32 _lo_0 = r2;
  u32 _c_0 = r3;
  u32 _c_1 = r4;
  u32 _c_2 = r5;
  u32 _c_3 = r6;
  u32 _c_4 = r7;
  u32 _c_5 = r8;
  u32 _c_6 = r9;
  u32 _c_7 = r10;
  u32 _c_8 = r11;
  u32 _c_9 = r12;
  u32 _c_10 = r13;
  u32 _c_11 = r14;
  u32 _c_12 = r15;
  for (;;) {
    if (_usef_0 == 0) {
      o[0] = 1;
    } else {
      Term _o_0[2];
      if (spin_pf_num_shl64(e, _o_0, _hi_0, _lo_0, _c_12) == 0) {
        return 0;
      }
      Term _o_1[1];
      if (spin_pf_core_shl(e, _o_1, 1ull, _c_12) == 0) {
        return 0;
      }
      Term _a_0 = U32_BIN((u32)_o_1[0], -, 1ull);
      Term _o_2[2];
      if (spin_pf_num_add64(e, _o_2, (u32)_o_0[0], (u32)_o_0[1], 0ull, U32_BIN(_lo_0, &, _a_0)) == 0) {
        return 0;
      }
      Term _o_3[2];
      if (spin_pf_num_minhash(e, _o_3, (u32)_o_2[0], (u32)_o_2[1], _c_11) == 0) {
        return 0;
      }
      Term _o_4[1];
      if (spin_pf_num_lt64(e, _o_4, (u32)_o_3[0], (u32)_o_3[1], _c_9, _c_10) == 0) {
        return 0;
      }
      o[0] = (u32)_o_4[0];
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_act_fill(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, Term r4, Term r5, u32 r6) {
  u32 _go_0 = r0;
  u32 _khi_0 = r1;
  u32 _klo_0 = r2;
  u32 _q_0 = r3;
  Term _x_0 = r4;
  Term _x_1 = r5;
  u32 _x_2 = r6;
  for (;;) {
    if (_go_0 == 0) {
      o[0] = _x_0;
      o[1] = _x_1;
      o[2] = _x_2;
    } else {
      Term _at_0 = blk_loc(e.mem, _x_1);
      Term _at_1 = blk_at(_x_1, _q_0, 0);
      u32 _c_0 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
      Term _o_0[3];
      if (spin_pf_core_put_at(e, _o_0, _khi_0, _klo_0, _q_0, _x_2, _x_0, _x_1, _c_0) == 0) {
        return 0;
      }
      o[0] = _o_0[0];
      o[1] = _o_0[1];
      o[2] = (u32)_o_0[2];
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_minhash(Env e, THR Term* o, u32 r0, u32 r1, u32 r2) {
  u32 _kmer_0 = r0;
  u32 _kmer_1 = r1;
  u32 _kd4_0 = r2;
  for (;;) {
    Term _o_0[2];
    if (spin_pf_num_mul64lo(e, _o_0, _kmer_0, _kmer_1, 2277735313ull, 289559509ull) == 0) {
      return 0;
    }
    Term _o_1[2];
    if (spin_pf_num_rotl31(e, _o_1, (u32)_o_0[0], (u32)_o_0[1]) == 0) {
      return 0;
    }
    Term _o_2[2];
    if (spin_pf_num_mul64lo(e, _o_2, (u32)_o_1[0], (u32)_o_1[1], 1291169091ull, 658871167ull) == 0) {
      return 0;
    }
    Term _o_3[2];
    if (spin_pf_num_minhash_mid(e, _o_3, (u32)_o_2[0], (u32)_o_2[1], _kd4_0) == 0) {
      return 0;
    }
    o[0] = (u32)_o_3[0];
    o[1] = (u32)_o_3[1];
  break;
  }
  return 1;
}

INLINE Term spin_pf_sel_rw_e(Env e, THR Term* o, Term r0, u32 r1, u32 r2, u32 r3, Term r4, u32 r5, u32 r6, u32 r7, u32 r8) {
  Term _t_0 = r0;
  u32 _tn_0 = r1;
  u32 _i_0 = r2;
  u32 _nmax_0 = r3;
  Term _r_0 = r4;
  u32 _r_1 = r5;
  u32 _r_2 = r6;
  u32 _r_3 = r7;
  u32 _r_4 = r8;
  for (;;) {
    Term _o_0[5];
    if (spin_pf_core_rec_get(e, _o_0, _t_0, U32_BIN(_nmax_0, -, 1ull)) == 0) {
      return 0;
    }
    Term _o_1[2];
    if (spin_pf_sel_ts_full(e, _o_1, U32_BIN(_tn_0, ==, _nmax_0), _r_1, _r_2, _r_3, _r_4, _tn_0, _nmax_0, _o_0[0], (u32)_o_0[1], (u32)_o_0[2], (u32)_o_0[3], (u32)_o_0[4]) == 0) {
      return 0;
    }
    Term _o_2[4];
    if (spin_pf_sel_rw_fin(e, _o_2, _r_0, _i_0, _o_1[0], (u32)_o_1[1]) == 0) {
      return 0;
    }
    o[0] = _o_2[0];
    o[1] = _o_2[1];
    o[2] = (u32)_o_2[2];
    o[3] = (u32)_o_2[3];
  break;
  }
  return 1;
}

INLINE Term spin_pf_sel_eo_go(Env e, THR Term* o, Term r0, Term r1, Term r2, u32 r3) {
  Term _n_0 = r0;
  Term _st_0 = r1;
  Term _st_1 = r2;
  u32 _st_2 = r3;
  WL_SPIN
    if (_n_0 == 0) {
      o[0] = _st_0;
      o[1] = _st_1;
      o[2] = _st_2;
    } else {
      Term _p_0 = (_n_0 - 1);
      Term _o_0[3];
      if (spin_pf_sel_eo_step(e, _o_0, _st_0, _st_1, _st_2) == 0) {
        return 0;
      }
      r0 = _p_0;
      r1 = _o_0[0];
      r2 = _o_0[1];
      r3 = (u32)_o_0[2];
      _n_0 = r0;
      _st_0 = r1;
      _st_1 = r2;
      _st_2 = r3;
      WL_AGAIN(spin_pf_sel_eo_go);
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_sel_ro_of(Env e, THR Term* o, Term r0, Term r1, Term r2, u32 r3) {
  Term _e_0 = r0;
  Term _st_0 = r1;
  Term _st_1 = r2;
  u32 _st_2 = r3;
  for (;;) {
    o[0] = _e_0;
    o[1] = _st_0;
    o[2] = _st_1;
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_fp_mink(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5) {
  u32 _p_0 = r0;
  u32 _p_1 = r1;
  u32 _p_2 = r2;
  u32 _p_3 = r3;
  u32 _p_4 = r4;
  u32 _p_5 = r5;
  for (;;) {
    o[0] = _p_0;
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_fr_c(Env e, THR Term* o, u32 r0, Term r1, Term r2, Term r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, u32 r9, u32 r10, u32 r11, u32 r12, u32 r13) {
  u32 _go_0 = r0;
  Term _e_0 = r1;
  Term _uc_0 = r2;
  Term _row_0 = r3;
  u32 _a_0 = r4;
  u32 _c_0 = r5;
  u32 _ub_0 = r6;
  u32 _p_0 = r7;
  u32 _p_1 = r8;
  u32 _p_2 = r9;
  u32 _p_3 = r10;
  u32 _p_4 = r11;
  u32 _p_5 = r12;
  u32 _j_0 = r13;
  for (;;) {
    if (_go_0 == 1) {
      Term _at_0 = blk_loc(e.mem, _uc_0);
      Term _at_1 = blk_at(_uc_0, _a_0, 0);
      u32 _c_1 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
      Term _o_0[5];
      if (spin_pf_core_fr_u(e, _o_0, _e_0, _row_0, _a_0, _c_0, _ub_0, _p_0, _p_1, _p_2, _p_3, _p_4, _p_5, _j_0, _uc_0, _c_1) == 0) {
        return 0;
      }
      o[0] = (u32)_o_0[0];
      o[1] = _o_0[1];
      o[2] = _o_0[2];
      o[3] = _o_0[3];
      o[4] = (u32)_o_0[4];
    } else {
      o[0] = U32_BIN(_j_0, >, 0ull);
      o[1] = _e_0;
      o[2] = _uc_0;
      o[3] = _row_0;
      o[4] = _j_0;
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_ge_2(Env e, THR Term* o, Term r0, u32 r1, u32 r2, u32 r3, u32 r4, Term r5, u32 r6) {
  Term _w4_0 = r0;
  u32 _i_0 = r1;
  u32 _w_0 = r2;
  u32 _s_0 = r3;
  u32 _hi_0 = r4;
  Term _r_0 = r5;
  u32 _r_1 = r6;
  for (;;) {
    u32 _o_0 = (2ull >= 32 ? 0 : U32_BIN(_w_0, <<, 2ull));
    Term _at_0 = blk_loc(e.mem, _w4_0);
    Term _at_1 = blk_at(_w4_0, _o_0, 0);
    u32 _c_0 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
    blk_write(e.mem, 0, _at_0, _at_1 + 0, _hi_0);
    Term _at_2 = blk_loc(e.mem, _w4_0);
    Term _at_3 = blk_at(_w4_0, U32_BIN(_o_0, +, 1ull), 0);
    u32 _c_1 = blk_read(e.mem, 0, _at_2, _at_3 + 0);
    blk_write(e.mem, 0, _at_2, _at_3 + 0, _r_1);
    Term _at_4 = blk_loc(e.mem, _w4_0);
    Term _at_5 = blk_at(_w4_0, U32_BIN(_o_0, +, 2ull), 0);
    u32 _c_2 = blk_read(e.mem, 0, _at_4, _at_5 + 0);
    blk_write(e.mem, 0, _at_4, _at_5 + 0, _s_0);
    Term _o_1[1];
    if (spin_pf_core_mix(e, _o_1, _hi_0, _r_1) == 0) {
      return 0;
    }
    Term _at_6 = blk_loc(e.mem, _w4_0);
    Term _at_7 = blk_at(_w4_0, U32_BIN(_o_0, +, 3ull), 0);
    u32 _c_3 = blk_read(e.mem, 0, _at_6, _at_7 + 0);
    blk_write(e.mem, 0, _at_6, _at_7 + 0, (u32)_o_1[0]);
    o[0] = _r_0;
    o[1] = _w4_0;
    o[2] = U32_BIN(_i_0, +, 1ull);
    o[3] = U32_BIN(_w_0, +, 1ull);
    o[4] = _s_0;
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_sc_4(Env e, THR Term* o, Term r0, Term r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, Term r8, u32 r9) {
  Term _w5_0 = r0;
  Term _cnt_0 = r1;
  u32 _i_0 = r2;
  u32 _lb_0 = r3;
  u32 _ls_0 = r4;
  u32 _hi_0 = r5;
  u32 _lo_0 = r6;
  u32 _s_0 = r7;
  Term _r_0 = r8;
  u32 _r_1 = r9;
  for (;;) {
    Term _o_0[1];
    if (spin_pf_core_sub_of(e, _o_0, _r_1, _lb_0, _ls_0) == 0) {
      return 0;
    }
    Term _at_0 = blk_loc(e.mem, _cnt_0);
    Term _at_1 = blk_at(_cnt_0, (u32)_o_0[0], 0);
    u32 _c_0 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
    Term _o_1[4];
    if (spin_pf_core_sc_5(e, _o_1, _r_0, _w5_0, _i_0, (u32)_o_0[0], _hi_0, _lo_0, _s_0, _r_1, _cnt_0, _c_0) == 0) {
      return 0;
    }
    o[0] = _o_1[0];
    o[1] = _o_1[1];
    o[2] = _o_1[2];
    o[3] = (u32)_o_1[3];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_ins_go(Env e, THR Term* o, Term r0, Term r1, u32 r2, u32 r3) {
  Term _n_0 = r0;
  Term _st_0 = r1;
  u32 _st_1 = r2;
  u32 _st_2 = r3;
  WL_SPIN
    if (_n_0 == 0) {
      o[0] = _st_0;
      o[1] = _st_1;
      o[2] = _st_2;
    } else {
      Term _p_0 = (_n_0 - 1);
      Term _o_0[3];
      if (spin_pf_core_is_step(e, _o_0, _st_0, _st_1, _st_2) == 0) {
        return 0;
      }
      r0 = _p_0;
      r1 = _o_0[0];
      r2 = (u32)_o_0[1];
      r3 = (u32)_o_0[2];
      _n_0 = r0;
      _st_0 = r1;
      _st_1 = r2;
      _st_2 = r3;
      WL_AGAIN(spin_pf_core_ins_go);
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_is_fin(Env e, THR Term* o, Term r0, u32 r1, u32 r2) {
  Term _st_0 = r0;
  u32 _st_1 = r1;
  u32 _st_2 = r2;
  for (;;) {
    o[0] = _st_0;
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_sn_2(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, Term r6, Term r7, Term r8, Term r9, Term r10, u32 r11, u32 r12, u32 r13, u32 r14, u32 r15, u32 r16, u32 r17, Term r18, u32 r19) {
  u32 _mode_0 = r0;
  u32 _rb_0 = r1;
  u32 _rb_1 = r2;
  u32 _rb_2 = r3;
  u32 _rb_3 = r4;
  u32 _rb_4 = r5;
  Term _uc_0 = r6;
  Term _tb_0 = r7;
  Term _rc_0 = r8;
  Term _e_0 = r9;
  Term _g_0 = r10;
  u32 _i_0 = r11;
  u32 _phi_0 = r12;
  u32 _plo_0 = r13;
  u32 _valid_0 = r14;
  u32 _ls_0 = r15;
  u32 _gn_0 = r16;
  u32 _hi_0 = r17;
  Term _r_0 = r18;
  u32 _r_1 = r19;
  for (;;) {
    Term _a_0 = (2ull >= 32 ? 0 : U32_BIN(_i_0, <<, 2ull));
    Term _at_0 = blk_loc(e.mem, _r_0);
    Term _at_1 = blk_at(_r_0, U32_BIN(_a_0, +, 2ull), 0);
    u32 _c_0 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
    Term _o_0[12];
    if (spin_pf_core_sn_3(e, _o_0, _mode_0, _rb_0, _rb_1, _rb_2, _rb_3, _rb_4, _uc_0, _tb_0, _rc_0, _e_0, _g_0, _i_0, _phi_0, _plo_0, _valid_0, _ls_0, _gn_0, _hi_0, _r_1, _r_0, _c_0) == 0) {
      return 0;
    }
    o[0] = _o_0[0];
    o[1] = _o_0[1];
    o[2] = _o_0[2];
    o[3] = _o_0[3];
    o[4] = _o_0[4];
    o[5] = _o_0[5];
    o[6] = (u32)_o_0[6];
    o[7] = (u32)_o_0[7];
    o[8] = (u32)_o_0[8];
    o[9] = (u32)_o_0[9];
    o[10] = (u32)_o_0[10];
    o[11] = (u32)_o_0[11];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_split_go(Env e, THR Term* o, Term r0, u32 r1, u32 r2, u32 r3, u32 r4, Term r5, Term r6, Term r7) {
  Term _n_0 = r0;
  u32 _s_0 = r1;
  u32 _sh_0 = r2;
  u32 _st_0 = r3;
  u32 _st_1 = r4;
  Term _st_2 = r5;
  Term _st_3 = r6;
  Term _st_4 = r7;
  WL_SPIN
    if (_n_0 == 0) {
      o[0] = _st_0;
      o[1] = _st_1;
      o[2] = _st_2;
      o[3] = _st_3;
      o[4] = _st_4;
    } else {
      Term _p_0 = (_n_0 - 1);
      Term _o_0[5];
      if (spin_pf_core_split_step(e, _o_0, _s_0, _sh_0, _st_0, _st_1, _st_2, _st_3, _st_4) == 0) {
        return 0;
      }
      r0 = _p_0;
      r1 = _s_0;
      r2 = _sh_0;
      r3 = (u32)_o_0[0];
      r4 = (u32)_o_0[1];
      r5 = _o_0[2];
      r6 = _o_0[3];
      r7 = _o_0[4];
      _n_0 = r0;
      _s_0 = r1;
      _sh_0 = r2;
      _st_0 = r3;
      _st_1 = r4;
      _st_2 = r5;
      _st_3 = r6;
      _st_4 = r7;
      WL_AGAIN(spin_pf_core_split_go);
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_split_fin(Env e, THR Term* o, u32 r0, u32 r1, Term r2, Term r3, Term r4) {
  u32 _st_0 = r0;
  u32 _st_1 = r1;
  Term _st_2 = r2;
  Term _st_3 = r3;
  Term _st_4 = r4;
  for (;;) {
    term_sink(e, _st_2);
    term_sink(e, _st_3);
    Term _o_0[1];
    if (spin_pf_core_blks_rev(e, _o_0, _st_4, term_pak(CID_pf_core_BNil, 0)) == 0) {
      return 0;
    }
    o[0] = _o_0[0];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_hp_rd(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, Term r4, u32 r5) {
  u32 _key_0 = r0;
  u32 _d_0 = r1;
  u32 _i_0 = r2;
  u32 _mask_0 = r3;
  Term _r_0 = r4;
  u32 _r_1 = r5;
  for (;;) {
    Term _o_0[7];
    if (spin_pf_core_hp_hit(e, _o_0, U32_BIN(_r_1, ==, _key_0), _r_1, _r_0, _key_0, _d_0, _i_0, _mask_0) == 0) {
      return 0;
    }
    o[0] = (u32)_o_0[0];
    o[1] = _o_0[1];
    o[2] = (u32)_o_0[2];
    o[3] = (u32)_o_0[3];
    o[4] = (u32)_o_0[4];
    o[5] = (u32)_o_0[5];
    o[6] = (u32)_o_0[6];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_shr(Env e, THR Term* o, u32 r0, u32 r1) {
  u32 _x_0 = r0;
  u32 _s_0 = r1;
  for (;;) {
    Term _a_0 = ((u64)(_s_0));
    o[0] = (_a_0 >= 32 ? 0 : U32_BIN(_x_0, >>, _a_0));
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_ht_grow(Env e, THR Term* o, u32 r0, u32 r1, Term r2) {
  u32 _lg_0 = r0;
  u32 _cnt_0 = r1;
  Term _a_0 = r2;
  for (;;) {
    u32 _lg2_0 = U32_BIN(_lg_0, +, 1ull);
    Term _o_0[1];
    if (spin_pf_core_shl(e, _o_0, 1ull, _lg_0) == 0) {
      return 0;
    }
    Term _a_1 = U32_BIN(_lg2_0, +, 1ull);
    Term _fv_0[1];
    _fv_0[0] = 0ull;
    Term _o_1[4];
    if (spin_pf_core_rh_go(e, _o_1, ((u64)((u32)_o_0[0])), _a_0, blk_new(e, 0, ((u64)(_a_1)), 0, 1, _fv_0), _lg2_0, 0ull) == 0) {
      return 0;
    }
    Term _o_2[1];
    if (spin_pf_core_rh_tab(e, _o_2, _o_1[0], _o_1[1], (u32)_o_1[2], (u32)_o_1[3]) == 0) {
      return 0;
    }
    o[0] = _lg2_0;
    o[1] = _cnt_0;
    o[2] = _o_2[0];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_act_count(Env e, THR Term* o, u32 r0, u32 r1, Term r2, Term r3, u32 r4) {
  u32 _go_0 = r0;
  u32 _b_0 = r1;
  Term _x_0 = r2;
  Term _x_1 = r3;
  u32 _x_2 = r4;
  for (;;) {
    if (_go_0 == 0) {
      o[0] = _x_0;
      o[1] = _x_1;
      o[2] = _x_2;
    } else {
      Term _o_0[1];
      if (spin_pf_core_bump(e, _o_0, _b_0, 1ull, _x_1) == 0) {
        return 0;
      }
      o[0] = _x_0;
      o[1] = _o_0[0];
      o[2] = _x_2;
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_act_fill_in(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, u32 r9, u32 r10, u32 r11, u32 r12, u32 r13, u32 r14, u32 r15, u32 r16, u32 r17, Term r18, Term r19, u32 r20) {
  u32 _inp_0 = r0;
  u32 _khi_0 = r1;
  u32 _klo_0 = r2;
  u32 _q_0 = r3;
  u32 _c_0 = r4;
  u32 _c_1 = r5;
  u32 _c_2 = r6;
  u32 _c_3 = r7;
  u32 _c_4 = r8;
  u32 _c_5 = r9;
  u32 _c_6 = r10;
  u32 _c_7 = r11;
  u32 _c_8 = r12;
  u32 _c_9 = r13;
  u32 _c_10 = r14;
  u32 _c_11 = r15;
  u32 _c_12 = r16;
  u32 _usef_0 = r17;
  Term _x_0 = r18;
  Term _x_1 = r19;
  u32 _x_2 = r20;
  for (;;) {
    if (_inp_0 == 0) {
      o[0] = _x_0;
      o[1] = _x_1;
      o[2] = _x_2;
    } else {
      Term _o_0[1];
      if (spin_pf_core_sample_ok(e, _o_0, _usef_0, _khi_0, _klo_0, _c_0, _c_1, _c_2, _c_3, _c_4, _c_5, _c_6, _c_7, _c_8, _c_9, _c_10, _c_11, _c_12) == 0) {
        return 0;
      }
      Term _o_1[3];
      if (spin_pf_core_act_fill(e, _o_1, (u32)_o_0[0], _khi_0, _klo_0, _q_0, _x_0, _x_1, _x_2) == 0) {
        return 0;
      }
      o[0] = _o_1[0];
      o[1] = _o_1[1];
      o[2] = (u32)_o_1[2];
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_sel_rw_step(Env e, THR Term* o, u32 r0, Term r1, Term r2, u32 r3, u32 r4) {
  u32 _nmax_0 = r0;
  Term _st_0 = r1;
  Term _st_1 = r2;
  u32 _st_2 = r3;
  u32 _st_3 = r4;
  for (;;) {
    Term _o_0[5];
    if (spin_pf_core_rec_get(e, _o_0, _st_0, _st_3) == 0) {
      return 0;
    }
    Term _o_1[4];
    if (spin_pf_sel_rw_e(e, _o_1, _st_1, _st_2, _st_3, _nmax_0, _o_0[0], (u32)_o_0[1], (u32)_o_0[2], (u32)_o_0[3], (u32)_o_0[4]) == 0) {
      return 0;
    }
    o[0] = _o_1[0];
    o[1] = _o_1[1];
    o[2] = (u32)_o_1[2];
    o[3] = (u32)_o_1[3];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_rs_go(Env e, THR Term* o, Term r0, u32 r1, u32 r2, Term r3) {
  Term _n_0 = r0;
  u32 _i_0 = r1;
  u32 _lo_0 = r2;
  Term _a_0 = r3;
  WL_SPIN
    if (_n_0 == 0) {
      o[0] = _a_0;
    } else {
      Term _p_0 = (_n_0 - 1);
      Term _a_1 = U32_BIN(_i_0, -, _lo_0);
      Term _o_0[3];
      if (spin_pf_core_ins_go(e, _o_0, ((u64)(_a_1)), _a_0, _i_0, 1) == 0) {
        return 0;
      }
      Term _o_1[1];
      if (spin_pf_core_is_fin(e, _o_1, _o_0[0], (u32)_o_0[1], (u32)_o_0[2]) == 0) {
        return 0;
      }
      r0 = _p_0;
      r1 = U32_BIN(_i_0, +, 1ull);
      r2 = _lo_0;
      r3 = _o_1[0];
      _n_0 = r0;
      _i_0 = r1;
      _lo_0 = r2;
      _a_0 = r3;
      WL_AGAIN(spin_pf_core_rs_go);
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_sel_row_sorted(Env e, THR Term* o, Term r0, u32 r1, Term r2) {
  Term _e_0 = r0;
  u32 _tn_0 = r1;
  Term _t_0 = r2;
  for (;;) {
    Term _o_0[3];
    if (spin_pf_sel_eo_go(e, _o_0, ((u64)(_tn_0)), _t_0, term_pak(CID_Nil, 0), _tn_0) == 0) {
      return 0;
    }
    Term _o_1[3];
    if (spin_pf_sel_ro_of(e, _o_1, _e_0, _o_0[0], _o_0[1], (u32)_o_0[2]) == 0) {
      return 0;
    }
    o[0] = _o_1[0];
    o[1] = _o_1[1];
    o[2] = _o_1[2];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_dig(Env e, THR Term* o, u32 r0, u32 r1) {
  u32 _k_0 = r0;
  u32 _sh_0 = r1;
  for (;;) {
    Term _o_0[1];
    if (spin_pf_core_shr(e, _o_0, _k_0, _sh_0) == 0) {
      return 0;
    }
    o[0] = U32_BIN((u32)_o_0[0], &, 2047ull);
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_rs_p(Env e, THR Term* o, Term r0, Term r1, u32 r2, u32 r3, u32 r4, u32 r5, Term r6, u32 r7) {
  Term _e_0 = r0;
  Term _f_0 = r1;
  u32 _i_0 = r2;
  u32 _d_0 = r3;
  u32 _k_0 = r4;
  u32 _v_0 = r5;
  Term _r_0 = r6;
  u32 _r_1 = r7;
  for (;;) {
    u32 _o_0 = (1ull >= 32 ? 0 : U32_BIN(_r_1, <<, 1ull));
    Term _at_0 = blk_loc(e.mem, _f_0);
    Term _at_1 = blk_at(_f_0, _o_0, 0);
    u32 _c_0 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
    blk_write(e.mem, 0, _at_0, _at_1 + 0, _k_0);
    Term _at_2 = blk_loc(e.mem, _f_0);
    Term _at_3 = blk_at(_f_0, U32_BIN(_o_0, +, 1ull), 0);
    u32 _c_1 = blk_read(e.mem, 0, _at_2, _at_3 + 0);
    blk_write(e.mem, 0, _at_2, _at_3 + 0, _v_0);
    Term _at_4 = blk_loc(e.mem, _r_0);
    Term _at_5 = blk_at(_r_0, _d_0, 0);
    u32 _c_2 = blk_read(e.mem, 0, _at_4, _at_5 + 0);
    blk_write(e.mem, 0, _at_4, _at_5 + 0, U32_BIN(_r_1, +, 1ull));
    o[0] = _e_0;
    o[1] = _f_0;
    o[2] = _r_0;
    o[3] = U32_BIN(_i_0, +, 1ull);
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_fr_v(Env e, THR Term* o, Term r0, Term r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, u32 r9, u32 r10, Term r11, u32 r12) {
  Term _uc_0 = r0;
  Term _row_0 = r1;
  u32 _a_0 = r2;
  u32 _ub_0 = r3;
  u32 _p_0 = r4;
  u32 _p_1 = r5;
  u32 _p_2 = r6;
  u32 _p_3 = r7;
  u32 _p_4 = r8;
  u32 _p_5 = r9;
  u32 _j_0 = r10;
  Term _r_0 = r11;
  u32 _r_1 = r12;
  for (;;) {
    Term _o_0[1];
    if (spin_pf_core_fp_mink(e, _o_0, _p_0, _p_1, _p_2, _p_3, _p_4, _p_5) == 0) {
      return 0;
    }
    Term _o_1[1];
    if (spin_Bool_and(e, _o_1, U32_BIN(_r_1, >, 0ull), U32_BIN(_r_1, >=, (u32)_o_0[0])) == 0) {
      return 0;
    }
    Term _o_2[5];
    if (spin_pf_core_fr_c(e, _o_2, (u32)_o_1[0], _r_0, _uc_0, _row_0, _a_0, _r_1, _ub_0, _p_0, _p_1, _p_2, _p_3, _p_4, _p_5, _j_0) == 0) {
      return 0;
    }
    o[0] = (u32)_o_2[0];
    o[1] = _o_2[1];
    o[2] = _o_2[2];
    o[3] = _o_2[3];
    o[4] = (u32)_o_2[4];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_ge_s(Env e, THR Term* o, Term r0, u32 r1, u32 r2, u32 r3, u32 r4, Term r5, u32 r6) {
  Term _w4_0 = r0;
  u32 _i_0 = r1;
  u32 _w_0 = r2;
  u32 _hi_0 = r3;
  u32 _lo_0 = r4;
  Term _r_0 = r5;
  u32 _r_1 = r6;
  for (;;) {
    Term _o_0[5];
    if (spin_pf_core_ge_2(e, _o_0, _w4_0, _i_0, _w_0, _r_1, _hi_0, _r_0, _lo_0) == 0) {
      return 0;
    }
    o[0] = _o_0[0];
    o[1] = _o_0[1];
    o[2] = (u32)_o_0[2];
    o[3] = (u32)_o_0[3];
    o[4] = (u32)_o_0[4];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_sc_3(Env e, THR Term* o, Term r0, Term r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, Term r7, u32 r8) {
  Term _w5_0 = r0;
  Term _cnt_0 = r1;
  u32 _i_0 = r2;
  u32 _lb_0 = r3;
  u32 _ls_0 = r4;
  u32 _hi_0 = r5;
  u32 _lo_0 = r6;
  Term _r_0 = r7;
  u32 _r_1 = r8;
  for (;;) {
    Term _a_0 = (2ull >= 32 ? 0 : U32_BIN(_i_0, <<, 2ull));
    Term _at_0 = blk_loc(e.mem, _r_0);
    Term _at_1 = blk_at(_r_0, U32_BIN(_a_0, +, 3ull), 0);
    u32 _c_0 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
    Term _o_0[4];
    if (spin_pf_core_sc_4(e, _o_0, _w5_0, _cnt_0, _i_0, _lb_0, _ls_0, _hi_0, _lo_0, _r_1, _r_0, _c_0) == 0) {
      return 0;
    }
    o[0] = _o_0[0];
    o[1] = _o_0[1];
    o[2] = _o_0[2];
    o[3] = (u32)_o_0[3];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_sn_1(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, Term r6, Term r7, Term r8, Term r9, Term r10, u32 r11, u32 r12, u32 r13, u32 r14, u32 r15, u32 r16, Term r17, u32 r18) {
  u32 _mode_0 = r0;
  u32 _rb_0 = r1;
  u32 _rb_1 = r2;
  u32 _rb_2 = r3;
  u32 _rb_3 = r4;
  u32 _rb_4 = r5;
  Term _uc_0 = r6;
  Term _tb_0 = r7;
  Term _rc_0 = r8;
  Term _e_0 = r9;
  Term _g_0 = r10;
  u32 _i_0 = r11;
  u32 _phi_0 = r12;
  u32 _plo_0 = r13;
  u32 _valid_0 = r14;
  u32 _ls_0 = r15;
  u32 _gn_0 = r16;
  Term _r_0 = r17;
  u32 _r_1 = r18;
  for (;;) {
    Term _a_0 = (2ull >= 32 ? 0 : U32_BIN(_i_0, <<, 2ull));
    Term _at_0 = blk_loc(e.mem, _r_0);
    Term _at_1 = blk_at(_r_0, U32_BIN(_a_0, +, 1ull), 0);
    u32 _c_0 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
    Term _o_0[12];
    if (spin_pf_core_sn_2(e, _o_0, _mode_0, _rb_0, _rb_1, _rb_2, _rb_3, _rb_4, _uc_0, _tb_0, _rc_0, _e_0, _g_0, _i_0, _phi_0, _plo_0, _valid_0, _ls_0, _gn_0, _r_1, _r_0, _c_0) == 0) {
      return 0;
    }
    o[0] = _o_0[0];
    o[1] = _o_0[1];
    o[2] = _o_0[2];
    o[3] = _o_0[3];
    o[4] = _o_0[4];
    o[5] = _o_0[5];
    o[6] = (u32)_o_0[6];
    o[7] = (u32)_o_0[7];
    o[8] = (u32)_o_0[8];
    o[9] = (u32)_o_0[9];
    o[10] = (u32)_o_0[10];
    o[11] = (u32)_o_0[11];
  break;
  }
  return 1;
}

INLINE Term spin_Bool_pick(Env e, THR Term* o, u32 r0, Term r1, Term r2) {
  u32 _c_0 = r0;
  Term _a_0 = r1;
  Term _b_0 = r2;
  for (;;) {
    if (_c_0 == 0) {
      term_sink(e, _a_0);
      o[0] = _b_0;
    } else {
      term_sink(e, _b_0);
      o[0] = _a_0;
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_fasta_depth(Env e, THR Term* o, u32 r0) {
  u32 _n_0 = r0;
  for (;;) {
    Term _o_0[1];
    if (spin_pf_fasta_depth_go(e, _o_0, 31ull, _n_0, 0ull, U32_BIN(1ull, >=, _n_0)) == 0) {
      return 0;
    }
    o[0] = ((u64)((u32)_o_0[0]));
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_arr_new(Env e, THR Term* o, u32 r0) {
  u32 _n_0 = r0;
  for (;;) {
    Term _o_0[1];
    if (spin_U32_max(e, _o_0, _n_0, 1ull) == 0) {
      return 0;
    }
    Term _o_1[1];
    if (spin_pf_fasta_depth(e, _o_1, (u32)_o_0[0]) == 0) {
      return 0;
    }
    Term _fv_0[1];
    _fv_0[0] = 0ull;
    o[0] = blk_new(e, 0, _o_1[0], 0, 1, _fv_0);
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_sn_go(Env e, THR Term* o, Term r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, Term r7, Term r8, Term r9, Term r10, Term r11, Term r12, u32 r13, u32 r14, u32 r15, u32 r16, u32 r17, u32 r18) {
  Term _n_0 = r0;
  u32 _mode_0 = r1;
  u32 _rb_0 = r2;
  u32 _rb_1 = r3;
  u32 _rb_2 = r4;
  u32 _rb_3 = r5;
  u32 _rb_4 = r6;
  Term _st_0 = r7;
  Term _st_1 = r8;
  Term _st_2 = r9;
  Term _st_3 = r10;
  Term _st_4 = r11;
  Term _st_5 = r12;
  u32 _st_6 = r13;
  u32 _st_7 = r14;
  u32 _st_8 = r15;
  u32 _st_9 = r16;
  u32 _st_10 = r17;
  u32 _st_11 = r18;
  WL_SPIN
    if (_n_0 == 0) {
      o[0] = _st_0;
      o[1] = _st_1;
      o[2] = _st_2;
      o[3] = _st_3;
      o[4] = _st_4;
      o[5] = _st_5;
      o[6] = _st_6;
      o[7] = _st_7;
      o[8] = _st_8;
      o[9] = _st_9;
      o[10] = _st_10;
      o[11] = _st_11;
    } else {
      Term _p_0 = (_n_0 - 1);
      Term _o_0[12];
      if (spin_pf_core_sn_step(e, _o_0, _mode_0, _rb_0, _rb_1, _rb_2, _rb_3, _rb_4, _st_0, _st_1, _st_2, _st_3, _st_4, _st_5, _st_6, _st_7, _st_8, _st_9, _st_10, _st_11) == 0) {
        return 0;
      }
      r0 = _p_0;
      r1 = _mode_0;
      r2 = _rb_0;
      r3 = _rb_1;
      r4 = _rb_2;
      r5 = _rb_3;
      r6 = _rb_4;
      r7 = _o_0[0];
      r8 = _o_0[1];
      r9 = _o_0[2];
      r10 = _o_0[3];
      r11 = _o_0[4];
      r12 = _o_0[5];
      r13 = (u32)_o_0[6];
      r14 = (u32)_o_0[7];
      r15 = (u32)_o_0[8];
      r16 = (u32)_o_0[9];
      r17 = (u32)_o_0[10];
      r18 = (u32)_o_0[11];
      _n_0 = r0;
      _mode_0 = r1;
      _rb_0 = r2;
      _rb_1 = r3;
      _rb_2 = r4;
      _rb_3 = r5;
      _rb_4 = r6;
      _st_0 = r7;
      _st_1 = r8;
      _st_2 = r9;
      _st_3 = r10;
      _st_4 = r11;
      _st_5 = r12;
      _st_6 = r13;
      _st_7 = r14;
      _st_8 = r15;
      _st_9 = r16;
      _st_10 = r17;
      _st_11 = r18;
      WL_AGAIN(spin_pf_core_sn_go);
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_gt_split(Env e, THR Term* o, u32 r0, Term r1, Term r2, Term r3, Term r4, Term r5, Term r6, u32 r7, u32 r8, u32 r9, u32 r10, u32 r11, u32 r12) {
  u32 _nr_0 = r0;
  Term _st_0 = r1;
  Term _st_1 = r2;
  Term _st_2 = r3;
  Term _st_3 = r4;
  Term _st_4 = r5;
  Term _st_5 = r6;
  u32 _st_6 = r7;
  u32 _st_7 = r8;
  u32 _st_8 = r9;
  u32 _st_9 = r10;
  u32 _st_10 = r11;
  u32 _st_11 = r12;
  for (;;) {
    term_sink(e, _st_0);
    term_sink(e, _st_2);
    term_sink(e, _st_5);
    Term _o_0[5];
    if (spin_pf_core_split_go(e, _o_0, ((u64)(_nr_0)), 4294967295ull, 1ull, 0ull, 0ull, _st_4, _st_3, term_pak(CID_pf_core_BNil, 0)) == 0) {
      return 0;
    }
    Term _o_1[1];
    if (spin_pf_core_split_fin(e, _o_1, (u32)_o_0[0], (u32)_o_0[1], _o_0[2], _o_0[3], _o_0[4]) == 0) {
      return 0;
    }
    o[0] = _st_1;
    o[1] = _o_1[0];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_h_slot(Env e, THR Term* o, u32 r0, u32 r1) {
  u32 _key_0 = r0;
  u32 _lg_0 = r1;
  for (;;) {
    Term _o_0[1];
    if (spin_pf_core_shr(e, _o_0, U32_BIN(_key_0, *, 2654435761ull), U32_BIN(32ull, -, _lg_0)) == 0) {
      return 0;
    }
    o[0] = (u32)_o_0[0];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_hp_go(Env e, THR Term* o, Term r0, u32 r1, Term r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7) {
  Term _fuel_0 = r0;
  u32 _s_0 = r1;
  Term _s_1 = r2;
  u32 _s_2 = r3;
  u32 _s_3 = r4;
  u32 _s_4 = r5;
  u32 _s_5 = r6;
  u32 _s_6 = r7;
  WL_SPIN
    if (_fuel_0 == 0) {
      if (_s_0 == 0) {
        o[0] = 0;
        o[1] = _s_1;
        o[2] = _s_2;
        o[3] = _s_3;
        o[4] = _s_4;
        o[5] = _s_5;
        o[6] = _s_6;
      } else {
        o[0] = 0;
        o[1] = _s_1;
        o[2] = _s_2;
        o[3] = _s_3;
        o[4] = _s_4;
        o[5] = _s_5;
        o[6] = _s_6;
      }
    } else {
      Term _f_0 = (_fuel_0 - 1);
      if (_s_0 == 0) {
        o[0] = 0;
        o[1] = _s_1;
        o[2] = _s_2;
        o[3] = _s_3;
        o[4] = _s_4;
        o[5] = _s_5;
        o[6] = _s_6;
      } else {
        Term _at_0 = blk_loc(e.mem, _s_1);
        Term _at_1 = blk_at(_s_1, (1ull >= 32 ? 0 : U32_BIN(_s_4, <<, 1ull)), 0);
        u32 _c_0 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
        Term _o_0[7];
        if (spin_pf_core_hp_rd(e, _o_0, _s_2, _s_3, _s_4, _s_5, _s_1, _c_0) == 0) {
          return 0;
        }
        r0 = _f_0;
        r1 = (u32)_o_0[0];
        r2 = _o_0[1];
        r3 = (u32)_o_0[2];
        r4 = (u32)_o_0[3];
        r5 = (u32)_o_0[4];
        r6 = (u32)_o_0[5];
        r7 = (u32)_o_0[6];
        _fuel_0 = r0;
        _s_0 = r1;
        _s_1 = r2;
        _s_2 = r3;
        _s_3 = r4;
        _s_4 = r5;
        _s_5 = r6;
        _s_6 = r7;
        WL_AGAIN(spin_pf_core_hp_go);
      }
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_ht_chk(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, Term r3) {
  u32 _big_0 = r0;
  u32 _lg_0 = r1;
  u32 _cnt_0 = r2;
  Term _a_0 = r3;
  for (;;) {
    if (_big_0 == 1) {
      Term _o_0[3];
      if (spin_pf_core_ht_grow(e, _o_0, _lg_0, _cnt_0, _a_0) == 0) {
        return 0;
      }
      o[0] = (u32)_o_0[0];
      o[1] = (u32)_o_0[1];
      o[2] = _o_0[2];
    } else {
      o[0] = _lg_0;
      o[1] = _cnt_0;
      o[2] = _a_0;
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_top_bits(Env e, THR Term* o, u32 r0, u32 r1) {
  u32 _h_0 = r0;
  u32 _b_0 = r1;
  for (;;) {
    Term _o_0[1];
    if (spin_pf_core_shr(e, _o_0, _h_0, U32_BIN(32ull, -, _b_0)) == 0) {
      return 0;
    }
    Term _o_1[1];
    if (spin_pf_core_sel(e, _o_1, U32_BIN(_b_0, ==, 0ull), 0ull, (u32)_o_0[0]) == 0) {
      return 0;
    }
    o[0] = (u32)_o_1[0];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_act_k(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, u32 r9, u32 r10, u32 r11, u32 r12, u32 r13, u32 r14, u32 r15, u32 r16, u32 r17, u32 r18, u32 r19, Term r20, Term r21, u32 r22) {
  u32 _cnt_0 = r0;
  u32 _b_0 = r1;
  u32 _khi_0 = r2;
  u32 _klo_0 = r3;
  u32 _c_0 = r4;
  u32 _c_1 = r5;
  u32 _c_2 = r6;
  u32 _c_3 = r7;
  u32 _c_4 = r8;
  u32 _c_5 = r9;
  u32 _c_6 = r10;
  u32 _c_7 = r11;
  u32 _c_8 = r12;
  u32 _c_9 = r13;
  u32 _c_10 = r14;
  u32 _c_11 = r15;
  u32 _c_12 = r16;
  u32 _usef_0 = r17;
  u32 _p_0 = r18;
  u32 _lq_0 = r19;
  Term _x_0 = r20;
  Term _x_1 = r21;
  u32 _x_2 = r22;
  for (;;) {
    if (_cnt_0 == 1) {
      Term _o_0[1];
      if (spin_pf_core_sample_ok(e, _o_0, _usef_0, _khi_0, _klo_0, _c_0, _c_1, _c_2, _c_3, _c_4, _c_5, _c_6, _c_7, _c_8, _c_9, _c_10, _c_11, _c_12) == 0) {
        return 0;
      }
      Term _o_1[3];
      if (spin_pf_core_act_count(e, _o_1, (u32)_o_0[0], _b_0, _x_0, _x_1, _x_2) == 0) {
        return 0;
      }
      o[0] = _o_1[0];
      o[1] = _o_1[1];
      o[2] = (u32)_o_1[2];
    } else {
      Term _o_2[1];
      if (spin_pf_core_shr(e, _o_2, _b_0, _lq_0) == 0) {
        return 0;
      }
      Term _o_3[1];
      if (spin_pf_core_shl(e, _o_3, 1ull, _lq_0) == 0) {
        return 0;
      }
      Term _a_0 = U32_BIN((u32)_o_3[0], -, 1ull);
      Term _o_4[3];
      if (spin_pf_core_act_fill_in(e, _o_4, U32_BIN((u32)_o_2[0], ==, _p_0), _khi_0, _klo_0, U32_BIN(_b_0, &, _a_0), _c_0, _c_1, _c_2, _c_3, _c_4, _c_5, _c_6, _c_7, _c_8, _c_9, _c_10, _c_11, _c_12, _usef_0, _x_0, _x_1, _x_2) == 0) {
        return 0;
      }
      o[0] = _o_4[0];
      o[1] = _o_4[1];
      o[2] = (u32)_o_4[2];
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_sel_rw_go(Env e, THR Term* o, Term r0, u32 r1, Term r2, Term r3, u32 r4, u32 r5) {
  Term _n_0 = r0;
  u32 _nmax_0 = r1;
  Term _st_0 = r2;
  Term _st_1 = r3;
  u32 _st_2 = r4;
  u32 _st_3 = r5;
  WL_SPIN
    if (_n_0 == 0) {
      o[0] = _st_0;
      o[1] = _st_1;
      o[2] = _st_2;
      o[3] = _st_3;
    } else {
      Term _p_0 = (_n_0 - 1);
      Term _o_0[4];
      if (spin_pf_sel_rw_step(e, _o_0, _nmax_0, _st_0, _st_1, _st_2, _st_3) == 0) {
        return 0;
      }
      r0 = _p_0;
      r1 = _nmax_0;
      r2 = _o_0[0];
      r3 = _o_0[1];
      r4 = (u32)_o_0[2];
      r5 = (u32)_o_0[3];
      _n_0 = r0;
      _nmax_0 = r1;
      _st_0 = r2;
      _st_1 = r3;
      _st_2 = r4;
      _st_3 = r5;
      WL_AGAIN(spin_pf_sel_rw_go);
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_sel_row_done(Env e, THR Term* o, Term r0, Term r1, u32 r2, u32 r3) {
  Term _st_0 = r0;
  Term _st_1 = r1;
  u32 _st_2 = r2;
  u32 _st_3 = r3;
  for (;;) {
    Term _o_0[1];
    if (spin_pf_core_sel(e, _o_0, U32_BIN(_st_2, >, 1ull), U32_BIN(_st_2, -, 1ull), 0ull) == 0) {
      return 0;
    }
    Term _o_1[1];
    if (spin_pf_core_rs_go(e, _o_1, ((u64)((u32)_o_0[0])), 1ull, 0ull, _st_1) == 0) {
      return 0;
    }
    Term _o_2[3];
    if (spin_pf_sel_row_sorted(e, _o_2, _st_0, _st_2, _o_1[0]) == 0) {
      return 0;
    }
    o[0] = _o_2[0];
    o[1] = _o_2[1];
    o[2] = _o_2[2];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_rs_v(Env e, THR Term* o, Term r0, Term r1, u32 r2, u32 r3, u32 r4, Term r5, u32 r6) {
  Term _f_0 = r0;
  Term _cnt_0 = r1;
  u32 _i_0 = r2;
  u32 _sh_0 = r3;
  u32 _k_0 = r4;
  Term _r_0 = r5;
  u32 _r_1 = r6;
  for (;;) {
    Term _o_0[1];
    if (spin_pf_core_dig(e, _o_0, _k_0, _sh_0) == 0) {
      return 0;
    }
    Term _at_0 = blk_loc(e.mem, _cnt_0);
    Term _at_1 = blk_at(_cnt_0, (u32)_o_0[0], 0);
    u32 _c_0 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
    Term _o_1[4];
    if (spin_pf_core_rs_p(e, _o_1, _r_0, _f_0, _i_0, (u32)_o_0[0], _k_0, _r_1, _cnt_0, _c_0) == 0) {
      return 0;
    }
    o[0] = _o_1[0];
    o[1] = _o_1[1];
    o[2] = _o_1[2];
    o[3] = (u32)_o_1[3];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_fr_in(Env e, THR Term* o, u32 r0, Term r1, Term r2, Term r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, u32 r9, u32 r10, u32 r11, u32 r12, u32 r13) {
  u32 _inr_0 = r0;
  Term _e_0 = r1;
  Term _uc_0 = r2;
  Term _row_0 = r3;
  u32 _code_0 = r4;
  u32 _base_0 = r5;
  u32 _ub_0 = r6;
  u32 _p_0 = r7;
  u32 _p_1 = r8;
  u32 _p_2 = r9;
  u32 _p_3 = r10;
  u32 _p_4 = r11;
  u32 _p_5 = r12;
  u32 _j_0 = r13;
  for (;;) {
    if (_inr_0 == 1) {
      u32 _j1_0 = U32_BIN(_j_0, -, 1ull);
      Term _a_0 = (1ull >= 32 ? 0 : U32_BIN(_j1_0, <<, 1ull));
      Term _at_0 = blk_loc(e.mem, _e_0);
      Term _at_1 = blk_at(_e_0, U32_BIN(_a_0, +, 1ull), 0);
      u32 _c_0 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
      Term _o_0[5];
      if (spin_pf_core_fr_v(e, _o_0, _uc_0, _row_0, U32_BIN(_code_0, -, _base_0), _ub_0, _p_0, _p_1, _p_2, _p_3, _p_4, _p_5, _j1_0, _e_0, _c_0) == 0) {
        return 0;
      }
      o[0] = (u32)_o_0[0];
      o[1] = _o_0[1];
      o[2] = _o_0[2];
      o[3] = _o_0[3];
      o[4] = (u32)_o_0[4];
    } else {
      o[0] = 0;
      o[1] = _e_0;
      o[2] = _uc_0;
      o[3] = _row_0;
      o[4] = _j_0;
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_ge_lo(Env e, THR Term* o, Term r0, u32 r1, u32 r2, u32 r3, Term r4, u32 r5) {
  Term _w4_0 = r0;
  u32 _i_0 = r1;
  u32 _w_0 = r2;
  u32 _hi_0 = r3;
  Term _r_0 = r4;
  u32 _r_1 = r5;
  for (;;) {
    Term _a_0 = U32_BIN(_i_0, *, 3ull);
    Term _at_0 = blk_loc(e.mem, _r_0);
    Term _at_1 = blk_at(_r_0, U32_BIN(_a_0, +, 2ull), 0);
    u32 _c_0 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
    Term _o_0[5];
    if (spin_pf_core_ge_s(e, _o_0, _w4_0, _i_0, _w_0, _hi_0, _r_1, _r_0, _c_0) == 0) {
      return 0;
    }
    o[0] = _o_0[0];
    o[1] = _o_0[1];
    o[2] = (u32)_o_0[2];
    o[3] = (u32)_o_0[3];
    o[4] = (u32)_o_0[4];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_sc_2(Env e, THR Term* o, Term r0, Term r1, u32 r2, u32 r3, u32 r4, u32 r5, Term r6, u32 r7) {
  Term _w5_0 = r0;
  Term _cnt_0 = r1;
  u32 _i_0 = r2;
  u32 _lb_0 = r3;
  u32 _ls_0 = r4;
  u32 _hi_0 = r5;
  Term _r_0 = r6;
  u32 _r_1 = r7;
  for (;;) {
    Term _a_0 = (2ull >= 32 ? 0 : U32_BIN(_i_0, <<, 2ull));
    Term _at_0 = blk_loc(e.mem, _r_0);
    Term _at_1 = blk_at(_r_0, U32_BIN(_a_0, +, 2ull), 0);
    u32 _c_0 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
    Term _o_0[4];
    if (spin_pf_core_sc_3(e, _o_0, _w5_0, _cnt_0, _i_0, _lb_0, _ls_0, _hi_0, _r_1, _r_0, _c_0) == 0) {
      return 0;
    }
    o[0] = _o_0[0];
    o[1] = _o_0[1];
    o[2] = _o_0[2];
    o[3] = (u32)_o_0[3];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_sb_r(Env e, THR Term* o, Term r0, u32 r1, u32 r2, Term r3, u32 r4) {
  Term _a_0 = r0;
  u32 _sub_0 = r1;
  u32 _prev_0 = r2;
  Term _r_0 = r3;
  u32 _r_1 = r4;
  for (;;) {
    u32 _n_0 = U32_BIN(_r_1, -, _prev_0);
    Term _o_0[1];
    if (spin_pf_core_sel(e, _o_0, U32_BIN(_n_0, >, 1ull), U32_BIN(_n_0, -, 1ull), 0ull) == 0) {
      return 0;
    }
    Term _o_1[1];
    if (spin_pf_core_rs_go(e, _o_1, ((u64)((u32)_o_0[0])), U32_BIN(_prev_0, +, 1ull), _prev_0, _a_0) == 0) {
      return 0;
    }
    o[0] = _o_1[0];
    o[1] = _r_0;
    o[2] = U32_BIN(_sub_0, +, 1ull);
    o[3] = _r_1;
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_sn_step(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, Term r6, Term r7, Term r8, Term r9, Term r10, Term r11, u32 r12, u32 r13, u32 r14, u32 r15, u32 r16, u32 r17) {
  u32 _mode_0 = r0;
  u32 _rb_0 = r1;
  u32 _rb_1 = r2;
  u32 _rb_2 = r3;
  u32 _rb_3 = r4;
  u32 _rb_4 = r5;
  Term _st_0 = r6;
  Term _st_1 = r7;
  Term _st_2 = r8;
  Term _st_3 = r9;
  Term _st_4 = r10;
  Term _st_5 = r11;
  u32 _st_6 = r12;
  u32 _st_7 = r13;
  u32 _st_8 = r14;
  u32 _st_9 = r15;
  u32 _st_10 = r16;
  u32 _st_11 = r17;
  for (;;) {
    Term _at_0 = blk_loc(e.mem, _st_0);
    Term _at_1 = blk_at(_st_0, (2ull >= 32 ? 0 : U32_BIN(_st_6, <<, 2ull)), 0);
    u32 _c_0 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
    Term _o_0[12];
    if (spin_pf_core_sn_1(e, _o_0, _mode_0, _rb_0, _rb_1, _rb_2, _rb_3, _rb_4, _st_1, _st_2, _st_3, _st_4, _st_5, _st_6, _st_7, _st_8, _st_9, _st_10, _st_11, _st_0, _c_0) == 0) {
      return 0;
    }
    o[0] = _o_0[0];
    o[1] = _o_0[1];
    o[2] = _o_0[2];
    o[3] = _o_0[3];
    o[4] = _o_0[4];
    o[5] = _o_0[5];
    o[6] = (u32)_o_0[6];
    o[7] = (u32)_o_0[7];
    o[8] = (u32)_o_0[8];
    o[9] = (u32)_o_0[9];
    o[10] = (u32)_o_0[10];
    o[11] = (u32)_o_0[11];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_prefix(Env e, THR Term* o, u32 r0, Term r1) {
  u32 _n_0 = r0;
  Term _a_0 = r1;
  for (;;) {
    Term _o_0[3];
    if (spin_pf_core_pf_go(e, _o_0, ((u64)(_n_0)), _a_0, 0ull, 0ull) == 0) {
      return 0;
    }
    Term _o_1[1];
    if (spin_pf_core_pf_fin(e, _o_1, _o_0[0], (u32)_o_0[1], (u32)_o_0[2]) == 0) {
      return 0;
    }
    o[0] = _o_1[0];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_gt_pass2(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, Term r8, Term r9, Term r10, u32 r11) {
  u32 _m_0 = r0;
  u32 _n_0 = r1;
  u32 _nr_0 = r2;
  u32 _rb_0 = r3;
  u32 _rb_1 = r4;
  u32 _rb_2 = r5;
  u32 _rb_3 = r6;
  u32 _rb_4 = r7;
  Term _a_0 = r8;
  Term _uc_0 = r9;
  Term _r_0 = r10;
  u32 _r_1 = r11;
  for (;;) {
    Term _o_0[1];
    if (spin_Bool_pick(e, _o_0, U32_BIN(1ull, <, 1ull), 1ull, 1ull) == 0) {
      return 0;
    }
    Term _o_1[1];
    if (spin_pf_fasta_depth(e, _o_1, _o_0[0]) == 0) {
      return 0;
    }
    Term _fv_0[1];
    _fv_0[0] = 0ull;
    Term _o_2[1];
    if (spin_pf_core_arr_new(e, _o_2, _r_1) == 0) {
      return 0;
    }
    Term _o_3[1];
    if (spin_U32_min(e, _o_3, _n_0, _m_0) == 0) {
      return 0;
    }
    Term _o_4[1];
    if (spin_pf_core_arr_new(e, _o_4, (u32)_o_3[0]) == 0) {
      return 0;
    }
    Term _o_5[12];
    if (spin_pf_core_sn_go(e, _o_5, ((u64)(_m_0)), 1ull, _rb_0, _rb_1, _rb_2, _rb_3, _rb_4, _a_0, _uc_0, blk_new(e, 0, _o_1[0], 0, 1, _fv_0), _r_0, _o_2[0], _o_4[0], 0ull, 0ull, 0ull, 0, 0ull, 0ull) == 0) {
      return 0;
    }
    Term _o_6[2];
    if (spin_pf_core_gt_split(e, _o_6, _nr_0, _o_5[0], _o_5[1], _o_5[2], _o_5[3], _o_5[4], _o_5[5], (u32)_o_5[6], (u32)_o_5[7], (u32)_o_5[8], (u32)_o_5[9], (u32)_o_5[10], (u32)_o_5[11]) == 0) {
      return 0;
    }
    o[0] = _o_6[0];
    o[1] = _o_6[1];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_ht_added(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, Term r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8) {
  u32 _lg_0 = r0;
  u32 _cnt_0 = r1;
  u32 _hp_0 = r2;
  Term _hp_1 = r3;
  u32 _hp_2 = r4;
  u32 _hp_3 = r5;
  u32 _hp_4 = r6;
  u32 _hp_5 = r7;
  u32 _hp_6 = r8;
  for (;;) {
    Term _o_0[1];
    if (spin_pf_core_b2u(e, _o_0, _hp_6) == 0) {
      return 0;
    }
    u32 _c2_0 = U32_BIN(_cnt_0, +, (u32)_o_0[0]);
    Term _o_1[1];
    if (spin_pf_core_shl(e, _o_1, 1ull, _lg_0) == 0) {
      return 0;
    }
    Term _a_0 = (1ull >= 32 ? 0 : U32_BIN(_c2_0, <<, 1ull));
    Term _o_2[3];
    if (spin_pf_core_ht_chk(e, _o_2, U32_BIN(_a_0, >, (u32)_o_1[0]), _lg_0, _c2_0, _hp_1) == 0) {
      return 0;
    }
    o[0] = (u32)_o_2[0];
    o[1] = (u32)_o_2[1];
    o[2] = _o_2[2];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_act(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, u32 r9, u32 r10, u32 r11, u32 r12, u32 r13, u32 r14, u32 r15, Term r16, Term r17, u32 r18) {
  u32 _mode_0 = r0;
  u32 _khi_0 = r1;
  u32 _klo_0 = r2;
  u32 _c_0 = r3;
  u32 _c_1 = r4;
  u32 _c_2 = r5;
  u32 _c_3 = r6;
  u32 _c_4 = r7;
  u32 _c_5 = r8;
  u32 _c_6 = r9;
  u32 _c_7 = r10;
  u32 _c_8 = r11;
  u32 _c_9 = r12;
  u32 _c_10 = r13;
  u32 _c_11 = r14;
  u32 _c_12 = r15;
  Term _x_0 = r16;
  Term _x_1 = r17;
  u32 _x_2 = r18;
  for (;;) {
    Term _o_0[1];
    if (spin_pf_core_mix(e, _o_0, _khi_0, _klo_0) == 0) {
      return 0;
    }
    Term _o_1[1];
    if (spin_pf_core_top_bits(e, _o_1, (u32)_o_0[0], _c_5) == 0) {
      return 0;
    }
    Term _o_2[3];
    if (spin_pf_core_act_k(e, _o_2, U32_BIN(_mode_0, ==, 0ull), (u32)_o_1[0], _khi_0, _klo_0, _c_0, _c_1, _c_2, _c_3, _c_4, _c_5, _c_6, _c_7, _c_8, _c_9, _c_10, _c_11, _c_12, _c_8, _c_7, _c_6, _x_0, _x_1, _x_2) == 0) {
      return 0;
    }
    o[0] = _o_2[0];
    o[1] = _o_2[1];
    o[2] = (u32)_o_2[2];
  break;
  }
  return 1;
}

INLINE Term spin_pf_sel_row_select(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, Term r3, Term r4) {
  u32 _start_0 = r0;
  u32 _end_0 = r1;
  u32 _nmax_0 = r2;
  Term _e_0 = r3;
  Term _t_0 = r4;
  for (;;) {
    Term _a_0 = U32_BIN(_end_0, -, _start_0);
    Term _o_0[4];
    if (spin_pf_sel_rw_go(e, _o_0, ((u64)(_a_0)), _nmax_0, _e_0, _t_0, 0ull, _start_0) == 0) {
      return 0;
    }
    Term _o_1[3];
    if (spin_pf_sel_row_done(e, _o_1, _o_0[0], _o_0[1], (u32)_o_0[2], (u32)_o_0[3]) == 0) {
      return 0;
    }
    o[0] = _o_1[0];
    o[1] = _o_1[1];
    o[2] = _o_1[2];
  break;
  }
  return 1;
}

INLINE Term spin_pf_sel_ra_fin(Env e, THR Term* o, Term r0, Term r1, Term r2, u32 r3, Term r4, Term r5, Term r6) {
  Term _st_0 = r0;
  Term _cur_0 = r1;
  Term _rows_0 = r2;
  u32 _r_0 = r3;
  Term _ro_0 = r4;
  Term _ro_1 = r5;
  Term _ro_2 = r6;
  for (;;) {
    u64 _nd_0 = heap_alloc(e, 1);
    e.mem[_nd_0 + 0] = rfc_seal(e, _ro_2);
    e.mem[_nd_0 + 1] = rfc_seal(e, _rows_0);
    o[0] = _ro_0;
    o[1] = _ro_1;
    o[2] = _st_0;
    o[3] = _cur_0;
    o[4] = term_ctr(CID_Con, _nd_0);
    o[5] = _r_0;
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_hx_v(Env e, THR Term* o, Term r0, u32 r1, u32 r2, u32 r3, Term r4, u32 r5) {
  Term _e_0 = r0;
  u32 _i_0 = r1;
  u32 _w_0 = r2;
  u32 _k_0 = r3;
  Term _r_0 = r4;
  u32 _r_1 = r5;
  for (;;) {
    u32 _o_0 = (1ull >= 32 ? 0 : U32_BIN(_w_0, <<, 1ull));
    Term _at_0 = blk_loc(e.mem, _e_0);
    Term _at_1 = blk_at(_e_0, _o_0, 0);
    u32 _c_0 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
    blk_write(e.mem, 0, _at_0, _at_1 + 0, U32_BIN(_k_0, -, 1ull));
    Term _at_2 = blk_loc(e.mem, _e_0);
    Term _at_3 = blk_at(_e_0, U32_BIN(_o_0, +, 1ull), 0);
    u32 _c_1 = blk_read(e.mem, 0, _at_2, _at_3 + 0);
    blk_write(e.mem, 0, _at_2, _at_3 + 0, _r_1);
    o[0] = _r_0;
    o[1] = _e_0;
    o[2] = U32_BIN(_i_0, +, 1ull);
    o[3] = U32_BIN(_w_0, +, 1ull);
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_rs_k(Env e, THR Term* o, Term r0, Term r1, u32 r2, u32 r3, Term r4, u32 r5) {
  Term _f_0 = r0;
  Term _cnt_0 = r1;
  u32 _i_0 = r2;
  u32 _sh_0 = r3;
  Term _r_0 = r4;
  u32 _r_1 = r5;
  for (;;) {
    Term _a_0 = (1ull >= 32 ? 0 : U32_BIN(_i_0, <<, 1ull));
    Term _at_0 = blk_loc(e.mem, _r_0);
    Term _at_1 = blk_at(_r_0, U32_BIN(_a_0, +, 1ull), 0);
    u32 _c_0 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
    Term _o_0[4];
    if (spin_pf_core_rs_v(e, _o_0, _f_0, _cnt_0, _i_0, _sh_0, _r_1, _r_0, _c_0) == 0) {
      return 0;
    }
    o[0] = _o_0[0];
    o[1] = _o_0[1];
    o[2] = _o_0[2];
    o[3] = (u32)_o_0[3];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_fr_k(Env e, THR Term* o, Term r0, Term r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, u32 r9, u32 r10, Term r11, u32 r12) {
  Term _uc_0 = r0;
  Term _row_0 = r1;
  u32 _base_0 = r2;
  u32 _ub_0 = r3;
  u32 _p_0 = r4;
  u32 _p_1 = r5;
  u32 _p_2 = r6;
  u32 _p_3 = r7;
  u32 _p_4 = r8;
  u32 _p_5 = r9;
  u32 _j_0 = r10;
  Term _r_0 = r11;
  u32 _r_1 = r12;
  for (;;) {
    Term _o_0[5];
    if (spin_pf_core_fr_in(e, _o_0, U32_BIN(_r_1, >=, _base_0), _r_0, _uc_0, _row_0, _r_1, _base_0, _ub_0, _p_0, _p_1, _p_2, _p_3, _p_4, _p_5, _j_0) == 0) {
      return 0;
    }
    o[0] = (u32)_o_0[0];
    o[1] = _o_0[1];
    o[2] = _o_0[2];
    o[3] = _o_0[3];
    o[4] = (u32)_o_0[4];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_ge_1(Env e, THR Term* o, Term r0, u32 r1, u32 r2, u32 r3, Term r4, u32 r5) {
  Term _w4_0 = r0;
  u32 _i_0 = r1;
  u32 _w_0 = r2;
  u32 _s_0 = r3;
  Term _r_0 = r4;
  u32 _r_1 = r5;
  for (;;) {
    Term _a_0 = U32_BIN(_i_0, *, 3ull);
    Term _at_0 = blk_loc(e.mem, _r_0);
    Term _at_1 = blk_at(_r_0, U32_BIN(_a_0, +, 1ull), 0);
    u32 _c_0 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
    Term _o_0[5];
    if (spin_pf_core_ge_lo(e, _o_0, _w4_0, _i_0, _w_0, _r_1, _r_0, _c_0) == 0) {
      return 0;
    }
    o[0] = _o_0[0];
    o[1] = _o_0[1];
    o[2] = (u32)_o_0[2];
    o[3] = (u32)_o_0[3];
    o[4] = (u32)_o_0[4];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_sc_1(Env e, THR Term* o, Term r0, Term r1, u32 r2, u32 r3, u32 r4, Term r5, u32 r6) {
  Term _w5_0 = r0;
  Term _cnt_0 = r1;
  u32 _i_0 = r2;
  u32 _lb_0 = r3;
  u32 _ls_0 = r4;
  Term _r_0 = r5;
  u32 _r_1 = r6;
  for (;;) {
    Term _a_0 = (2ull >= 32 ? 0 : U32_BIN(_i_0, <<, 2ull));
    Term _at_0 = blk_loc(e.mem, _r_0);
    Term _at_1 = blk_at(_r_0, U32_BIN(_a_0, +, 1ull), 0);
    u32 _c_0 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
    Term _o_0[4];
    if (spin_pf_core_sc_2(e, _o_0, _w5_0, _cnt_0, _i_0, _lb_0, _ls_0, _r_1, _r_0, _c_0) == 0) {
      return 0;
    }
    o[0] = _o_0[0];
    o[1] = _o_0[1];
    o[2] = _o_0[2];
    o[3] = (u32)_o_0[3];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_sb_step(Env e, THR Term* o, Term r0, Term r1, u32 r2, u32 r3) {
  Term _st_0 = r0;
  Term _st_1 = r1;
  u32 _st_2 = r2;
  u32 _st_3 = r3;
  for (;;) {
    Term _at_0 = blk_loc(e.mem, _st_1);
    Term _at_1 = blk_at(_st_1, _st_2, 0);
    u32 _c_0 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
    Term _o_0[4];
    if (spin_pf_core_sb_r(e, _o_0, _st_0, _st_2, _st_3, _st_1, _c_0) == 0) {
      return 0;
    }
    o[0] = _o_0[0];
    o[1] = _o_0[1];
    o[2] = (u32)_o_0[2];
    o[3] = (u32)_o_0[3];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_gt_pass1(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, Term r8, Term r9, Term r10, Term r11, Term r12, Term r13, u32 r14, u32 r15, u32 r16, u32 r17, u32 r18, u32 r19) {
  u32 _m_0 = r0;
  u32 _n_0 = r1;
  u32 _nr_0 = r2;
  u32 _rb_0 = r3;
  u32 _rb_1 = r4;
  u32 _rb_2 = r5;
  u32 _rb_3 = r6;
  u32 _rb_4 = r7;
  Term _st_0 = r8;
  Term _st_1 = r9;
  Term _st_2 = r10;
  Term _st_3 = r11;
  Term _st_4 = r12;
  Term _st_5 = r13;
  u32 _st_6 = r14;
  u32 _st_7 = r15;
  u32 _st_8 = r16;
  u32 _st_9 = r17;
  u32 _st_10 = r18;
  u32 _st_11 = r19;
  for (;;) {
    term_sink(e, _st_2);
    term_sink(e, _st_4);
    term_sink(e, _st_5);
    Term _o_0[1];
    if (spin_pf_core_prefix(e, _o_0, U32_BIN(_nr_0, +, 1ull), _st_3) == 0) {
      return 0;
    }
    Term _at_0 = blk_loc(e.mem, _o_0[0]);
    Term _at_1 = blk_at(_o_0[0], _nr_0, 0);
    u32 _c_0 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
    Term _o_1[2];
    if (spin_pf_core_gt_pass2(e, _o_1, _m_0, _n_0, _nr_0, _rb_0, _rb_1, _rb_2, _rb_3, _rb_4, _st_0, _st_1, _o_0[0], _c_0) == 0) {
      return 0;
    }
    o[0] = _o_1[0];
    o[1] = _o_1[1];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_ht_add(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, Term r4) {
  u32 _code_0 = r0;
  u32 _d_0 = r1;
  u32 _t_0 = r2;
  u32 _t_1 = r3;
  Term _t_2 = r4;
  for (;;) {
    Term _o_0[7];
    if (spin_pf_core_ht_put(e, _o_0, U32_BIN(_code_0, +, 1ull), _d_0, _t_0, _t_2) == 0) {
      return 0;
    }
    Term _o_1[3];
    if (spin_pf_core_ht_added(e, _o_1, _t_0, _t_1, (u32)_o_0[0], _o_0[1], (u32)_o_0[2], (u32)_o_0[3], (u32)_o_0[4], (u32)_o_0[5], (u32)_o_0[6]) == 0) {
      return 0;
    }
    o[0] = (u32)_o_1[0];
    o[1] = (u32)_o_1[1];
    o[2] = _o_1[2];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_act_if(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, u32 r9, u32 r10, u32 r11, u32 r12, u32 r13, u32 r14, u32 r15, u32 r16, Term r17, Term r18, u32 r19) {
  u32 _go_0 = r0;
  u32 _mode_0 = r1;
  u32 _khi_0 = r2;
  u32 _klo_0 = r3;
  u32 _c_0 = r4;
  u32 _c_1 = r5;
  u32 _c_2 = r6;
  u32 _c_3 = r7;
  u32 _c_4 = r8;
  u32 _c_5 = r9;
  u32 _c_6 = r10;
  u32 _c_7 = r11;
  u32 _c_8 = r12;
  u32 _c_9 = r13;
  u32 _c_10 = r14;
  u32 _c_11 = r15;
  u32 _c_12 = r16;
  Term _x_0 = r17;
  Term _x_1 = r18;
  u32 _x_2 = r19;
  for (;;) {
    if (_go_0 == 0) {
      o[0] = _x_0;
      o[1] = _x_1;
      o[2] = _x_2;
    } else {
      Term _o_0[3];
      if (spin_pf_core_act(e, _o_0, _mode_0, _khi_0, _klo_0, _c_0, _c_1, _c_2, _c_3, _c_4, _c_5, _c_6, _c_7, _c_8, _c_9, _c_10, _c_11, _c_12, _x_0, _x_1, _x_2) == 0) {
        return 0;
      }
      o[0] = _o_0[0];
      o[1] = _o_0[1];
      o[2] = (u32)_o_0[2];
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_sel_ra_swap(Env e, THR Term* o, Term r0, Term r1, Term r2, Term r3, u32 r4, u32 r5, u32 r6, Term r7, u32 r8) {
  Term _e_0 = r0;
  Term _t_0 = r1;
  Term _cur_0 = r2;
  Term _rows_0 = r3;
  u32 _r_0 = r4;
  u32 _nmax_0 = r5;
  u32 _end_0 = r6;
  Term _q_0 = r7;
  u32 _q_1 = r8;
  for (;;) {
    Term _o_0[3];
    if (spin_pf_sel_row_select(e, _o_0, _q_1, _end_0, _nmax_0, _e_0, _t_0) == 0) {
      return 0;
    }
    Term _o_1[6];
    if (spin_pf_sel_ra_fin(e, _o_1, _q_0, _cur_0, _rows_0, _r_0, _o_0[0], _o_0[1], _o_0[2]) == 0) {
      return 0;
    }
    o[0] = _o_1[0];
    o[1] = _o_1[1];
    o[2] = _o_1[2];
    o[3] = _o_1[3];
    o[4] = _o_1[4];
    o[5] = (u32)_o_1[5];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_hx_k(Env e, THR Term* o, u32 r0, Term r1, u32 r2, u32 r3, u32 r4, Term r5) {
  u32 _occ_0 = r0;
  Term _e_0 = r1;
  u32 _i_0 = r2;
  u32 _w_0 = r3;
  u32 _k_0 = r4;
  Term _a_0 = r5;
  for (;;) {
    if (_occ_0 == 1) {
      Term _a_1 = (1ull >= 32 ? 0 : U32_BIN(_i_0, <<, 1ull));
      Term _at_0 = blk_loc(e.mem, _a_0);
      Term _at_1 = blk_at(_a_0, U32_BIN(_a_1, +, 1ull), 0);
      u32 _c_0 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
      Term _o_0[4];
      if (spin_pf_core_hx_v(e, _o_0, _e_0, _i_0, _w_0, _k_0, _a_0, _c_0) == 0) {
        return 0;
      }
      o[0] = _o_0[0];
      o[1] = _o_0[1];
      o[2] = (u32)_o_0[2];
      o[3] = (u32)_o_0[3];
    } else {
      o[0] = _a_0;
      o[1] = _e_0;
      o[2] = U32_BIN(_i_0, +, 1ull);
      o[3] = _w_0;
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_rc_r(Env e, THR Term* o, Term r0, u32 r1, u32 r2, Term r3, u32 r4) {
  Term _cnt_0 = r0;
  u32 _i_0 = r1;
  u32 _sh_0 = r2;
  Term _r_0 = r3;
  u32 _r_1 = r4;
  for (;;) {
    Term _o_0[1];
    if (spin_pf_core_dig(e, _o_0, _r_1, _sh_0) == 0) {
      return 0;
    }
    Term _o_1[1];
    if (spin_pf_core_bump(e, _o_1, U32_BIN((u32)_o_0[0], +, 1ull), 1ull, _cnt_0) == 0) {
      return 0;
    }
    o[0] = _r_0;
    o[1] = _o_1[0];
    o[2] = U32_BIN(_i_0, +, 1ull);
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_rs_step(Env e, THR Term* o, u32 r0, Term r1, Term r2, Term r3, u32 r4) {
  u32 _sh_0 = r0;
  Term _st_0 = r1;
  Term _st_1 = r2;
  Term _st_2 = r3;
  u32 _st_3 = r4;
  for (;;) {
    Term _at_0 = blk_loc(e.mem, _st_0);
    Term _at_1 = blk_at(_st_0, (1ull >= 32 ? 0 : U32_BIN(_st_3, <<, 1ull)), 0);
    u32 _c_0 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
    Term _o_0[4];
    if (spin_pf_core_rs_k(e, _o_0, _st_1, _st_2, _st_3, _sh_0, _st_0, _c_0) == 0) {
      return 0;
    }
    o[0] = _o_0[0];
    o[1] = _o_0[1];
    o[2] = _o_0[2];
    o[3] = (u32)_o_0[3];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_fr_go(Env e, THR Term* o, Term r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, u32 r9, Term r10, Term r11, Term r12, u32 r13) {
  Term _fuel_0 = r0;
  u32 _base_0 = r1;
  u32 _ub_0 = r2;
  u32 _p_0 = r3;
  u32 _p_1 = r4;
  u32 _p_2 = r5;
  u32 _p_3 = r6;
  u32 _p_4 = r7;
  u32 _p_5 = r8;
  u32 _s_0 = r9;
  Term _s_1 = r10;
  Term _s_2 = r11;
  Term _s_3 = r12;
  u32 _s_4 = r13;
  WL_SPIN
    if (_fuel_0 == 0) {
      if (_s_0 == 0) {
        o[0] = 0;
        o[1] = _s_1;
        o[2] = _s_2;
        o[3] = _s_3;
        o[4] = _s_4;
      } else {
        o[0] = 0;
        o[1] = _s_1;
        o[2] = _s_2;
        o[3] = _s_3;
        o[4] = _s_4;
      }
    } else {
      Term _f_0 = (_fuel_0 - 1);
      if (_s_0 == 0) {
        o[0] = 0;
        o[1] = _s_1;
        o[2] = _s_2;
        o[3] = _s_3;
        o[4] = _s_4;
      } else {
        Term _a_0 = U32_BIN(_s_4, -, 1ull);
        Term _at_0 = blk_loc(e.mem, _s_1);
        Term _at_1 = blk_at(_s_1, (1ull >= 32 ? 0 : U32_BIN(_a_0, <<, 1ull)), 0);
        u32 _c_0 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
        Term _o_0[5];
        if (spin_pf_core_fr_k(e, _o_0, _s_2, _s_3, _base_0, _ub_0, _p_0, _p_1, _p_2, _p_3, _p_4, _p_5, _s_4, _s_1, _c_0) == 0) {
          return 0;
        }
        r0 = _f_0;
        r1 = _base_0;
        r2 = _ub_0;
        r3 = _p_0;
        r4 = _p_1;
        r5 = _p_2;
        r6 = _p_3;
        r7 = _p_4;
        r8 = _p_5;
        r9 = (u32)_o_0[0];
        r10 = _o_0[1];
        r11 = _o_0[2];
        r12 = _o_0[3];
        r13 = (u32)_o_0[4];
        _fuel_0 = r0;
        _base_0 = r1;
        _ub_0 = r2;
        _p_0 = r3;
        _p_1 = r4;
        _p_2 = r5;
        _p_3 = r6;
        _p_4 = r7;
        _p_5 = r8;
        _s_0 = r9;
        _s_1 = r10;
        _s_2 = r11;
        _s_3 = r12;
        _s_4 = r13;
        WL_AGAIN(spin_pf_core_fr_go);
      }
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_fo_fin(Env e, THR Term* o, Term r0, u32 r1, u32 r2, Term r3, Term r4, Term r5, u32 r6) {
  Term _rows_0 = r0;
  u32 _b_0 = r1;
  u32 _st_0 = r2;
  Term _st_1 = r3;
  Term _st_2 = r4;
  Term _st_3 = r5;
  u32 _st_4 = r6;
  for (;;) {
    u64 _nd_0 = heap_alloc(e, 1);
    e.mem[_nd_0 + 0] = rfc_seal(e, _st_3);
    e.mem[_nd_0 + 1] = rfc_seal(e, _rows_0);
    o[0] = _st_1;
    o[1] = _st_2;
    o[2] = term_ctr(CID_Con, _nd_0);
    o[3] = _b_0;
    o[4] = _st_4;
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_ge_step(Env e, THR Term* o, Term r0, Term r1, u32 r2, u32 r3, u32 r4) {
  Term _st_0 = r0;
  Term _st_1 = r1;
  u32 _st_2 = r2;
  u32 _st_3 = r3;
  u32 _st_4 = r4;
  for (;;) {
    Term _at_0 = blk_loc(e.mem, _st_0);
    Term _at_1 = blk_at(_st_0, U32_BIN(_st_2, *, 3ull), 0);
    u32 _c_0 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
    Term _o_0[5];
    if (spin_pf_core_ge_1(e, _o_0, _st_1, _st_2, _st_3, _st_4, _st_0, _c_0) == 0) {
      return 0;
    }
    o[0] = _o_0[0];
    o[1] = _o_0[1];
    o[2] = (u32)_o_0[2];
    o[3] = (u32)_o_0[3];
    o[4] = (u32)_o_0[4];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_cc_r(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, Term r3, Term r4, u32 r5) {
  u32 _i_0 = r0;
  u32 _lb_0 = r1;
  u32 _ls_0 = r2;
  Term _cnt_0 = r3;
  Term _r_0 = r4;
  u32 _r_1 = r5;
  for (;;) {
    Term _o_0[1];
    if (spin_pf_core_sub_of(e, _o_0, _r_1, _lb_0, _ls_0) == 0) {
      return 0;
    }
    Term _o_1[1];
    if (spin_pf_core_bump(e, _o_1, U32_BIN((u32)_o_0[0], +, 1ull), 1ull, _cnt_0) == 0) {
      return 0;
    }
    o[0] = _r_0;
    o[1] = _o_1[0];
    o[2] = U32_BIN(_i_0, +, 1ull);
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_sc_step(Env e, THR Term* o, u32 r0, u32 r1, Term r2, Term r3, Term r4, u32 r5) {
  u32 _lb_0 = r0;
  u32 _ls_0 = r1;
  Term _st_0 = r2;
  Term _st_1 = r3;
  Term _st_2 = r4;
  u32 _st_3 = r5;
  for (;;) {
    Term _at_0 = blk_loc(e.mem, _st_0);
    Term _at_1 = blk_at(_st_0, (2ull >= 32 ? 0 : U32_BIN(_st_3, <<, 2ull)), 0);
    u32 _c_0 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
    Term _o_0[4];
    if (spin_pf_core_sc_1(e, _o_0, _st_1, _st_2, _st_3, _lb_0, _ls_0, _st_0, _c_0) == 0) {
      return 0;
    }
    o[0] = _o_0[0];
    o[1] = _o_0[1];
    o[2] = _o_0[2];
    o[3] = (u32)_o_0[3];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_sb_go(Env e, THR Term* o, Term r0, Term r1, Term r2, u32 r3, u32 r4) {
  Term _n_0 = r0;
  Term _st_0 = r1;
  Term _st_1 = r2;
  u32 _st_2 = r3;
  u32 _st_3 = r4;
  WL_SPIN
    if (_n_0 == 0) {
      o[0] = _st_0;
      o[1] = _st_1;
      o[2] = _st_2;
      o[3] = _st_3;
    } else {
      Term _p_0 = (_n_0 - 1);
      Term _o_0[4];
      if (spin_pf_core_sb_step(e, _o_0, _st_0, _st_1, _st_2, _st_3) == 0) {
        return 0;
      }
      r0 = _p_0;
      r1 = _o_0[0];
      r2 = _o_0[1];
      r3 = (u32)_o_0[2];
      r4 = (u32)_o_0[3];
      _n_0 = r0;
      _st_0 = r1;
      _st_1 = r2;
      _st_2 = r3;
      _st_3 = r4;
      WL_AGAIN(spin_pf_core_sb_go);
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_sb_fin(Env e, THR Term* o, Term r0, Term r1, u32 r2, u32 r3) {
  Term _st_0 = r0;
  Term _st_1 = r1;
  u32 _st_2 = r2;
  u32 _st_3 = r3;
  for (;;) {
    term_sink(e, _st_1);
    o[0] = _st_0;
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_gt_sorted(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, Term r8) {
  u32 _m_0 = r0;
  u32 _n_0 = r1;
  u32 _nr_0 = r2;
  u32 _rb_0 = r3;
  u32 _rb_1 = r4;
  u32 _rb_2 = r5;
  u32 _rb_3 = r6;
  u32 _rb_4 = r7;
  Term _a_0 = r8;
  for (;;) {
    Term _o_0[1];
    if (spin_pf_core_arr_new(e, _o_0, _n_0) == 0) {
      return 0;
    }
    Term _o_1[1];
    if (spin_Bool_pick(e, _o_1, U32_BIN(1ull, <, 1ull), 1ull, 1ull) == 0) {
      return 0;
    }
    Term _o_2[1];
    if (spin_pf_fasta_depth(e, _o_2, _o_1[0]) == 0) {
      return 0;
    }
    Term _fv_0[1];
    _fv_0[0] = 0ull;
    Term _o_3[1];
    if (spin_pf_core_arr_new(e, _o_3, U32_BIN(_nr_0, +, 1ull)) == 0) {
      return 0;
    }
    Term _o_4[1];
    if (spin_Bool_pick(e, _o_4, U32_BIN(1ull, <, 1ull), 1ull, 1ull) == 0) {
      return 0;
    }
    Term _o_5[1];
    if (spin_pf_fasta_depth(e, _o_5, _o_4[0]) == 0) {
      return 0;
    }
    Term _fv_1[1];
    _fv_1[0] = 0ull;
    Term _o_6[1];
    if (spin_Bool_pick(e, _o_6, U32_BIN(1ull, <, 1ull), 1ull, 1ull) == 0) {
      return 0;
    }
    Term _o_7[1];
    if (spin_pf_fasta_depth(e, _o_7, _o_6[0]) == 0) {
      return 0;
    }
    Term _fv_2[1];
    _fv_2[0] = 0ull;
    Term _o_8[12];
    if (spin_pf_core_sn_go(e, _o_8, ((u64)(_m_0)), 0ull, _rb_0, _rb_1, _rb_2, _rb_3, _rb_4, _a_0, _o_0[0], blk_new(e, 0, _o_2[0], 0, 1, _fv_0), _o_3[0], blk_new(e, 0, _o_5[0], 0, 1, _fv_1), blk_new(e, 0, _o_7[0], 0, 1, _fv_2), 0ull, 0ull, 0ull, 0, 0ull, 0ull) == 0) {
      return 0;
    }
    Term _o_9[2];
    if (spin_pf_core_gt_pass1(e, _o_9, _m_0, _n_0, _nr_0, _rb_0, _rb_1, _rb_2, _rb_3, _rb_4, _o_8[0], _o_8[1], _o_8[2], _o_8[3], _o_8[4], _o_8[5], (u32)_o_8[6], (u32)_o_8[7], (u32)_o_8[8], (u32)_o_8[9], (u32)_o_8[10], (u32)_o_8[11]) == 0) {
      return 0;
    }
    o[0] = _o_9[0];
    o[1] = _o_9[1];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_ap_r(Env e, THR Term* o, u32 r0, u32 r1, Term r2, u32 r3, Term r4, u32 r5) {
  u32 _m_0 = r0;
  u32 _m_1 = r1;
  Term _m_2 = r2;
  u32 _i_0 = r3;
  Term _r_0 = r4;
  u32 _r_1 = r5;
  for (;;) {
    Term _o_0[3];
    if (spin_pf_core_ht_add(e, _o_0, _r_1, 1ull, _m_0, _m_1, _m_2) == 0) {
      return 0;
    }
    o[0] = _r_0;
    o[1] = (u32)_o_0[0];
    o[2] = (u32)_o_0[1];
    o[3] = _o_0[2];
    o[4] = U32_BIN(_i_0, +, 1ull);
  break;
  }
  return 1;
}

INLINE Term spin_pf_fasta_copy(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, Term r3, Term r4) {
  u32 _n_0 = r0;
  u32 _i_0 = r1;
  u32 _j_0 = r2;
  Term _src_0 = r3;
  Term _dst_0 = r4;
  for (;;) {
    Term _at_0 = blk_loc(e.mem, _src_0);
    Term _at_1 = blk_at(_src_0, _i_0, 0);
    u32 _c_0 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
    Term _o_0[2];
    if (spin_pf_fasta_copy_go(e, _o_0, ((u64)(_n_0)), _i_0, _j_0, _dst_0, _src_0, _c_0) == 0) {
      return 0;
    }
    o[0] = _o_0[0];
    o[1] = _o_0[1];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_split_c(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, Term r5, Term r6, Term r7, Term r8) {
  u32 _q_0 = r0;
  u32 _end_0 = r1;
  u32 _s_0 = r2;
  u32 _sh_0 = r3;
  u32 _len_0 = r4;
  Term _cur_0 = r5;
  Term _acc_0 = r6;
  Term _r_0 = r7;
  Term _r_1 = r8;
  for (;;) {
    Term _o_0[1];
    if (spin_pf_core_sel(e, _o_0, U32_BIN(_s_0, ==, 4294967295ull), _q_0, _s_0) == 0) {
      return 0;
    }
    u64 _nd_0 = heap_alloc(e, 2);
    e.mem[_nd_0 + 0] = (u32)_o_0[0];
    e.mem[_nd_0 + 1] = ((u32)(_sh_0) == 0 ? 0 : (u64)U32_QUO((u32)(_len_0), (u32)(_sh_0)));
    e.mem[_nd_0 + 2] = _r_1;
    e.mem[_nd_0 + 3] = _acc_0;
    o[0] = U32_BIN(_q_0, +, 1ull);
    o[1] = _end_0;
    o[2] = _r_0;
    o[3] = _cur_0;
    o[4] = term_ctr(CID_pf_core_BCon, _nd_0);
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_ext_word(Env e, THR Term* o, Term r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, u32 r9, u32 r10, u32 r11, u32 r12, u32 r13, u32 r14, u32 r15, u32 r16, u32 r17, u32 r18, u32 r19, u32 r20, u32 r21, u32 r22, u32 r23, u32 r24, u32 r25, Term r26, Term r27, u32 r28) {
  Term _n_0 = r0;
  u32 _mode_0 = r1;
  u32 _w_0 = r2;
  u32 _v_0 = r3;
  u32 _fhi_0 = r4;
  u32 _flo_0 = r5;
  u32 _rhi_0 = r6;
  u32 _rlo_0 = r7;
  u32 _hm_0 = r8;
  u32 _lm_0 = r9;
  u32 _rhu_0 = r10;
  u32 _rlu_0 = r11;
  u32 _k1_0 = r12;
  u32 _c_0 = r13;
  u32 _c_1 = r14;
  u32 _c_2 = r15;
  u32 _c_3 = r16;
  u32 _c_4 = r17;
  u32 _c_5 = r18;
  u32 _c_6 = r19;
  u32 _c_7 = r20;
  u32 _c_8 = r21;
  u32 _c_9 = r22;
  u32 _c_10 = r23;
  u32 _c_11 = r24;
  u32 _c_12 = r25;
  Term _x_0 = r26;
  Term _x_1 = r27;
  u32 _x_2 = r28;
  WL_SPIN
    if (_n_0 == 0) {
      o[0] = _fhi_0;
      o[1] = _flo_0;
      o[2] = _rhi_0;
      o[3] = _rlo_0;
      o[4] = _v_0;
      o[5] = _x_0;
      o[6] = _x_1;
      o[7] = _x_2;
    } else {
      Term _p_0 = (_n_0 - 1);
      u32 _b_0 = U32_BIN(_w_0, &, 3ull);
      u32 _nb_0 = U32_BIN(3ull, -, _b_0);
      Term _a_0 = (2ull >= 32 ? 0 : U32_BIN(_fhi_0, <<, 2ull));
      Term _a_1 = (30ull >= 32 ? 0 : U32_BIN(_flo_0, >>, 30ull));
      Term _a_2 = U32_BIN(_a_0, |, _a_1);
      u32 _nfhi_0 = U32_BIN(_a_2, &, _hm_0);
      Term _a_3 = (2ull >= 32 ? 0 : U32_BIN(_flo_0, <<, 2ull));
      Term _a_4 = U32_BIN(_a_3, |, _b_0);
      u32 _nflo_0 = U32_BIN(_a_4, &, _lm_0);
      Term _a_5 = (2ull >= 32 ? 0 : U32_BIN(_rlo_0, >>, 2ull));
      Term _a_6 = (30ull >= 32 ? 0 : U32_BIN(_rhi_0, <<, 30ull));
      Term _a_7 = U32_BIN(_a_5, |, _a_6);
      Term _a_8 = U32_BIN(_nb_0, *, _rlu_0);
      u32 _nrlo_0 = U32_BIN(_a_7, |, _a_8);
      Term _a_9 = (2ull >= 32 ? 0 : U32_BIN(_rhi_0, >>, 2ull));
      Term _a_10 = U32_BIN(_nb_0, *, _rhu_0);
      u32 _nrhi_0 = U32_BIN(_a_9, |, _a_10);
      Term _o_0[1];
      if (spin_Bool_and(e, _o_0, U32_BIN(_nfhi_0, ==, _nrhi_0), U32_BIN(_nflo_0, <, _nrlo_0)) == 0) {
        return 0;
      }
      Term _a_11 = U32_BIN(_nfhi_0, <, _nrhi_0);
      u32 _fwd_0 = ((_a_11) | ((u32)_o_0[0]));
      Term _o_1[1];
      if (spin_pf_core_sel(e, _o_1, _fwd_0, _nfhi_0, _nrhi_0) == 0) {
        return 0;
      }
      Term _o_2[1];
      if (spin_pf_core_sel(e, _o_2, _fwd_0, _nflo_0, _nrlo_0) == 0) {
        return 0;
      }
      Term _o_3[3];
      if (spin_pf_core_act_if(e, _o_3, U32_BIN(_v_0, >=, _k1_0), _mode_0, (u32)_o_1[0], (u32)_o_2[0], _c_0, _c_1, _c_2, _c_3, _c_4, _c_5, _c_6, _c_7, _c_8, _c_9, _c_10, _c_11, _c_12, _x_0, _x_1, _x_2) == 0) {
        return 0;
      }
      r0 = _p_0;
      r1 = _mode_0;
      r2 = (2ull >= 32 ? 0 : U32_BIN(_w_0, >>, 2ull));
      r3 = U32_BIN(_v_0, +, 1ull);
      r4 = _nfhi_0;
      r5 = _nflo_0;
      r6 = _nrhi_0;
      r7 = _nrlo_0;
      r8 = _hm_0;
      r9 = _lm_0;
      r10 = _rhu_0;
      r11 = _rlu_0;
      r12 = _k1_0;
      r13 = _c_0;
      r14 = _c_1;
      r15 = _c_2;
      r16 = _c_3;
      r17 = _c_4;
      r18 = _c_5;
      r19 = _c_6;
      r20 = _c_7;
      r21 = _c_8;
      r22 = _c_9;
      r23 = _c_10;
      r24 = _c_11;
      r25 = _c_12;
      r26 = _o_3[0];
      r27 = _o_3[1];
      r28 = (u32)_o_3[2];
      _n_0 = r0;
      _mode_0 = r1;
      _w_0 = r2;
      _v_0 = r3;
      _fhi_0 = r4;
      _flo_0 = r5;
      _rhi_0 = r6;
      _rlo_0 = r7;
      _hm_0 = r8;
      _lm_0 = r9;
      _rhu_0 = r10;
      _rlu_0 = r11;
      _k1_0 = r12;
      _c_0 = r13;
      _c_1 = r14;
      _c_2 = r15;
      _c_3 = r16;
      _c_4 = r17;
      _c_5 = r18;
      _c_6 = r19;
      _c_7 = r20;
      _c_8 = r21;
      _c_9 = r22;
      _c_10 = r23;
      _c_11 = r24;
      _c_12 = r25;
      _x_0 = r26;
      _x_1 = r27;
      _x_2 = r28;
      WL_AGAIN(spin_pf_core_ext_word);
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_sel_se_put(Env e, THR Term* o, Term r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, Term r6, u32 r7) {
  Term _e_0 = r0;
  u32 _row_0 = r1;
  u32 _it_0 = r2;
  u32 _c_0 = r3;
  u32 _mn_0 = r4;
  u32 _x_0 = r5;
  Term _r_0 = r6;
  u32 _r_1 = r7;
  for (;;) {
    Term _at_0 = blk_loc(e.mem, _r_0);
    Term _at_1 = blk_at(_r_0, _row_0, 0);
    u32 _c_1 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
    blk_write(e.mem, 0, _at_0, _at_1 + 0, U32_BIN(_r_1, +, 1ull));
    Term _o_0[1];
    if (spin_pf_core_rec_put(e, _o_0, _e_0, _r_1, _it_0, _c_0, _mn_0, _x_0) == 0) {
      return 0;
    }
    o[0] = _r_0;
    o[1] = _o_0[0];
  break;
  }
  return 1;
}

INLINE Term spin_pf_sel_ra_1(Env e, THR Term* o, Term r0, Term r1, Term r2, Term r3, u32 r4, u32 r5, Term r6, u32 r7) {
  Term _e_0 = r0;
  Term _t_0 = r1;
  Term _st_0 = r2;
  Term _rows_0 = r3;
  u32 _r_0 = r4;
  u32 _nmax_0 = r5;
  Term _q_0 = r6;
  u32 _q_1 = r7;
  for (;;) {
    Term _at_0 = blk_loc(e.mem, _st_0);
    Term _at_1 = blk_at(_st_0, _r_0, 0);
    u32 _c_0 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
    Term _o_0[6];
    if (spin_pf_sel_ra_swap(e, _o_0, _e_0, _t_0, _q_0, _rows_0, _r_0, _nmax_0, _q_1, _st_0, _c_0) == 0) {
      return 0;
    }
    o[0] = _o_0[0];
    o[1] = _o_0[1];
    o[2] = _o_0[2];
    o[3] = _o_0[3];
    o[4] = _o_0[4];
    o[5] = (u32)_o_0[5];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_hx_rd(Env e, THR Term* o, Term r0, u32 r1, u32 r2, Term r3, u32 r4) {
  Term _e_0 = r0;
  u32 _i_0 = r1;
  u32 _w_0 = r2;
  Term _r_0 = r3;
  u32 _r_1 = r4;
  for (;;) {
    Term _o_0[4];
    if (spin_pf_core_hx_k(e, _o_0, U32_BIN(_r_1, !=, 0ull), _e_0, _i_0, _w_0, _r_1, _r_0) == 0) {
      return 0;
    }
    o[0] = _o_0[0];
    o[1] = _o_0[1];
    o[2] = (u32)_o_0[2];
    o[3] = (u32)_o_0[3];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_rc_step(Env e, THR Term* o, u32 r0, Term r1, Term r2, u32 r3) {
  u32 _sh_0 = r0;
  Term _st_0 = r1;
  Term _st_1 = r2;
  u32 _st_2 = r3;
  for (;;) {
    Term _at_0 = blk_loc(e.mem, _st_0);
    Term _at_1 = blk_at(_st_0, (1ull >= 32 ? 0 : U32_BIN(_st_2, <<, 1ull)), 0);
    u32 _c_0 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
    Term _o_0[3];
    if (spin_pf_core_rc_r(e, _o_0, _st_1, _st_2, _sh_0, _st_0, _c_0) == 0) {
      return 0;
    }
    o[0] = _o_0[0];
    o[1] = _o_0[1];
    o[2] = (u32)_o_0[2];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_rs2_go(Env e, THR Term* o, Term r0, u32 r1, Term r2, Term r3, Term r4, u32 r5) {
  Term _n_0 = r0;
  u32 _sh_0 = r1;
  Term _st_0 = r2;
  Term _st_1 = r3;
  Term _st_2 = r4;
  u32 _st_3 = r5;
  WL_SPIN
    if (_n_0 == 0) {
      o[0] = _st_0;
      o[1] = _st_1;
      o[2] = _st_2;
      o[3] = _st_3;
    } else {
      Term _p_0 = (_n_0 - 1);
      Term _o_0[4];
      if (spin_pf_core_rs_step(e, _o_0, _sh_0, _st_0, _st_1, _st_2, _st_3) == 0) {
        return 0;
      }
      r0 = _p_0;
      r1 = _sh_0;
      r2 = _o_0[0];
      r3 = _o_0[1];
      r4 = _o_0[2];
      r5 = (u32)_o_0[3];
      _n_0 = r0;
      _sh_0 = r1;
      _st_0 = r2;
      _st_1 = r3;
      _st_2 = r4;
      _st_3 = r5;
      WL_AGAIN(spin_pf_core_rs2_go);
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_rs_fin(Env e, THR Term* o, Term r0, Term r1, Term r2, u32 r3) {
  Term _st_0 = r0;
  Term _st_1 = r1;
  Term _st_2 = r2;
  u32 _st_3 = r3;
  for (;;) {
    term_sink(e, _st_2);
    o[0] = _st_1;
    o[1] = _st_0;
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_fo_r(Env e, THR Term* o, Term r0, Term r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, u32 r9, u32 r10, u32 r11, Term r12, u32 r13) {
  Term _e_0 = r0;
  Term _rows_0 = r1;
  u32 _b_0 = r2;
  u32 _j_0 = r3;
  u32 _r0_0 = r4;
  u32 _n_0 = r5;
  u32 _p_0 = r6;
  u32 _p_1 = r7;
  u32 _p_2 = r8;
  u32 _p_3 = r9;
  u32 _p_4 = r10;
  u32 _p_5 = r11;
  Term _r_0 = r12;
  u32 _r_1 = r13;
  for (;;) {
    Term _a_0 = U32_BIN(_b_0, -, _r0_0);
    Term _o_0[5];
    if (spin_pf_core_fr_go(e, _o_0, ((u64)(_j_0)), U32_BIN(_a_0, *, _n_0), _r_1, _p_0, _p_1, _p_2, _p_3, _p_4, _p_5, U32_BIN(_j_0, >, 0ull), _e_0, _r_0, term_pak(CID_Nil, 0), _j_0) == 0) {
      return 0;
    }
    Term _o_1[5];
    if (spin_pf_core_fo_fin(e, _o_1, _rows_0, _b_0, (u32)_o_0[0], _o_0[1], _o_0[2], _o_0[3], (u32)_o_0[4]) == 0) {
      return 0;
    }
    o[0] = _o_1[0];
    o[1] = _o_1[1];
    o[2] = _o_1[2];
    o[3] = (u32)_o_1[3];
    o[4] = (u32)_o_1[4];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_ge_go(Env e, THR Term* o, Term r0, Term r1, Term r2, u32 r3, u32 r4, u32 r5) {
  Term _n_0 = r0;
  Term _st_0 = r1;
  Term _st_1 = r2;
  u32 _st_2 = r3;
  u32 _st_3 = r4;
  u32 _st_4 = r5;
  WL_SPIN
    if (_n_0 == 0) {
      o[0] = _st_0;
      o[1] = _st_1;
      o[2] = _st_2;
      o[3] = _st_3;
      o[4] = _st_4;
    } else {
      Term _p_0 = (_n_0 - 1);
      Term _o_0[5];
      if (spin_pf_core_ge_step(e, _o_0, _st_0, _st_1, _st_2, _st_3, _st_4) == 0) {
        return 0;
      }
      r0 = _p_0;
      r1 = _o_0[0];
      r2 = _o_0[1];
      r3 = (u32)_o_0[2];
      r4 = (u32)_o_0[3];
      r5 = (u32)_o_0[4];
      _n_0 = r0;
      _st_0 = r1;
      _st_1 = r2;
      _st_2 = r3;
      _st_3 = r4;
      _st_4 = r5;
      WL_AGAIN(spin_pf_core_ge_go);
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_ge_fin(Env e, THR Term* o, Term r0, Term r1, u32 r2, u32 r3, u32 r4) {
  Term _st_0 = r0;
  Term _st_1 = r1;
  u32 _st_2 = r2;
  u32 _st_3 = r3;
  u32 _st_4 = r4;
  for (;;) {
    term_sink(e, _st_0);
    o[0] = _st_1;
    o[1] = _st_3;
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_cc_step(Env e, THR Term* o, u32 r0, u32 r1, Term r2, Term r3, u32 r4) {
  u32 _lb_0 = r0;
  u32 _ls_0 = r1;
  Term _st_0 = r2;
  Term _st_1 = r3;
  u32 _st_2 = r4;
  for (;;) {
    Term _a_0 = (2ull >= 32 ? 0 : U32_BIN(_st_2, <<, 2ull));
    Term _at_0 = blk_loc(e.mem, _st_0);
    Term _at_1 = blk_at(_st_0, U32_BIN(_a_0, +, 3ull), 0);
    u32 _c_0 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
    Term _o_0[3];
    if (spin_pf_core_cc_r(e, _o_0, _st_2, _lb_0, _ls_0, _st_1, _st_0, _c_0) == 0) {
      return 0;
    }
    o[0] = _o_0[0];
    o[1] = _o_0[1];
    o[2] = (u32)_o_0[2];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_sc_go(Env e, THR Term* o, Term r0, u32 r1, u32 r2, Term r3, Term r4, Term r5, u32 r6) {
  Term _n_0 = r0;
  u32 _lb_0 = r1;
  u32 _ls_0 = r2;
  Term _st_0 = r3;
  Term _st_1 = r4;
  Term _st_2 = r5;
  u32 _st_3 = r6;
  WL_SPIN
    if (_n_0 == 0) {
      o[0] = _st_0;
      o[1] = _st_1;
      o[2] = _st_2;
      o[3] = _st_3;
    } else {
      Term _p_0 = (_n_0 - 1);
      Term _o_0[4];
      if (spin_pf_core_sc_step(e, _o_0, _lb_0, _ls_0, _st_0, _st_1, _st_2, _st_3) == 0) {
        return 0;
      }
      r0 = _p_0;
      r1 = _lb_0;
      r2 = _ls_0;
      r3 = _o_0[0];
      r4 = _o_0[1];
      r5 = _o_0[2];
      r6 = (u32)_o_0[3];
      _n_0 = r0;
      _lb_0 = r1;
      _ls_0 = r2;
      _st_0 = r3;
      _st_1 = r4;
      _st_2 = r5;
      _st_3 = r6;
      WL_AGAIN(spin_pf_core_sc_go);
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_gt_scattered(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, Term r9, Term r10, Term r11, u32 r12) {
  u32 _m_0 = r0;
  u32 _n_0 = r1;
  u32 _nr_0 = r2;
  u32 _rb_0 = r3;
  u32 _rb_1 = r4;
  u32 _rb_2 = r5;
  u32 _rb_3 = r6;
  u32 _rb_4 = r7;
  u32 _nsb_0 = r8;
  Term _st_0 = r9;
  Term _st_1 = r10;
  Term _st_2 = r11;
  u32 _st_3 = r12;
  for (;;) {
    term_sink(e, _st_0);
    Term _o_0[4];
    if (spin_pf_core_sb_go(e, _o_0, ((u64)(_nsb_0)), _st_1, _st_2, 0ull, 0ull) == 0) {
      return 0;
    }
    Term _o_1[1];
    if (spin_pf_core_sb_fin(e, _o_1, _o_0[0], _o_0[1], (u32)_o_0[2], (u32)_o_0[3]) == 0) {
      return 0;
    }
    Term _o_2[2];
    if (spin_pf_core_gt_sorted(e, _o_2, _m_0, _n_0, _nr_0, _rb_0, _rb_1, _rb_2, _rb_3, _rb_4, _o_1[0]) == 0) {
      return 0;
    }
    o[0] = _o_2[0];
    o[1] = _o_2[1];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_ap_step(Env e, THR Term* o, Term r0, u32 r1, u32 r2, Term r3, u32 r4) {
  Term _st_0 = r0;
  u32 _st_1 = r1;
  u32 _st_2 = r2;
  Term _st_3 = r3;
  u32 _st_4 = r4;
  for (;;) {
    Term _at_0 = blk_loc(e.mem, _st_0);
    Term _at_1 = blk_at(_st_0, _st_4, 0);
    u32 _c_0 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
    Term _o_0[5];
    if (spin_pf_core_ap_r(e, _o_0, _st_1, _st_2, _st_3, _st_4, _st_0, _c_0) == 0) {
      return 0;
    }
    o[0] = _o_0[0];
    o[1] = (u32)_o_0[1];
    o[2] = (u32)_o_0[2];
    o[3] = _o_0[3];
    o[4] = (u32)_o_0[4];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_ad_r(Env e, THR Term* o, Term r0, u32 r1, Term r2, u32 r3) {
  Term _dst_0 = r0;
  u32 _i_0 = r1;
  Term _r_0 = r2;
  u32 _r_1 = r3;
  for (;;) {
    Term _o_0[1];
    if (spin_pf_core_bump(e, _o_0, _i_0, _r_1, _dst_0) == 0) {
      return 0;
    }
    o[0] = _r_0;
    o[1] = _o_0[0];
    o[2] = U32_BIN(_i_0, +, 1ull);
  break;
  }
  return 1;
}

INLINE Term spin_String_reverse_go(Env e, THR Term* o, Term r0, Term r1) {
  Term _s_0 = r0;
  Term _acc_0 = r1;
  WL_SPIN
    if (term_aux(_s_0) == CID_SNil) {
      o[0] = _acc_0;
    } else {
      Term _fb_0[2];
      u64 _sp_0 = ctr_take(e, _s_0, 2, _fb_0);
      u32 _f_0 = _fb_0[0];
      Term _f_1 = _fb_0[1];
      u64 _nd_0 = _sp_0 >= HEAP_OFF ? _sp_0 : heap_alloc(e, 1);
      e.mem[_nd_0 + 0] = rfc_seal(e, _f_0);
      e.mem[_nd_0 + 1] = rfc_seal(e, _acc_0);
      r0 = _f_1;
      r1 = term_ctr(CID_SCon, _nd_0);
      _s_0 = r0;
      _acc_0 = r1;
      WL_AGAIN(spin_String_reverse_go);
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_fasta_drop_cr_if(Env e, THR Term* o, u32 r0, u32 r1, Term r2) {
  u32 _cr_0 = r0;
  u32 _h_0 = r1;
  Term _t_0 = r2;
  for (;;) {
    if (_cr_0 == 1) {
      o[0] = _t_0;
    } else {
      u64 _nd_0 = heap_alloc(e, 1);
      e.mem[_nd_0 + 0] = rfc_seal(e, _h_0);
      e.mem[_nd_0 + 1] = rfc_seal(e, _t_0);
      o[0] = term_ctr(CID_Con, _nd_0);
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_fasta_seg_reverse(Env e, THR Term* o, Term r0, Term r1) {
  Term _s_0 = r0;
  Term _acc_0 = r1;
  WL_SPIN
    if (term_aux(_s_0) == CID_pf_fasta_SegNil) {
      o[0] = _acc_0;
    } else {
      u64 _sp_0 = term_loc(_s_0);
      u32 _f_0 = e.mem[_sp_0 + 0];
      u32 _f_1 = e.mem[_sp_0 + 1];
      Term _f_2 = e.mem[_sp_0 + 2];
      u64 _nd_0 = _sp_0;
      e.mem[_nd_0 + 0] = _f_0;
      e.mem[_nd_0 + 1] = _f_1;
      e.mem[_nd_0 + 2] = _acc_0;
      r0 = _f_2;
      r1 = term_ctr(CID_pf_fasta_SegCon, _nd_0);
      _s_0 = r0;
      _acc_0 = r1;
      WL_AGAIN(spin_pf_fasta_seg_reverse);
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_fasta_bytes_reverse(Env e, THR Term* o, Term r0, Term r1) {
  Term _s_0 = r0;
  Term _acc_0 = r1;
  WL_SPIN
    if (term_aux(_s_0) == CID_Nil) {
      o[0] = _acc_0;
    } else {
      Term _fb_0[2];
      u64 _sp_0 = ctr_take(e, _s_0, 2, _fb_0);
      Term _f_0 = _fb_0[0];
      Term _f_1 = _fb_0[1];
      u64 _nd_0 = _sp_0 >= HEAP_OFF ? _sp_0 : heap_alloc(e, 1);
      e.mem[_nd_0 + 0] = rfc_seal(e, _f_0);
      e.mem[_nd_0 + 1] = rfc_seal(e, _acc_0);
      r0 = _f_1;
      r1 = term_ctr(CID_Con, _nd_0);
      _s_0 = r0;
      _acc_0 = r1;
      WL_AGAIN(spin_pf_fasta_bytes_reverse);
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_split_r(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, Term r4, Term r5, Term r6, u32 r7) {
  u32 _q_0 = r0;
  u32 _prev_0 = r1;
  u32 _s_0 = r2;
  u32 _sh_0 = r3;
  Term _out_0 = r4;
  Term _acc_0 = r5;
  Term _r_0 = r6;
  u32 _r_1 = r7;
  for (;;) {
    u32 _len_0 = U32_BIN(_r_1, -, _prev_0);
    Term _o_0[1];
    if (spin_pf_core_arr_new(e, _o_0, _len_0) == 0) {
      return 0;
    }
    Term _o_1[2];
    if (spin_pf_fasta_copy(e, _o_1, _len_0, _prev_0, 0ull, _out_0, _o_0[0]) == 0) {
      return 0;
    }
    Term _o_2[5];
    if (spin_pf_core_split_c(e, _o_2, _q_0, _r_1, _s_0, _sh_0, _len_0, _r_0, _acc_0, _o_1[0], _o_1[1]) == 0) {
      return 0;
    }
    o[0] = (u32)_o_2[0];
    o[1] = (u32)_o_2[1];
    o[2] = _o_2[2];
    o[3] = _o_2[3];
    o[4] = _o_2[4];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_ext_seg(Env e, THR Term* o, Term r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, u32 r9, u32 r10, u32 r11, u32 r12, u32 r13, u32 r14, u32 r15, u32 r16, u32 r17, u32 r18, u32 r19, u32 r20, u32 r21, u32 r22, u32 r23, u32 r24, u32 r25, u32 r26, Term r27, Term r28, u32 r29, Term r30, u32 r31) {
  Term _nw_0 = r0;
  u32 _wi_0 = r1;
  u32 _rem_0 = r2;
  u32 _mode_0 = r3;
  u32 _hm_0 = r4;
  u32 _lm_0 = r5;
  u32 _rhu_0 = r6;
  u32 _rlu_0 = r7;
  u32 _k1_0 = r8;
  u32 _c_0 = r9;
  u32 _c_1 = r10;
  u32 _c_2 = r11;
  u32 _c_3 = r12;
  u32 _c_4 = r13;
  u32 _c_5 = r14;
  u32 _c_6 = r15;
  u32 _c_7 = r16;
  u32 _c_8 = r17;
  u32 _c_9 = r18;
  u32 _c_10 = r19;
  u32 _c_11 = r20;
  u32 _c_12 = r21;
  u32 _rs_0 = r22;
  u32 _rs_1 = r23;
  u32 _rs_2 = r24;
  u32 _rs_3 = r25;
  u32 _rs_4 = r26;
  Term _rs_5 = r27;
  Term _rs_6 = r28;
  u32 _rs_7 = r29;
  Term _r_0 = r30;
  u32 _r_1 = r31;
  WL_SPIN
    if (_nw_0 == 0) {
      o[0] = _r_0;
      o[1] = _rs_5;
      o[2] = _rs_6;
      o[3] = _rs_7;
    } else {
      Term _p_0 = (_nw_0 - 1);
      u32 _j_0 = U32_BIN(_wi_0, +, 1ull);
      Term _o_0[1];
      if (spin_U32_min(e, _o_0, _rem_0, 16ull) == 0) {
        return 0;
      }
      Term _o_1[8];
      if (spin_pf_core_ext_word(e, _o_1, ((u64)((u32)_o_0[0])), _mode_0, _r_1, _rs_4, _rs_0, _rs_1, _rs_2, _rs_3, _hm_0, _lm_0, _rhu_0, _rlu_0, _k1_0, _c_0, _c_1, _c_2, _c_3, _c_4, _c_5, _c_6, _c_7, _c_8, _c_9, _c_10, _c_11, _c_12, _rs_5, _rs_6, _rs_7) == 0) {
        return 0;
      }
      Term _at_0 = blk_loc(e.mem, _r_0);
      Term _at_1 = blk_at(_r_0, _j_0, 0);
      u32 _c_13 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
      r0 = _p_0;
      r1 = _j_0;
      r2 = U32_BIN(_rem_0, -, 16ull);
      r3 = _mode_0;
      r4 = _hm_0;
      r5 = _lm_0;
      r6 = _rhu_0;
      r7 = _rlu_0;
      r8 = _k1_0;
      r9 = _c_0;
      r10 = _c_1;
      r11 = _c_2;
      r12 = _c_3;
      r13 = _c_4;
      r14 = _c_5;
      r15 = _c_6;
      r16 = _c_7;
      r17 = _c_8;
      r18 = _c_9;
      r19 = _c_10;
      r20 = _c_11;
      r21 = _c_12;
      r22 = (u32)_o_1[0];
      r23 = (u32)_o_1[1];
      r24 = (u32)_o_1[2];
      r25 = (u32)_o_1[3];
      r26 = (u32)_o_1[4];
      r27 = _o_1[5];
      r28 = _o_1[6];
      r29 = (u32)_o_1[7];
      r30 = _r_0;
      r31 = _c_13;
      _nw_0 = r0;
      _wi_0 = r1;
      _rem_0 = r2;
      _mode_0 = r3;
      _hm_0 = r4;
      _lm_0 = r5;
      _rhu_0 = r6;
      _rlu_0 = r7;
      _k1_0 = r8;
      _c_0 = r9;
      _c_1 = r10;
      _c_2 = r11;
      _c_3 = r12;
      _c_4 = r13;
      _c_5 = r14;
      _c_6 = r15;
      _c_7 = r16;
      _c_8 = r17;
      _c_9 = r18;
      _c_10 = r19;
      _c_11 = r20;
      _c_12 = r21;
      _rs_0 = r22;
      _rs_1 = r23;
      _rs_2 = r24;
      _rs_3 = r25;
      _rs_4 = r26;
      _rs_5 = r27;
      _rs_6 = r28;
      _rs_7 = r29;
      _r_0 = r30;
      _r_1 = r31;
      WL_AGAIN(spin_pf_core_ext_seg);
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_sel_se_add(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, Term r5, Term r6) {
  u32 _row_0 = r0;
  u32 _it_0 = r1;
  u32 _c_0 = r2;
  u32 _mn_0 = r3;
  u32 _x_0 = r4;
  Term _st_0 = r5;
  Term _st_1 = r6;
  for (;;) {
    Term _at_0 = blk_loc(e.mem, _st_0);
    Term _at_1 = blk_at(_st_0, _row_0, 0);
    u32 _c_1 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
    Term _o_0[2];
    if (spin_pf_sel_se_put(e, _o_0, _st_1, _row_0, _it_0, _c_0, _mn_0, _x_0, _st_0, _c_1) == 0) {
      return 0;
    }
    o[0] = _o_0[0];
    o[1] = _o_0[1];
  break;
  }
  return 1;
}

INLINE Term spin_pf_sel_ra_step(Env e, THR Term* o, u32 r0, Term r1, Term r2, Term r3, Term r4, Term r5, u32 r6) {
  u32 _nmax_0 = r0;
  Term _s_0 = r1;
  Term _s_1 = r2;
  Term _s_2 = r3;
  Term _s_3 = r4;
  Term _s_4 = r5;
  u32 _s_5 = r6;
  for (;;) {
    u32 _r_0 = U32_BIN(_s_5, -, 1ull);
    Term _at_0 = blk_loc(e.mem, _s_3);
    Term _at_1 = blk_at(_s_3, _r_0, 0);
    u32 _c_0 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
    Term _o_0[6];
    if (spin_pf_sel_ra_1(e, _o_0, _s_0, _s_1, _s_2, _s_4, _r_0, _nmax_0, _s_3, _c_0) == 0) {
      return 0;
    }
    o[0] = _o_0[0];
    o[1] = _o_0[1];
    o[2] = _o_0[2];
    o[3] = _o_0[3];
    o[4] = _o_0[4];
    o[5] = (u32)_o_0[5];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_hx_step(Env e, THR Term* o, Term r0, Term r1, u32 r2, u32 r3) {
  Term _st_0 = r0;
  Term _st_1 = r1;
  u32 _st_2 = r2;
  u32 _st_3 = r3;
  for (;;) {
    Term _at_0 = blk_loc(e.mem, _st_0);
    Term _at_1 = blk_at(_st_0, (1ull >= 32 ? 0 : U32_BIN(_st_2, <<, 1ull)), 0);
    u32 _c_0 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
    Term _o_0[4];
    if (spin_pf_core_hx_rd(e, _o_0, _st_1, _st_2, _st_3, _st_0, _c_0) == 0) {
      return 0;
    }
    o[0] = _o_0[0];
    o[1] = _o_0[1];
    o[2] = (u32)_o_0[2];
    o[3] = (u32)_o_0[3];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_rc_go(Env e, THR Term* o, Term r0, u32 r1, Term r2, Term r3, u32 r4) {
  Term _n_0 = r0;
  u32 _sh_0 = r1;
  Term _st_0 = r2;
  Term _st_1 = r3;
  u32 _st_2 = r4;
  WL_SPIN
    if (_n_0 == 0) {
      o[0] = _st_0;
      o[1] = _st_1;
      o[2] = _st_2;
    } else {
      Term _p_0 = (_n_0 - 1);
      Term _o_0[3];
      if (spin_pf_core_rc_step(e, _o_0, _sh_0, _st_0, _st_1, _st_2) == 0) {
        return 0;
      }
      r0 = _p_0;
      r1 = _sh_0;
      r2 = _o_0[0];
      r3 = _o_0[1];
      r4 = (u32)_o_0[2];
      _n_0 = r0;
      _sh_0 = r1;
      _st_0 = r2;
      _st_1 = r3;
      _st_2 = r4;
      WL_AGAIN(spin_pf_core_rc_go);
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_rx_counted(Env e, THR Term* o, u32 r0, u32 r1, Term r2, Term r3, Term r4, u32 r5) {
  u32 _m_0 = r0;
  u32 _sh_0 = r1;
  Term _f_0 = r2;
  Term _st_0 = r3;
  Term _st_1 = r4;
  u32 _st_2 = r5;
  for (;;) {
    Term _o_0[1];
    if (spin_pf_core_prefix(e, _o_0, 2049ull, _st_1) == 0) {
      return 0;
    }
    Term _o_1[4];
    if (spin_pf_core_rs2_go(e, _o_1, ((u64)(_m_0)), _sh_0, _st_0, _f_0, _o_0[0], 0ull) == 0) {
      return 0;
    }
    Term _o_2[2];
    if (spin_pf_core_rs_fin(e, _o_2, _o_1[0], _o_1[1], _o_1[2], (u32)_o_1[3]) == 0) {
      return 0;
    }
    o[0] = _o_2[0];
    o[1] = _o_2[1];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_fo_step(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, Term r8, Term r9, Term r10, u32 r11, u32 r12) {
  u32 _r0_0 = r0;
  u32 _n_0 = r1;
  u32 _p_0 = r2;
  u32 _p_1 = r3;
  u32 _p_2 = r4;
  u32 _p_3 = r5;
  u32 _p_4 = r6;
  u32 _p_5 = r7;
  Term _st_0 = r8;
  Term _st_1 = r9;
  Term _st_2 = r10;
  u32 _st_3 = r11;
  u32 _st_4 = r12;
  for (;;) {
    u32 _b_0 = U32_BIN(_st_3, -, 1ull);
    Term _at_0 = blk_loc(e.mem, _st_1);
    Term _at_1 = blk_at(_st_1, _b_0, 0);
    u32 _c_0 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
    Term _o_0[5];
    if (spin_pf_core_fo_r(e, _o_0, _st_0, _st_2, _b_0, _st_4, _r0_0, _n_0, _p_0, _p_1, _p_2, _p_3, _p_4, _p_5, _st_1, _c_0) == 0) {
      return 0;
    }
    o[0] = _o_0[0];
    o[1] = _o_0[1];
    o[2] = _o_0[2];
    o[3] = (u32)_o_0[3];
    o[4] = (u32)_o_0[4];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_gather_blk(Env e, THR Term* o, u32 r0, u32 r1, Term r2, Term r3, u32 r4) {
  u32 _h_0 = r0;
  u32 _h_1 = r1;
  Term _h_2 = r2;
  Term _ww_0 = r3;
  u32 _ww_1 = r4;
  for (;;) {
    Term _o_0[5];
    if (spin_pf_core_ge_go(e, _o_0, ((u64)(_h_1)), _h_2, _ww_0, 0ull, _ww_1, _h_0) == 0) {
      return 0;
    }
    Term _o_1[2];
    if (spin_pf_core_ge_fin(e, _o_1, _o_0[0], _o_0[1], (u32)_o_0[2], (u32)_o_0[3], (u32)_o_0[4]) == 0) {
      return 0;
    }
    o[0] = _o_1[0];
    o[1] = (u32)_o_1[1];
  break;
  }
  return 1;
}

INLINE Term spin_U32_max(Env e, THR Term* o, u32 r0, u32 r1) {
  u32 _a_0 = r0;
  u32 _b_0 = r1;
  for (;;) {
    Term _o_0[1];
    if (spin_Bool_pick(e, _o_0, U32_BIN(_a_0, <, _b_0), _b_0, _a_0) == 0) {
      return 0;
    }
    o[0] = _o_0[0];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_cc_go(Env e, THR Term* o, Term r0, u32 r1, u32 r2, Term r3, Term r4, u32 r5) {
  Term _n_0 = r0;
  u32 _lb_0 = r1;
  u32 _ls_0 = r2;
  Term _st_0 = r3;
  Term _st_1 = r4;
  u32 _st_2 = r5;
  WL_SPIN
    if (_n_0 == 0) {
      o[0] = _st_0;
      o[1] = _st_1;
      o[2] = _st_2;
    } else {
      Term _p_0 = (_n_0 - 1);
      Term _o_0[3];
      if (spin_pf_core_cc_step(e, _o_0, _lb_0, _ls_0, _st_0, _st_1, _st_2) == 0) {
        return 0;
      }
      r0 = _p_0;
      r1 = _lb_0;
      r2 = _ls_0;
      r3 = _o_0[0];
      r4 = _o_0[1];
      r5 = (u32)_o_0[2];
      _n_0 = r0;
      _lb_0 = r1;
      _ls_0 = r2;
      _st_0 = r3;
      _st_1 = r4;
      _st_2 = r5;
      WL_AGAIN(spin_pf_core_cc_go);
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_gt_counted(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, u32 r9, Term r10, Term r11, u32 r12) {
  u32 _m_0 = r0;
  u32 _n_0 = r1;
  u32 _nr_0 = r2;
  u32 _rb_0 = r3;
  u32 _rb_1 = r4;
  u32 _rb_2 = r5;
  u32 _rb_3 = r6;
  u32 _rb_4 = r7;
  u32 _lb_0 = r8;
  u32 _ls_0 = r9;
  Term _st_0 = r10;
  Term _st_1 = r11;
  u32 _st_2 = r12;
  for (;;) {
    Term _o_0[1];
    if (spin_pf_core_shl(e, _o_0, 1ull, _ls_0) == 0) {
      return 0;
    }
    Term _o_1[1];
    if (spin_pf_core_arr_new(e, _o_1, (2ull >= 32 ? 0 : U32_BIN(_m_0, <<, 2ull))) == 0) {
      return 0;
    }
    Term _o_2[1];
    if (spin_pf_core_prefix(e, _o_2, U32_BIN((u32)_o_0[0], +, 1ull), _st_1) == 0) {
      return 0;
    }
    Term _o_3[4];
    if (spin_pf_core_sc_go(e, _o_3, ((u64)(_m_0)), _lb_0, _ls_0, _st_0, _o_1[0], _o_2[0], 0ull) == 0) {
      return 0;
    }
    Term _o_4[2];
    if (spin_pf_core_gt_scattered(e, _o_4, _m_0, _n_0, _nr_0, _rb_0, _rb_1, _rb_2, _rb_3, _rb_4, (u32)_o_0[0], _o_3[0], _o_3[1], _o_3[2], (u32)_o_3[3]) == 0) {
      return 0;
    }
    o[0] = _o_4[0];
    o[1] = _o_4[1];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_ap_go(Env e, THR Term* o, Term r0, Term r1, u32 r2, u32 r3, Term r4, u32 r5) {
  Term _n_0 = r0;
  Term _st_0 = r1;
  u32 _st_1 = r2;
  u32 _st_2 = r3;
  Term _st_3 = r4;
  u32 _st_4 = r5;
  WL_SPIN
    if (_n_0 == 0) {
      o[0] = _st_0;
      o[1] = _st_1;
      o[2] = _st_2;
      o[3] = _st_3;
      o[4] = _st_4;
    } else {
      Term _p_0 = (_n_0 - 1);
      Term _o_0[5];
      if (spin_pf_core_ap_step(e, _o_0, _st_0, _st_1, _st_2, _st_3, _st_4) == 0) {
        return 0;
      }
      r0 = _p_0;
      r1 = _o_0[0];
      r2 = (u32)_o_0[1];
      r3 = (u32)_o_0[2];
      r4 = _o_0[3];
      r5 = (u32)_o_0[4];
      _n_0 = r0;
      _st_0 = r1;
      _st_1 = r2;
      _st_2 = r3;
      _st_3 = r4;
      _st_4 = r5;
      WL_AGAIN(spin_pf_core_ap_go);
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_ap_fin(Env e, THR Term* o, Term r0, u32 r1, u32 r2, Term r3, u32 r4) {
  Term _st_0 = r0;
  u32 _st_1 = r1;
  u32 _st_2 = r2;
  Term _st_3 = r3;
  u32 _st_4 = r4;
  for (;;) {
    term_sink(e, _st_0);
    o[0] = _st_1;
    o[1] = _st_2;
    o[2] = _st_3;
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_ad_step(Env e, THR Term* o, Term r0, Term r1, u32 r2) {
  Term _st_0 = r0;
  Term _st_1 = r1;
  u32 _st_2 = r2;
  for (;;) {
    Term _at_0 = blk_loc(e.mem, _st_0);
    Term _at_1 = blk_at(_st_0, _st_2, 0);
    u32 _c_0 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
    Term _o_0[3];
    if (spin_pf_core_ad_r(e, _o_0, _st_1, _st_2, _st_0, _c_0) == 0) {
      return 0;
    }
    o[0] = _o_0[0];
    o[1] = _o_0[1];
    o[2] = (u32)_o_0[2];
  break;
  }
  return 1;
}

INLINE Term spin_String_reverse(Env e, THR Term* o, Term r0) {
  Term _s_0 = r0;
  for (;;) {
    Term _o_0[1];
    if (spin_String_reverse_go(e, _o_0, _s_0, term_pak(CID_SNil, 0)) == 0) {
      return 0;
    }
    o[0] = _o_0[0];
  break;
  }
  return 1;
}

INLINE Term spin_pf_fasta_drop_cr(Env e, THR Term* o, Term r0) {
  Term _name_0 = r0;
  for (;;) {
    if (term_aux(_name_0) == CID_Nil) {
      o[0] = term_pak(CID_Nil, 0);
    } else {
      Term _fb_0[2];
      u64 _sp_0 = ctr_take(e, _name_0, 2, _fb_0);
      Term _f_0 = _fb_0[0];
      Term _f_1 = _fb_0[1];
      Term _o_0[1];
      if (spin_pf_fasta_drop_cr_if(e, _o_0, U32_BIN(_f_0, ==, 13ull), _f_0, _f_1) == 0) {
        return 0;
      }
      o[0] = _o_0[0];
      spare_free(e, 1, _sp_0);
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_fasta_push_full(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, Term r3, Term r4, u32 r5, u32 r6, Term r7, u32 r8, u32 r9, Term r10, Term r11, u32 r12) {
  u32 _full_0 = r0;
  u32 _c2_0 = r1;
  u32 _mode_0 = r2;
  Term _name_0 = r3;
  Term _buf_0 = r4;
  u32 _wpos_0 = r5;
  u32 _sn_0 = r6;
  Term _segs_0 = r7;
  u32 _len_0 = r8;
  u32 _k_0 = r9;
  Term _raws_0 = r10;
  Term _names_0 = r11;
  u32 _count_0 = r12;
  for (;;) {
    if (_full_0 == 1) {
      Term _a_0 = (4ull >= 32 ? 0 : U32_BIN(_sn_0, >>, 4ull));
      u32 _at_0 = U32_BIN(_wpos_0, +, _a_0);
      Term _at_1 = blk_loc(e.mem, _buf_0);
      Term _at_2 = blk_at(_buf_0, _at_0, 0);
      u32 _c_0 = blk_read(e.mem, 0, _at_1, _at_2 + 0);
      blk_write(e.mem, 0, _at_1, _at_2 + 0, _c2_0);
      o[0] = _mode_0;
      o[1] = _name_0;
      o[2] = _buf_0;
      o[3] = _wpos_0;
      o[4] = U32_BIN(_sn_0, +, 1ull);
      o[5] = 0ull;
      o[6] = _segs_0;
      o[7] = U32_BIN(_len_0, +, 1ull);
      o[8] = _k_0;
      o[9] = _raws_0;
      o[10] = _names_0;
      o[11] = _count_0;
    } else {
      o[0] = _mode_0;
      o[1] = _name_0;
      o[2] = _buf_0;
      o[3] = _wpos_0;
      o[4] = U32_BIN(_sn_0, +, 1ull);
      o[5] = _c2_0;
      o[6] = _segs_0;
      o[7] = U32_BIN(_len_0, +, 1ull);
      o[8] = _k_0;
      o[9] = _raws_0;
      o[10] = _names_0;
      o[11] = _count_0;
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_fasta_shr(Env e, THR Term* o, u32 r0, u32 r1) {
  u32 _x_0 = r0;
  u32 _s_0 = r1;
  for (;;) {
    Term _a_0 = ((u64)(_s_0));
    o[0] = (_a_0 >= 32 ? 0 : U32_BIN(_x_0, >>, _a_0));
  break;
  }
  return 1;
}

INLINE Term spin_pf_fasta_sel(Env e, THR Term* o, u32 r0, u32 r1, u32 r2) {
  u32 _c_0 = r0;
  u32 _a_0 = r1;
  u32 _b_0 = r2;
  for (;;) {
    if (_c_0 == 1) {
      o[0] = _a_0;
    } else {
      o[0] = _b_0;
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_fasta_seg_keep(Env e, THR Term* o, u32 r0, u32 r1, Term r2, Term r3, u32 r4, u32 r5, Term r6, u32 r7, u32 r8, Term r9, Term r10, u32 r11) {
  u32 _keep_0 = r0;
  u32 _mode_0 = r1;
  Term _name_0 = r2;
  Term _b2_0 = r3;
  u32 _wpos_0 = r4;
  u32 _sn_0 = r5;
  Term _segs_0 = r6;
  u32 _len_0 = r7;
  u32 _k_0 = r8;
  Term _raws_0 = r9;
  Term _names_0 = r10;
  u32 _count_0 = r11;
  for (;;) {
    if (_keep_0 == 1) {
      Term _a_0 = U32_BIN(_sn_0, +, 15ull);
      u32 _nw_0 = (4ull >= 32 ? 0 : U32_BIN(_a_0, >>, 4ull));
      u64 _nd_0 = heap_alloc(e, 2);
      e.mem[_nd_0 + 0] = _wpos_0;
      e.mem[_nd_0 + 1] = _sn_0;
      e.mem[_nd_0 + 2] = _segs_0;
      o[0] = _mode_0;
      o[1] = _name_0;
      o[2] = _b2_0;
      o[3] = U32_BIN(_wpos_0, +, _nw_0);
      o[4] = 0ull;
      o[5] = 0ull;
      o[6] = term_ctr(CID_pf_fasta_SegCon, _nd_0);
      o[7] = _len_0;
      o[8] = _k_0;
      o[9] = _raws_0;
      o[10] = _names_0;
      o[11] = _count_0;
    } else {
      o[0] = _mode_0;
      o[1] = _name_0;
      o[2] = _b2_0;
      o[3] = _wpos_0;
      o[4] = 0ull;
      o[5] = 0ull;
      o[6] = _segs_0;
      o[7] = _len_0;
      o[8] = _k_0;
      o[9] = _raws_0;
      o[10] = _names_0;
      o[11] = _count_0;
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_fasta_finish_copy(Env e, THR Term* o, u32 r0, Term r1, u32 r2, Term r3, u32 r4, u32 r5, Term r6, Term r7, u32 r8, Term r9, Term r10) {
  u32 _mode_0 = r0;
  Term _name_0 = r1;
  u32 _wpos_0 = r2;
  Term _segs_0 = r3;
  u32 _len_0 = r4;
  u32 _k_0 = r5;
  Term _raws_0 = r6;
  Term _names_0 = r7;
  u32 _count_0 = r8;
  Term _r_0 = r9;
  Term _r_1 = r10;
  for (;;) {
    Term _o_0[1];
    if (spin_pf_fasta_seg_reverse(e, _o_0, _segs_0, term_pak(CID_pf_fasta_SegNil, 0)) == 0) {
      return 0;
    }
    u64 _nd_0 = heap_alloc(e, 2);
    e.mem[_nd_0 + 0] = _len_0;
    e.mem[_nd_0 + 1] = _r_1;
    e.mem[_nd_0 + 2] = _o_0[0];
    e.mem[_nd_0 + 3] = _raws_0;
    Term _o_1[1];
    if (spin_pf_fasta_bytes_reverse(e, _o_1, _name_0, term_pak(CID_Nil, 0)) == 0) {
      return 0;
    }
    u64 _nd_1 = heap_alloc(e, 1);
    e.mem[_nd_1 + 0] = rfc_seal(e, _o_1[0]);
    e.mem[_nd_1 + 1] = rfc_seal(e, _names_0);
    o[0] = _mode_0;
    o[1] = term_pak(CID_Nil, 0);
    o[2] = _r_0;
    o[3] = 0ull;
    o[4] = 0ull;
    o[5] = 0ull;
    o[6] = term_pak(CID_pf_fasta_SegNil, 0);
    o[7] = 0ull;
    o[8] = _k_0;
    o[9] = term_ctr(CID_pf_fasta_RawCon, _nd_0);
    o[10] = term_ctr(CID_Con, _nd_1);
    o[11] = U32_BIN(_count_0, +, 1ull);
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_split_step(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, Term r4, Term r5, Term r6) {
  u32 _s_0 = r0;
  u32 _sh_0 = r1;
  u32 _st_0 = r2;
  u32 _st_1 = r3;
  Term _st_2 = r4;
  Term _st_3 = r5;
  Term _st_4 = r6;
  for (;;) {
    Term _at_0 = blk_loc(e.mem, _st_3);
    Term _at_1 = blk_at(_st_3, _st_0, 0);
    u32 _c_0 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
    Term _o_0[5];
    if (spin_pf_core_split_r(e, _o_0, _st_0, _st_1, _s_0, _sh_0, _st_2, _st_4, _st_3, _c_0) == 0) {
      return 0;
    }
    o[0] = (u32)_o_0[0];
    o[1] = (u32)_o_0[1];
    o[2] = _o_0[2];
    o[3] = _o_0[3];
    o[4] = _o_0[4];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_blks_rev(Env e, THR Term* o, Term r0, Term r1) {
  Term _xs_0 = r0;
  Term _acc_0 = r1;
  WL_SPIN
    if (term_aux(_xs_0) == CID_pf_core_BNil) {
      o[0] = _acc_0;
    } else {
      u64 _sp_0 = term_loc(_xs_0);
      u32 _f_0 = e.mem[_sp_0 + 0];
      u32 _f_1 = e.mem[_sp_0 + 1];
      Term _f_2 = e.mem[_sp_0 + 2];
      Term _f_3 = e.mem[_sp_0 + 3];
      u64 _nd_0 = _sp_0;
      e.mem[_nd_0 + 0] = _f_0;
      e.mem[_nd_0 + 1] = _f_1;
      e.mem[_nd_0 + 2] = _f_2;
      e.mem[_nd_0 + 3] = _acc_0;
      r0 = _f_3;
      r1 = term_ctr(CID_pf_core_BCon, _nd_0);
      _xs_0 = r0;
      _acc_0 = r1;
      WL_AGAIN(spin_pf_core_blks_rev);
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_seg_run(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, u32 r9, u32 r10, u32 r11, u32 r12, u32 r13, u32 r14, u32 r15, Term r16, Term r17, Term r18, u32 r19) {
  u32 _w0_0 = r0;
  u32 _len_0 = r1;
  u32 _mode_0 = r2;
  u32 _c_0 = r3;
  u32 _c_1 = r4;
  u32 _c_2 = r5;
  u32 _c_3 = r6;
  u32 _c_4 = r7;
  u32 _c_5 = r8;
  u32 _c_6 = r9;
  u32 _c_7 = r10;
  u32 _c_8 = r11;
  u32 _c_9 = r12;
  u32 _c_10 = r13;
  u32 _c_11 = r14;
  u32 _c_12 = r15;
  Term _codes_0 = r16;
  Term _x_0 = r17;
  Term _x_1 = r18;
  u32 _x_2 = r19;
  for (;;) {
    Term _a_0 = U32_BIN(_len_0, +, 15ull);
    Term _a_1 = (4ull >= 32 ? 0 : U32_BIN(_a_0, >>, 4ull));
    Term _at_0 = blk_loc(e.mem, _codes_0);
    Term _at_1 = blk_at(_codes_0, _w0_0, 0);
    u32 _c_13 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
    Term _o_0[4];
    if (spin_pf_core_ext_seg(e, _o_0, ((u64)(_a_1)), _w0_0, _len_0, _mode_0, _c_1, _c_2, _c_3, _c_4, U32_BIN(_c_0, -, 1ull), _c_0, _c_1, _c_2, _c_3, _c_4, _c_5, _c_6, _c_7, _c_8, _c_9, _c_10, _c_11, _c_12, 0ull, 0ull, 0ull, 0ull, 0ull, _x_0, _x_1, _x_2, _codes_0, _c_13) == 0) {
      return 0;
    }
    o[0] = _o_0[0];
    o[1] = _o_0[1];
    o[2] = _o_0[2];
    o[3] = (u32)_o_0[3];
  break;
  }
  return 1;
}

INLINE Term spin_pf_sel_sc_row(Env e, THR Term* o, Term r0, u32 r1, Term r2, Term r3) {
  Term _xs_0 = r0;
  u32 _b_0 = r1;
  Term _st_0 = r2;
  Term _st_1 = r3;
  WL_SPIN
    if (term_aux(_xs_0) == CID_Con) {
      Term _fb_0[2];
      u64 _sp_0 = ctr_take(e, _xs_0, 2, _fb_0);
      Term _f_0 = _fb_0[0];
      Term _f_1 = _fb_0[1];
      if (term_aux(_f_1) == CID_Con) {
        Term _fb_1[2];
        u64 _sp_1 = ctr_take(e, _f_1, 2, _fb_1);
        Term _f_2 = _fb_1[0];
        Term _f_3 = _fb_1[1];
        if (term_aux(_f_3) == CID_Con) {
          Term _fb_2[2];
          u64 _sp_2 = ctr_take(e, _f_3, 2, _fb_2);
          Term _f_4 = _fb_2[0];
          Term _f_5 = _fb_2[1];
          if (term_aux(_f_5) == CID_Con) {
            Term _fb_3[2];
            u64 _sp_3 = ctr_take(e, _f_5, 2, _fb_3);
            Term _f_6 = _fb_3[0];
            Term _f_7 = _fb_3[1];
            Term _o_0[2];
            if (spin_pf_sel_se_add(e, _o_0, _b_0, _f_0, _f_2, _f_4, _f_6, _st_0, _st_1) == 0) {
              return 0;
            }
            Term _o_1[2];
            if (spin_pf_sel_se_add(e, _o_1, _f_0, _b_0, _f_2, _f_4, _f_6, _o_0[0], _o_0[1]) == 0) {
              return 0;
            }
            spare_free(e, 1, _sp_3);
            spare_free(e, 1, _sp_2);
            spare_free(e, 1, _sp_1);
            spare_free(e, 1, _sp_0);
            r0 = _f_7;
            r1 = _b_0;
            r2 = _o_1[0];
            r3 = _o_1[1];
            _xs_0 = r0;
            _b_0 = r1;
            _st_0 = r2;
            _st_1 = r3;
            WL_AGAIN(spin_pf_sel_sc_row);
          } else {
            term_sink(e, _f_5);
            o[0] = _st_0;
            o[1] = _st_1;
            spare_free(e, 1, _sp_2);
            spare_free(e, 1, _sp_1);
            spare_free(e, 1, _sp_0);
          }
        } else {
          term_sink(e, _f_3);
          o[0] = _st_0;
          o[1] = _st_1;
          spare_free(e, 1, _sp_1);
          spare_free(e, 1, _sp_0);
        }
      } else {
        term_sink(e, _f_1);
        o[0] = _st_0;
        o[1] = _st_1;
        spare_free(e, 1, _sp_0);
      }
    } else {
      term_sink(e, _xs_0);
      o[0] = _st_0;
      o[1] = _st_1;
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_sel_ra_go(Env e, THR Term* o, Term r0, u32 r1, Term r2, Term r3, Term r4, Term r5, Term r6, u32 r7) {
  Term _n_0 = r0;
  u32 _nmax_0 = r1;
  Term _s_0 = r2;
  Term _s_1 = r3;
  Term _s_2 = r4;
  Term _s_3 = r5;
  Term _s_4 = r6;
  u32 _s_5 = r7;
  WL_SPIN
    if (_n_0 == 0) {
      o[0] = _s_0;
      o[1] = _s_1;
      o[2] = _s_2;
      o[3] = _s_3;
      o[4] = _s_4;
      o[5] = _s_5;
    } else {
      Term _p_0 = (_n_0 - 1);
      Term _o_0[6];
      if (spin_pf_sel_ra_step(e, _o_0, _nmax_0, _s_0, _s_1, _s_2, _s_3, _s_4, _s_5) == 0) {
        return 0;
      }
      r0 = _p_0;
      r1 = _nmax_0;
      r2 = _o_0[0];
      r3 = _o_0[1];
      r4 = _o_0[2];
      r5 = _o_0[3];
      r6 = _o_0[4];
      r7 = (u32)_o_0[5];
      _n_0 = r0;
      _nmax_0 = r1;
      _s_0 = r2;
      _s_1 = r3;
      _s_2 = r4;
      _s_3 = r5;
      _s_4 = r6;
      _s_5 = r7;
      WL_AGAIN(spin_pf_sel_ra_go);
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_sel_ra_rows(Env e, THR Term* o, Term r0, Term r1, Term r2, Term r3, Term r4, u32 r5) {
  Term _s_0 = r0;
  Term _s_1 = r1;
  Term _s_2 = r2;
  Term _s_3 = r3;
  Term _s_4 = r4;
  u32 _s_5 = r5;
  for (;;) {
    term_sink(e, _s_0);
    term_sink(e, _s_1);
    term_sink(e, _s_2);
    term_sink(e, _s_3);
    o[0] = _s_4;
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_bump_at(Env e, THR Term* o, u32 r0, u32 r1, Term r2, u32 r3) {
  u32 _i_0 = r0;
  u32 _d_0 = r1;
  Term _r_0 = r2;
  u32 _r_1 = r3;
  for (;;) {
    Term _at_0 = blk_loc(e.mem, _r_0);
    Term _at_1 = blk_at(_r_0, _i_0, 0);
    u32 _c_0 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
    blk_write(e.mem, 0, _at_0, _at_1 + 0, U32_BIN(_r_1, +, _d_0));
    o[0] = _r_0;
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_pf_r(Env e, THR Term* o, u32 r0, u32 r1, Term r2, u32 r3) {
  u32 _i_0 = r0;
  u32 _acc_0 = r1;
  Term _r_0 = r2;
  u32 _r_1 = r3;
  for (;;) {
    u32 _s_0 = U32_BIN(_acc_0, +, _r_1);
    Term _at_0 = blk_loc(e.mem, _r_0);
    Term _at_1 = blk_at(_r_0, _i_0, 0);
    u32 _c_0 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
    blk_write(e.mem, 0, _at_0, _at_1 + 0, _s_0);
    o[0] = _r_0;
    o[1] = U32_BIN(_i_0, +, 1ull);
    o[2] = _s_0;
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_hx_go(Env e, THR Term* o, Term r0, Term r1, Term r2, u32 r3, u32 r4) {
  Term _n_0 = r0;
  Term _st_0 = r1;
  Term _st_1 = r2;
  u32 _st_2 = r3;
  u32 _st_3 = r4;
  WL_SPIN
    if (_n_0 == 0) {
      o[0] = _st_0;
      o[1] = _st_1;
      o[2] = _st_2;
      o[3] = _st_3;
    } else {
      Term _p_0 = (_n_0 - 1);
      Term _o_0[4];
      if (spin_pf_core_hx_step(e, _o_0, _st_0, _st_1, _st_2, _st_3) == 0) {
        return 0;
      }
      r0 = _p_0;
      r1 = _o_0[0];
      r2 = _o_0[1];
      r3 = (u32)_o_0[2];
      r4 = (u32)_o_0[3];
      _n_0 = r0;
      _st_0 = r1;
      _st_1 = r2;
      _st_2 = r3;
      _st_3 = r4;
      WL_AGAIN(spin_pf_core_hx_go);
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_hx_e(Env e, THR Term* o, Term r0, Term r1, u32 r2, u32 r3) {
  Term _st_0 = r0;
  Term _st_1 = r1;
  u32 _st_2 = r2;
  u32 _st_3 = r3;
  for (;;) {
    term_sink(e, _st_0);
    o[0] = _st_1;
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_rx_pass(Env e, THR Term* o, u32 r0, u32 r1, Term r2, Term r3) {
  u32 _m_0 = r0;
  u32 _sh_0 = r1;
  Term _ef_0 = r2;
  Term _ef_1 = r3;
  for (;;) {
    Term _o_0[1];
    if (spin_Bool_pick(e, _o_0, U32_BIN(2049ull, <, 1ull), 1ull, 2049ull) == 0) {
      return 0;
    }
    Term _o_1[1];
    if (spin_pf_fasta_depth(e, _o_1, _o_0[0]) == 0) {
      return 0;
    }
    Term _fv_0[1];
    _fv_0[0] = 0ull;
    Term _o_2[3];
    if (spin_pf_core_rc_go(e, _o_2, ((u64)(_m_0)), _sh_0, _ef_0, blk_new(e, 0, _o_1[0], 0, 1, _fv_0), 0ull) == 0) {
      return 0;
    }
    Term _o_3[2];
    if (spin_pf_core_rx_counted(e, _o_3, _m_0, _sh_0, _ef_1, _o_2[0], _o_2[1], (u32)_o_2[2]) == 0) {
      return 0;
    }
    o[0] = _o_3[0];
    o[1] = _o_3[1];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_ef_e(Env e, THR Term* o, Term r0, Term r1) {
  Term _ef_0 = r0;
  Term _ef_1 = r1;
  for (;;) {
    term_sink(e, _ef_1);
    o[0] = _ef_0;
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_fo_go(Env e, THR Term* o, Term r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, Term r9, Term r10, Term r11, u32 r12, u32 r13) {
  Term _fuel_0 = r0;
  u32 _r0_0 = r1;
  u32 _n_0 = r2;
  u32 _p_0 = r3;
  u32 _p_1 = r4;
  u32 _p_2 = r5;
  u32 _p_3 = r6;
  u32 _p_4 = r7;
  u32 _p_5 = r8;
  Term _st_0 = r9;
  Term _st_1 = r10;
  Term _st_2 = r11;
  u32 _st_3 = r12;
  u32 _st_4 = r13;
  WL_SPIN
    if (_fuel_0 == 0) {
      o[0] = _st_0;
      o[1] = _st_1;
      o[2] = _st_2;
      o[3] = _st_3;
      o[4] = _st_4;
    } else {
      Term _q_0 = (_fuel_0 - 1);
      Term _o_0[5];
      if (spin_pf_core_fo_step(e, _o_0, _r0_0, _n_0, _p_0, _p_1, _p_2, _p_3, _p_4, _p_5, _st_0, _st_1, _st_2, _st_3, _st_4) == 0) {
        return 0;
      }
      r0 = _q_0;
      r1 = _r0_0;
      r2 = _n_0;
      r3 = _p_0;
      r4 = _p_1;
      r5 = _p_2;
      r6 = _p_3;
      r7 = _p_4;
      r8 = _p_5;
      r9 = _o_0[0];
      r10 = _o_0[1];
      r11 = _o_0[2];
      r12 = (u32)_o_0[3];
      r13 = (u32)_o_0[4];
      _fuel_0 = r0;
      _r0_0 = r1;
      _n_0 = r2;
      _p_0 = r3;
      _p_1 = r4;
      _p_2 = r5;
      _p_3 = r6;
      _p_4 = r7;
      _p_5 = r8;
      _st_0 = r9;
      _st_1 = r10;
      _st_2 = r11;
      _st_3 = r12;
      _st_4 = r13;
      WL_AGAIN(spin_pf_core_fo_go);
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_fo_rows(Env e, THR Term* o, Term r0, Term r1, Term r2, u32 r3, u32 r4) {
  Term _st_0 = r0;
  Term _st_1 = r1;
  Term _st_2 = r2;
  u32 _st_3 = r3;
  u32 _st_4 = r4;
  for (;;) {
    term_sink(e, _st_0);
    term_sink(e, _st_1);
    o[0] = _st_2;
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_gq_cons(Env e, THR Term* o, u32 r0, u32 r1, Term r2, u32 r3, Term r4, Term r5) {
  u32 _h_0 = r0;
  u32 _h_1 = r1;
  Term _h_2 = r2;
  u32 _m_0 = r3;
  Term _bs_0 = r4;
  Term _rest_0 = r5;
  for (;;) {
    u64 _nd_0 = heap_alloc(e, 2);
    e.mem[_nd_0 + 0] = _h_0;
    e.mem[_nd_0 + 1] = _h_1;
    e.mem[_nd_0 + 2] = _h_2;
    e.mem[_nd_0 + 3] = _bs_0;
    u64 _nd_1 = heap_alloc(e, 2);
    e.mem[_nd_1 + 0] = U32_BIN(_m_0, +, _h_1);
    e.mem[_nd_1 + 1] = term_ctr(CID_pf_core_BCon, _nd_0);
    e.mem[_nd_1 + 2] = _rest_0;
    o[0] = term_ctr(CID_pf_core_GCon, _nd_1);
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_gather(Env e, THR Term* o, Term r0, Term r1, u32 r2) {
  Term _bs_0 = r0;
  Term _ww_0 = r1;
  u32 _ww_1 = r2;
  WL_SPIN
    if (term_aux(_bs_0) == CID_pf_core_BNil) {
      o[0] = _ww_0;
      o[1] = _ww_1;
    } else {
      u64 _sp_0 = term_loc(_bs_0);
      u32 _f_0 = e.mem[_sp_0 + 0];
      u32 _f_1 = e.mem[_sp_0 + 1];
      Term _f_2 = e.mem[_sp_0 + 2];
      Term _f_3 = e.mem[_sp_0 + 3];
      Term _o_0[2];
      if (spin_pf_core_gather_blk(e, _o_0, _f_0, _f_1, _f_2, _ww_0, _ww_1) == 0) {
        return 0;
      }
      heap_free(e, 2, _sp_0);
      r0 = _f_3;
      r1 = _o_0[0];
      r2 = (u32)_o_0[1];
      _bs_0 = r0;
      _ww_0 = r1;
      _ww_1 = r2;
      WL_AGAIN(spin_pf_core_gather);
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_gt_gathered(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, Term r9, u32 r10) {
  u32 _m_0 = r0;
  u32 _n_0 = r1;
  u32 _nr_0 = r2;
  u32 _rb_0 = r3;
  u32 _rb_1 = r4;
  u32 _rb_2 = r5;
  u32 _rb_3 = r6;
  u32 _rb_4 = r7;
  u32 _lb_0 = r8;
  Term _ww_0 = r9;
  u32 _ww_1 = r10;
  for (;;) {
    Term _o_0[1];
    if (spin_U32_max(e, _o_0, _m_0, 1ull) == 0) {
      return 0;
    }
    Term _o_1[1];
    if (spin_pf_fasta_depth(e, _o_1, (u32)_o_0[0]) == 0) {
      return 0;
    }
    Term _a_0 = ((u64)(u32)(_o_1[0]));
    Term _a_1 = ((u64)(u32)(_o_1[0]));
    Term _o_2[1];
    if (spin_pf_core_sel(e, _o_2, U32_BIN(_a_0, >, 2ull), U32_BIN(_a_1, -, 2ull), 0ull) == 0) {
      return 0;
    }
    Term _o_3[1];
    if (spin_U32_min(e, _o_3, (u32)_o_2[0], U32_BIN(32ull, -, _lb_0)) == 0) {
      return 0;
    }
    Term _o_4[1];
    if (spin_pf_core_shl(e, _o_4, 1ull, (u32)_o_3[0]) == 0) {
      return 0;
    }
    Term _o_5[1];
    if (spin_pf_core_arr_new(e, _o_5, U32_BIN((u32)_o_4[0], +, 1ull)) == 0) {
      return 0;
    }
    Term _o_6[3];
    if (spin_pf_core_cc_go(e, _o_6, ((u64)(_m_0)), _lb_0, (u32)_o_3[0], _ww_0, _o_5[0], 0ull) == 0) {
      return 0;
    }
    Term _o_7[2];
    if (spin_pf_core_gt_counted(e, _o_7, _m_0, _n_0, _nr_0, _rb_0, _rb_1, _rb_2, _rb_3, _rb_4, _lb_0, (u32)_o_3[0], _o_6[0], _o_6[1], (u32)_o_6[2]) == 0) {
      return 0;
    }
    o[0] = _o_7[0];
    o[1] = _o_7[1];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_ap_blks(Env e, THR Term* o, Term r0, u32 r1, u32 r2, Term r3) {
  Term _bs_0 = r0;
  u32 _m_0 = r1;
  u32 _m_1 = r2;
  Term _m_2 = r3;
  WL_SPIN
    if (term_aux(_bs_0) == CID_pf_core_BNil) {
      o[0] = _m_0;
      o[1] = _m_1;
      o[2] = _m_2;
    } else {
      u64 _sp_0 = term_loc(_bs_0);
      u32 _f_0 = e.mem[_sp_0 + 0];
      u32 _f_1 = e.mem[_sp_0 + 1];
      Term _f_2 = e.mem[_sp_0 + 2];
      Term _f_3 = e.mem[_sp_0 + 3];
      Term _o_0[5];
      if (spin_pf_core_ap_go(e, _o_0, ((u64)(_f_1)), _f_2, _m_0, _m_1, _m_2, 0ull) == 0) {
        return 0;
      }
      Term _o_1[3];
      if (spin_pf_core_ap_fin(e, _o_1, _o_0[0], (u32)_o_0[1], (u32)_o_0[2], _o_0[3], (u32)_o_0[4]) == 0) {
        return 0;
      }
      heap_free(e, 2, _sp_0);
      r0 = _f_3;
      r1 = (u32)_o_1[0];
      r2 = (u32)_o_1[1];
      r3 = _o_1[2];
      _bs_0 = r0;
      _m_0 = r1;
      _m_1 = r2;
      _m_2 = r3;
      WL_AGAIN(spin_pf_core_ap_blks);
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_dt_join(Env e, THR Term* o, Term r0, Term r1) {
  Term _a_0 = r0;
  Term _b_0 = r1;
  for (;;) {
    u64 _nd_0 = heap_alloc(e, 1);
    e.mem[_nd_0 + 0] = _a_0;
    e.mem[_nd_0 + 1] = _b_0;
    o[0] = term_ctr(CID_pf_core_DTNode, _nd_0);
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_ad_go(Env e, THR Term* o, Term r0, Term r1, Term r2, u32 r3) {
  Term _n_0 = r0;
  Term _st_0 = r1;
  Term _st_1 = r2;
  u32 _st_2 = r3;
  WL_SPIN
    if (_n_0 == 0) {
      o[0] = _st_0;
      o[1] = _st_1;
      o[2] = _st_2;
    } else {
      Term _p_0 = (_n_0 - 1);
      Term _o_0[3];
      if (spin_pf_core_ad_step(e, _o_0, _st_0, _st_1, _st_2) == 0) {
        return 0;
      }
      r0 = _p_0;
      r1 = _o_0[0];
      r2 = _o_0[1];
      r3 = (u32)_o_0[2];
      _n_0 = r0;
      _st_0 = r1;
      _st_1 = r2;
      _st_2 = r3;
      WL_AGAIN(spin_pf_core_ad_go);
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_ad_fin(Env e, THR Term* o, Term r0, Term r1, u32 r2) {
  Term _st_0 = r0;
  Term _st_1 = r1;
  u32 _st_2 = r2;
  for (;;) {
    term_sink(e, _st_0);
    o[0] = _st_1;
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_zeros(Env e, THR Term* o, Term r0, Term r1) {
  Term _n_0 = r0;
  Term _acc_0 = r1;
  WL_SPIN
    if (_n_0 == 0) {
      o[0] = _acc_0;
    } else {
      Term _p_0 = (_n_0 - 1);
      u64 _nd_0 = heap_alloc(e, 1);
      e.mem[_nd_0 + 0] = rfc_seal(e, 48ull);
      e.mem[_nd_0 + 1] = rfc_seal(e, _acc_0);
      r0 = _p_0;
      r1 = term_ctr(CID_SCon, _nd_0);
      _n_0 = r0;
      _acc_0 = r1;
      WL_AGAIN(spin_pf_num_zeros);
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_str_split(Env e, THR Term* o, Term r0, Term r1, Term r2) {
  Term _n_0 = r0;
  Term _s_0 = r1;
  Term _acc_0 = r2;
  WL_SPIN
    if (_n_0 == 0) {
      Term _o_0[1];
      if (spin_String_reverse(e, _o_0, _acc_0) == 0) {
        return 0;
      }
      o[0] = _o_0[0];
      o[1] = _s_0;
    } else {
      Term _p_0 = (_n_0 - 1);
      if (term_aux(_s_0) == CID_SNil) {
        u64 _nd_0 = heap_alloc(e, 1);
        e.mem[_nd_0 + 0] = rfc_seal(e, 48ull);
        e.mem[_nd_0 + 1] = rfc_seal(e, _acc_0);
        r0 = _p_0;
        r1 = term_pak(CID_SNil, 0);
        r2 = term_ctr(CID_SCon, _nd_0);
        _n_0 = r0;
        _s_0 = r1;
        _acc_0 = r2;
        WL_AGAIN(spin_pf_num_str_split);
      } else {
        Term _fb_0[2];
        u64 _sp_0 = ctr_take(e, _s_0, 2, _fb_0);
        u32 _f_0 = _fb_0[0];
        Term _f_1 = _fb_0[1];
        u64 _nd_1 = _sp_0 >= HEAP_OFF ? _sp_0 : heap_alloc(e, 1);
        e.mem[_nd_1 + 0] = rfc_seal(e, _f_0);
        e.mem[_nd_1 + 1] = rfc_seal(e, _acc_0);
        r0 = _p_0;
        r1 = _f_1;
        r2 = term_ctr(CID_SCon, _nd_1);
        _n_0 = r0;
        _s_0 = r1;
        _acc_0 = r2;
        WL_AGAIN(spin_pf_num_str_split);
      }
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_fasta_set_mode(Env e, THR Term* o, u32 r0, u32 r1, Term r2, Term r3, u32 r4, u32 r5, u32 r6, Term r7, u32 r8, u32 r9, Term r10, Term r11, u32 r12) {
  u32 _m_0 = r0;
  u32 _s_0 = r1;
  Term _s_1 = r2;
  Term _s_2 = r3;
  u32 _s_3 = r4;
  u32 _s_4 = r5;
  u32 _s_5 = r6;
  Term _s_6 = r7;
  u32 _s_7 = r8;
  u32 _s_8 = r9;
  Term _s_9 = r10;
  Term _s_10 = r11;
  u32 _s_11 = r12;
  for (;;) {
    o[0] = _m_0;
    o[1] = _s_1;
    o[2] = _s_2;
    o[3] = _s_3;
    o[4] = _s_4;
    o[5] = _s_5;
    o[6] = _s_6;
    o[7] = _s_7;
    o[8] = _s_8;
    o[9] = _s_9;
    o[10] = _s_10;
    o[11] = _s_11;
  break;
  }
  return 1;
}

INLINE Term spin_pf_fasta_name_end(Env e, THR Term* o, u32 r0, Term r1, Term r2, u32 r3, u32 r4, u32 r5, Term r6, u32 r7, u32 r8, Term r9, Term r10, u32 r11) {
  u32 _s_0 = r0;
  Term _s_1 = r1;
  Term _s_2 = r2;
  u32 _s_3 = r3;
  u32 _s_4 = r4;
  u32 _s_5 = r5;
  Term _s_6 = r6;
  u32 _s_7 = r7;
  u32 _s_8 = r8;
  Term _s_9 = r9;
  Term _s_10 = r10;
  u32 _s_11 = r11;
  for (;;) {
    Term _o_0[1];
    if (spin_pf_fasta_drop_cr(e, _o_0, _s_1) == 0) {
      return 0;
    }
    o[0] = 3ull;
    o[1] = _o_0[0];
    o[2] = _s_2;
    o[3] = _s_3;
    o[4] = _s_4;
    o[5] = _s_5;
    o[6] = _s_6;
    o[7] = _s_7;
    o[8] = _s_8;
    o[9] = _s_9;
    o[10] = _s_10;
    o[11] = _s_11;
  break;
  }
  return 1;
}

INLINE Term spin_pf_fasta_name_push(Env e, THR Term* o, u32 r0, u32 r1, Term r2, Term r3, u32 r4, u32 r5, u32 r6, Term r7, u32 r8, u32 r9, Term r10, Term r11, u32 r12) {
  u32 _b_0 = r0;
  u32 _s_0 = r1;
  Term _s_1 = r2;
  Term _s_2 = r3;
  u32 _s_3 = r4;
  u32 _s_4 = r5;
  u32 _s_5 = r6;
  Term _s_6 = r7;
  u32 _s_7 = r8;
  u32 _s_8 = r9;
  Term _s_9 = r10;
  Term _s_10 = r11;
  u32 _s_11 = r12;
  for (;;) {
    u64 _nd_0 = heap_alloc(e, 1);
    e.mem[_nd_0 + 0] = rfc_seal(e, _b_0);
    e.mem[_nd_0 + 1] = rfc_seal(e, _s_1);
    o[0] = _s_0;
    o[1] = term_ctr(CID_Con, _nd_0);
    o[2] = _s_2;
    o[3] = _s_3;
    o[4] = _s_4;
    o[5] = _s_5;
    o[6] = _s_6;
    o[7] = _s_7;
    o[8] = _s_8;
    o[9] = _s_9;
    o[10] = _s_10;
    o[11] = _s_11;
  break;
  }
  return 1;
}

INLINE Term spin_pf_fasta_push_base(Env e, THR Term* o, u32 r0, u32 r1, Term r2, Term r3, u32 r4, u32 r5, u32 r6, Term r7, u32 r8, u32 r9, Term r10, Term r11, u32 r12) {
  u32 _c_0 = r0;
  u32 _s_0 = r1;
  Term _s_1 = r2;
  Term _s_2 = r3;
  u32 _s_3 = r4;
  u32 _s_4 = r5;
  u32 _s_5 = r6;
  Term _s_6 = r7;
  u32 _s_7 = r8;
  u32 _s_8 = r9;
  Term _s_9 = r10;
  Term _s_10 = r11;
  u32 _s_11 = r12;
  for (;;) {
    Term _a_0 = (2ull >= 32 ? 0 : U32_BIN(_s_5, >>, 2ull));
    Term _a_1 = (30ull >= 32 ? 0 : U32_BIN(_c_0, <<, 30ull));
    u32 _c2_0 = U32_BIN(_a_0, |, _a_1);
    Term _a_2 = U32_BIN(_s_4, &, 15ull);
    Term _o_0[12];
    if (spin_pf_fasta_push_full(e, _o_0, U32_BIN(_a_2, ==, 15ull), _c2_0, _s_0, _s_1, _s_2, _s_3, _s_4, _s_6, _s_7, _s_8, _s_9, _s_10, _s_11) == 0) {
      return 0;
    }
    o[0] = (u32)_o_0[0];
    o[1] = _o_0[1];
    o[2] = _o_0[2];
    o[3] = (u32)_o_0[3];
    o[4] = (u32)_o_0[4];
    o[5] = (u32)_o_0[5];
    o[6] = _o_0[6];
    o[7] = (u32)_o_0[7];
    o[8] = (u32)_o_0[8];
    o[9] = _o_0[9];
    o[10] = _o_0[10];
    o[11] = (u32)_o_0[11];
  break;
  }
  return 1;
}

INLINE Term spin_pf_fasta_seg_close(Env e, THR Term* o, u32 r0, Term r1, Term r2, u32 r3, u32 r4, u32 r5, Term r6, u32 r7, u32 r8, Term r9, Term r10, u32 r11) {
  u32 _s_0 = r0;
  Term _s_1 = r1;
  Term _s_2 = r2;
  u32 _s_3 = r3;
  u32 _s_4 = r4;
  u32 _s_5 = r5;
  Term _s_6 = r6;
  u32 _s_7 = r7;
  u32 _s_8 = r8;
  Term _s_9 = r9;
  Term _s_10 = r10;
  u32 _s_11 = r11;
  for (;;) {
    u32 _r_0 = U32_BIN(_s_4, &, 15ull);
    u32 _full_0 = (4ull >= 32 ? 0 : U32_BIN(_s_4, >>, 4ull));
    Term _a_0 = U32_BIN(16ull, -, _r_0);
    Term _o_0[1];
    if (spin_pf_fasta_shr(e, _o_0, _s_5, U32_BIN(_a_0, *, 2ull)) == 0) {
      return 0;
    }
    Term _o_1[1];
    if (spin_pf_fasta_sel(e, _o_1, U32_BIN(_r_0, ==, 0ull), 0ull, (u32)_o_0[0]) == 0) {
      return 0;
    }
    Term _at_0 = blk_loc(e.mem, _s_2);
    Term _at_1 = blk_at(_s_2, U32_BIN(_s_3, +, _full_0), 0);
    u32 _c_0 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
    blk_write(e.mem, 0, _at_0, _at_1 + 0, (u32)_o_1[0]);
    Term _o_2[12];
    if (spin_pf_fasta_seg_keep(e, _o_2, U32_BIN(_s_4, >=, _s_8), _s_0, _s_1, _s_2, _s_3, _s_4, _s_6, _s_7, _s_8, _s_9, _s_10, _s_11) == 0) {
      return 0;
    }
    o[0] = (u32)_o_2[0];
    o[1] = _o_2[1];
    o[2] = _o_2[2];
    o[3] = (u32)_o_2[3];
    o[4] = (u32)_o_2[4];
    o[5] = (u32)_o_2[5];
    o[6] = _o_2[6];
    o[7] = (u32)_o_2[7];
    o[8] = (u32)_o_2[8];
    o[9] = _o_2[9];
    o[10] = _o_2[10];
    o[11] = (u32)_o_2[11];
  break;
  }
  return 1;
}

INLINE Term spin_pf_fasta_bump_len(Env e, THR Term* o, u32 r0, Term r1, Term r2, u32 r3, u32 r4, u32 r5, Term r6, u32 r7, u32 r8, Term r9, Term r10, u32 r11) {
  u32 _s_0 = r0;
  Term _s_1 = r1;
  Term _s_2 = r2;
  u32 _s_3 = r3;
  u32 _s_4 = r4;
  u32 _s_5 = r5;
  Term _s_6 = r6;
  u32 _s_7 = r7;
  u32 _s_8 = r8;
  Term _s_9 = r9;
  Term _s_10 = r10;
  u32 _s_11 = r11;
  for (;;) {
    o[0] = _s_0;
    o[1] = _s_1;
    o[2] = _s_2;
    o[3] = _s_3;
    o[4] = _s_4;
    o[5] = _s_5;
    o[6] = _s_6;
    o[7] = U32_BIN(_s_7, +, 1ull);
    o[8] = _s_8;
    o[9] = _s_9;
    o[10] = _s_10;
    o[11] = _s_11;
  break;
  }
  return 1;
}

INLINE Term spin_pf_fasta_finish(Env e, THR Term* o, u32 r0, Term r1, Term r2, u32 r3, u32 r4, u32 r5, Term r6, u32 r7, u32 r8, Term r9, Term r10, u32 r11) {
  u32 _s_0 = r0;
  Term _s_1 = r1;
  Term _s_2 = r2;
  u32 _s_3 = r3;
  u32 _s_4 = r4;
  u32 _s_5 = r5;
  Term _s_6 = r6;
  u32 _s_7 = r7;
  u32 _s_8 = r8;
  Term _s_9 = r9;
  Term _s_10 = r10;
  u32 _s_11 = r11;
  for (;;) {
    Term _o_0[12];
    if (spin_pf_fasta_seg_close(e, _o_0, _s_0, _s_1, _s_2, _s_3, _s_4, _s_5, _s_6, _s_7, _s_8, _s_9, _s_10, _s_11) == 0) {
      return 0;
    }
    Term _o_1[12];
    if (spin_pf_fasta_finish_closed(e, _o_1, (u32)_o_0[0], _o_0[1], _o_0[2], (u32)_o_0[3], (u32)_o_0[4], (u32)_o_0[5], _o_0[6], (u32)_o_0[7], (u32)_o_0[8], _o_0[9], _o_0[10], (u32)_o_0[11]) == 0) {
      return 0;
    }
    o[0] = (u32)_o_1[0];
    o[1] = _o_1[1];
    o[2] = _o_1[2];
    o[3] = (u32)_o_1[3];
    o[4] = (u32)_o_1[4];
    o[5] = (u32)_o_1[5];
    o[6] = _o_1[6];
    o[7] = (u32)_o_1[7];
    o[8] = (u32)_o_1[8];
    o[9] = _o_1[9];
    o[10] = _o_1[10];
    o[11] = (u32)_o_1[11];
  break;
  }
  return 1;
}

INLINE Term spin_pf_fasta_finish_closed(Env e, THR Term* o, u32 r0, Term r1, Term r2, u32 r3, u32 r4, u32 r5, Term r6, u32 r7, u32 r8, Term r9, Term r10, u32 r11) {
  u32 _s_0 = r0;
  Term _s_1 = r1;
  Term _s_2 = r2;
  u32 _s_3 = r3;
  u32 _s_4 = r4;
  u32 _s_5 = r5;
  Term _s_6 = r6;
  u32 _s_7 = r7;
  u32 _s_8 = r8;
  Term _s_9 = r9;
  Term _s_10 = r10;
  u32 _s_11 = r11;
  for (;;) {
    Term _o_0[1];
    if (spin_U32_max(e, _o_0, _s_3, 1ull) == 0) {
      return 0;
    }
    Term _o_1[1];
    if (spin_pf_fasta_depth(e, _o_1, (u32)_o_0[0]) == 0) {
      return 0;
    }
    Term _fv_0[1];
    _fv_0[0] = 0ull;
    Term _o_2[2];
    if (spin_pf_fasta_copy(e, _o_2, _s_3, 0ull, 0ull, _s_2, blk_new(e, 0, _o_1[0], 0, 1, _fv_0)) == 0) {
      return 0;
    }
    Term _o_3[12];
    if (spin_pf_fasta_finish_copy(e, _o_3, _s_0, _s_1, _s_3, _s_6, _s_7, _s_8, _s_9, _s_10, _s_11, _o_2[0], _o_2[1]) == 0) {
      return 0;
    }
    o[0] = (u32)_o_3[0];
    o[1] = _o_3[1];
    o[2] = _o_3[2];
    o[3] = (u32)_o_3[3];
    o[4] = (u32)_o_3[4];
    o[5] = (u32)_o_3[5];
    o[6] = _o_3[6];
    o[7] = (u32)_o_3[7];
    o[8] = (u32)_o_3[8];
    o[9] = _o_3[9];
    o[10] = _o_3[10];
    o[11] = (u32)_o_3[11];
  break;
  }
  return 1;
}

INLINE Term spin_pf_fasta_drop(Env e, THR Term* o, Term r0, Term r1) {
  Term _n_0 = r0;
  Term _xs_0 = r1;
  WL_SPIN
    if (_n_0 == 0) {
      if (term_aux(_xs_0) == CID_Nil) {
        o[0] = term_pak(CID_Nil, 0);
      } else {
        o[0] = _xs_0;
      }
    } else {
      Term _p_0 = (_n_0 - 1);
      if (term_aux(_xs_0) == CID_Nil) {
        o[0] = term_pak(CID_Nil, 0);
      } else {
        Term _fb_0[2];
        u64 _sp_0 = ctr_take(e, _xs_0, 2, _fb_0);
        Term _f_0 = _fb_0[0];
        Term _f_1 = _fb_0[1];
        spare_free(e, 1, _sp_0);
        r0 = _p_0;
        r1 = _f_1;
        _n_0 = r0;
        _xs_0 = r1;
        WL_AGAIN(spin_pf_fasta_drop);
      }
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_fasta_sel_list(Env e, THR Term* o, u32 r0, Term r1, Term r2) {
  u32 _c_0 = r0;
  Term _a_0 = r1;
  Term _b_0 = r2;
  for (;;) {
    if (_c_0 == 1) {
      term_sink(e, _b_0);
      o[0] = _a_0;
    } else {
      term_sink(e, _a_0);
      o[0] = _b_0;
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_fasta_piece(Env e, THR Term* o, u32 r0, u32 r1, Term r2) {
  u32 _k_0 = r0;
  u32 _n_0 = r1;
  Term _xs_0 = r2;
  for (;;) {
    Term _o_0[13];
    if (spin_pf_fasta_ps_fresh(e, _o_0, _k_0, _n_0) == 0) {
      return 0;
    }
    Term _o_1[13];
    if (spin_pf_fasta_feed(e, _o_1, ((u64)(_n_0)), _xs_0, (u32)_o_0[0], _o_0[1], _o_0[2], (u32)_o_0[3], (u32)_o_0[4], (u32)_o_0[5], _o_0[6], (u32)_o_0[7], (u32)_o_0[8], _o_0[9], _o_0[10], (u32)_o_0[11], _o_0[12]) == 0) {
      return 0;
    }
    Term _o_2[3];
    if (spin_pf_fasta_pc_fin(e, _o_2, (u32)_o_1[0], _o_1[1], _o_1[2], (u32)_o_1[3], (u32)_o_1[4], (u32)_o_1[5], _o_1[6], (u32)_o_1[7], (u32)_o_1[8], _o_1[9], _o_1[10], (u32)_o_1[11], _o_1[12]) == 0) {
      return 0;
    }
    o[0] = _o_2[0];
    o[1] = _o_2[1];
    o[2] = (u32)_o_2[2];
  break;
  }
  return 1;
}

INLINE Term spin_pf_fasta_piece_all(Env e, THR Term* o, u32 r0, Term r1) {
  u32 _k_0 = r0;
  Term _xs_0 = r1;
  for (;;) {
    Term _o_0[1];
    if (spin_pf_fasta_blen(e, _o_0, _xs_0, 0ull) == 0) {
      return 0;
    }
    Term _o_1[3];
    if (spin_pf_fasta_piece(e, _o_1, _k_0, (u32)_o_0[0], _xs_0) == 0) {
      return 0;
    }
    o[0] = _o_1[0];
    o[1] = _o_1[1];
    o[2] = (u32)_o_1[2];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_sl_rev(Env e, THR Term* o, Term r0, Term r1) {
  Term _xs_0 = r0;
  Term _acc_0 = r1;
  WL_SPIN
    if (term_aux(_xs_0) == CID_pf_core_SLNil) {
      o[0] = _acc_0;
    } else {
      u64 _sp_0 = term_loc(_xs_0);
      Term _f_0 = e.mem[_sp_0 + 0];
      Term _f_1 = e.mem[_sp_0 + 1];
      Term _f_2 = e.mem[_sp_0 + 2];
      u64 _nd_0 = _sp_0;
      e.mem[_nd_0 + 0] = _f_0;
      e.mem[_nd_0 + 1] = _f_1;
      e.mem[_nd_0 + 2] = _acc_0;
      r0 = _f_2;
      r1 = term_ctr(CID_pf_core_SLCon, _nd_0);
      _xs_0 = r0;
      _acc_0 = r1;
      WL_AGAIN(spin_pf_core_sl_rev);
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_ext_segs(Env e, THR Term* o, Term r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, u32 r9, u32 r10, u32 r11, u32 r12, u32 r13, u32 r14, Term r15, Term r16, Term r17, u32 r18) {
  Term _segs_0 = r0;
  u32 _mode_0 = r1;
  u32 _c_0 = r2;
  u32 _c_1 = r3;
  u32 _c_2 = r4;
  u32 _c_3 = r5;
  u32 _c_4 = r6;
  u32 _c_5 = r7;
  u32 _c_6 = r8;
  u32 _c_7 = r9;
  u32 _c_8 = r10;
  u32 _c_9 = r11;
  u32 _c_10 = r12;
  u32 _c_11 = r13;
  u32 _c_12 = r14;
  Term _cx_0 = r15;
  Term _cx_1 = r16;
  Term _cx_2 = r17;
  u32 _cx_3 = r18;
  WL_SPIN
    if (term_aux(_segs_0) == CID_pf_fasta_SegNil) {
      o[0] = _cx_0;
      o[1] = _cx_1;
      o[2] = _cx_2;
      o[3] = _cx_3;
    } else {
      u64 _sp_0 = term_peek(e.mem, _segs_0);
      u32 _f_0 = e.mem[_sp_0 + 0];
      u32 _f_1 = e.mem[_sp_0 + 1];
      Term _f_2 = e.mem[_sp_0 + 2];
      Term _o_0[4];
      if (spin_pf_core_seg_run(e, _o_0, _f_0, _f_1, _mode_0, _c_0, _c_1, _c_2, _c_3, _c_4, _c_5, _c_6, _c_7, _c_8, _c_9, _c_10, _c_11, _c_12, _cx_0, _cx_1, _cx_2, _cx_3) == 0) {
        return 0;
      }
      r0 = _f_2;
      r1 = _mode_0;
      r2 = _c_0;
      r3 = _c_1;
      r4 = _c_2;
      r5 = _c_3;
      r6 = _c_4;
      r7 = _c_5;
      r8 = _c_6;
      r9 = _c_7;
      r10 = _c_8;
      r11 = _c_9;
      r12 = _c_10;
      r13 = _c_11;
      r14 = _c_12;
      r15 = _o_0[0];
      r16 = _o_0[1];
      r17 = _o_0[2];
      r18 = (u32)_o_0[3];
      _segs_0 = r0;
      _mode_0 = r1;
      _c_0 = r2;
      _c_1 = r3;
      _c_2 = r4;
      _c_3 = r5;
      _c_4 = r6;
      _c_5 = r7;
      _c_6 = r8;
      _c_7 = r9;
      _c_8 = r10;
      _c_9 = r11;
      _c_10 = r12;
      _c_11 = r13;
      _c_12 = r14;
      _cx_0 = r15;
      _cx_1 = r16;
      _cx_2 = r17;
      _cx_3 = r18;
      WL_AGAIN(spin_pf_core_ext_segs);
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_sw_done(Env e, THR Term* o, Term r0, Term r1, Term r2, Term r3, Term r4, Term r5, u32 r6) {
  Term _segs_0 = r0;
  Term _t_0 = r1;
  Term _done_0 = r2;
  Term _cx_0 = r3;
  Term _cx_1 = r4;
  Term _cx_2 = r5;
  u32 _cx_3 = r6;
  for (;;) {
    u64 _nd_0 = heap_alloc(e, 2);
    e.mem[_nd_0 + 0] = _cx_0;
    e.mem[_nd_0 + 1] = _segs_0;
    e.mem[_nd_0 + 2] = _done_0;
    o[0] = _t_0;
    o[1] = term_ctr(CID_pf_core_SLCon, _nd_0);
    o[2] = _cx_1;
    o[3] = _cx_2;
    o[4] = U32_BIN(_cx_3, +, 1ull);
  break;
  }
  return 1;
}

INLINE Term spin_pf_sel_sc_rows(Env e, THR Term* o, Term r0, u32 r1, Term r2, Term r3) {
  Term _rows_0 = r0;
  u32 _b_0 = r1;
  Term _st_0 = r2;
  Term _st_1 = r3;
  WL_SPIN
    if (term_aux(_rows_0) == CID_Nil) {
      o[0] = _st_0;
      o[1] = _st_1;
    } else {
      Term _fb_0[2];
      u64 _sp_0 = ctr_take(e, _rows_0, 2, _fb_0);
      Term _f_0 = _fb_0[0];
      Term _f_1 = _fb_0[1];
      Term _o_0[2];
      if (spin_pf_sel_sc_row(e, _o_0, _f_0, _b_0, _st_0, _st_1) == 0) {
        return 0;
      }
      spare_free(e, 1, _sp_0);
      r0 = _f_1;
      r1 = U32_BIN(_b_0, +, 1ull);
      r2 = _o_0[0];
      r3 = _o_0[1];
      _rows_0 = r0;
      _b_0 = r1;
      _st_0 = r2;
      _st_1 = r3;
      WL_AGAIN(spin_pf_sel_sc_rows);
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_sel_sel_scattered(Env e, THR Term* o, u32 r0, u32 r1, Term r2, Term r3, Term r4) {
  u32 _n_0 = r0;
  u32 _nmax_0 = r1;
  Term _st_0 = r2;
  Term _se_0 = r3;
  Term _se_1 = r4;
  for (;;) {
    Term _o_0[1];
    if (spin_pf_core_arr_new(e, _o_0, (2ull >= 32 ? 0 : U32_BIN(_nmax_0, <<, 2ull))) == 0) {
      return 0;
    }
    Term _o_1[6];
    if (spin_pf_sel_ra_go(e, _o_1, ((u64)(_n_0)), _nmax_0, _se_1, _o_0[0], _st_0, _se_0, term_pak(CID_Nil, 0), _n_0) == 0) {
      return 0;
    }
    Term _o_2[1];
    if (spin_pf_sel_ra_rows(e, _o_2, _o_1[0], _o_1[1], _o_1[2], _o_1[3], _o_1[4], (u32)_o_1[5]) == 0) {
      return 0;
    }
    o[0] = _o_2[0];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_pf_step(Env e, THR Term* o, Term r0, u32 r1, u32 r2) {
  Term _st_0 = r0;
  u32 _st_1 = r1;
  u32 _st_2 = r2;
  for (;;) {
    Term _at_0 = blk_loc(e.mem, _st_0);
    Term _at_1 = blk_at(_st_0, _st_1, 0);
    u32 _c_0 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
    Term _o_0[3];
    if (spin_pf_core_pf_r(e, _o_0, _st_1, _st_2, _st_0, _c_0) == 0) {
      return 0;
    }
    o[0] = _o_0[0];
    o[1] = (u32)_o_0[1];
    o[2] = (u32)_o_0[2];
  break;
  }
  return 1;
}

INLINE Term spin_pf_fasta_copy_go(Env e, THR Term* o, Term r0, u32 r1, u32 r2, Term r3, Term r4, u32 r5) {
  Term _n_0 = r0;
  u32 _i_0 = r1;
  u32 _j_0 = r2;
  Term _dst_0 = r3;
  Term _r_0 = r4;
  u32 _r_1 = r5;
  WL_SPIN
    if (_n_0 == 0) {
      o[0] = _r_0;
      o[1] = _dst_0;
    } else {
      Term _p_0 = (_n_0 - 1);
      Term _at_0 = blk_loc(e.mem, _dst_0);
      Term _at_1 = blk_at(_dst_0, _j_0, 0);
      u32 _c_0 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
      blk_write(e.mem, 0, _at_0, _at_1 + 0, _r_1);
      Term _at_2 = blk_loc(e.mem, _r_0);
      Term _at_3 = blk_at(_r_0, U32_BIN(_i_0, +, 1ull), 0);
      u32 _c_1 = blk_read(e.mem, 0, _at_2, _at_3 + 0);
      r0 = _p_0;
      r1 = U32_BIN(_i_0, +, 1ull);
      r2 = U32_BIN(_j_0, +, 1ull);
      r3 = _dst_0;
      r4 = _r_0;
      r5 = _c_1;
      _n_0 = r0;
      _i_0 = r1;
      _j_0 = r2;
      _dst_0 = r3;
      _r_0 = r4;
      _r_1 = r5;
      WL_AGAIN(spin_pf_fasta_copy_go);
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_ht_records(Env e, THR Term* o, u32 r0, u32 r1, Term r2) {
  u32 _t_0 = r0;
  u32 _t_1 = r1;
  Term _t_2 = r2;
  for (;;) {
    Term _o_0[1];
    if (spin_pf_core_shl(e, _o_0, 1ull, _t_0) == 0) {
      return 0;
    }
    Term _o_1[1];
    if (spin_U32_max(e, _o_1, _t_1, 1ull) == 0) {
      return 0;
    }
    Term _o_2[1];
    if (spin_pf_core_arr_new(e, _o_2, (1ull >= 32 ? 0 : U32_BIN((u32)_o_1[0], <<, 1ull))) == 0) {
      return 0;
    }
    Term _o_3[4];
    if (spin_pf_core_hx_go(e, _o_3, ((u64)((u32)_o_0[0])), _t_2, _o_2[0], 0ull, 0ull) == 0) {
      return 0;
    }
    Term _o_4[1];
    if (spin_pf_core_hx_e(e, _o_4, _o_3[0], _o_3[1], (u32)_o_3[2], (u32)_o_3[3]) == 0) {
      return 0;
    }
    o[0] = _o_4[0];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_rx_sort(Env e, THR Term* o, u32 r0, Term r1) {
  u32 _m_0 = r0;
  Term _e_0 = r1;
  for (;;) {
    Term _o_0[1];
    if (spin_U32_max(e, _o_0, _m_0, 1ull) == 0) {
      return 0;
    }
    Term _o_1[1];
    if (spin_pf_core_arr_new(e, _o_1, (1ull >= 32 ? 0 : U32_BIN((u32)_o_0[0], <<, 1ull))) == 0) {
      return 0;
    }
    Term _o_2[2];
    if (spin_pf_core_rx_pass(e, _o_2, _m_0, 0ull, _e_0, _o_1[0]) == 0) {
      return 0;
    }
    Term _o_3[2];
    if (spin_pf_core_rx_pass(e, _o_3, _m_0, 11ull, _o_2[0], _o_2[1]) == 0) {
      return 0;
    }
    Term _o_4[2];
    if (spin_pf_core_rx_pass(e, _o_4, _m_0, 22ull, _o_3[0], _o_3[1]) == 0) {
      return 0;
    }
    Term _o_5[1];
    if (spin_pf_core_ef_e(e, _o_5, _o_4[0], _o_4[1]) == 0) {
      return 0;
    }
    o[0] = _o_5[0];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_block_sorted(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, Term r4, Term r5, u32 r6, u32 r7, u32 r8, u32 r9, u32 r10, u32 r11) {
  u32 _r0_0 = r0;
  u32 _r1_0 = r1;
  u32 _m_0 = r2;
  u32 _n_0 = r3;
  Term _e_0 = r4;
  Term _uc_0 = r5;
  u32 _p_0 = r6;
  u32 _p_1 = r7;
  u32 _p_2 = r8;
  u32 _p_3 = r9;
  u32 _p_4 = r10;
  u32 _p_5 = r11;
  for (;;) {
    Term _a_0 = U32_BIN(_r1_0, -, _r0_0);
    Term _o_0[5];
    if (spin_pf_core_fo_go(e, _o_0, ((u64)(_a_0)), _r0_0, _n_0, _p_0, _p_1, _p_2, _p_3, _p_4, _p_5, _e_0, _uc_0, term_pak(CID_Nil, 0), _r1_0, _m_0) == 0) {
      return 0;
    }
    Term _o_1[1];
    if (spin_pf_core_fo_rows(e, _o_1, _o_0[0], _o_0[1], _o_0[2], (u32)_o_0[3], (u32)_o_0[4]) == 0) {
      return 0;
    }
    o[0] = _o_1[0];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_group_task(Env e, THR Term* o, u32 r0, Term r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, u32 r9) {
  u32 _m_0 = r0;
  Term _bs_0 = r1;
  u32 _n_0 = r2;
  u32 _nr_0 = r3;
  u32 _rb_0 = r4;
  u32 _rb_1 = r5;
  u32 _rb_2 = r6;
  u32 _rb_3 = r7;
  u32 _rb_4 = r8;
  u32 _lb_0 = r9;
  for (;;) {
    Term _o_0[1];
    if (spin_pf_core_arr_new(e, _o_0, (2ull >= 32 ? 0 : U32_BIN(_m_0, <<, 2ull))) == 0) {
      return 0;
    }
    Term _o_1[2];
    if (spin_pf_core_gather(e, _o_1, _bs_0, _o_0[0], 0ull) == 0) {
      return 0;
    }
    Term _o_2[2];
    if (spin_pf_core_gt_gathered(e, _o_2, _m_0, _n_0, _nr_0, _rb_0, _rb_1, _rb_2, _rb_3, _rb_4, _lb_0, _o_1[0], (u32)_o_1[1]) == 0) {
      return 0;
    }
    o[0] = _o_2[0];
    o[1] = _o_2[1];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_got_join(Env e, THR Term* o, Term r0, Term r1) {
  Term _a_0 = r0;
  Term _b_0 = r1;
  for (;;) {
    u64 _nd_0 = heap_alloc(e, 1);
    e.mem[_nd_0 + 0] = _a_0;
    e.mem[_nd_0 + 1] = _b_0;
    o[0] = term_ctr(CID_pf_core_GONode, _nd_0);
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_arr_add(Env e, THR Term* o, u32 r0, Term r1, Term r2) {
  u32 _n_0 = r0;
  Term _src_0 = r1;
  Term _dst_0 = r2;
  for (;;) {
    Term _o_0[3];
    if (spin_pf_core_ad_go(e, _o_0, ((u64)(_n_0)), _src_0, _dst_0, 0ull) == 0) {
      return 0;
    }
    Term _o_1[1];
    if (spin_pf_core_ad_fin(e, _o_1, _o_0[0], _o_0[1], (u32)_o_0[2]) == 0) {
      return 0;
    }
    o[0] = _o_1[0];
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_shr(Env e, THR Term* o, u32 r0, u32 r1) {
  u32 _x_0 = r0;
  u32 _s_0 = r1;
  for (;;) {
    Term _a_0 = ((u64)(_s_0));
    o[0] = (_a_0 >= 32 ? 0 : U32_BIN(_x_0, >>, _a_0));
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_shl(Env e, THR Term* o, u32 r0, u32 r1) {
  u32 _x_0 = r0;
  u32 _s_0 = r1;
  for (;;) {
    Term _a_0 = ((u64)(_s_0));
    o[0] = (_a_0 >= 32 ? 0 : U32_BIN(_x_0, <<, _a_0));
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_w2sel(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4) {
  u32 _c_0 = r0;
  u32 _a_0 = r1;
  u32 _a_1 = r2;
  u32 _b_0 = r3;
  u32 _b_1 = r4;
  for (;;) {
    if (_c_0 == 1) {
      o[0] = _a_0;
      o[1] = _a_1;
    } else {
      o[0] = _b_0;
      o[1] = _b_1;
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_fasta_class_of(Env e, THR Term* o, u32 r0) {
  u32 _b_0 = r0;
  for (;;) {
    u32 _u_0 = U32_BIN(_b_0, &, 223ull);
    Term _a_0 = U32_BIN(_b_0, ==, 10ull);
    Term _a_1 = U32_BIN(_b_0, ==, 13ull);
    Term _a_2 = U32_BIN(_u_0, ==, 84ull);
    Term _a_3 = U32_BIN(_u_0, ==, 85ull);
    Term _o_0[1];
    if (spin_pf_fasta_sel(e, _o_0, ((_a_2) | (_a_3)), 3ull, 4ull) == 0) {
      return 0;
    }
    Term _o_1[1];
    if (spin_pf_fasta_sel(e, _o_1, U32_BIN(_u_0, ==, 71ull), 2ull, (u32)_o_0[0]) == 0) {
      return 0;
    }
    Term _o_2[1];
    if (spin_pf_fasta_sel(e, _o_2, U32_BIN(_u_0, ==, 67ull), 1ull, (u32)_o_1[0]) == 0) {
      return 0;
    }
    Term _o_3[1];
    if (spin_pf_fasta_sel(e, _o_3, U32_BIN(_u_0, ==, 65ull), 0ull, (u32)_o_2[0]) == 0) {
      return 0;
    }
    Term _o_4[1];
    if (spin_pf_fasta_sel(e, _o_4, ((_a_0) | (_a_1)), 5ull, (u32)_o_3[0]) == 0) {
      return 0;
    }
    Term _o_5[1];
    if (spin_pf_fasta_sel(e, _o_5, U32_BIN(_b_0, ==, 62ull), 6ull, (u32)_o_4[0]) == 0) {
      return 0;
    }
    o[0] = (u32)_o_5[0];
  break;
  }
  return 1;
}

INLINE Term spin_pf_fasta_step_seq(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, Term r5, Term r6, u32 r7, u32 r8, u32 r9, Term r10, u32 r11, u32 r12, Term r13, Term r14, u32 r15) {
  u32 _lt4_0 = r0;
  u32 _is4_0 = r1;
  u32 _is6_0 = r2;
  u32 _c_0 = r3;
  u32 _s_0 = r4;
  Term _s_1 = r5;
  Term _s_2 = r6;
  u32 _s_3 = r7;
  u32 _s_4 = r8;
  u32 _s_5 = r9;
  Term _s_6 = r10;
  u32 _s_7 = r11;
  u32 _s_8 = r12;
  Term _s_9 = r13;
  Term _s_10 = r14;
  u32 _s_11 = r15;
  for (;;) {
    if (_lt4_0 == 1) {
      Term _o_0[12];
      if (spin_pf_fasta_push_base(e, _o_0, _c_0, _s_0, _s_1, _s_2, _s_3, _s_4, _s_5, _s_6, _s_7, _s_8, _s_9, _s_10, _s_11) == 0) {
        return 0;
      }
      o[0] = (u32)_o_0[0];
      o[1] = _o_0[1];
      o[2] = _o_0[2];
      o[3] = (u32)_o_0[3];
      o[4] = (u32)_o_0[4];
      o[5] = (u32)_o_0[5];
      o[6] = _o_0[6];
      o[7] = (u32)_o_0[7];
      o[8] = (u32)_o_0[8];
      o[9] = _o_0[9];
      o[10] = _o_0[10];
      o[11] = (u32)_o_0[11];
    } else {
      if (_is4_0 == 1) {
        Term _o_1[12];
        if (spin_pf_fasta_seg_close(e, _o_1, _s_0, _s_1, _s_2, _s_3, _s_4, _s_5, _s_6, _s_7, _s_8, _s_9, _s_10, _s_11) == 0) {
          return 0;
        }
        Term _o_2[12];
        if (spin_pf_fasta_bump_len(e, _o_2, (u32)_o_1[0], _o_1[1], _o_1[2], (u32)_o_1[3], (u32)_o_1[4], (u32)_o_1[5], _o_1[6], (u32)_o_1[7], (u32)_o_1[8], _o_1[9], _o_1[10], (u32)_o_1[11]) == 0) {
          return 0;
        }
        o[0] = (u32)_o_2[0];
        o[1] = _o_2[1];
        o[2] = _o_2[2];
        o[3] = (u32)_o_2[3];
        o[4] = (u32)_o_2[4];
        o[5] = (u32)_o_2[5];
        o[6] = _o_2[6];
        o[7] = (u32)_o_2[7];
        o[8] = (u32)_o_2[8];
        o[9] = _o_2[9];
        o[10] = _o_2[10];
        o[11] = (u32)_o_2[11];
      } else {
        if (_is6_0 == 1) {
          Term _o_3[12];
          if (spin_pf_fasta_finish(e, _o_3, _s_0, _s_1, _s_2, _s_3, _s_4, _s_5, _s_6, _s_7, _s_8, _s_9, _s_10, _s_11) == 0) {
            return 0;
          }
          Term _o_4[12];
          if (spin_pf_fasta_set_mode(e, _o_4, 1ull, (u32)_o_3[0], _o_3[1], _o_3[2], (u32)_o_3[3], (u32)_o_3[4], (u32)_o_3[5], _o_3[6], (u32)_o_3[7], (u32)_o_3[8], _o_3[9], _o_3[10], (u32)_o_3[11]) == 0) {
            return 0;
          }
          o[0] = (u32)_o_4[0];
          o[1] = _o_4[1];
          o[2] = _o_4[2];
          o[3] = (u32)_o_4[3];
          o[4] = (u32)_o_4[4];
          o[5] = (u32)_o_4[5];
          o[6] = _o_4[6];
          o[7] = (u32)_o_4[7];
          o[8] = (u32)_o_4[8];
          o[9] = _o_4[9];
          o[10] = _o_4[10];
          o[11] = (u32)_o_4[11];
        } else {
          o[0] = _s_0;
          o[1] = _s_1;
          o[2] = _s_2;
          o[3] = _s_3;
          o[4] = _s_4;
          o[5] = _s_5;
          o[6] = _s_6;
          o[7] = _s_7;
          o[8] = _s_8;
          o[9] = _s_9;
          o[10] = _s_10;
          o[11] = _s_11;
        }
      }
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_fasta_step_name(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, Term r4, Term r5, u32 r6, u32 r7, u32 r8, Term r9, u32 r10, u32 r11, Term r12, Term r13, u32 r14) {
  u32 _nl_0 = r0;
  u32 _sp_0 = r1;
  u32 _b_0 = r2;
  u32 _s_0 = r3;
  Term _s_1 = r4;
  Term _s_2 = r5;
  u32 _s_3 = r6;
  u32 _s_4 = r7;
  u32 _s_5 = r8;
  Term _s_6 = r9;
  u32 _s_7 = r10;
  u32 _s_8 = r11;
  Term _s_9 = r12;
  Term _s_10 = r13;
  u32 _s_11 = r14;
  for (;;) {
    if (_nl_0 == 1) {
      Term _o_0[12];
      if (spin_pf_fasta_name_end(e, _o_0, _s_0, _s_1, _s_2, _s_3, _s_4, _s_5, _s_6, _s_7, _s_8, _s_9, _s_10, _s_11) == 0) {
        return 0;
      }
      o[0] = (u32)_o_0[0];
      o[1] = _o_0[1];
      o[2] = _o_0[2];
      o[3] = (u32)_o_0[3];
      o[4] = (u32)_o_0[4];
      o[5] = (u32)_o_0[5];
      o[6] = _o_0[6];
      o[7] = (u32)_o_0[7];
      o[8] = (u32)_o_0[8];
      o[9] = _o_0[9];
      o[10] = _o_0[10];
      o[11] = (u32)_o_0[11];
    } else {
      if (_sp_0 == 1) {
        Term _o_1[12];
        if (spin_pf_fasta_set_mode(e, _o_1, 2ull, _s_0, _s_1, _s_2, _s_3, _s_4, _s_5, _s_6, _s_7, _s_8, _s_9, _s_10, _s_11) == 0) {
          return 0;
        }
        o[0] = (u32)_o_1[0];
        o[1] = _o_1[1];
        o[2] = _o_1[2];
        o[3] = (u32)_o_1[3];
        o[4] = (u32)_o_1[4];
        o[5] = (u32)_o_1[5];
        o[6] = _o_1[6];
        o[7] = (u32)_o_1[7];
        o[8] = (u32)_o_1[8];
        o[9] = _o_1[9];
        o[10] = _o_1[10];
        o[11] = (u32)_o_1[11];
      } else {
        Term _o_2[12];
        if (spin_pf_fasta_name_push(e, _o_2, _b_0, _s_0, _s_1, _s_2, _s_3, _s_4, _s_5, _s_6, _s_7, _s_8, _s_9, _s_10, _s_11) == 0) {
          return 0;
        }
        o[0] = (u32)_o_2[0];
        o[1] = _o_2[1];
        o[2] = _o_2[2];
        o[3] = (u32)_o_2[3];
        o[4] = (u32)_o_2[4];
        o[5] = (u32)_o_2[5];
        o[6] = _o_2[6];
        o[7] = (u32)_o_2[7];
        o[8] = (u32)_o_2[8];
        o[9] = _o_2[9];
        o[10] = _o_2[10];
        o[11] = (u32)_o_2[11];
      }
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_fasta_step_if(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, Term r3, Term r4, u32 r5, u32 r6, u32 r7, Term r8, u32 r9, u32 r10, Term r11, Term r12, u32 r13) {
  u32 _c_0 = r0;
  u32 _m_0 = r1;
  u32 _s_0 = r2;
  Term _s_1 = r3;
  Term _s_2 = r4;
  u32 _s_3 = r5;
  u32 _s_4 = r6;
  u32 _s_5 = r7;
  Term _s_6 = r8;
  u32 _s_7 = r9;
  u32 _s_8 = r10;
  Term _s_9 = r11;
  Term _s_10 = r12;
  u32 _s_11 = r13;
  for (;;) {
    if (_c_0 == 1) {
      Term _o_0[12];
      if (spin_pf_fasta_set_mode(e, _o_0, _m_0, _s_0, _s_1, _s_2, _s_3, _s_4, _s_5, _s_6, _s_7, _s_8, _s_9, _s_10, _s_11) == 0) {
        return 0;
      }
      o[0] = (u32)_o_0[0];
      o[1] = _o_0[1];
      o[2] = _o_0[2];
      o[3] = (u32)_o_0[3];
      o[4] = (u32)_o_0[4];
      o[5] = (u32)_o_0[5];
      o[6] = _o_0[6];
      o[7] = (u32)_o_0[7];
      o[8] = (u32)_o_0[8];
      o[9] = _o_0[9];
      o[10] = _o_0[10];
      o[11] = (u32)_o_0[11];
    } else {
      o[0] = _s_0;
      o[1] = _s_1;
      o[2] = _s_2;
      o[3] = _s_3;
      o[4] = _s_4;
      o[5] = _s_5;
      o[6] = _s_6;
      o[7] = _s_7;
      o[8] = _s_8;
      o[9] = _s_9;
      o[10] = _s_10;
      o[11] = _s_11;
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_fasta_splits(Env e, THR Term* o, Term r0, u32 r1, u32 r2, u32 r3, u32 r4) {
  Term _xs_0 = r0;
  u32 _prev_0 = r1;
  u32 _i_0 = r2;
  u32 _f_0 = r3;
  u32 _l_0 = r4;
  WL_SPIN
    if (term_aux(_xs_0) == CID_Nil) {
      o[0] = _f_0;
      o[1] = _l_0;
      o[2] = _i_0;
    } else {
      u64 _sp_0 = term_peek(e.mem, _xs_0);
      Term _f_1 = e.mem[_sp_0 + 0];
      Term _f_2 = e.mem[_sp_0 + 1];
      Term _o_0[1];
      if (spin_Bool_and(e, _o_0, U32_BIN(_f_1, ==, 62ull), U32_BIN(_prev_0, ==, 10ull)) == 0) {
        return 0;
      }
      Term _o_1[1];
      if (spin_Bool_and(e, _o_1, (u32)_o_0[0], U32_BIN(_i_0, >, 0ull)) == 0) {
        return 0;
      }
      Term _o_2[1];
      if (spin_Bool_and(e, _o_2, (u32)_o_1[0], U32_BIN(_f_0, ==, 0ull)) == 0) {
        return 0;
      }
      Term _o_3[1];
      if (spin_pf_fasta_sel(e, _o_3, (u32)_o_2[0], _i_0, _f_0) == 0) {
        return 0;
      }
      Term _o_4[1];
      if (spin_pf_fasta_sel(e, _o_4, (u32)_o_1[0], _i_0, _l_0) == 0) {
        return 0;
      }
      r0 = _f_2;
      r1 = _f_1;
      r2 = U32_BIN(_i_0, +, 1ull);
      r3 = (u32)_o_3[0];
      r4 = (u32)_o_4[0];
      _xs_0 = r0;
      _prev_0 = r1;
      _i_0 = r2;
      _f_0 = r3;
      _l_0 = r4;
      WL_AGAIN(spin_pf_fasta_splits);
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_cs_r(Env e, THR Term* o, u32 r0, Term r1, u32 r2, Term r3, u32 r4) {
  u32 _q_0 = r0;
  Term _cur_0 = r1;
  u32 _acc_0 = r2;
  Term _r_0 = r3;
  u32 _r_1 = r4;
  for (;;) {
    Term _at_0 = blk_loc(e.mem, _cur_0);
    Term _at_1 = blk_at(_cur_0, _q_0, 0);
    u32 _c_0 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
    blk_write(e.mem, 0, _at_0, _at_1 + 0, _acc_0);
    Term _a_0 = U32_BIN(_r_1, *, 3ull);
    o[0] = _r_0;
    o[1] = _cur_0;
    o[2] = U32_BIN(_acc_0, +, _a_0);
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_sw_go(Env e, THR Term* o, Term r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, u32 r9, u32 r10, u32 r11, u32 r12, u32 r13, u32 r14, Term r15, Term r16, Term r17, Term r18, u32 r19) {
  Term _n_0 = r0;
  u32 _mode_0 = r1;
  u32 _c_0 = r2;
  u32 _c_1 = r3;
  u32 _c_2 = r4;
  u32 _c_3 = r5;
  u32 _c_4 = r6;
  u32 _c_5 = r7;
  u32 _c_6 = r8;
  u32 _c_7 = r9;
  u32 _c_8 = r10;
  u32 _c_9 = r11;
  u32 _c_10 = r12;
  u32 _c_11 = r13;
  u32 _c_12 = r14;
  Term _st_0 = r15;
  Term _st_1 = r16;
  Term _st_2 = r17;
  Term _st_3 = r18;
  u32 _st_4 = r19;
  WL_SPIN
    if (_n_0 == 0) {
      o[0] = _st_0;
      o[1] = _st_1;
      o[2] = _st_2;
      o[3] = _st_3;
      o[4] = _st_4;
    } else {
      Term _p_0 = (_n_0 - 1);
      Term _o_0[5];
      if (spin_pf_core_sw_step(e, _o_0, _mode_0, _c_0, _c_1, _c_2, _c_3, _c_4, _c_5, _c_6, _c_7, _c_8, _c_9, _c_10, _c_11, _c_12, _st_0, _st_1, _st_2, _st_3, _st_4) == 0) {
        return 0;
      }
      r0 = _p_0;
      r1 = _mode_0;
      r2 = _c_0;
      r3 = _c_1;
      r4 = _c_2;
      r5 = _c_3;
      r6 = _c_4;
      r7 = _c_5;
      r8 = _c_6;
      r9 = _c_7;
      r10 = _c_8;
      r11 = _c_9;
      r12 = _c_10;
      r13 = _c_11;
      r14 = _c_12;
      r15 = _o_0[0];
      r16 = _o_0[1];
      r17 = _o_0[2];
      r18 = _o_0[3];
      r19 = (u32)_o_0[4];
      _n_0 = r0;
      _mode_0 = r1;
      _c_0 = r2;
      _c_1 = r3;
      _c_2 = r4;
      _c_3 = r5;
      _c_4 = r6;
      _c_5 = r7;
      _c_6 = r8;
      _c_7 = r9;
      _c_8 = r10;
      _c_9 = r11;
      _c_10 = r12;
      _c_11 = r13;
      _c_12 = r14;
      _st_0 = r15;
      _st_1 = r16;
      _st_2 = r17;
      _st_3 = r18;
      _st_4 = r19;
      WL_AGAIN(spin_pf_core_sw_go);
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_leaf_filled(Env e, THR Term* o, u32 r0, u32 r1, Term r2, u32 r3, Term r4, Term r5, Term r6, Term r7, u32 r8) {
  u32 _idx_0 = r0;
  u32 _ns_0 = r1;
  Term _cnt_0 = r2;
  u32 _nq_0 = r3;
  Term _st_0 = r4;
  Term _st_1 = r5;
  Term _st_2 = r6;
  Term _st_3 = r7;
  u32 _st_4 = r8;
  for (;;) {
    term_sink(e, _st_0);
    Term _o_0[1];
    if (spin_pf_core_sl_rev(e, _o_0, _st_1, term_pak(CID_pf_core_SLNil, 0)) == 0) {
      return 0;
    }
    u64 _nd_0 = heap_alloc(e, 2);
    e.mem[_nd_0 + 0] = _idx_0;
    e.mem[_nd_0 + 1] = _ns_0;
    e.mem[_nd_0 + 2] = _o_0[0];
    e.mem[_nd_0 + 3] = _cnt_0;
    Term _o_1[5];
    if (spin_pf_core_split_go(e, _o_1, ((u64)(_nq_0)), _idx_0, 3ull, 0ull, 0ull, _st_2, _st_3, term_pak(CID_pf_core_BNil, 0)) == 0) {
      return 0;
    }
    Term _o_2[1];
    if (spin_pf_core_split_fin(e, _o_2, (u32)_o_1[0], (u32)_o_1[1], _o_1[2], _o_1[3], _o_1[4]) == 0) {
      return 0;
    }
    u64 _nd_1 = heap_alloc(e, 0);
    e.mem[_nd_1 + 0] = _o_2[0];
    o[0] = term_ctr(CID_pf_core_STLeaf, _nd_0);
    o[1] = term_ctr(CID_pf_core_BTLeaf, _nd_1);
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_sw_step(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, u32 r9, u32 r10, u32 r11, u32 r12, u32 r13, Term r14, Term r15, Term r16, Term r17, u32 r18) {
  u32 _mode_0 = r0;
  u32 _c_0 = r1;
  u32 _c_1 = r2;
  u32 _c_2 = r3;
  u32 _c_3 = r4;
  u32 _c_4 = r5;
  u32 _c_5 = r6;
  u32 _c_6 = r7;
  u32 _c_7 = r8;
  u32 _c_8 = r9;
  u32 _c_9 = r10;
  u32 _c_10 = r11;
  u32 _c_11 = r12;
  u32 _c_12 = r13;
  Term _st_0 = r14;
  Term _st_1 = r15;
  Term _st_2 = r16;
  Term _st_3 = r17;
  u32 _st_4 = r18;
  for (;;) {
    if (term_aux(_st_0) == CID_pf_core_SLNil) {
      o[0] = term_pak(CID_pf_core_SLNil, 0);
      o[1] = _st_1;
      o[2] = _st_2;
      o[3] = _st_3;
      o[4] = _st_4;
    } else {
      u64 _sp_0 = term_loc(_st_0);
      Term _f_0 = e.mem[_sp_0 + 0];
      Term _f_1 = e.mem[_sp_0 + 1];
      Term _f_2 = e.mem[_sp_0 + 2];
      Term _o_0[4];
      if (spin_pf_core_ext_segs(e, _o_0, _f_1, _mode_0, _c_0, _c_1, _c_2, _c_3, _c_4, _c_5, _c_6, _c_7, _c_8, _c_9, _c_10, _c_11, _c_12, _f_0, _st_2, _st_3, _st_4) == 0) {
        return 0;
      }
      Term _o_1[5];
      if (spin_pf_core_sw_done(e, _o_1, _f_1, _f_2, _st_1, _o_0[0], _o_0[1], _o_0[2], (u32)_o_0[3]) == 0) {
        return 0;
      }
      o[0] = _o_1[0];
      o[1] = _o_1[1];
      o[2] = _o_1[2];
      o[3] = _o_1[3];
      o[4] = (u32)_o_1[4];
      heap_free(e, 2, _sp_0);
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_sel_sel_copied(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, Term r3, Term r4, Term r5) {
  u32 _n_0 = r0;
  u32 _total_0 = r1;
  u32 _nmax_0 = r2;
  Term _rows_0 = r3;
  Term _r_0 = r4;
  Term _r_1 = r5;
  for (;;) {
    Term _o_0[1];
    if (spin_pf_core_arr_new(e, _o_0, (2ull >= 32 ? 0 : U32_BIN(_total_0, <<, 2ull))) == 0) {
      return 0;
    }
    Term _o_1[2];
    if (spin_pf_sel_sc_rows(e, _o_1, _rows_0, 0ull, _r_1, _o_0[0]) == 0) {
      return 0;
    }
    Term _o_2[1];
    if (spin_pf_sel_sel_scattered(e, _o_2, _n_0, _nmax_0, _r_0, _o_1[0], _o_1[1]) == 0) {
      return 0;
    }
    o[0] = _o_2[0];
  break;
  }
  return 1;
}

INLINE Term spin_pf_sel_cnt_row(Env e, THR Term* o, Term r0, u32 r1, Term r2) {
  Term _xs_0 = r0;
  u32 _b_0 = r1;
  Term _cnt_0 = r2;
  WL_SPIN
    if (term_aux(_xs_0) == CID_Con) {
      u64 _sp_0 = term_peek(e.mem, _xs_0);
      Term _f_0 = e.mem[_sp_0 + 0];
      Term _f_1 = e.mem[_sp_0 + 1];
      if (term_aux(_f_1) == CID_Con) {
        u64 _sp_1 = term_peek(e.mem, _f_1);
        Term _f_2 = e.mem[_sp_1 + 0];
        Term _f_3 = e.mem[_sp_1 + 1];
        if (term_aux(_f_3) == CID_Con) {
          u64 _sp_2 = term_peek(e.mem, _f_3);
          Term _f_4 = e.mem[_sp_2 + 0];
          Term _f_5 = e.mem[_sp_2 + 1];
          if (term_aux(_f_5) == CID_Con) {
            u64 _sp_3 = term_peek(e.mem, _f_5);
            Term _f_6 = e.mem[_sp_3 + 0];
            Term _f_7 = e.mem[_sp_3 + 1];
            Term _o_0[1];
            if (spin_pf_core_bump(e, _o_0, U32_BIN(_b_0, +, 1ull), 1ull, _cnt_0) == 0) {
              return 0;
            }
            Term _o_1[1];
            if (spin_pf_core_bump(e, _o_1, U32_BIN(_f_0, +, 1ull), 1ull, _o_0[0]) == 0) {
              return 0;
            }
            r0 = _f_7;
            r1 = _b_0;
            r2 = _o_1[0];
            _xs_0 = r0;
            _b_0 = r1;
            _cnt_0 = r2;
            WL_AGAIN(spin_pf_sel_cnt_row);
          } else {
            o[0] = _cnt_0;
          }
        } else {
          o[0] = _cnt_0;
        }
      } else {
        o[0] = _cnt_0;
      }
    } else {
      o[0] = _cnt_0;
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_pf_go(Env e, THR Term* o, Term r0, Term r1, u32 r2, u32 r3) {
  Term _n_0 = r0;
  Term _st_0 = r1;
  u32 _st_1 = r2;
  u32 _st_2 = r3;
  WL_SPIN
    if (_n_0 == 0) {
      o[0] = _st_0;
      o[1] = _st_1;
      o[2] = _st_2;
    } else {
      Term _p_0 = (_n_0 - 1);
      Term _o_0[3];
      if (spin_pf_core_pf_step(e, _o_0, _st_0, _st_1, _st_2) == 0) {
        return 0;
      }
      r0 = _p_0;
      r1 = _o_0[0];
      r2 = (u32)_o_0[1];
      r3 = (u32)_o_0[2];
      _n_0 = r0;
      _st_0 = r1;
      _st_1 = r2;
      _st_2 = r3;
      WL_AGAIN(spin_pf_core_pf_go);
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_pf_fin(Env e, THR Term* o, Term r0, u32 r1, u32 r2) {
  Term _st_0 = r0;
  u32 _st_1 = r1;
  u32 _st_2 = r2;
  for (;;) {
    o[0] = _st_0;
  break;
  }
  return 1;
}

INLINE Term spin_put(Env e, THR Term* o, Term r0, Term r1) {
  Term _f_0 = r0;
  Term _bs_0 = r1;
  for (;;) {
    u64 _nd_0 = heap_alloc(e, 1);
    e.mem[_nd_0 + 0] = _f_0;
    e.mem[_nd_0 + 1] = _bs_0;
    o[0] = term_clo(FID_spin_put_c0, _nd_0);
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_block_rows(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, Term r5, Term r6, u32 r7, u32 r8, u32 r9, u32 r10, u32 r11, u32 r12) {
  u32 _r0_0 = r0;
  u32 _r1_0 = r1;
  u32 _n_0 = r2;
  u32 _t_0 = r3;
  u32 _t_1 = r4;
  Term _t_2 = r5;
  Term _uc_0 = r6;
  u32 _p_0 = r7;
  u32 _p_1 = r8;
  u32 _p_2 = r9;
  u32 _p_3 = r10;
  u32 _p_4 = r11;
  u32 _p_5 = r12;
  for (;;) {
    Term _o_0[1];
    if (spin_pf_core_ht_records(e, _o_0, _t_0, _t_1, _t_2) == 0) {
      return 0;
    }
    Term _o_1[1];
    if (spin_pf_core_rx_sort(e, _o_1, _t_1, _o_0[0]) == 0) {
      return 0;
    }
    Term _o_2[1];
    if (spin_pf_core_block_sorted(e, _o_2, _r0_0, _r1_0, _t_1, _n_0, _o_1[0], _uc_0, _p_0, _p_1, _p_2, _p_3, _p_4, _p_5) == 0) {
      return 0;
    }
    o[0] = _o_2[0];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_rt_join(Env e, THR Term* o, Term r0, Term r1) {
  Term _a_0 = r0;
  Term _b_0 = r1;
  for (;;) {
    u64 _nd_0 = heap_alloc(e, 1);
    e.mem[_nd_0 + 0] = _a_0;
    e.mem[_nd_0 + 1] = _b_0;
    o[0] = term_ctr(CID_pf_core_RTNode, _nd_0);
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_ds_digit_k(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, Term r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8) {
  u32 _ise_0 = r0;
  u32 _d_0 = r1;
  u32 _st_0 = r2;
  Term _digits_0 = r3;
  u32 _nfrac_0 = r4;
  u32 _eneg_0 = r5;
  u32 _ex_0 = r6;
  u32 _ok_0 = r7;
  u32 _seen_0 = r8;
  for (;;) {
    if (_ise_0 == 1) {
      Term _a_0 = U32_BIN(_ex_0, *, 10ull);
      o[0] = 3ull;
      o[1] = _digits_0;
      o[2] = _nfrac_0;
      o[3] = _eneg_0;
      o[4] = U32_BIN(_a_0, +, _d_0);
      o[5] = _ok_0;
      o[6] = _seen_0;
    } else {
      u64 _nd_0 = heap_alloc(e, 1);
      e.mem[_nd_0 + 0] = rfc_seal(e, _d_0);
      e.mem[_nd_0 + 1] = rfc_seal(e, _digits_0);
      Term _o_0[1];
      if (spin_pf_num_b2u(e, _o_0, U32_BIN(_st_0, ==, 1ull)) == 0) {
        return 0;
      }
      o[0] = _st_0;
      o[1] = term_ctr(CID_Con, _nd_0);
      o[2] = U32_BIN(_nfrac_0, +, (u32)_o_0[0]);
      o[3] = _eneg_0;
      o[4] = _ex_0;
      o[5] = _ok_0;
      o[6] = 1;
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_w3shl1(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3) {
  u32 _q_0 = r0;
  u32 _q_1 = r1;
  u32 _q_2 = r2;
  u32 _bit_0 = r3;
  for (;;) {
    Term _a_0 = (1ull >= 32 ? 0 : U32_BIN(_q_0, <<, 1ull));
    Term _a_1 = (31ull >= 32 ? 0 : U32_BIN(_q_1, >>, 31ull));
    Term _a_2 = (1ull >= 32 ? 0 : U32_BIN(_q_1, <<, 1ull));
    Term _a_3 = (31ull >= 32 ? 0 : U32_BIN(_q_2, >>, 31ull));
    Term _a_4 = (1ull >= 32 ? 0 : U32_BIN(_q_2, <<, 1ull));
    o[0] = U32_BIN(_a_0, |, _a_1);
    o[1] = U32_BIN(_a_2, |, _a_3);
    o[2] = U32_BIN(_a_4, |, _bit_0);
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_shr64(Env e, THR Term* o, u32 r0, u32 r1, u32 r2) {
  u32 _a_0 = r0;
  u32 _a_1 = r1;
  u32 _s_0 = r2;
  for (;;) {
    Term _o_0[1];
    if (spin_pf_num_shr(e, _o_0, _a_0, U32_BIN(_s_0, -, 32ull)) == 0) {
      return 0;
    }
    Term _o_1[1];
    if (spin_pf_num_shr(e, _o_1, _a_0, _s_0) == 0) {
      return 0;
    }
    Term _o_2[1];
    if (spin_pf_num_shr(e, _o_2, _a_1, _s_0) == 0) {
      return 0;
    }
    Term _o_3[1];
    if (spin_pf_num_shl(e, _o_3, _a_0, U32_BIN(32ull, -, _s_0)) == 0) {
      return 0;
    }
    Term _o_4[2];
    if (spin_pf_num_w2sel(e, _o_4, U32_BIN(_s_0, ==, 0ull), _a_0, _a_1, (u32)_o_1[0], U32_BIN((u32)_o_2[0], |, (u32)_o_3[0])) == 0) {
      return 0;
    }
    Term _o_5[2];
    if (spin_pf_num_w2sel(e, _o_5, U32_BIN(_s_0, >=, 32ull), 0ull, (u32)_o_0[0], (u32)_o_4[0], (u32)_o_4[1]) == 0) {
      return 0;
    }
    o[0] = (u32)_o_5[0];
    o[1] = (u32)_o_5[1];
  break;
  }
  return 1;
}

INLINE Term spin_pf_fasta_table_go(Env e, THR Term* o, Term r0, u32 r1, Term r2) {
  Term _n_0 = r0;
  u32 _i_0 = r1;
  Term _t_0 = r2;
  WL_SPIN
    if (_n_0 == 0) {
      o[0] = _t_0;
    } else {
      Term _p_0 = (_n_0 - 1);
      Term _o_0[1];
      if (spin_pf_fasta_class_of(e, _o_0, _i_0) == 0) {
        return 0;
      }
      Term _at_0 = blk_loc(e.mem, _t_0);
      Term _at_1 = blk_at(_t_0, _i_0, 0);
      u32 _c_0 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
      blk_write(e.mem, 0, _at_0, _at_1 + 0, (u32)_o_0[0]);
      r0 = _p_0;
      r1 = U32_BIN(_i_0, +, 1ull);
      r2 = _t_0;
      _n_0 = r0;
      _i_0 = r1;
      _t_0 = r2;
      WL_AGAIN(spin_pf_fasta_table_go);
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_fasta_step_mode(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, Term r6, Term r7, u32 r8, u32 r9, u32 r10, Term r11, u32 r12, u32 r13, Term r14, Term r15, u32 r16) {
  u32 _m3_0 = r0;
  u32 _m1_0 = r1;
  u32 _m2_0 = r2;
  u32 _b_0 = r3;
  u32 _c_0 = r4;
  u32 _s_0 = r5;
  Term _s_1 = r6;
  Term _s_2 = r7;
  u32 _s_3 = r8;
  u32 _s_4 = r9;
  u32 _s_5 = r10;
  Term _s_6 = r11;
  u32 _s_7 = r12;
  u32 _s_8 = r13;
  Term _s_9 = r14;
  Term _s_10 = r15;
  u32 _s_11 = r16;
  for (;;) {
    if (_m3_0 == 1) {
      Term _o_0[12];
      if (spin_pf_fasta_step_seq(e, _o_0, U32_BIN(_c_0, <, 4ull), U32_BIN(_c_0, ==, 4ull), U32_BIN(_c_0, ==, 6ull), _c_0, _s_0, _s_1, _s_2, _s_3, _s_4, _s_5, _s_6, _s_7, _s_8, _s_9, _s_10, _s_11) == 0) {
        return 0;
      }
      o[0] = (u32)_o_0[0];
      o[1] = _o_0[1];
      o[2] = _o_0[2];
      o[3] = (u32)_o_0[3];
      o[4] = (u32)_o_0[4];
      o[5] = (u32)_o_0[5];
      o[6] = _o_0[6];
      o[7] = (u32)_o_0[7];
      o[8] = (u32)_o_0[8];
      o[9] = _o_0[9];
      o[10] = _o_0[10];
      o[11] = (u32)_o_0[11];
    } else {
      if (_m1_0 == 1) {
        Term _o_1[12];
        if (spin_pf_fasta_step_name(e, _o_1, U32_BIN(_b_0, ==, 10ull), U32_BIN(_b_0, ==, 32ull), _b_0, _s_0, _s_1, _s_2, _s_3, _s_4, _s_5, _s_6, _s_7, _s_8, _s_9, _s_10, _s_11) == 0) {
          return 0;
        }
        o[0] = (u32)_o_1[0];
        o[1] = _o_1[1];
        o[2] = _o_1[2];
        o[3] = (u32)_o_1[3];
        o[4] = (u32)_o_1[4];
        o[5] = (u32)_o_1[5];
        o[6] = _o_1[6];
        o[7] = (u32)_o_1[7];
        o[8] = (u32)_o_1[8];
        o[9] = _o_1[9];
        o[10] = _o_1[10];
        o[11] = (u32)_o_1[11];
      } else {
        if (_m2_0 == 1) {
          Term _o_2[12];
          if (spin_pf_fasta_step_if(e, _o_2, U32_BIN(_b_0, ==, 10ull), 3ull, _s_0, _s_1, _s_2, _s_3, _s_4, _s_5, _s_6, _s_7, _s_8, _s_9, _s_10, _s_11) == 0) {
            return 0;
          }
          o[0] = (u32)_o_2[0];
          o[1] = _o_2[1];
          o[2] = _o_2[2];
          o[3] = (u32)_o_2[3];
          o[4] = (u32)_o_2[4];
          o[5] = (u32)_o_2[5];
          o[6] = _o_2[6];
          o[7] = (u32)_o_2[7];
          o[8] = (u32)_o_2[8];
          o[9] = _o_2[9];
          o[10] = _o_2[10];
          o[11] = (u32)_o_2[11];
        } else {
          Term _o_3[12];
          if (spin_pf_fasta_step_if(e, _o_3, U32_BIN(_c_0, ==, 6ull), 1ull, _s_0, _s_1, _s_2, _s_3, _s_4, _s_5, _s_6, _s_7, _s_8, _s_9, _s_10, _s_11) == 0) {
            return 0;
          }
          o[0] = (u32)_o_3[0];
          o[1] = _o_3[1];
          o[2] = _o_3[2];
          o[3] = (u32)_o_3[3];
          o[4] = (u32)_o_3[4];
          o[5] = (u32)_o_3[5];
          o[6] = _o_3[6];
          o[7] = (u32)_o_3[7];
          o[8] = (u32)_o_3[8];
          o[9] = _o_3[9];
          o[10] = _o_3[10];
          o[11] = (u32)_o_3[11];
        }
      }
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_fasta_final_if(Env e, THR Term* o, u32 r0, u32 r1, Term r2, Term r3, u32 r4, u32 r5, u32 r6, Term r7, u32 r8, u32 r9, Term r10, Term r11, u32 r12) {
  u32 _open_0 = r0;
  u32 _s_0 = r1;
  Term _s_1 = r2;
  Term _s_2 = r3;
  u32 _s_3 = r4;
  u32 _s_4 = r5;
  u32 _s_5 = r6;
  Term _s_6 = r7;
  u32 _s_7 = r8;
  u32 _s_8 = r9;
  Term _s_9 = r10;
  Term _s_10 = r11;
  u32 _s_11 = r12;
  for (;;) {
    if (_open_0 == 1) {
      Term _o_0[12];
      if (spin_pf_fasta_finish(e, _o_0, _s_0, _s_1, _s_2, _s_3, _s_4, _s_5, _s_6, _s_7, _s_8, _s_9, _s_10, _s_11) == 0) {
        return 0;
      }
      o[0] = (u32)_o_0[0];
      o[1] = _o_0[1];
      o[2] = _o_0[2];
      o[3] = (u32)_o_0[3];
      o[4] = (u32)_o_0[4];
      o[5] = (u32)_o_0[5];
      o[6] = _o_0[6];
      o[7] = (u32)_o_0[7];
      o[8] = (u32)_o_0[8];
      o[9] = _o_0[9];
      o[10] = _o_0[10];
      o[11] = (u32)_o_0[11];
    } else {
      o[0] = _s_0;
      o[1] = _s_1;
      o[2] = _s_2;
      o[3] = _s_3;
      o[4] = _s_4;
      o[5] = _s_5;
      o[6] = _s_6;
      o[7] = _s_7;
      o[8] = _s_8;
      o[9] = _s_9;
      o[10] = _s_10;
      o[11] = _s_11;
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_fasta_co_join(Env e, THR Term* o, Term r0, Term r1) {
  Term _a_0 = r0;
  Term _b_0 = r1;
  for (;;) {
    u64 _nd_0 = heap_alloc(e, 1);
    e.mem[_nd_0 + 0] = _a_0;
    e.mem[_nd_0 + 1] = _b_0;
    o[0] = term_ctr(CID_pf_fasta_CONode, _nd_0);
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_sl_take(Env e, THR Term* o, Term r0, Term r1, Term r2) {
  Term _n_0 = r0;
  Term _xs_0 = r1;
  Term _acc_0 = r2;
  WL_SPIN
    if (_n_0 == 0) {
      Term _o_0[1];
      if (spin_pf_core_sl_rev(e, _o_0, _acc_0, term_pak(CID_pf_core_SLNil, 0)) == 0) {
        return 0;
      }
      o[0] = _o_0[0];
      o[1] = _xs_0;
    } else {
      Term _p_0 = (_n_0 - 1);
      if (term_aux(_xs_0) == CID_pf_fasta_RawNil) {
        Term _o_1[1];
        if (spin_pf_core_sl_rev(e, _o_1, _acc_0, term_pak(CID_pf_core_SLNil, 0)) == 0) {
          return 0;
        }
        o[0] = _o_1[0];
        o[1] = term_pak(CID_pf_fasta_RawNil, 0);
      } else {
        u64 _sp_0 = term_loc(_xs_0);
        u32 _f_0 = e.mem[_sp_0 + 0];
        Term _f_1 = e.mem[_sp_0 + 1];
        Term _f_2 = e.mem[_sp_0 + 2];
        Term _f_3 = e.mem[_sp_0 + 3];
        u64 _nd_0 = _sp_0;
        e.mem[_nd_0 + 0] = _f_1;
        e.mem[_nd_0 + 1] = _f_2;
        e.mem[_nd_0 + 2] = _acc_0;
        r0 = _p_0;
        r1 = _f_3;
        r2 = term_ctr(CID_pf_core_SLCon, _nd_0);
        _n_0 = r0;
        _xs_0 = r1;
        _acc_0 = r2;
        WL_AGAIN(spin_pf_core_sl_take);
      }
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_leaf_counted(Env e, THR Term* o, u32 r0, u32 r1, Term r2, Term r3, Term r4, Term r5, u32 r6) {
  u32 _idx_0 = r0;
  u32 _ns_0 = r1;
  Term _st_0 = r2;
  Term _st_1 = r3;
  Term _st_2 = r4;
  Term _st_3 = r5;
  u32 _st_4 = r6;
  for (;;) {
    term_sink(e, _st_0);
    term_sink(e, _st_2);
    Term _o_0[1];
    if (spin_pf_core_sl_rev(e, _o_0, _st_1, term_pak(CID_pf_core_SLNil, 0)) == 0) {
      return 0;
    }
    u64 _nd_0 = heap_alloc(e, 2);
    e.mem[_nd_0 + 0] = _idx_0;
    e.mem[_nd_0 + 1] = _ns_0;
    e.mem[_nd_0 + 2] = _o_0[0];
    e.mem[_nd_0 + 3] = _st_3;
    o[0] = term_ctr(CID_pf_core_STLeaf, _nd_0);
    o[1] = term_pak(CID_pf_core_BTNil, 0);
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_cfg_p(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, u32 r9, u32 r10, u32 r11, u32 r12) {
  u32 _c_0 = r0;
  u32 _c_1 = r1;
  u32 _c_2 = r2;
  u32 _c_3 = r3;
  u32 _c_4 = r4;
  u32 _c_5 = r5;
  u32 _c_6 = r6;
  u32 _c_7 = r7;
  u32 _c_8 = r8;
  u32 _c_9 = r9;
  u32 _c_10 = r10;
  u32 _c_11 = r11;
  u32 _c_12 = r12;
  for (;;) {
    o[0] = _c_7;
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_cs_go(Env e, THR Term* o, Term r0, u32 r1, u32 r2, Term r3, Term r4, u32 r5) {
  Term _n_0 = r0;
  u32 _q_0 = r1;
  u32 _base_0 = r2;
  Term _st_0 = r3;
  Term _st_1 = r4;
  u32 _st_2 = r5;
  WL_SPIN
    if (_n_0 == 0) {
      o[0] = _st_0;
      o[1] = _st_1;
      o[2] = _st_2;
    } else {
      Term _p_0 = (_n_0 - 1);
      Term _at_0 = blk_loc(e.mem, _st_0);
      Term _at_1 = blk_at(_st_0, U32_BIN(_base_0, +, _q_0), 0);
      u32 _c_0 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
      Term _o_0[3];
      if (spin_pf_core_cs_r(e, _o_0, _q_0, _st_1, _st_2, _st_0, _c_0) == 0) {
        return 0;
      }
      r0 = _p_0;
      r1 = U32_BIN(_q_0, +, 1ull);
      r2 = _base_0;
      r3 = _o_0[0];
      r4 = _o_0[1];
      r5 = (u32)_o_0[2];
      _n_0 = r0;
      _q_0 = r1;
      _base_0 = r2;
      _st_0 = r3;
      _st_1 = r4;
      _st_2 = r5;
      WL_AGAIN(spin_pf_core_cs_go);
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_leaf_fill(Env e, THR Term* o, u32 r0, u32 r1, Term r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, u32 r9, u32 r10, u32 r11, u32 r12, u32 r13, u32 r14, u32 r15, u32 r16, Term r17, Term r18, u32 r19) {
  u32 _idx_0 = r0;
  u32 _ns_0 = r1;
  Term _ss_0 = r2;
  u32 _c_0 = r3;
  u32 _c_1 = r4;
  u32 _c_2 = r5;
  u32 _c_3 = r6;
  u32 _c_4 = r7;
  u32 _c_5 = r8;
  u32 _c_6 = r9;
  u32 _c_7 = r10;
  u32 _c_8 = r11;
  u32 _c_9 = r12;
  u32 _c_10 = r13;
  u32 _c_11 = r14;
  u32 _c_12 = r15;
  u32 _nq_0 = r16;
  Term _cs_0 = r17;
  Term _cs_1 = r18;
  u32 _cs_2 = r19;
  for (;;) {
    Term _o_0[1];
    if (spin_pf_core_arr_new(e, _o_0, _cs_2) == 0) {
      return 0;
    }
    Term _o_1[5];
    if (spin_pf_core_sw_go(e, _o_1, ((u64)(_ns_0)), 1ull, _c_0, _c_1, _c_2, _c_3, _c_4, _c_5, _c_6, _c_7, _c_8, _c_9, _c_10, _c_11, _c_12, _ss_0, term_pak(CID_pf_core_SLNil, 0), _o_0[0], _cs_1, _idx_0) == 0) {
      return 0;
    }
    Term _o_2[2];
    if (spin_pf_core_leaf_filled(e, _o_2, _idx_0, _ns_0, _cs_0, _nq_0, _o_1[0], _o_1[1], _o_1[2], _o_1[3], (u32)_o_1[4]) == 0) {
      return 0;
    }
    o[0] = _o_2[0];
    o[1] = _o_2[1];
  break;
  }
  return 1;
}

INLINE Term spin_pf_sel_cnt_rows(Env e, THR Term* o, Term r0, u32 r1, Term r2) {
  Term _rows_0 = r0;
  u32 _b_0 = r1;
  Term _cnt_0 = r2;
  WL_SPIN
    if (term_aux(_rows_0) == CID_Nil) {
      o[0] = _cnt_0;
    } else {
      u64 _sp_0 = term_peek(e.mem, _rows_0);
      Term _f_0 = e.mem[_sp_0 + 0];
      Term _f_1 = e.mem[_sp_0 + 1];
      Term _o_0[1];
      if (spin_pf_sel_cnt_row(e, _o_0, _f_0, _b_0, _cnt_0) == 0) {
        return 0;
      }
      r0 = _f_1;
      r1 = U32_BIN(_b_0, +, 1ull);
      r2 = _o_0[0];
      _rows_0 = r0;
      _b_0 = r1;
      _cnt_0 = r2;
      WL_AGAIN(spin_pf_sel_cnt_rows);
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_sel_sel_total(Env e, THR Term* o, u32 r0, u32 r1, Term r2, Term r3, u32 r4) {
  u32 _n_0 = r0;
  u32 _nmax_0 = r1;
  Term _rows_0 = r2;
  Term _r_0 = r3;
  u32 _r_1 = r4;
  for (;;) {
    Term _o_0[1];
    if (spin_pf_core_arr_new(e, _o_0, U32_BIN(_n_0, +, 1ull)) == 0) {
      return 0;
    }
    Term _o_1[2];
    if (spin_pf_fasta_copy(e, _o_1, U32_BIN(_n_0, +, 1ull), 0ull, 0ull, _r_0, _o_0[0]) == 0) {
      return 0;
    }
    Term _o_2[1];
    if (spin_pf_sel_sel_copied(e, _o_2, _n_0, _r_1, _nmax_0, _rows_0, _o_1[0], _o_1[1]) == 0) {
      return 0;
    }
    o[0] = _o_2[0];
  break;
  }
  return 1;
}

INLINE Term spin_rows_rev(Env e, THR Term* o, Term r0, Term r1) {
  Term _xs_0 = r0;
  Term _acc_0 = r1;
  WL_SPIN
    if (term_aux(_xs_0) == CID_Nil) {
      o[0] = _acc_0;
    } else {
      Term _fb_0[2];
      u64 _sp_0 = ctr_take(e, _xs_0, 2, _fb_0);
      Term _f_0 = _fb_0[0];
      Term _f_1 = _fb_0[1];
      u64 _nd_0 = _sp_0 >= HEAP_OFF ? _sp_0 : heap_alloc(e, 1);
      e.mem[_nd_0 + 0] = rfc_seal(e, _f_0);
      e.mem[_nd_0 + 1] = rfc_seal(e, _acc_0);
      r0 = _f_1;
      r1 = term_ctr(CID_Con, _nd_0);
      _xs_0 = r0;
      _acc_0 = r1;
      WL_AGAIN(spin_rows_rev);
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_bound(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5) {
  u32 _r_0 = r0;
  u32 _rb_0 = r1;
  u32 _rb_1 = r2;
  u32 _rb_2 = r3;
  u32 _rb_3 = r4;
  u32 _rb_4 = r5;
  for (;;) {
    Term _o_0[1];
    if (spin_U32_min(e, _o_0, _r_0, U32_BIN(_rb_4, +, 1ull)) == 0) {
      return 0;
    }
    Term _a_0 = U32_BIN((u32)_o_0[0], *, _rb_2);
    Term _o_1[1];
    if (spin_U32_min(e, _o_1, _rb_1, U32_BIN(_rb_0, +, _a_0)) == 0) {
      return 0;
    }
    o[0] = (u32)_o_1[0];
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_cfg_pass(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, u32 r9, u32 r10, u32 r11, u32 r12, u32 r13) {
  u32 _c_0 = r0;
  u32 _c_1 = r1;
  u32 _c_2 = r2;
  u32 _c_3 = r3;
  u32 _c_4 = r4;
  u32 _c_5 = r5;
  u32 _c_6 = r6;
  u32 _c_7 = r7;
  u32 _c_8 = r8;
  u32 _c_9 = r9;
  u32 _c_10 = r10;
  u32 _c_11 = r11;
  u32 _c_12 = r12;
  u32 _p2_0 = r13;
  for (;;) {
    o[0] = _c_0;
    o[1] = _c_1;
    o[2] = _c_2;
    o[3] = _c_3;
    o[4] = _c_4;
    o[5] = _c_5;
    o[6] = _c_6;
    o[7] = _p2_0;
    o[8] = _c_8;
    o[9] = _c_9;
    o[10] = _c_10;
    o[11] = _c_11;
    o[12] = _c_12;
  break;
  }
  return 1;
}

INLINE Term spin_log_if(Env e, THR Term* o, u32 r0, Term r1) {
  u32 _tm_0 = r0;
  Term _msg_0 = r1;
  for (;;) {
    if (_tm_0 == 1) {
      u64 _nd_0 = heap_alloc(e, 0);
      e.mem[_nd_0 + 0] = _msg_0;
      o[0] = term_clo(FID_IO_print_err, _nd_0);
    } else {
      term_sink(e, _msg_0);
      o[0] = term_clo(FID_spin_log_if_c0, 0);
    }
  break;
  }
  return 1;
}

INLINE Term spin_IO_die(Env e, THR Term* o, u32 r0, Term r1, Term r2) {
  u32 _code_0 = r0;
  Term _msg_0 = r1;
  Term _k_0 = r2;
  for (;;) {
    term_sink(e, _k_0);
    u64 _nd_0 = heap_alloc(e, 1);
    e.mem[_nd_0 + 0] = _code_0;
    e.mem[_nd_0 + 1] = _msg_0;
    o[0] = term_ctr(CID_Halt, _nd_0);
  break;
  }
  return 1;
}

INLINE Term spin_rev_onto(Env e, THR Term* o, Term r0, Term r1) {
  Term _xs_0 = r0;
  Term _acc_0 = r1;
  WL_SPIN
    if (term_aux(_xs_0) == CID_Nil) {
      o[0] = _acc_0;
    } else {
      u64 _sp_0 = term_peek(e.mem, _xs_0);
      Term _f_0 = e.mem[_sp_0 + 0];
      Term _f_1 = e.mem[_sp_0 + 1];
      u64 _nd_0 = heap_alloc(e, 1);
      e.mem[_nd_0 + 0] = rfc_seal(e, _f_0);
      e.mem[_nd_0 + 1] = rfc_seal(e, _acc_0);
      r0 = _f_1;
      r1 = term_ctr(CID_Con, _nd_0);
      _xs_0 = r0;
      _acc_0 = r1;
      WL_AGAIN(spin_rev_onto);
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_ds_digit(Env e, THR Term* o, u32 r0, u32 r1, Term r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7) {
  u32 _d_0 = r0;
  u32 _s_0 = r1;
  Term _s_1 = r2;
  u32 _s_2 = r3;
  u32 _s_3 = r4;
  u32 _s_4 = r5;
  u32 _s_5 = r6;
  u32 _s_6 = r7;
  for (;;) {
    Term _o_0[7];
    if (spin_pf_num_ds_digit_k(e, _o_0, U32_BIN(_s_0, >=, 2ull), _d_0, _s_0, _s_1, _s_2, _s_3, _s_4, _s_5, _s_6) == 0) {
      return 0;
    }
    o[0] = (u32)_o_0[0];
    o[1] = _o_0[1];
    o[2] = (u32)_o_0[2];
    o[3] = (u32)_o_0[3];
    o[4] = (u32)_o_0[4];
    o[5] = (u32)_o_0[5];
    o[6] = (u32)_o_0[6];
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_ds_dot(Env e, THR Term* o, u32 r0, Term r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6) {
  u32 _s_0 = r0;
  Term _s_1 = r1;
  u32 _s_2 = r2;
  u32 _s_3 = r3;
  u32 _s_4 = r4;
  u32 _s_5 = r5;
  u32 _s_6 = r6;
  for (;;) {
    Term _o_0[1];
    if (spin_pf_num_sel(e, _o_0, U32_BIN(_s_0, ==, 0ull), 1ull, 9ull) == 0) {
      return 0;
    }
    Term _o_1[1];
    if (spin_Bool_and(e, _o_1, _s_5, U32_BIN(_s_0, ==, 0ull)) == 0) {
      return 0;
    }
    o[0] = (u32)_o_0[0];
    o[1] = _s_1;
    o[2] = _s_2;
    o[3] = _s_3;
    o[4] = _s_4;
    o[5] = (u32)_o_1[0];
    o[6] = _s_6;
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_ds_e(Env e, THR Term* o, u32 r0, Term r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6) {
  u32 _s_0 = r0;
  Term _s_1 = r1;
  u32 _s_2 = r2;
  u32 _s_3 = r3;
  u32 _s_4 = r4;
  u32 _s_5 = r5;
  u32 _s_6 = r6;
  for (;;) {
    Term _o_0[1];
    if (spin_Bool_and(e, _o_0, _s_5, U32_BIN(_s_0, <, 2ull)) == 0) {
      return 0;
    }
    Term _o_1[1];
    if (spin_Bool_and(e, _o_1, (u32)_o_0[0], _s_6) == 0) {
      return 0;
    }
    o[0] = 2ull;
    o[1] = _s_1;
    o[2] = _s_2;
    o[3] = _s_3;
    o[4] = _s_4;
    o[5] = (u32)_o_1[0];
    o[6] = _s_6;
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_ds_sign(Env e, THR Term* o, u32 r0, u32 r1, Term r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7) {
  u32 _c_0 = r0;
  u32 _s_0 = r1;
  Term _s_1 = r2;
  u32 _s_2 = r3;
  u32 _s_3 = r4;
  u32 _s_4 = r5;
  u32 _s_5 = r6;
  u32 _s_6 = r7;
  for (;;) {
    Term _o_0[1];
    if (spin_Bool_and(e, _o_0, _s_5, U32_BIN(_s_0, ==, 2ull)) == 0) {
      return 0;
    }
    o[0] = 3ull;
    o[1] = _s_1;
    o[2] = _s_2;
    o[3] = U32_BIN(_c_0, ==, 45ull);
    o[4] = _s_4;
    o[5] = (u32)_o_0[0];
    o[6] = _s_6;
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_ds_bad(Env e, THR Term* o, u32 r0, Term r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6) {
  u32 _s_0 = r0;
  Term _s_1 = r1;
  u32 _s_2 = r2;
  u32 _s_3 = r3;
  u32 _s_4 = r4;
  u32 _s_5 = r5;
  u32 _s_6 = r6;
  for (;;) {
    o[0] = _s_0;
    o[1] = _s_1;
    o[2] = _s_2;
    o[3] = _s_3;
    o[4] = _s_4;
    o[5] = 0;
    o[6] = _s_6;
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_pow10(Env e, THR Term* o, Term r0, u32 r1, u32 r2) {
  Term _n_0 = r0;
  u32 _acc_0 = r1;
  u32 _acc_1 = r2;
  WL_SPIN
    if (_n_0 == 0) {
      o[0] = _acc_0;
      o[1] = _acc_1;
    } else {
      Term _p_0 = (_n_0 - 1);
      Term _o_0[2];
      if (spin_pf_num_mul64lo(e, _o_0, _acc_0, _acc_1, 0ull, 10ull) == 0) {
        return 0;
      }
      r0 = _p_0;
      r1 = (u32)_o_0[0];
      r2 = (u32)_o_0[1];
      _n_0 = r0;
      _acc_0 = r1;
      _acc_1 = r2;
      WL_AGAIN(spin_pf_num_pow10);
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_bitdiv_step(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7) {
  u32 _q_0 = r0;
  u32 _q_1 = r1;
  u32 _q_2 = r2;
  u32 _r2_0 = r3;
  u32 _r2_1 = r4;
  u32 _den_0 = r5;
  u32 _den_1 = r6;
  u32 _ge_0 = r7;
  for (;;) {
    if (_ge_0 == 1) {
      Term _o_0[3];
      if (spin_pf_num_w3shl1(e, _o_0, _q_0, _q_1, _q_2, 1ull) == 0) {
        return 0;
      }
      Term _o_1[2];
      if (spin_pf_num_sub64(e, _o_1, _r2_0, _r2_1, _den_0, _den_1) == 0) {
        return 0;
      }
      o[0] = (u32)_o_0[0];
      o[1] = (u32)_o_0[1];
      o[2] = (u32)_o_0[2];
      o[3] = (u32)_o_1[0];
      o[4] = (u32)_o_1[1];
    } else {
      Term _o_2[3];
      if (spin_pf_num_w3shl1(e, _o_2, _q_0, _q_1, _q_2, 0ull) == 0) {
        return 0;
      }
      o[0] = (u32)_o_2[0];
      o[1] = (u32)_o_2[1];
      o[2] = (u32)_o_2[2];
      o[3] = _r2_0;
      o[4] = _r2_1;
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_fth_go(Env e, THR Term* o, Term r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, u32 r9) {
  Term _n_0 = r0;
  u32 _den_0 = r1;
  u32 _den_1 = r2;
  u32 _s_0 = r3;
  u32 _s_1 = r4;
  u32 _s_2 = r5;
  u32 _s_3 = r6;
  u32 _s_4 = r7;
  u32 _s_5 = r8;
  u32 _s_6 = r9;
  WL_SPIN
    if (_n_0 == 0) {
      o[0] = _s_0;
      o[1] = _s_1;
      o[2] = _s_2;
      o[3] = _s_3;
      o[4] = _s_4;
      o[5] = _s_5;
      o[6] = _s_6;
    } else {
      Term _q_0 = (_n_0 - 1);
      Term _o_0[2];
      if (spin_pf_num_shl1(e, _o_0, _s_0, _s_1) == 0) {
        return 0;
      }
      Term _o_1[1];
      if (spin_pf_num_lt64(e, _o_1, (u32)_o_0[0], (u32)_o_0[1], _den_0, _den_1) == 0) {
        return 0;
      }
      Term _o_2[1];
      if (spin_Bool_not(e, _o_2, (u32)_o_1[0]) == 0) {
        return 0;
      }
      Term _o_3[2];
      if (spin_pf_num_sub64(e, _o_3, (u32)_o_0[0], (u32)_o_0[1], _den_0, _den_1) == 0) {
        return 0;
      }
      Term _o_4[2];
      if (spin_pf_num_w2sel(e, _o_4, (u32)_o_2[0], (u32)_o_3[0], (u32)_o_3[1], (u32)_o_0[0], (u32)_o_0[1]) == 0) {
        return 0;
      }
      Term _o_5[1];
      if (spin_Bool_and(e, _o_5, _s_3, U32_BIN(_s_6, <, 52ull)) == 0) {
        return 0;
      }
      Term _o_6[1];
      if (spin_Bool_and(e, _o_6, _s_3, U32_BIN(_s_6, ==, 52ull)) == 0) {
        return 0;
      }
      Term _o_7[2];
      if (spin_pf_num_w2sel(e, _o_7, (u32)_o_6[0], _s_0, _s_1, (u32)_o_4[0], (u32)_o_4[1]) == 0) {
        return 0;
      }
      Term _o_8[1];
      if (spin_pf_num_sel(e, _o_8, _s_3, _s_2, U32_BIN(_s_2, +, 1ull)) == 0) {
        return 0;
      }
      Term _o_9[2];
      if (spin_pf_num_shl1(e, _o_9, _s_4, _s_5) == 0) {
        return 0;
      }
      Term _o_10[1];
      if (spin_pf_num_b2u(e, _o_10, (u32)_o_2[0]) == 0) {
        return 0;
      }
      Term _o_11[2];
      if (spin_pf_num_add64(e, _o_11, (u32)_o_9[0], (u32)_o_9[1], 0ull, (u32)_o_10[0]) == 0) {
        return 0;
      }
      Term _o_12[2];
      if (spin_pf_num_w2sel(e, _o_12, _s_3, _s_4, _s_5, 0ull, 1ull) == 0) {
        return 0;
      }
      Term _o_13[2];
      if (spin_pf_num_w2sel(e, _o_13, (u32)_o_5[0], (u32)_o_11[0], (u32)_o_11[1], (u32)_o_12[0], (u32)_o_12[1]) == 0) {
        return 0;
      }
      Term _o_14[1];
      if (spin_pf_num_sel(e, _o_14, (u32)_o_5[0], U32_BIN(_s_6, +, 1ull), _s_6) == 0) {
        return 0;
      }
      r0 = _q_0;
      r1 = _den_0;
      r2 = _den_1;
      r3 = (u32)_o_7[0];
      r4 = (u32)_o_7[1];
      r5 = (u32)_o_8[0];
      r6 = ((_s_3) | ((u32)_o_2[0]));
      r7 = (u32)_o_13[0];
      r8 = (u32)_o_13[1];
      r9 = (u32)_o_14[0];
      _n_0 = r0;
      _den_0 = r1;
      _den_1 = r2;
      _s_0 = r3;
      _s_1 = r4;
      _s_2 = r5;
      _s_3 = r6;
      _s_4 = r7;
      _s_5 = r8;
      _s_6 = r9;
      WL_AGAIN(spin_pf_num_fth_go);
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_fth_round(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8) {
  u32 _s_0 = r0;
  u32 _s_1 = r1;
  u32 _s_2 = r2;
  u32 _s_3 = r3;
  u32 _s_4 = r4;
  u32 _s_5 = r5;
  u32 _s_6 = r6;
  u32 _den_0 = r7;
  u32 _den_1 = r8;
  for (;;) {
    Term _o_0[2];
    if (spin_pf_num_shl1(e, _o_0, _s_0, _s_1) == 0) {
      return 0;
    }
    Term _o_1[1];
    if (spin_pf_num_lt64(e, _o_1, (u32)_o_0[0], (u32)_o_0[1], _den_0, _den_1) == 0) {
      return 0;
    }
    Term _o_2[1];
    if (spin_Bool_not(e, _o_2, (u32)_o_1[0]) == 0) {
      return 0;
    }
    Term _o_3[2];
    if (spin_pf_num_sub64(e, _o_3, (u32)_o_0[0], (u32)_o_0[1], _den_0, _den_1) == 0) {
      return 0;
    }
    Term _o_4[2];
    if (spin_pf_num_w2sel(e, _o_4, (u32)_o_2[0], (u32)_o_3[0], (u32)_o_3[1], (u32)_o_0[0], (u32)_o_0[1]) == 0) {
      return 0;
    }
    Term _o_5[1];
    if (spin_pf_num_eq64(e, _o_5, (u32)_o_4[0], (u32)_o_4[1], 0ull, 0ull) == 0) {
      return 0;
    }
    Term _o_6[1];
    if (spin_Bool_not(e, _o_6, (u32)_o_5[0]) == 0) {
      return 0;
    }
    Term _o_7[1];
    if (spin_pf_num_w2lo(e, _o_7, _s_4, _s_5) == 0) {
      return 0;
    }
    Term _a_0 = U32_BIN((u32)_o_7[0], &, 1ull);
    Term _a_1 = U32_BIN(_a_0, ==, 1ull);
    Term _o_8[1];
    if (spin_Bool_and(e, _o_8, (u32)_o_2[0], (((u32)_o_6[0]) | (_a_1))) == 0) {
      return 0;
    }
    Term _o_9[1];
    if (spin_pf_num_b2u(e, _o_9, (u32)_o_8[0]) == 0) {
      return 0;
    }
    Term _o_10[2];
    if (spin_pf_num_add64(e, _o_10, _s_4, _s_5, 0ull, (u32)_o_9[0]) == 0) {
      return 0;
    }
    Term _o_11[1];
    if (spin_pf_num_w2hi(e, _o_11, (u32)_o_10[0], (u32)_o_10[1]) == 0) {
      return 0;
    }
    u32 _carry_0 = U32_BIN((u32)_o_11[0], ==, 2097152ull);
    Term _o_12[2];
    if (spin_pf_num_w2sel(e, _o_12, _carry_0, 1048576ull, 0ull, (u32)_o_10[0], (u32)_o_10[1]) == 0) {
      return 0;
    }
    Term _o_13[1];
    if (spin_pf_num_sel(e, _o_13, _carry_0, U32_BIN(_s_2, -, 1ull), _s_2) == 0) {
      return 0;
    }
    Term _o_14[1];
    if (spin_Bool_not(e, _o_14, _s_3) == 0) {
      return 0;
    }
    Term _o_15[2];
    if (spin_pf_num_shl64(e, _o_15, (u32)_o_12[0], (u32)_o_12[1], U32_BIN(12ull, -, (u32)_o_13[0])) == 0) {
      return 0;
    }
    Term _o_16[1];
    if (spin_U32_min(e, _o_16, U32_BIN((u32)_o_13[0], -, 12ull), 63ull) == 0) {
      return 0;
    }
    Term _o_17[2];
    if (spin_pf_num_shr64(e, _o_17, (u32)_o_12[0], (u32)_o_12[1], (u32)_o_16[0]) == 0) {
      return 0;
    }
    Term _o_18[2];
    if (spin_pf_num_w2sel(e, _o_18, U32_BIN((u32)_o_13[0], >=, 76ull), 0ull, 0ull, (u32)_o_17[0], (u32)_o_17[1]) == 0) {
      return 0;
    }
    Term _o_19[2];
    if (spin_pf_num_w2sel(e, _o_19, U32_BIN((u32)_o_13[0], <=, 12ull), (u32)_o_15[0], (u32)_o_15[1], (u32)_o_18[0], (u32)_o_18[1]) == 0) {
      return 0;
    }
    Term _o_20[2];
    if (spin_pf_num_w2sel(e, _o_20, (u32)_o_14[0], 0ull, 0ull, (u32)_o_19[0], (u32)_o_19[1]) == 0) {
      return 0;
    }
    o[0] = (u32)_o_20[0];
    o[1] = (u32)_o_20[1];
  break;
  }
  return 1;
}

INLINE Term spin_pf_fasta_shl(Env e, THR Term* o, u32 r0, u32 r1) {
  u32 _x_0 = r0;
  u32 _s_0 = r1;
  for (;;) {
    Term _a_0 = ((u64)(_s_0));
    o[0] = (_a_0 >= 32 ? 0 : U32_BIN(_x_0, <<, _a_0));
  break;
  }
  return 1;
}

INLINE Term spin_pf_fasta_table(Env e, THR Term* o) {
  for (;;) {
    Term _fv_0[1];
    _fv_0[0] = 0ull;
    Term _o_0[1];
    if (spin_pf_fasta_table_go(e, _o_0, 256ull, 0ull, blk_new(e, 0, 8ull, 0, 1, _fv_0)) == 0) {
      return 0;
    }
    o[0] = _o_0[0];
  break;
  }
  return 1;
}

INLINE Term spin_pf_fasta_get_mode(Env e, THR Term* o, u32 r0, Term r1, Term r2, u32 r3, u32 r4, u32 r5, Term r6, u32 r7, u32 r8, Term r9, Term r10, u32 r11) {
  u32 _s_0 = r0;
  Term _s_1 = r1;
  Term _s_2 = r2;
  u32 _s_3 = r3;
  u32 _s_4 = r4;
  u32 _s_5 = r5;
  Term _s_6 = r6;
  u32 _s_7 = r7;
  u32 _s_8 = r8;
  Term _s_9 = r9;
  Term _s_10 = r10;
  u32 _s_11 = r11;
  for (;;) {
    o[0] = _s_0;
    o[1] = _s_1;
    o[2] = _s_2;
    o[3] = _s_3;
    o[4] = _s_4;
    o[5] = _s_5;
    o[6] = _s_6;
    o[7] = _s_7;
    o[8] = _s_8;
    o[9] = _s_9;
    o[10] = _s_10;
    o[11] = _s_11;
    o[12] = _s_0;
  break;
  }
  return 1;
}

INLINE Term spin_pf_fasta_step_at(Env e, THR Term* o, u32 r0, u32 r1, Term r2, Term r3, u32 r4, u32 r5, u32 r6, Term r7, u32 r8, u32 r9, Term r10, Term r11, u32 r12, u32 r13, Term r14, u32 r15) {
  u32 _b_0 = r0;
  u32 _r_0 = r1;
  Term _r_1 = r2;
  Term _r_2 = r3;
  u32 _r_3 = r4;
  u32 _r_4 = r5;
  u32 _r_5 = r6;
  Term _r_6 = r7;
  u32 _r_7 = r8;
  u32 _r_8 = r9;
  Term _r_9 = r10;
  Term _r_10 = r11;
  u32 _r_11 = r12;
  u32 _r_12 = r13;
  Term _t_0 = r14;
  u32 _t_1 = r15;
  for (;;) {
    Term _o_0[12];
    if (spin_pf_fasta_step_mode(e, _o_0, U32_BIN(_r_12, ==, 3ull), U32_BIN(_r_12, ==, 1ull), U32_BIN(_r_12, ==, 2ull), _b_0, _t_1, _r_0, _r_1, _r_2, _r_3, _r_4, _r_5, _r_6, _r_7, _r_8, _r_9, _r_10, _r_11) == 0) {
      return 0;
    }
    o[0] = (u32)_o_0[0];
    o[1] = _o_0[1];
    o[2] = _o_0[2];
    o[3] = (u32)_o_0[3];
    o[4] = (u32)_o_0[4];
    o[5] = (u32)_o_0[5];
    o[6] = _o_0[6];
    o[7] = (u32)_o_0[7];
    o[8] = (u32)_o_0[8];
    o[9] = _o_0[9];
    o[10] = _o_0[10];
    o[11] = (u32)_o_0[11];
    o[12] = _t_0;
  break;
  }
  return 1;
}

INLINE Term spin_pf_fasta_chunk_pair(Env e, THR Term* o, u32 r0, Term r1, Term r2, u32 r3, u32 r4, u32 r5, Term r6, u32 r7, u32 r8, Term r9, Term r10, u32 r11, Term r12) {
  u32 _r_0 = r0;
  Term _r_1 = r1;
  Term _r_2 = r2;
  u32 _r_3 = r3;
  u32 _r_4 = r4;
  u32 _r_5 = r5;
  Term _r_6 = r6;
  u32 _r_7 = r7;
  u32 _r_8 = r8;
  Term _r_9 = r9;
  Term _r_10 = r10;
  u32 _r_11 = r11;
  Term _r_12 = r12;
  for (;;) {
    o[0] = _r_0;
    o[1] = _r_1;
    o[2] = _r_2;
    o[3] = _r_3;
    o[4] = _r_4;
    o[5] = _r_5;
    o[6] = _r_6;
    o[7] = _r_7;
    o[8] = _r_8;
    o[9] = _r_9;
    o[10] = _r_10;
    o[11] = _r_11;
    o[12] = _r_12;
  break;
  }
  return 1;
}

INLINE Term spin_pf_fasta_final_m(Env e, THR Term* o, u32 r0, Term r1, Term r2, u32 r3, u32 r4, u32 r5, Term r6, u32 r7, u32 r8, Term r9, Term r10, u32 r11, u32 r12) {
  u32 _r_0 = r0;
  Term _r_1 = r1;
  Term _r_2 = r2;
  u32 _r_3 = r3;
  u32 _r_4 = r4;
  u32 _r_5 = r5;
  Term _r_6 = r6;
  u32 _r_7 = r7;
  u32 _r_8 = r8;
  Term _r_9 = r9;
  Term _r_10 = r10;
  u32 _r_11 = r11;
  u32 _r_12 = r12;
  for (;;) {
    Term _o_0[12];
    if (spin_pf_fasta_final_if(e, _o_0, U32_BIN(_r_12, !=, 0ull), _r_0, _r_1, _r_2, _r_3, _r_4, _r_5, _r_6, _r_7, _r_8, _r_9, _r_10, _r_11) == 0) {
      return 0;
    }
    o[0] = (u32)_o_0[0];
    o[1] = _o_0[1];
    o[2] = _o_0[2];
    o[3] = (u32)_o_0[3];
    o[4] = (u32)_o_0[4];
    o[5] = (u32)_o_0[5];
    o[6] = _o_0[6];
    o[7] = (u32)_o_0[7];
    o[8] = (u32)_o_0[8];
    o[9] = _o_0[9];
    o[10] = _o_0[10];
    o[11] = (u32)_o_0[11];
  break;
  }
  return 1;
}

INLINE Term spin_pf_fasta_pc_of(Env e, THR Term* o, u32 r0, Term r1, Term r2, u32 r3, u32 r4, u32 r5, Term r6, u32 r7, u32 r8, Term r9, Term r10, u32 r11) {
  u32 _s_0 = r0;
  Term _s_1 = r1;
  Term _s_2 = r2;
  u32 _s_3 = r3;
  u32 _s_4 = r4;
  u32 _s_5 = r5;
  Term _s_6 = r6;
  u32 _s_7 = r7;
  u32 _s_8 = r8;
  Term _s_9 = r9;
  Term _s_10 = r10;
  u32 _s_11 = r11;
  for (;;) {
    term_sink(e, _s_1);
    term_sink(e, _s_2);
    term_sink(e, _s_6);
    o[0] = _s_9;
    o[1] = _s_10;
    o[2] = _s_11;
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_leaf_pass(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, Term r3, Term r4, u32 r5, u32 r6, u32 r7, u32 r8, u32 r9, u32 r10, u32 r11, u32 r12, u32 r13, u32 r14, u32 r15, u32 r16, u32 r17, u32 r18, u32 r19, u32 r20) {
  u32 _mode_0 = r0;
  u32 _idx_0 = r1;
  u32 _ns_0 = r2;
  Term _ss_0 = r3;
  Term _cnt_0 = r4;
  u32 _c_0 = r5;
  u32 _c_1 = r6;
  u32 _c_2 = r7;
  u32 _c_3 = r8;
  u32 _c_4 = r9;
  u32 _c_5 = r10;
  u32 _c_6 = r11;
  u32 _c_7 = r12;
  u32 _c_8 = r13;
  u32 _c_9 = r14;
  u32 _c_10 = r15;
  u32 _c_11 = r16;
  u32 _c_12 = r17;
  u32 _nq_0 = r18;
  u32 _pq_0 = r19;
  u32 _isc_0 = r20;
  for (;;) {
    if (_isc_0 == 1) {
      term_sink(e, _cnt_0);
      Term _o_0[1];
      if (spin_Bool_pick(e, _o_0, U32_BIN(1ull, <, 1ull), 1ull, 1ull) == 0) {
        return 0;
      }
      Term _o_1[1];
      if (spin_pf_fasta_depth(e, _o_1, _o_0[0]) == 0) {
        return 0;
      }
      Term _fv_0[1];
      _fv_0[0] = 0ull;
      Term _o_2[1];
      if (spin_pf_core_arr_new(e, _o_2, _pq_0) == 0) {
        return 0;
      }
      Term _o_3[5];
      if (spin_pf_core_sw_go(e, _o_3, ((u64)(_ns_0)), 0ull, _c_0, _c_1, _c_2, _c_3, _c_4, _c_5, _c_6, _c_7, _c_8, _c_9, _c_10, _c_11, _c_12, _ss_0, term_pak(CID_pf_core_SLNil, 0), blk_new(e, 0, _o_1[0], 0, 1, _fv_0), _o_2[0], _idx_0) == 0) {
        return 0;
      }
      Term _o_4[2];
      if (spin_pf_core_leaf_counted(e, _o_4, _idx_0, _ns_0, _o_3[0], _o_3[1], _o_3[2], _o_3[3], (u32)_o_3[4]) == 0) {
        return 0;
      }
      o[0] = _o_4[0];
      o[1] = _o_4[1];
    } else {
      Term _o_5[1];
      if (spin_pf_core_cfg_p(e, _o_5, _c_0, _c_1, _c_2, _c_3, _c_4, _c_5, _c_6, _c_7, _c_8, _c_9, _c_10, _c_11, _c_12) == 0) {
        return 0;
      }
      Term _o_6[1];
      if (spin_pf_core_arr_new(e, _o_6, _nq_0) == 0) {
        return 0;
      }
      Term _o_7[3];
      if (spin_pf_core_cs_go(e, _o_7, ((u64)(_nq_0)), 0ull, U32_BIN((u32)_o_5[0], *, _nq_0), _cnt_0, _o_6[0], 0ull) == 0) {
        return 0;
      }
      Term _o_8[2];
      if (spin_pf_core_leaf_fill(e, _o_8, _idx_0, _ns_0, _ss_0, _c_0, _c_1, _c_2, _c_3, _c_4, _c_5, _c_6, _c_7, _c_8, _c_9, _c_10, _c_11, _c_12, _nq_0, _o_7[0], _o_7[1], (u32)_o_7[2]) == 0) {
        return 0;
      }
      o[0] = _o_8[0];
      o[1] = _o_8[1];
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_pr_join(Env e, THR Term* o, Term r0, Term r1, Term r2, Term r3) {
  Term _a_0 = r0;
  Term _a_1 = r1;
  Term _b_0 = r2;
  Term _b_1 = r3;
  for (;;) {
    u64 _nd_0 = heap_alloc(e, 1);
    e.mem[_nd_0 + 0] = _a_0;
    e.mem[_nd_0 + 1] = _b_0;
    u64 _nd_1 = heap_alloc(e, 1);
    e.mem[_nd_1 + 0] = _a_1;
    e.mem[_nd_1 + 1] = _b_1;
    o[0] = term_ctr(CID_pf_core_STNode, _nd_0);
    o[1] = term_ctr(CID_pf_core_BTNode, _nd_1);
  break;
  }
  return 1;
}

INLINE Term spin_pf_sel_select(Env e, THR Term* o, u32 r0, u32 r1, Term r2) {
  u32 _n_0 = r0;
  u32 _nmax_0 = r1;
  Term _rows_0 = r2;
  for (;;) {
    Term _o_0[1];
    if (spin_pf_core_arr_new(e, _o_0, U32_BIN(_n_0, +, 1ull)) == 0) {
      return 0;
    }
    Term _o_1[1];
    if (spin_pf_sel_cnt_rows(e, _o_1, _rows_0, 0ull, _o_0[0]) == 0) {
      return 0;
    }
    Term _o_2[1];
    if (spin_pf_core_prefix(e, _o_2, U32_BIN(_n_0, +, 1ull), _o_1[0]) == 0) {
      return 0;
    }
    Term _at_0 = blk_loc(e.mem, _o_2[0]);
    Term _at_1 = blk_at(_o_2[0], _n_0, 0);
    u32 _c_0 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
    Term _o_3[1];
    if (spin_pf_sel_sel_total(e, _o_3, _n_0, _nmax_0, _rows_0, _o_2[0], _c_0) == 0) {
      return 0;
    }
    o[0] = _o_3[0];
  break;
  }
  return 1;
}

INLINE Term spin_close_wf(Env e, THR Term* o, Term r0, Term r1) {
  Term _w_0 = r0;
  Term _w_1 = r1;
  for (;;) {
    term_sink(e, _w_1);
    u64 _nd_0 = heap_alloc(e, 0);
    e.mem[_nd_0 + 0] = _w_0;
    o[0] = term_clo(FID_File_close, _nd_0);
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_rb_make(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3) {
  u32 _b0_0 = r0;
  u32 _b1_0 = r1;
  u32 _n_0 = r2;
  u32 _r_0 = r3;
  for (;;) {
    Term _a_0 = U32_BIN(_b1_0, -, _b0_0);
    Term _a_1 = U32_BIN(_a_0, +, _r_0);
    Term _a_2 = U32_BIN(_a_1, -, 1ull);
    Term _o_0[1];
    if (spin_U32_max(e, _o_0, 1ull, ((u32)(_r_0) == 0 ? 0 : (u64)U32_QUO((u32)(_a_2), (u32)(_r_0)))) == 0) {
      return 0;
    }
    o[0] = _b0_0;
    o[1] = _b1_0;
    o[2] = (u32)_o_0[0];
    o[3] = _n_0;
    o[4] = U32_BIN(_r_0, -, 1ull);
  break;
  }
  return 1;
}

INLINE Term spin_run_maxs(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, u32 r9, u32 r10, u32 r11, u32 r12, u32 r13, u32 r14, u32 r15, u32 r16, u32 r17, u32 r18, u32 r19, u32 r20, u32 r21, u32 r22, u32 r23) {
  u32 _r_0 = r0;
  u32 _r_1 = r1;
  u32 _r_2 = r2;
  u32 _r_3 = r3;
  u32 _r_4 = r4;
  u32 _r_5 = r5;
  u32 _r_6 = r6;
  u32 _r_7 = r7;
  u32 _r_8 = r8;
  u32 _r_9 = r9;
  u32 _r_10 = r10;
  u32 _r_11 = r11;
  u32 _r_12 = r12;
  u32 _r_13 = r13;
  u32 _r_14 = r14;
  u32 _r_15 = r15;
  u32 _r_16 = r16;
  u32 _r_17 = r17;
  u32 _r_18 = r18;
  u32 _r_19 = r19;
  u32 _r_20 = r20;
  u32 _r_21 = r21;
  u32 _r_22 = r22;
  u32 _r_23 = r23;
  for (;;) {
    o[0] = _r_22;
  break;
  }
  return 1;
}

INLINE Term spin_wrote(Env e, THR Term* o, Term r0, u32 r1, u32 r2, Term r3) {
  Term _r_0 = r0;
  u32 _r_1 = r1;
  u32 _r_2 = r2;
  Term _r_3 = r3;
  for (;;) {
    if (_r_1 == 0) {
      term_sink(e, _r_0);
      term_sink(e, _r_3);
      o[0] = term_clo(FID_spin_wrote_c0, 0);
    } else {
      u64 _nd_0 = heap_alloc(e, 0);
      e.mem[_nd_0 + 0] = _r_0;
      o[0] = term_clo(FID_spin_wrote_c1, _nd_0);
    }
  break;
  }
  return 1;
}

INLINE Term spin_names_rev(Env e, THR Term* o, Term r0, Term r1) {
  Term _xs_0 = r0;
  Term _acc_0 = r1;
  WL_SPIN
    if (term_aux(_xs_0) == CID_Nil) {
      o[0] = _acc_0;
    } else {
      u64 _sp_0 = term_peek(e.mem, _xs_0);
      Term _f_0 = e.mem[_sp_0 + 0];
      Term _f_1 = e.mem[_sp_0 + 1];
      Term _o_0[1];
      if (spin_rev_onto(e, _o_0, _f_0, _acc_0) == 0) {
        return 0;
      }
      u64 _nd_0 = heap_alloc(e, 1);
      e.mem[_nd_0 + 0] = rfc_seal(e, 44ull);
      e.mem[_nd_0 + 1] = rfc_seal(e, _o_0[0]);
      r0 = _f_1;
      r1 = term_ctr(CID_Con, _nd_0);
      _xs_0 = r0;
      _acc_0 = r1;
      WL_AGAIN(spin_names_rev);
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_strip_zeros(Env e, THR Term* o, Term r0) {
  Term _xs_0 = r0;
  WL_SPIN
    if (term_aux(_xs_0) == CID_Nil) {
      o[0] = term_pak(CID_Nil, 0);
    } else {
      Term _fb_0[2];
      u64 _sp_0 = ctr_take(e, _xs_0, 2, _fb_0);
      Term _f_0 = _fb_0[0];
      Term _f_1 = _fb_0[1];
      if (_f_0 == 0) {
        spare_free(e, 1, _sp_0);
        r0 = _f_1;
        _xs_0 = r0;
        WL_AGAIN(spin_pf_num_strip_zeros);
      } else {
        u64 _nd_0 = _sp_0 >= HEAP_OFF ? _sp_0 : heap_alloc(e, 1);
        e.mem[_nd_0 + 0] = rfc_seal(e, _f_0);
        e.mem[_nd_0 + 1] = rfc_seal(e, _f_1);
        o[0] = term_ctr(CID_Con, _nd_0);
      }
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_g6_go(Env e, THR Term* o, Term r0, u32 r1, u32 r2, u32 r3, u32 r4) {
  Term _xs_0 = r0;
  u32 _i_0 = r1;
  u32 _n_0 = r2;
  u32 _next_0 = r3;
  u32 _len_0 = r4;
  WL_SPIN
    if (term_aux(_xs_0) == CID_Nil) {
      o[0] = _n_0;
      o[1] = _next_0;
      o[2] = _len_0;
    } else {
      Term _fb_0[2];
      u64 _sp_0 = ctr_take(e, _xs_0, 2, _fb_0);
      Term _f_0 = _fb_0[0];
      Term _f_1 = _fb_0[1];
      u32 _lt_0 = U32_BIN(_i_0, <, 6ull);
      Term _a_0 = U32_BIN(_n_0, *, 10ull);
      Term _o_0[1];
      if (spin_pf_num_sel(e, _o_0, _lt_0, U32_BIN(_a_0, +, _f_0), _n_0) == 0) {
        return 0;
      }
      Term _o_1[1];
      if (spin_pf_num_sel(e, _o_1, U32_BIN(_i_0, ==, 6ull), _f_0, _next_0) == 0) {
        return 0;
      }
      spare_free(e, 1, _sp_0);
      r0 = _f_1;
      r1 = U32_BIN(_i_0, +, 1ull);
      r2 = (u32)_o_0[0];
      r3 = (u32)_o_1[0];
      r4 = U32_BIN(_len_0, +, 1ull);
      _xs_0 = r0;
      _i_0 = r1;
      _n_0 = r2;
      _next_0 = r3;
      _len_0 = r4;
      WL_AGAIN(spin_pf_num_g6_go);
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_ds_char(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, Term r6, u32 r7, u32 r8, u32 r9, u32 r10, u32 r11) {
  u32 _isd_0 = r0;
  u32 _isdot_0 = r1;
  u32 _ise_0 = r2;
  u32 _issign_0 = r3;
  u32 _c_0 = r4;
  u32 _s_0 = r5;
  Term _s_1 = r6;
  u32 _s_2 = r7;
  u32 _s_3 = r8;
  u32 _s_4 = r9;
  u32 _s_5 = r10;
  u32 _s_6 = r11;
  for (;;) {
    if (_isd_0 == 1) {
      Term _o_0[7];
      if (spin_pf_num_ds_digit(e, _o_0, U32_BIN(_c_0, -, 48ull), _s_0, _s_1, _s_2, _s_3, _s_4, _s_5, _s_6) == 0) {
        return 0;
      }
      o[0] = (u32)_o_0[0];
      o[1] = _o_0[1];
      o[2] = (u32)_o_0[2];
      o[3] = (u32)_o_0[3];
      o[4] = (u32)_o_0[4];
      o[5] = (u32)_o_0[5];
      o[6] = (u32)_o_0[6];
    } else {
      if (_isdot_0 == 1) {
        Term _o_1[7];
        if (spin_pf_num_ds_dot(e, _o_1, _s_0, _s_1, _s_2, _s_3, _s_4, _s_5, _s_6) == 0) {
          return 0;
        }
        o[0] = (u32)_o_1[0];
        o[1] = _o_1[1];
        o[2] = (u32)_o_1[2];
        o[3] = (u32)_o_1[3];
        o[4] = (u32)_o_1[4];
        o[5] = (u32)_o_1[5];
        o[6] = (u32)_o_1[6];
      } else {
        if (_ise_0 == 1) {
          Term _o_2[7];
          if (spin_pf_num_ds_e(e, _o_2, _s_0, _s_1, _s_2, _s_3, _s_4, _s_5, _s_6) == 0) {
            return 0;
          }
          o[0] = (u32)_o_2[0];
          o[1] = _o_2[1];
          o[2] = (u32)_o_2[2];
          o[3] = (u32)_o_2[3];
          o[4] = (u32)_o_2[4];
          o[5] = (u32)_o_2[5];
          o[6] = (u32)_o_2[6];
        } else {
          if (_issign_0 == 1) {
            Term _o_3[7];
            if (spin_pf_num_ds_sign(e, _o_3, _c_0, _s_0, _s_1, _s_2, _s_3, _s_4, _s_5, _s_6) == 0) {
              return 0;
            }
            o[0] = (u32)_o_3[0];
            o[1] = _o_3[1];
            o[2] = (u32)_o_3[2];
            o[3] = (u32)_o_3[3];
            o[4] = (u32)_o_3[4];
            o[5] = (u32)_o_3[5];
            o[6] = (u32)_o_3[6];
          } else {
            Term _o_4[7];
            if (spin_pf_num_ds_bad(e, _o_4, _s_0, _s_1, _s_2, _s_3, _s_4, _s_5, _s_6) == 0) {
              return 0;
            }
            o[0] = (u32)_o_4[0];
            o[1] = _o_4[1];
            o[2] = (u32)_o_4[2];
            o[3] = (u32)_o_4[3];
            o[4] = (u32)_o_4[4];
            o[5] = (u32)_o_4[5];
            o[6] = (u32)_o_4[6];
          }
        }
      }
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_u32_rev(Env e, THR Term* o, Term r0, Term r1) {
  Term _xs_0 = r0;
  Term _acc_0 = r1;
  WL_SPIN
    if (term_aux(_xs_0) == CID_Nil) {
      o[0] = _acc_0;
    } else {
      Term _fb_0[2];
      u64 _sp_0 = ctr_take(e, _xs_0, 2, _fb_0);
      Term _f_0 = _fb_0[0];
      Term _f_1 = _fb_0[1];
      u64 _nd_0 = _sp_0 >= HEAP_OFF ? _sp_0 : heap_alloc(e, 1);
      e.mem[_nd_0 + 0] = rfc_seal(e, _f_0);
      e.mem[_nd_0 + 1] = rfc_seal(e, _acc_0);
      r0 = _f_1;
      r1 = term_ctr(CID_Con, _nd_0);
      _xs_0 = r0;
      _acc_0 = r1;
      WL_AGAIN(spin_pf_num_u32_rev);
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_dv_scale(Env e, THR Term* o, Term r0, u32 r1, u32 r2, u32 r3) {
  Term _n_0 = r0;
  u32 _num_0 = r1;
  u32 _num_1 = r2;
  u32 _d_0 = r3;
  WL_SPIN
    if (_n_0 == 0) {
      Term _o_0[2];
      if (spin_pf_num_pow10(e, _o_0, ((u64)(_d_0)), 0ull, 1ull) == 0) {
        return 0;
      }
      o[0] = _num_0;
      o[1] = _num_1;
      o[2] = (u32)_o_0[0];
      o[3] = (u32)_o_0[1];
    } else {
      Term _p_0 = (_n_0 - 1);
      u32 _big_0 = U32_BIN(_d_0, >, 18ull);
      Term _o_1[2];
      if (spin_pf_num_div_small(e, _o_1, _num_0, _num_1, 10ull) == 0) {
        return 0;
      }
      Term _o_2[2];
      if (spin_pf_num_w2sel(e, _o_2, _big_0, (u32)_o_1[0], (u32)_o_1[1], _num_0, _num_1) == 0) {
        return 0;
      }
      Term _o_3[1];
      if (spin_pf_num_sel(e, _o_3, _big_0, U32_BIN(_d_0, -, 1ull), _d_0) == 0) {
        return 0;
      }
      r0 = _p_0;
      r1 = (u32)_o_2[0];
      r2 = (u32)_o_2[1];
      r3 = (u32)_o_3[0];
      _n_0 = r0;
      _num_0 = r1;
      _num_1 = r2;
      _d_0 = r3;
      WL_AGAIN(spin_pf_num_dv_scale);
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_bitdiv(Env e, THR Term* o, Term r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7) {
  Term _n_0 = r0;
  u32 _den_0 = r1;
  u32 _den_1 = r2;
  u32 _qr_0 = r3;
  u32 _qr_1 = r4;
  u32 _qr_2 = r5;
  u32 _qr_3 = r6;
  u32 _qr_4 = r7;
  WL_SPIN
    if (_n_0 == 0) {
      o[0] = _qr_0;
      o[1] = _qr_1;
      o[2] = _qr_2;
      o[3] = _qr_3;
      o[4] = _qr_4;
    } else {
      Term _p_0 = (_n_0 - 1);
      Term _o_0[2];
      if (spin_pf_num_shl1(e, _o_0, _qr_3, _qr_4) == 0) {
        return 0;
      }
      Term _o_1[1];
      if (spin_pf_num_lt64(e, _o_1, (u32)_o_0[0], (u32)_o_0[1], _den_0, _den_1) == 0) {
        return 0;
      }
      Term _o_2[1];
      if (spin_Bool_not(e, _o_2, (u32)_o_1[0]) == 0) {
        return 0;
      }
      Term _o_3[5];
      if (spin_pf_num_bitdiv_step(e, _o_3, _qr_0, _qr_1, _qr_2, (u32)_o_0[0], (u32)_o_0[1], _den_0, _den_1, (u32)_o_2[0]) == 0) {
        return 0;
      }
      r0 = _p_0;
      r1 = _den_0;
      r2 = _den_1;
      r3 = (u32)_o_3[0];
      r4 = (u32)_o_3[1];
      r5 = (u32)_o_3[2];
      r6 = (u32)_o_3[3];
      r7 = (u32)_o_3[4];
      _n_0 = r0;
      _den_0 = r1;
      _den_1 = r2;
      _qr_0 = r3;
      _qr_1 = r4;
      _qr_2 = r5;
      _qr_3 = r6;
      _qr_4 = r7;
      WL_AGAIN(spin_pf_num_bitdiv);
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_qr_low(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4) {
  u32 _qr_0 = r0;
  u32 _qr_1 = r1;
  u32 _qr_2 = r2;
  u32 _qr_3 = r3;
  u32 _qr_4 = r4;
  for (;;) {
    o[0] = _qr_1;
    o[1] = _qr_2;
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_frac_threshold(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3) {
  u32 _dv_0 = r0;
  u32 _dv_1 = r1;
  u32 _dv_2 = r2;
  u32 _dv_3 = r3;
  for (;;) {
    Term _o_0[7];
    if (spin_pf_num_fth_go(e, _o_0, ((u64)(1200ull)), _dv_2, _dv_3, _dv_0, _dv_1, 0ull, 0, 0ull, 0ull, 0ull) == 0) {
      return 0;
    }
    Term _o_1[2];
    if (spin_pf_num_fth_round(e, _o_1, (u32)_o_0[0], (u32)_o_0[1], (u32)_o_0[2], (u32)_o_0[3], (u32)_o_0[4], (u32)_o_0[5], (u32)_o_0[6], _dv_2, _dv_3) == 0) {
      return 0;
    }
    o[0] = (u32)_o_1[0];
    o[1] = (u32)_o_1[1];
  break;
  }
  return 1;
}

INLINE Term spin_lr_ok(Env e, THR Term* o, u32 r0, u32 r1) {
  u32 _n_0 = r0;
  u32 _lr_0 = r1;
  for (;;) {
    Term _o_0[1];
    if (spin_pf_core_shl(e, _o_0, 1ull, _lr_0) == 0) {
      return 0;
    }
    Term _a_0 = U32_BIN(_n_0, +, (u32)_o_0[0]);
    Term _a_1 = U32_BIN(_a_0, -, 1ull);
    Term _a_2 = ((u64)(_lr_0));
    Term _o_1[1];
    if (spin_U32_max(e, _o_1, _n_0, 1ull) == 0) {
      return 0;
    }
    Term _a_3 = (_a_2 >= 32 ? 0 : U32_BIN(_a_1, >>, _a_2));
    Term _a_4 = ((u32)((u32)_o_1[0]) == 0 ? 0 : (u64)U32_QUO((u32)(4294967294ull), (u32)((u32)_o_1[0])));
    o[0] = U32_BIN(_a_3, <=, _a_4);
  break;
  }
  return 1;
}

INLINE Term spin_pf_fasta_depth_go(Env e, THR Term* o, Term r0, u32 r1, u32 r2, u32 r3) {
  Term _fuel_0 = r0;
  u32 _n_0 = r1;
  u32 _d_0 = r2;
  u32 _done_0 = r3;
  WL_SPIN
    if (_fuel_0 == 0) {
      if (_done_0 == 1) {
        o[0] = _d_0;
      } else {
        o[0] = _d_0;
      }
    } else {
      Term _p_0 = (_fuel_0 - 1);
      if (_done_0 == 1) {
        o[0] = _d_0;
      } else {
        u32 _d2_0 = U32_BIN(_d_0, +, 1ull);
        Term _o_0[1];
        if (spin_pf_fasta_shl(e, _o_0, 1ull, _d2_0) == 0) {
          return 0;
        }
        r0 = _p_0;
        r1 = _n_0;
        r2 = _d2_0;
        r3 = U32_BIN((u32)_o_0[0], >=, _n_0);
        _fuel_0 = r0;
        _n_0 = r1;
        _d_0 = r2;
        _done_0 = r3;
        WL_AGAIN(spin_pf_fasta_depth_go);
      }
    }
  break;
  }
  return 1;
}

INLINE Term spin_Nat_show_put(Env e, THR Term* o, Term r0, Term r1) {
  Term _qr_0 = r0;
  Term _qr_1 = r1;
  for (;;) {
    Term _a_0 = nat_chk(e, 48ull + _qr_1);
    o[0] = ((u64)(u32)(_a_0));
    o[1] = _qr_0;
  break;
  }
  return 1;
}

INLINE Term spin_pf_fasta_ps_fresh(Env e, THR Term* o, u32 r0, u32 r1) {
  u32 _k_0 = r0;
  u32 _nbytes_0 = r1;
  for (;;) {
    Term _a_0 = (1ull >= 32 ? 0 : U32_BIN(_nbytes_0, >>, 1ull));
    Term _o_0[1];
    if (spin_pf_fasta_depth(e, _o_0, U32_BIN(_a_0, +, 64ull)) == 0) {
      return 0;
    }
    Term _fv_0[1];
    _fv_0[0] = 0ull;
    Term _o_1[1];
    if (spin_pf_fasta_table(e, _o_1) == 0) {
      return 0;
    }
    o[0] = 0ull;
    o[1] = term_pak(CID_Nil, 0);
    o[2] = blk_new(e, 0, _o_0[0], 0, 1, _fv_0);
    o[3] = 0ull;
    o[4] = 0ull;
    o[5] = 0ull;
    o[6] = term_pak(CID_pf_fasta_SegNil, 0);
    o[7] = 0ull;
    o[8] = _k_0;
    o[9] = term_pak(CID_pf_fasta_RawNil, 0);
    o[10] = term_pak(CID_Nil, 0);
    o[11] = 0ull;
    o[12] = _o_1[0];
  break;
  }
  return 1;
}

INLINE Term spin_pf_fasta_feed(Env e, THR Term* o, Term r0, Term r1, u32 r2, Term r3, Term r4, u32 r5, u32 r6, u32 r7, Term r8, u32 r9, u32 r10, Term r11, Term r12, u32 r13, Term r14) {
  Term _n_0 = r0;
  Term _xs_0 = r1;
  u32 _st_0 = r2;
  Term _st_1 = r3;
  Term _st_2 = r4;
  u32 _st_3 = r5;
  u32 _st_4 = r6;
  u32 _st_5 = r7;
  Term _st_6 = r8;
  u32 _st_7 = r9;
  u32 _st_8 = r10;
  Term _st_9 = r11;
  Term _st_10 = r12;
  u32 _st_11 = r13;
  Term _st_12 = r14;
  WL_SPIN
    if (_n_0 == 0) {
      if (term_aux(_xs_0) == CID_Nil) {
        o[0] = _st_0;
        o[1] = _st_1;
        o[2] = _st_2;
        o[3] = _st_3;
        o[4] = _st_4;
        o[5] = _st_5;
        o[6] = _st_6;
        o[7] = _st_7;
        o[8] = _st_8;
        o[9] = _st_9;
        o[10] = _st_10;
        o[11] = _st_11;
        o[12] = _st_12;
      } else {
        term_sink(e, _xs_0);
        o[0] = _st_0;
        o[1] = _st_1;
        o[2] = _st_2;
        o[3] = _st_3;
        o[4] = _st_4;
        o[5] = _st_5;
        o[6] = _st_6;
        o[7] = _st_7;
        o[8] = _st_8;
        o[9] = _st_9;
        o[10] = _st_10;
        o[11] = _st_11;
        o[12] = _st_12;
      }
    } else {
      Term _p_0 = (_n_0 - 1);
      if (term_aux(_xs_0) == CID_Nil) {
        o[0] = _st_0;
        o[1] = _st_1;
        o[2] = _st_2;
        o[3] = _st_3;
        o[4] = _st_4;
        o[5] = _st_5;
        o[6] = _st_6;
        o[7] = _st_7;
        o[8] = _st_8;
        o[9] = _st_9;
        o[10] = _st_10;
        o[11] = _st_11;
        o[12] = _st_12;
      } else {
        Term _fb_0[2];
        u64 _sp_0 = ctr_take(e, _xs_0, 2, _fb_0);
        Term _f_0 = _fb_0[0];
        Term _f_1 = _fb_0[1];
        Term _o_0[13];
        if (spin_pf_fasta_get_mode(e, _o_0, _st_0, _st_1, _st_2, _st_3, _st_4, _st_5, _st_6, _st_7, _st_8, _st_9, _st_10, _st_11) == 0) {
          return 0;
        }
        Term _at_0 = blk_loc(e.mem, _st_12);
        Term _at_1 = blk_at(_st_12, _f_0, 0);
        u32 _c_0 = blk_read(e.mem, 0, _at_0, _at_1 + 0);
        Term _o_1[13];
        if (spin_pf_fasta_step_at(e, _o_1, _f_0, (u32)_o_0[0], _o_0[1], _o_0[2], (u32)_o_0[3], (u32)_o_0[4], (u32)_o_0[5], _o_0[6], (u32)_o_0[7], (u32)_o_0[8], _o_0[9], _o_0[10], (u32)_o_0[11], (u32)_o_0[12], _st_12, _c_0) == 0) {
          return 0;
        }
        Term _o_2[13];
        if (spin_pf_fasta_chunk_pair(e, _o_2, (u32)_o_1[0], _o_1[1], _o_1[2], (u32)_o_1[3], (u32)_o_1[4], (u32)_o_1[5], _o_1[6], (u32)_o_1[7], (u32)_o_1[8], _o_1[9], _o_1[10], (u32)_o_1[11], _o_1[12]) == 0) {
          return 0;
        }
        spare_free(e, 1, _sp_0);
        r0 = _p_0;
        r1 = _f_1;
        r2 = (u32)_o_2[0];
        r3 = _o_2[1];
        r4 = _o_2[2];
        r5 = (u32)_o_2[3];
        r6 = (u32)_o_2[4];
        r7 = (u32)_o_2[5];
        r8 = _o_2[6];
        r9 = (u32)_o_2[7];
        r10 = (u32)_o_2[8];
        r11 = _o_2[9];
        r12 = _o_2[10];
        r13 = (u32)_o_2[11];
        r14 = _o_2[12];
        _n_0 = r0;
        _xs_0 = r1;
        _st_0 = r2;
        _st_1 = r3;
        _st_2 = r4;
        _st_3 = r5;
        _st_4 = r6;
        _st_5 = r7;
        _st_6 = r8;
        _st_7 = r9;
        _st_8 = r10;
        _st_9 = r11;
        _st_10 = r12;
        _st_11 = r13;
        _st_12 = r14;
        WL_AGAIN(spin_pf_fasta_feed);
      }
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_fasta_pc_fin(Env e, THR Term* o, u32 r0, Term r1, Term r2, u32 r3, u32 r4, u32 r5, Term r6, u32 r7, u32 r8, Term r9, Term r10, u32 r11, Term r12) {
  u32 _st_0 = r0;
  Term _st_1 = r1;
  Term _st_2 = r2;
  u32 _st_3 = r3;
  u32 _st_4 = r4;
  u32 _st_5 = r5;
  Term _st_6 = r6;
  u32 _st_7 = r7;
  u32 _st_8 = r8;
  Term _st_9 = r9;
  Term _st_10 = r10;
  u32 _st_11 = r11;
  Term _st_12 = r12;
  for (;;) {
    term_sink(e, _st_12);
    Term _o_0[13];
    if (spin_pf_fasta_get_mode(e, _o_0, _st_0, _st_1, _st_2, _st_3, _st_4, _st_5, _st_6, _st_7, _st_8, _st_9, _st_10, _st_11) == 0) {
      return 0;
    }
    Term _o_1[12];
    if (spin_pf_fasta_final_m(e, _o_1, (u32)_o_0[0], _o_0[1], _o_0[2], (u32)_o_0[3], (u32)_o_0[4], (u32)_o_0[5], _o_0[6], (u32)_o_0[7], (u32)_o_0[8], _o_0[9], _o_0[10], (u32)_o_0[11], (u32)_o_0[12]) == 0) {
      return 0;
    }
    Term _o_2[3];
    if (spin_pf_fasta_pc_of(e, _o_2, (u32)_o_1[0], _o_1[1], _o_1[2], (u32)_o_1[3], (u32)_o_1[4], (u32)_o_1[5], _o_1[6], (u32)_o_1[7], (u32)_o_1[8], _o_1[9], _o_1[10], (u32)_o_1[11]) == 0) {
      return 0;
    }
    o[0] = _o_2[0];
    o[1] = _o_2[1];
    o[2] = (u32)_o_2[2];
  break;
  }
  return 1;
}

INLINE Term spin_pf_fasta_cl_rev(Env e, THR Term* o, Term r0, Term r1) {
  Term _xs_0 = r0;
  Term _acc_0 = r1;
  WL_SPIN
    if (term_aux(_xs_0) == CID_Nil) {
      o[0] = _acc_0;
    } else {
      Term _fb_0[2];
      u64 _sp_0 = ctr_take(e, _xs_0, 2, _fb_0);
      Term _f_0 = _fb_0[0];
      Term _f_1 = _fb_0[1];
      u64 _nd_0 = _sp_0 >= HEAP_OFF ? _sp_0 : heap_alloc(e, 1);
      e.mem[_nd_0 + 0] = rfc_seal(e, _f_0);
      e.mem[_nd_0 + 1] = rfc_seal(e, _acc_0);
      r0 = _f_1;
      r1 = term_ctr(CID_Con, _nd_0);
      _xs_0 = r0;
      _acc_0 = r1;
      WL_AGAIN(spin_pf_fasta_cl_rev);
    }
  break;
  }
  return 1;
}

INLINE Term spin_tree_fst(Env e, THR Term* o, Term r0, Term r1) {
  Term _r_0 = r0;
  Term _r_1 = r1;
  for (;;) {
    term_sink(e, _r_1);
    o[0] = _r_0;
  break;
  }
  return 1;
}

INLINE Term spin_pf_core_pr_st(Env e, THR Term* o, Term r0, Term r1) {
  Term _pr_0 = r0;
  Term _pr_1 = r1;
  for (;;) {
    term_sink(e, _pr_1);
    o[0] = _pr_0;
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_dec_parse(Env e, THR Term* o, Term r0) {
  Term _t_0 = r0;
  for (;;) {
    Term _o_0[7];
    if (spin_pf_num_ds_go(e, _o_0, _t_0, 0ull, term_pak(CID_Nil, 0), 0ull, 0, 0ull, 1, 0) == 0) {
      return 0;
    }
    Term _o_1[5];
    if (spin_pf_num_ds_fin(e, _o_1, (u32)_o_0[0], _o_0[1], (u32)_o_0[2], (u32)_o_0[3], (u32)_o_0[4], (u32)_o_0[5], (u32)_o_0[6]) == 0) {
      return 0;
    }
    o[0] = (u32)_o_1[0];
    o[1] = _o_1[1];
    o[2] = (u32)_o_1[2];
    o[3] = (u32)_o_1[3];
    o[4] = (u32)_o_1[4];
  break;
  }
  return 1;
}

INLINE Term spin_str_bytes(Env e, THR Term* o, Term r0, Term r1) {
  Term _s_0 = r0;
  Term _acc_0 = r1;
  WL_SPIN
    if (term_aux(_s_0) == CID_SNil) {
      Term _o_0[1];
      if (spin_pf_fasta_bytes_reverse(e, _o_0, _acc_0, term_pak(CID_Nil, 0)) == 0) {
        return 0;
      }
      o[0] = _o_0[0];
    } else {
      Term _fb_0[2];
      u64 _sp_0 = ctr_take(e, _s_0, 2, _fb_0);
      u32 _f_0 = _fb_0[0];
      Term _f_1 = _fb_0[1];
      u64 _nd_0 = _sp_0 >= HEAP_OFF ? _sp_0 : heap_alloc(e, 1);
      e.mem[_nd_0 + 0] = rfc_seal(e, _f_0);
      e.mem[_nd_0 + 1] = rfc_seal(e, _acc_0);
      r0 = _f_1;
      r1 = term_ctr(CID_Con, _nd_0);
      _s_0 = r0;
      _acc_0 = r1;
      WL_AGAIN(spin_str_bytes);
    }
  break;
  }
  return 1;
}

INLINE Term spin_IO_try(Env e, THR Term* o, Term r0) {
  Term _act_0 = r0;
  for (;;) {
    u64 _nd_0 = heap_alloc(e, 0);
    e.mem[_nd_0 + 0] = _act_0;
    o[0] = term_clo(FID_spin_IO_try_c0, _nd_0);
  break;
  }
  return 1;
}

INLINE Term spin_is_done(Env e, THR Term* o, u32 r0, Term r1, Term r2) {
  u32 _r_0 = r0;
  Term _r_1 = r1;
  Term _r_2 = r2;
  for (;;) {
    if (_r_0 == 0) {
      term_sink(e, _r_2);
      o[0] = 0;
    } else {
      term_sink(e, _r_1);
      o[0] = 1;
    }
  break;
  }
  return 1;
}

INLINE Term spin_run_n(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, u32 r9, u32 r10, u32 r11, u32 r12, u32 r13, u32 r14, u32 r15, u32 r16, u32 r17, u32 r18, u32 r19, u32 r20, u32 r21, u32 r22, u32 r23) {
  u32 _r_0 = r0;
  u32 _r_1 = r1;
  u32 _r_2 = r2;
  u32 _r_3 = r3;
  u32 _r_4 = r4;
  u32 _r_5 = r5;
  u32 _r_6 = r6;
  u32 _r_7 = r7;
  u32 _r_8 = r8;
  u32 _r_9 = r9;
  u32 _r_10 = r10;
  u32 _r_11 = r11;
  u32 _r_12 = r12;
  u32 _r_13 = r13;
  u32 _r_14 = r14;
  u32 _r_15 = r15;
  u32 _r_16 = r16;
  u32 _r_17 = r17;
  u32 _r_18 = r18;
  u32 _r_19 = r19;
  u32 _r_20 = r20;
  u32 _r_21 = r21;
  u32 _r_22 = r22;
  u32 _r_23 = r23;
  for (;;) {
    o[0] = _r_16;
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_ds_go(Env e, THR Term* o, Term r0, u32 r1, Term r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7) {
  Term _t_0 = r0;
  u32 _s_0 = r1;
  Term _s_1 = r2;
  u32 _s_2 = r3;
  u32 _s_3 = r4;
  u32 _s_4 = r5;
  u32 _s_5 = r6;
  u32 _s_6 = r7;
  WL_SPIN
    if (term_aux(_t_0) == CID_SNil) {
      o[0] = _s_0;
      o[1] = _s_1;
      o[2] = _s_2;
      o[3] = _s_3;
      o[4] = _s_4;
      o[5] = _s_5;
      o[6] = _s_6;
    } else {
      u64 _sp_0 = term_peek(e.mem, _t_0);
      u32 _f_0 = e.mem[_sp_0 + 0];
      Term _f_1 = e.mem[_sp_0 + 1];
      Term _o_0[1];
      if (spin_Bool_and(e, _o_0, U32_BIN(_f_0, >=, 48ull), U32_BIN(_f_0, <=, 57ull)) == 0) {
        return 0;
      }
      Term _a_0 = U32_BIN(_f_0, ==, 101ull);
      Term _a_1 = U32_BIN(_f_0, ==, 69ull);
      Term _a_2 = U32_BIN(_f_0, ==, 43ull);
      Term _a_3 = U32_BIN(_f_0, ==, 45ull);
      Term _o_1[7];
      if (spin_pf_num_ds_char(e, _o_1, (u32)_o_0[0], U32_BIN(_f_0, ==, 46ull), ((_a_0) | (_a_1)), ((_a_2) | (_a_3)), _f_0, _s_0, _s_1, _s_2, _s_3, _s_4, _s_5, _s_6) == 0) {
        return 0;
      }
      r0 = _f_1;
      r1 = (u32)_o_1[0];
      r2 = _o_1[1];
      r3 = (u32)_o_1[2];
      r4 = (u32)_o_1[3];
      r5 = (u32)_o_1[4];
      r6 = (u32)_o_1[5];
      r7 = (u32)_o_1[6];
      _t_0 = r0;
      _s_0 = r1;
      _s_1 = r2;
      _s_2 = r3;
      _s_3 = r4;
      _s_4 = r5;
      _s_5 = r6;
      _s_6 = r7;
      WL_AGAIN(spin_pf_num_ds_go);
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_ds_fin(Env e, THR Term* o, u32 r0, Term r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6) {
  u32 _s_0 = r0;
  Term _s_1 = r1;
  u32 _s_2 = r2;
  u32 _s_3 = r3;
  u32 _s_4 = r4;
  u32 _s_5 = r5;
  u32 _s_6 = r6;
  for (;;) {
    Term _o_0[1];
    if (spin_Bool_and(e, _o_0, _s_5, _s_6) == 0) {
      return 0;
    }
    Term _o_1[1];
    if (spin_Bool_and(e, _o_1, (u32)_o_0[0], U32_BIN(_s_0, !=, 2ull)) == 0) {
      return 0;
    }
    Term _o_2[1];
    if (spin_pf_num_u32_rev(e, _o_2, _s_1, term_pak(CID_Nil, 0)) == 0) {
      return 0;
    }
    o[0] = (u32)_o_1[0];
    o[1] = _o_2[0];
    o[2] = _s_2;
    o[3] = _s_3;
    o[4] = _s_4;
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_digits_val(Env e, THR Term* o, Term r0, u32 r1, u32 r2, u32 r3, u32 r4) {
  Term _xs_0 = r0;
  u32 _acc_0 = r1;
  u32 _acc_1 = r2;
  u32 _used_0 = r3;
  u32 _dropped_0 = r4;
  WL_SPIN
    if (term_aux(_xs_0) == CID_Nil) {
      o[0] = _acc_0;
      o[1] = _acc_1;
      o[2] = _dropped_0;
    } else {
      Term _fb_0[2];
      u64 _sp_0 = ctr_take(e, _xs_0, 2, _fb_0);
      Term _f_0 = _fb_0[0];
      Term _f_1 = _fb_0[1];
      u32 _take_0 = U32_BIN(_used_0, <, 18ull);
      Term _o_0[2];
      if (spin_pf_num_mul64lo(e, _o_0, _acc_0, _acc_1, 0ull, 10ull) == 0) {
        return 0;
      }
      Term _o_1[2];
      if (spin_pf_num_add64(e, _o_1, (u32)_o_0[0], (u32)_o_0[1], 0ull, _f_0) == 0) {
        return 0;
      }
      Term _o_2[2];
      if (spin_pf_num_w2sel(e, _o_2, _take_0, (u32)_o_1[0], (u32)_o_1[1], _acc_0, _acc_1) == 0) {
        return 0;
      }
      Term _o_3[1];
      if (spin_pf_num_b2u(e, _o_3, _take_0) == 0) {
        return 0;
      }
      Term _o_4[1];
      if (spin_Bool_not(e, _o_4, _take_0) == 0) {
        return 0;
      }
      Term _o_5[1];
      if (spin_pf_num_b2u(e, _o_5, (u32)_o_4[0]) == 0) {
        return 0;
      }
      spare_free(e, 1, _sp_0);
      r0 = _f_1;
      r1 = (u32)_o_2[0];
      r2 = (u32)_o_2[1];
      r3 = U32_BIN(_used_0, +, (u32)_o_3[0]);
      r4 = U32_BIN(_dropped_0, +, (u32)_o_5[0]);
      _xs_0 = r0;
      _acc_0 = r1;
      _acc_1 = r2;
      _used_0 = r3;
      _dropped_0 = r4;
      WL_AGAIN(spin_pf_num_digits_val);
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_dv_make(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5) {
  u32 _dv_0 = r0;
  u32 _dv_1 = r1;
  u32 _dv_2 = r2;
  u32 _nfrac_0 = r3;
  u32 _eneg_0 = r4;
  u32 _ex_0 = r5;
  for (;;) {
    Term _o_0[1];
    if (spin_pf_num_sel(e, _o_0, _eneg_0, 0ull, _ex_0) == 0) {
      return 0;
    }
    u32 _pos_0 = U32_BIN((u32)_o_0[0], +, _dv_2);
    Term _o_1[1];
    if (spin_pf_num_sel(e, _o_1, _eneg_0, _ex_0, 0ull) == 0) {
      return 0;
    }
    u32 _neg_0 = U32_BIN((u32)_o_1[0], +, _nfrac_0);
    Term _o_2[1];
    if (spin_pf_num_sel(e, _o_2, U32_BIN(_pos_0, >, _neg_0), U32_BIN(_pos_0, -, _neg_0), 0ull) == 0) {
      return 0;
    }
    Term _o_3[1];
    if (spin_pf_num_sel(e, _o_3, U32_BIN(_neg_0, >, _pos_0), U32_BIN(_neg_0, -, _pos_0), 0ull) == 0) {
      return 0;
    }
    Term _o_4[1];
    if (spin_U32_min(e, _o_4, (u32)_o_2[0], 20ull) == 0) {
      return 0;
    }
    Term _o_5[2];
    if (spin_pf_num_pow10(e, _o_5, ((u64)((u32)_o_4[0])), _dv_0, _dv_1) == 0) {
      return 0;
    }
    Term _o_6[4];
    if (spin_pf_num_dv_scale(e, _o_6, ((u64)((u32)_o_3[0])), (u32)_o_5[0], (u32)_o_5[1], (u32)_o_3[0]) == 0) {
      return 0;
    }
    o[0] = (u32)_o_6[0];
    o[1] = (u32)_o_6[1];
    o[2] = (u32)_o_6[2];
    o[3] = (u32)_o_6[3];
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_dec_value(Env e, THR Term* o, u32 r0, Term r1, u32 r2, u32 r3, u32 r4) {
  u32 _d_0 = r0;
  Term _d_1 = r1;
  u32 _d_2 = r2;
  u32 _d_3 = r3;
  u32 _d_4 = r4;
  for (;;) {
    Term _o_0[1];
    if (spin_pf_num_strip_zeros(e, _o_0, _d_1) == 0) {
      return 0;
    }
    Term _o_1[3];
    if (spin_pf_num_digits_val(e, _o_1, _o_0[0], 0ull, 0ull, 0ull, 0ull) == 0) {
      return 0;
    }
    Term _o_2[4];
    if (spin_pf_num_dv_make(e, _o_2, (u32)_o_1[0], (u32)_o_1[1], (u32)_o_1[2], _d_2, _d_3, _d_4) == 0) {
      return 0;
    }
    o[0] = (u32)_o_2[0];
    o[1] = (u32)_o_2[1];
    o[2] = (u32)_o_2[2];
    o[3] = (u32)_o_2[3];
  break;
  }
  return 1;
}

INLINE Term spin_pf_num_thr_of(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3) {
  u32 _dv_0 = r0;
  u32 _dv_1 = r1;
  u32 _dv_2 = r2;
  u32 _dv_3 = r3;
  for (;;) {
    Term _o_0[1];
    if (spin_pf_num_lt64(e, _o_0, _dv_0, _dv_1, _dv_2, _dv_3) == 0) {
      return 0;
    }
    Term _o_1[1];
    if (spin_Bool_not(e, _o_1, (u32)_o_0[0]) == 0) {
      return 0;
    }
    Term _o_2[2];
    if (spin_pf_num_w2sel(e, _o_2, (u32)_o_1[0], 0ull, 0ull, _dv_0, _dv_1) == 0) {
      return 0;
    }
    Term _o_3[2];
    if (spin_pf_num_frac64(e, _o_3, (u32)_o_2[0], (u32)_o_2[1], _dv_2, _dv_3) == 0) {
      return 0;
    }
    Term _o_4[2];
    if (spin_pf_num_w2sel(e, _o_4, (u32)_o_1[0], 0ull, 0ull, (u32)_o_3[0], (u32)_o_3[1]) == 0) {
      return 0;
    }
    o[0] = (u32)_o_1[0];
    o[1] = (u32)_o_4[0];
    o[2] = (u32)_o_4[1];
  break;
  }
  return 1;
}

INLINE Term spin_cfg_mk(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7) {
  u32 _k_0 = r0;
  u32 _t_0 = r1;
  u32 _t_1 = r2;
  u32 _t_2 = r3;
  u32 _dv_0 = r4;
  u32 _dv_1 = r5;
  u32 _dv_2 = r6;
  u32 _dv_3 = r7;
  for (;;) {
    Term _a_0 = U32_BIN(_k_0, *, 2ull);
    Term _o_0[1];
    if (spin_pf_core_sel(e, _o_0, U32_BIN(_k_0, >=, 16ull), U32_BIN(_a_0, -, 32ull), 0ull) == 0) {
      return 0;
    }
    Term _o_1[1];
    if (spin_pf_core_shl(e, _o_1, 1ull, (u32)_o_0[0]) == 0) {
      return 0;
    }
    Term _o_2[1];
    if (spin_pf_core_sel(e, _o_2, U32_BIN(_k_0, >=, 16ull), U32_BIN((u32)_o_1[0], -, 1ull), 0ull) == 0) {
      return 0;
    }
    Term _o_3[1];
    if (spin_pf_core_shl(e, _o_3, 1ull, U32_BIN(_k_0, *, 2ull)) == 0) {
      return 0;
    }
    Term _o_4[1];
    if (spin_pf_core_sel(e, _o_4, U32_BIN(_k_0, >=, 16ull), 4294967295ull, U32_BIN((u32)_o_3[0], -, 1ull)) == 0) {
      return 0;
    }
    Term _a_1 = U32_BIN(_k_0, *, 2ull);
    Term _o_5[1];
    if (spin_pf_core_sel(e, _o_5, U32_BIN(_k_0, >=, 17ull), U32_BIN(_a_1, -, 34ull), 0ull) == 0) {
      return 0;
    }
    Term _o_6[1];
    if (spin_pf_core_shl(e, _o_6, 1ull, (u32)_o_5[0]) == 0) {
      return 0;
    }
    Term _o_7[1];
    if (spin_pf_core_sel(e, _o_7, U32_BIN(_k_0, >=, 17ull), (u32)_o_6[0], 0ull) == 0) {
      return 0;
    }
    Term _a_2 = U32_BIN(_k_0, *, 2ull);
    Term _o_8[1];
    if (spin_pf_core_shl(e, _o_8, 1ull, U32_BIN(_a_2, -, 2ull)) == 0) {
      return 0;
    }
    Term _o_9[1];
    if (spin_pf_core_sel(e, _o_9, U32_BIN(_k_0, <=, 16ull), (u32)_o_8[0], 0ull) == 0) {
      return 0;
    }
    Term _o_10[1];
    if (spin_Bool_not(e, _o_10, _t_0) == 0) {
      return 0;
    }
    Term _o_11[2];
    if (spin_pf_num_frac_threshold(e, _o_11, _dv_0, _dv_1, _dv_2, _dv_3) == 0) {
      return 0;
    }
    Term _a_3 = U32_BIN(_k_0, +, 3ull);
    Term _a_4 = U32_BIN(_k_0, *, 2ull);
    Term _o_12[1];
    if (spin_pf_core_sel(e, _o_12, U32_BIN(_k_0, <, 20ull), U32_BIN(40ull, -, _a_4), 0ull) == 0) {
      return 0;
    }
    o[0] = _k_0;
    o[1] = (u32)_o_2[0];
    o[2] = (u32)_o_4[0];
    o[3] = (u32)_o_7[0];
    o[4] = (u32)_o_9[0];
    o[5] = 0ull;
    o[6] = 0ull;
    o[7] = 0ull;
    o[8] = (u32)_o_10[0];
    o[9] = (u32)_o_11[0];
    o[10] = (u32)_o_11[1];
    o[11] = (2ull >= 32 ? 0 : U32_BIN(_a_3, >>, 2ull));
    o[12] = (u32)_o_12[0];
  break;
  }
  return 1;
}

INLINE Term spin_lr_go(Env e, THR Term* o, Term r0, u32 r1, u32 r2, u32 r3) {
  Term _fuel_0 = r0;
  u32 _n_0 = r1;
  u32 _lr_0 = r2;
  u32 _ok_0 = r3;
  WL_SPIN
    if (_fuel_0 == 0) {
      if (_ok_0 == 1) {
        o[0] = _lr_0;
      } else {
        o[0] = _lr_0;
      }
    } else {
      Term _p_0 = (_fuel_0 - 1);
      if (_ok_0 == 1) {
        o[0] = _lr_0;
      } else {
        u32 _l2_0 = U32_BIN(_lr_0, +, 1ull);
        Term _o_0[1];
        if (spin_lr_ok(e, _o_0, _n_0, _l2_0) == 0) {
          return 0;
        }
        r0 = _p_0;
        r1 = _n_0;
        r2 = _l2_0;
        r3 = (u32)_o_0[0];
        _fuel_0 = r0;
        _n_0 = r1;
        _lr_0 = r2;
        _ok_0 = r3;
        WL_AGAIN(spin_lr_go);
      }
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_fasta_blen(Env e, THR Term* o, Term r0, u32 r1) {
  Term _xs_0 = r0;
  u32 _n_0 = r1;
  WL_SPIN
    if (term_aux(_xs_0) == CID_Nil) {
      o[0] = _n_0;
    } else {
      u64 _sp_0 = term_peek(e.mem, _xs_0);
      Term _f_0 = e.mem[_sp_0 + 0];
      Term _f_1 = e.mem[_sp_0 + 1];
      r0 = _f_1;
      r1 = U32_BIN(_n_0, +, 1ull);
      _xs_0 = r0;
      _n_0 = r1;
      WL_AGAIN(spin_pf_fasta_blen);
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_fasta_raws_onto(Env e, THR Term* o, Term r0, Term r1) {
  Term _xs_0 = r0;
  Term _acc_0 = r1;
  WL_SPIN
    if (term_aux(_xs_0) == CID_pf_fasta_RawNil) {
      o[0] = _acc_0;
    } else {
      u64 _sp_0 = term_loc(_xs_0);
      u32 _f_0 = e.mem[_sp_0 + 0];
      Term _f_1 = e.mem[_sp_0 + 1];
      Term _f_2 = e.mem[_sp_0 + 2];
      Term _f_3 = e.mem[_sp_0 + 3];
      u64 _nd_0 = _sp_0;
      e.mem[_nd_0 + 0] = _f_0;
      e.mem[_nd_0 + 1] = _f_1;
      e.mem[_nd_0 + 2] = _f_2;
      e.mem[_nd_0 + 3] = _acc_0;
      r0 = _f_3;
      r1 = term_ctr(CID_pf_fasta_RawCon, _nd_0);
      _xs_0 = r0;
      _acc_0 = r1;
      WL_AGAIN(spin_pf_fasta_raws_onto);
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_fasta_names_onto(Env e, THR Term* o, Term r0, Term r1) {
  Term _xs_0 = r0;
  Term _acc_0 = r1;
  WL_SPIN
    if (term_aux(_xs_0) == CID_Nil) {
      o[0] = _acc_0;
    } else {
      Term _fb_0[2];
      u64 _sp_0 = ctr_take(e, _xs_0, 2, _fb_0);
      Term _f_0 = _fb_0[0];
      Term _f_1 = _fb_0[1];
      u64 _nd_0 = _sp_0 >= HEAP_OFF ? _sp_0 : heap_alloc(e, 1);
      e.mem[_nd_0 + 0] = rfc_seal(e, _f_0);
      e.mem[_nd_0 + 1] = rfc_seal(e, _acc_0);
      r0 = _f_1;
      r1 = term_ctr(CID_Con, _nd_0);
      _xs_0 = r0;
      _acc_0 = r1;
      WL_AGAIN(spin_pf_fasta_names_onto);
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_fasta_raws_reverse(Env e, THR Term* o, Term r0, Term r1) {
  Term _xs_0 = r0;
  Term _acc_0 = r1;
  WL_SPIN
    if (term_aux(_xs_0) == CID_pf_fasta_RawNil) {
      o[0] = _acc_0;
    } else {
      u64 _sp_0 = term_loc(_xs_0);
      u32 _f_0 = e.mem[_sp_0 + 0];
      Term _f_1 = e.mem[_sp_0 + 1];
      Term _f_2 = e.mem[_sp_0 + 2];
      Term _f_3 = e.mem[_sp_0 + 3];
      u64 _nd_0 = _sp_0;
      e.mem[_nd_0 + 0] = _f_0;
      e.mem[_nd_0 + 1] = _f_1;
      e.mem[_nd_0 + 2] = _f_2;
      e.mem[_nd_0 + 3] = _acc_0;
      r0 = _f_3;
      r1 = term_ctr(CID_pf_fasta_RawCon, _nd_0);
      _xs_0 = r0;
      _acc_0 = r1;
      WL_AGAIN(spin_pf_fasta_raws_reverse);
    }
  break;
  }
  return 1;
}

INLINE Term spin_lp_of(Env e, THR Term* o, u32 r0) {
  u32 _total_0 = r0;
  for (;;) {
    Term _a_0 = U32_BIN(_total_0, +, 33554431ull);
    Term _o_0[1];
    if (spin_U32_max(e, _o_0, 1ull, (25ull >= 32 ? 0 : U32_BIN(_a_0, >>, 25ull))) == 0) {
      return 0;
    }
    Term _o_1[1];
    if (spin_pf_fasta_depth(e, _o_1, (u32)_o_0[0]) == 0) {
      return 0;
    }
    o[0] = ((u64)(u32)(_o_1[0]));
  break;
  }
  return 1;
}

INLINE Term spin_lr_of(Env e, THR Term* o, u32 r0) {
  u32 _n_0 = r0;
  for (;;) {
    Term _o_0[1];
    if (spin_lr_ok(e, _o_0, _n_0, 6ull) == 0) {
      return 0;
    }
    Term _o_1[1];
    if (spin_lr_go(e, _o_1, 10ull, _n_0, 6ull, (u32)_o_0[0]) == 0) {
      return 0;
    }
    o[0] = (u32)_o_1[0];
  break;
  }
  return 1;
}

INLINE Term spin_cfg_of(Env e, THR Term* o, u32 r0, Term r1) {
  u32 _k_0 = r0;
  Term _frac_0 = r1;
  for (;;) {
    Term _o_0[5];
    if (spin_pf_num_dec_parse(e, _o_0, _frac_0) == 0) {
      return 0;
    }
    Term _o_1[4];
    if (spin_pf_num_dec_value(e, _o_1, (u32)_o_0[0], _o_0[1], (u32)_o_0[2], (u32)_o_0[3], (u32)_o_0[4]) == 0) {
      return 0;
    }
    Term _o_2[3];
    if (spin_pf_num_thr_of(e, _o_2, (u32)_o_1[0], (u32)_o_1[1], (u32)_o_1[2], (u32)_o_1[3]) == 0) {
      return 0;
    }
    Term _o_3[13];
    if (spin_cfg_mk(e, _o_3, _k_0, (u32)_o_2[0], (u32)_o_2[1], (u32)_o_2[2], (u32)_o_1[0], (u32)_o_1[1], (u32)_o_1[2], (u32)_o_1[3]) == 0) {
      return 0;
    }
    o[0] = (u32)_o_3[0];
    o[1] = (u32)_o_3[1];
    o[2] = (u32)_o_3[2];
    o[3] = (u32)_o_3[3];
    o[4] = (u32)_o_3[4];
    o[5] = (u32)_o_3[5];
    o[6] = (u32)_o_3[6];
    o[7] = (u32)_o_3[7];
    o[8] = (u32)_o_3[8];
    o[9] = (u32)_o_3[9];
    o[10] = (u32)_o_3[10];
    o[11] = (u32)_o_3[11];
    o[12] = (u32)_o_3[12];
  break;
  }
  return 1;
}

INLINE Term spin_cfg_bits(Env e, THR Term* o, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7, u32 r8, u32 r9, u32 r10, u32 r11, u32 r12, u32 r13, u32 r14) {
  u32 _c_0 = r0;
  u32 _c_1 = r1;
  u32 _c_2 = r2;
  u32 _c_3 = r3;
  u32 _c_4 = r4;
  u32 _c_5 = r5;
  u32 _c_6 = r6;
  u32 _c_7 = r7;
  u32 _c_8 = r8;
  u32 _c_9 = r9;
  u32 _c_10 = r10;
  u32 _c_11 = r11;
  u32 _c_12 = r12;
  u32 _lb_0 = r13;
  u32 _lq_0 = r14;
  for (;;) {
    o[0] = _c_0;
    o[1] = _c_1;
    o[2] = _c_2;
    o[3] = _c_3;
    o[4] = _c_4;
    o[5] = _lb_0;
    o[6] = _lq_0;
    o[7] = _c_7;
    o[8] = _c_8;
    o[9] = _c_9;
    o[10] = _c_10;
    o[11] = _c_11;
    o[12] = _c_12;
  break;
  }
  return 1;
}

INLINE Term spin_pf_fasta_pl_go(Env e, THR Term* o, Term r0, Term r1, Term r2, u32 r3) {
  Term _xs_0 = r0;
  Term _rs_0 = r1;
  Term _ns_0 = r2;
  u32 _n_0 = r3;
  WL_SPIN
    if (term_aux(_xs_0) == CID_pf_fasta_PLNil) {
      o[0] = _rs_0;
      o[1] = _ns_0;
      o[2] = _n_0;
    } else {
      u64 _sp_0 = term_loc(_xs_0);
      Term _f_0 = e.mem[_sp_0 + 0];
      Term _f_1 = e.mem[_sp_0 + 1];
      u32 _f_2 = e.mem[_sp_0 + 2];
      Term _f_3 = e.mem[_sp_0 + 3];
      Term _o_0[1];
      if (spin_pf_fasta_raws_onto(e, _o_0, _f_0, _rs_0) == 0) {
        return 0;
      }
      Term _o_1[1];
      if (spin_pf_fasta_names_onto(e, _o_1, _f_1, _ns_0) == 0) {
        return 0;
      }
      heap_free(e, 2, _sp_0);
      r0 = _f_3;
      r1 = _o_0[0];
      r2 = _o_1[0];
      r3 = U32_BIN(_n_0, +, _f_2);
      _xs_0 = r0;
      _rs_0 = r1;
      _ns_0 = r2;
      _n_0 = r3;
      WL_AGAIN(spin_pf_fasta_pl_go);
    }
  break;
  }
  return 1;
}

INLINE Term spin_IO_pass(Env e, THR Term* o, u32 r0, Term r1, Term r2) {
  u32 _r_0 = r0;
  Term _r_1 = r1;
  Term _r_2 = r2;
  for (;;) {
    if (_r_0 == 1) {
      u64 _nd_0 = heap_alloc(e, 0);
      e.mem[_nd_0 + 0] = _r_1;
      o[0] = term_clo(FID_spin_IO_pass_c0, _nd_0);
    } else {
      u64 _nd_1 = heap_alloc(e, 1);
      e.mem[_nd_1 + 0] = _r_1;
      e.mem[_nd_1 + 1] = _r_2;
      o[0] = term_clo(FID_spin_IO_pass_c1, _nd_1);
    }
  break;
  }
  return 1;
}

INLINE Term spin_raws_sum(Env e, THR Term* o, Term r0, Term r1, u32 r2) {
  Term _xs_0 = r0;
  Term _acc_0 = r1;
  u32 _sum_0 = r2;
  WL_SPIN
    if (term_aux(_xs_0) == CID_pf_fasta_RawNil) {
      Term _o_0[1];
      if (spin_pf_fasta_raws_reverse(e, _o_0, _acc_0, term_pak(CID_pf_fasta_RawNil, 0)) == 0) {
        return 0;
      }
      o[0] = _o_0[0];
      o[1] = _sum_0;
    } else {
      u64 _sp_0 = term_loc(_xs_0);
      u32 _f_0 = e.mem[_sp_0 + 0];
      Term _f_1 = e.mem[_sp_0 + 1];
      Term _f_2 = e.mem[_sp_0 + 2];
      Term _f_3 = e.mem[_sp_0 + 3];
      u64 _nd_0 = _sp_0;
      e.mem[_nd_0 + 0] = _f_0;
      e.mem[_nd_0 + 1] = _f_1;
      e.mem[_nd_0 + 2] = _f_2;
      e.mem[_nd_0 + 3] = _acc_0;
      r0 = _f_3;
      r1 = term_ctr(CID_pf_fasta_RawCon, _nd_0);
      r2 = U32_BIN(_sum_0, +, _f_0);
      _xs_0 = r0;
      _acc_0 = r1;
      _sum_0 = r2;
      WL_AGAIN(spin_raws_sum);
    }
  break;
  }
  return 1;
}

INLINE Term spin_pf_fasta_fa_parsed(Env e, THR Term* o, u32 r0, Term r1, Term r2) {
  u32 _k_0 = r0;
  Term _fa_0 = r1;
  Term _fa_1 = r2;
  for (;;) {
    Term _o_0[3];
    if (spin_pf_fasta_piece_all(e, _o_0, _k_0, _fa_0) == 0) {
      return 0;
    }
    u64 _nd_0 = heap_alloc(e, 2);
    e.mem[_nd_0 + 0] = _o_0[0];
    e.mem[_nd_0 + 1] = _o_0[1];
    e.mem[_nd_0 + 2] = (u32)_o_0[2];
    e.mem[_nd_0 + 3] = _fa_1;
    Term _o_1[3];
    if (spin_pf_fasta_pl_go(e, _o_1, term_ctr(CID_pf_fasta_PLCon, _nd_0), term_pak(CID_pf_fasta_RawNil, 0), term_pak(CID_Nil, 0), 0ull) == 0) {
      return 0;
    }
    o[0] = _o_1[0];
    o[1] = _o_1[1];
    o[2] = (u32)_o_1[2];
  break;
  }
  return 1;
}

INLINE Term spin_Maybe_default(Env e, THR Term* o, u32 r0, Term r1, Term r2) {
  u32 _m_0 = r0;
  Term _m_1 = r1;
  Term _d_0 = r2;
  for (;;) {
    if (_m_0 == 0) {
      o[0] = _d_0;
    } else {
      term_sink(e, _d_0);
      o[0] = _m_1;
    }
  break;
  }
  return 1;
}

INLINE Term spin_Char_is_eq(Env e, THR Term* o, u32 r0, u32 r1) {
  u32 _a_0 = r0;
  u32 _b_0 = r1;
  for (;;) {
    o[0] = U32_BIN(_a_0, ==, _b_0);
  break;
  }
  return 1;
}

INLINE Term spin_pick_s(Env e, THR Term* o, u32 r0, Term r1, Term r2) {
  u32 _c_0 = r0;
  Term _a_0 = r1;
  Term _b_0 = r2;
  for (;;) {
    if (_c_0 == 1) {
      term_sink(e, _b_0);
      o[0] = _a_0;
    } else {
      term_sink(e, _a_0);
      o[0] = _b_0;
    }
  break;
  }
  return 1;
}

INLINE Term spin_drop1(Env e, THR Term* o, Term r0) {
  Term _xs_0 = r0;
  for (;;) {
    if (term_aux(_xs_0) == CID_Nil) {
      o[0] = term_pak(CID_Nil, 0);
    } else {
      Term _fb_0[2];
      u64 _sp_0 = ctr_take(e, _xs_0, 2, _fb_0);
      Term _f_0 = _fb_0[0];
      Term _f_1 = _fb_0[1];
      term_sink(e, _f_0);
      o[0] = _f_1;
      spare_free(e, 1, _sp_0);
    }
  break;
  }
  return 1;
}

// Work
// ====

// A host self-jump is a tail call: as a loop, clang hoists constants badly.
#if !DEVICE
#undef  WL_SPIN
#undef  WL_SPUN
#undef  WL_AGAIN
#define WL_SPIN
#define WL_SPUN
#define WL_AGAIN    WL_JMP

typedef Term (PRESERVE(preserve_none) *WlFn)(WL_SIG);
#define WL_X(F) WL_FN WL_##F(WL_SIG);
WL_TABLE WL_X(FID_ENTER)
#undef WL_X
#define WL_X(F) WL_##F,
static const WlFn wl_tab[] = { WL_TABLE };
#undef WL_X
FAR Term work_loop(Env e, DEV Term* sp, Term t, u32 seq);
#endif

static Term work_loop(Env e, DEV Term* sp, Term t, u32 seq) {
  WL_BANK
  u32 rn = 0;
  r0 = t;
#if DEVICE
  u32 fid   = FID_ENTER;
  WL_SPIN
  switch (fid) {
#else
  return WL_FID_ENTER(WL_ALL);
}
#endif

// Segments
// ========

// A task enters through its words: a continuation's results ride r0..
// and its parameters the stack; any other segment's parameters ride r0..

#if !DEVICE
  WL_CASE(FID_pf_num_exp2)
    u32 _x_0 = r0;
    WL_OPEN
    if (seq) {
      WL_ROOM(2);
      STK(0) = _x_0;
      STK(1) = FID_pf_num_exp2_k1;
      WL_PUSHN(2);
    } else {
      u64 _t_0 = task_node(e, FID_pf_num_exp2_k1, WL_CONT, WL_IDX, 1);
      e.mem[_t_0 + 0] = _x_0;
      WL_CONT = term_tsk(FID_pf_num_exp2_k1, _t_0);
      WL_IDX = 1;
    }
    if (!DEVICE && !seq && fid_nofk(FID_U32_show)) {
      u64 _t_1 = task_node(e, FID_U32_show, WL_CONT, WL_IDX, 0);
      e.mem[_t_1 + 0] = _x_0;
      return term_tsk(FID_U32_show, _t_1);
    }
    r0 = _x_0;
    WL_JMP(FID_U32_show);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_num_exp2_k1)
    WL_POPN(1);
    u32 _x_1 = STK(0);
    Term _h_0 = r0;
    WL_OPEN
    Term _o_0[1];
    if (spin_Bool_pick(e, _o_0, U32_BIN(_x_1, <, 10ull), term_ctr(CID_SCon, STAT_OFF + 0), term_pak(CID_SNil, 0)) == 0) {
      return 0;
    }
    if (!DEVICE && !seq && fid_nofk(FID_String_append)) {
      u64 _t_2 = task_node(e, FID_String_append, WL_CONT, WL_IDX, 0);
      e.mem[_t_2 + 0] = _o_0[0];
      e.mem[_t_2 + 1] = _h_0;
      return term_tsk(FID_String_append, _t_2);
    }
    r0 = _o_0[0];
    r1 = _h_0;
    WL_JMP(FID_String_append);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_num_sci_e)
    u32 _xneg_0 = r0;
    u32 _xa_0 = r1;
    WL_OPEN
    if (seq) {
      WL_ROOM(2);
      STK(0) = _xneg_0;
      STK(1) = FID_pf_num_sci_e_k1;
      WL_PUSHN(2);
    } else {
      u64 _t_0 = task_node(e, FID_pf_num_sci_e_k1, WL_CONT, WL_IDX, 1);
      e.mem[_t_0 + 0] = _xneg_0;
      WL_CONT = term_tsk(FID_pf_num_sci_e_k1, _t_0);
      WL_IDX = 1;
    }
    if (!DEVICE && !seq && fid_nofk(FID_pf_num_exp2)) {
      u64 _t_1 = task_node(e, FID_pf_num_exp2, WL_CONT, WL_IDX, 0);
      e.mem[_t_1 + 0] = _xa_0;
      return term_tsk(FID_pf_num_exp2, _t_1);
    }
    r0 = _xa_0;
    WL_JMP(FID_pf_num_exp2);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_num_sci_e_k1)
    WL_POPN(1);
    u32 _xneg_1 = STK(0);
    Term _h_0 = r0;
    WL_OPEN
    Term _o_0[1];
    if (spin_Bool_pick(e, _o_0, _xneg_1, term_ctr(CID_SCon, STAT_OFF + 2), term_ctr(CID_SCon, STAT_OFF + 4)) == 0) {
      return 0;
    }
    if (seq) {
      WL_ROOM(1);
      STK(0) = FID_pf_num_sci_e_k3;
      WL_PUSHN(1);
    } else {
      u64 _t_2 = task_node(e, FID_pf_num_sci_e_k3, WL_CONT, WL_IDX, 1);
      WL_CONT = term_tsk(FID_pf_num_sci_e_k3, _t_2);
      WL_IDX = 0;
    }
    if (!DEVICE && !seq && fid_nofk(FID_String_append)) {
      u64 _t_3 = task_node(e, FID_String_append, WL_CONT, WL_IDX, 0);
      e.mem[_t_3 + 0] = _o_0[0];
      e.mem[_t_3 + 1] = _h_0;
      return term_tsk(FID_String_append, _t_3);
    }
    r0 = _o_0[0];
    r1 = _h_0;
    WL_JMP(FID_String_append);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_num_sci_e_k3)
    Term _h_1 = r0;
    WL_OPEN
    if (!DEVICE && !seq && fid_nofk(FID_String_append)) {
      u64 _t_4 = task_node(e, FID_String_append, WL_CONT, WL_IDX, 0);
      e.mem[_t_4 + 0] = term_ctr(CID_SCon, STAT_OFF + 6);
      e.mem[_t_4 + 1] = _h_1;
      return term_tsk(FID_String_append, _t_4);
    }
    r0 = term_ctr(CID_SCon, STAT_OFF + 6);
    r1 = _h_1;
    WL_JMP(FID_String_append);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_fasta_take)
    Term _n_0 = r0;
    Term _xs_0 = r1;
    WL_OPEN
    WL_SPIN
    if (_n_0 == 0) {
      if (term_aux(_xs_0) == CID_Nil) {
        r0 = term_pak(CID_Nil, 0);
        WL_RETN(1);
      } else {
        r0 = term_pak(CID_Nil, 0);
        WL_RETN(1);
      }
    } else {
      Term _p_0 = (_n_0 - 1);
      if (term_aux(_xs_0) == CID_Nil) {
        r0 = term_pak(CID_Nil, 0);
        WL_RETN(1);
      } else {
        u64 _sp_0 = term_peek(e.mem, _xs_0);
        Term _f_0 = e.mem[_sp_0 + 0];
        Term _f_1 = e.mem[_sp_0 + 1];
        if (seq) {
          WL_ROOM(2);
          STK(0) = _f_0;
          STK(1) = FID_pf_fasta_take_k1;
          WL_PUSHN(2);
        } else {
          u64 _t_0 = task_node(e, FID_pf_fasta_take_k1, WL_CONT, WL_IDX, 1);
          e.mem[_t_0 + 0] = _f_0;
          WL_CONT = term_tsk(FID_pf_fasta_take_k1, _t_0);
          WL_IDX = 1;
        }
        r0 = _p_0;
        r1 = _f_1;
        _n_0 = r0;
        _xs_0 = r1;
        WL_AGAIN(FID_pf_fasta_take);
      }
    }
    WL_SPUN
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_fasta_take_k1)
    WL_POPN(1);
    u32 _f_2 = STK(0);
    Term _h_0 = r0;
    WL_OPEN
    u64 _nd_0 = heap_alloc(e, 1);
    e.mem[_nd_0 + 0] = rfc_seal(e, _f_2);
    e.mem[_nd_0 + 1] = rfc_seal(e, _h_0);
    r0 = term_ctr(CID_Con, _nd_0);
    WL_RETN(1);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_fasta_app)
    Term _xs_0 = r0;
    Term _ys_0 = r1;
    WL_OPEN
    WL_SPIN
    if (term_aux(_xs_0) == CID_Nil) {
      r0 = _ys_0;
      WL_RETN(1);
    } else {
      Term _fb_0[2];
      u64 _sp_0 = ctr_take(e, _xs_0, 2, _fb_0);
      Term _f_0 = _fb_0[0];
      Term _f_1 = _fb_0[1];
      spare_free(e, 1, _sp_0);
      if (seq) {
        WL_ROOM(2);
        STK(0) = _f_0;
        STK(1) = FID_pf_fasta_app_k1;
        WL_PUSHN(2);
      } else {
        u64 _t_0 = task_node(e, FID_pf_fasta_app_k1, WL_CONT, WL_IDX, 1);
        e.mem[_t_0 + 0] = _f_0;
        WL_CONT = term_tsk(FID_pf_fasta_app_k1, _t_0);
        WL_IDX = 1;
      }
      r0 = _f_1;
      r1 = _ys_0;
      _xs_0 = r0;
      _ys_0 = r1;
      WL_AGAIN(FID_pf_fasta_app);
    }
    WL_SPUN
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_fasta_app_k1)
    WL_POPN(1);
    u32 _f_2 = STK(0);
    Term _h_0 = r0;
    WL_OPEN
    u64 _nd_0 = heap_alloc(e, 1);
    e.mem[_nd_0 + 0] = rfc_seal(e, _f_2);
    e.mem[_nd_0 + 1] = rfc_seal(e, _h_0);
    r0 = term_ctr(CID_Con, _nd_0);
    WL_RETN(1);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_core_zipcons)
    Term _sample_0 = r0;
    Term _accs_0 = r1;
    WL_OPEN
    WL_SPIN
    if (term_aux(_sample_0) == CID_pf_core_BCon) {
      u64 _sp_0 = term_loc(_sample_0);
      u32 _f_0 = e.mem[_sp_0 + 0];
      u32 _f_1 = e.mem[_sp_0 + 1];
      Term _f_2 = e.mem[_sp_0 + 2];
      Term _f_3 = e.mem[_sp_0 + 3];
      if (term_aux(_accs_0) == CID_pf_core_GCon) {
        u64 _sp_1 = term_loc(_accs_0);
        u32 _f_4 = e.mem[_sp_1 + 0];
        Term _f_5 = e.mem[_sp_1 + 1];
        Term _f_6 = e.mem[_sp_1 + 2];
        heap_free(e, 2, _sp_1);
        heap_free(e, 2, _sp_0);
        if (seq) {
          WL_ROOM(6);
          STK(0) = _f_0;
          STK(1) = _f_1;
          STK(2) = _f_2;
          STK(3) = _f_4;
          STK(4) = _f_5;
          STK(5) = FID_pf_core_zipcons_k1;
          WL_PUSHN(6);
        } else {
          u64 _t_0 = task_node(e, FID_pf_core_zipcons_k1, WL_CONT, WL_IDX, 1);
          e.mem[_t_0 + 0] = _f_0;
          e.mem[_t_0 + 1] = _f_1;
          e.mem[_t_0 + 2] = _f_2;
          e.mem[_t_0 + 3] = _f_4;
          e.mem[_t_0 + 4] = _f_5;
          WL_CONT = term_tsk(FID_pf_core_zipcons_k1, _t_0);
          WL_IDX = 5;
        }
        r0 = _f_3;
        r1 = _f_6;
        _sample_0 = r0;
        _accs_0 = r1;
        WL_AGAIN(FID_pf_core_zipcons);
      } else {
        term_sink(e, _f_2);
        term_sink(e, _f_3);
        heap_free(e, 2, _sp_0);
        r0 = _accs_0;
        WL_RETN(1);
      }
    } else {
      term_sink(e, _sample_0);
      r0 = _accs_0;
      WL_RETN(1);
    }
    WL_SPUN
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_core_zipcons_k1)
    WL_POPN(5);
    u32 _f_7 = STK(0);
    u32 _f_8 = STK(1);
    Term _f_9 = STK(2);
    u32 _f_10 = STK(3);
    Term _f_11 = STK(4);
    Term _h_0 = r0;
    WL_OPEN
    Term _o_0[1];
    if (spin_pf_core_gq_cons(e, _o_0, _f_7, _f_8, _f_9, _f_10, _f_11, _h_0) == 0) {
      return 0;
    }
    r0 = _o_0[0];
    WL_RETN(1);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_core_par_apply)
    Term _dt_0 = r0;
    Term _gt_0 = r1;
    WL_OPEN
    WL_SPIN
    if (term_aux(_dt_0) == CID_pf_core_DTLeaf) {
      u64 _sp_0 = term_loc(_dt_0);
      u32 _f_0 = e.mem[_sp_0 + 0];
      u32 _f_1 = e.mem[_sp_0 + 1];
      u32 _f_2 = e.mem[_sp_0 + 2];
      u32 _f_3 = e.mem[_sp_0 + 3];
      Term _f_4 = e.mem[_sp_0 + 4];
      if (term_aux(_gt_0) == CID_pf_core_GTLeaf) {
        u64 _sp_1 = term_loc(_gt_0);
        u32 _f_5 = e.mem[_sp_1 + 0];
        Term _f_6 = e.mem[_sp_1 + 1];
        Term _o_0[3];
        if (spin_pf_core_ap_blks(e, _o_0, _f_6, _f_2, _f_3, _f_4) == 0) {
          return 0;
        }
        u64 _nd_0 = _sp_0;
        e.mem[_nd_0 + 0] = _f_0;
        e.mem[_nd_0 + 1] = _f_1;
        e.mem[_nd_0 + 2] = (u32)_o_0[0];
        e.mem[_nd_0 + 3] = (u32)_o_0[1];
        e.mem[_nd_0 + 4] = _o_0[2];
        heap_free(e, 1, _sp_1);
        r0 = term_ctr(CID_pf_core_DTLeaf, _nd_0);
        WL_RETN(1);
      } else {
        term_sink(e, _gt_0);
        u64 _nd_1 = _sp_0;
        e.mem[_nd_1 + 0] = _f_0;
        e.mem[_nd_1 + 1] = _f_1;
        e.mem[_nd_1 + 2] = _f_2;
        e.mem[_nd_1 + 3] = _f_3;
        e.mem[_nd_1 + 4] = _f_4;
        r0 = term_ctr(CID_pf_core_DTLeaf, _nd_1);
        WL_RETN(1);
      }
    } else if (term_aux(_dt_0) == CID_pf_core_DTNode) {
      u64 _sp_2 = term_loc(_dt_0);
      Term _f_7 = e.mem[_sp_2 + 0];
      Term _f_8 = e.mem[_sp_2 + 1];
      if (term_aux(_gt_0) == CID_pf_core_GTNode) {
        u64 _sp_3 = term_loc(_gt_0);
        Term _f_9 = e.mem[_sp_3 + 0];
        Term _f_10 = e.mem[_sp_3 + 1];
        heap_free(e, 1, _sp_3);
        heap_free(e, 1, _sp_2);
        if (!seq) {
          u64 _t_0 = task_node(e, FID_pf_core_par_apply_j0, WL_CONT, WL_IDX, 2);
          u64 _t_1 = task_node(e, FID_pf_core_par_apply, term_tsk(FID_pf_core_par_apply_j0, _t_0), 0, 0);
          e.mem[_t_1 + 0] = _f_7;
          e.mem[_t_1 + 1] = _f_9;
          e.mem[_t_0 + 0] = term_tsk(FID_pf_core_par_apply, _t_1);
          u64 _t_2 = task_node(e, FID_pf_core_par_apply, term_tsk(FID_pf_core_par_apply_j0, _t_0), 1, 0);
          e.mem[_t_2 + 0] = _f_8;
          e.mem[_t_2 + 1] = _f_10;
          e.mem[_t_0 + 1] = term_tsk(FID_pf_core_par_apply, _t_2);
          return term_tsk(FID_pf_core_par_apply_j0, _t_0);
        }
        WL_ROOM(3);
        STK(0) = _f_8;
        STK(1) = _f_10;
        STK(2) = FID_pf_core_par_apply_k1;
        WL_PUSHN(3);
        r0 = _f_7;
        r1 = _f_9;
        _dt_0 = r0;
        _gt_0 = r1;
        WL_AGAIN(FID_pf_core_par_apply);
      } else {
        term_sink(e, _gt_0);
        u64 _nd_2 = _sp_2;
        e.mem[_nd_2 + 0] = _f_7;
        e.mem[_nd_2 + 1] = _f_8;
        r0 = term_ctr(CID_pf_core_DTNode, _nd_2);
        WL_RETN(1);
      }
    } else {
      term_sink(e, _gt_0);
      r0 = _dt_0;
      WL_RETN(1);
    }
    WL_SPUN
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_core_par_apply_k1)
    Term _f_11 = STK(-2);
    Term _f_12 = STK(-1);
    Term _a_0 = r0;
    WL_OPEN
    WL_ROOM(2);
    STK(0) = _a_0;
    STK(1) = FID_pf_core_par_apply_k2;
    WL_PUSHN(2);
    if (!DEVICE && !seq && fid_nofk(FID_pf_core_par_apply)) {
      u64 _t_3 = task_node(e, FID_pf_core_par_apply, WL_CONT, WL_IDX, 0);
      e.mem[_t_3 + 0] = _f_11;
      e.mem[_t_3 + 1] = _f_12;
      return term_tsk(FID_pf_core_par_apply, _t_3);
    }
    r0 = _f_11;
    r1 = _f_12;
    WL_JMP(FID_pf_core_par_apply);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_core_par_apply_k2)
    WL_POPN(3);
    Term _a_1 = STK(2);
    Term _b_0 = r0;
    WL_OPEN
    if (!DEVICE && !seq && fid_nofk(FID_pf_core_par_apply_j0)) {
      u64 _t_4 = task_node(e, FID_pf_core_par_apply_j0, WL_CONT, WL_IDX, 0);
      e.mem[_t_4 + 0] = _a_1;
      e.mem[_t_4 + 1] = _b_0;
      return term_tsk(FID_pf_core_par_apply_j0, _t_4);
    }
    r0 = _a_1;
    r1 = _b_0;
    WL_JMP(FID_pf_core_par_apply_j0);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_core_par_apply_j0)
    Term _a_2 = r0;
    Term _b_1 = r1;
    WL_OPEN
    Term _o_1[1];
    if (spin_pf_core_dt_join(e, _o_1, _a_2, _b_1) == 0) {
      return 0;
    }
    r0 = _o_1[0];
    WL_RETN(1);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_bytes_rows)
    Term _xs_0 = r0;
    Term _acc_0 = r1;
    WL_OPEN
    WL_SPIN
    if (term_aux(_xs_0) == CID_Nil) {
      r0 = _acc_0;
      WL_RETN(1);
    } else {
      Term _fb_0[2];
      u64 _sp_0 = ctr_take(e, _xs_0, 2, _fb_0);
      Term _f_0 = _fb_0[0];
      Term _f_1 = _fb_0[1];
      spare_free(e, 1, _sp_0);
      if (seq) {
        WL_ROOM(2);
        STK(0) = _f_0;
        STK(1) = FID_bytes_rows_k1;
        WL_PUSHN(2);
      } else {
        u64 _t_0 = task_node(e, FID_bytes_rows_k1, WL_CONT, WL_IDX, 1);
        e.mem[_t_0 + 0] = _f_0;
        WL_CONT = term_tsk(FID_bytes_rows_k1, _t_0);
        WL_IDX = 1;
      }
      r0 = _f_1;
      r1 = _acc_0;
      _xs_0 = r0;
      _acc_0 = r1;
      WL_AGAIN(FID_bytes_rows);
    }
    WL_SPUN
  }}
#endif

#if !DEVICE
  WL_CASE(FID_bytes_rows_k1)
    WL_POPN(1);
    Term _f_2 = STK(0);
    Term _h_0 = r0;
    WL_OPEN
    u64 _nd_0 = heap_alloc(e, 1);
    e.mem[_nd_0 + 0] = rfc_seal(e, _f_2);
    e.mem[_nd_0 + 1] = rfc_seal(e, _h_0);
    r0 = term_ctr(CID_Con, _nd_0);
    WL_RETN(1);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_core_gq_new)
    Term _n_0 = r0;
    WL_OPEN
    WL_SPIN
    if (_n_0 == 0) {
      r0 = term_pak(CID_pf_core_GNil, 0);
      WL_RETN(1);
    } else {
      Term _p_0 = (_n_0 - 1);
      if (seq) {
        WL_ROOM(1);
        STK(0) = FID_pf_core_gq_new_k1;
        WL_PUSHN(1);
      } else {
        u64 _t_0 = task_node(e, FID_pf_core_gq_new_k1, WL_CONT, WL_IDX, 1);
        WL_CONT = term_tsk(FID_pf_core_gq_new_k1, _t_0);
        WL_IDX = 0;
      }
      r0 = _p_0;
      _n_0 = r0;
      WL_AGAIN(FID_pf_core_gq_new);
    }
    WL_SPUN
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_core_gq_new_k1)
    Term _h_0 = r0;
    WL_OPEN
    u64 _nd_0 = heap_alloc(e, 2);
    e.mem[_nd_0 + 0] = 0ull;
    e.mem[_nd_0 + 1] = term_pak(CID_pf_core_BNil, 0);
    e.mem[_nd_0 + 2] = _h_0;
    r0 = term_ctr(CID_pf_core_GCon, _nd_0);
    WL_RETN(1);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_core_bt_flat)
    Term _bt_0 = r0;
    Term _acc_0 = r1;
    WL_OPEN
    WL_SPIN
    if (term_aux(_bt_0) == CID_pf_core_BTNil) {
      r0 = _acc_0;
      WL_RETN(1);
    } else if (term_aux(_bt_0) == CID_pf_core_BTLeaf) {
      u64 _sp_0 = term_loc(_bt_0);
      Term _f_0 = e.mem[_sp_0 + 0];
      u64 _nd_0 = heap_alloc(e, 1);
      e.mem[_nd_0 + 0] = _f_0;
      e.mem[_nd_0 + 1] = _acc_0;
      heap_free(e, 0, _sp_0);
      r0 = term_ctr(CID_pf_core_BLCon, _nd_0);
      WL_RETN(1);
    } else {
      u64 _sp_1 = term_loc(_bt_0);
      Term _f_1 = e.mem[_sp_1 + 0];
      Term _f_2 = e.mem[_sp_1 + 1];
      heap_free(e, 1, _sp_1);
      if (seq) {
        WL_ROOM(2);
        STK(0) = _f_2;
        STK(1) = FID_pf_core_bt_flat_k1;
        WL_PUSHN(2);
      } else {
        u64 _t_0 = task_node(e, FID_pf_core_bt_flat_k1, WL_CONT, WL_IDX, 1);
        e.mem[_t_0 + 0] = _f_2;
        WL_CONT = term_tsk(FID_pf_core_bt_flat_k1, _t_0);
        WL_IDX = 1;
      }
      r0 = _f_1;
      r1 = _acc_0;
      _bt_0 = r0;
      _acc_0 = r1;
      WL_AGAIN(FID_pf_core_bt_flat);
    }
    WL_SPUN
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_core_bt_flat_k1)
    WL_POPN(1);
    Term _f_3 = STK(0);
    Term _h_0 = r0;
    WL_OPEN
    if (!DEVICE && !seq && fid_nofk(FID_pf_core_bt_flat)) {
      u64 _t_1 = task_node(e, FID_pf_core_bt_flat, WL_CONT, WL_IDX, 0);
      e.mem[_t_1 + 0] = _f_3;
      e.mem[_t_1 + 1] = _h_0;
      return term_tsk(FID_pf_core_bt_flat, _t_1);
    }
    r0 = _f_3;
    r1 = _h_0;
    WL_JMP(FID_pf_core_bt_flat);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_core_transpose)
    Term _rev_0 = r0;
    Term _accs_0 = r1;
    WL_OPEN
    if (term_aux(_rev_0) == CID_pf_core_BLNil) {
      r0 = _accs_0;
      WL_RETN(1);
    } else {
      u64 _sp_0 = term_loc(_rev_0);
      Term _f_0 = e.mem[_sp_0 + 0];
      Term _f_1 = e.mem[_sp_0 + 1];
      heap_free(e, 1, _sp_0);
      if (seq) {
        WL_ROOM(2);
        STK(0) = _f_1;
        STK(1) = FID_pf_core_transpose_k1;
        WL_PUSHN(2);
      } else {
        u64 _t_0 = task_node(e, FID_pf_core_transpose_k1, WL_CONT, WL_IDX, 1);
        e.mem[_t_0 + 0] = _f_1;
        WL_CONT = term_tsk(FID_pf_core_transpose_k1, _t_0);
        WL_IDX = 1;
      }
      if (!DEVICE && !seq && fid_nofk(FID_pf_core_zipcons)) {
        u64 _t_1 = task_node(e, FID_pf_core_zipcons, WL_CONT, WL_IDX, 0);
        e.mem[_t_1 + 0] = _f_0;
        e.mem[_t_1 + 1] = _accs_0;
        return term_tsk(FID_pf_core_zipcons, _t_1);
      }
      r0 = _f_0;
      r1 = _accs_0;
      WL_JMP(FID_pf_core_zipcons);
    }
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_core_transpose_k1)
    WL_POPN(1);
    Term _f_2 = STK(0);
    Term _h_0 = r0;
    WL_OPEN
    if (!DEVICE && !seq && fid_nofk(FID_pf_core_transpose)) {
      u64 _t_2 = task_node(e, FID_pf_core_transpose, WL_CONT, WL_IDX, 0);
      e.mem[_t_2 + 0] = _f_2;
      e.mem[_t_2 + 1] = _h_0;
      return term_tsk(FID_pf_core_transpose, _t_2);
    }
    r0 = _f_2;
    r1 = _h_0;
    WL_JMP(FID_pf_core_transpose);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_core_gq_tree)
    Term _d_0 = r0;
    Term _xs_0 = r1;
    WL_OPEN
    WL_SPIN
    if (_d_0 == 0) {
      if (term_aux(_xs_0) == CID_pf_core_GNil) {
        r0 = term_pak(CID_pf_core_GTNil, 0);
        r1 = term_pak(CID_pf_core_GNil, 0);
        WL_RETN(2);
      } else {
        u64 _sp_0 = term_loc(_xs_0);
        u32 _f_0 = e.mem[_sp_0 + 0];
        Term _f_1 = e.mem[_sp_0 + 1];
        Term _f_2 = e.mem[_sp_0 + 2];
        u64 _nd_0 = heap_alloc(e, 1);
        e.mem[_nd_0 + 0] = _f_0;
        e.mem[_nd_0 + 1] = _f_1;
        heap_free(e, 2, _sp_0);
        r0 = term_ctr(CID_pf_core_GTLeaf, _nd_0);
        r1 = _f_2;
        WL_RETN(2);
      }
    } else {
      Term _p_0 = (_d_0 - 1);
      if (seq) {
        WL_ROOM(2);
        STK(0) = _p_0;
        STK(1) = FID_pf_core_gq_tree_k1;
        WL_PUSHN(2);
      } else {
        u64 _t_0 = task_node(e, FID_pf_core_gq_tree_k1, WL_CONT, WL_IDX, 1);
        e.mem[_t_0 + 0] = _p_0;
        WL_CONT = term_tsk(FID_pf_core_gq_tree_k1, _t_0);
        WL_IDX = 1;
      }
      r0 = _p_0;
      r1 = _xs_0;
      _d_0 = r0;
      _xs_0 = r1;
      WL_AGAIN(FID_pf_core_gq_tree);
    }
    WL_SPUN
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_core_gq_tree_k1)
    WL_POPN(1);
    Term _p_1 = STK(0);
    Term _h_0 = r0;
    Term _h_1 = r1;
    WL_OPEN
    u64 _nd_1 = heap_alloc(e, 0);
    e.mem[_nd_1 + 0] = _p_1;
    u64 _nd_6 = heap_alloc(e, 1);
    e.mem[_nd_6 + 0] = _h_0;
    e.mem[_nd_6 + 1] = _h_1;
    if (seq) {
      WL_ROOM(1);
      STK(0) = FID_pf_core_gq_tree_k7;
      WL_PUSHN(1);
    } else {
      u64 _t_4 = task_node(e, FID_pf_core_gq_tree_k7, WL_CONT, WL_IDX, 1);
      WL_CONT = term_tsk(FID_pf_core_gq_tree_k7, _t_4);
      WL_IDX = 0;
    }
    if (!DEVICE && !seq && fid_nofk(FID_pf_core_apply)) {
      u64 _t_5 = task_node(e, FID_pf_core_apply, WL_CONT, WL_IDX, 0);
      e.mem[_t_5 + 0] = term_clo(FID_pf_core_gq_tree_c3, _nd_1);
      e.mem[_t_5 + 1] = term_ctr(CID_Tuple, _nd_6);
      return term_tsk(FID_pf_core_apply, _t_5);
    }
    r0 = term_clo(FID_pf_core_gq_tree_c3, _nd_1);
    r1 = term_ctr(CID_Tuple, _nd_6);
    WL_JMP(FID_pf_core_apply);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_core_gq_tree_c3)
    Term _p_2 = r0;
    Term _x_0 = r1;
    WL_OPEN
    u64 _sp_1 = term_loc(_x_0);
    Term _f_3 = e.mem[_sp_1 + 0];
    Term _f_4 = e.mem[_sp_1 + 1];
    heap_free(e, 1, _sp_1);
    if (seq) {
      WL_ROOM(2);
      STK(0) = _f_3;
      STK(1) = FID_pf_core_gq_tree_k5;
      WL_PUSHN(2);
    } else {
      u64 _t_1 = task_node(e, FID_pf_core_gq_tree_k5, WL_CONT, WL_IDX, 1);
      e.mem[_t_1 + 0] = _f_3;
      WL_CONT = term_tsk(FID_pf_core_gq_tree_k5, _t_1);
      WL_IDX = 1;
    }
    if (!DEVICE && !seq && fid_nofk(FID_pf_core_gq_tree)) {
      u64 _t_2 = task_node(e, FID_pf_core_gq_tree, WL_CONT, WL_IDX, 0);
      e.mem[_t_2 + 0] = _p_2;
      e.mem[_t_2 + 1] = _f_4;
      return term_tsk(FID_pf_core_gq_tree, _t_2);
    }
    r0 = _p_2;
    r1 = _f_4;
    WL_JMP(FID_pf_core_gq_tree);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_core_gq_tree_k5)
    WL_POPN(1);
    Term _f_5 = STK(0);
    Term _h_2 = r0;
    Term _h_3 = r1;
    WL_OPEN
    u64 _nd_2 = heap_alloc(e, 0);
    e.mem[_nd_2 + 0] = _f_5;
    u64 _nd_5 = heap_alloc(e, 1);
    e.mem[_nd_5 + 0] = _h_2;
    e.mem[_nd_5 + 1] = _h_3;
    if (!DEVICE && !seq && fid_nofk(FID_pf_core_apply)) {
      u64 _t_3 = task_node(e, FID_pf_core_apply, WL_CONT, WL_IDX, 0);
      e.mem[_t_3 + 0] = term_clo(FID_pf_core_gq_tree_c6, _nd_2);
      e.mem[_t_3 + 1] = term_ctr(CID_Tuple, _nd_5);
      return term_tsk(FID_pf_core_apply, _t_3);
    }
    r0 = term_clo(FID_pf_core_gq_tree_c6, _nd_2);
    r1 = term_ctr(CID_Tuple, _nd_5);
    WL_JMP(FID_pf_core_apply);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_core_gq_tree_c6)
    Term _f_6 = r0;
    Term _x_1 = r1;
    WL_OPEN
    u64 _sp_2 = term_loc(_x_1);
    Term _f_7 = e.mem[_sp_2 + 0];
    Term _f_8 = e.mem[_sp_2 + 1];
    heap_free(e, 1, _sp_2);
    u64 _nd_3 = heap_alloc(e, 1);
    e.mem[_nd_3 + 0] = _f_6;
    e.mem[_nd_3 + 1] = _f_7;
    u64 _nd_4 = heap_alloc(e, 1);
    e.mem[_nd_4 + 0] = term_ctr(CID_pf_core_GTNode, _nd_3);
    e.mem[_nd_4 + 1] = _f_8;
    r0 = term_ctr(CID_Tuple, _nd_4);
    WL_RETN(1);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_core_gq_tree_k7)
    Term _r_0 = r0;
    WL_OPEN
    u64 _sp_3 = term_loc(_r_0);
    Term _f_9 = e.mem[_sp_3 + 0];
    Term _f_10 = e.mem[_sp_3 + 1];
    heap_free(e, 1, _sp_3);
    r0 = _f_9;
    r1 = _f_10;
    WL_RETN(2);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_core_par_groups)
    Term _gt_0 = r0;
    u32 _n_0 = r1;
    u32 _nr_0 = r2;
    u32 _rb_0 = r3;
    u32 _rb_1 = r4;
    u32 _rb_2 = r5;
    u32 _rb_3 = r6;
    u32 _rb_4 = r7;
    u32 _lb_0 = r8;
    WL_OPEN
    WL_SPIN
    if (term_aux(_gt_0) == CID_pf_core_GTNil) {
      r0 = term_pak(CID_pf_core_GONil, 0);
      WL_RETN(1);
    } else if (term_aux(_gt_0) == CID_pf_core_GTLeaf) {
      u64 _sp_0 = term_loc(_gt_0);
      u32 _f_0 = e.mem[_sp_0 + 0];
      Term _f_1 = e.mem[_sp_0 + 1];
      Term _o_0[2];
      if (spin_pf_core_group_task(e, _o_0, _f_0, _f_1, _n_0, _nr_0, _rb_0, _rb_1, _rb_2, _rb_3, _rb_4, _lb_0) == 0) {
        return 0;
      }
      u64 _nd_0 = _sp_0;
      e.mem[_nd_0 + 0] = _o_0[0];
      e.mem[_nd_0 + 1] = _o_0[1];
      r0 = term_ctr(CID_pf_core_GOLeaf, _nd_0);
      WL_RETN(1);
    } else {
      u64 _sp_1 = term_loc(_gt_0);
      Term _f_2 = e.mem[_sp_1 + 0];
      Term _f_3 = e.mem[_sp_1 + 1];
      heap_free(e, 1, _sp_1);
      if (!seq) {
        u64 _t_0 = task_node(e, FID_pf_core_par_groups_j0, WL_CONT, WL_IDX, 2);
        u64 _t_1 = task_node(e, FID_pf_core_par_groups, term_tsk(FID_pf_core_par_groups_j0, _t_0), 0, 0);
        e.mem[_t_1 + 0] = _f_2;
        e.mem[_t_1 + 1] = _n_0;
        e.mem[_t_1 + 2] = _nr_0;
        e.mem[_t_1 + 3] = _rb_0;
        e.mem[_t_1 + 4] = _rb_1;
        e.mem[_t_1 + 5] = _rb_2;
        e.mem[_t_1 + 6] = _rb_3;
        e.mem[_t_1 + 7] = _rb_4;
        e.mem[_t_1 + 8] = _lb_0;
        e.mem[_t_0 + 0] = term_tsk(FID_pf_core_par_groups, _t_1);
        u64 _t_2 = task_node(e, FID_pf_core_par_groups, term_tsk(FID_pf_core_par_groups_j0, _t_0), 1, 0);
        e.mem[_t_2 + 0] = _f_3;
        e.mem[_t_2 + 1] = _n_0;
        e.mem[_t_2 + 2] = _nr_0;
        e.mem[_t_2 + 3] = _rb_0;
        e.mem[_t_2 + 4] = _rb_1;
        e.mem[_t_2 + 5] = _rb_2;
        e.mem[_t_2 + 6] = _rb_3;
        e.mem[_t_2 + 7] = _rb_4;
        e.mem[_t_2 + 8] = _lb_0;
        e.mem[_t_0 + 1] = term_tsk(FID_pf_core_par_groups, _t_2);
        return term_tsk(FID_pf_core_par_groups_j0, _t_0);
      }
      WL_ROOM(10);
      STK(0) = _f_3;
      STK(1) = _n_0;
      STK(2) = _nr_0;
      STK(3) = _rb_0;
      STK(4) = _rb_1;
      STK(5) = _rb_2;
      STK(6) = _rb_3;
      STK(7) = _rb_4;
      STK(8) = _lb_0;
      STK(9) = FID_pf_core_par_groups_k1;
      WL_PUSHN(10);
      r0 = _f_2;
      r1 = _n_0;
      r2 = _nr_0;
      r3 = _rb_0;
      r4 = _rb_1;
      r5 = _rb_2;
      r6 = _rb_3;
      r7 = _rb_4;
      r8 = _lb_0;
      _gt_0 = r0;
      _n_0 = r1;
      _nr_0 = r2;
      _rb_0 = r3;
      _rb_1 = r4;
      _rb_2 = r5;
      _rb_3 = r6;
      _rb_4 = r7;
      _lb_0 = r8;
      WL_AGAIN(FID_pf_core_par_groups);
    }
    WL_SPUN
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_core_par_groups_k1)
    Term _f_4 = STK(-9);
    u32 _n_1 = STK(-8);
    u32 _nr_1 = STK(-7);
    u32 _rb_5 = STK(-6);
    u32 _rb_6 = STK(-5);
    u32 _rb_7 = STK(-4);
    u32 _rb_8 = STK(-3);
    u32 _rb_9 = STK(-2);
    u32 _lb_1 = STK(-1);
    Term _a_0 = r0;
    WL_OPEN
    WL_ROOM(2);
    STK(0) = _a_0;
    STK(1) = FID_pf_core_par_groups_k2;
    WL_PUSHN(2);
    if (!DEVICE && !seq && fid_nofk(FID_pf_core_par_groups)) {
      u64 _t_3 = task_node(e, FID_pf_core_par_groups, WL_CONT, WL_IDX, 0);
      e.mem[_t_3 + 0] = _f_4;
      e.mem[_t_3 + 1] = _n_1;
      e.mem[_t_3 + 2] = _nr_1;
      e.mem[_t_3 + 3] = _rb_5;
      e.mem[_t_3 + 4] = _rb_6;
      e.mem[_t_3 + 5] = _rb_7;
      e.mem[_t_3 + 6] = _rb_8;
      e.mem[_t_3 + 7] = _rb_9;
      e.mem[_t_3 + 8] = _lb_1;
      return term_tsk(FID_pf_core_par_groups, _t_3);
    }
    r0 = _f_4;
    r1 = _n_1;
    r2 = _nr_1;
    r3 = _rb_5;
    r4 = _rb_6;
    r5 = _rb_7;
    r6 = _rb_8;
    r7 = _rb_9;
    r8 = _lb_1;
    WL_JMP(FID_pf_core_par_groups);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_core_par_groups_k2)
    WL_POPN(10);
    Term _a_1 = STK(9);
    Term _b_0 = r0;
    WL_OPEN
    if (!DEVICE && !seq && fid_nofk(FID_pf_core_par_groups_j0)) {
      u64 _t_4 = task_node(e, FID_pf_core_par_groups_j0, WL_CONT, WL_IDX, 0);
      e.mem[_t_4 + 0] = _a_1;
      e.mem[_t_4 + 1] = _b_0;
      return term_tsk(FID_pf_core_par_groups_j0, _t_4);
    }
    r0 = _a_1;
    r1 = _b_0;
    WL_JMP(FID_pf_core_par_groups_j0);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_core_par_groups_j0)
    Term _a_2 = r0;
    Term _b_1 = r1;
    WL_OPEN
    Term _o_1[1];
    if (spin_pf_core_got_join(e, _o_1, _a_2, _b_1) == 0) {
      return 0;
    }
    r0 = _o_1[0];
    WL_RETN(1);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_core_collect)
    Term _got_0 = r0;
    u32 _n_0 = r1;
    Term _co_0 = r2;
    Term _co_1 = r3;
    WL_OPEN
    WL_SPIN
    if (term_aux(_got_0) == CID_pf_core_GONil) {
      r0 = _co_0;
      r1 = _co_1;
      WL_RETN(2);
    } else if (term_aux(_got_0) == CID_pf_core_GOLeaf) {
      u64 _sp_0 = term_loc(_got_0);
      Term _f_0 = e.mem[_sp_0 + 0];
      Term _f_1 = e.mem[_sp_0 + 1];
      Term _o_0[1];
      if (spin_pf_core_arr_add(e, _o_0, _n_0, _f_0, _co_0) == 0) {
        return 0;
      }
      u64 _nd_0 = _sp_0;
      e.mem[_nd_0 + 0] = _f_1;
      e.mem[_nd_0 + 1] = _co_1;
      r0 = _o_0[0];
      r1 = term_ctr(CID_pf_core_BLCon, _nd_0);
      WL_RETN(2);
    } else {
      u64 _sp_1 = term_loc(_got_0);
      Term _f_2 = e.mem[_sp_1 + 0];
      Term _f_3 = e.mem[_sp_1 + 1];
      heap_free(e, 1, _sp_1);
      if (seq) {
        WL_ROOM(3);
        STK(0) = _f_3;
        STK(1) = _n_0;
        STK(2) = FID_pf_core_collect_k1;
        WL_PUSHN(3);
      } else {
        u64 _t_0 = task_node(e, FID_pf_core_collect_k1, WL_CONT, WL_IDX, 1);
        e.mem[_t_0 + 0] = _f_3;
        e.mem[_t_0 + 1] = _n_0;
        WL_CONT = term_tsk(FID_pf_core_collect_k1, _t_0);
        WL_IDX = 2;
      }
      r0 = _f_2;
      r1 = _n_0;
      r2 = _co_0;
      r3 = _co_1;
      _got_0 = r0;
      _n_0 = r1;
      _co_0 = r2;
      _co_1 = r3;
      WL_AGAIN(FID_pf_core_collect);
    }
    WL_SPUN
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_core_collect_k1)
    WL_POPN(2);
    Term _f_4 = STK(0);
    u32 _n_1 = STK(1);
    Term _h_0 = r0;
    Term _h_1 = r1;
    WL_OPEN
    if (!DEVICE && !seq && fid_nofk(FID_pf_core_collect)) {
      u64 _t_1 = task_node(e, FID_pf_core_collect, WL_CONT, WL_IDX, 0);
      e.mem[_t_1 + 0] = _f_4;
      e.mem[_t_1 + 1] = _n_1;
      e.mem[_t_1 + 2] = _h_0;
      e.mem[_t_1 + 3] = _h_1;
      return term_tsk(FID_pf_core_collect, _t_1);
    }
    r0 = _f_4;
    r1 = _n_1;
    r2 = _h_0;
    r3 = _h_1;
    WL_JMP(FID_pf_core_collect);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_fasta_chunk_task)
    u32 _k_0 = r0;
    Term _xs_0 = r1;
    WL_OPEN
    Term _o_0[3];
    if (spin_pf_fasta_splits(e, _o_0, _xs_0, 0ull, 0ull, 0ull, 0ull) == 0) {
      return 0;
    }
    _xs_0 = term_keep(e, _xs_0, 1);
    Term _o_1[1];
    if (spin_pf_fasta_drop(e, _o_1, ((u64)((u32)_o_0[0])), _xs_0) == 0) {
      return 0;
    }
    if (seq) {
      WL_ROOM(6);
      STK(0) = _k_0;
      STK(1) = _xs_0;
      STK(2) = (u32)_o_0[0];
      STK(3) = (u32)_o_0[1];
      STK(4) = _o_1[0];
      STK(5) = FID_pf_fasta_chunk_task_k1;
      WL_PUSHN(6);
    } else {
      u64 _t_0 = task_node(e, FID_pf_fasta_chunk_task_k1, WL_CONT, WL_IDX, 1);
      e.mem[_t_0 + 0] = _k_0;
      e.mem[_t_0 + 1] = _xs_0;
      e.mem[_t_0 + 2] = (u32)_o_0[0];
      e.mem[_t_0 + 3] = (u32)_o_0[1];
      e.mem[_t_0 + 4] = _o_1[0];
      WL_CONT = term_tsk(FID_pf_fasta_chunk_task_k1, _t_0);
      WL_IDX = 5;
    }
    if (!DEVICE && !seq && fid_nofk(FID_pf_fasta_take)) {
      u64 _t_1 = task_node(e, FID_pf_fasta_take, WL_CONT, WL_IDX, 0);
      e.mem[_t_1 + 0] = ((u64)((u32)_o_0[0]));
      e.mem[_t_1 + 1] = _xs_0;
      return term_tsk(FID_pf_fasta_take, _t_1);
    }
    r0 = ((u64)((u32)_o_0[0]));
    r1 = _xs_0;
    WL_JMP(FID_pf_fasta_take);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_fasta_chunk_task_k1)
    WL_POPN(5);
    u32 _k_1 = STK(0);
    Term _xs_1 = STK(1);
    u32 _o_2 = STK(2);
    u32 _o_3 = STK(3);
    Term _o_4 = STK(4);
    Term _h_0 = r0;
    WL_OPEN
    Term _o_5[1];
    if (spin_pf_fasta_sel_list(e, _o_5, U32_BIN(_o_2, >, 0ull), _h_0, _xs_1) == 0) {
      return 0;
    }
    Term _a_0 = U32_BIN(_o_3, -, _o_2);
    _o_4 = term_keep(e, _o_4, 1);
    Term _o_6[1];
    if (spin_pf_fasta_drop(e, _o_6, ((u64)(_a_0)), _o_4) == 0) {
      return 0;
    }
    Term _o_7[3];
    if (spin_pf_fasta_piece(e, _o_7, _k_1, U32_BIN(_o_3, -, _o_2), _o_4) == 0) {
      return 0;
    }
    r0 = U32_BIN(_o_2, >, 0ull);
    r1 = _o_5[0];
    r2 = _o_6[0];
    r3 = _o_7[0];
    r4 = _o_7[1];
    r5 = (u32)_o_7[2];
    WL_RETN(6);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_rt_list)
    Term _rt_0 = r0;
    Term _acc_0 = r1;
    WL_OPEN
    WL_SPIN
    if (term_aux(_rt_0) == CID_pf_core_RTNil) {
      r0 = _acc_0;
      WL_RETN(1);
    } else if (term_aux(_rt_0) == CID_pf_core_RTLeaf) {
      u64 _sp_0 = term_loc(_rt_0);
      Term _f_0 = e.mem[_sp_0 + 0];
      heap_free(e, 0, _sp_0);
      if (!DEVICE && !seq && fid_nofk(FID_bytes_rows)) {
        u64 _t_0 = task_node(e, FID_bytes_rows, WL_CONT, WL_IDX, 0);
        e.mem[_t_0 + 0] = _f_0;
        e.mem[_t_0 + 1] = _acc_0;
        return term_tsk(FID_bytes_rows, _t_0);
      }
      r0 = _f_0;
      r1 = _acc_0;
      WL_JMP(FID_bytes_rows);
    } else {
      u64 _sp_1 = term_loc(_rt_0);
      Term _f_1 = e.mem[_sp_1 + 0];
      Term _f_2 = e.mem[_sp_1 + 1];
      heap_free(e, 1, _sp_1);
      if (seq) {
        WL_ROOM(2);
        STK(0) = _f_1;
        STK(1) = FID_rt_list_k1;
        WL_PUSHN(2);
      } else {
        u64 _t_1 = task_node(e, FID_rt_list_k1, WL_CONT, WL_IDX, 1);
        e.mem[_t_1 + 0] = _f_1;
        WL_CONT = term_tsk(FID_rt_list_k1, _t_1);
        WL_IDX = 1;
      }
      r0 = _f_2;
      r1 = _acc_0;
      _rt_0 = r0;
      _acc_0 = r1;
      WL_AGAIN(FID_rt_list);
    }
    WL_SPUN
  }}
#endif

#if !DEVICE
  WL_CASE(FID_rt_list_k1)
    WL_POPN(1);
    Term _f_3 = STK(0);
    Term _h_0 = r0;
    WL_OPEN
    if (!DEVICE && !seq && fid_nofk(FID_rt_list)) {
      u64 _t_2 = task_node(e, FID_rt_list, WL_CONT, WL_IDX, 0);
      e.mem[_t_2 + 0] = _f_3;
      e.mem[_t_2 + 1] = _h_0;
      return term_tsk(FID_rt_list, _t_2);
    }
    r0 = _f_3;
    r1 = _h_0;
    WL_JMP(FID_rt_list);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_core_par_final)
    Term _dt_0 = r0;
    Term _uc_0 = r1;
    u32 _n_0 = r2;
    u32 _p_0 = r3;
    u32 _p_1 = r4;
    u32 _p_2 = r5;
    u32 _p_3 = r6;
    u32 _p_4 = r7;
    u32 _p_5 = r8;
    WL_OPEN
    if (term_aux(_dt_0) == CID_pf_core_DTNil) {
      term_sink(e, _uc_0);
      r0 = term_pak(CID_pf_core_RTNil, 0);
      WL_RETN(1);
    } else if (term_aux(_dt_0) == CID_pf_core_DTLeaf) {
      u64 _sp_0 = term_loc(_dt_0);
      u32 _f_0 = e.mem[_sp_0 + 0];
      u32 _f_1 = e.mem[_sp_0 + 1];
      u32 _f_2 = e.mem[_sp_0 + 2];
      u32 _f_3 = e.mem[_sp_0 + 3];
      Term _f_4 = e.mem[_sp_0 + 4];
      Term _o_0[1];
      if (spin_pf_core_block_rows(e, _o_0, _f_0, _f_1, _n_0, _f_2, _f_3, _f_4, _uc_0, _p_0, _p_1, _p_2, _p_3, _p_4, _p_5) == 0) {
        return 0;
      }
      u64 _nd_0 = heap_alloc(e, 0);
      e.mem[_nd_0 + 0] = _o_0[0];
      heap_free(e, 3, _sp_0);
      r0 = term_ctr(CID_pf_core_RTLeaf, _nd_0);
      WL_RETN(1);
    } else {
      u64 _sp_1 = term_loc(_dt_0);
      Term _f_5 = e.mem[_sp_1 + 0];
      Term _f_6 = e.mem[_sp_1 + 1];
      u64 _nd_1 = heap_alloc(e, 4);
      e.mem[_nd_1 + 0] = _f_5;
      e.mem[_nd_1 + 1] = _f_6;
      e.mem[_nd_1 + 2] = _n_0;
      e.mem[_nd_1 + 3] = _p_0;
      e.mem[_nd_1 + 4] = _p_1;
      e.mem[_nd_1 + 5] = _p_2;
      e.mem[_nd_1 + 6] = _p_3;
      e.mem[_nd_1 + 7] = _p_4;
      e.mem[_nd_1 + 8] = _p_5;
      Term _o_2[1];
      if (spin_pf_core_arr_new(e, _o_2, _n_0) == 0) {
        return 0;
      }
      Term _o_3[2];
      if (spin_pf_fasta_copy(e, _o_3, _n_0, 0ull, 0ull, _uc_0, _o_2[0]) == 0) {
        return 0;
      }
      u64 _nd_2 = _sp_1;
      e.mem[_nd_2 + 0] = _o_3[0];
      e.mem[_nd_2 + 1] = _o_3[1];
      if (!DEVICE && !seq && fid_nofk(FID_pf_core_apply)) {
        u64 _t_6 = task_node(e, FID_pf_core_apply, WL_CONT, WL_IDX, 0);
        e.mem[_t_6 + 0] = term_clo(FID_pf_core_par_final_c0, _nd_1);
        e.mem[_t_6 + 1] = term_ctr(CID_Tuple, _nd_2);
        return term_tsk(FID_pf_core_apply, _t_6);
      }
      r0 = term_clo(FID_pf_core_par_final_c0, _nd_1);
      r1 = term_ctr(CID_Tuple, _nd_2);
      WL_JMP(FID_pf_core_apply);
    }
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_core_par_final_c0)
    Term _f_7 = r0;
    Term _f_8 = r1;
    u32 _n_1 = r2;
    u32 _p_6 = r3;
    u32 _p_7 = r4;
    u32 _p_8 = r5;
    u32 _p_9 = r6;
    u32 _p_10 = r7;
    u32 _p_11 = r8;
    Term _x_0 = r9;
    WL_OPEN
    u64 _sp_2 = term_loc(_x_0);
    Term _f_9 = e.mem[_sp_2 + 0];
    Term _f_10 = e.mem[_sp_2 + 1];
    heap_free(e, 1, _sp_2);
    if (!seq) {
      u64 _t_0 = task_node(e, FID_pf_core_par_final_j1, WL_CONT, WL_IDX, 2);
      u64 _t_1 = task_node(e, FID_pf_core_par_final, term_tsk(FID_pf_core_par_final_j1, _t_0), 0, 0);
      e.mem[_t_1 + 0] = _f_7;
      e.mem[_t_1 + 1] = _f_9;
      e.mem[_t_1 + 2] = _n_1;
      e.mem[_t_1 + 3] = _p_6;
      e.mem[_t_1 + 4] = _p_7;
      e.mem[_t_1 + 5] = _p_8;
      e.mem[_t_1 + 6] = _p_9;
      e.mem[_t_1 + 7] = _p_10;
      e.mem[_t_1 + 8] = _p_11;
      e.mem[_t_0 + 0] = term_tsk(FID_pf_core_par_final, _t_1);
      u64 _t_2 = task_node(e, FID_pf_core_par_final, term_tsk(FID_pf_core_par_final_j1, _t_0), 1, 0);
      e.mem[_t_2 + 0] = _f_8;
      e.mem[_t_2 + 1] = _f_10;
      e.mem[_t_2 + 2] = _n_1;
      e.mem[_t_2 + 3] = _p_6;
      e.mem[_t_2 + 4] = _p_7;
      e.mem[_t_2 + 5] = _p_8;
      e.mem[_t_2 + 6] = _p_9;
      e.mem[_t_2 + 7] = _p_10;
      e.mem[_t_2 + 8] = _p_11;
      e.mem[_t_0 + 1] = term_tsk(FID_pf_core_par_final, _t_2);
      return term_tsk(FID_pf_core_par_final_j1, _t_0);
    }
    WL_ROOM(10);
    STK(0) = _f_8;
    STK(1) = _n_1;
    STK(2) = _p_6;
    STK(3) = _p_7;
    STK(4) = _p_8;
    STK(5) = _p_9;
    STK(6) = _p_10;
    STK(7) = _p_11;
    STK(8) = _f_10;
    STK(9) = FID_pf_core_par_final_k2;
    WL_PUSHN(10);
    if (!DEVICE && !seq && fid_nofk(FID_pf_core_par_final)) {
      u64 _t_3 = task_node(e, FID_pf_core_par_final, WL_CONT, WL_IDX, 0);
      e.mem[_t_3 + 0] = _f_7;
      e.mem[_t_3 + 1] = _f_9;
      e.mem[_t_3 + 2] = _n_1;
      e.mem[_t_3 + 3] = _p_6;
      e.mem[_t_3 + 4] = _p_7;
      e.mem[_t_3 + 5] = _p_8;
      e.mem[_t_3 + 6] = _p_9;
      e.mem[_t_3 + 7] = _p_10;
      e.mem[_t_3 + 8] = _p_11;
      return term_tsk(FID_pf_core_par_final, _t_3);
    }
    r0 = _f_7;
    r1 = _f_9;
    r2 = _n_1;
    r3 = _p_6;
    r4 = _p_7;
    r5 = _p_8;
    r6 = _p_9;
    r7 = _p_10;
    r8 = _p_11;
    WL_JMP(FID_pf_core_par_final);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_core_par_final_k2)
    Term _f_11 = STK(-9);
    u32 _n_2 = STK(-8);
    u32 _p_12 = STK(-7);
    u32 _p_13 = STK(-6);
    u32 _p_14 = STK(-5);
    u32 _p_15 = STK(-4);
    u32 _p_16 = STK(-3);
    u32 _p_17 = STK(-2);
    Term _f_12 = STK(-1);
    Term _a_0 = r0;
    WL_OPEN
    WL_ROOM(2);
    STK(0) = _a_0;
    STK(1) = FID_pf_core_par_final_k3;
    WL_PUSHN(2);
    if (!DEVICE && !seq && fid_nofk(FID_pf_core_par_final)) {
      u64 _t_4 = task_node(e, FID_pf_core_par_final, WL_CONT, WL_IDX, 0);
      e.mem[_t_4 + 0] = _f_11;
      e.mem[_t_4 + 1] = _f_12;
      e.mem[_t_4 + 2] = _n_2;
      e.mem[_t_4 + 3] = _p_12;
      e.mem[_t_4 + 4] = _p_13;
      e.mem[_t_4 + 5] = _p_14;
      e.mem[_t_4 + 6] = _p_15;
      e.mem[_t_4 + 7] = _p_16;
      e.mem[_t_4 + 8] = _p_17;
      return term_tsk(FID_pf_core_par_final, _t_4);
    }
    r0 = _f_11;
    r1 = _f_12;
    r2 = _n_2;
    r3 = _p_12;
    r4 = _p_13;
    r5 = _p_14;
    r6 = _p_15;
    r7 = _p_16;
    r8 = _p_17;
    WL_JMP(FID_pf_core_par_final);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_core_par_final_k3)
    WL_POPN(10);
    Term _a_1 = STK(9);
    Term _b_0 = r0;
    WL_OPEN
    if (!DEVICE && !seq && fid_nofk(FID_pf_core_par_final_j1)) {
      u64 _t_5 = task_node(e, FID_pf_core_par_final_j1, WL_CONT, WL_IDX, 0);
      e.mem[_t_5 + 0] = _a_1;
      e.mem[_t_5 + 1] = _b_0;
      return term_tsk(FID_pf_core_par_final_j1, _t_5);
    }
    r0 = _a_1;
    r1 = _b_0;
    WL_JMP(FID_pf_core_par_final_j1);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_core_par_final_j1)
    Term _a_2 = r0;
    Term _b_1 = r1;
    WL_OPEN
    Term _o_1[1];
    if (spin_pf_core_rt_join(e, _o_1, _a_2, _b_1) == 0) {
      return 0;
    }
    r0 = _o_1[0];
    WL_RETN(1);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_core_bs_passed)
    Term _uc_0 = r0;
    Term _dt_0 = r1;
    u32 _p_0 = r2;
    u32 _ly_0 = r3;
    u32 _ly_1 = r4;
    u32 _ly_2 = r5;
    u32 _ly_3 = r6;
    u32 _rb_0 = r7;
    u32 _rb_1 = r8;
    u32 _rb_2 = r9;
    u32 _rb_3 = r10;
    u32 _rb_4 = r11;
    Term _pr_0 = r12;
    Term _pr_1 = r13;
    WL_OPEN
    if (seq) {
      WL_ROOM(14);
      STK(0) = _uc_0;
      STK(1) = _dt_0;
      STK(2) = _p_0;
      STK(3) = _ly_0;
      STK(4) = _ly_1;
      STK(5) = _ly_2;
      STK(6) = _ly_3;
      STK(7) = _rb_0;
      STK(8) = _rb_1;
      STK(9) = _rb_2;
      STK(10) = _rb_3;
      STK(11) = _rb_4;
      STK(12) = _pr_0;
      STK(13) = FID_pf_core_bs_passed_k1;
      WL_PUSHN(14);
    } else {
      u64 _t_0 = task_node(e, FID_pf_core_bs_passed_k1, WL_CONT, WL_IDX, 1);
      e.mem[_t_0 + 0] = _uc_0;
      e.mem[_t_0 + 1] = _dt_0;
      e.mem[_t_0 + 2] = _p_0;
      e.mem[_t_0 + 3] = _ly_0;
      e.mem[_t_0 + 4] = _ly_1;
      e.mem[_t_0 + 5] = _ly_2;
      e.mem[_t_0 + 6] = _ly_3;
      e.mem[_t_0 + 7] = _rb_0;
      e.mem[_t_0 + 8] = _rb_1;
      e.mem[_t_0 + 9] = _rb_2;
      e.mem[_t_0 + 10] = _rb_3;
      e.mem[_t_0 + 11] = _rb_4;
      e.mem[_t_0 + 12] = _pr_0;
      WL_CONT = term_tsk(FID_pf_core_bs_passed_k1, _t_0);
      WL_IDX = 13;
    }
    if (!DEVICE && !seq && fid_nofk(FID_pf_core_bt_flat)) {
      u64 _t_1 = task_node(e, FID_pf_core_bt_flat, WL_CONT, WL_IDX, 0);
      e.mem[_t_1 + 0] = _pr_1;
      e.mem[_t_1 + 1] = term_pak(CID_pf_core_BLNil, 0);
      return term_tsk(FID_pf_core_bt_flat, _t_1);
    }
    r0 = _pr_1;
    r1 = term_pak(CID_pf_core_BLNil, 0);
    WL_JMP(FID_pf_core_bt_flat);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_core_bs_passed_k1)
    WL_POPN(13);
    Term _uc_1 = STK(0);
    Term _dt_1 = STK(1);
    u32 _p_1 = STK(2);
    u32 _ly_4 = STK(3);
    u32 _ly_5 = STK(4);
    u32 _ly_6 = STK(5);
    u32 _ly_7 = STK(6);
    u32 _rb_5 = STK(7);
    u32 _rb_6 = STK(8);
    u32 _rb_7 = STK(9);
    u32 _rb_8 = STK(10);
    u32 _rb_9 = STK(11);
    Term _pr_2 = STK(12);
    Term _h_0 = r0;
    WL_OPEN
    Term _o_0[1];
    if (spin_pf_core_shl(e, _o_0, 1ull, _ly_5) == 0) {
      return 0;
    }
    if (seq) {
      WL_ROOM(15);
      STK(0) = _uc_1;
      STK(1) = _dt_1;
      STK(2) = _p_1;
      STK(3) = _ly_4;
      STK(4) = _ly_5;
      STK(5) = _ly_6;
      STK(6) = _ly_7;
      STK(7) = _rb_5;
      STK(8) = _rb_6;
      STK(9) = _rb_7;
      STK(10) = _rb_8;
      STK(11) = _rb_9;
      STK(12) = _pr_2;
      STK(13) = _h_0;
      STK(14) = FID_pf_core_bs_passed_k3;
      WL_PUSHN(15);
    } else {
      u64 _t_2 = task_node(e, FID_pf_core_bs_passed_k3, WL_CONT, WL_IDX, 1);
      e.mem[_t_2 + 0] = _uc_1;
      e.mem[_t_2 + 1] = _dt_1;
      e.mem[_t_2 + 2] = _p_1;
      e.mem[_t_2 + 3] = _ly_4;
      e.mem[_t_2 + 4] = _ly_5;
      e.mem[_t_2 + 5] = _ly_6;
      e.mem[_t_2 + 6] = _ly_7;
      e.mem[_t_2 + 7] = _rb_5;
      e.mem[_t_2 + 8] = _rb_6;
      e.mem[_t_2 + 9] = _rb_7;
      e.mem[_t_2 + 10] = _rb_8;
      e.mem[_t_2 + 11] = _rb_9;
      e.mem[_t_2 + 12] = _pr_2;
      e.mem[_t_2 + 13] = _h_0;
      WL_CONT = term_tsk(FID_pf_core_bs_passed_k3, _t_2);
      WL_IDX = 14;
    }
    if (!DEVICE && !seq && fid_nofk(FID_pf_core_gq_new)) {
      u64 _t_3 = task_node(e, FID_pf_core_gq_new, WL_CONT, WL_IDX, 0);
      e.mem[_t_3 + 0] = ((u64)((u32)_o_0[0]));
      return term_tsk(FID_pf_core_gq_new, _t_3);
    }
    r0 = ((u64)((u32)_o_0[0]));
    WL_JMP(FID_pf_core_gq_new);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_core_bs_passed_k3)
    WL_POPN(14);
    Term _uc_2 = STK(0);
    Term _dt_2 = STK(1);
    u32 _p_2 = STK(2);
    u32 _ly_8 = STK(3);
    u32 _ly_9 = STK(4);
    u32 _ly_10 = STK(5);
    u32 _ly_11 = STK(6);
    u32 _rb_10 = STK(7);
    u32 _rb_11 = STK(8);
    u32 _rb_12 = STK(9);
    u32 _rb_13 = STK(10);
    u32 _rb_14 = STK(11);
    Term _pr_3 = STK(12);
    Term _h_2 = STK(13);
    Term _h_1 = r0;
    WL_OPEN
    if (seq) {
      WL_ROOM(14);
      STK(0) = _uc_2;
      STK(1) = _dt_2;
      STK(2) = _p_2;
      STK(3) = _ly_8;
      STK(4) = _ly_9;
      STK(5) = _ly_10;
      STK(6) = _ly_11;
      STK(7) = _rb_10;
      STK(8) = _rb_11;
      STK(9) = _rb_12;
      STK(10) = _rb_13;
      STK(11) = _rb_14;
      STK(12) = _pr_3;
      STK(13) = FID_pf_core_bs_passed_k5;
      WL_PUSHN(14);
    } else {
      u64 _t_4 = task_node(e, FID_pf_core_bs_passed_k5, WL_CONT, WL_IDX, 1);
      e.mem[_t_4 + 0] = _uc_2;
      e.mem[_t_4 + 1] = _dt_2;
      e.mem[_t_4 + 2] = _p_2;
      e.mem[_t_4 + 3] = _ly_8;
      e.mem[_t_4 + 4] = _ly_9;
      e.mem[_t_4 + 5] = _ly_10;
      e.mem[_t_4 + 6] = _ly_11;
      e.mem[_t_4 + 7] = _rb_10;
      e.mem[_t_4 + 8] = _rb_11;
      e.mem[_t_4 + 9] = _rb_12;
      e.mem[_t_4 + 10] = _rb_13;
      e.mem[_t_4 + 11] = _rb_14;
      e.mem[_t_4 + 12] = _pr_3;
      WL_CONT = term_tsk(FID_pf_core_bs_passed_k5, _t_4);
      WL_IDX = 13;
    }
    if (!DEVICE && !seq && fid_nofk(FID_pf_core_transpose)) {
      u64 _t_5 = task_node(e, FID_pf_core_transpose, WL_CONT, WL_IDX, 0);
      e.mem[_t_5 + 0] = _h_2;
      e.mem[_t_5 + 1] = _h_1;
      return term_tsk(FID_pf_core_transpose, _t_5);
    }
    r0 = _h_2;
    r1 = _h_1;
    WL_JMP(FID_pf_core_transpose);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_core_bs_passed_k5)
    WL_POPN(13);
    Term _uc_3 = STK(0);
    Term _dt_3 = STK(1);
    u32 _p_3 = STK(2);
    u32 _ly_12 = STK(3);
    u32 _ly_13 = STK(4);
    u32 _ly_14 = STK(5);
    u32 _ly_15 = STK(6);
    u32 _rb_15 = STK(7);
    u32 _rb_16 = STK(8);
    u32 _rb_17 = STK(9);
    u32 _rb_18 = STK(10);
    u32 _rb_19 = STK(11);
    Term _pr_4 = STK(12);
    Term _h_3 = r0;
    WL_OPEN
    if (seq) {
      WL_ROOM(14);
      STK(0) = _uc_3;
      STK(1) = _dt_3;
      STK(2) = _p_3;
      STK(3) = _ly_12;
      STK(4) = _ly_13;
      STK(5) = _ly_14;
      STK(6) = _ly_15;
      STK(7) = _rb_15;
      STK(8) = _rb_16;
      STK(9) = _rb_17;
      STK(10) = _rb_18;
      STK(11) = _rb_19;
      STK(12) = _pr_4;
      STK(13) = FID_pf_core_bs_passed_k7;
      WL_PUSHN(14);
    } else {
      u64 _t_6 = task_node(e, FID_pf_core_bs_passed_k7, WL_CONT, WL_IDX, 1);
      e.mem[_t_6 + 0] = _uc_3;
      e.mem[_t_6 + 1] = _dt_3;
      e.mem[_t_6 + 2] = _p_3;
      e.mem[_t_6 + 3] = _ly_12;
      e.mem[_t_6 + 4] = _ly_13;
      e.mem[_t_6 + 5] = _ly_14;
      e.mem[_t_6 + 6] = _ly_15;
      e.mem[_t_6 + 7] = _rb_15;
      e.mem[_t_6 + 8] = _rb_16;
      e.mem[_t_6 + 9] = _rb_17;
      e.mem[_t_6 + 10] = _rb_18;
      e.mem[_t_6 + 11] = _rb_19;
      e.mem[_t_6 + 12] = _pr_4;
      WL_CONT = term_tsk(FID_pf_core_bs_passed_k7, _t_6);
      WL_IDX = 13;
    }
    if (!DEVICE && !seq && fid_nofk(FID_pf_core_gq_tree)) {
      u64 _t_7 = task_node(e, FID_pf_core_gq_tree, WL_CONT, WL_IDX, 0);
      e.mem[_t_7 + 0] = ((u64)(_ly_13));
      e.mem[_t_7 + 1] = _h_3;
      return term_tsk(FID_pf_core_gq_tree, _t_7);
    }
    r0 = ((u64)(_ly_13));
    r1 = _h_3;
    WL_JMP(FID_pf_core_gq_tree);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_core_bs_passed_k7)
    WL_POPN(13);
    Term _uc_4 = STK(0);
    Term _dt_4 = STK(1);
    u32 _p_4 = STK(2);
    u32 _ly_16 = STK(3);
    u32 _ly_17 = STK(4);
    u32 _ly_18 = STK(5);
    u32 _ly_19 = STK(6);
    u32 _rb_20 = STK(7);
    u32 _rb_21 = STK(8);
    u32 _rb_22 = STK(9);
    u32 _rb_23 = STK(10);
    u32 _rb_24 = STK(11);
    Term _pr_5 = STK(12);
    Term _h_4 = r0;
    Term _h_5 = r1;
    WL_OPEN
    u64 _nd_0 = heap_alloc(e, 4);
    e.mem[_nd_0 + 0] = _uc_4;
    e.mem[_nd_0 + 1] = _dt_4;
    e.mem[_nd_0 + 2] = _p_4;
    e.mem[_nd_0 + 3] = _ly_16;
    e.mem[_nd_0 + 4] = _ly_17;
    e.mem[_nd_0 + 5] = _ly_18;
    e.mem[_nd_0 + 6] = _ly_19;
    e.mem[_nd_0 + 7] = _rb_20;
    e.mem[_nd_0 + 8] = _rb_21;
    e.mem[_nd_0 + 9] = _rb_22;
    e.mem[_nd_0 + 10] = _rb_23;
    e.mem[_nd_0 + 11] = _rb_24;
    e.mem[_nd_0 + 12] = _pr_5;
    u64 _nd_4 = heap_alloc(e, 1);
    e.mem[_nd_4 + 0] = _h_4;
    e.mem[_nd_4 + 1] = _h_5;
    if (seq) {
      WL_ROOM(1);
      STK(0) = FID_pf_core_bs_passed_k23;
      WL_PUSHN(1);
    } else {
      u64 _t_21 = task_node(e, FID_pf_core_bs_passed_k23, WL_CONT, WL_IDX, 1);
      WL_CONT = term_tsk(FID_pf_core_bs_passed_k23, _t_21);
      WL_IDX = 0;
    }
    if (!DEVICE && !seq && fid_nofk(FID_pf_core_apply)) {
      u64 _t_22 = task_node(e, FID_pf_core_apply, WL_CONT, WL_IDX, 0);
      e.mem[_t_22 + 0] = term_clo(FID_pf_core_bs_passed_c9, _nd_0);
      e.mem[_t_22 + 1] = term_ctr(CID_Tuple, _nd_4);
      return term_tsk(FID_pf_core_apply, _t_22);
    }
    r0 = term_clo(FID_pf_core_bs_passed_c9, _nd_0);
    r1 = term_ctr(CID_Tuple, _nd_4);
    WL_JMP(FID_pf_core_apply);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_core_bs_passed_c9)
    Term _uc_5 = r0;
    Term _dt_5 = r1;
    u32 _p_5 = r2;
    u32 _ly_20 = r3;
    u32 _ly_21 = r4;
    u32 _ly_22 = r5;
    u32 _ly_23 = r6;
    u32 _rb_25 = r7;
    u32 _rb_26 = r8;
    u32 _rb_27 = r9;
    u32 _rb_28 = r10;
    u32 _rb_29 = r11;
    Term _pr_6 = r12;
    Term _x_0 = r13;
    WL_OPEN
    u64 _sp_0 = term_loc(_x_0);
    Term _f_0 = e.mem[_sp_0 + 0];
    Term _f_1 = e.mem[_sp_0 + 1];
    heap_free(e, 1, _sp_0);
    term_sink(e, _f_1);
    Term _o_1[1];
    if (spin_pf_core_shl(e, _o_1, 1ull, _ly_22) == 0) {
      return 0;
    }
    if (seq) {
      WL_ROOM(14);
      STK(0) = _uc_5;
      STK(1) = _dt_5;
      STK(2) = _p_5;
      STK(3) = _ly_20;
      STK(4) = _ly_21;
      STK(5) = _ly_22;
      STK(6) = _ly_23;
      STK(7) = _rb_25;
      STK(8) = _rb_26;
      STK(9) = _rb_27;
      STK(10) = _rb_28;
      STK(11) = _rb_29;
      STK(12) = _pr_6;
      STK(13) = FID_pf_core_bs_passed_k11;
      WL_PUSHN(14);
    } else {
      u64 _t_8 = task_node(e, FID_pf_core_bs_passed_k11, WL_CONT, WL_IDX, 1);
      e.mem[_t_8 + 0] = _uc_5;
      e.mem[_t_8 + 1] = _dt_5;
      e.mem[_t_8 + 2] = _p_5;
      e.mem[_t_8 + 3] = _ly_20;
      e.mem[_t_8 + 4] = _ly_21;
      e.mem[_t_8 + 5] = _ly_22;
      e.mem[_t_8 + 6] = _ly_23;
      e.mem[_t_8 + 7] = _rb_25;
      e.mem[_t_8 + 8] = _rb_26;
      e.mem[_t_8 + 9] = _rb_27;
      e.mem[_t_8 + 10] = _rb_28;
      e.mem[_t_8 + 11] = _rb_29;
      e.mem[_t_8 + 12] = _pr_6;
      WL_CONT = term_tsk(FID_pf_core_bs_passed_k11, _t_8);
      WL_IDX = 13;
    }
    if (!DEVICE && !seq && fid_nofk(FID_pf_core_par_groups)) {
      u64 _t_9 = task_node(e, FID_pf_core_par_groups, WL_CONT, WL_IDX, 0);
      e.mem[_t_9 + 0] = _f_0;
      e.mem[_t_9 + 1] = _ly_23;
      e.mem[_t_9 + 2] = (u32)_o_1[0];
      e.mem[_t_9 + 3] = _rb_25;
      e.mem[_t_9 + 4] = _rb_26;
      e.mem[_t_9 + 5] = _rb_27;
      e.mem[_t_9 + 6] = _rb_28;
      e.mem[_t_9 + 7] = _rb_29;
      e.mem[_t_9 + 8] = U32_BIN(_ly_20, +, _ly_21);
      return term_tsk(FID_pf_core_par_groups, _t_9);
    }
    r0 = _f_0;
    r1 = _ly_23;
    r2 = (u32)_o_1[0];
    r3 = _rb_25;
    r4 = _rb_26;
    r5 = _rb_27;
    r6 = _rb_28;
    r7 = _rb_29;
    r8 = U32_BIN(_ly_20, +, _ly_21);
    WL_JMP(FID_pf_core_par_groups);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_core_bs_passed_k11)
    WL_POPN(13);
    Term _uc_6 = STK(0);
    Term _dt_6 = STK(1);
    u32 _p_6 = STK(2);
    u32 _ly_24 = STK(3);
    u32 _ly_25 = STK(4);
    u32 _ly_26 = STK(5);
    u32 _ly_27 = STK(6);
    u32 _rb_30 = STK(7);
    u32 _rb_31 = STK(8);
    u32 _rb_32 = STK(9);
    u32 _rb_33 = STK(10);
    u32 _rb_34 = STK(11);
    Term _pr_7 = STK(12);
    Term _h_6 = r0;
    WL_OPEN
    Term _o_2[1];
    if (spin_pf_core_arr_new(e, _o_2, _ly_27) == 0) {
      return 0;
    }
    if (seq) {
      WL_ROOM(14);
      STK(0) = _uc_6;
      STK(1) = _dt_6;
      STK(2) = _p_6;
      STK(3) = _ly_24;
      STK(4) = _ly_25;
      STK(5) = _ly_26;
      STK(6) = _ly_27;
      STK(7) = _rb_30;
      STK(8) = _rb_31;
      STK(9) = _rb_32;
      STK(10) = _rb_33;
      STK(11) = _rb_34;
      STK(12) = _pr_7;
      STK(13) = FID_pf_core_bs_passed_k13;
      WL_PUSHN(14);
    } else {
      u64 _t_10 = task_node(e, FID_pf_core_bs_passed_k13, WL_CONT, WL_IDX, 1);
      e.mem[_t_10 + 0] = _uc_6;
      e.mem[_t_10 + 1] = _dt_6;
      e.mem[_t_10 + 2] = _p_6;
      e.mem[_t_10 + 3] = _ly_24;
      e.mem[_t_10 + 4] = _ly_25;
      e.mem[_t_10 + 5] = _ly_26;
      e.mem[_t_10 + 6] = _ly_27;
      e.mem[_t_10 + 7] = _rb_30;
      e.mem[_t_10 + 8] = _rb_31;
      e.mem[_t_10 + 9] = _rb_32;
      e.mem[_t_10 + 10] = _rb_33;
      e.mem[_t_10 + 11] = _rb_34;
      e.mem[_t_10 + 12] = _pr_7;
      WL_CONT = term_tsk(FID_pf_core_bs_passed_k13, _t_10);
      WL_IDX = 13;
    }
    if (!DEVICE && !seq && fid_nofk(FID_pf_core_collect)) {
      u64 _t_11 = task_node(e, FID_pf_core_collect, WL_CONT, WL_IDX, 0);
      e.mem[_t_11 + 0] = _h_6;
      e.mem[_t_11 + 1] = _ly_27;
      e.mem[_t_11 + 2] = _o_2[0];
      e.mem[_t_11 + 3] = term_pak(CID_pf_core_BLNil, 0);
      return term_tsk(FID_pf_core_collect, _t_11);
    }
    r0 = _h_6;
    r1 = _ly_27;
    r2 = _o_2[0];
    r3 = term_pak(CID_pf_core_BLNil, 0);
    WL_JMP(FID_pf_core_collect);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_core_bs_passed_k13)
    WL_POPN(13);
    Term _uc_7 = STK(0);
    Term _dt_7 = STK(1);
    u32 _p_7 = STK(2);
    u32 _ly_28 = STK(3);
    u32 _ly_29 = STK(4);
    u32 _ly_30 = STK(5);
    u32 _ly_31 = STK(6);
    u32 _rb_35 = STK(7);
    u32 _rb_36 = STK(8);
    u32 _rb_37 = STK(9);
    u32 _rb_38 = STK(10);
    u32 _rb_39 = STK(11);
    Term _pr_8 = STK(12);
    Term _h_7 = r0;
    Term _h_8 = r1;
    WL_OPEN
    Term _o_3[1];
    if (spin_pf_core_shl(e, _o_3, 1ull, _ly_30) == 0) {
      return 0;
    }
    if (seq) {
      WL_ROOM(9);
      STK(0) = _pr_8;
      STK(1) = _uc_7;
      STK(2) = _dt_7;
      STK(3) = _p_7;
      STK(4) = _ly_30;
      STK(5) = _ly_31;
      STK(6) = _h_7;
      STK(7) = _h_8;
      STK(8) = FID_pf_core_bs_passed_k15;
      WL_PUSHN(9);
    } else {
      u64 _t_12 = task_node(e, FID_pf_core_bs_passed_k15, WL_CONT, WL_IDX, 1);
      e.mem[_t_12 + 0] = _pr_8;
      e.mem[_t_12 + 1] = _uc_7;
      e.mem[_t_12 + 2] = _dt_7;
      e.mem[_t_12 + 3] = _p_7;
      e.mem[_t_12 + 4] = _ly_30;
      e.mem[_t_12 + 5] = _ly_31;
      e.mem[_t_12 + 6] = _h_7;
      e.mem[_t_12 + 7] = _h_8;
      WL_CONT = term_tsk(FID_pf_core_bs_passed_k15, _t_12);
      WL_IDX = 8;
    }
    if (!DEVICE && !seq && fid_nofk(FID_pf_core_gq_new)) {
      u64 _t_13 = task_node(e, FID_pf_core_gq_new, WL_CONT, WL_IDX, 0);
      e.mem[_t_13 + 0] = ((u64)((u32)_o_3[0]));
      return term_tsk(FID_pf_core_gq_new, _t_13);
    }
    r0 = ((u64)((u32)_o_3[0]));
    WL_JMP(FID_pf_core_gq_new);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_core_bs_passed_k15)
    WL_POPN(8);
    Term _pr_9 = STK(0);
    Term _uc_8 = STK(1);
    Term _dt_8 = STK(2);
    u32 _p_8 = STK(3);
    u32 _ly_32 = STK(4);
    u32 _ly_33 = STK(5);
    Term _h_10 = STK(6);
    Term _h_11 = STK(7);
    Term _h_9 = r0;
    WL_OPEN
    if (seq) {
      WL_ROOM(8);
      STK(0) = _pr_9;
      STK(1) = _uc_8;
      STK(2) = _dt_8;
      STK(3) = _p_8;
      STK(4) = _ly_32;
      STK(5) = _ly_33;
      STK(6) = _h_10;
      STK(7) = FID_pf_core_bs_passed_k17;
      WL_PUSHN(8);
    } else {
      u64 _t_14 = task_node(e, FID_pf_core_bs_passed_k17, WL_CONT, WL_IDX, 1);
      e.mem[_t_14 + 0] = _pr_9;
      e.mem[_t_14 + 1] = _uc_8;
      e.mem[_t_14 + 2] = _dt_8;
      e.mem[_t_14 + 3] = _p_8;
      e.mem[_t_14 + 4] = _ly_32;
      e.mem[_t_14 + 5] = _ly_33;
      e.mem[_t_14 + 6] = _h_10;
      WL_CONT = term_tsk(FID_pf_core_bs_passed_k17, _t_14);
      WL_IDX = 7;
    }
    if (!DEVICE && !seq && fid_nofk(FID_pf_core_transpose)) {
      u64 _t_15 = task_node(e, FID_pf_core_transpose, WL_CONT, WL_IDX, 0);
      e.mem[_t_15 + 0] = _h_11;
      e.mem[_t_15 + 1] = _h_9;
      return term_tsk(FID_pf_core_transpose, _t_15);
    }
    r0 = _h_11;
    r1 = _h_9;
    WL_JMP(FID_pf_core_transpose);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_core_bs_passed_k17)
    WL_POPN(7);
    Term _pr_10 = STK(0);
    Term _uc_9 = STK(1);
    Term _dt_9 = STK(2);
    u32 _p_9 = STK(3);
    u32 _ly_34 = STK(4);
    u32 _ly_35 = STK(5);
    Term _h_13 = STK(6);
    Term _h_12 = r0;
    WL_OPEN
    if (seq) {
      WL_ROOM(7);
      STK(0) = _pr_10;
      STK(1) = _uc_9;
      STK(2) = _dt_9;
      STK(3) = _p_9;
      STK(4) = _ly_35;
      STK(5) = _h_13;
      STK(6) = FID_pf_core_bs_passed_k19;
      WL_PUSHN(7);
    } else {
      u64 _t_16 = task_node(e, FID_pf_core_bs_passed_k19, WL_CONT, WL_IDX, 1);
      e.mem[_t_16 + 0] = _pr_10;
      e.mem[_t_16 + 1] = _uc_9;
      e.mem[_t_16 + 2] = _dt_9;
      e.mem[_t_16 + 3] = _p_9;
      e.mem[_t_16 + 4] = _ly_35;
      e.mem[_t_16 + 5] = _h_13;
      WL_CONT = term_tsk(FID_pf_core_bs_passed_k19, _t_16);
      WL_IDX = 6;
    }
    if (!DEVICE && !seq && fid_nofk(FID_pf_core_gq_tree)) {
      u64 _t_17 = task_node(e, FID_pf_core_gq_tree, WL_CONT, WL_IDX, 0);
      e.mem[_t_17 + 0] = ((u64)(_ly_34));
      e.mem[_t_17 + 1] = _h_12;
      return term_tsk(FID_pf_core_gq_tree, _t_17);
    }
    r0 = ((u64)(_ly_34));
    r1 = _h_12;
    WL_JMP(FID_pf_core_gq_tree);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_core_bs_passed_k19)
    WL_POPN(6);
    Term _pr_11 = STK(0);
    Term _uc_10 = STK(1);
    Term _dt_10 = STK(2);
    u32 _p_10 = STK(3);
    u32 _ly_36 = STK(4);
    Term _h_16 = STK(5);
    Term _h_14 = r0;
    Term _h_15 = r1;
    WL_OPEN
    u64 _nd_1 = heap_alloc(e, 3);
    e.mem[_nd_1 + 0] = _pr_11;
    e.mem[_nd_1 + 1] = _uc_10;
    e.mem[_nd_1 + 2] = _dt_10;
    e.mem[_nd_1 + 3] = _p_10;
    e.mem[_nd_1 + 4] = _ly_36;
    e.mem[_nd_1 + 5] = _h_16;
    u64 _nd_3 = heap_alloc(e, 1);
    e.mem[_nd_3 + 0] = _h_14;
    e.mem[_nd_3 + 1] = _h_15;
    if (!DEVICE && !seq && fid_nofk(FID_pf_core_apply)) {
      u64 _t_20 = task_node(e, FID_pf_core_apply, WL_CONT, WL_IDX, 0);
      e.mem[_t_20 + 0] = term_clo(FID_pf_core_bs_passed_c20, _nd_1);
      e.mem[_t_20 + 1] = term_ctr(CID_Tuple, _nd_3);
      return term_tsk(FID_pf_core_apply, _t_20);
    }
    r0 = term_clo(FID_pf_core_bs_passed_c20, _nd_1);
    r1 = term_ctr(CID_Tuple, _nd_3);
    WL_JMP(FID_pf_core_apply);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_core_bs_passed_c20)
    Term _pr_12 = r0;
    Term _uc_11 = r1;
    Term _dt_11 = r2;
    u32 _p_11 = r3;
    u32 _ly_37 = r4;
    Term _h_17 = r5;
    Term _x_1 = r6;
    WL_OPEN
    u64 _sp_1 = term_loc(_x_1);
    Term _f_2 = e.mem[_sp_1 + 0];
    Term _f_3 = e.mem[_sp_1 + 1];
    heap_free(e, 1, _sp_1);
    term_sink(e, _f_3);
    if (seq) {
      WL_ROOM(6);
      STK(0) = _pr_12;
      STK(1) = _uc_11;
      STK(2) = _p_11;
      STK(3) = _ly_37;
      STK(4) = _h_17;
      STK(5) = FID_pf_core_bs_passed_k22;
      WL_PUSHN(6);
    } else {
      u64 _t_18 = task_node(e, FID_pf_core_bs_passed_k22, WL_CONT, WL_IDX, 1);
      e.mem[_t_18 + 0] = _pr_12;
      e.mem[_t_18 + 1] = _uc_11;
      e.mem[_t_18 + 2] = _p_11;
      e.mem[_t_18 + 3] = _ly_37;
      e.mem[_t_18 + 4] = _h_17;
      WL_CONT = term_tsk(FID_pf_core_bs_passed_k22, _t_18);
      WL_IDX = 5;
    }
    if (!DEVICE && !seq && fid_nofk(FID_pf_core_par_apply)) {
      u64 _t_19 = task_node(e, FID_pf_core_par_apply, WL_CONT, WL_IDX, 0);
      e.mem[_t_19 + 0] = _dt_11;
      e.mem[_t_19 + 1] = _f_2;
      return term_tsk(FID_pf_core_par_apply, _t_19);
    }
    r0 = _dt_11;
    r1 = _f_2;
    WL_JMP(FID_pf_core_par_apply);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_core_bs_passed_k22)
    WL_POPN(5);
    Term _pr_13 = STK(0);
    Term _uc_12 = STK(1);
    u32 _p_12 = STK(2);
    u32 _ly_38 = STK(3);
    Term _h_19 = STK(4);
    Term _h_18 = r0;
    WL_OPEN
    Term _o_4[1];
    if (spin_pf_core_arr_add(e, _o_4, _ly_38, _h_19, _uc_12) == 0) {
      return 0;
    }
    u64 _nd_2 = heap_alloc(e, 2);
    e.mem[_nd_2 + 0] = _pr_13;
    e.mem[_nd_2 + 1] = _o_4[0];
    e.mem[_nd_2 + 2] = _h_18;
    e.mem[_nd_2 + 3] = U32_BIN(_p_12, +, 1ull);
    r0 = term_ctr(CID_pf_core_BS, _nd_2);
    WL_RETN(1);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_core_bs_passed_k23)
    Term _r_0 = r0;
    WL_OPEN
    u64 _sp_2 = term_loc(_r_0);
    Term _f_4 = e.mem[_sp_2 + 0];
    Term _f_5 = e.mem[_sp_2 + 1];
    Term _f_6 = e.mem[_sp_2 + 2];
    u32 _f_7 = e.mem[_sp_2 + 3];
    heap_free(e, 2, _sp_2);
    r0 = _f_4;
    r1 = _f_5;
    r2 = _f_6;
    r3 = _f_7;
    WL_RETN(4);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_U32_show_go)
    Term _f_0 = r0;
    u32 _n_0 = r1;
    Term _acc_0 = r2;
    WL_OPEN
    WL_SPIN
    if (_f_0 == 0) {
      r0 = _acc_0;
      WL_RETN(1);
    } else {
      Term _g_0 = (_f_0 - 1);
      u32 _s_0 = U32_BIN(_n_0, ==, 0);
      if (_s_0 == 1) {
        r0 = _acc_0;
        WL_RETN(1);
      } else {
        Term _a_0 = ((u32)(10ull) == 0 ? _n_0 : U32_BIN(_n_0, -, U32_QUO((u32)(_n_0), (u32)(10ull)) * 10ull));
        u64 _nd_0 = heap_alloc(e, 1);
        e.mem[_nd_0 + 0] = rfc_seal(e, U32_BIN(48ull, +, _a_0));
        e.mem[_nd_0 + 1] = rfc_seal(e, _acc_0);
        r0 = _g_0;
        r1 = ((u32)(10ull) == 0 ? 0 : (u64)U32_QUO((u32)(_n_0), (u32)(10ull)));
        r2 = term_ctr(CID_SCon, _nd_0);
        _f_0 = r0;
        _n_0 = r1;
        _acc_0 = r2;
        WL_AGAIN(FID_U32_show_go);
      }
    }
    WL_SPUN
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_fasta_ap)
    Term _body_0 = r0;
    Term _value_0 = r1;
    WL_OPEN
    if (!DEVICE && !seq && fid_nofk(FID_Clo_apply)) {
      u64 _t_0 = task_node(e, FID_Clo_apply, WL_CONT, WL_IDX, 0);
      e.mem[_t_0 + 0] = _body_0;
      e.mem[_t_0 + 1] = _value_0;
      return term_tsk(FID_Clo_apply, _t_0);
    }
    r0 = _body_0;
    r1 = _value_0;
    WL_JMP(FID_Clo_apply);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_fasta_par_chunks)
    Term _ct_0 = r0;
    u32 _k_0 = r1;
    WL_OPEN
    WL_SPIN
    if (term_aux(_ct_0) == CID_pf_fasta_CTNil) {
      r0 = term_pak(CID_pf_fasta_CONil, 0);
      WL_RETN(1);
    } else if (term_aux(_ct_0) == CID_pf_fasta_CTLeaf) {
      u64 _sp_0 = term_loc(_ct_0);
      Term _f_0 = e.mem[_sp_0 + 0];
      heap_free(e, 0, _sp_0);
      if (seq) {
        WL_ROOM(1);
        STK(0) = FID_pf_fasta_par_chunks_k1;
        WL_PUSHN(1);
      } else {
        u64 _t_0 = task_node(e, FID_pf_fasta_par_chunks_k1, WL_CONT, WL_IDX, 1);
        WL_CONT = term_tsk(FID_pf_fasta_par_chunks_k1, _t_0);
        WL_IDX = 0;
      }
      if (!DEVICE && !seq && fid_nofk(FID_pf_fasta_chunk_task)) {
        u64 _t_1 = task_node(e, FID_pf_fasta_chunk_task, WL_CONT, WL_IDX, 0);
        e.mem[_t_1 + 0] = _k_0;
        e.mem[_t_1 + 1] = _f_0;
        return term_tsk(FID_pf_fasta_chunk_task, _t_1);
      }
      r0 = _k_0;
      r1 = _f_0;
      WL_JMP(FID_pf_fasta_chunk_task);
    } else {
      u64 _sp_1 = term_loc(_ct_0);
      Term _f_1 = e.mem[_sp_1 + 0];
      Term _f_2 = e.mem[_sp_1 + 1];
      heap_free(e, 1, _sp_1);
      if (!seq) {
        u64 _t_2 = task_node(e, FID_pf_fasta_par_chunks_j2, WL_CONT, WL_IDX, 2);
        u64 _t_3 = task_node(e, FID_pf_fasta_par_chunks, term_tsk(FID_pf_fasta_par_chunks_j2, _t_2), 0, 0);
        e.mem[_t_3 + 0] = _f_1;
        e.mem[_t_3 + 1] = _k_0;
        e.mem[_t_2 + 0] = term_tsk(FID_pf_fasta_par_chunks, _t_3);
        u64 _t_4 = task_node(e, FID_pf_fasta_par_chunks, term_tsk(FID_pf_fasta_par_chunks_j2, _t_2), 1, 0);
        e.mem[_t_4 + 0] = _f_2;
        e.mem[_t_4 + 1] = _k_0;
        e.mem[_t_2 + 1] = term_tsk(FID_pf_fasta_par_chunks, _t_4);
        return term_tsk(FID_pf_fasta_par_chunks_j2, _t_2);
      }
      WL_ROOM(3);
      STK(0) = _f_2;
      STK(1) = _k_0;
      STK(2) = FID_pf_fasta_par_chunks_k3;
      WL_PUSHN(3);
      r0 = _f_1;
      r1 = _k_0;
      _ct_0 = r0;
      _k_0 = r1;
      WL_AGAIN(FID_pf_fasta_par_chunks);
    }
    WL_SPUN
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_fasta_par_chunks_k1)
    u32 _h_0 = r0;
    Term _h_1 = r1;
    Term _h_2 = r2;
    Term _h_3 = r3;
    Term _h_4 = r4;
    u32 _h_5 = r5;
    WL_OPEN
    u64 _nd_0 = heap_alloc(e, 3);
    e.mem[_nd_0 + 0] = _h_0;
    e.mem[_nd_0 + 1] = _h_1;
    e.mem[_nd_0 + 2] = _h_2;
    e.mem[_nd_0 + 3] = _h_3;
    e.mem[_nd_0 + 4] = _h_4;
    e.mem[_nd_0 + 5] = _h_5;
    r0 = term_ctr(CID_pf_fasta_COLeaf, _nd_0);
    WL_RETN(1);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_fasta_par_chunks_k3)
    Term _f_3 = STK(-2);
    u32 _k_1 = STK(-1);
    Term _a_0 = r0;
    WL_OPEN
    WL_ROOM(2);
    STK(0) = _a_0;
    STK(1) = FID_pf_fasta_par_chunks_k4;
    WL_PUSHN(2);
    if (!DEVICE && !seq && fid_nofk(FID_pf_fasta_par_chunks)) {
      u64 _t_5 = task_node(e, FID_pf_fasta_par_chunks, WL_CONT, WL_IDX, 0);
      e.mem[_t_5 + 0] = _f_3;
      e.mem[_t_5 + 1] = _k_1;
      return term_tsk(FID_pf_fasta_par_chunks, _t_5);
    }
    r0 = _f_3;
    r1 = _k_1;
    WL_JMP(FID_pf_fasta_par_chunks);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_fasta_par_chunks_k4)
    WL_POPN(3);
    Term _a_1 = STK(2);
    Term _b_0 = r0;
    WL_OPEN
    if (!DEVICE && !seq && fid_nofk(FID_pf_fasta_par_chunks_j2)) {
      u64 _t_6 = task_node(e, FID_pf_fasta_par_chunks_j2, WL_CONT, WL_IDX, 0);
      e.mem[_t_6 + 0] = _a_1;
      e.mem[_t_6 + 1] = _b_0;
      return term_tsk(FID_pf_fasta_par_chunks_j2, _t_6);
    }
    r0 = _a_1;
    r1 = _b_0;
    WL_JMP(FID_pf_fasta_par_chunks_j2);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_fasta_par_chunks_j2)
    Term _a_2 = r0;
    Term _b_1 = r1;
    WL_OPEN
    Term _o_0[1];
    if (spin_pf_fasta_co_join(e, _o_0, _a_2, _b_1) == 0) {
      return 0;
    }
    r0 = _o_0[0];
    WL_RETN(1);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_fasta_co_fold)
    Term _co_0 = r0;
    u32 _k_0 = r1;
    Term _fa_0 = r2;
    Term _fa_1 = r3;
    WL_OPEN
    WL_SPIN
    if (term_aux(_co_0) == CID_pf_fasta_CONil) {
      r0 = _fa_0;
      r1 = _fa_1;
      WL_RETN(2);
    } else if (term_aux(_co_0) == CID_pf_fasta_COLeaf) {
      u64 _sp_0 = term_loc(_co_0);
      u32 _f_0 = e.mem[_sp_0 + 0];
      Term _f_1 = e.mem[_sp_0 + 1];
      Term _f_2 = e.mem[_sp_0 + 2];
      Term _f_3 = e.mem[_sp_0 + 3];
      Term _f_4 = e.mem[_sp_0 + 4];
      u32 _f_5 = e.mem[_sp_0 + 5];
      if (_f_0 == 1) {
        heap_free(e, 3, _sp_0);
        if (seq) {
          WL_ROOM(7);
          STK(0) = _k_0;
          STK(1) = _f_2;
          STK(2) = _f_3;
          STK(3) = _f_4;
          STK(4) = _f_5;
          STK(5) = _fa_1;
          STK(6) = FID_pf_fasta_co_fold_k1;
          WL_PUSHN(7);
        } else {
          u64 _t_0 = task_node(e, FID_pf_fasta_co_fold_k1, WL_CONT, WL_IDX, 1);
          e.mem[_t_0 + 0] = _k_0;
          e.mem[_t_0 + 1] = _f_2;
          e.mem[_t_0 + 2] = _f_3;
          e.mem[_t_0 + 3] = _f_4;
          e.mem[_t_0 + 4] = _f_5;
          e.mem[_t_0 + 5] = _fa_1;
          WL_CONT = term_tsk(FID_pf_fasta_co_fold_k1, _t_0);
          WL_IDX = 6;
        }
        if (!DEVICE && !seq && fid_nofk(FID_pf_fasta_app)) {
          u64 _t_1 = task_node(e, FID_pf_fasta_app, WL_CONT, WL_IDX, 0);
          e.mem[_t_1 + 0] = _fa_0;
          e.mem[_t_1 + 1] = _f_1;
          return term_tsk(FID_pf_fasta_app, _t_1);
        }
        r0 = _fa_0;
        r1 = _f_1;
        WL_JMP(FID_pf_fasta_app);
      } else {
        term_sink(e, _f_2);
        term_sink(e, _f_3);
        term_sink(e, _f_4);
        heap_free(e, 3, _sp_0);
        if (seq) {
          WL_ROOM(2);
          STK(0) = _fa_1;
          STK(1) = FID_pf_fasta_co_fold_k3;
          WL_PUSHN(2);
        } else {
          u64 _t_2 = task_node(e, FID_pf_fasta_co_fold_k3, WL_CONT, WL_IDX, 1);
          e.mem[_t_2 + 0] = _fa_1;
          WL_CONT = term_tsk(FID_pf_fasta_co_fold_k3, _t_2);
          WL_IDX = 1;
        }
        if (!DEVICE && !seq && fid_nofk(FID_pf_fasta_app)) {
          u64 _t_3 = task_node(e, FID_pf_fasta_app, WL_CONT, WL_IDX, 0);
          e.mem[_t_3 + 0] = _fa_0;
          e.mem[_t_3 + 1] = _f_1;
          return term_tsk(FID_pf_fasta_app, _t_3);
        }
        r0 = _fa_0;
        r1 = _f_1;
        WL_JMP(FID_pf_fasta_app);
      }
    } else {
      u64 _sp_1 = term_loc(_co_0);
      Term _f_10 = e.mem[_sp_1 + 0];
      Term _f_11 = e.mem[_sp_1 + 1];
      heap_free(e, 1, _sp_1);
      if (seq) {
        WL_ROOM(3);
        STK(0) = _f_11;
        STK(1) = _k_0;
        STK(2) = FID_pf_fasta_co_fold_k5;
        WL_PUSHN(3);
      } else {
        u64 _t_4 = task_node(e, FID_pf_fasta_co_fold_k5, WL_CONT, WL_IDX, 1);
        e.mem[_t_4 + 0] = _f_11;
        e.mem[_t_4 + 1] = _k_0;
        WL_CONT = term_tsk(FID_pf_fasta_co_fold_k5, _t_4);
        WL_IDX = 2;
      }
      r0 = _f_10;
      r1 = _k_0;
      r2 = _fa_0;
      r3 = _fa_1;
      _co_0 = r0;
      _k_0 = r1;
      _fa_0 = r2;
      _fa_1 = r3;
      WL_AGAIN(FID_pf_fasta_co_fold);
    }
    WL_SPUN
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_fasta_co_fold_k1)
    WL_POPN(6);
    u32 _k_1 = STK(0);
    Term _f_6 = STK(1);
    Term _f_7 = STK(2);
    Term _f_8 = STK(3);
    u32 _f_9 = STK(4);
    Term _fa_2 = STK(5);
    Term _h_0 = r0;
    WL_OPEN
    Term _o_0[3];
    if (spin_pf_fasta_piece_all(e, _o_0, _k_1, _h_0) == 0) {
      return 0;
    }
    u64 _nd_0 = heap_alloc(e, 2);
    e.mem[_nd_0 + 0] = _o_0[0];
    e.mem[_nd_0 + 1] = _o_0[1];
    e.mem[_nd_0 + 2] = (u32)_o_0[2];
    e.mem[_nd_0 + 3] = _fa_2;
    u64 _nd_1 = heap_alloc(e, 2);
    e.mem[_nd_1 + 0] = _f_7;
    e.mem[_nd_1 + 1] = _f_8;
    e.mem[_nd_1 + 2] = _f_9;
    e.mem[_nd_1 + 3] = term_ctr(CID_pf_fasta_PLCon, _nd_0);
    r0 = _f_6;
    r1 = term_ctr(CID_pf_fasta_PLCon, _nd_1);
    WL_RETN(2);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_fasta_co_fold_k3)
    WL_POPN(1);
    Term _fa_3 = STK(0);
    Term _h_1 = r0;
    WL_OPEN
    r0 = _h_1;
    r1 = _fa_3;
    WL_RETN(2);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_fasta_co_fold_k5)
    WL_POPN(2);
    Term _f_12 = STK(0);
    u32 _k_2 = STK(1);
    Term _h_2 = r0;
    Term _h_3 = r1;
    WL_OPEN
    if (!DEVICE && !seq && fid_nofk(FID_pf_fasta_co_fold)) {
      u64 _t_5 = task_node(e, FID_pf_fasta_co_fold, WL_CONT, WL_IDX, 0);
      e.mem[_t_5 + 0] = _f_12;
      e.mem[_t_5 + 1] = _k_2;
      e.mem[_t_5 + 2] = _h_2;
      e.mem[_t_5 + 3] = _h_3;
      return term_tsk(FID_pf_fasta_co_fold, _t_5);
    }
    r0 = _f_12;
    r1 = _k_2;
    r2 = _h_2;
    r3 = _h_3;
    WL_JMP(FID_pf_fasta_co_fold);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_core_apply)
    Term _body_0 = r0;
    Term _value_0 = r1;
    WL_OPEN
    if (!DEVICE && !seq && fid_nofk(FID_Clo_apply)) {
      u64 _t_0 = task_node(e, FID_Clo_apply, WL_CONT, WL_IDX, 0);
      e.mem[_t_0 + 0] = _body_0;
      e.mem[_t_0 + 1] = _value_0;
      return term_tsk(FID_Clo_apply, _t_0);
    }
    r0 = _body_0;
    r1 = _value_0;
    WL_JMP(FID_Clo_apply);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_write_rows)
    Term _rows_0 = r0;
    Term _w_0 = r1;
    Term _w_1 = r2;
    WL_OPEN
    if (term_aux(_rows_0) == CID_Nil) {
      u64 _nd_0 = heap_alloc(e, 1);
      e.mem[_nd_0 + 0] = _w_0;
      e.mem[_nd_0 + 1] = _w_1;
      r0 = term_clo(FID_write_rows_c0, _nd_0);
      WL_RETN(1);
    } else {
      Term _fb_0[2];
      u64 _sp_0 = ctr_take(e, _rows_0, 2, _fb_0);
      Term _f_0 = _fb_0[0];
      Term _f_1 = _fb_0[1];
      u64 _nd_2 = heap_alloc(e, 0);
      e.mem[_nd_2 + 0] = _f_1;
      if (term_aux(_w_1) == CID_Nil) {
        term_sink(e, _f_0);
        Term _k_0 = term_clo(FID_write_rows_c1, _nd_2);
        u64 _nd_3 = _sp_0 >= HEAP_OFF ? _sp_0 : heap_alloc(e, 1);
        e.mem[_nd_3 + 0] = _w_0;
        e.mem[_nd_3 + 1] = term_pak(CID_Nil, 0);
        if (!DEVICE && !seq && fid_nofk(FID_Clo_apply)) {
          u64 _t_2 = task_node(e, FID_Clo_apply, WL_CONT, WL_IDX, 0);
          e.mem[_t_2 + 0] = _k_0;
          e.mem[_t_2 + 1] = term_ctr(CID_WF, _nd_3);
          return term_tsk(FID_Clo_apply, _t_2);
        }
        r0 = _k_0;
        r1 = term_ctr(CID_WF, _nd_3);
        WL_JMP(FID_Clo_apply);
      } else {
        Term _fb_1[2];
        u64 _sp_2 = ctr_take(e, _w_1, 2, _fb_1);
        Term _f_5 = _fb_1[0];
        Term _f_6 = _fb_1[1];
        Term _k_1 = term_clo(FID_write_rows_c1, _nd_2);
        spare_free(e, 1, _sp_2);
        spare_free(e, 1, _sp_0);
        if (seq) {
          WL_ROOM(5);
          STK(0) = _w_0;
          STK(1) = _f_5;
          STK(2) = _f_6;
          STK(3) = _k_1;
          STK(4) = FID_write_rows_k3;
          WL_PUSHN(5);
        } else {
          u64 _t_3 = task_node(e, FID_write_rows_k3, WL_CONT, WL_IDX, 1);
          e.mem[_t_3 + 0] = _w_0;
          e.mem[_t_3 + 1] = _f_5;
          e.mem[_t_3 + 2] = _f_6;
          e.mem[_t_3 + 3] = _k_1;
          WL_CONT = term_tsk(FID_write_rows_k3, _t_3);
          WL_IDX = 4;
        }
        if (!DEVICE && !seq && fid_nofk(FID_bytes_app)) {
          u64 _t_4 = task_node(e, FID_bytes_app, WL_CONT, WL_IDX, 0);
          e.mem[_t_4 + 0] = _f_0;
          e.mem[_t_4 + 1] = term_ctr(CID_Con, STAT_OFF + 12);
          return term_tsk(FID_bytes_app, _t_4);
        }
        r0 = _f_0;
        r1 = term_ctr(CID_Con, STAT_OFF + 12);
        WL_JMP(FID_bytes_app);
      }
    }
  }}
#endif

#if !DEVICE
  WL_CASE(FID_write_rows_c0)
    Term _w_2 = r0;
    Term _w_3 = r1;
    Term _x_0 = r2;
    WL_OPEN
    u64 _nd_1 = heap_alloc(e, 1);
    e.mem[_nd_1 + 0] = _w_2;
    e.mem[_nd_1 + 1] = _w_3;
    if (!DEVICE && !seq && fid_nofk(FID_IO_pure)) {
      u64 _t_0 = task_node(e, FID_IO_pure, WL_CONT, WL_IDX, 0);
      e.mem[_t_0 + 0] = term_ctr(CID_WF, _nd_1);
      e.mem[_t_0 + 1] = _x_0;
      return term_tsk(FID_IO_pure, _t_0);
    }
    r0 = term_ctr(CID_WF, _nd_1);
    r1 = _x_0;
    WL_JMP(FID_IO_pure);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_write_rows_c1)
    Term _f_2 = r0;
    Term _x_1 = r1;
    WL_OPEN
    u64 _sp_1 = term_loc(_x_1);
    Term _f_3 = e.mem[_sp_1 + 0];
    Term _f_4 = e.mem[_sp_1 + 1];
    heap_free(e, 1, _sp_1);
    if (!DEVICE && !seq && fid_nofk(FID_write_rows)) {
      u64 _t_1 = task_node(e, FID_write_rows, WL_CONT, WL_IDX, 0);
      e.mem[_t_1 + 0] = _f_2;
      e.mem[_t_1 + 1] = _f_3;
      e.mem[_t_1 + 2] = _f_4;
      return term_tsk(FID_write_rows, _t_1);
    }
    r0 = _f_2;
    r1 = _f_3;
    r2 = _f_4;
    WL_JMP(FID_write_rows);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_write_rows_k3)
    WL_POPN(4);
    Term _w_4 = STK(0);
    Term _f_7 = STK(1);
    Term _f_8 = STK(2);
    Term _k_2 = STK(3);
    Term _h_0 = r0;
    WL_OPEN
    u64 _nd_4 = heap_alloc(e, 1);
    e.mem[_nd_4 + 0] = rfc_seal(e, 44ull);
    e.mem[_nd_4 + 1] = rfc_seal(e, _h_0);
    if (seq) {
      WL_ROOM(4);
      STK(0) = _w_4;
      STK(1) = _f_8;
      STK(2) = _k_2;
      STK(3) = FID_write_rows_k5;
      WL_PUSHN(4);
    } else {
      u64 _t_5 = task_node(e, FID_write_rows_k5, WL_CONT, WL_IDX, 1);
      e.mem[_t_5 + 0] = _w_4;
      e.mem[_t_5 + 1] = _f_8;
      e.mem[_t_5 + 2] = _k_2;
      WL_CONT = term_tsk(FID_write_rows_k5, _t_5);
      WL_IDX = 3;
    }
    if (!DEVICE && !seq && fid_nofk(FID_bytes_app)) {
      u64 _t_6 = task_node(e, FID_bytes_app, WL_CONT, WL_IDX, 0);
      e.mem[_t_6 + 0] = _f_7;
      e.mem[_t_6 + 1] = term_ctr(CID_Con, _nd_4);
      return term_tsk(FID_bytes_app, _t_6);
    }
    r0 = _f_7;
    r1 = term_ctr(CID_Con, _nd_4);
    WL_JMP(FID_bytes_app);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_write_rows_k5)
    WL_POPN(3);
    Term _w_5 = STK(0);
    Term _f_9 = STK(1);
    Term _k_3 = STK(2);
    Term _h_1 = r0;
    WL_OPEN
    u64 _nd_5 = heap_alloc(e, 2);
    e.mem[_nd_5 + 0] = _w_5;
    e.mem[_nd_5 + 1] = _f_9;
    e.mem[_nd_5 + 2] = _k_3;
    e.mem[_nd_5 + 3] = _h_1;
    r0 = term_clo(FID_write_rows_c6, _nd_5);
    WL_RETN(1);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_write_rows_c6)
    Term _w_6 = r0;
    Term _f_10 = r1;
    Term _k_4 = r2;
    Term _h_2 = r3;
    Term _x_2 = r4;
    WL_OPEN
    Term _o_0[1];
    if (spin_put(e, _o_0, _w_6, _h_2) == 0) {
      return 0;
    }
    u64 _nd_6 = heap_alloc(e, 1);
    e.mem[_nd_6 + 0] = _f_10;
    e.mem[_nd_6 + 1] = _k_4;
    if (!DEVICE && !seq && fid_nofk(FID_IO_bind)) {
      u64 _t_8 = task_node(e, FID_IO_bind, WL_CONT, WL_IDX, 0);
      e.mem[_t_8 + 0] = _o_0[0];
      e.mem[_t_8 + 1] = term_clo(FID_write_rows_c7, _nd_6);
      e.mem[_t_8 + 2] = _x_2;
      return term_tsk(FID_IO_bind, _t_8);
    }
    r0 = _o_0[0];
    r1 = term_clo(FID_write_rows_c7, _nd_6);
    r2 = _x_2;
    WL_JMP(FID_IO_bind);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_write_rows_c7)
    Term _f_11 = r0;
    Term _k_5 = r1;
    Term _x_3 = r2;
    WL_OPEN
    u64 _nd_7 = heap_alloc(e, 1);
    e.mem[_nd_7 + 0] = _x_3;
    e.mem[_nd_7 + 1] = _f_11;
    if (!DEVICE && !seq && fid_nofk(FID_Clo_apply)) {
      u64 _t_7 = task_node(e, FID_Clo_apply, WL_CONT, WL_IDX, 0);
      e.mem[_t_7 + 0] = _k_5;
      e.mem[_t_7 + 1] = term_ctr(CID_WF, _nd_7);
      return term_tsk(FID_Clo_apply, _t_7);
    }
    r0 = _k_5;
    r1 = term_ctr(CID_WF, _nd_7);
    WL_JMP(FID_Clo_apply);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_core_br_fin)
    u32 _ly_0 = r0;
    u32 _ly_1 = r1;
    u32 _ly_2 = r2;
    u32 _ly_3 = r3;
    u32 _fp_0 = r4;
    u32 _fp_1 = r5;
    u32 _fp_2 = r6;
    u32 _fp_3 = r7;
    u32 _fp_4 = r8;
    u32 _fp_5 = r9;
    Term _s_0 = r10;
    Term _s_1 = r11;
    Term _s_2 = r12;
    u32 _s_3 = r13;
    WL_OPEN
    if (seq) {
      WL_ROOM(2);
      STK(0) = _s_0;
      STK(1) = FID_pf_core_br_fin_k1;
      WL_PUSHN(2);
    } else {
      u64 _t_0 = task_node(e, FID_pf_core_br_fin_k1, WL_CONT, WL_IDX, 1);
      e.mem[_t_0 + 0] = _s_0;
      WL_CONT = term_tsk(FID_pf_core_br_fin_k1, _t_0);
      WL_IDX = 1;
    }
    if (!DEVICE && !seq && fid_nofk(FID_pf_core_par_final)) {
      u64 _t_1 = task_node(e, FID_pf_core_par_final, WL_CONT, WL_IDX, 0);
      e.mem[_t_1 + 0] = _s_2;
      e.mem[_t_1 + 1] = _s_1;
      e.mem[_t_1 + 2] = _ly_3;
      e.mem[_t_1 + 3] = _fp_0;
      e.mem[_t_1 + 4] = _fp_1;
      e.mem[_t_1 + 5] = _fp_2;
      e.mem[_t_1 + 6] = _fp_3;
      e.mem[_t_1 + 7] = _fp_4;
      e.mem[_t_1 + 8] = _fp_5;
      return term_tsk(FID_pf_core_par_final, _t_1);
    }
    r0 = _s_2;
    r1 = _s_1;
    r2 = _ly_3;
    r3 = _fp_0;
    r4 = _fp_1;
    r5 = _fp_2;
    r6 = _fp_3;
    r7 = _fp_4;
    r8 = _fp_5;
    WL_JMP(FID_pf_core_par_final);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_core_br_fin_k1)
    WL_POPN(1);
    Term _s_4 = STK(0);
    Term _h_0 = r0;
    WL_OPEN
    r0 = _s_4;
    r1 = _h_0;
    WL_RETN(2);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_core_dt_build)
    Term _d_0 = r0;
    u32 _r_0 = r1;
    u32 _rb_0 = r2;
    u32 _rb_1 = r3;
    u32 _rb_2 = r4;
    u32 _rb_3 = r5;
    u32 _rb_4 = r6;
    WL_OPEN
    WL_SPIN
    if (_d_0 == 0) {
      Term _o_0[1];
      if (spin_pf_core_bound(e, _o_0, _r_0, _rb_0, _rb_1, _rb_2, _rb_3, _rb_4) == 0) {
        return 0;
      }
      Term _o_1[1];
      if (spin_pf_core_bound(e, _o_1, U32_BIN(_r_0, +, 1ull), _rb_0, _rb_1, _rb_2, _rb_3, _rb_4) == 0) {
        return 0;
      }
      Term _a_0 = U32_BIN(10ull, +, 1ull);
      Term _fv_0[1];
      _fv_0[0] = 0ull;
      u64 _nd_0 = heap_alloc(e, 3);
      e.mem[_nd_0 + 0] = (u32)_o_0[0];
      e.mem[_nd_0 + 1] = (u32)_o_1[0];
      e.mem[_nd_0 + 2] = 10ull;
      e.mem[_nd_0 + 3] = 0ull;
      e.mem[_nd_0 + 4] = blk_new(e, 0, ((u64)(_a_0)), 0, 1, _fv_0);
      r0 = term_ctr(CID_pf_core_DTLeaf, _nd_0);
      WL_RETN(1);
    } else {
      Term _p_0 = (_d_0 - 1);
      u32 _h_0 = (_p_0 >= 32 ? 0 : U32_BIN(1ull, <<, _p_0));
      if (seq) {
        WL_ROOM(9);
        STK(0) = _p_0;
        STK(1) = _r_0;
        STK(2) = _rb_0;
        STK(3) = _rb_1;
        STK(4) = _rb_2;
        STK(5) = _rb_3;
        STK(6) = _rb_4;
        STK(7) = _h_0;
        STK(8) = FID_pf_core_dt_build_k1;
        WL_PUSHN(9);
      } else {
        u64 _t_0 = task_node(e, FID_pf_core_dt_build_k1, WL_CONT, WL_IDX, 1);
        e.mem[_t_0 + 0] = _p_0;
        e.mem[_t_0 + 1] = _r_0;
        e.mem[_t_0 + 2] = _rb_0;
        e.mem[_t_0 + 3] = _rb_1;
        e.mem[_t_0 + 4] = _rb_2;
        e.mem[_t_0 + 5] = _rb_3;
        e.mem[_t_0 + 6] = _rb_4;
        e.mem[_t_0 + 7] = _h_0;
        WL_CONT = term_tsk(FID_pf_core_dt_build_k1, _t_0);
        WL_IDX = 8;
      }
      r0 = _p_0;
      r1 = _r_0;
      r2 = _rb_0;
      r3 = _rb_1;
      r4 = _rb_2;
      r5 = _rb_3;
      r6 = _rb_4;
      _d_0 = r0;
      _r_0 = r1;
      _rb_0 = r2;
      _rb_1 = r3;
      _rb_2 = r4;
      _rb_3 = r5;
      _rb_4 = r6;
      WL_AGAIN(FID_pf_core_dt_build);
    }
    WL_SPUN
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_core_dt_build_k1)
    WL_POPN(8);
    Term _p_1 = STK(0);
    u32 _r_1 = STK(1);
    u32 _rb_5 = STK(2);
    u32 _rb_6 = STK(3);
    u32 _rb_7 = STK(4);
    u32 _rb_8 = STK(5);
    u32 _rb_9 = STK(6);
    u32 _h_2 = STK(7);
    Term _h_1 = r0;
    WL_OPEN
    if (seq) {
      WL_ROOM(2);
      STK(0) = _h_1;
      STK(1) = FID_pf_core_dt_build_k3;
      WL_PUSHN(2);
    } else {
      u64 _t_1 = task_node(e, FID_pf_core_dt_build_k3, WL_CONT, WL_IDX, 1);
      e.mem[_t_1 + 0] = _h_1;
      WL_CONT = term_tsk(FID_pf_core_dt_build_k3, _t_1);
      WL_IDX = 1;
    }
    if (!DEVICE && !seq && fid_nofk(FID_pf_core_dt_build)) {
      u64 _t_2 = task_node(e, FID_pf_core_dt_build, WL_CONT, WL_IDX, 0);
      e.mem[_t_2 + 0] = _p_1;
      e.mem[_t_2 + 1] = U32_BIN(_r_1, +, _h_2);
      e.mem[_t_2 + 2] = _rb_5;
      e.mem[_t_2 + 3] = _rb_6;
      e.mem[_t_2 + 4] = _rb_7;
      e.mem[_t_2 + 5] = _rb_8;
      e.mem[_t_2 + 6] = _rb_9;
      return term_tsk(FID_pf_core_dt_build, _t_2);
    }
    r0 = _p_1;
    r1 = U32_BIN(_r_1, +, _h_2);
    r2 = _rb_5;
    r3 = _rb_6;
    r4 = _rb_7;
    r5 = _rb_8;
    r6 = _rb_9;
    WL_JMP(FID_pf_core_dt_build);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_core_dt_build_k3)
    WL_POPN(1);
    Term _h_4 = STK(0);
    Term _h_3 = r0;
    WL_OPEN
    u64 _nd_1 = heap_alloc(e, 1);
    e.mem[_nd_1 + 0] = _h_4;
    e.mem[_nd_1 + 1] = _h_3;
    r0 = term_ctr(CID_pf_core_DTNode, _nd_1);
    WL_RETN(1);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pass_io)
    Term _fuel_0 = r0;
    u32 _c_0 = r1;
    u32 _c_1 = r2;
    u32 _c_2 = r3;
    u32 _c_3 = r4;
    u32 _c_4 = r5;
    u32 _c_5 = r6;
    u32 _c_6 = r7;
    u32 _c_7 = r8;
    u32 _c_8 = r9;
    u32 _c_9 = r10;
    u32 _c_10 = r11;
    u32 _c_11 = r12;
    u32 _c_12 = r13;
    u32 _ly_0 = r14;
    u32 _ly_1 = r15;
    u32 _ly_2 = r16;
    u32 _ly_3 = r17;
    u32 _rb_0 = r18;
    u32 _rb_1 = r19;
    u32 _rb_2 = r20;
    u32 _rb_3 = r21;
    u32 _rb_4 = r22;
    u32 _tm_0 = r23;
    Term _s_0 = r24;
    Term _s_1 = r25;
    Term _s_2 = r26;
    u32 _s_3 = r27;
    WL_OPEN
    if (_fuel_0 == 0) {
      u64 _nd_0 = heap_alloc(e, 2);
      e.mem[_nd_0 + 0] = _s_0;
      e.mem[_nd_0 + 1] = _s_1;
      e.mem[_nd_0 + 2] = _s_2;
      e.mem[_nd_0 + 3] = _s_3;
      r0 = term_clo(FID_pass_io_c0, _nd_0);
      WL_RETN(1);
    } else {
      Term _q_0 = (_fuel_0 - 1);
      u64 _nd_2 = heap_alloc(e, 5);
      e.mem[_nd_2 + 0] = _q_0;
      e.mem[_nd_2 + 1] = _c_0;
      e.mem[_nd_2 + 2] = _c_1;
      e.mem[_nd_2 + 3] = _c_2;
      e.mem[_nd_2 + 4] = _c_3;
      e.mem[_nd_2 + 5] = _c_4;
      e.mem[_nd_2 + 6] = _c_5;
      e.mem[_nd_2 + 7] = _c_6;
      e.mem[_nd_2 + 8] = _c_7;
      e.mem[_nd_2 + 9] = _c_8;
      e.mem[_nd_2 + 10] = _c_9;
      e.mem[_nd_2 + 11] = _c_10;
      e.mem[_nd_2 + 12] = _c_11;
      e.mem[_nd_2 + 13] = _c_12;
      e.mem[_nd_2 + 14] = _ly_0;
      e.mem[_nd_2 + 15] = _ly_1;
      e.mem[_nd_2 + 16] = _ly_2;
      e.mem[_nd_2 + 17] = _ly_3;
      e.mem[_nd_2 + 18] = _rb_0;
      e.mem[_nd_2 + 19] = _rb_1;
      e.mem[_nd_2 + 20] = _rb_2;
      e.mem[_nd_2 + 21] = _rb_3;
      e.mem[_nd_2 + 22] = _rb_4;
      e.mem[_nd_2 + 23] = _tm_0;
      e.mem[_nd_2 + 24] = _s_0;
      e.mem[_nd_2 + 25] = _s_1;
      e.mem[_nd_2 + 26] = _s_2;
      e.mem[_nd_2 + 27] = _s_3;
      r0 = term_clo(FID_pass_io_c1, _nd_2);
      WL_RETN(1);
    }
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pass_io_c0)
    Term _s_4 = r0;
    Term _s_5 = r1;
    Term _s_6 = r2;
    u32 _s_7 = r3;
    Term _x_0 = r4;
    WL_OPEN
    u64 _nd_1 = heap_alloc(e, 2);
    e.mem[_nd_1 + 0] = _s_4;
    e.mem[_nd_1 + 1] = _s_5;
    e.mem[_nd_1 + 2] = _s_6;
    e.mem[_nd_1 + 3] = _s_7;
    if (!DEVICE && !seq && fid_nofk(FID_IO_pure)) {
      u64 _t_0 = task_node(e, FID_IO_pure, WL_CONT, WL_IDX, 0);
      e.mem[_t_0 + 0] = term_ctr(CID_pf_core_BS, _nd_1);
      e.mem[_t_0 + 1] = _x_0;
      return term_tsk(FID_IO_pure, _t_0);
    }
    r0 = term_ctr(CID_pf_core_BS, _nd_1);
    r1 = _x_0;
    WL_JMP(FID_IO_pure);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pass_io_c1)
    Term _q_1 = r0;
    u32 _c_13 = r1;
    u32 _c_14 = r2;
    u32 _c_15 = r3;
    u32 _c_16 = r4;
    u32 _c_17 = r5;
    u32 _c_18 = r6;
    u32 _c_19 = r7;
    u32 _c_20 = r8;
    u32 _c_21 = r9;
    u32 _c_22 = r10;
    u32 _c_23 = r11;
    u32 _c_24 = r12;
    u32 _c_25 = r13;
    u32 _ly_4 = r14;
    u32 _ly_5 = r15;
    u32 _ly_6 = r16;
    u32 _ly_7 = r17;
    u32 _rb_5 = r18;
    u32 _rb_6 = r19;
    u32 _rb_7 = r20;
    u32 _rb_8 = r21;
    u32 _rb_9 = r22;
    u32 _tm_1 = r23;
    Term _s_8 = r24;
    Term _s_9 = r25;
    Term _s_10 = r26;
    u32 _s_11 = r27;
    Term _x_1 = r28;
    WL_OPEN
    u64 _nd_3 = heap_alloc(e, 5);
    e.mem[_nd_3 + 0] = _q_1;
    e.mem[_nd_3 + 1] = _c_13;
    e.mem[_nd_3 + 2] = _c_14;
    e.mem[_nd_3 + 3] = _c_15;
    e.mem[_nd_3 + 4] = _c_16;
    e.mem[_nd_3 + 5] = _c_17;
    e.mem[_nd_3 + 6] = _c_18;
    e.mem[_nd_3 + 7] = _c_19;
    e.mem[_nd_3 + 8] = _c_20;
    e.mem[_nd_3 + 9] = _c_21;
    e.mem[_nd_3 + 10] = _c_22;
    e.mem[_nd_3 + 11] = _c_23;
    e.mem[_nd_3 + 12] = _c_24;
    e.mem[_nd_3 + 13] = _c_25;
    e.mem[_nd_3 + 14] = _ly_4;
    e.mem[_nd_3 + 15] = _ly_5;
    e.mem[_nd_3 + 16] = _ly_6;
    e.mem[_nd_3 + 17] = _ly_7;
    e.mem[_nd_3 + 18] = _rb_5;
    e.mem[_nd_3 + 19] = _rb_6;
    e.mem[_nd_3 + 20] = _rb_7;
    e.mem[_nd_3 + 21] = _rb_8;
    e.mem[_nd_3 + 22] = _rb_9;
    e.mem[_nd_3 + 23] = _tm_1;
    e.mem[_nd_3 + 24] = _s_8;
    e.mem[_nd_3 + 25] = _s_9;
    e.mem[_nd_3 + 26] = _s_10;
    e.mem[_nd_3 + 27] = _s_11;
    if (!DEVICE && !seq && fid_nofk(FID_IO_bind)) {
      u64 _t_25 = task_node(e, FID_IO_bind, WL_CONT, WL_IDX, 0);
      e.mem[_t_25 + 0] = term_clo(FID_IO_now, 0);
      e.mem[_t_25 + 1] = term_clo(FID_pass_io_c2, _nd_3);
      e.mem[_t_25 + 2] = _x_1;
      return term_tsk(FID_IO_bind, _t_25);
    }
    r0 = term_clo(FID_IO_now, 0);
    r1 = term_clo(FID_pass_io_c2, _nd_3);
    r2 = _x_1;
    WL_JMP(FID_IO_bind);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pass_io_c2)
    Term _q_2 = r0;
    u32 _c_26 = r1;
    u32 _c_27 = r2;
    u32 _c_28 = r3;
    u32 _c_29 = r4;
    u32 _c_30 = r5;
    u32 _c_31 = r6;
    u32 _c_32 = r7;
    u32 _c_33 = r8;
    u32 _c_34 = r9;
    u32 _c_35 = r10;
    u32 _c_36 = r11;
    u32 _c_37 = r12;
    u32 _c_38 = r13;
    u32 _ly_8 = r14;
    u32 _ly_9 = r15;
    u32 _ly_10 = r16;
    u32 _ly_11 = r17;
    u32 _rb_10 = r18;
    u32 _rb_11 = r19;
    u32 _rb_12 = r20;
    u32 _rb_13 = r21;
    u32 _rb_14 = r22;
    u32 _tm_2 = r23;
    Term _s_12 = r24;
    Term _s_13 = r25;
    Term _s_14 = r26;
    u32 _s_15 = r27;
    Term _x_2 = r28;
    WL_OPEN
    Term _o_0[13];
    if (spin_pf_core_cfg_pass(e, _o_0, _c_26, _c_27, _c_28, _c_29, _c_30, _c_31, _c_32, _c_33, _c_34, _c_35, _c_36, _c_37, _c_38, _s_15) == 0) {
      return 0;
    }
    Term _o_1[1];
    if (spin_pf_core_shl(e, _o_1, 1ull, _ly_9) == 0) {
      return 0;
    }
    Term _o_2[1];
    if (spin_pf_core_shl(e, _o_2, 1ull, U32_BIN(_ly_8, +, _ly_9)) == 0) {
      return 0;
    }
    if (seq) {
      WL_ROOM(29);
      STK(0) = _q_2;
      STK(1) = _c_26;
      STK(2) = _c_27;
      STK(3) = _c_28;
      STK(4) = _c_29;
      STK(5) = _c_30;
      STK(6) = _c_31;
      STK(7) = _c_32;
      STK(8) = _c_33;
      STK(9) = _c_34;
      STK(10) = _c_35;
      STK(11) = _c_36;
      STK(12) = _c_37;
      STK(13) = _c_38;
      STK(14) = _ly_8;
      STK(15) = _ly_9;
      STK(16) = _ly_10;
      STK(17) = _ly_11;
      STK(18) = _rb_10;
      STK(19) = _rb_11;
      STK(20) = _rb_12;
      STK(21) = _rb_13;
      STK(22) = _rb_14;
      STK(23) = _tm_2;
      STK(24) = _s_13;
      STK(25) = _s_14;
      STK(26) = _s_15;
      STK(27) = _x_2;
      STK(28) = FID_pass_io_k4;
      WL_PUSHN(29);
    } else {
      u64 _t_1 = task_node(e, FID_pass_io_k4, WL_CONT, WL_IDX, 1);
      e.mem[_t_1 + 0] = _q_2;
      e.mem[_t_1 + 1] = _c_26;
      e.mem[_t_1 + 2] = _c_27;
      e.mem[_t_1 + 3] = _c_28;
      e.mem[_t_1 + 4] = _c_29;
      e.mem[_t_1 + 5] = _c_30;
      e.mem[_t_1 + 6] = _c_31;
      e.mem[_t_1 + 7] = _c_32;
      e.mem[_t_1 + 8] = _c_33;
      e.mem[_t_1 + 9] = _c_34;
      e.mem[_t_1 + 10] = _c_35;
      e.mem[_t_1 + 11] = _c_36;
      e.mem[_t_1 + 12] = _c_37;
      e.mem[_t_1 + 13] = _c_38;
      e.mem[_t_1 + 14] = _ly_8;
      e.mem[_t_1 + 15] = _ly_9;
      e.mem[_t_1 + 16] = _ly_10;
      e.mem[_t_1 + 17] = _ly_11;
      e.mem[_t_1 + 18] = _rb_10;
      e.mem[_t_1 + 19] = _rb_11;
      e.mem[_t_1 + 20] = _rb_12;
      e.mem[_t_1 + 21] = _rb_13;
      e.mem[_t_1 + 22] = _rb_14;
      e.mem[_t_1 + 23] = _tm_2;
      e.mem[_t_1 + 24] = _s_13;
      e.mem[_t_1 + 25] = _s_14;
      e.mem[_t_1 + 26] = _s_15;
      e.mem[_t_1 + 27] = _x_2;
      WL_CONT = term_tsk(FID_pass_io_k4, _t_1);
      WL_IDX = 28;
    }
    if (!DEVICE && !seq && fid_nofk(FID_pf_core_par_pass)) {
      u64 _t_2 = task_node(e, FID_pf_core_par_pass, WL_CONT, WL_IDX, 0);
      e.mem[_t_2 + 0] = _s_12;
      e.mem[_t_2 + 1] = 1ull;
      e.mem[_t_2 + 2] = (u32)_o_0[0];
      e.mem[_t_2 + 3] = (u32)_o_0[1];
      e.mem[_t_2 + 4] = (u32)_o_0[2];
      e.mem[_t_2 + 5] = (u32)_o_0[3];
      e.mem[_t_2 + 6] = (u32)_o_0[4];
      e.mem[_t_2 + 7] = (u32)_o_0[5];
      e.mem[_t_2 + 8] = (u32)_o_0[6];
      e.mem[_t_2 + 9] = (u32)_o_0[7];
      e.mem[_t_2 + 10] = (u32)_o_0[8];
      e.mem[_t_2 + 11] = (u32)_o_0[9];
      e.mem[_t_2 + 12] = (u32)_o_0[10];
      e.mem[_t_2 + 13] = (u32)_o_0[11];
      e.mem[_t_2 + 14] = (u32)_o_0[12];
      e.mem[_t_2 + 15] = (u32)_o_1[0];
      e.mem[_t_2 + 16] = (u32)_o_2[0];
      return term_tsk(FID_pf_core_par_pass, _t_2);
    }
    r0 = _s_12;
    r1 = 1ull;
    r2 = (u32)_o_0[0];
    r3 = (u32)_o_0[1];
    r4 = (u32)_o_0[2];
    r5 = (u32)_o_0[3];
    r6 = (u32)_o_0[4];
    r7 = (u32)_o_0[5];
    r8 = (u32)_o_0[6];
    r9 = (u32)_o_0[7];
    r10 = (u32)_o_0[8];
    r11 = (u32)_o_0[9];
    r12 = (u32)_o_0[10];
    r13 = (u32)_o_0[11];
    r14 = (u32)_o_0[12];
    r15 = (u32)_o_1[0];
    r16 = (u32)_o_2[0];
    WL_JMP(FID_pf_core_par_pass);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pass_io_k4)
    WL_POPN(28);
    Term _q_3 = STK(0);
    u32 _c_39 = STK(1);
    u32 _c_40 = STK(2);
    u32 _c_41 = STK(3);
    u32 _c_42 = STK(4);
    u32 _c_43 = STK(5);
    u32 _c_44 = STK(6);
    u32 _c_45 = STK(7);
    u32 _c_46 = STK(8);
    u32 _c_47 = STK(9);
    u32 _c_48 = STK(10);
    u32 _c_49 = STK(11);
    u32 _c_50 = STK(12);
    u32 _c_51 = STK(13);
    u32 _ly_12 = STK(14);
    u32 _ly_13 = STK(15);
    u32 _ly_14 = STK(16);
    u32 _ly_15 = STK(17);
    u32 _rb_15 = STK(18);
    u32 _rb_16 = STK(19);
    u32 _rb_17 = STK(20);
    u32 _rb_18 = STK(21);
    u32 _rb_19 = STK(22);
    u32 _tm_3 = STK(23);
    Term _s_16 = STK(24);
    Term _s_17 = STK(25);
    u32 _s_18 = STK(26);
    Term _x_3 = STK(27);
    Term _pr_0 = r0;
    Term _pr_1 = r1;
    WL_OPEN
    u64 _nd_4 = heap_alloc(e, 5);
    e.mem[_nd_4 + 0] = _q_3;
    e.mem[_nd_4 + 1] = _c_39;
    e.mem[_nd_4 + 2] = _c_40;
    e.mem[_nd_4 + 3] = _c_41;
    e.mem[_nd_4 + 4] = _c_42;
    e.mem[_nd_4 + 5] = _c_43;
    e.mem[_nd_4 + 6] = _c_44;
    e.mem[_nd_4 + 7] = _c_45;
    e.mem[_nd_4 + 8] = _c_46;
    e.mem[_nd_4 + 9] = _c_47;
    e.mem[_nd_4 + 10] = _c_48;
    e.mem[_nd_4 + 11] = _c_49;
    e.mem[_nd_4 + 12] = _c_50;
    e.mem[_nd_4 + 13] = _c_51;
    e.mem[_nd_4 + 14] = _ly_12;
    e.mem[_nd_4 + 15] = _ly_13;
    e.mem[_nd_4 + 16] = _ly_14;
    e.mem[_nd_4 + 17] = _ly_15;
    e.mem[_nd_4 + 18] = _rb_15;
    e.mem[_nd_4 + 19] = _rb_16;
    e.mem[_nd_4 + 20] = _rb_17;
    e.mem[_nd_4 + 21] = _rb_18;
    e.mem[_nd_4 + 22] = _rb_19;
    e.mem[_nd_4 + 23] = _tm_3;
    e.mem[_nd_4 + 24] = _s_16;
    e.mem[_nd_4 + 25] = _s_17;
    e.mem[_nd_4 + 26] = _s_18;
    e.mem[_nd_4 + 27] = _x_3;
    e.mem[_nd_4 + 28] = _pr_0;
    e.mem[_nd_4 + 29] = _pr_1;
    r0 = term_clo(FID_pass_io_c5, _nd_4);
    WL_RETN(1);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pass_io_c5)
    Term _q_4 = r0;
    u32 _c_52 = r1;
    u32 _c_53 = r2;
    u32 _c_54 = r3;
    u32 _c_55 = r4;
    u32 _c_56 = r5;
    u32 _c_57 = r6;
    u32 _c_58 = r7;
    u32 _c_59 = r8;
    u32 _c_60 = r9;
    u32 _c_61 = r10;
    u32 _c_62 = r11;
    u32 _c_63 = r12;
    u32 _c_64 = r13;
    u32 _ly_16 = r14;
    u32 _ly_17 = r15;
    u32 _ly_18 = r16;
    u32 _ly_19 = r17;
    u32 _rb_20 = r18;
    u32 _rb_21 = r19;
    u32 _rb_22 = r20;
    u32 _rb_23 = r21;
    u32 _rb_24 = r22;
    u32 _tm_4 = r23;
    Term _s_19 = r24;
    Term _s_20 = r25;
    u32 _s_21 = r26;
    Term _x_5 = r27;
    Term _pr_2 = r28;
    Term _pr_3 = r29;
    Term _x_4 = r30;
    WL_OPEN
    u64 _nd_5 = heap_alloc(e, 5);
    e.mem[_nd_5 + 0] = _q_4;
    e.mem[_nd_5 + 1] = _c_52;
    e.mem[_nd_5 + 2] = _c_53;
    e.mem[_nd_5 + 3] = _c_54;
    e.mem[_nd_5 + 4] = _c_55;
    e.mem[_nd_5 + 5] = _c_56;
    e.mem[_nd_5 + 6] = _c_57;
    e.mem[_nd_5 + 7] = _c_58;
    e.mem[_nd_5 + 8] = _c_59;
    e.mem[_nd_5 + 9] = _c_60;
    e.mem[_nd_5 + 10] = _c_61;
    e.mem[_nd_5 + 11] = _c_62;
    e.mem[_nd_5 + 12] = _c_63;
    e.mem[_nd_5 + 13] = _c_64;
    e.mem[_nd_5 + 14] = _ly_16;
    e.mem[_nd_5 + 15] = _ly_17;
    e.mem[_nd_5 + 16] = _ly_18;
    e.mem[_nd_5 + 17] = _ly_19;
    e.mem[_nd_5 + 18] = _rb_20;
    e.mem[_nd_5 + 19] = _rb_21;
    e.mem[_nd_5 + 20] = _rb_22;
    e.mem[_nd_5 + 21] = _rb_23;
    e.mem[_nd_5 + 22] = _rb_24;
    e.mem[_nd_5 + 23] = _tm_4;
    e.mem[_nd_5 + 24] = _s_19;
    e.mem[_nd_5 + 25] = _s_20;
    e.mem[_nd_5 + 26] = _s_21;
    e.mem[_nd_5 + 27] = _x_5;
    e.mem[_nd_5 + 28] = _pr_2;
    e.mem[_nd_5 + 29] = _pr_3;
    if (!DEVICE && !seq && fid_nofk(FID_IO_bind)) {
      u64 _t_24 = task_node(e, FID_IO_bind, WL_CONT, WL_IDX, 0);
      e.mem[_t_24 + 0] = term_clo(FID_IO_now, 0);
      e.mem[_t_24 + 1] = term_clo(FID_pass_io_c6, _nd_5);
      e.mem[_t_24 + 2] = _x_4;
      return term_tsk(FID_IO_bind, _t_24);
    }
    r0 = term_clo(FID_IO_now, 0);
    r1 = term_clo(FID_pass_io_c6, _nd_5);
    r2 = _x_4;
    WL_JMP(FID_IO_bind);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pass_io_c6)
    Term _q_5 = r0;
    u32 _c_65 = r1;
    u32 _c_66 = r2;
    u32 _c_67 = r3;
    u32 _c_68 = r4;
    u32 _c_69 = r5;
    u32 _c_70 = r6;
    u32 _c_71 = r7;
    u32 _c_72 = r8;
    u32 _c_73 = r9;
    u32 _c_74 = r10;
    u32 _c_75 = r11;
    u32 _c_76 = r12;
    u32 _c_77 = r13;
    u32 _ly_20 = r14;
    u32 _ly_21 = r15;
    u32 _ly_22 = r16;
    u32 _ly_23 = r17;
    u32 _rb_25 = r18;
    u32 _rb_26 = r19;
    u32 _rb_27 = r20;
    u32 _rb_28 = r21;
    u32 _rb_29 = r22;
    u32 _tm_5 = r23;
    Term _s_22 = r24;
    Term _s_23 = r25;
    u32 _s_24 = r26;
    Term _x_7 = r27;
    Term _pr_4 = r28;
    Term _pr_5 = r29;
    Term _x_6 = r30;
    WL_OPEN
    if (seq) {
      WL_ROOM(28);
      STK(0) = _q_5;
      STK(1) = _c_65;
      STK(2) = _c_66;
      STK(3) = _c_67;
      STK(4) = _c_68;
      STK(5) = _c_69;
      STK(6) = _c_70;
      STK(7) = _c_71;
      STK(8) = _c_72;
      STK(9) = _c_73;
      STK(10) = _c_74;
      STK(11) = _c_75;
      STK(12) = _c_76;
      STK(13) = _c_77;
      STK(14) = _ly_20;
      STK(15) = _ly_21;
      STK(16) = _ly_22;
      STK(17) = _ly_23;
      STK(18) = _rb_25;
      STK(19) = _rb_26;
      STK(20) = _rb_27;
      STK(21) = _rb_28;
      STK(22) = _rb_29;
      STK(23) = _tm_5;
      STK(24) = _s_24;
      STK(25) = _x_7;
      STK(26) = _x_6;
      STK(27) = FID_pass_io_k8;
      WL_PUSHN(28);
    } else {
      u64 _t_3 = task_node(e, FID_pass_io_k8, WL_CONT, WL_IDX, 1);
      e.mem[_t_3 + 0] = _q_5;
      e.mem[_t_3 + 1] = _c_65;
      e.mem[_t_3 + 2] = _c_66;
      e.mem[_t_3 + 3] = _c_67;
      e.mem[_t_3 + 4] = _c_68;
      e.mem[_t_3 + 5] = _c_69;
      e.mem[_t_3 + 6] = _c_70;
      e.mem[_t_3 + 7] = _c_71;
      e.mem[_t_3 + 8] = _c_72;
      e.mem[_t_3 + 9] = _c_73;
      e.mem[_t_3 + 10] = _c_74;
      e.mem[_t_3 + 11] = _c_75;
      e.mem[_t_3 + 12] = _c_76;
      e.mem[_t_3 + 13] = _c_77;
      e.mem[_t_3 + 14] = _ly_20;
      e.mem[_t_3 + 15] = _ly_21;
      e.mem[_t_3 + 16] = _ly_22;
      e.mem[_t_3 + 17] = _ly_23;
      e.mem[_t_3 + 18] = _rb_25;
      e.mem[_t_3 + 19] = _rb_26;
      e.mem[_t_3 + 20] = _rb_27;
      e.mem[_t_3 + 21] = _rb_28;
      e.mem[_t_3 + 22] = _rb_29;
      e.mem[_t_3 + 23] = _tm_5;
      e.mem[_t_3 + 24] = _s_24;
      e.mem[_t_3 + 25] = _x_7;
      e.mem[_t_3 + 26] = _x_6;
      WL_CONT = term_tsk(FID_pass_io_k8, _t_3);
      WL_IDX = 27;
    }
    if (!DEVICE && !seq && fid_nofk(FID_pf_core_bs_passed)) {
      u64 _t_4 = task_node(e, FID_pf_core_bs_passed, WL_CONT, WL_IDX, 0);
      e.mem[_t_4 + 0] = _s_22;
      e.mem[_t_4 + 1] = _s_23;
      e.mem[_t_4 + 2] = _s_24;
      e.mem[_t_4 + 3] = _ly_20;
      e.mem[_t_4 + 4] = _ly_21;
      e.mem[_t_4 + 5] = _ly_22;
      e.mem[_t_4 + 6] = _ly_23;
      e.mem[_t_4 + 7] = _rb_25;
      e.mem[_t_4 + 8] = _rb_26;
      e.mem[_t_4 + 9] = _rb_27;
      e.mem[_t_4 + 10] = _rb_28;
      e.mem[_t_4 + 11] = _rb_29;
      e.mem[_t_4 + 12] = _pr_4;
      e.mem[_t_4 + 13] = _pr_5;
      return term_tsk(FID_pf_core_bs_passed, _t_4);
    }
    r0 = _s_22;
    r1 = _s_23;
    r2 = _s_24;
    r3 = _ly_20;
    r4 = _ly_21;
    r5 = _ly_22;
    r6 = _ly_23;
    r7 = _rb_25;
    r8 = _rb_26;
    r9 = _rb_27;
    r10 = _rb_28;
    r11 = _rb_29;
    r12 = _pr_4;
    r13 = _pr_5;
    WL_JMP(FID_pf_core_bs_passed);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pass_io_k8)
    WL_POPN(27);
    Term _q_6 = STK(0);
    u32 _c_78 = STK(1);
    u32 _c_79 = STK(2);
    u32 _c_80 = STK(3);
    u32 _c_81 = STK(4);
    u32 _c_82 = STK(5);
    u32 _c_83 = STK(6);
    u32 _c_84 = STK(7);
    u32 _c_85 = STK(8);
    u32 _c_86 = STK(9);
    u32 _c_87 = STK(10);
    u32 _c_88 = STK(11);
    u32 _c_89 = STK(12);
    u32 _c_90 = STK(13);
    u32 _ly_24 = STK(14);
    u32 _ly_25 = STK(15);
    u32 _ly_26 = STK(16);
    u32 _ly_27 = STK(17);
    u32 _rb_30 = STK(18);
    u32 _rb_31 = STK(19);
    u32 _rb_32 = STK(20);
    u32 _rb_33 = STK(21);
    u32 _rb_34 = STK(22);
    u32 _tm_6 = STK(23);
    u32 _s_25 = STK(24);
    Term _x_8 = STK(25);
    Term _x_9 = STK(26);
    Term _s2_0 = r0;
    Term _s2_1 = r1;
    Term _s2_2 = r2;
    u32 _s2_3 = r3;
    WL_OPEN
    u64 _nd_6 = heap_alloc(e, 5);
    e.mem[_nd_6 + 0] = _q_6;
    e.mem[_nd_6 + 1] = _c_78;
    e.mem[_nd_6 + 2] = _c_79;
    e.mem[_nd_6 + 3] = _c_80;
    e.mem[_nd_6 + 4] = _c_81;
    e.mem[_nd_6 + 5] = _c_82;
    e.mem[_nd_6 + 6] = _c_83;
    e.mem[_nd_6 + 7] = _c_84;
    e.mem[_nd_6 + 8] = _c_85;
    e.mem[_nd_6 + 9] = _c_86;
    e.mem[_nd_6 + 10] = _c_87;
    e.mem[_nd_6 + 11] = _c_88;
    e.mem[_nd_6 + 12] = _c_89;
    e.mem[_nd_6 + 13] = _c_90;
    e.mem[_nd_6 + 14] = _ly_24;
    e.mem[_nd_6 + 15] = _ly_25;
    e.mem[_nd_6 + 16] = _ly_26;
    e.mem[_nd_6 + 17] = _ly_27;
    e.mem[_nd_6 + 18] = _rb_30;
    e.mem[_nd_6 + 19] = _rb_31;
    e.mem[_nd_6 + 20] = _rb_32;
    e.mem[_nd_6 + 21] = _rb_33;
    e.mem[_nd_6 + 22] = _rb_34;
    e.mem[_nd_6 + 23] = _tm_6;
    e.mem[_nd_6 + 24] = _s_25;
    e.mem[_nd_6 + 25] = _x_8;
    e.mem[_nd_6 + 26] = _x_9;
    e.mem[_nd_6 + 27] = _s2_0;
    e.mem[_nd_6 + 28] = _s2_1;
    e.mem[_nd_6 + 29] = _s2_2;
    e.mem[_nd_6 + 30] = _s2_3;
    r0 = term_clo(FID_pass_io_c9, _nd_6);
    WL_RETN(1);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pass_io_c9)
    Term _q_7 = r0;
    u32 _c_91 = r1;
    u32 _c_92 = r2;
    u32 _c_93 = r3;
    u32 _c_94 = r4;
    u32 _c_95 = r5;
    u32 _c_96 = r6;
    u32 _c_97 = r7;
    u32 _c_98 = r8;
    u32 _c_99 = r9;
    u32 _c_100 = r10;
    u32 _c_101 = r11;
    u32 _c_102 = r12;
    u32 _c_103 = r13;
    u32 _ly_28 = r14;
    u32 _ly_29 = r15;
    u32 _ly_30 = r16;
    u32 _ly_31 = r17;
    u32 _rb_35 = r18;
    u32 _rb_36 = r19;
    u32 _rb_37 = r20;
    u32 _rb_38 = r21;
    u32 _rb_39 = r22;
    u32 _tm_7 = r23;
    u32 _s_26 = r24;
    Term _x_11 = r25;
    Term _x_12 = r26;
    Term _s2_4 = r27;
    Term _s2_5 = r28;
    Term _s2_6 = r29;
    u32 _s2_7 = r30;
    Term _x_10 = r31;
    WL_OPEN
    u64 _nd_7 = heap_alloc(e, 5);
    e.mem[_nd_7 + 0] = _q_7;
    e.mem[_nd_7 + 1] = _c_91;
    e.mem[_nd_7 + 2] = _c_92;
    e.mem[_nd_7 + 3] = _c_93;
    e.mem[_nd_7 + 4] = _c_94;
    e.mem[_nd_7 + 5] = _c_95;
    e.mem[_nd_7 + 6] = _c_96;
    e.mem[_nd_7 + 7] = _c_97;
    e.mem[_nd_7 + 8] = _c_98;
    e.mem[_nd_7 + 9] = _c_99;
    e.mem[_nd_7 + 10] = _c_100;
    e.mem[_nd_7 + 11] = _c_101;
    e.mem[_nd_7 + 12] = _c_102;
    e.mem[_nd_7 + 13] = _c_103;
    e.mem[_nd_7 + 14] = _ly_28;
    e.mem[_nd_7 + 15] = _ly_29;
    e.mem[_nd_7 + 16] = _ly_30;
    e.mem[_nd_7 + 17] = _ly_31;
    e.mem[_nd_7 + 18] = _rb_35;
    e.mem[_nd_7 + 19] = _rb_36;
    e.mem[_nd_7 + 20] = _rb_37;
    e.mem[_nd_7 + 21] = _rb_38;
    e.mem[_nd_7 + 22] = _rb_39;
    e.mem[_nd_7 + 23] = _tm_7;
    e.mem[_nd_7 + 24] = _s_26;
    e.mem[_nd_7 + 25] = _x_11;
    e.mem[_nd_7 + 26] = _x_12;
    e.mem[_nd_7 + 27] = _s2_4;
    e.mem[_nd_7 + 28] = _s2_5;
    e.mem[_nd_7 + 29] = _s2_6;
    e.mem[_nd_7 + 30] = _s2_7;
    if (!DEVICE && !seq && fid_nofk(FID_IO_bind)) {
      u64 _t_23 = task_node(e, FID_IO_bind, WL_CONT, WL_IDX, 0);
      e.mem[_t_23 + 0] = term_clo(FID_IO_now, 0);
      e.mem[_t_23 + 1] = term_clo(FID_pass_io_c10, _nd_7);
      e.mem[_t_23 + 2] = _x_10;
      return term_tsk(FID_IO_bind, _t_23);
    }
    r0 = term_clo(FID_IO_now, 0);
    r1 = term_clo(FID_pass_io_c10, _nd_7);
    r2 = _x_10;
    WL_JMP(FID_IO_bind);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pass_io_c10)
    Term _q_8 = r0;
    u32 _c_104 = r1;
    u32 _c_105 = r2;
    u32 _c_106 = r3;
    u32 _c_107 = r4;
    u32 _c_108 = r5;
    u32 _c_109 = r6;
    u32 _c_110 = r7;
    u32 _c_111 = r8;
    u32 _c_112 = r9;
    u32 _c_113 = r10;
    u32 _c_114 = r11;
    u32 _c_115 = r12;
    u32 _c_116 = r13;
    u32 _ly_32 = r14;
    u32 _ly_33 = r15;
    u32 _ly_34 = r16;
    u32 _ly_35 = r17;
    u32 _rb_40 = r18;
    u32 _rb_41 = r19;
    u32 _rb_42 = r20;
    u32 _rb_43 = r21;
    u32 _rb_44 = r22;
    u32 _tm_8 = r23;
    u32 _s_27 = r24;
    Term _x_14 = r25;
    Term _x_15 = r26;
    Term _s2_8 = r27;
    Term _s2_9 = r28;
    Term _s2_10 = r29;
    u32 _s2_11 = r30;
    Term _x_13 = r31;
    WL_OPEN
    if (seq) {
      WL_ROOM(32);
      STK(0) = _q_8;
      STK(1) = _c_104;
      STK(2) = _c_105;
      STK(3) = _c_106;
      STK(4) = _c_107;
      STK(5) = _c_108;
      STK(6) = _c_109;
      STK(7) = _c_110;
      STK(8) = _c_111;
      STK(9) = _c_112;
      STK(10) = _c_113;
      STK(11) = _c_114;
      STK(12) = _c_115;
      STK(13) = _c_116;
      STK(14) = _ly_32;
      STK(15) = _ly_33;
      STK(16) = _ly_34;
      STK(17) = _ly_35;
      STK(18) = _rb_40;
      STK(19) = _rb_41;
      STK(20) = _rb_42;
      STK(21) = _rb_43;
      STK(22) = _rb_44;
      STK(23) = _tm_8;
      STK(24) = _x_14;
      STK(25) = _x_15;
      STK(26) = _s2_8;
      STK(27) = _s2_9;
      STK(28) = _s2_10;
      STK(29) = _s2_11;
      STK(30) = _x_13;
      STK(31) = FID_pass_io_k12;
      WL_PUSHN(32);
    } else {
      u64 _t_5 = task_node(e, FID_pass_io_k12, WL_CONT, WL_IDX, 1);
      e.mem[_t_5 + 0] = _q_8;
      e.mem[_t_5 + 1] = _c_104;
      e.mem[_t_5 + 2] = _c_105;
      e.mem[_t_5 + 3] = _c_106;
      e.mem[_t_5 + 4] = _c_107;
      e.mem[_t_5 + 5] = _c_108;
      e.mem[_t_5 + 6] = _c_109;
      e.mem[_t_5 + 7] = _c_110;
      e.mem[_t_5 + 8] = _c_111;
      e.mem[_t_5 + 9] = _c_112;
      e.mem[_t_5 + 10] = _c_113;
      e.mem[_t_5 + 11] = _c_114;
      e.mem[_t_5 + 12] = _c_115;
      e.mem[_t_5 + 13] = _c_116;
      e.mem[_t_5 + 14] = _ly_32;
      e.mem[_t_5 + 15] = _ly_33;
      e.mem[_t_5 + 16] = _ly_34;
      e.mem[_t_5 + 17] = _ly_35;
      e.mem[_t_5 + 18] = _rb_40;
      e.mem[_t_5 + 19] = _rb_41;
      e.mem[_t_5 + 20] = _rb_42;
      e.mem[_t_5 + 21] = _rb_43;
      e.mem[_t_5 + 22] = _rb_44;
      e.mem[_t_5 + 23] = _tm_8;
      e.mem[_t_5 + 24] = _x_14;
      e.mem[_t_5 + 25] = _x_15;
      e.mem[_t_5 + 26] = _s2_8;
      e.mem[_t_5 + 27] = _s2_9;
      e.mem[_t_5 + 28] = _s2_10;
      e.mem[_t_5 + 29] = _s2_11;
      e.mem[_t_5 + 30] = _x_13;
      WL_CONT = term_tsk(FID_pass_io_k12, _t_5);
      WL_IDX = 31;
    }
    if (!DEVICE && !seq && fid_nofk(FID_U32_show)) {
      u64 _t_6 = task_node(e, FID_U32_show, WL_CONT, WL_IDX, 0);
      e.mem[_t_6 + 0] = _s_27;
      return term_tsk(FID_U32_show, _t_6);
    }
    r0 = _s_27;
    WL_JMP(FID_U32_show);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pass_io_k12)
    WL_POPN(31);
    Term _q_9 = STK(0);
    u32 _c_117 = STK(1);
    u32 _c_118 = STK(2);
    u32 _c_119 = STK(3);
    u32 _c_120 = STK(4);
    u32 _c_121 = STK(5);
    u32 _c_122 = STK(6);
    u32 _c_123 = STK(7);
    u32 _c_124 = STK(8);
    u32 _c_125 = STK(9);
    u32 _c_126 = STK(10);
    u32 _c_127 = STK(11);
    u32 _c_128 = STK(12);
    u32 _c_129 = STK(13);
    u32 _ly_36 = STK(14);
    u32 _ly_37 = STK(15);
    u32 _ly_38 = STK(16);
    u32 _ly_39 = STK(17);
    u32 _rb_45 = STK(18);
    u32 _rb_46 = STK(19);
    u32 _rb_47 = STK(20);
    u32 _rb_48 = STK(21);
    u32 _rb_49 = STK(22);
    u32 _tm_9 = STK(23);
    Term _x_16 = STK(24);
    Term _x_17 = STK(25);
    Term _s2_12 = STK(26);
    Term _s2_13 = STK(27);
    Term _s2_14 = STK(28);
    u32 _s2_15 = STK(29);
    Term _x_18 = STK(30);
    Term _h_0 = r0;
    WL_OPEN
    if (seq) {
      WL_ROOM(32);
      STK(0) = _q_9;
      STK(1) = _c_117;
      STK(2) = _c_118;
      STK(3) = _c_119;
      STK(4) = _c_120;
      STK(5) = _c_121;
      STK(6) = _c_122;
      STK(7) = _c_123;
      STK(8) = _c_124;
      STK(9) = _c_125;
      STK(10) = _c_126;
      STK(11) = _c_127;
      STK(12) = _c_128;
      STK(13) = _c_129;
      STK(14) = _ly_36;
      STK(15) = _ly_37;
      STK(16) = _ly_38;
      STK(17) = _ly_39;
      STK(18) = _rb_45;
      STK(19) = _rb_46;
      STK(20) = _rb_47;
      STK(21) = _rb_48;
      STK(22) = _rb_49;
      STK(23) = _tm_9;
      STK(24) = _x_17;
      STK(25) = _s2_12;
      STK(26) = _s2_13;
      STK(27) = _s2_14;
      STK(28) = _s2_15;
      STK(29) = _x_18;
      STK(30) = _h_0;
      STK(31) = FID_pass_io_k14;
      WL_PUSHN(32);
    } else {
      u64 _t_7 = task_node(e, FID_pass_io_k14, WL_CONT, WL_IDX, 1);
      e.mem[_t_7 + 0] = _q_9;
      e.mem[_t_7 + 1] = _c_117;
      e.mem[_t_7 + 2] = _c_118;
      e.mem[_t_7 + 3] = _c_119;
      e.mem[_t_7 + 4] = _c_120;
      e.mem[_t_7 + 5] = _c_121;
      e.mem[_t_7 + 6] = _c_122;
      e.mem[_t_7 + 7] = _c_123;
      e.mem[_t_7 + 8] = _c_124;
      e.mem[_t_7 + 9] = _c_125;
      e.mem[_t_7 + 10] = _c_126;
      e.mem[_t_7 + 11] = _c_127;
      e.mem[_t_7 + 12] = _c_128;
      e.mem[_t_7 + 13] = _c_129;
      e.mem[_t_7 + 14] = _ly_36;
      e.mem[_t_7 + 15] = _ly_37;
      e.mem[_t_7 + 16] = _ly_38;
      e.mem[_t_7 + 17] = _ly_39;
      e.mem[_t_7 + 18] = _rb_45;
      e.mem[_t_7 + 19] = _rb_46;
      e.mem[_t_7 + 20] = _rb_47;
      e.mem[_t_7 + 21] = _rb_48;
      e.mem[_t_7 + 22] = _rb_49;
      e.mem[_t_7 + 23] = _tm_9;
      e.mem[_t_7 + 24] = _x_17;
      e.mem[_t_7 + 25] = _s2_12;
      e.mem[_t_7 + 26] = _s2_13;
      e.mem[_t_7 + 27] = _s2_14;
      e.mem[_t_7 + 28] = _s2_15;
      e.mem[_t_7 + 29] = _x_18;
      e.mem[_t_7 + 30] = _h_0;
      WL_CONT = term_tsk(FID_pass_io_k14, _t_7);
      WL_IDX = 31;
    }
    if (!DEVICE && !seq && fid_nofk(FID_ms_since)) {
      u64 _t_8 = task_node(e, FID_ms_since, WL_CONT, WL_IDX, 0);
      e.mem[_t_8 + 0] = _x_16;
      e.mem[_t_8 + 1] = _x_17;
      return term_tsk(FID_ms_since, _t_8);
    }
    r0 = _x_16;
    r1 = _x_17;
    WL_JMP(FID_ms_since);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pass_io_k14)
    WL_POPN(31);
    Term _q_10 = STK(0);
    u32 _c_130 = STK(1);
    u32 _c_131 = STK(2);
    u32 _c_132 = STK(3);
    u32 _c_133 = STK(4);
    u32 _c_134 = STK(5);
    u32 _c_135 = STK(6);
    u32 _c_136 = STK(7);
    u32 _c_137 = STK(8);
    u32 _c_138 = STK(9);
    u32 _c_139 = STK(10);
    u32 _c_140 = STK(11);
    u32 _c_141 = STK(12);
    u32 _c_142 = STK(13);
    u32 _ly_40 = STK(14);
    u32 _ly_41 = STK(15);
    u32 _ly_42 = STK(16);
    u32 _ly_43 = STK(17);
    u32 _rb_50 = STK(18);
    u32 _rb_51 = STK(19);
    u32 _rb_52 = STK(20);
    u32 _rb_53 = STK(21);
    u32 _rb_54 = STK(22);
    u32 _tm_10 = STK(23);
    Term _x_19 = STK(24);
    Term _s2_16 = STK(25);
    Term _s2_17 = STK(26);
    Term _s2_18 = STK(27);
    u32 _s2_19 = STK(28);
    Term _x_20 = STK(29);
    Term _h_2 = STK(30);
    Term _h_1 = r0;
    WL_OPEN
    if (seq) {
      WL_ROOM(31);
      STK(0) = _q_10;
      STK(1) = _c_130;
      STK(2) = _c_131;
      STK(3) = _c_132;
      STK(4) = _c_133;
      STK(5) = _c_134;
      STK(6) = _c_135;
      STK(7) = _c_136;
      STK(8) = _c_137;
      STK(9) = _c_138;
      STK(10) = _c_139;
      STK(11) = _c_140;
      STK(12) = _c_141;
      STK(13) = _c_142;
      STK(14) = _ly_40;
      STK(15) = _ly_41;
      STK(16) = _ly_42;
      STK(17) = _ly_43;
      STK(18) = _rb_50;
      STK(19) = _rb_51;
      STK(20) = _rb_52;
      STK(21) = _rb_53;
      STK(22) = _rb_54;
      STK(23) = _tm_10;
      STK(24) = _s2_16;
      STK(25) = _s2_17;
      STK(26) = _s2_18;
      STK(27) = _s2_19;
      STK(28) = _h_2;
      STK(29) = _h_1;
      STK(30) = FID_pass_io_k16;
      WL_PUSHN(31);
    } else {
      u64 _t_9 = task_node(e, FID_pass_io_k16, WL_CONT, WL_IDX, 1);
      e.mem[_t_9 + 0] = _q_10;
      e.mem[_t_9 + 1] = _c_130;
      e.mem[_t_9 + 2] = _c_131;
      e.mem[_t_9 + 3] = _c_132;
      e.mem[_t_9 + 4] = _c_133;
      e.mem[_t_9 + 5] = _c_134;
      e.mem[_t_9 + 6] = _c_135;
      e.mem[_t_9 + 7] = _c_136;
      e.mem[_t_9 + 8] = _c_137;
      e.mem[_t_9 + 9] = _c_138;
      e.mem[_t_9 + 10] = _c_139;
      e.mem[_t_9 + 11] = _c_140;
      e.mem[_t_9 + 12] = _c_141;
      e.mem[_t_9 + 13] = _c_142;
      e.mem[_t_9 + 14] = _ly_40;
      e.mem[_t_9 + 15] = _ly_41;
      e.mem[_t_9 + 16] = _ly_42;
      e.mem[_t_9 + 17] = _ly_43;
      e.mem[_t_9 + 18] = _rb_50;
      e.mem[_t_9 + 19] = _rb_51;
      e.mem[_t_9 + 20] = _rb_52;
      e.mem[_t_9 + 21] = _rb_53;
      e.mem[_t_9 + 22] = _rb_54;
      e.mem[_t_9 + 23] = _tm_10;
      e.mem[_t_9 + 24] = _s2_16;
      e.mem[_t_9 + 25] = _s2_17;
      e.mem[_t_9 + 26] = _s2_18;
      e.mem[_t_9 + 27] = _s2_19;
      e.mem[_t_9 + 28] = _h_2;
      e.mem[_t_9 + 29] = _h_1;
      WL_CONT = term_tsk(FID_pass_io_k16, _t_9);
      WL_IDX = 30;
    }
    if (!DEVICE && !seq && fid_nofk(FID_ms_since)) {
      u64 _t_10 = task_node(e, FID_ms_since, WL_CONT, WL_IDX, 0);
      e.mem[_t_10 + 0] = _x_19;
      e.mem[_t_10 + 1] = _x_20;
      return term_tsk(FID_ms_since, _t_10);
    }
    r0 = _x_19;
    r1 = _x_20;
    WL_JMP(FID_ms_since);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pass_io_k16)
    WL_POPN(30);
    Term _q_11 = STK(0);
    u32 _c_143 = STK(1);
    u32 _c_144 = STK(2);
    u32 _c_145 = STK(3);
    u32 _c_146 = STK(4);
    u32 _c_147 = STK(5);
    u32 _c_148 = STK(6);
    u32 _c_149 = STK(7);
    u32 _c_150 = STK(8);
    u32 _c_151 = STK(9);
    u32 _c_152 = STK(10);
    u32 _c_153 = STK(11);
    u32 _c_154 = STK(12);
    u32 _c_155 = STK(13);
    u32 _ly_44 = STK(14);
    u32 _ly_45 = STK(15);
    u32 _ly_46 = STK(16);
    u32 _ly_47 = STK(17);
    u32 _rb_55 = STK(18);
    u32 _rb_56 = STK(19);
    u32 _rb_57 = STK(20);
    u32 _rb_58 = STK(21);
    u32 _rb_59 = STK(22);
    u32 _tm_11 = STK(23);
    Term _s2_20 = STK(24);
    Term _s2_21 = STK(25);
    Term _s2_22 = STK(26);
    u32 _s2_23 = STK(27);
    Term _h_4 = STK(28);
    Term _h_5 = STK(29);
    Term _h_3 = r0;
    WL_OPEN
    if (seq) {
      WL_ROOM(31);
      STK(0) = _q_11;
      STK(1) = _c_143;
      STK(2) = _c_144;
      STK(3) = _c_145;
      STK(4) = _c_146;
      STK(5) = _c_147;
      STK(6) = _c_148;
      STK(7) = _c_149;
      STK(8) = _c_150;
      STK(9) = _c_151;
      STK(10) = _c_152;
      STK(11) = _c_153;
      STK(12) = _c_154;
      STK(13) = _c_155;
      STK(14) = _ly_44;
      STK(15) = _ly_45;
      STK(16) = _ly_46;
      STK(17) = _ly_47;
      STK(18) = _rb_55;
      STK(19) = _rb_56;
      STK(20) = _rb_57;
      STK(21) = _rb_58;
      STK(22) = _rb_59;
      STK(23) = _tm_11;
      STK(24) = _s2_20;
      STK(25) = _s2_21;
      STK(26) = _s2_22;
      STK(27) = _s2_23;
      STK(28) = _h_4;
      STK(29) = _h_5;
      STK(30) = FID_pass_io_k18;
      WL_PUSHN(31);
    } else {
      u64 _t_11 = task_node(e, FID_pass_io_k18, WL_CONT, WL_IDX, 1);
      e.mem[_t_11 + 0] = _q_11;
      e.mem[_t_11 + 1] = _c_143;
      e.mem[_t_11 + 2] = _c_144;
      e.mem[_t_11 + 3] = _c_145;
      e.mem[_t_11 + 4] = _c_146;
      e.mem[_t_11 + 5] = _c_147;
      e.mem[_t_11 + 6] = _c_148;
      e.mem[_t_11 + 7] = _c_149;
      e.mem[_t_11 + 8] = _c_150;
      e.mem[_t_11 + 9] = _c_151;
      e.mem[_t_11 + 10] = _c_152;
      e.mem[_t_11 + 11] = _c_153;
      e.mem[_t_11 + 12] = _c_154;
      e.mem[_t_11 + 13] = _c_155;
      e.mem[_t_11 + 14] = _ly_44;
      e.mem[_t_11 + 15] = _ly_45;
      e.mem[_t_11 + 16] = _ly_46;
      e.mem[_t_11 + 17] = _ly_47;
      e.mem[_t_11 + 18] = _rb_55;
      e.mem[_t_11 + 19] = _rb_56;
      e.mem[_t_11 + 20] = _rb_57;
      e.mem[_t_11 + 21] = _rb_58;
      e.mem[_t_11 + 22] = _rb_59;
      e.mem[_t_11 + 23] = _tm_11;
      e.mem[_t_11 + 24] = _s2_20;
      e.mem[_t_11 + 25] = _s2_21;
      e.mem[_t_11 + 26] = _s2_22;
      e.mem[_t_11 + 27] = _s2_23;
      e.mem[_t_11 + 28] = _h_4;
      e.mem[_t_11 + 29] = _h_5;
      WL_CONT = term_tsk(FID_pass_io_k18, _t_11);
      WL_IDX = 30;
    }
    if (!DEVICE && !seq && fid_nofk(FID_String_append)) {
      u64 _t_12 = task_node(e, FID_String_append, WL_CONT, WL_IDX, 0);
      e.mem[_t_12 + 0] = term_ctr(CID_SCon, STAT_OFF + 40);
      e.mem[_t_12 + 1] = _h_3;
      return term_tsk(FID_String_append, _t_12);
    }
    r0 = term_ctr(CID_SCon, STAT_OFF + 40);
    r1 = _h_3;
    WL_JMP(FID_String_append);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pass_io_k18)
    WL_POPN(30);
    Term _q_12 = STK(0);
    u32 _c_156 = STK(1);
    u32 _c_157 = STK(2);
    u32 _c_158 = STK(3);
    u32 _c_159 = STK(4);
    u32 _c_160 = STK(5);
    u32 _c_161 = STK(6);
    u32 _c_162 = STK(7);
    u32 _c_163 = STK(8);
    u32 _c_164 = STK(9);
    u32 _c_165 = STK(10);
    u32 _c_166 = STK(11);
    u32 _c_167 = STK(12);
    u32 _c_168 = STK(13);
    u32 _ly_48 = STK(14);
    u32 _ly_49 = STK(15);
    u32 _ly_50 = STK(16);
    u32 _ly_51 = STK(17);
    u32 _rb_60 = STK(18);
    u32 _rb_61 = STK(19);
    u32 _rb_62 = STK(20);
    u32 _rb_63 = STK(21);
    u32 _rb_64 = STK(22);
    u32 _tm_12 = STK(23);
    Term _s2_24 = STK(24);
    Term _s2_25 = STK(25);
    Term _s2_26 = STK(26);
    u32 _s2_27 = STK(27);
    Term _h_7 = STK(28);
    Term _h_8 = STK(29);
    Term _h_6 = r0;
    WL_OPEN
    if (seq) {
      WL_ROOM(30);
      STK(0) = _q_12;
      STK(1) = _c_156;
      STK(2) = _c_157;
      STK(3) = _c_158;
      STK(4) = _c_159;
      STK(5) = _c_160;
      STK(6) = _c_161;
      STK(7) = _c_162;
      STK(8) = _c_163;
      STK(9) = _c_164;
      STK(10) = _c_165;
      STK(11) = _c_166;
      STK(12) = _c_167;
      STK(13) = _c_168;
      STK(14) = _ly_48;
      STK(15) = _ly_49;
      STK(16) = _ly_50;
      STK(17) = _ly_51;
      STK(18) = _rb_60;
      STK(19) = _rb_61;
      STK(20) = _rb_62;
      STK(21) = _rb_63;
      STK(22) = _rb_64;
      STK(23) = _tm_12;
      STK(24) = _s2_24;
      STK(25) = _s2_25;
      STK(26) = _s2_26;
      STK(27) = _s2_27;
      STK(28) = _h_7;
      STK(29) = FID_pass_io_k20;
      WL_PUSHN(30);
    } else {
      u64 _t_13 = task_node(e, FID_pass_io_k20, WL_CONT, WL_IDX, 1);
      e.mem[_t_13 + 0] = _q_12;
      e.mem[_t_13 + 1] = _c_156;
      e.mem[_t_13 + 2] = _c_157;
      e.mem[_t_13 + 3] = _c_158;
      e.mem[_t_13 + 4] = _c_159;
      e.mem[_t_13 + 5] = _c_160;
      e.mem[_t_13 + 6] = _c_161;
      e.mem[_t_13 + 7] = _c_162;
      e.mem[_t_13 + 8] = _c_163;
      e.mem[_t_13 + 9] = _c_164;
      e.mem[_t_13 + 10] = _c_165;
      e.mem[_t_13 + 11] = _c_166;
      e.mem[_t_13 + 12] = _c_167;
      e.mem[_t_13 + 13] = _c_168;
      e.mem[_t_13 + 14] = _ly_48;
      e.mem[_t_13 + 15] = _ly_49;
      e.mem[_t_13 + 16] = _ly_50;
      e.mem[_t_13 + 17] = _ly_51;
      e.mem[_t_13 + 18] = _rb_60;
      e.mem[_t_13 + 19] = _rb_61;
      e.mem[_t_13 + 20] = _rb_62;
      e.mem[_t_13 + 21] = _rb_63;
      e.mem[_t_13 + 22] = _rb_64;
      e.mem[_t_13 + 23] = _tm_12;
      e.mem[_t_13 + 24] = _s2_24;
      e.mem[_t_13 + 25] = _s2_25;
      e.mem[_t_13 + 26] = _s2_26;
      e.mem[_t_13 + 27] = _s2_27;
      e.mem[_t_13 + 28] = _h_7;
      WL_CONT = term_tsk(FID_pass_io_k20, _t_13);
      WL_IDX = 29;
    }
    if (!DEVICE && !seq && fid_nofk(FID_String_append)) {
      u64 _t_14 = task_node(e, FID_String_append, WL_CONT, WL_IDX, 0);
      e.mem[_t_14 + 0] = _h_8;
      e.mem[_t_14 + 1] = _h_6;
      return term_tsk(FID_String_append, _t_14);
    }
    r0 = _h_8;
    r1 = _h_6;
    WL_JMP(FID_String_append);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pass_io_k20)
    WL_POPN(29);
    Term _q_13 = STK(0);
    u32 _c_169 = STK(1);
    u32 _c_170 = STK(2);
    u32 _c_171 = STK(3);
    u32 _c_172 = STK(4);
    u32 _c_173 = STK(5);
    u32 _c_174 = STK(6);
    u32 _c_175 = STK(7);
    u32 _c_176 = STK(8);
    u32 _c_177 = STK(9);
    u32 _c_178 = STK(10);
    u32 _c_179 = STK(11);
    u32 _c_180 = STK(12);
    u32 _c_181 = STK(13);
    u32 _ly_52 = STK(14);
    u32 _ly_53 = STK(15);
    u32 _ly_54 = STK(16);
    u32 _ly_55 = STK(17);
    u32 _rb_65 = STK(18);
    u32 _rb_66 = STK(19);
    u32 _rb_67 = STK(20);
    u32 _rb_68 = STK(21);
    u32 _rb_69 = STK(22);
    u32 _tm_13 = STK(23);
    Term _s2_28 = STK(24);
    Term _s2_29 = STK(25);
    Term _s2_30 = STK(26);
    u32 _s2_31 = STK(27);
    Term _h_10 = STK(28);
    Term _h_9 = r0;
    WL_OPEN
    if (seq) {
      WL_ROOM(30);
      STK(0) = _q_13;
      STK(1) = _c_169;
      STK(2) = _c_170;
      STK(3) = _c_171;
      STK(4) = _c_172;
      STK(5) = _c_173;
      STK(6) = _c_174;
      STK(7) = _c_175;
      STK(8) = _c_176;
      STK(9) = _c_177;
      STK(10) = _c_178;
      STK(11) = _c_179;
      STK(12) = _c_180;
      STK(13) = _c_181;
      STK(14) = _ly_52;
      STK(15) = _ly_53;
      STK(16) = _ly_54;
      STK(17) = _ly_55;
      STK(18) = _rb_65;
      STK(19) = _rb_66;
      STK(20) = _rb_67;
      STK(21) = _rb_68;
      STK(22) = _rb_69;
      STK(23) = _tm_13;
      STK(24) = _s2_28;
      STK(25) = _s2_29;
      STK(26) = _s2_30;
      STK(27) = _s2_31;
      STK(28) = _h_10;
      STK(29) = FID_pass_io_k22;
      WL_PUSHN(30);
    } else {
      u64 _t_15 = task_node(e, FID_pass_io_k22, WL_CONT, WL_IDX, 1);
      e.mem[_t_15 + 0] = _q_13;
      e.mem[_t_15 + 1] = _c_169;
      e.mem[_t_15 + 2] = _c_170;
      e.mem[_t_15 + 3] = _c_171;
      e.mem[_t_15 + 4] = _c_172;
      e.mem[_t_15 + 5] = _c_173;
      e.mem[_t_15 + 6] = _c_174;
      e.mem[_t_15 + 7] = _c_175;
      e.mem[_t_15 + 8] = _c_176;
      e.mem[_t_15 + 9] = _c_177;
      e.mem[_t_15 + 10] = _c_178;
      e.mem[_t_15 + 11] = _c_179;
      e.mem[_t_15 + 12] = _c_180;
      e.mem[_t_15 + 13] = _c_181;
      e.mem[_t_15 + 14] = _ly_52;
      e.mem[_t_15 + 15] = _ly_53;
      e.mem[_t_15 + 16] = _ly_54;
      e.mem[_t_15 + 17] = _ly_55;
      e.mem[_t_15 + 18] = _rb_65;
      e.mem[_t_15 + 19] = _rb_66;
      e.mem[_t_15 + 20] = _rb_67;
      e.mem[_t_15 + 21] = _rb_68;
      e.mem[_t_15 + 22] = _rb_69;
      e.mem[_t_15 + 23] = _tm_13;
      e.mem[_t_15 + 24] = _s2_28;
      e.mem[_t_15 + 25] = _s2_29;
      e.mem[_t_15 + 26] = _s2_30;
      e.mem[_t_15 + 27] = _s2_31;
      e.mem[_t_15 + 28] = _h_10;
      WL_CONT = term_tsk(FID_pass_io_k22, _t_15);
      WL_IDX = 29;
    }
    if (!DEVICE && !seq && fid_nofk(FID_String_append)) {
      u64 _t_16 = task_node(e, FID_String_append, WL_CONT, WL_IDX, 0);
      e.mem[_t_16 + 0] = term_ctr(CID_SCon, STAT_OFF + 58);
      e.mem[_t_16 + 1] = _h_9;
      return term_tsk(FID_String_append, _t_16);
    }
    r0 = term_ctr(CID_SCon, STAT_OFF + 58);
    r1 = _h_9;
    WL_JMP(FID_String_append);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pass_io_k22)
    WL_POPN(29);
    Term _q_14 = STK(0);
    u32 _c_182 = STK(1);
    u32 _c_183 = STK(2);
    u32 _c_184 = STK(3);
    u32 _c_185 = STK(4);
    u32 _c_186 = STK(5);
    u32 _c_187 = STK(6);
    u32 _c_188 = STK(7);
    u32 _c_189 = STK(8);
    u32 _c_190 = STK(9);
    u32 _c_191 = STK(10);
    u32 _c_192 = STK(11);
    u32 _c_193 = STK(12);
    u32 _c_194 = STK(13);
    u32 _ly_56 = STK(14);
    u32 _ly_57 = STK(15);
    u32 _ly_58 = STK(16);
    u32 _ly_59 = STK(17);
    u32 _rb_70 = STK(18);
    u32 _rb_71 = STK(19);
    u32 _rb_72 = STK(20);
    u32 _rb_73 = STK(21);
    u32 _rb_74 = STK(22);
    u32 _tm_14 = STK(23);
    Term _s2_32 = STK(24);
    Term _s2_33 = STK(25);
    Term _s2_34 = STK(26);
    u32 _s2_35 = STK(27);
    Term _h_12 = STK(28);
    Term _h_11 = r0;
    WL_OPEN
    if (seq) {
      WL_ROOM(29);
      STK(0) = _q_14;
      STK(1) = _c_182;
      STK(2) = _c_183;
      STK(3) = _c_184;
      STK(4) = _c_185;
      STK(5) = _c_186;
      STK(6) = _c_187;
      STK(7) = _c_188;
      STK(8) = _c_189;
      STK(9) = _c_190;
      STK(10) = _c_191;
      STK(11) = _c_192;
      STK(12) = _c_193;
      STK(13) = _c_194;
      STK(14) = _ly_56;
      STK(15) = _ly_57;
      STK(16) = _ly_58;
      STK(17) = _ly_59;
      STK(18) = _rb_70;
      STK(19) = _rb_71;
      STK(20) = _rb_72;
      STK(21) = _rb_73;
      STK(22) = _rb_74;
      STK(23) = _tm_14;
      STK(24) = _s2_32;
      STK(25) = _s2_33;
      STK(26) = _s2_34;
      STK(27) = _s2_35;
      STK(28) = FID_pass_io_k24;
      WL_PUSHN(29);
    } else {
      u64 _t_17 = task_node(e, FID_pass_io_k24, WL_CONT, WL_IDX, 1);
      e.mem[_t_17 + 0] = _q_14;
      e.mem[_t_17 + 1] = _c_182;
      e.mem[_t_17 + 2] = _c_183;
      e.mem[_t_17 + 3] = _c_184;
      e.mem[_t_17 + 4] = _c_185;
      e.mem[_t_17 + 5] = _c_186;
      e.mem[_t_17 + 6] = _c_187;
      e.mem[_t_17 + 7] = _c_188;
      e.mem[_t_17 + 8] = _c_189;
      e.mem[_t_17 + 9] = _c_190;
      e.mem[_t_17 + 10] = _c_191;
      e.mem[_t_17 + 11] = _c_192;
      e.mem[_t_17 + 12] = _c_193;
      e.mem[_t_17 + 13] = _c_194;
      e.mem[_t_17 + 14] = _ly_56;
      e.mem[_t_17 + 15] = _ly_57;
      e.mem[_t_17 + 16] = _ly_58;
      e.mem[_t_17 + 17] = _ly_59;
      e.mem[_t_17 + 18] = _rb_70;
      e.mem[_t_17 + 19] = _rb_71;
      e.mem[_t_17 + 20] = _rb_72;
      e.mem[_t_17 + 21] = _rb_73;
      e.mem[_t_17 + 22] = _rb_74;
      e.mem[_t_17 + 23] = _tm_14;
      e.mem[_t_17 + 24] = _s2_32;
      e.mem[_t_17 + 25] = _s2_33;
      e.mem[_t_17 + 26] = _s2_34;
      e.mem[_t_17 + 27] = _s2_35;
      WL_CONT = term_tsk(FID_pass_io_k24, _t_17);
      WL_IDX = 28;
    }
    if (!DEVICE && !seq && fid_nofk(FID_String_append)) {
      u64 _t_18 = task_node(e, FID_String_append, WL_CONT, WL_IDX, 0);
      e.mem[_t_18 + 0] = _h_12;
      e.mem[_t_18 + 1] = _h_11;
      return term_tsk(FID_String_append, _t_18);
    }
    r0 = _h_12;
    r1 = _h_11;
    WL_JMP(FID_String_append);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pass_io_k24)
    WL_POPN(28);
    Term _q_15 = STK(0);
    u32 _c_195 = STK(1);
    u32 _c_196 = STK(2);
    u32 _c_197 = STK(3);
    u32 _c_198 = STK(4);
    u32 _c_199 = STK(5);
    u32 _c_200 = STK(6);
    u32 _c_201 = STK(7);
    u32 _c_202 = STK(8);
    u32 _c_203 = STK(9);
    u32 _c_204 = STK(10);
    u32 _c_205 = STK(11);
    u32 _c_206 = STK(12);
    u32 _c_207 = STK(13);
    u32 _ly_60 = STK(14);
    u32 _ly_61 = STK(15);
    u32 _ly_62 = STK(16);
    u32 _ly_63 = STK(17);
    u32 _rb_75 = STK(18);
    u32 _rb_76 = STK(19);
    u32 _rb_77 = STK(20);
    u32 _rb_78 = STK(21);
    u32 _rb_79 = STK(22);
    u32 _tm_15 = STK(23);
    Term _s2_36 = STK(24);
    Term _s2_37 = STK(25);
    Term _s2_38 = STK(26);
    u32 _s2_39 = STK(27);
    Term _h_13 = r0;
    WL_OPEN
    if (seq) {
      WL_ROOM(29);
      STK(0) = _q_15;
      STK(1) = _c_195;
      STK(2) = _c_196;
      STK(3) = _c_197;
      STK(4) = _c_198;
      STK(5) = _c_199;
      STK(6) = _c_200;
      STK(7) = _c_201;
      STK(8) = _c_202;
      STK(9) = _c_203;
      STK(10) = _c_204;
      STK(11) = _c_205;
      STK(12) = _c_206;
      STK(13) = _c_207;
      STK(14) = _ly_60;
      STK(15) = _ly_61;
      STK(16) = _ly_62;
      STK(17) = _ly_63;
      STK(18) = _rb_75;
      STK(19) = _rb_76;
      STK(20) = _rb_77;
      STK(21) = _rb_78;
      STK(22) = _rb_79;
      STK(23) = _tm_15;
      STK(24) = _s2_36;
      STK(25) = _s2_37;
      STK(26) = _s2_38;
      STK(27) = _s2_39;
      STK(28) = FID_pass_io_k26;
      WL_PUSHN(29);
    } else {
      u64 _t_19 = task_node(e, FID_pass_io_k26, WL_CONT, WL_IDX, 1);
      e.mem[_t_19 + 0] = _q_15;
      e.mem[_t_19 + 1] = _c_195;
      e.mem[_t_19 + 2] = _c_196;
      e.mem[_t_19 + 3] = _c_197;
      e.mem[_t_19 + 4] = _c_198;
      e.mem[_t_19 + 5] = _c_199;
      e.mem[_t_19 + 6] = _c_200;
      e.mem[_t_19 + 7] = _c_201;
      e.mem[_t_19 + 8] = _c_202;
      e.mem[_t_19 + 9] = _c_203;
      e.mem[_t_19 + 10] = _c_204;
      e.mem[_t_19 + 11] = _c_205;
      e.mem[_t_19 + 12] = _c_206;
      e.mem[_t_19 + 13] = _c_207;
      e.mem[_t_19 + 14] = _ly_60;
      e.mem[_t_19 + 15] = _ly_61;
      e.mem[_t_19 + 16] = _ly_62;
      e.mem[_t_19 + 17] = _ly_63;
      e.mem[_t_19 + 18] = _rb_75;
      e.mem[_t_19 + 19] = _rb_76;
      e.mem[_t_19 + 20] = _rb_77;
      e.mem[_t_19 + 21] = _rb_78;
      e.mem[_t_19 + 22] = _rb_79;
      e.mem[_t_19 + 23] = _tm_15;
      e.mem[_t_19 + 24] = _s2_36;
      e.mem[_t_19 + 25] = _s2_37;
      e.mem[_t_19 + 26] = _s2_38;
      e.mem[_t_19 + 27] = _s2_39;
      WL_CONT = term_tsk(FID_pass_io_k26, _t_19);
      WL_IDX = 28;
    }
    if (!DEVICE && !seq && fid_nofk(FID_String_append)) {
      u64 _t_20 = task_node(e, FID_String_append, WL_CONT, WL_IDX, 0);
      e.mem[_t_20 + 0] = term_ctr(CID_SCon, STAT_OFF + 66);
      e.mem[_t_20 + 1] = _h_13;
      return term_tsk(FID_String_append, _t_20);
    }
    r0 = term_ctr(CID_SCon, STAT_OFF + 66);
    r1 = _h_13;
    WL_JMP(FID_String_append);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pass_io_k26)
    WL_POPN(28);
    Term _q_16 = STK(0);
    u32 _c_208 = STK(1);
    u32 _c_209 = STK(2);
    u32 _c_210 = STK(3);
    u32 _c_211 = STK(4);
    u32 _c_212 = STK(5);
    u32 _c_213 = STK(6);
    u32 _c_214 = STK(7);
    u32 _c_215 = STK(8);
    u32 _c_216 = STK(9);
    u32 _c_217 = STK(10);
    u32 _c_218 = STK(11);
    u32 _c_219 = STK(12);
    u32 _c_220 = STK(13);
    u32 _ly_64 = STK(14);
    u32 _ly_65 = STK(15);
    u32 _ly_66 = STK(16);
    u32 _ly_67 = STK(17);
    u32 _rb_80 = STK(18);
    u32 _rb_81 = STK(19);
    u32 _rb_82 = STK(20);
    u32 _rb_83 = STK(21);
    u32 _rb_84 = STK(22);
    u32 _tm_16 = STK(23);
    Term _s2_40 = STK(24);
    Term _s2_41 = STK(25);
    Term _s2_42 = STK(26);
    u32 _s2_43 = STK(27);
    Term _h_14 = r0;
    WL_OPEN
    u64 _nd_8 = heap_alloc(e, 5);
    e.mem[_nd_8 + 0] = _q_16;
    e.mem[_nd_8 + 1] = _c_208;
    e.mem[_nd_8 + 2] = _c_209;
    e.mem[_nd_8 + 3] = _c_210;
    e.mem[_nd_8 + 4] = _c_211;
    e.mem[_nd_8 + 5] = _c_212;
    e.mem[_nd_8 + 6] = _c_213;
    e.mem[_nd_8 + 7] = _c_214;
    e.mem[_nd_8 + 8] = _c_215;
    e.mem[_nd_8 + 9] = _c_216;
    e.mem[_nd_8 + 10] = _c_217;
    e.mem[_nd_8 + 11] = _c_218;
    e.mem[_nd_8 + 12] = _c_219;
    e.mem[_nd_8 + 13] = _c_220;
    e.mem[_nd_8 + 14] = _ly_64;
    e.mem[_nd_8 + 15] = _ly_65;
    e.mem[_nd_8 + 16] = _ly_66;
    e.mem[_nd_8 + 17] = _ly_67;
    e.mem[_nd_8 + 18] = _rb_80;
    e.mem[_nd_8 + 19] = _rb_81;
    e.mem[_nd_8 + 20] = _rb_82;
    e.mem[_nd_8 + 21] = _rb_83;
    e.mem[_nd_8 + 22] = _rb_84;
    e.mem[_nd_8 + 23] = _tm_16;
    e.mem[_nd_8 + 24] = _s2_40;
    e.mem[_nd_8 + 25] = _s2_41;
    e.mem[_nd_8 + 26] = _s2_42;
    e.mem[_nd_8 + 27] = _s2_43;
    e.mem[_nd_8 + 28] = _h_14;
    r0 = term_clo(FID_pass_io_c27, _nd_8);
    WL_RETN(1);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pass_io_c27)
    Term _q_17 = r0;
    u32 _c_221 = r1;
    u32 _c_222 = r2;
    u32 _c_223 = r3;
    u32 _c_224 = r4;
    u32 _c_225 = r5;
    u32 _c_226 = r6;
    u32 _c_227 = r7;
    u32 _c_228 = r8;
    u32 _c_229 = r9;
    u32 _c_230 = r10;
    u32 _c_231 = r11;
    u32 _c_232 = r12;
    u32 _c_233 = r13;
    u32 _ly_68 = r14;
    u32 _ly_69 = r15;
    u32 _ly_70 = r16;
    u32 _ly_71 = r17;
    u32 _rb_85 = r18;
    u32 _rb_86 = r19;
    u32 _rb_87 = r20;
    u32 _rb_88 = r21;
    u32 _rb_89 = r22;
    u32 _tm_17 = r23;
    Term _s2_44 = r24;
    Term _s2_45 = r25;
    Term _s2_46 = r26;
    u32 _s2_47 = r27;
    Term _h_15 = r28;
    Term _x_21 = r29;
    WL_OPEN
    Term _o_3[1];
    if (spin_log_if(e, _o_3, _tm_17, _h_15) == 0) {
      return 0;
    }
    u64 _nd_9 = heap_alloc(e, 5);
    e.mem[_nd_9 + 0] = _q_17;
    e.mem[_nd_9 + 1] = _c_221;
    e.mem[_nd_9 + 2] = _c_222;
    e.mem[_nd_9 + 3] = _c_223;
    e.mem[_nd_9 + 4] = _c_224;
    e.mem[_nd_9 + 5] = _c_225;
    e.mem[_nd_9 + 6] = _c_226;
    e.mem[_nd_9 + 7] = _c_227;
    e.mem[_nd_9 + 8] = _c_228;
    e.mem[_nd_9 + 9] = _c_229;
    e.mem[_nd_9 + 10] = _c_230;
    e.mem[_nd_9 + 11] = _c_231;
    e.mem[_nd_9 + 12] = _c_232;
    e.mem[_nd_9 + 13] = _c_233;
    e.mem[_nd_9 + 14] = _ly_68;
    e.mem[_nd_9 + 15] = _ly_69;
    e.mem[_nd_9 + 16] = _ly_70;
    e.mem[_nd_9 + 17] = _ly_71;
    e.mem[_nd_9 + 18] = _rb_85;
    e.mem[_nd_9 + 19] = _rb_86;
    e.mem[_nd_9 + 20] = _rb_87;
    e.mem[_nd_9 + 21] = _rb_88;
    e.mem[_nd_9 + 22] = _rb_89;
    e.mem[_nd_9 + 23] = _tm_17;
    e.mem[_nd_9 + 24] = _s2_44;
    e.mem[_nd_9 + 25] = _s2_45;
    e.mem[_nd_9 + 26] = _s2_46;
    e.mem[_nd_9 + 27] = _s2_47;
    if (!DEVICE && !seq && fid_nofk(FID_IO_bind)) {
      u64 _t_22 = task_node(e, FID_IO_bind, WL_CONT, WL_IDX, 0);
      e.mem[_t_22 + 0] = _o_3[0];
      e.mem[_t_22 + 1] = term_clo(FID_pass_io_c28, _nd_9);
      e.mem[_t_22 + 2] = _x_21;
      return term_tsk(FID_IO_bind, _t_22);
    }
    r0 = _o_3[0];
    r1 = term_clo(FID_pass_io_c28, _nd_9);
    r2 = _x_21;
    WL_JMP(FID_IO_bind);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pass_io_c28)
    Term _q_18 = r0;
    u32 _c_234 = r1;
    u32 _c_235 = r2;
    u32 _c_236 = r3;
    u32 _c_237 = r4;
    u32 _c_238 = r5;
    u32 _c_239 = r6;
    u32 _c_240 = r7;
    u32 _c_241 = r8;
    u32 _c_242 = r9;
    u32 _c_243 = r10;
    u32 _c_244 = r11;
    u32 _c_245 = r12;
    u32 _c_246 = r13;
    u32 _ly_72 = r14;
    u32 _ly_73 = r15;
    u32 _ly_74 = r16;
    u32 _ly_75 = r17;
    u32 _rb_90 = r18;
    u32 _rb_91 = r19;
    u32 _rb_92 = r20;
    u32 _rb_93 = r21;
    u32 _rb_94 = r22;
    u32 _tm_18 = r23;
    Term _s2_48 = r24;
    Term _s2_49 = r25;
    Term _s2_50 = r26;
    u32 _s2_51 = r27;
    Term _x_22 = r28;
    WL_OPEN
    if (!DEVICE && !seq && fid_nofk(FID_pass_io)) {
      u64 _t_21 = task_node(e, FID_pass_io, WL_CONT, WL_IDX, 0);
      e.mem[_t_21 + 0] = _q_18;
      e.mem[_t_21 + 1] = _c_234;
      e.mem[_t_21 + 2] = _c_235;
      e.mem[_t_21 + 3] = _c_236;
      e.mem[_t_21 + 4] = _c_237;
      e.mem[_t_21 + 5] = _c_238;
      e.mem[_t_21 + 6] = _c_239;
      e.mem[_t_21 + 7] = _c_240;
      e.mem[_t_21 + 8] = _c_241;
      e.mem[_t_21 + 9] = _c_242;
      e.mem[_t_21 + 10] = _c_243;
      e.mem[_t_21 + 11] = _c_244;
      e.mem[_t_21 + 12] = _c_245;
      e.mem[_t_21 + 13] = _c_246;
      e.mem[_t_21 + 14] = _ly_72;
      e.mem[_t_21 + 15] = _ly_73;
      e.mem[_t_21 + 16] = _ly_74;
      e.mem[_t_21 + 17] = _ly_75;
      e.mem[_t_21 + 18] = _rb_90;
      e.mem[_t_21 + 19] = _rb_91;
      e.mem[_t_21 + 20] = _rb_92;
      e.mem[_t_21 + 21] = _rb_93;
      e.mem[_t_21 + 22] = _rb_94;
      e.mem[_t_21 + 23] = _tm_18;
      e.mem[_t_21 + 24] = _s2_48;
      e.mem[_t_21 + 25] = _s2_49;
      e.mem[_t_21 + 26] = _s2_50;
      e.mem[_t_21 + 27] = _s2_51;
      return term_tsk(FID_pass_io, _t_21);
    }
    r0 = _q_18;
    r1 = _c_234;
    r2 = _c_235;
    r3 = _c_236;
    r4 = _c_237;
    r5 = _c_238;
    r6 = _c_239;
    r7 = _c_240;
    r8 = _c_241;
    r9 = _c_242;
    r10 = _c_243;
    r11 = _c_244;
    r12 = _c_245;
    r13 = _c_246;
    r14 = _ly_72;
    r15 = _ly_73;
    r16 = _ly_74;
    r17 = _ly_75;
    r18 = _rb_90;
    r19 = _rb_91;
    r20 = _rb_92;
    r21 = _rb_93;
    r22 = _rb_94;
    r23 = _tm_18;
    r24 = _s2_48;
    r25 = _s2_49;
    r26 = _s2_50;
    r27 = _s2_51;
    WL_JMP(FID_pass_io);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_fasta_ct_tree)
    Term _d_0 = r0;
    Term _xs_0 = r1;
    WL_OPEN
    WL_SPIN
    if (_d_0 == 0) {
      if (term_aux(_xs_0) == CID_Nil) {
        r0 = term_pak(CID_pf_fasta_CTNil, 0);
        r1 = term_pak(CID_Nil, 0);
        WL_RETN(2);
      } else {
        Term _fb_0[2];
        u64 _sp_0 = ctr_take(e, _xs_0, 2, _fb_0);
        Term _f_0 = _fb_0[0];
        Term _f_1 = _fb_0[1];
        u64 _nd_0 = heap_alloc(e, 0);
        e.mem[_nd_0 + 0] = _f_0;
        spare_free(e, 1, _sp_0);
        r0 = term_ctr(CID_pf_fasta_CTLeaf, _nd_0);
        r1 = _f_1;
        WL_RETN(2);
      }
    } else {
      Term _p_0 = (_d_0 - 1);
      if (seq) {
        WL_ROOM(2);
        STK(0) = _p_0;
        STK(1) = FID_pf_fasta_ct_tree_k1;
        WL_PUSHN(2);
      } else {
        u64 _t_0 = task_node(e, FID_pf_fasta_ct_tree_k1, WL_CONT, WL_IDX, 1);
        e.mem[_t_0 + 0] = _p_0;
        WL_CONT = term_tsk(FID_pf_fasta_ct_tree_k1, _t_0);
        WL_IDX = 1;
      }
      r0 = _p_0;
      r1 = _xs_0;
      _d_0 = r0;
      _xs_0 = r1;
      WL_AGAIN(FID_pf_fasta_ct_tree);
    }
    WL_SPUN
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_fasta_ct_tree_k1)
    WL_POPN(1);
    Term _p_1 = STK(0);
    Term _h_0 = r0;
    Term _h_1 = r1;
    WL_OPEN
    u64 _nd_1 = heap_alloc(e, 0);
    e.mem[_nd_1 + 0] = _p_1;
    u64 _nd_6 = heap_alloc(e, 1);
    e.mem[_nd_6 + 0] = _h_0;
    e.mem[_nd_6 + 1] = _h_1;
    if (seq) {
      WL_ROOM(1);
      STK(0) = FID_pf_fasta_ct_tree_k7;
      WL_PUSHN(1);
    } else {
      u64 _t_4 = task_node(e, FID_pf_fasta_ct_tree_k7, WL_CONT, WL_IDX, 1);
      WL_CONT = term_tsk(FID_pf_fasta_ct_tree_k7, _t_4);
      WL_IDX = 0;
    }
    if (!DEVICE && !seq && fid_nofk(FID_pf_fasta_ap)) {
      u64 _t_5 = task_node(e, FID_pf_fasta_ap, WL_CONT, WL_IDX, 0);
      e.mem[_t_5 + 0] = term_clo(FID_pf_fasta_ct_tree_c3, _nd_1);
      e.mem[_t_5 + 1] = term_ctr(CID_Tuple, _nd_6);
      return term_tsk(FID_pf_fasta_ap, _t_5);
    }
    r0 = term_clo(FID_pf_fasta_ct_tree_c3, _nd_1);
    r1 = term_ctr(CID_Tuple, _nd_6);
    WL_JMP(FID_pf_fasta_ap);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_fasta_ct_tree_c3)
    Term _p_2 = r0;
    Term _x_0 = r1;
    WL_OPEN
    u64 _sp_1 = term_loc(_x_0);
    Term _f_2 = e.mem[_sp_1 + 0];
    Term _f_3 = e.mem[_sp_1 + 1];
    heap_free(e, 1, _sp_1);
    if (seq) {
      WL_ROOM(2);
      STK(0) = _f_2;
      STK(1) = FID_pf_fasta_ct_tree_k5;
      WL_PUSHN(2);
    } else {
      u64 _t_1 = task_node(e, FID_pf_fasta_ct_tree_k5, WL_CONT, WL_IDX, 1);
      e.mem[_t_1 + 0] = _f_2;
      WL_CONT = term_tsk(FID_pf_fasta_ct_tree_k5, _t_1);
      WL_IDX = 1;
    }
    if (!DEVICE && !seq && fid_nofk(FID_pf_fasta_ct_tree)) {
      u64 _t_2 = task_node(e, FID_pf_fasta_ct_tree, WL_CONT, WL_IDX, 0);
      e.mem[_t_2 + 0] = _p_2;
      e.mem[_t_2 + 1] = _f_3;
      return term_tsk(FID_pf_fasta_ct_tree, _t_2);
    }
    r0 = _p_2;
    r1 = _f_3;
    WL_JMP(FID_pf_fasta_ct_tree);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_fasta_ct_tree_k5)
    WL_POPN(1);
    Term _f_4 = STK(0);
    Term _h_2 = r0;
    Term _h_3 = r1;
    WL_OPEN
    u64 _nd_2 = heap_alloc(e, 0);
    e.mem[_nd_2 + 0] = _f_4;
    u64 _nd_5 = heap_alloc(e, 1);
    e.mem[_nd_5 + 0] = _h_2;
    e.mem[_nd_5 + 1] = _h_3;
    if (!DEVICE && !seq && fid_nofk(FID_pf_fasta_ap)) {
      u64 _t_3 = task_node(e, FID_pf_fasta_ap, WL_CONT, WL_IDX, 0);
      e.mem[_t_3 + 0] = term_clo(FID_pf_fasta_ct_tree_c6, _nd_2);
      e.mem[_t_3 + 1] = term_ctr(CID_Tuple, _nd_5);
      return term_tsk(FID_pf_fasta_ap, _t_3);
    }
    r0 = term_clo(FID_pf_fasta_ct_tree_c6, _nd_2);
    r1 = term_ctr(CID_Tuple, _nd_5);
    WL_JMP(FID_pf_fasta_ap);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_fasta_ct_tree_c6)
    Term _f_5 = r0;
    Term _x_1 = r1;
    WL_OPEN
    u64 _sp_2 = term_loc(_x_1);
    Term _f_6 = e.mem[_sp_2 + 0];
    Term _f_7 = e.mem[_sp_2 + 1];
    heap_free(e, 1, _sp_2);
    u64 _nd_3 = heap_alloc(e, 1);
    e.mem[_nd_3 + 0] = _f_5;
    e.mem[_nd_3 + 1] = _f_6;
    u64 _nd_4 = heap_alloc(e, 1);
    e.mem[_nd_4 + 0] = term_ctr(CID_pf_fasta_CTNode, _nd_3);
    e.mem[_nd_4 + 1] = _f_7;
    r0 = term_ctr(CID_Tuple, _nd_4);
    WL_RETN(1);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_fasta_ct_tree_k7)
    Term _r_0 = r0;
    WL_OPEN
    u64 _sp_3 = term_loc(_r_0);
    Term _f_8 = e.mem[_sp_3 + 0];
    Term _f_9 = e.mem[_sp_3 + 1];
    heap_free(e, 1, _sp_3);
    r0 = _f_8;
    r1 = _f_9;
    WL_RETN(2);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_core_build_st)
    Term _d_0 = r0;
    u32 _lo_0 = r1;
    u32 _cnt_0 = r2;
    Term _xs_0 = r3;
    WL_OPEN
    WL_SPIN
    if (_d_0 == 0) {
      u32 _s_0 = U32_BIN(_cnt_0, ==, 0ull);
      if (_s_0 == 1) {
        r0 = term_pak(CID_pf_core_STNil, 0);
        r1 = _xs_0;
        WL_RETN(2);
      } else {
        u64 _nd_0 = heap_alloc(e, 1);
        e.mem[_nd_0 + 0] = _lo_0;
        e.mem[_nd_0 + 1] = _cnt_0;
        Term _o_2[2];
        if (spin_pf_core_sl_take(e, _o_2, ((u64)(_cnt_0)), _xs_0, term_pak(CID_pf_core_SLNil, 0)) == 0) {
          return 0;
        }
        u64 _nd_3 = heap_alloc(e, 1);
        e.mem[_nd_3 + 0] = _o_2[0];
        e.mem[_nd_3 + 1] = _o_2[1];
        if (seq) {
          WL_ROOM(1);
          STK(0) = FID_pf_core_build_st_k2;
          WL_PUSHN(1);
        } else {
          u64 _t_0 = task_node(e, FID_pf_core_build_st_k2, WL_CONT, WL_IDX, 1);
          WL_CONT = term_tsk(FID_pf_core_build_st_k2, _t_0);
          WL_IDX = 0;
        }
        if (!DEVICE && !seq && fid_nofk(FID_pf_core_apply)) {
          u64 _t_1 = task_node(e, FID_pf_core_apply, WL_CONT, WL_IDX, 0);
          e.mem[_t_1 + 0] = term_clo(FID_pf_core_build_st_c1, _nd_0);
          e.mem[_t_1 + 1] = term_ctr(CID_Tuple, _nd_3);
          return term_tsk(FID_pf_core_apply, _t_1);
        }
        r0 = term_clo(FID_pf_core_build_st_c1, _nd_0);
        r1 = term_ctr(CID_Tuple, _nd_3);
        WL_JMP(FID_pf_core_apply);
      }
    } else {
      Term _p_0 = (_d_0 - 1);
      Term _a_0 = U32_BIN(_cnt_0, +, 1ull);
      u32 _nl_0 = (1ull >= 32 ? 0 : U32_BIN(_a_0, >>, 1ull));
      u32 _nr_0 = U32_BIN(_cnt_0, -, _nl_0);
      if (seq) {
        WL_ROOM(5);
        STK(0) = _p_0;
        STK(1) = _lo_0;
        STK(2) = _nl_0;
        STK(3) = _nr_0;
        STK(4) = FID_pf_core_build_st_k4;
        WL_PUSHN(5);
      } else {
        u64 _t_2 = task_node(e, FID_pf_core_build_st_k4, WL_CONT, WL_IDX, 1);
        e.mem[_t_2 + 0] = _p_0;
        e.mem[_t_2 + 1] = _lo_0;
        e.mem[_t_2 + 2] = _nl_0;
        e.mem[_t_2 + 3] = _nr_0;
        WL_CONT = term_tsk(FID_pf_core_build_st_k4, _t_2);
        WL_IDX = 4;
      }
      r0 = _p_0;
      r1 = _lo_0;
      r2 = _nl_0;
      r3 = _xs_0;
      _d_0 = r0;
      _lo_0 = r1;
      _cnt_0 = r2;
      _xs_0 = r3;
      WL_AGAIN(FID_pf_core_build_st);
    }
    WL_SPUN
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_core_build_st_c1)
    u32 _lo_1 = r0;
    u32 _cnt_1 = r1;
    Term _x_0 = r2;
    WL_OPEN
    u64 _sp_0 = term_loc(_x_0);
    Term _f_0 = e.mem[_sp_0 + 0];
    Term _f_1 = e.mem[_sp_0 + 1];
    heap_free(e, 1, _sp_0);
    Term _o_0[1];
    if (spin_Bool_pick(e, _o_0, U32_BIN(1ull, <, 1ull), 1ull, 1ull) == 0) {
      return 0;
    }
    Term _o_1[1];
    if (spin_pf_fasta_depth(e, _o_1, _o_0[0]) == 0) {
      return 0;
    }
    Term _fv_0[1];
    _fv_0[0] = 0ull;
    u64 _nd_1 = heap_alloc(e, 2);
    e.mem[_nd_1 + 0] = _lo_1;
    e.mem[_nd_1 + 1] = _cnt_1;
    e.mem[_nd_1 + 2] = _f_0;
    e.mem[_nd_1 + 3] = blk_new(e, 0, _o_1[0], 0, 1, _fv_0);
    u64 _nd_2 = heap_alloc(e, 1);
    e.mem[_nd_2 + 0] = term_ctr(CID_pf_core_STLeaf, _nd_1);
    e.mem[_nd_2 + 1] = _f_1;
    r0 = term_ctr(CID_Tuple, _nd_2);
    WL_RETN(1);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_core_build_st_k2)
    Term _r_0 = r0;
    WL_OPEN
    u64 _sp_1 = term_loc(_r_0);
    Term _f_2 = e.mem[_sp_1 + 0];
    Term _f_3 = e.mem[_sp_1 + 1];
    heap_free(e, 1, _sp_1);
    r0 = _f_2;
    r1 = _f_3;
    WL_RETN(2);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_core_build_st_k4)
    WL_POPN(4);
    Term _p_1 = STK(0);
    u32 _lo_2 = STK(1);
    u32 _nl_1 = STK(2);
    u32 _nr_1 = STK(3);
    Term _h_0 = r0;
    Term _h_1 = r1;
    WL_OPEN
    u64 _nd_4 = heap_alloc(e, 2);
    e.mem[_nd_4 + 0] = _p_1;
    e.mem[_nd_4 + 1] = _lo_2;
    e.mem[_nd_4 + 2] = _nl_1;
    e.mem[_nd_4 + 3] = _nr_1;
    u64 _nd_9 = heap_alloc(e, 1);
    e.mem[_nd_9 + 0] = _h_0;
    e.mem[_nd_9 + 1] = _h_1;
    if (seq) {
      WL_ROOM(1);
      STK(0) = FID_pf_core_build_st_k10;
      WL_PUSHN(1);
    } else {
      u64 _t_6 = task_node(e, FID_pf_core_build_st_k10, WL_CONT, WL_IDX, 1);
      WL_CONT = term_tsk(FID_pf_core_build_st_k10, _t_6);
      WL_IDX = 0;
    }
    if (!DEVICE && !seq && fid_nofk(FID_pf_core_apply)) {
      u64 _t_7 = task_node(e, FID_pf_core_apply, WL_CONT, WL_IDX, 0);
      e.mem[_t_7 + 0] = term_clo(FID_pf_core_build_st_c6, _nd_4);
      e.mem[_t_7 + 1] = term_ctr(CID_Tuple, _nd_9);
      return term_tsk(FID_pf_core_apply, _t_7);
    }
    r0 = term_clo(FID_pf_core_build_st_c6, _nd_4);
    r1 = term_ctr(CID_Tuple, _nd_9);
    WL_JMP(FID_pf_core_apply);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_core_build_st_c6)
    Term _p_2 = r0;
    u32 _lo_3 = r1;
    u32 _nl_2 = r2;
    u32 _nr_2 = r3;
    Term _x_1 = r4;
    WL_OPEN
    u64 _sp_2 = term_loc(_x_1);
    Term _f_4 = e.mem[_sp_2 + 0];
    Term _f_5 = e.mem[_sp_2 + 1];
    heap_free(e, 1, _sp_2);
    if (seq) {
      WL_ROOM(2);
      STK(0) = _f_4;
      STK(1) = FID_pf_core_build_st_k8;
      WL_PUSHN(2);
    } else {
      u64 _t_3 = task_node(e, FID_pf_core_build_st_k8, WL_CONT, WL_IDX, 1);
      e.mem[_t_3 + 0] = _f_4;
      WL_CONT = term_tsk(FID_pf_core_build_st_k8, _t_3);
      WL_IDX = 1;
    }
    if (!DEVICE && !seq && fid_nofk(FID_pf_core_build_st)) {
      u64 _t_4 = task_node(e, FID_pf_core_build_st, WL_CONT, WL_IDX, 0);
      e.mem[_t_4 + 0] = _p_2;
      e.mem[_t_4 + 1] = U32_BIN(_lo_3, +, _nl_2);
      e.mem[_t_4 + 2] = _nr_2;
      e.mem[_t_4 + 3] = _f_5;
      return term_tsk(FID_pf_core_build_st, _t_4);
    }
    r0 = _p_2;
    r1 = U32_BIN(_lo_3, +, _nl_2);
    r2 = _nr_2;
    r3 = _f_5;
    WL_JMP(FID_pf_core_build_st);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_core_build_st_k8)
    WL_POPN(1);
    Term _f_6 = STK(0);
    Term _h_2 = r0;
    Term _h_3 = r1;
    WL_OPEN
    u64 _nd_5 = heap_alloc(e, 0);
    e.mem[_nd_5 + 0] = _f_6;
    u64 _nd_8 = heap_alloc(e, 1);
    e.mem[_nd_8 + 0] = _h_2;
    e.mem[_nd_8 + 1] = _h_3;
    if (!DEVICE && !seq && fid_nofk(FID_pf_core_apply)) {
      u64 _t_5 = task_node(e, FID_pf_core_apply, WL_CONT, WL_IDX, 0);
      e.mem[_t_5 + 0] = term_clo(FID_pf_core_build_st_c9, _nd_5);
      e.mem[_t_5 + 1] = term_ctr(CID_Tuple, _nd_8);
      return term_tsk(FID_pf_core_apply, _t_5);
    }
    r0 = term_clo(FID_pf_core_build_st_c9, _nd_5);
    r1 = term_ctr(CID_Tuple, _nd_8);
    WL_JMP(FID_pf_core_apply);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_core_build_st_c9)
    Term _f_7 = r0;
    Term _x_2 = r1;
    WL_OPEN
    u64 _sp_3 = term_loc(_x_2);
    Term _f_8 = e.mem[_sp_3 + 0];
    Term _f_9 = e.mem[_sp_3 + 1];
    heap_free(e, 1, _sp_3);
    u64 _nd_6 = heap_alloc(e, 1);
    e.mem[_nd_6 + 0] = _f_7;
    e.mem[_nd_6 + 1] = _f_8;
    u64 _nd_7 = heap_alloc(e, 1);
    e.mem[_nd_7 + 0] = term_ctr(CID_pf_core_STNode, _nd_6);
    e.mem[_nd_7 + 1] = _f_9;
    r0 = term_ctr(CID_Tuple, _nd_7);
    WL_RETN(1);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_core_build_st_k10)
    Term _r_1 = r0;
    WL_OPEN
    u64 _sp_4 = term_loc(_r_1);
    Term _f_10 = e.mem[_sp_4 + 0];
    Term _f_11 = e.mem[_sp_4 + 1];
    heap_free(e, 1, _sp_4);
    r0 = _f_10;
    r1 = _f_11;
    WL_RETN(2);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_core_par_pass)
    Term _st_0 = r0;
    u32 _mode_0 = r1;
    u32 _c_0 = r2;
    u32 _c_1 = r3;
    u32 _c_2 = r4;
    u32 _c_3 = r5;
    u32 _c_4 = r6;
    u32 _c_5 = r7;
    u32 _c_6 = r8;
    u32 _c_7 = r9;
    u32 _c_8 = r10;
    u32 _c_9 = r11;
    u32 _c_10 = r12;
    u32 _c_11 = r13;
    u32 _c_12 = r14;
    u32 _nq_0 = r15;
    u32 _pq_0 = r16;
    WL_OPEN
    WL_SPIN
    if (term_aux(_st_0) == CID_pf_core_STNil) {
      r0 = term_pak(CID_pf_core_STNil, 0);
      r1 = term_pak(CID_pf_core_BTNil, 0);
      WL_RETN(2);
    } else if (term_aux(_st_0) == CID_pf_core_STLeaf) {
      u64 _sp_0 = term_loc(_st_0);
      u32 _f_0 = e.mem[_sp_0 + 0];
      u32 _f_1 = e.mem[_sp_0 + 1];
      Term _f_2 = e.mem[_sp_0 + 2];
      Term _f_3 = e.mem[_sp_0 + 3];
      Term _o_0[2];
      if (spin_pf_core_leaf_pass(e, _o_0, _mode_0, _f_0, _f_1, _f_2, _f_3, _c_0, _c_1, _c_2, _c_3, _c_4, _c_5, _c_6, _c_7, _c_8, _c_9, _c_10, _c_11, _c_12, _nq_0, _pq_0, U32_BIN(_mode_0, ==, 0ull)) == 0) {
        return 0;
      }
      heap_free(e, 2, _sp_0);
      r0 = _o_0[0];
      r1 = _o_0[1];
      WL_RETN(2);
    } else {
      u64 _sp_1 = term_loc(_st_0);
      Term _f_4 = e.mem[_sp_1 + 0];
      Term _f_5 = e.mem[_sp_1 + 1];
      heap_free(e, 1, _sp_1);
      if (!seq) {
        u64 _t_0 = task_node(e, FID_pf_core_par_pass_j0, WL_CONT, WL_IDX, 2);
        u64 _t_1 = task_node(e, FID_pf_core_par_pass, term_tsk(FID_pf_core_par_pass_j0, _t_0), 0, 0);
        e.mem[_t_1 + 0] = _f_4;
        e.mem[_t_1 + 1] = _mode_0;
        e.mem[_t_1 + 2] = _c_0;
        e.mem[_t_1 + 3] = _c_1;
        e.mem[_t_1 + 4] = _c_2;
        e.mem[_t_1 + 5] = _c_3;
        e.mem[_t_1 + 6] = _c_4;
        e.mem[_t_1 + 7] = _c_5;
        e.mem[_t_1 + 8] = _c_6;
        e.mem[_t_1 + 9] = _c_7;
        e.mem[_t_1 + 10] = _c_8;
        e.mem[_t_1 + 11] = _c_9;
        e.mem[_t_1 + 12] = _c_10;
        e.mem[_t_1 + 13] = _c_11;
        e.mem[_t_1 + 14] = _c_12;
        e.mem[_t_1 + 15] = _nq_0;
        e.mem[_t_1 + 16] = _pq_0;
        e.mem[_t_0 + 0] = term_tsk(FID_pf_core_par_pass, _t_1);
        u64 _t_2 = task_node(e, FID_pf_core_par_pass, term_tsk(FID_pf_core_par_pass_j0, _t_0), 2, 0);
        e.mem[_t_2 + 0] = _f_5;
        e.mem[_t_2 + 1] = _mode_0;
        e.mem[_t_2 + 2] = _c_0;
        e.mem[_t_2 + 3] = _c_1;
        e.mem[_t_2 + 4] = _c_2;
        e.mem[_t_2 + 5] = _c_3;
        e.mem[_t_2 + 6] = _c_4;
        e.mem[_t_2 + 7] = _c_5;
        e.mem[_t_2 + 8] = _c_6;
        e.mem[_t_2 + 9] = _c_7;
        e.mem[_t_2 + 10] = _c_8;
        e.mem[_t_2 + 11] = _c_9;
        e.mem[_t_2 + 12] = _c_10;
        e.mem[_t_2 + 13] = _c_11;
        e.mem[_t_2 + 14] = _c_12;
        e.mem[_t_2 + 15] = _nq_0;
        e.mem[_t_2 + 16] = _pq_0;
        e.mem[_t_0 + 2] = term_tsk(FID_pf_core_par_pass, _t_2);
        return term_tsk(FID_pf_core_par_pass_j0, _t_0);
      }
      WL_ROOM(18);
      STK(0) = _f_5;
      STK(1) = _mode_0;
      STK(2) = _c_0;
      STK(3) = _c_1;
      STK(4) = _c_2;
      STK(5) = _c_3;
      STK(6) = _c_4;
      STK(7) = _c_5;
      STK(8) = _c_6;
      STK(9) = _c_7;
      STK(10) = _c_8;
      STK(11) = _c_9;
      STK(12) = _c_10;
      STK(13) = _c_11;
      STK(14) = _c_12;
      STK(15) = _nq_0;
      STK(16) = _pq_0;
      STK(17) = FID_pf_core_par_pass_k1;
      WL_PUSHN(18);
      r0 = _f_4;
      r1 = _mode_0;
      r2 = _c_0;
      r3 = _c_1;
      r4 = _c_2;
      r5 = _c_3;
      r6 = _c_4;
      r7 = _c_5;
      r8 = _c_6;
      r9 = _c_7;
      r10 = _c_8;
      r11 = _c_9;
      r12 = _c_10;
      r13 = _c_11;
      r14 = _c_12;
      r15 = _nq_0;
      r16 = _pq_0;
      _st_0 = r0;
      _mode_0 = r1;
      _c_0 = r2;
      _c_1 = r3;
      _c_2 = r4;
      _c_3 = r5;
      _c_4 = r6;
      _c_5 = r7;
      _c_6 = r8;
      _c_7 = r9;
      _c_8 = r10;
      _c_9 = r11;
      _c_10 = r12;
      _c_11 = r13;
      _c_12 = r14;
      _nq_0 = r15;
      _pq_0 = r16;
      WL_AGAIN(FID_pf_core_par_pass);
    }
    WL_SPUN
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_core_par_pass_k1)
    Term _f_6 = STK(-17);
    u32 _mode_1 = STK(-16);
    u32 _c_13 = STK(-15);
    u32 _c_14 = STK(-14);
    u32 _c_15 = STK(-13);
    u32 _c_16 = STK(-12);
    u32 _c_17 = STK(-11);
    u32 _c_18 = STK(-10);
    u32 _c_19 = STK(-9);
    u32 _c_20 = STK(-8);
    u32 _c_21 = STK(-7);
    u32 _c_22 = STK(-6);
    u32 _c_23 = STK(-5);
    u32 _c_24 = STK(-4);
    u32 _c_25 = STK(-3);
    u32 _nq_1 = STK(-2);
    u32 _pq_1 = STK(-1);
    Term _a_0 = r0;
    Term _a_1 = r1;
    WL_OPEN
    WL_ROOM(3);
    STK(0) = _a_0;
    STK(1) = _a_1;
    STK(2) = FID_pf_core_par_pass_k2;
    WL_PUSHN(3);
    if (!DEVICE && !seq && fid_nofk(FID_pf_core_par_pass)) {
      u64 _t_3 = task_node(e, FID_pf_core_par_pass, WL_CONT, WL_IDX, 0);
      e.mem[_t_3 + 0] = _f_6;
      e.mem[_t_3 + 1] = _mode_1;
      e.mem[_t_3 + 2] = _c_13;
      e.mem[_t_3 + 3] = _c_14;
      e.mem[_t_3 + 4] = _c_15;
      e.mem[_t_3 + 5] = _c_16;
      e.mem[_t_3 + 6] = _c_17;
      e.mem[_t_3 + 7] = _c_18;
      e.mem[_t_3 + 8] = _c_19;
      e.mem[_t_3 + 9] = _c_20;
      e.mem[_t_3 + 10] = _c_21;
      e.mem[_t_3 + 11] = _c_22;
      e.mem[_t_3 + 12] = _c_23;
      e.mem[_t_3 + 13] = _c_24;
      e.mem[_t_3 + 14] = _c_25;
      e.mem[_t_3 + 15] = _nq_1;
      e.mem[_t_3 + 16] = _pq_1;
      return term_tsk(FID_pf_core_par_pass, _t_3);
    }
    r0 = _f_6;
    r1 = _mode_1;
    r2 = _c_13;
    r3 = _c_14;
    r4 = _c_15;
    r5 = _c_16;
    r6 = _c_17;
    r7 = _c_18;
    r8 = _c_19;
    r9 = _c_20;
    r10 = _c_21;
    r11 = _c_22;
    r12 = _c_23;
    r13 = _c_24;
    r14 = _c_25;
    r15 = _nq_1;
    r16 = _pq_1;
    WL_JMP(FID_pf_core_par_pass);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_core_par_pass_k2)
    WL_POPN(19);
    Term _a_2 = STK(17);
    Term _a_3 = STK(18);
    Term _b_0 = r0;
    Term _b_1 = r1;
    WL_OPEN
    if (!DEVICE && !seq && fid_nofk(FID_pf_core_par_pass_j0)) {
      u64 _t_4 = task_node(e, FID_pf_core_par_pass_j0, WL_CONT, WL_IDX, 0);
      e.mem[_t_4 + 0] = _a_2;
      e.mem[_t_4 + 1] = _a_3;
      e.mem[_t_4 + 2] = _b_0;
      e.mem[_t_4 + 3] = _b_1;
      return term_tsk(FID_pf_core_par_pass_j0, _t_4);
    }
    r0 = _a_2;
    r1 = _a_3;
    r2 = _b_0;
    r3 = _b_1;
    WL_JMP(FID_pf_core_par_pass_j0);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_core_par_pass_j0)
    Term _a_4 = r0;
    Term _a_5 = r1;
    Term _b_2 = r2;
    Term _b_3 = r3;
    WL_OPEN
    Term _o_1[2];
    if (spin_pf_core_pr_join(e, _o_1, _a_4, _a_5, _b_2, _b_3) == 0) {
      return 0;
    }
    r0 = _o_1[0];
    r1 = _o_1[1];
    WL_RETN(2);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_batch_loop)
    Term _fuel_0 = r0;
    Term _st_0 = r1;
    u32 _b0_0 = r2;
    u32 _r_0 = r3;
    u32 _r_1 = r4;
    u32 _r_2 = r5;
    u32 _r_3 = r6;
    u32 _r_4 = r7;
    u32 _r_5 = r8;
    u32 _r_6 = r9;
    u32 _r_7 = r10;
    u32 _r_8 = r11;
    u32 _r_9 = r12;
    u32 _r_10 = r13;
    u32 _r_11 = r14;
    u32 _r_12 = r15;
    u32 _r_13 = r16;
    u32 _r_14 = r17;
    u32 _r_15 = r18;
    u32 _r_16 = r19;
    u32 _r_17 = r20;
    u32 _r_18 = r21;
    u32 _r_19 = r22;
    u32 _r_20 = r23;
    u32 _r_21 = r24;
    u32 _r_22 = r25;
    u32 _r_23 = r26;
    u32 _tm_0 = r27;
    Term _w_0 = r28;
    Term _w_1 = r29;
    Term _w_2 = r30;
    WL_OPEN
    if (_fuel_0 == 0) {
      term_sink(e, _st_0);
      u64 _nd_0 = heap_alloc(e, 2);
      e.mem[_nd_0 + 0] = _w_0;
      e.mem[_nd_0 + 1] = _w_1;
      e.mem[_nd_0 + 2] = _w_2;
      r0 = term_clo(FID_batch_loop_c0, _nd_0);
      WL_RETN(1);
    } else {
      Term _p_0 = (_fuel_0 - 1);
      Term _o_0[1];
      if (spin_U32_min(e, _o_0, _r_16, U32_BIN(_b0_0, +, _r_23)) == 0) {
        return 0;
      }
      Term _o_1[1];
      if (spin_pf_core_shl(e, _o_1, 1ull, _r_15) == 0) {
        return 0;
      }
      Term _o_2[5];
      if (spin_pf_core_rb_make(e, _o_2, _b0_0, (u32)_o_0[0], _r_16, (u32)_o_1[0]) == 0) {
        return 0;
      }
      if (seq) {
        WL_ROOM(37);
        STK(0) = _p_0;
        STK(1) = _st_0;
        STK(2) = _r_0;
        STK(3) = _r_1;
        STK(4) = _r_2;
        STK(5) = _r_3;
        STK(6) = _r_4;
        STK(7) = _r_5;
        STK(8) = _r_6;
        STK(9) = _r_7;
        STK(10) = _r_8;
        STK(11) = _r_9;
        STK(12) = _r_10;
        STK(13) = _r_11;
        STK(14) = _r_12;
        STK(15) = _r_13;
        STK(16) = _r_14;
        STK(17) = _r_15;
        STK(18) = _r_16;
        STK(19) = _r_17;
        STK(20) = _r_18;
        STK(21) = _r_19;
        STK(22) = _r_20;
        STK(23) = _r_21;
        STK(24) = _r_22;
        STK(25) = _r_23;
        STK(26) = _tm_0;
        STK(27) = _w_0;
        STK(28) = _w_1;
        STK(29) = _w_2;
        STK(30) = (u32)_o_0[0];
        STK(31) = (u32)_o_2[0];
        STK(32) = (u32)_o_2[1];
        STK(33) = (u32)_o_2[2];
        STK(34) = (u32)_o_2[3];
        STK(35) = (u32)_o_2[4];
        STK(36) = FID_batch_loop_k2;
        WL_PUSHN(37);
      } else {
        u64 _t_1 = task_node(e, FID_batch_loop_k2, WL_CONT, WL_IDX, 1);
        e.mem[_t_1 + 0] = _p_0;
        e.mem[_t_1 + 1] = _st_0;
        e.mem[_t_1 + 2] = _r_0;
        e.mem[_t_1 + 3] = _r_1;
        e.mem[_t_1 + 4] = _r_2;
        e.mem[_t_1 + 5] = _r_3;
        e.mem[_t_1 + 6] = _r_4;
        e.mem[_t_1 + 7] = _r_5;
        e.mem[_t_1 + 8] = _r_6;
        e.mem[_t_1 + 9] = _r_7;
        e.mem[_t_1 + 10] = _r_8;
        e.mem[_t_1 + 11] = _r_9;
        e.mem[_t_1 + 12] = _r_10;
        e.mem[_t_1 + 13] = _r_11;
        e.mem[_t_1 + 14] = _r_12;
        e.mem[_t_1 + 15] = _r_13;
        e.mem[_t_1 + 16] = _r_14;
        e.mem[_t_1 + 17] = _r_15;
        e.mem[_t_1 + 18] = _r_16;
        e.mem[_t_1 + 19] = _r_17;
        e.mem[_t_1 + 20] = _r_18;
        e.mem[_t_1 + 21] = _r_19;
        e.mem[_t_1 + 22] = _r_20;
        e.mem[_t_1 + 23] = _r_21;
        e.mem[_t_1 + 24] = _r_22;
        e.mem[_t_1 + 25] = _r_23;
        e.mem[_t_1 + 26] = _tm_0;
        e.mem[_t_1 + 27] = _w_0;
        e.mem[_t_1 + 28] = _w_1;
        e.mem[_t_1 + 29] = _w_2;
        e.mem[_t_1 + 30] = (u32)_o_0[0];
        e.mem[_t_1 + 31] = (u32)_o_2[0];
        e.mem[_t_1 + 32] = (u32)_o_2[1];
        e.mem[_t_1 + 33] = (u32)_o_2[2];
        e.mem[_t_1 + 34] = (u32)_o_2[3];
        e.mem[_t_1 + 35] = (u32)_o_2[4];
        WL_CONT = term_tsk(FID_batch_loop_k2, _t_1);
        WL_IDX = 36;
      }
      if (!DEVICE && !seq && fid_nofk(FID_pf_core_dt_build)) {
        u64 _t_2 = task_node(e, FID_pf_core_dt_build, WL_CONT, WL_IDX, 0);
        e.mem[_t_2 + 0] = ((u64)(_r_15));
        e.mem[_t_2 + 1] = 0ull;
        e.mem[_t_2 + 2] = (u32)_o_2[0];
        e.mem[_t_2 + 3] = (u32)_o_2[1];
        e.mem[_t_2 + 4] = (u32)_o_2[2];
        e.mem[_t_2 + 5] = (u32)_o_2[3];
        e.mem[_t_2 + 6] = (u32)_o_2[4];
        return term_tsk(FID_pf_core_dt_build, _t_2);
      }
      r0 = ((u64)(_r_15));
      r1 = 0ull;
      r2 = (u32)_o_2[0];
      r3 = (u32)_o_2[1];
      r4 = (u32)_o_2[2];
      r5 = (u32)_o_2[3];
      r6 = (u32)_o_2[4];
      WL_JMP(FID_pf_core_dt_build);
    }
  }}
#endif

#if !DEVICE
  WL_CASE(FID_batch_loop_c0)
    Term _w_3 = r0;
    Term _w_4 = r1;
    Term _w_5 = r2;
    Term _x_0 = r3;
    WL_OPEN
    u64 _nd_1 = heap_alloc(e, 2);
    e.mem[_nd_1 + 0] = _w_3;
    e.mem[_nd_1 + 1] = _w_4;
    e.mem[_nd_1 + 2] = _w_5;
    if (!DEVICE && !seq && fid_nofk(FID_IO_pure)) {
      u64 _t_0 = task_node(e, FID_IO_pure, WL_CONT, WL_IDX, 0);
      e.mem[_t_0 + 0] = term_ctr(CID_WA, _nd_1);
      e.mem[_t_0 + 1] = _x_0;
      return term_tsk(FID_IO_pure, _t_0);
    }
    r0 = term_ctr(CID_WA, _nd_1);
    r1 = _x_0;
    WL_JMP(FID_IO_pure);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_batch_loop_k2)
    WL_POPN(36);
    Term _p_1 = STK(0);
    Term _st_1 = STK(1);
    u32 _r_24 = STK(2);
    u32 _r_25 = STK(3);
    u32 _r_26 = STK(4);
    u32 _r_27 = STK(5);
    u32 _r_28 = STK(6);
    u32 _r_29 = STK(7);
    u32 _r_30 = STK(8);
    u32 _r_31 = STK(9);
    u32 _r_32 = STK(10);
    u32 _r_33 = STK(11);
    u32 _r_34 = STK(12);
    u32 _r_35 = STK(13);
    u32 _r_36 = STK(14);
    u32 _r_37 = STK(15);
    u32 _r_38 = STK(16);
    u32 _r_39 = STK(17);
    u32 _r_40 = STK(18);
    u32 _r_41 = STK(19);
    u32 _r_42 = STK(20);
    u32 _r_43 = STK(21);
    u32 _r_44 = STK(22);
    u32 _r_45 = STK(23);
    u32 _r_46 = STK(24);
    u32 _r_47 = STK(25);
    u32 _tm_1 = STK(26);
    Term _w_6 = STK(27);
    Term _w_7 = STK(28);
    Term _w_8 = STK(29);
    u32 _o_3 = STK(30);
    u32 _o_4 = STK(31);
    u32 _o_5 = STK(32);
    u32 _o_6 = STK(33);
    u32 _o_7 = STK(34);
    u32 _o_8 = STK(35);
    Term _h_0 = r0;
    WL_OPEN
    Term _o_9[1];
    if (spin_pf_core_shl(e, _o_9, 1ull, _r_37) == 0) {
      return 0;
    }
    Term _o_10[1];
    if (spin_pf_core_arr_new(e, _o_10, _r_40) == 0) {
      return 0;
    }
    if (seq) {
      WL_ROOM(31);
      STK(0) = _p_1;
      STK(1) = _r_24;
      STK(2) = _r_25;
      STK(3) = _r_26;
      STK(4) = _r_27;
      STK(5) = _r_28;
      STK(6) = _r_29;
      STK(7) = _r_30;
      STK(8) = _r_31;
      STK(9) = _r_32;
      STK(10) = _r_33;
      STK(11) = _r_34;
      STK(12) = _r_35;
      STK(13) = _r_36;
      STK(14) = _r_37;
      STK(15) = _r_38;
      STK(16) = _r_39;
      STK(17) = _r_40;
      STK(18) = _r_41;
      STK(19) = _r_42;
      STK(20) = _r_43;
      STK(21) = _r_44;
      STK(22) = _r_45;
      STK(23) = _r_46;
      STK(24) = _r_47;
      STK(25) = _tm_1;
      STK(26) = _w_6;
      STK(27) = _w_7;
      STK(28) = _w_8;
      STK(29) = _o_3;
      STK(30) = FID_batch_loop_k4;
      WL_PUSHN(31);
    } else {
      u64 _t_3 = task_node(e, FID_batch_loop_k4, WL_CONT, WL_IDX, 1);
      e.mem[_t_3 + 0] = _p_1;
      e.mem[_t_3 + 1] = _r_24;
      e.mem[_t_3 + 2] = _r_25;
      e.mem[_t_3 + 3] = _r_26;
      e.mem[_t_3 + 4] = _r_27;
      e.mem[_t_3 + 5] = _r_28;
      e.mem[_t_3 + 6] = _r_29;
      e.mem[_t_3 + 7] = _r_30;
      e.mem[_t_3 + 8] = _r_31;
      e.mem[_t_3 + 9] = _r_32;
      e.mem[_t_3 + 10] = _r_33;
      e.mem[_t_3 + 11] = _r_34;
      e.mem[_t_3 + 12] = _r_35;
      e.mem[_t_3 + 13] = _r_36;
      e.mem[_t_3 + 14] = _r_37;
      e.mem[_t_3 + 15] = _r_38;
      e.mem[_t_3 + 16] = _r_39;
      e.mem[_t_3 + 17] = _r_40;
      e.mem[_t_3 + 18] = _r_41;
      e.mem[_t_3 + 19] = _r_42;
      e.mem[_t_3 + 20] = _r_43;
      e.mem[_t_3 + 21] = _r_44;
      e.mem[_t_3 + 22] = _r_45;
      e.mem[_t_3 + 23] = _r_46;
      e.mem[_t_3 + 24] = _r_47;
      e.mem[_t_3 + 25] = _tm_1;
      e.mem[_t_3 + 26] = _w_6;
      e.mem[_t_3 + 27] = _w_7;
      e.mem[_t_3 + 28] = _w_8;
      e.mem[_t_3 + 29] = _o_3;
      WL_CONT = term_tsk(FID_batch_loop_k4, _t_3);
      WL_IDX = 30;
    }
    if (!DEVICE && !seq && fid_nofk(FID_pass_io)) {
      u64 _t_4 = task_node(e, FID_pass_io, WL_CONT, WL_IDX, 0);
      e.mem[_t_4 + 0] = ((u64)((u32)_o_9[0]));
      e.mem[_t_4 + 1] = _r_24;
      e.mem[_t_4 + 2] = _r_25;
      e.mem[_t_4 + 3] = _r_26;
      e.mem[_t_4 + 4] = _r_27;
      e.mem[_t_4 + 5] = _r_28;
      e.mem[_t_4 + 6] = _r_29;
      e.mem[_t_4 + 7] = _r_30;
      e.mem[_t_4 + 8] = _r_31;
      e.mem[_t_4 + 9] = _r_32;
      e.mem[_t_4 + 10] = _r_33;
      e.mem[_t_4 + 11] = _r_34;
      e.mem[_t_4 + 12] = _r_35;
      e.mem[_t_4 + 13] = _r_36;
      e.mem[_t_4 + 14] = _r_37;
      e.mem[_t_4 + 15] = _r_38;
      e.mem[_t_4 + 16] = _r_39;
      e.mem[_t_4 + 17] = _r_40;
      e.mem[_t_4 + 18] = _o_4;
      e.mem[_t_4 + 19] = _o_5;
      e.mem[_t_4 + 20] = _o_6;
      e.mem[_t_4 + 21] = _o_7;
      e.mem[_t_4 + 22] = _o_8;
      e.mem[_t_4 + 23] = _tm_1;
      e.mem[_t_4 + 24] = _st_1;
      e.mem[_t_4 + 25] = _o_10[0];
      e.mem[_t_4 + 26] = _h_0;
      e.mem[_t_4 + 27] = 0ull;
      return term_tsk(FID_pass_io, _t_4);
    }
    r0 = ((u64)((u32)_o_9[0]));
    r1 = _r_24;
    r2 = _r_25;
    r3 = _r_26;
    r4 = _r_27;
    r5 = _r_28;
    r6 = _r_29;
    r7 = _r_30;
    r8 = _r_31;
    r9 = _r_32;
    r10 = _r_33;
    r11 = _r_34;
    r12 = _r_35;
    r13 = _r_36;
    r14 = _r_37;
    r15 = _r_38;
    r16 = _r_39;
    r17 = _r_40;
    r18 = _o_4;
    r19 = _o_5;
    r20 = _o_6;
    r21 = _o_7;
    r22 = _o_8;
    r23 = _tm_1;
    r24 = _st_1;
    r25 = _o_10[0];
    r26 = _h_0;
    r27 = 0ull;
    WL_JMP(FID_pass_io);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_batch_loop_k4)
    WL_POPN(30);
    Term _p_2 = STK(0);
    u32 _r_48 = STK(1);
    u32 _r_49 = STK(2);
    u32 _r_50 = STK(3);
    u32 _r_51 = STK(4);
    u32 _r_52 = STK(5);
    u32 _r_53 = STK(6);
    u32 _r_54 = STK(7);
    u32 _r_55 = STK(8);
    u32 _r_56 = STK(9);
    u32 _r_57 = STK(10);
    u32 _r_58 = STK(11);
    u32 _r_59 = STK(12);
    u32 _r_60 = STK(13);
    u32 _r_61 = STK(14);
    u32 _r_62 = STK(15);
    u32 _r_63 = STK(16);
    u32 _r_64 = STK(17);
    u32 _r_65 = STK(18);
    u32 _r_66 = STK(19);
    u32 _r_67 = STK(20);
    u32 _r_68 = STK(21);
    u32 _r_69 = STK(22);
    u32 _r_70 = STK(23);
    u32 _r_71 = STK(24);
    u32 _tm_2 = STK(25);
    Term _w_9 = STK(26);
    Term _w_10 = STK(27);
    Term _w_11 = STK(28);
    u32 _o_11 = STK(29);
    Term _h_1 = r0;
    WL_OPEN
    u64 _nd_2 = heap_alloc(e, 5);
    e.mem[_nd_2 + 0] = _p_2;
    e.mem[_nd_2 + 1] = _r_48;
    e.mem[_nd_2 + 2] = _r_49;
    e.mem[_nd_2 + 3] = _r_50;
    e.mem[_nd_2 + 4] = _r_51;
    e.mem[_nd_2 + 5] = _r_52;
    e.mem[_nd_2 + 6] = _r_53;
    e.mem[_nd_2 + 7] = _r_54;
    e.mem[_nd_2 + 8] = _r_55;
    e.mem[_nd_2 + 9] = _r_56;
    e.mem[_nd_2 + 10] = _r_57;
    e.mem[_nd_2 + 11] = _r_58;
    e.mem[_nd_2 + 12] = _r_59;
    e.mem[_nd_2 + 13] = _r_60;
    e.mem[_nd_2 + 14] = _r_61;
    e.mem[_nd_2 + 15] = _r_62;
    e.mem[_nd_2 + 16] = _r_63;
    e.mem[_nd_2 + 17] = _r_64;
    e.mem[_nd_2 + 18] = _r_65;
    e.mem[_nd_2 + 19] = _r_66;
    e.mem[_nd_2 + 20] = _r_67;
    e.mem[_nd_2 + 21] = _r_68;
    e.mem[_nd_2 + 22] = _r_69;
    e.mem[_nd_2 + 23] = _r_70;
    e.mem[_nd_2 + 24] = _r_71;
    e.mem[_nd_2 + 25] = _tm_2;
    e.mem[_nd_2 + 26] = _w_9;
    e.mem[_nd_2 + 27] = _w_10;
    e.mem[_nd_2 + 28] = _w_11;
    e.mem[_nd_2 + 29] = _o_11;
    e.mem[_nd_2 + 30] = _h_1;
    r0 = term_clo(FID_batch_loop_c5, _nd_2);
    WL_RETN(1);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_batch_loop_c5)
    Term _p_3 = r0;
    u32 _r_72 = r1;
    u32 _r_73 = r2;
    u32 _r_74 = r3;
    u32 _r_75 = r4;
    u32 _r_76 = r5;
    u32 _r_77 = r6;
    u32 _r_78 = r7;
    u32 _r_79 = r8;
    u32 _r_80 = r9;
    u32 _r_81 = r10;
    u32 _r_82 = r11;
    u32 _r_83 = r12;
    u32 _r_84 = r13;
    u32 _r_85 = r14;
    u32 _r_86 = r15;
    u32 _r_87 = r16;
    u32 _r_88 = r17;
    u32 _r_89 = r18;
    u32 _r_90 = r19;
    u32 _r_91 = r20;
    u32 _r_92 = r21;
    u32 _r_93 = r22;
    u32 _r_94 = r23;
    u32 _r_95 = r24;
    u32 _tm_3 = r25;
    Term _w_12 = r26;
    Term _w_13 = r27;
    Term _w_14 = r28;
    u32 _o_12 = r29;
    Term _h_2 = r30;
    Term _x_1 = r31;
    WL_OPEN
    u64 _nd_3 = heap_alloc(e, 5);
    e.mem[_nd_3 + 0] = _p_3;
    e.mem[_nd_3 + 1] = _r_72;
    e.mem[_nd_3 + 2] = _r_73;
    e.mem[_nd_3 + 3] = _r_74;
    e.mem[_nd_3 + 4] = _r_75;
    e.mem[_nd_3 + 5] = _r_76;
    e.mem[_nd_3 + 6] = _r_77;
    e.mem[_nd_3 + 7] = _r_78;
    e.mem[_nd_3 + 8] = _r_79;
    e.mem[_nd_3 + 9] = _r_80;
    e.mem[_nd_3 + 10] = _r_81;
    e.mem[_nd_3 + 11] = _r_82;
    e.mem[_nd_3 + 12] = _r_83;
    e.mem[_nd_3 + 13] = _r_84;
    e.mem[_nd_3 + 14] = _r_85;
    e.mem[_nd_3 + 15] = _r_86;
    e.mem[_nd_3 + 16] = _r_87;
    e.mem[_nd_3 + 17] = _r_88;
    e.mem[_nd_3 + 18] = _r_89;
    e.mem[_nd_3 + 19] = _r_90;
    e.mem[_nd_3 + 20] = _r_91;
    e.mem[_nd_3 + 21] = _r_92;
    e.mem[_nd_3 + 22] = _r_93;
    e.mem[_nd_3 + 23] = _r_94;
    e.mem[_nd_3 + 24] = _r_95;
    e.mem[_nd_3 + 25] = _tm_3;
    e.mem[_nd_3 + 26] = _w_12;
    e.mem[_nd_3 + 27] = _w_13;
    e.mem[_nd_3 + 28] = _w_14;
    e.mem[_nd_3 + 29] = _o_12;
    if (!DEVICE && !seq && fid_nofk(FID_IO_bind)) {
      u64 _t_28 = task_node(e, FID_IO_bind, WL_CONT, WL_IDX, 0);
      e.mem[_t_28 + 0] = _h_2;
      e.mem[_t_28 + 1] = term_clo(FID_batch_loop_c6, _nd_3);
      e.mem[_t_28 + 2] = _x_1;
      return term_tsk(FID_IO_bind, _t_28);
    }
    r0 = _h_2;
    r1 = term_clo(FID_batch_loop_c6, _nd_3);
    r2 = _x_1;
    WL_JMP(FID_IO_bind);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_batch_loop_c6)
    Term _p_4 = r0;
    u32 _r_96 = r1;
    u32 _r_97 = r2;
    u32 _r_98 = r3;
    u32 _r_99 = r4;
    u32 _r_100 = r5;
    u32 _r_101 = r6;
    u32 _r_102 = r7;
    u32 _r_103 = r8;
    u32 _r_104 = r9;
    u32 _r_105 = r10;
    u32 _r_106 = r11;
    u32 _r_107 = r12;
    u32 _r_108 = r13;
    u32 _r_109 = r14;
    u32 _r_110 = r15;
    u32 _r_111 = r16;
    u32 _r_112 = r17;
    u32 _r_113 = r18;
    u32 _r_114 = r19;
    u32 _r_115 = r20;
    u32 _r_116 = r21;
    u32 _r_117 = r22;
    u32 _r_118 = r23;
    u32 _r_119 = r24;
    u32 _tm_4 = r25;
    Term _w_15 = r26;
    Term _w_16 = r27;
    Term _w_17 = r28;
    u32 _o_13 = r29;
    Term _x_2 = r30;
    WL_OPEN
    u64 _sp_0 = term_loc(_x_2);
    Term _f_0 = e.mem[_sp_0 + 0];
    Term _f_1 = e.mem[_sp_0 + 1];
    Term _f_2 = e.mem[_sp_0 + 2];
    u32 _f_3 = e.mem[_sp_0 + 3];
    heap_free(e, 2, _sp_0);
    u64 _nd_4 = heap_alloc(e, 6);
    e.mem[_nd_4 + 0] = _p_4;
    e.mem[_nd_4 + 1] = _r_96;
    e.mem[_nd_4 + 2] = _r_97;
    e.mem[_nd_4 + 3] = _r_98;
    e.mem[_nd_4 + 4] = _r_99;
    e.mem[_nd_4 + 5] = _r_100;
    e.mem[_nd_4 + 6] = _r_101;
    e.mem[_nd_4 + 7] = _r_102;
    e.mem[_nd_4 + 8] = _r_103;
    e.mem[_nd_4 + 9] = _r_104;
    e.mem[_nd_4 + 10] = _r_105;
    e.mem[_nd_4 + 11] = _r_106;
    e.mem[_nd_4 + 12] = _r_107;
    e.mem[_nd_4 + 13] = _r_108;
    e.mem[_nd_4 + 14] = _r_109;
    e.mem[_nd_4 + 15] = _r_110;
    e.mem[_nd_4 + 16] = _r_111;
    e.mem[_nd_4 + 17] = _r_112;
    e.mem[_nd_4 + 18] = _r_113;
    e.mem[_nd_4 + 19] = _r_114;
    e.mem[_nd_4 + 20] = _r_115;
    e.mem[_nd_4 + 21] = _r_116;
    e.mem[_nd_4 + 22] = _r_117;
    e.mem[_nd_4 + 23] = _r_118;
    e.mem[_nd_4 + 24] = _r_119;
    e.mem[_nd_4 + 25] = _tm_4;
    e.mem[_nd_4 + 26] = _w_15;
    e.mem[_nd_4 + 27] = _w_16;
    e.mem[_nd_4 + 28] = _w_17;
    e.mem[_nd_4 + 29] = _o_13;
    e.mem[_nd_4 + 30] = _f_0;
    e.mem[_nd_4 + 31] = _f_1;
    e.mem[_nd_4 + 32] = _f_2;
    e.mem[_nd_4 + 33] = _f_3;
    r0 = term_clo(FID_batch_loop_c7, _nd_4);
    WL_RETN(1);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_batch_loop_c7)
    Term _p_5 = r0;
    u32 _r_120 = r1;
    u32 _r_121 = r2;
    u32 _r_122 = r3;
    u32 _r_123 = r4;
    u32 _r_124 = r5;
    u32 _r_125 = r6;
    u32 _r_126 = r7;
    u32 _r_127 = r8;
    u32 _r_128 = r9;
    u32 _r_129 = r10;
    u32 _r_130 = r11;
    u32 _r_131 = r12;
    u32 _r_132 = r13;
    u32 _r_133 = r14;
    u32 _r_134 = r15;
    u32 _r_135 = r16;
    u32 _r_136 = r17;
    u32 _r_137 = r18;
    u32 _r_138 = r19;
    u32 _r_139 = r20;
    u32 _r_140 = r21;
    u32 _r_141 = r22;
    u32 _r_142 = r23;
    u32 _r_143 = r24;
    u32 _tm_5 = r25;
    Term _w_18 = r26;
    Term _w_19 = r27;
    Term _w_20 = r28;
    u32 _o_14 = r29;
    Term _f_4 = r30;
    Term _f_5 = r31;
    Term _f_6 = r32;
    u32 _f_7 = r33;
    Term _x_3 = r34;
    WL_OPEN
    u64 _nd_5 = heap_alloc(e, 6);
    e.mem[_nd_5 + 0] = _p_5;
    e.mem[_nd_5 + 1] = _r_120;
    e.mem[_nd_5 + 2] = _r_121;
    e.mem[_nd_5 + 3] = _r_122;
    e.mem[_nd_5 + 4] = _r_123;
    e.mem[_nd_5 + 5] = _r_124;
    e.mem[_nd_5 + 6] = _r_125;
    e.mem[_nd_5 + 7] = _r_126;
    e.mem[_nd_5 + 8] = _r_127;
    e.mem[_nd_5 + 9] = _r_128;
    e.mem[_nd_5 + 10] = _r_129;
    e.mem[_nd_5 + 11] = _r_130;
    e.mem[_nd_5 + 12] = _r_131;
    e.mem[_nd_5 + 13] = _r_132;
    e.mem[_nd_5 + 14] = _r_133;
    e.mem[_nd_5 + 15] = _r_134;
    e.mem[_nd_5 + 16] = _r_135;
    e.mem[_nd_5 + 17] = _r_136;
    e.mem[_nd_5 + 18] = _r_137;
    e.mem[_nd_5 + 19] = _r_138;
    e.mem[_nd_5 + 20] = _r_139;
    e.mem[_nd_5 + 21] = _r_140;
    e.mem[_nd_5 + 22] = _r_141;
    e.mem[_nd_5 + 23] = _r_142;
    e.mem[_nd_5 + 24] = _r_143;
    e.mem[_nd_5 + 25] = _tm_5;
    e.mem[_nd_5 + 26] = _w_18;
    e.mem[_nd_5 + 27] = _w_19;
    e.mem[_nd_5 + 28] = _w_20;
    e.mem[_nd_5 + 29] = _o_14;
    e.mem[_nd_5 + 30] = _f_4;
    e.mem[_nd_5 + 31] = _f_5;
    e.mem[_nd_5 + 32] = _f_6;
    e.mem[_nd_5 + 33] = _f_7;
    if (!DEVICE && !seq && fid_nofk(FID_IO_bind)) {
      u64 _t_27 = task_node(e, FID_IO_bind, WL_CONT, WL_IDX, 0);
      e.mem[_t_27 + 0] = term_clo(FID_IO_now, 0);
      e.mem[_t_27 + 1] = term_clo(FID_batch_loop_c8, _nd_5);
      e.mem[_t_27 + 2] = _x_3;
      return term_tsk(FID_IO_bind, _t_27);
    }
    r0 = term_clo(FID_IO_now, 0);
    r1 = term_clo(FID_batch_loop_c8, _nd_5);
    r2 = _x_3;
    WL_JMP(FID_IO_bind);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_batch_loop_c8)
    Term _p_6 = r0;
    u32 _r_144 = r1;
    u32 _r_145 = r2;
    u32 _r_146 = r3;
    u32 _r_147 = r4;
    u32 _r_148 = r5;
    u32 _r_149 = r6;
    u32 _r_150 = r7;
    u32 _r_151 = r8;
    u32 _r_152 = r9;
    u32 _r_153 = r10;
    u32 _r_154 = r11;
    u32 _r_155 = r12;
    u32 _r_156 = r13;
    u32 _r_157 = r14;
    u32 _r_158 = r15;
    u32 _r_159 = r16;
    u32 _r_160 = r17;
    u32 _r_161 = r18;
    u32 _r_162 = r19;
    u32 _r_163 = r20;
    u32 _r_164 = r21;
    u32 _r_165 = r22;
    u32 _r_166 = r23;
    u32 _r_167 = r24;
    u32 _tm_6 = r25;
    Term _w_21 = r26;
    Term _w_22 = r27;
    Term _w_23 = r28;
    u32 _o_15 = r29;
    Term _f_8 = r30;
    Term _f_9 = r31;
    Term _f_10 = r32;
    u32 _f_11 = r33;
    Term _x_4 = r34;
    WL_OPEN
    if (seq) {
      WL_ROOM(32);
      STK(0) = _p_6;
      STK(1) = _r_144;
      STK(2) = _r_145;
      STK(3) = _r_146;
      STK(4) = _r_147;
      STK(5) = _r_148;
      STK(6) = _r_149;
      STK(7) = _r_150;
      STK(8) = _r_151;
      STK(9) = _r_152;
      STK(10) = _r_153;
      STK(11) = _r_154;
      STK(12) = _r_155;
      STK(13) = _r_156;
      STK(14) = _r_157;
      STK(15) = _r_158;
      STK(16) = _r_159;
      STK(17) = _r_160;
      STK(18) = _r_161;
      STK(19) = _r_162;
      STK(20) = _r_163;
      STK(21) = _r_164;
      STK(22) = _r_165;
      STK(23) = _r_166;
      STK(24) = _r_167;
      STK(25) = _tm_6;
      STK(26) = _w_21;
      STK(27) = _w_22;
      STK(28) = _w_23;
      STK(29) = _o_15;
      STK(30) = _x_4;
      STK(31) = FID_batch_loop_k10;
      WL_PUSHN(32);
    } else {
      u64 _t_5 = task_node(e, FID_batch_loop_k10, WL_CONT, WL_IDX, 1);
      e.mem[_t_5 + 0] = _p_6;
      e.mem[_t_5 + 1] = _r_144;
      e.mem[_t_5 + 2] = _r_145;
      e.mem[_t_5 + 3] = _r_146;
      e.mem[_t_5 + 4] = _r_147;
      e.mem[_t_5 + 5] = _r_148;
      e.mem[_t_5 + 6] = _r_149;
      e.mem[_t_5 + 7] = _r_150;
      e.mem[_t_5 + 8] = _r_151;
      e.mem[_t_5 + 9] = _r_152;
      e.mem[_t_5 + 10] = _r_153;
      e.mem[_t_5 + 11] = _r_154;
      e.mem[_t_5 + 12] = _r_155;
      e.mem[_t_5 + 13] = _r_156;
      e.mem[_t_5 + 14] = _r_157;
      e.mem[_t_5 + 15] = _r_158;
      e.mem[_t_5 + 16] = _r_159;
      e.mem[_t_5 + 17] = _r_160;
      e.mem[_t_5 + 18] = _r_161;
      e.mem[_t_5 + 19] = _r_162;
      e.mem[_t_5 + 20] = _r_163;
      e.mem[_t_5 + 21] = _r_164;
      e.mem[_t_5 + 22] = _r_165;
      e.mem[_t_5 + 23] = _r_166;
      e.mem[_t_5 + 24] = _r_167;
      e.mem[_t_5 + 25] = _tm_6;
      e.mem[_t_5 + 26] = _w_21;
      e.mem[_t_5 + 27] = _w_22;
      e.mem[_t_5 + 28] = _w_23;
      e.mem[_t_5 + 29] = _o_15;
      e.mem[_t_5 + 30] = _x_4;
      WL_CONT = term_tsk(FID_batch_loop_k10, _t_5);
      WL_IDX = 31;
    }
    if (!DEVICE && !seq && fid_nofk(FID_pf_core_br_fin)) {
      u64 _t_6 = task_node(e, FID_pf_core_br_fin, WL_CONT, WL_IDX, 0);
      e.mem[_t_6 + 0] = _r_157;
      e.mem[_t_6 + 1] = _r_158;
      e.mem[_t_6 + 2] = _r_159;
      e.mem[_t_6 + 3] = _r_160;
      e.mem[_t_6 + 4] = _r_161;
      e.mem[_t_6 + 5] = _r_162;
      e.mem[_t_6 + 6] = _r_163;
      e.mem[_t_6 + 7] = _r_164;
      e.mem[_t_6 + 8] = _r_165;
      e.mem[_t_6 + 9] = _r_166;
      e.mem[_t_6 + 10] = _f_8;
      e.mem[_t_6 + 11] = _f_9;
      e.mem[_t_6 + 12] = _f_10;
      e.mem[_t_6 + 13] = _f_11;
      return term_tsk(FID_pf_core_br_fin, _t_6);
    }
    r0 = _r_157;
    r1 = _r_158;
    r2 = _r_159;
    r3 = _r_160;
    r4 = _r_161;
    r5 = _r_162;
    r6 = _r_163;
    r7 = _r_164;
    r8 = _r_165;
    r9 = _r_166;
    r10 = _f_8;
    r11 = _f_9;
    r12 = _f_10;
    r13 = _f_11;
    WL_JMP(FID_pf_core_br_fin);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_batch_loop_k10)
    WL_POPN(31);
    Term _p_7 = STK(0);
    u32 _r_168 = STK(1);
    u32 _r_169 = STK(2);
    u32 _r_170 = STK(3);
    u32 _r_171 = STK(4);
    u32 _r_172 = STK(5);
    u32 _r_173 = STK(6);
    u32 _r_174 = STK(7);
    u32 _r_175 = STK(8);
    u32 _r_176 = STK(9);
    u32 _r_177 = STK(10);
    u32 _r_178 = STK(11);
    u32 _r_179 = STK(12);
    u32 _r_180 = STK(13);
    u32 _r_181 = STK(14);
    u32 _r_182 = STK(15);
    u32 _r_183 = STK(16);
    u32 _r_184 = STK(17);
    u32 _r_185 = STK(18);
    u32 _r_186 = STK(19);
    u32 _r_187 = STK(20);
    u32 _r_188 = STK(21);
    u32 _r_189 = STK(22);
    u32 _r_190 = STK(23);
    u32 _r_191 = STK(24);
    u32 _tm_7 = STK(25);
    Term _w_24 = STK(26);
    Term _w_25 = STK(27);
    Term _w_26 = STK(28);
    u32 _o_16 = STK(29);
    Term _x_5 = STK(30);
    Term _br_0 = r0;
    Term _br_1 = r1;
    WL_OPEN
    u64 _nd_6 = heap_alloc(e, 6);
    e.mem[_nd_6 + 0] = _p_7;
    e.mem[_nd_6 + 1] = _r_168;
    e.mem[_nd_6 + 2] = _r_169;
    e.mem[_nd_6 + 3] = _r_170;
    e.mem[_nd_6 + 4] = _r_171;
    e.mem[_nd_6 + 5] = _r_172;
    e.mem[_nd_6 + 6] = _r_173;
    e.mem[_nd_6 + 7] = _r_174;
    e.mem[_nd_6 + 8] = _r_175;
    e.mem[_nd_6 + 9] = _r_176;
    e.mem[_nd_6 + 10] = _r_177;
    e.mem[_nd_6 + 11] = _r_178;
    e.mem[_nd_6 + 12] = _r_179;
    e.mem[_nd_6 + 13] = _r_180;
    e.mem[_nd_6 + 14] = _r_181;
    e.mem[_nd_6 + 15] = _r_182;
    e.mem[_nd_6 + 16] = _r_183;
    e.mem[_nd_6 + 17] = _r_184;
    e.mem[_nd_6 + 18] = _r_185;
    e.mem[_nd_6 + 19] = _r_186;
    e.mem[_nd_6 + 20] = _r_187;
    e.mem[_nd_6 + 21] = _r_188;
    e.mem[_nd_6 + 22] = _r_189;
    e.mem[_nd_6 + 23] = _r_190;
    e.mem[_nd_6 + 24] = _r_191;
    e.mem[_nd_6 + 25] = _tm_7;
    e.mem[_nd_6 + 26] = _w_24;
    e.mem[_nd_6 + 27] = _w_25;
    e.mem[_nd_6 + 28] = _w_26;
    e.mem[_nd_6 + 29] = _o_16;
    e.mem[_nd_6 + 30] = _x_5;
    e.mem[_nd_6 + 31] = _br_0;
    e.mem[_nd_6 + 32] = _br_1;
    r0 = term_clo(FID_batch_loop_c11, _nd_6);
    WL_RETN(1);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_batch_loop_c11)
    Term _p_8 = r0;
    u32 _r_192 = r1;
    u32 _r_193 = r2;
    u32 _r_194 = r3;
    u32 _r_195 = r4;
    u32 _r_196 = r5;
    u32 _r_197 = r6;
    u32 _r_198 = r7;
    u32 _r_199 = r8;
    u32 _r_200 = r9;
    u32 _r_201 = r10;
    u32 _r_202 = r11;
    u32 _r_203 = r12;
    u32 _r_204 = r13;
    u32 _r_205 = r14;
    u32 _r_206 = r15;
    u32 _r_207 = r16;
    u32 _r_208 = r17;
    u32 _r_209 = r18;
    u32 _r_210 = r19;
    u32 _r_211 = r20;
    u32 _r_212 = r21;
    u32 _r_213 = r22;
    u32 _r_214 = r23;
    u32 _r_215 = r24;
    u32 _tm_8 = r25;
    Term _w_27 = r26;
    Term _w_28 = r27;
    Term _w_29 = r28;
    u32 _o_17 = r29;
    Term _x_7 = r30;
    Term _br_2 = r31;
    Term _br_3 = r32;
    Term _x_6 = r33;
    WL_OPEN
    u64 _nd_7 = heap_alloc(e, 6);
    e.mem[_nd_7 + 0] = _p_8;
    e.mem[_nd_7 + 1] = _r_192;
    e.mem[_nd_7 + 2] = _r_193;
    e.mem[_nd_7 + 3] = _r_194;
    e.mem[_nd_7 + 4] = _r_195;
    e.mem[_nd_7 + 5] = _r_196;
    e.mem[_nd_7 + 6] = _r_197;
    e.mem[_nd_7 + 7] = _r_198;
    e.mem[_nd_7 + 8] = _r_199;
    e.mem[_nd_7 + 9] = _r_200;
    e.mem[_nd_7 + 10] = _r_201;
    e.mem[_nd_7 + 11] = _r_202;
    e.mem[_nd_7 + 12] = _r_203;
    e.mem[_nd_7 + 13] = _r_204;
    e.mem[_nd_7 + 14] = _r_205;
    e.mem[_nd_7 + 15] = _r_206;
    e.mem[_nd_7 + 16] = _r_207;
    e.mem[_nd_7 + 17] = _r_208;
    e.mem[_nd_7 + 18] = _r_209;
    e.mem[_nd_7 + 19] = _r_210;
    e.mem[_nd_7 + 20] = _r_211;
    e.mem[_nd_7 + 21] = _r_212;
    e.mem[_nd_7 + 22] = _r_213;
    e.mem[_nd_7 + 23] = _r_214;
    e.mem[_nd_7 + 24] = _r_215;
    e.mem[_nd_7 + 25] = _tm_8;
    e.mem[_nd_7 + 26] = _w_27;
    e.mem[_nd_7 + 27] = _w_28;
    e.mem[_nd_7 + 28] = _w_29;
    e.mem[_nd_7 + 29] = _o_17;
    e.mem[_nd_7 + 30] = _x_7;
    e.mem[_nd_7 + 31] = _br_2;
    e.mem[_nd_7 + 32] = _br_3;
    if (!DEVICE && !seq && fid_nofk(FID_IO_bind)) {
      u64 _t_26 = task_node(e, FID_IO_bind, WL_CONT, WL_IDX, 0);
      e.mem[_t_26 + 0] = term_clo(FID_IO_now, 0);
      e.mem[_t_26 + 1] = term_clo(FID_batch_loop_c12, _nd_7);
      e.mem[_t_26 + 2] = _x_6;
      return term_tsk(FID_IO_bind, _t_26);
    }
    r0 = term_clo(FID_IO_now, 0);
    r1 = term_clo(FID_batch_loop_c12, _nd_7);
    r2 = _x_6;
    WL_JMP(FID_IO_bind);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_batch_loop_c12)
    Term _p_9 = r0;
    u32 _r_216 = r1;
    u32 _r_217 = r2;
    u32 _r_218 = r3;
    u32 _r_219 = r4;
    u32 _r_220 = r5;
    u32 _r_221 = r6;
    u32 _r_222 = r7;
    u32 _r_223 = r8;
    u32 _r_224 = r9;
    u32 _r_225 = r10;
    u32 _r_226 = r11;
    u32 _r_227 = r12;
    u32 _r_228 = r13;
    u32 _r_229 = r14;
    u32 _r_230 = r15;
    u32 _r_231 = r16;
    u32 _r_232 = r17;
    u32 _r_233 = r18;
    u32 _r_234 = r19;
    u32 _r_235 = r20;
    u32 _r_236 = r21;
    u32 _r_237 = r22;
    u32 _r_238 = r23;
    u32 _r_239 = r24;
    u32 _tm_9 = r25;
    Term _w_30 = r26;
    Term _w_31 = r27;
    Term _w_32 = r28;
    u32 _o_18 = r29;
    Term _x_9 = r30;
    Term _br_4 = r31;
    Term _br_5 = r32;
    Term _x_8 = r33;
    WL_OPEN
    if (seq) {
      WL_ROOM(33);
      STK(0) = _p_9;
      STK(1) = _r_216;
      STK(2) = _r_217;
      STK(3) = _r_218;
      STK(4) = _r_219;
      STK(5) = _r_220;
      STK(6) = _r_221;
      STK(7) = _r_222;
      STK(8) = _r_223;
      STK(9) = _r_224;
      STK(10) = _r_225;
      STK(11) = _r_226;
      STK(12) = _r_227;
      STK(13) = _r_228;
      STK(14) = _r_229;
      STK(15) = _r_230;
      STK(16) = _r_231;
      STK(17) = _r_232;
      STK(18) = _r_233;
      STK(19) = _r_234;
      STK(20) = _r_235;
      STK(21) = _r_236;
      STK(22) = _r_237;
      STK(23) = _r_238;
      STK(24) = _r_239;
      STK(25) = _tm_9;
      STK(26) = _w_30;
      STK(27) = _w_31;
      STK(28) = _w_32;
      STK(29) = _o_18;
      STK(30) = _br_4;
      STK(31) = _br_5;
      STK(32) = FID_batch_loop_k14;
      WL_PUSHN(33);
    } else {
      u64 _t_7 = task_node(e, FID_batch_loop_k14, WL_CONT, WL_IDX, 1);
      e.mem[_t_7 + 0] = _p_9;
      e.mem[_t_7 + 1] = _r_216;
      e.mem[_t_7 + 2] = _r_217;
      e.mem[_t_7 + 3] = _r_218;
      e.mem[_t_7 + 4] = _r_219;
      e.mem[_t_7 + 5] = _r_220;
      e.mem[_t_7 + 6] = _r_221;
      e.mem[_t_7 + 7] = _r_222;
      e.mem[_t_7 + 8] = _r_223;
      e.mem[_t_7 + 9] = _r_224;
      e.mem[_t_7 + 10] = _r_225;
      e.mem[_t_7 + 11] = _r_226;
      e.mem[_t_7 + 12] = _r_227;
      e.mem[_t_7 + 13] = _r_228;
      e.mem[_t_7 + 14] = _r_229;
      e.mem[_t_7 + 15] = _r_230;
      e.mem[_t_7 + 16] = _r_231;
      e.mem[_t_7 + 17] = _r_232;
      e.mem[_t_7 + 18] = _r_233;
      e.mem[_t_7 + 19] = _r_234;
      e.mem[_t_7 + 20] = _r_235;
      e.mem[_t_7 + 21] = _r_236;
      e.mem[_t_7 + 22] = _r_237;
      e.mem[_t_7 + 23] = _r_238;
      e.mem[_t_7 + 24] = _r_239;
      e.mem[_t_7 + 25] = _tm_9;
      e.mem[_t_7 + 26] = _w_30;
      e.mem[_t_7 + 27] = _w_31;
      e.mem[_t_7 + 28] = _w_32;
      e.mem[_t_7 + 29] = _o_18;
      e.mem[_t_7 + 30] = _br_4;
      e.mem[_t_7 + 31] = _br_5;
      WL_CONT = term_tsk(FID_batch_loop_k14, _t_7);
      WL_IDX = 32;
    }
    if (!DEVICE && !seq && fid_nofk(FID_ms_since)) {
      u64 _t_8 = task_node(e, FID_ms_since, WL_CONT, WL_IDX, 0);
      e.mem[_t_8 + 0] = _x_9;
      e.mem[_t_8 + 1] = _x_8;
      return term_tsk(FID_ms_since, _t_8);
    }
    r0 = _x_9;
    r1 = _x_8;
    WL_JMP(FID_ms_since);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_batch_loop_k14)
    WL_POPN(32);
    Term _p_10 = STK(0);
    u32 _r_240 = STK(1);
    u32 _r_241 = STK(2);
    u32 _r_242 = STK(3);
    u32 _r_243 = STK(4);
    u32 _r_244 = STK(5);
    u32 _r_245 = STK(6);
    u32 _r_246 = STK(7);
    u32 _r_247 = STK(8);
    u32 _r_248 = STK(9);
    u32 _r_249 = STK(10);
    u32 _r_250 = STK(11);
    u32 _r_251 = STK(12);
    u32 _r_252 = STK(13);
    u32 _r_253 = STK(14);
    u32 _r_254 = STK(15);
    u32 _r_255 = STK(16);
    u32 _r_256 = STK(17);
    u32 _r_257 = STK(18);
    u32 _r_258 = STK(19);
    u32 _r_259 = STK(20);
    u32 _r_260 = STK(21);
    u32 _r_261 = STK(22);
    u32 _r_262 = STK(23);
    u32 _r_263 = STK(24);
    u32 _tm_10 = STK(25);
    Term _w_33 = STK(26);
    Term _w_34 = STK(27);
    Term _w_35 = STK(28);
    u32 _o_19 = STK(29);
    Term _br_6 = STK(30);
    Term _br_7 = STK(31);
    Term _h_3 = r0;
    WL_OPEN
    if (seq) {
      WL_ROOM(33);
      STK(0) = _p_10;
      STK(1) = _r_240;
      STK(2) = _r_241;
      STK(3) = _r_242;
      STK(4) = _r_243;
      STK(5) = _r_244;
      STK(6) = _r_245;
      STK(7) = _r_246;
      STK(8) = _r_247;
      STK(9) = _r_248;
      STK(10) = _r_249;
      STK(11) = _r_250;
      STK(12) = _r_251;
      STK(13) = _r_252;
      STK(14) = _r_253;
      STK(15) = _r_254;
      STK(16) = _r_255;
      STK(17) = _r_256;
      STK(18) = _r_257;
      STK(19) = _r_258;
      STK(20) = _r_259;
      STK(21) = _r_260;
      STK(22) = _r_261;
      STK(23) = _r_262;
      STK(24) = _r_263;
      STK(25) = _tm_10;
      STK(26) = _w_33;
      STK(27) = _w_34;
      STK(28) = _w_35;
      STK(29) = _o_19;
      STK(30) = _br_6;
      STK(31) = _br_7;
      STK(32) = FID_batch_loop_k16;
      WL_PUSHN(33);
    } else {
      u64 _t_9 = task_node(e, FID_batch_loop_k16, WL_CONT, WL_IDX, 1);
      e.mem[_t_9 + 0] = _p_10;
      e.mem[_t_9 + 1] = _r_240;
      e.mem[_t_9 + 2] = _r_241;
      e.mem[_t_9 + 3] = _r_242;
      e.mem[_t_9 + 4] = _r_243;
      e.mem[_t_9 + 5] = _r_244;
      e.mem[_t_9 + 6] = _r_245;
      e.mem[_t_9 + 7] = _r_246;
      e.mem[_t_9 + 8] = _r_247;
      e.mem[_t_9 + 9] = _r_248;
      e.mem[_t_9 + 10] = _r_249;
      e.mem[_t_9 + 11] = _r_250;
      e.mem[_t_9 + 12] = _r_251;
      e.mem[_t_9 + 13] = _r_252;
      e.mem[_t_9 + 14] = _r_253;
      e.mem[_t_9 + 15] = _r_254;
      e.mem[_t_9 + 16] = _r_255;
      e.mem[_t_9 + 17] = _r_256;
      e.mem[_t_9 + 18] = _r_257;
      e.mem[_t_9 + 19] = _r_258;
      e.mem[_t_9 + 20] = _r_259;
      e.mem[_t_9 + 21] = _r_260;
      e.mem[_t_9 + 22] = _r_261;
      e.mem[_t_9 + 23] = _r_262;
      e.mem[_t_9 + 24] = _r_263;
      e.mem[_t_9 + 25] = _tm_10;
      e.mem[_t_9 + 26] = _w_33;
      e.mem[_t_9 + 27] = _w_34;
      e.mem[_t_9 + 28] = _w_35;
      e.mem[_t_9 + 29] = _o_19;
      e.mem[_t_9 + 30] = _br_6;
      e.mem[_t_9 + 31] = _br_7;
      WL_CONT = term_tsk(FID_batch_loop_k16, _t_9);
      WL_IDX = 32;
    }
    if (!DEVICE && !seq && fid_nofk(FID_String_append)) {
      u64 _t_10 = task_node(e, FID_String_append, WL_CONT, WL_IDX, 0);
      e.mem[_t_10 + 0] = term_ctr(CID_SCon, STAT_OFF + 100);
      e.mem[_t_10 + 1] = _h_3;
      return term_tsk(FID_String_append, _t_10);
    }
    r0 = term_ctr(CID_SCon, STAT_OFF + 100);
    r1 = _h_3;
    WL_JMP(FID_String_append);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_batch_loop_k16)
    WL_POPN(32);
    Term _p_11 = STK(0);
    u32 _r_264 = STK(1);
    u32 _r_265 = STK(2);
    u32 _r_266 = STK(3);
    u32 _r_267 = STK(4);
    u32 _r_268 = STK(5);
    u32 _r_269 = STK(6);
    u32 _r_270 = STK(7);
    u32 _r_271 = STK(8);
    u32 _r_272 = STK(9);
    u32 _r_273 = STK(10);
    u32 _r_274 = STK(11);
    u32 _r_275 = STK(12);
    u32 _r_276 = STK(13);
    u32 _r_277 = STK(14);
    u32 _r_278 = STK(15);
    u32 _r_279 = STK(16);
    u32 _r_280 = STK(17);
    u32 _r_281 = STK(18);
    u32 _r_282 = STK(19);
    u32 _r_283 = STK(20);
    u32 _r_284 = STK(21);
    u32 _r_285 = STK(22);
    u32 _r_286 = STK(23);
    u32 _r_287 = STK(24);
    u32 _tm_11 = STK(25);
    Term _w_36 = STK(26);
    Term _w_37 = STK(27);
    Term _w_38 = STK(28);
    u32 _o_20 = STK(29);
    Term _br_8 = STK(30);
    Term _br_9 = STK(31);
    Term _h_4 = r0;
    WL_OPEN
    u64 _nd_8 = heap_alloc(e, 6);
    e.mem[_nd_8 + 0] = _p_11;
    e.mem[_nd_8 + 1] = _r_264;
    e.mem[_nd_8 + 2] = _r_265;
    e.mem[_nd_8 + 3] = _r_266;
    e.mem[_nd_8 + 4] = _r_267;
    e.mem[_nd_8 + 5] = _r_268;
    e.mem[_nd_8 + 6] = _r_269;
    e.mem[_nd_8 + 7] = _r_270;
    e.mem[_nd_8 + 8] = _r_271;
    e.mem[_nd_8 + 9] = _r_272;
    e.mem[_nd_8 + 10] = _r_273;
    e.mem[_nd_8 + 11] = _r_274;
    e.mem[_nd_8 + 12] = _r_275;
    e.mem[_nd_8 + 13] = _r_276;
    e.mem[_nd_8 + 14] = _r_277;
    e.mem[_nd_8 + 15] = _r_278;
    e.mem[_nd_8 + 16] = _r_279;
    e.mem[_nd_8 + 17] = _r_280;
    e.mem[_nd_8 + 18] = _r_281;
    e.mem[_nd_8 + 19] = _r_282;
    e.mem[_nd_8 + 20] = _r_283;
    e.mem[_nd_8 + 21] = _r_284;
    e.mem[_nd_8 + 22] = _r_285;
    e.mem[_nd_8 + 23] = _r_286;
    e.mem[_nd_8 + 24] = _r_287;
    e.mem[_nd_8 + 25] = _tm_11;
    e.mem[_nd_8 + 26] = _w_36;
    e.mem[_nd_8 + 27] = _w_37;
    e.mem[_nd_8 + 28] = _w_38;
    e.mem[_nd_8 + 29] = _o_20;
    e.mem[_nd_8 + 30] = _br_8;
    e.mem[_nd_8 + 31] = _br_9;
    e.mem[_nd_8 + 32] = _h_4;
    r0 = term_clo(FID_batch_loop_c17, _nd_8);
    WL_RETN(1);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_batch_loop_c17)
    Term _p_12 = r0;
    u32 _r_288 = r1;
    u32 _r_289 = r2;
    u32 _r_290 = r3;
    u32 _r_291 = r4;
    u32 _r_292 = r5;
    u32 _r_293 = r6;
    u32 _r_294 = r7;
    u32 _r_295 = r8;
    u32 _r_296 = r9;
    u32 _r_297 = r10;
    u32 _r_298 = r11;
    u32 _r_299 = r12;
    u32 _r_300 = r13;
    u32 _r_301 = r14;
    u32 _r_302 = r15;
    u32 _r_303 = r16;
    u32 _r_304 = r17;
    u32 _r_305 = r18;
    u32 _r_306 = r19;
    u32 _r_307 = r20;
    u32 _r_308 = r21;
    u32 _r_309 = r22;
    u32 _r_310 = r23;
    u32 _r_311 = r24;
    u32 _tm_12 = r25;
    Term _w_39 = r26;
    Term _w_40 = r27;
    Term _w_41 = r28;
    u32 _o_21 = r29;
    Term _br_10 = r30;
    Term _br_11 = r31;
    Term _h_5 = r32;
    Term _x_10 = r33;
    WL_OPEN
    Term _o_22[1];
    if (spin_log_if(e, _o_22, _tm_12, _h_5) == 0) {
      return 0;
    }
    u64 _nd_9 = heap_alloc(e, 5);
    e.mem[_nd_9 + 0] = _p_12;
    e.mem[_nd_9 + 1] = _r_288;
    e.mem[_nd_9 + 2] = _r_289;
    e.mem[_nd_9 + 3] = _r_290;
    e.mem[_nd_9 + 4] = _r_291;
    e.mem[_nd_9 + 5] = _r_292;
    e.mem[_nd_9 + 6] = _r_293;
    e.mem[_nd_9 + 7] = _r_294;
    e.mem[_nd_9 + 8] = _r_295;
    e.mem[_nd_9 + 9] = _r_296;
    e.mem[_nd_9 + 10] = _r_297;
    e.mem[_nd_9 + 11] = _r_298;
    e.mem[_nd_9 + 12] = _r_299;
    e.mem[_nd_9 + 13] = _r_300;
    e.mem[_nd_9 + 14] = _r_301;
    e.mem[_nd_9 + 15] = _r_302;
    e.mem[_nd_9 + 16] = _r_303;
    e.mem[_nd_9 + 17] = _r_304;
    e.mem[_nd_9 + 18] = _r_305;
    e.mem[_nd_9 + 19] = _r_306;
    e.mem[_nd_9 + 20] = _r_307;
    e.mem[_nd_9 + 21] = _r_308;
    e.mem[_nd_9 + 22] = _r_309;
    e.mem[_nd_9 + 23] = _r_310;
    e.mem[_nd_9 + 24] = _r_311;
    e.mem[_nd_9 + 25] = _tm_12;
    e.mem[_nd_9 + 26] = _w_39;
    e.mem[_nd_9 + 27] = _w_40;
    e.mem[_nd_9 + 28] = _w_41;
    e.mem[_nd_9 + 29] = _o_21;
    e.mem[_nd_9 + 30] = _br_10;
    e.mem[_nd_9 + 31] = _br_11;
    if (!DEVICE && !seq && fid_nofk(FID_IO_bind)) {
      u64 _t_25 = task_node(e, FID_IO_bind, WL_CONT, WL_IDX, 0);
      e.mem[_t_25 + 0] = _o_22[0];
      e.mem[_t_25 + 1] = term_clo(FID_batch_loop_c18, _nd_9);
      e.mem[_t_25 + 2] = _x_10;
      return term_tsk(FID_IO_bind, _t_25);
    }
    r0 = _o_22[0];
    r1 = term_clo(FID_batch_loop_c18, _nd_9);
    r2 = _x_10;
    WL_JMP(FID_IO_bind);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_batch_loop_c18)
    Term _p_13 = r0;
    u32 _r_312 = r1;
    u32 _r_313 = r2;
    u32 _r_314 = r3;
    u32 _r_315 = r4;
    u32 _r_316 = r5;
    u32 _r_317 = r6;
    u32 _r_318 = r7;
    u32 _r_319 = r8;
    u32 _r_320 = r9;
    u32 _r_321 = r10;
    u32 _r_322 = r11;
    u32 _r_323 = r12;
    u32 _r_324 = r13;
    u32 _r_325 = r14;
    u32 _r_326 = r15;
    u32 _r_327 = r16;
    u32 _r_328 = r17;
    u32 _r_329 = r18;
    u32 _r_330 = r19;
    u32 _r_331 = r20;
    u32 _r_332 = r21;
    u32 _r_333 = r22;
    u32 _r_334 = r23;
    u32 _r_335 = r24;
    u32 _tm_13 = r25;
    Term _w_42 = r26;
    Term _w_43 = r27;
    Term _w_44 = r28;
    u32 _o_23 = r29;
    Term _br_12 = r30;
    Term _br_13 = r31;
    Term _x_11 = r32;
    WL_OPEN
    Term _o_24[1];
    if (spin_run_maxs(e, _o_24, _r_312, _r_313, _r_314, _r_315, _r_316, _r_317, _r_318, _r_319, _r_320, _r_321, _r_322, _r_323, _r_324, _r_325, _r_326, _r_327, _r_328, _r_329, _r_330, _r_331, _r_332, _r_333, _r_334, _r_335) == 0) {
      return 0;
    }
    u64 _nd_10 = heap_alloc(e, 5);
    e.mem[_nd_10 + 0] = _p_13;
    e.mem[_nd_10 + 1] = _r_312;
    e.mem[_nd_10 + 2] = _r_313;
    e.mem[_nd_10 + 3] = _r_314;
    e.mem[_nd_10 + 4] = _r_315;
    e.mem[_nd_10 + 5] = _r_316;
    e.mem[_nd_10 + 6] = _r_317;
    e.mem[_nd_10 + 7] = _r_318;
    e.mem[_nd_10 + 8] = _r_319;
    e.mem[_nd_10 + 9] = _r_320;
    e.mem[_nd_10 + 10] = _r_321;
    e.mem[_nd_10 + 11] = _r_322;
    e.mem[_nd_10 + 12] = _r_323;
    e.mem[_nd_10 + 13] = _r_324;
    e.mem[_nd_10 + 14] = _r_325;
    e.mem[_nd_10 + 15] = _r_326;
    e.mem[_nd_10 + 16] = _r_327;
    e.mem[_nd_10 + 17] = _r_328;
    e.mem[_nd_10 + 18] = _r_329;
    e.mem[_nd_10 + 19] = _r_330;
    e.mem[_nd_10 + 20] = _r_331;
    e.mem[_nd_10 + 21] = _r_332;
    e.mem[_nd_10 + 22] = _r_333;
    e.mem[_nd_10 + 23] = _r_334;
    e.mem[_nd_10 + 24] = _r_335;
    e.mem[_nd_10 + 25] = _tm_13;
    e.mem[_nd_10 + 26] = _o_23;
    u32 _s_0 = U32_BIN((u32)_o_24[0], !=, 0ull);
    if (_s_0 == 1) {
      Term _k_0 = term_clo(FID_batch_loop_c19, _nd_10);
      if (seq) {
        WL_ROOM(5);
        STK(0) = _br_13;
        STK(1) = _w_42;
        STK(2) = _w_43;
        STK(3) = _w_44;
        STK(4) = FID_batch_loop_k22;
        WL_PUSHN(5);
      } else {
        u64 _t_12 = task_node(e, FID_batch_loop_k22, WL_CONT, WL_IDX, 1);
        e.mem[_t_12 + 0] = _br_13;
        e.mem[_t_12 + 1] = _w_42;
        e.mem[_t_12 + 2] = _w_43;
        e.mem[_t_12 + 3] = _w_44;
        WL_CONT = term_tsk(FID_batch_loop_k22, _t_12);
        WL_IDX = 4;
      }
      if (!DEVICE && !seq && fid_nofk(FID_Clo_apply)) {
        u64 _t_13 = task_node(e, FID_Clo_apply, WL_CONT, WL_IDX, 0);
        e.mem[_t_13 + 0] = _k_0;
        e.mem[_t_13 + 1] = _br_12;
        return term_tsk(FID_Clo_apply, _t_13);
      }
      r0 = _k_0;
      r1 = _br_12;
      WL_JMP(FID_Clo_apply);
    } else {
      Term _k_1 = term_clo(FID_batch_loop_c19, _nd_10);
      if (seq) {
        WL_ROOM(6);
        STK(0) = _br_12;
        STK(1) = _w_42;
        STK(2) = _w_43;
        STK(3) = _w_44;
        STK(4) = _k_1;
        STK(5) = FID_batch_loop_k26;
        WL_PUSHN(6);
      } else {
        u64 _t_17 = task_node(e, FID_batch_loop_k26, WL_CONT, WL_IDX, 1);
        e.mem[_t_17 + 0] = _br_12;
        e.mem[_t_17 + 1] = _w_42;
        e.mem[_t_17 + 2] = _w_43;
        e.mem[_t_17 + 3] = _w_44;
        e.mem[_t_17 + 4] = _k_1;
        WL_CONT = term_tsk(FID_batch_loop_k26, _t_17);
        WL_IDX = 5;
      }
      if (!DEVICE && !seq && fid_nofk(FID_rt_list)) {
        u64 _t_18 = task_node(e, FID_rt_list, WL_CONT, WL_IDX, 0);
        e.mem[_t_18 + 0] = _br_13;
        e.mem[_t_18 + 1] = term_pak(CID_Nil, 0);
        return term_tsk(FID_rt_list, _t_18);
      }
      r0 = _br_13;
      r1 = term_pak(CID_Nil, 0);
      WL_JMP(FID_rt_list);
    }
  }}
#endif

#if !DEVICE
  WL_CASE(FID_batch_loop_c19)
    Term _p_14 = r0;
    u32 _r_336 = r1;
    u32 _r_337 = r2;
    u32 _r_338 = r3;
    u32 _r_339 = r4;
    u32 _r_340 = r5;
    u32 _r_341 = r6;
    u32 _r_342 = r7;
    u32 _r_343 = r8;
    u32 _r_344 = r9;
    u32 _r_345 = r10;
    u32 _r_346 = r11;
    u32 _r_347 = r12;
    u32 _r_348 = r13;
    u32 _r_349 = r14;
    u32 _r_350 = r15;
    u32 _r_351 = r16;
    u32 _r_352 = r17;
    u32 _r_353 = r18;
    u32 _r_354 = r19;
    u32 _r_355 = r20;
    u32 _r_356 = r21;
    u32 _r_357 = r22;
    u32 _r_358 = r23;
    u32 _r_359 = r24;
    u32 _tm_14 = r25;
    u32 _o_25 = r26;
    Term _x_12 = r27;
    WL_OPEN
    u64 _nd_11 = heap_alloc(e, 5);
    e.mem[_nd_11 + 0] = _p_14;
    e.mem[_nd_11 + 1] = _r_336;
    e.mem[_nd_11 + 2] = _r_337;
    e.mem[_nd_11 + 3] = _r_338;
    e.mem[_nd_11 + 4] = _r_339;
    e.mem[_nd_11 + 5] = _r_340;
    e.mem[_nd_11 + 6] = _r_341;
    e.mem[_nd_11 + 7] = _r_342;
    e.mem[_nd_11 + 8] = _r_343;
    e.mem[_nd_11 + 9] = _r_344;
    e.mem[_nd_11 + 10] = _r_345;
    e.mem[_nd_11 + 11] = _r_346;
    e.mem[_nd_11 + 12] = _r_347;
    e.mem[_nd_11 + 13] = _r_348;
    e.mem[_nd_11 + 14] = _r_349;
    e.mem[_nd_11 + 15] = _r_350;
    e.mem[_nd_11 + 16] = _r_351;
    e.mem[_nd_11 + 17] = _r_352;
    e.mem[_nd_11 + 18] = _r_353;
    e.mem[_nd_11 + 19] = _r_354;
    e.mem[_nd_11 + 20] = _r_355;
    e.mem[_nd_11 + 21] = _r_356;
    e.mem[_nd_11 + 22] = _r_357;
    e.mem[_nd_11 + 23] = _r_358;
    e.mem[_nd_11 + 24] = _r_359;
    e.mem[_nd_11 + 25] = _tm_14;
    e.mem[_nd_11 + 26] = _o_25;
    e.mem[_nd_11 + 27] = _x_12;
    r0 = term_clo(FID_batch_loop_c20, _nd_11);
    WL_RETN(1);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_batch_loop_c20)
    Term _p_15 = r0;
    u32 _r_360 = r1;
    u32 _r_361 = r2;
    u32 _r_362 = r3;
    u32 _r_363 = r4;
    u32 _r_364 = r5;
    u32 _r_365 = r6;
    u32 _r_366 = r7;
    u32 _r_367 = r8;
    u32 _r_368 = r9;
    u32 _r_369 = r10;
    u32 _r_370 = r11;
    u32 _r_371 = r12;
    u32 _r_372 = r13;
    u32 _r_373 = r14;
    u32 _r_374 = r15;
    u32 _r_375 = r16;
    u32 _r_376 = r17;
    u32 _r_377 = r18;
    u32 _r_378 = r19;
    u32 _r_379 = r20;
    u32 _r_380 = r21;
    u32 _r_381 = r22;
    u32 _r_382 = r23;
    u32 _r_383 = r24;
    u32 _tm_15 = r25;
    u32 _o_26 = r26;
    Term _x_14 = r27;
    Term _x_13 = r28;
    WL_OPEN
    u64 _sp_1 = term_loc(_x_13);
    Term _f_12 = e.mem[_sp_1 + 0];
    Term _f_13 = e.mem[_sp_1 + 1];
    Term _f_14 = e.mem[_sp_1 + 2];
    heap_free(e, 2, _sp_1);
    if (!DEVICE && !seq && fid_nofk(FID_batch_loop)) {
      u64 _t_11 = task_node(e, FID_batch_loop, WL_CONT, WL_IDX, 0);
      e.mem[_t_11 + 0] = _p_15;
      e.mem[_t_11 + 1] = _x_14;
      e.mem[_t_11 + 2] = _o_26;
      e.mem[_t_11 + 3] = _r_360;
      e.mem[_t_11 + 4] = _r_361;
      e.mem[_t_11 + 5] = _r_362;
      e.mem[_t_11 + 6] = _r_363;
      e.mem[_t_11 + 7] = _r_364;
      e.mem[_t_11 + 8] = _r_365;
      e.mem[_t_11 + 9] = _r_366;
      e.mem[_t_11 + 10] = _r_367;
      e.mem[_t_11 + 11] = _r_368;
      e.mem[_t_11 + 12] = _r_369;
      e.mem[_t_11 + 13] = _r_370;
      e.mem[_t_11 + 14] = _r_371;
      e.mem[_t_11 + 15] = _r_372;
      e.mem[_t_11 + 16] = _r_373;
      e.mem[_t_11 + 17] = _r_374;
      e.mem[_t_11 + 18] = _r_375;
      e.mem[_t_11 + 19] = _r_376;
      e.mem[_t_11 + 20] = _r_377;
      e.mem[_t_11 + 21] = _r_378;
      e.mem[_t_11 + 22] = _r_379;
      e.mem[_t_11 + 23] = _r_380;
      e.mem[_t_11 + 24] = _r_381;
      e.mem[_t_11 + 25] = _r_382;
      e.mem[_t_11 + 26] = _r_383;
      e.mem[_t_11 + 27] = _tm_15;
      e.mem[_t_11 + 28] = _f_12;
      e.mem[_t_11 + 29] = _f_13;
      e.mem[_t_11 + 30] = _f_14;
      return term_tsk(FID_batch_loop, _t_11);
    }
    r0 = _p_15;
    r1 = _x_14;
    r2 = _o_26;
    r3 = _r_360;
    r4 = _r_361;
    r5 = _r_362;
    r6 = _r_363;
    r7 = _r_364;
    r8 = _r_365;
    r9 = _r_366;
    r10 = _r_367;
    r11 = _r_368;
    r12 = _r_369;
    r13 = _r_370;
    r14 = _r_371;
    r15 = _r_372;
    r16 = _r_373;
    r17 = _r_374;
    r18 = _r_375;
    r19 = _r_376;
    r20 = _r_377;
    r21 = _r_378;
    r22 = _r_379;
    r23 = _r_380;
    r24 = _r_381;
    r25 = _r_382;
    r26 = _r_383;
    r27 = _tm_15;
    r28 = _f_12;
    r29 = _f_13;
    r30 = _f_14;
    WL_JMP(FID_batch_loop);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_batch_loop_k22)
    WL_POPN(4);
    Term _br_14 = STK(0);
    Term _w_45 = STK(1);
    Term _w_46 = STK(2);
    Term _w_47 = STK(3);
    Term _h_6 = r0;
    WL_OPEN
    if (seq) {
      WL_ROOM(5);
      STK(0) = _w_45;
      STK(1) = _w_46;
      STK(2) = _w_47;
      STK(3) = _h_6;
      STK(4) = FID_batch_loop_k24;
      WL_PUSHN(5);
    } else {
      u64 _t_14 = task_node(e, FID_batch_loop_k24, WL_CONT, WL_IDX, 1);
      e.mem[_t_14 + 0] = _w_45;
      e.mem[_t_14 + 1] = _w_46;
      e.mem[_t_14 + 2] = _w_47;
      e.mem[_t_14 + 3] = _h_6;
      WL_CONT = term_tsk(FID_batch_loop_k24, _t_14);
      WL_IDX = 4;
    }
    if (!DEVICE && !seq && fid_nofk(FID_rt_list)) {
      u64 _t_15 = task_node(e, FID_rt_list, WL_CONT, WL_IDX, 0);
      e.mem[_t_15 + 0] = _br_14;
      e.mem[_t_15 + 1] = term_pak(CID_Nil, 0);
      return term_tsk(FID_rt_list, _t_15);
    }
    r0 = _br_14;
    r1 = term_pak(CID_Nil, 0);
    WL_JMP(FID_rt_list);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_batch_loop_k24)
    WL_POPN(4);
    Term _w_48 = STK(0);
    Term _w_49 = STK(1);
    Term _w_50 = STK(2);
    Term _h_8 = STK(3);
    Term _h_7 = r0;
    WL_OPEN
    Term _o_27[1];
    if (spin_rows_rev(e, _o_27, _h_7, _w_50) == 0) {
      return 0;
    }
    u64 _nd_12 = heap_alloc(e, 2);
    e.mem[_nd_12 + 0] = _w_48;
    e.mem[_nd_12 + 1] = _w_49;
    e.mem[_nd_12 + 2] = _o_27[0];
    if (!DEVICE && !seq && fid_nofk(FID_Clo_apply)) {
      u64 _t_16 = task_node(e, FID_Clo_apply, WL_CONT, WL_IDX, 0);
      e.mem[_t_16 + 0] = _h_8;
      e.mem[_t_16 + 1] = term_ctr(CID_WA, _nd_12);
      return term_tsk(FID_Clo_apply, _t_16);
    }
    r0 = _h_8;
    r1 = term_ctr(CID_WA, _nd_12);
    WL_JMP(FID_Clo_apply);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_batch_loop_k26)
    WL_POPN(5);
    Term _br_15 = STK(0);
    Term _w_51 = STK(1);
    Term _w_52 = STK(2);
    Term _w_53 = STK(3);
    Term _k_2 = STK(4);
    Term _h_9 = r0;
    WL_OPEN
    if (seq) {
      WL_ROOM(4);
      STK(0) = _br_15;
      STK(1) = _w_53;
      STK(2) = _k_2;
      STK(3) = FID_batch_loop_k28;
      WL_PUSHN(4);
    } else {
      u64 _t_19 = task_node(e, FID_batch_loop_k28, WL_CONT, WL_IDX, 1);
      e.mem[_t_19 + 0] = _br_15;
      e.mem[_t_19 + 1] = _w_53;
      e.mem[_t_19 + 2] = _k_2;
      WL_CONT = term_tsk(FID_batch_loop_k28, _t_19);
      WL_IDX = 3;
    }
    if (!DEVICE && !seq && fid_nofk(FID_write_rows)) {
      u64 _t_20 = task_node(e, FID_write_rows, WL_CONT, WL_IDX, 0);
      e.mem[_t_20 + 0] = _h_9;
      e.mem[_t_20 + 1] = _w_51;
      e.mem[_t_20 + 2] = _w_52;
      return term_tsk(FID_write_rows, _t_20);
    }
    r0 = _h_9;
    r1 = _w_51;
    r2 = _w_52;
    WL_JMP(FID_write_rows);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_batch_loop_k28)
    WL_POPN(3);
    Term _br_16 = STK(0);
    Term _w_54 = STK(1);
    Term _k_3 = STK(2);
    Term _h_10 = r0;
    WL_OPEN
    u64 _nd_13 = heap_alloc(e, 2);
    e.mem[_nd_13 + 0] = _br_16;
    e.mem[_nd_13 + 1] = _w_54;
    e.mem[_nd_13 + 2] = _k_3;
    e.mem[_nd_13 + 3] = _h_10;
    r0 = term_clo(FID_batch_loop_c29, _nd_13);
    WL_RETN(1);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_batch_loop_c29)
    Term _br_17 = r0;
    Term _w_55 = r1;
    Term _k_4 = r2;
    Term _h_11 = r3;
    Term _x_15 = r4;
    WL_OPEN
    u64 _nd_14 = heap_alloc(e, 2);
    e.mem[_nd_14 + 0] = _br_17;
    e.mem[_nd_14 + 1] = _w_55;
    e.mem[_nd_14 + 2] = _k_4;
    if (!DEVICE && !seq && fid_nofk(FID_IO_bind)) {
      u64 _t_24 = task_node(e, FID_IO_bind, WL_CONT, WL_IDX, 0);
      e.mem[_t_24 + 0] = _h_11;
      e.mem[_t_24 + 1] = term_clo(FID_batch_loop_c30, _nd_14);
      e.mem[_t_24 + 2] = _x_15;
      return term_tsk(FID_IO_bind, _t_24);
    }
    r0 = _h_11;
    r1 = term_clo(FID_batch_loop_c30, _nd_14);
    r2 = _x_15;
    WL_JMP(FID_IO_bind);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_batch_loop_c30)
    Term _br_18 = r0;
    Term _w_56 = r1;
    Term _k_5 = r2;
    Term _x_16 = r3;
    WL_OPEN
    u64 _sp_2 = term_loc(_x_16);
    Term _f_15 = e.mem[_sp_2 + 0];
    Term _f_16 = e.mem[_sp_2 + 1];
    heap_free(e, 1, _sp_2);
    if (seq) {
      WL_ROOM(4);
      STK(0) = _w_56;
      STK(1) = _f_15;
      STK(2) = _f_16;
      STK(3) = FID_batch_loop_k32;
      WL_PUSHN(4);
    } else {
      u64 _t_21 = task_node(e, FID_batch_loop_k32, WL_CONT, WL_IDX, 1);
      e.mem[_t_21 + 0] = _w_56;
      e.mem[_t_21 + 1] = _f_15;
      e.mem[_t_21 + 2] = _f_16;
      WL_CONT = term_tsk(FID_batch_loop_k32, _t_21);
      WL_IDX = 3;
    }
    if (!DEVICE && !seq && fid_nofk(FID_Clo_apply)) {
      u64 _t_22 = task_node(e, FID_Clo_apply, WL_CONT, WL_IDX, 0);
      e.mem[_t_22 + 0] = _k_5;
      e.mem[_t_22 + 1] = _br_18;
      return term_tsk(FID_Clo_apply, _t_22);
    }
    r0 = _k_5;
    r1 = _br_18;
    WL_JMP(FID_Clo_apply);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_batch_loop_k32)
    WL_POPN(3);
    Term _w_57 = STK(0);
    Term _f_17 = STK(1);
    Term _f_18 = STK(2);
    Term _h_12 = r0;
    WL_OPEN
    u64 _nd_15 = heap_alloc(e, 2);
    e.mem[_nd_15 + 0] = _f_17;
    e.mem[_nd_15 + 1] = _f_18;
    e.mem[_nd_15 + 2] = _w_57;
    if (!DEVICE && !seq && fid_nofk(FID_Clo_apply)) {
      u64 _t_23 = task_node(e, FID_Clo_apply, WL_CONT, WL_IDX, 0);
      e.mem[_t_23 + 0] = _h_12;
      e.mem[_t_23 + 1] = term_ctr(CID_WA, _nd_15);
      return term_tsk(FID_Clo_apply, _t_23);
    }
    r0 = _h_12;
    r1 = term_ctr(CID_WA, _nd_15);
    WL_JMP(FID_Clo_apply);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_names_line)
    Term _xs_0 = r0;
    Term _acc_0 = r1;
    WL_OPEN
    Term _o_0[1];
    if (spin_names_rev(e, _o_0, _xs_0, term_pak(CID_Nil, 0)) == 0) {
      return 0;
    }
    Term _o_1[1];
    if (spin_pf_fasta_bytes_reverse(e, _o_1, _o_0[0], term_pak(CID_Nil, 0)) == 0) {
      return 0;
    }
    if (!DEVICE && !seq && fid_nofk(FID_bytes_app)) {
      u64 _t_0 = task_node(e, FID_bytes_app, WL_CONT, WL_IDX, 0);
      e.mem[_t_0 + 0] = _acc_0;
      e.mem[_t_0 + 1] = _o_1[0];
      return term_tsk(FID_bytes_app, _t_0);
    }
    r0 = _acc_0;
    r1 = _o_1[0];
    WL_JMP(FID_bytes_app);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_num_dec_g)
    u32 _d_0 = r0;
    Term _d_1 = r1;
    u32 _d_2 = r2;
    u32 _d_3 = r3;
    u32 _d_4 = r4;
    WL_OPEN
    Term _o_0[1];
    if (spin_pf_num_strip_zeros(e, _o_0, _d_1) == 0) {
      return 0;
    }
    Term _o_1[3];
    if (spin_pf_num_g6_go(e, _o_1, _o_0[0], 0ull, 0ull, 0ull, 0ull) == 0) {
      return 0;
    }
    Term _o_2[1];
    if (spin_pf_num_sel(e, _o_2, _d_3, 0ull, _d_4) == 0) {
      return 0;
    }
    Term _o_3[1];
    if (spin_pf_num_sel(e, _o_3, _d_3, _d_4, 0ull) == 0) {
      return 0;
    }
    Term _a_0 = U32_BIN(1000ull, +, (u32)_o_2[0]);
    Term _a_1 = U32_BIN(_a_0, -, (u32)_o_3[0]);
    u32 _e_0 = U32_BIN(_a_1, -, _d_2);
    Term _o_4[1];
    if (spin_U32_min(e, _o_4, (u32)_o_1[2], 6ull) == 0) {
      return 0;
    }
    Term _a_2 = U32_BIN(6ull, -, (u32)_o_4[0]);
    Term _a_3 = ((u64)(_a_2));
    Term _a_4 = u32_pow(10ull, _a_3);
    u32 _pad_0 = U32_BIN((u32)_o_1[0], *, _a_4);
    Term _o_5[1];
    if (spin_Bool_and(e, _o_5, U32_BIN((u32)_o_1[1], >=, 5ull), U32_BIN((u32)_o_1[2], >, 6ull)) == 0) {
      return 0;
    }
    Term _o_6[1];
    if (spin_pf_num_b2u(e, _o_6, (u32)_o_5[0]) == 0) {
      return 0;
    }
    u32 _m_0 = U32_BIN(_pad_0, +, (u32)_o_6[0]);
    u32 _carry_0 = U32_BIN(_m_0, ==, 1000000ull);
    Term _a_5 = U32_BIN(_e_0, +, (u32)_o_1[2]);
    Term _o_7[1];
    if (spin_pf_num_b2u(e, _o_7, _carry_0) == 0) {
      return 0;
    }
    Term _a_6 = U32_BIN(_a_5, -, 1ull);
    u32 _x_0 = U32_BIN(_a_6, +, (u32)_o_7[0]);
    Term _o_8[1];
    if (spin_pf_num_sel(e, _o_8, _carry_0, 100000ull, _m_0) == 0) {
      return 0;
    }
    u32 _s_0 = U32_BIN((u32)_o_1[2], ==, 0ull);
    if (_s_0 == 1) {
      r0 = term_ctr(CID_SCon, STAT_OFF + 0);
      WL_RETN(1);
    } else {
      u32 _d_5 = ((u32)(10ull) == 0 ? (u32)_o_8[0] : U32_BIN((u32)_o_8[0], -, U32_QUO((u32)((u32)_o_8[0]), (u32)(10ull)) * 10ull));
      u32 _a_7 = U32_BIN(_d_5, ==, 0ull);
      u32 _a_8 = ((u32)(10ull) == 0 ? 0 : (u64)U32_QUO((u32)((u32)_o_8[0]), (u32)(10ull)));
      u64 _nd_0 = heap_alloc(e, 1);
      e.mem[_nd_0 + 0] = rfc_seal(e, U32_BIN(_d_5, +, 48ull));
      e.mem[_nd_0 + 1] = rfc_seal(e, term_pak(CID_SNil, 0));
      Term _o_9[1];
      if (spin_Bool_pick(e, _o_9, _a_7, term_pak(CID_SNil, 0), term_ctr(CID_SCon, _nd_0)) == 0) {
        return 0;
      }
      u32 _d_6 = ((u32)(10ull) == 0 ? _a_8 : U32_BIN(_a_8, -, U32_QUO((u32)(_a_8), (u32)(10ull)) * 10ull));
      Term _o_10[1];
      if (spin_Bool_and(e, _o_10, _a_7, U32_BIN(_d_6, ==, 0ull)) == 0) {
        return 0;
      }
      u32 _a_9 = ((u32)(10ull) == 0 ? 0 : (u64)U32_QUO((u32)(_a_8), (u32)(10ull)));
      _o_9[0] = term_keep(e, _o_9[0], 1);
      u64 _nd_1 = heap_alloc(e, 1);
      e.mem[_nd_1 + 0] = rfc_seal(e, U32_BIN(_d_6, +, 48ull));
      e.mem[_nd_1 + 1] = rfc_seal(e, _o_9[0]);
      Term _o_11[1];
      if (spin_Bool_pick(e, _o_11, (u32)_o_10[0], _o_9[0], term_ctr(CID_SCon, _nd_1)) == 0) {
        return 0;
      }
      u32 _d_7 = ((u32)(10ull) == 0 ? _a_9 : U32_BIN(_a_9, -, U32_QUO((u32)(_a_9), (u32)(10ull)) * 10ull));
      Term _o_12[1];
      if (spin_Bool_and(e, _o_12, (u32)_o_10[0], U32_BIN(_d_7, ==, 0ull)) == 0) {
        return 0;
      }
      u32 _a_10 = ((u32)(10ull) == 0 ? 0 : (u64)U32_QUO((u32)(_a_9), (u32)(10ull)));
      _o_11[0] = term_keep(e, _o_11[0], 1);
      u64 _nd_2 = heap_alloc(e, 1);
      e.mem[_nd_2 + 0] = rfc_seal(e, U32_BIN(_d_7, +, 48ull));
      e.mem[_nd_2 + 1] = rfc_seal(e, _o_11[0]);
      Term _o_13[1];
      if (spin_Bool_pick(e, _o_13, (u32)_o_12[0], _o_11[0], term_ctr(CID_SCon, _nd_2)) == 0) {
        return 0;
      }
      u32 _d_8 = ((u32)(10ull) == 0 ? _a_10 : U32_BIN(_a_10, -, U32_QUO((u32)(_a_10), (u32)(10ull)) * 10ull));
      Term _o_14[1];
      if (spin_Bool_and(e, _o_14, (u32)_o_12[0], U32_BIN(_d_8, ==, 0ull)) == 0) {
        return 0;
      }
      u32 _a_11 = ((u32)(10ull) == 0 ? 0 : (u64)U32_QUO((u32)(_a_10), (u32)(10ull)));
      _o_13[0] = term_keep(e, _o_13[0], 1);
      u64 _nd_3 = heap_alloc(e, 1);
      e.mem[_nd_3 + 0] = rfc_seal(e, U32_BIN(_d_8, +, 48ull));
      e.mem[_nd_3 + 1] = rfc_seal(e, _o_13[0]);
      Term _o_15[1];
      if (spin_Bool_pick(e, _o_15, (u32)_o_14[0], _o_13[0], term_ctr(CID_SCon, _nd_3)) == 0) {
        return 0;
      }
      u32 _d_9 = ((u32)(10ull) == 0 ? _a_11 : U32_BIN(_a_11, -, U32_QUO((u32)(_a_11), (u32)(10ull)) * 10ull));
      Term _o_16[1];
      if (spin_Bool_and(e, _o_16, (u32)_o_14[0], U32_BIN(_d_9, ==, 0ull)) == 0) {
        return 0;
      }
      u32 _a_12 = ((u32)(10ull) == 0 ? 0 : (u64)U32_QUO((u32)(_a_11), (u32)(10ull)));
      _o_15[0] = term_keep(e, _o_15[0], 1);
      u64 _nd_4 = heap_alloc(e, 1);
      e.mem[_nd_4 + 0] = rfc_seal(e, U32_BIN(_d_9, +, 48ull));
      e.mem[_nd_4 + 1] = rfc_seal(e, _o_15[0]);
      Term _o_17[1];
      if (spin_Bool_pick(e, _o_17, (u32)_o_16[0], _o_15[0], term_ctr(CID_SCon, _nd_4)) == 0) {
        return 0;
      }
      u32 _d_10 = ((u32)(10ull) == 0 ? _a_12 : U32_BIN(_a_12, -, U32_QUO((u32)(_a_12), (u32)(10ull)) * 10ull));
      Term _o_18[1];
      if (spin_Bool_and(e, _o_18, (u32)_o_16[0], U32_BIN(_d_10, ==, 0ull)) == 0) {
        return 0;
      }
      _o_17[0] = term_keep(e, _o_17[0], 1);
      u64 _nd_5 = heap_alloc(e, 1);
      e.mem[_nd_5 + 0] = rfc_seal(e, U32_BIN(_d_10, +, 48ull));
      e.mem[_nd_5 + 1] = rfc_seal(e, _o_17[0]);
      Term _o_19[1];
      if (spin_Bool_pick(e, _o_19, (u32)_o_18[0], _o_17[0], term_ctr(CID_SCon, _nd_5)) == 0) {
        return 0;
      }
      u32 _xneg_0 = U32_BIN(_x_0, <, 1000ull);
      Term _o_20[1];
      if (spin_pf_num_sel(e, _o_20, _xneg_0, U32_BIN(1000ull, -, _x_0), U32_BIN(_x_0, -, 1000ull)) == 0) {
        return 0;
      }
      Term _o_21[1];
      if (spin_Bool_and(e, _o_21, _xneg_0, U32_BIN((u32)_o_20[0], >, 4ull)) == 0) {
        return 0;
      }
      Term _o_22[1];
      if (spin_Bool_not(e, _o_22, _xneg_0) == 0) {
        return 0;
      }
      Term _o_23[1];
      if (spin_Bool_and(e, _o_23, (u32)_o_22[0], U32_BIN((u32)_o_20[0], >=, 6ull)) == 0) {
        return 0;
      }
      u32 _s_1 = (((u32)_o_21[0]) | ((u32)_o_23[0]));
      if (_s_1 == 1) {
        if (term_aux(_o_19[0]) == CID_SNil) {
          r0 = term_ctr(CID_SCon, STAT_OFF + 0);
          WL_RETN(1);
        } else {
          Term _fb_0[2];
          u64 _sp_0 = ctr_take(e, _o_19[0], 2, _fb_0);
          u32 _f_0 = _fb_0[0];
          Term _f_1 = _fb_0[1];
          if (term_aux(_f_1) == CID_SNil) {
            spare_free(e, 1, _sp_0);
            if (seq) {
              WL_ROOM(2);
              STK(0) = _f_0;
              STK(1) = FID_pf_num_dec_g_k1;
              WL_PUSHN(2);
            } else {
              u64 _t_0 = task_node(e, FID_pf_num_dec_g_k1, WL_CONT, WL_IDX, 1);
              e.mem[_t_0 + 0] = _f_0;
              WL_CONT = term_tsk(FID_pf_num_dec_g_k1, _t_0);
              WL_IDX = 1;
            }
            if (!DEVICE && !seq && fid_nofk(FID_pf_num_sci_e)) {
              u64 _t_1 = task_node(e, FID_pf_num_sci_e, WL_CONT, WL_IDX, 0);
              e.mem[_t_1 + 0] = _xneg_0;
              e.mem[_t_1 + 1] = (u32)_o_20[0];
              return term_tsk(FID_pf_num_sci_e, _t_1);
            }
            r0 = _xneg_0;
            r1 = (u32)_o_20[0];
            WL_JMP(FID_pf_num_sci_e);
          } else {
            Term _fb_1[2];
            u64 _sp_1 = ctr_take(e, _f_1, 2, _fb_1);
            u32 _f_3 = _fb_1[0];
            Term _f_4 = _fb_1[1];
            spare_free(e, 1, _sp_1);
            spare_free(e, 1, _sp_0);
            if (seq) {
              WL_ROOM(4);
              STK(0) = _f_0;
              STK(1) = _f_3;
              STK(2) = _f_4;
              STK(3) = FID_pf_num_dec_g_k3;
              WL_PUSHN(4);
            } else {
              u64 _t_3 = task_node(e, FID_pf_num_dec_g_k3, WL_CONT, WL_IDX, 1);
              e.mem[_t_3 + 0] = _f_0;
              e.mem[_t_3 + 1] = _f_3;
              e.mem[_t_3 + 2] = _f_4;
              WL_CONT = term_tsk(FID_pf_num_dec_g_k3, _t_3);
              WL_IDX = 3;
            }
            if (!DEVICE && !seq && fid_nofk(FID_pf_num_sci_e)) {
              u64 _t_4 = task_node(e, FID_pf_num_sci_e, WL_CONT, WL_IDX, 0);
              e.mem[_t_4 + 0] = _xneg_0;
              e.mem[_t_4 + 1] = (u32)_o_20[0];
              return term_tsk(FID_pf_num_sci_e, _t_4);
            }
            r0 = _xneg_0;
            r1 = (u32)_o_20[0];
            WL_JMP(FID_pf_num_sci_e);
          }
        }
      } else {
        if (_xneg_0 == 1) {
          Term _a_13 = U32_BIN((u32)_o_20[0], -, 1ull);
          Term _o_24[1];
          if (spin_pf_num_zeros(e, _o_24, ((u64)(_a_13)), _o_19[0]) == 0) {
            return 0;
          }
          if (!DEVICE && !seq && fid_nofk(FID_String_append)) {
            u64 _t_10 = task_node(e, FID_String_append, WL_CONT, WL_IDX, 0);
            e.mem[_t_10 + 0] = term_ctr(CID_SCon, STAT_OFF + 10);
            e.mem[_t_10 + 1] = _o_24[0];
            return term_tsk(FID_String_append, _t_10);
          }
          r0 = term_ctr(CID_SCon, STAT_OFF + 10);
          r1 = _o_24[0];
          WL_JMP(FID_String_append);
        } else {
          Term _a_14 = U32_BIN((u32)_o_20[0], +, 1ull);
          Term _o_25[2];
          if (spin_pf_num_str_split(e, _o_25, ((u64)(_a_14)), _o_19[0], term_pak(CID_SNil, 0)) == 0) {
            return 0;
          }
          if (term_aux(_o_25[1]) == CID_SNil) {
            r0 = _o_25[0];
            WL_RETN(1);
          } else {
            Term _fb_2[2];
            u64 _sp_2 = ctr_take(e, _o_25[1], 2, _fb_2);
            u32 _f_10 = _fb_2[0];
            Term _f_11 = _fb_2[1];
            u64 _nd_9 = _sp_2 >= HEAP_OFF ? _sp_2 : heap_alloc(e, 1);
            e.mem[_nd_9 + 0] = rfc_seal(e, _f_10);
            e.mem[_nd_9 + 1] = rfc_seal(e, _f_11);
            if (seq) {
              WL_ROOM(2);
              STK(0) = _o_25[0];
              STK(1) = FID_pf_num_dec_g_k9;
              WL_PUSHN(2);
            } else {
              u64 _t_11 = task_node(e, FID_pf_num_dec_g_k9, WL_CONT, WL_IDX, 1);
              e.mem[_t_11 + 0] = _o_25[0];
              WL_CONT = term_tsk(FID_pf_num_dec_g_k9, _t_11);
              WL_IDX = 1;
            }
            if (!DEVICE && !seq && fid_nofk(FID_String_append)) {
              u64 _t_12 = task_node(e, FID_String_append, WL_CONT, WL_IDX, 0);
              e.mem[_t_12 + 0] = term_ctr(CID_SCon, STAT_OFF + 8);
              e.mem[_t_12 + 1] = term_ctr(CID_SCon, _nd_9);
              return term_tsk(FID_String_append, _t_12);
            }
            r0 = term_ctr(CID_SCon, STAT_OFF + 8);
            r1 = term_ctr(CID_SCon, _nd_9);
            WL_JMP(FID_String_append);
          }
        }
      }
    }
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_num_dec_g_k1)
    WL_POPN(1);
    u32 _f_2 = STK(0);
    Term _h_0 = r0;
    WL_OPEN
    u64 _nd_6 = heap_alloc(e, 1);
    e.mem[_nd_6 + 0] = rfc_seal(e, _f_2);
    e.mem[_nd_6 + 1] = rfc_seal(e, term_pak(CID_SNil, 0));
    if (!DEVICE && !seq && fid_nofk(FID_String_append)) {
      u64 _t_2 = task_node(e, FID_String_append, WL_CONT, WL_IDX, 0);
      e.mem[_t_2 + 0] = term_ctr(CID_SCon, _nd_6);
      e.mem[_t_2 + 1] = _h_0;
      return term_tsk(FID_String_append, _t_2);
    }
    r0 = term_ctr(CID_SCon, _nd_6);
    r1 = _h_0;
    WL_JMP(FID_String_append);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_num_dec_g_k3)
    WL_POPN(3);
    u32 _f_5 = STK(0);
    u32 _f_6 = STK(1);
    Term _f_7 = STK(2);
    Term _h_1 = r0;
    WL_OPEN
    u64 _nd_7 = heap_alloc(e, 1);
    e.mem[_nd_7 + 0] = rfc_seal(e, _f_6);
    e.mem[_nd_7 + 1] = rfc_seal(e, _f_7);
    if (seq) {
      WL_ROOM(2);
      STK(0) = _f_5;
      STK(1) = FID_pf_num_dec_g_k5;
      WL_PUSHN(2);
    } else {
      u64 _t_5 = task_node(e, FID_pf_num_dec_g_k5, WL_CONT, WL_IDX, 1);
      e.mem[_t_5 + 0] = _f_5;
      WL_CONT = term_tsk(FID_pf_num_dec_g_k5, _t_5);
      WL_IDX = 1;
    }
    if (!DEVICE && !seq && fid_nofk(FID_String_append)) {
      u64 _t_6 = task_node(e, FID_String_append, WL_CONT, WL_IDX, 0);
      e.mem[_t_6 + 0] = term_ctr(CID_SCon, _nd_7);
      e.mem[_t_6 + 1] = _h_1;
      return term_tsk(FID_String_append, _t_6);
    }
    r0 = term_ctr(CID_SCon, _nd_7);
    r1 = _h_1;
    WL_JMP(FID_String_append);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_num_dec_g_k5)
    WL_POPN(1);
    u32 _f_8 = STK(0);
    Term _h_2 = r0;
    WL_OPEN
    if (seq) {
      WL_ROOM(2);
      STK(0) = _f_8;
      STK(1) = FID_pf_num_dec_g_k7;
      WL_PUSHN(2);
    } else {
      u64 _t_7 = task_node(e, FID_pf_num_dec_g_k7, WL_CONT, WL_IDX, 1);
      e.mem[_t_7 + 0] = _f_8;
      WL_CONT = term_tsk(FID_pf_num_dec_g_k7, _t_7);
      WL_IDX = 1;
    }
    if (!DEVICE && !seq && fid_nofk(FID_String_append)) {
      u64 _t_8 = task_node(e, FID_String_append, WL_CONT, WL_IDX, 0);
      e.mem[_t_8 + 0] = term_ctr(CID_SCon, STAT_OFF + 8);
      e.mem[_t_8 + 1] = _h_2;
      return term_tsk(FID_String_append, _t_8);
    }
    r0 = term_ctr(CID_SCon, STAT_OFF + 8);
    r1 = _h_2;
    WL_JMP(FID_String_append);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_num_dec_g_k7)
    WL_POPN(1);
    u32 _f_9 = STK(0);
    Term _h_3 = r0;
    WL_OPEN
    u64 _nd_8 = heap_alloc(e, 1);
    e.mem[_nd_8 + 0] = rfc_seal(e, _f_9);
    e.mem[_nd_8 + 1] = rfc_seal(e, term_pak(CID_SNil, 0));
    if (!DEVICE && !seq && fid_nofk(FID_String_append)) {
      u64 _t_9 = task_node(e, FID_String_append, WL_CONT, WL_IDX, 0);
      e.mem[_t_9 + 0] = term_ctr(CID_SCon, _nd_8);
      e.mem[_t_9 + 1] = _h_3;
      return term_tsk(FID_String_append, _t_9);
    }
    r0 = term_ctr(CID_SCon, _nd_8);
    r1 = _h_3;
    WL_JMP(FID_String_append);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_num_dec_g_k9)
    WL_POPN(1);
    Term _o_26 = STK(0);
    Term _h_4 = r0;
    WL_OPEN
    if (!DEVICE && !seq && fid_nofk(FID_String_append)) {
      u64 _t_13 = task_node(e, FID_String_append, WL_CONT, WL_IDX, 0);
      e.mem[_t_13 + 0] = _o_26;
      e.mem[_t_13 + 1] = _h_4;
      return term_tsk(FID_String_append, _t_13);
    }
    r0 = _o_26;
    r1 = _h_4;
    WL_JMP(FID_String_append);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_U32_show)
    u32 _a_0 = r0;
    WL_OPEN
    u32 _s_0 = U32_BIN(_a_0, ==, 0);
    if (_s_0 == 1) {
      r0 = term_ctr(CID_SCon, STAT_OFF + 0);
      WL_RETN(1);
    } else {
      if (!DEVICE && !seq && fid_nofk(FID_U32_show_go)) {
        u64 _t_0 = task_node(e, FID_U32_show_go, WL_CONT, WL_IDX, 0);
        e.mem[_t_0 + 0] = 10ull;
        e.mem[_t_0 + 1] = _a_0;
        e.mem[_t_0 + 2] = term_pak(CID_SNil, 0);
        return term_tsk(FID_U32_show_go, _t_0);
      }
      r0 = 10ull;
      r1 = _a_0;
      r2 = term_pak(CID_SNil, 0);
      WL_JMP(FID_U32_show_go);
    }
  }}
#endif

#if !DEVICE
  WL_CASE(FID_bytes_app)
    Term _a_0 = r0;
    Term _b_0 = r1;
    WL_OPEN
    WL_SPIN
    if (term_aux(_a_0) == CID_Nil) {
      r0 = _b_0;
      WL_RETN(1);
    } else {
      Term _fb_0[2];
      u64 _sp_0 = ctr_take(e, _a_0, 2, _fb_0);
      Term _f_0 = _fb_0[0];
      Term _f_1 = _fb_0[1];
      spare_free(e, 1, _sp_0);
      if (seq) {
        WL_ROOM(2);
        STK(0) = _f_0;
        STK(1) = FID_bytes_app_k1;
        WL_PUSHN(2);
      } else {
        u64 _t_0 = task_node(e, FID_bytes_app_k1, WL_CONT, WL_IDX, 1);
        e.mem[_t_0 + 0] = _f_0;
        WL_CONT = term_tsk(FID_bytes_app_k1, _t_0);
        WL_IDX = 1;
      }
      r0 = _f_1;
      r1 = _b_0;
      _a_0 = r0;
      _b_0 = r1;
      WL_AGAIN(FID_bytes_app);
    }
    WL_SPUN
  }}
#endif

#if !DEVICE
  WL_CASE(FID_bytes_app_k1)
    WL_POPN(1);
    u32 _f_2 = STK(0);
    Term _h_0 = r0;
    WL_OPEN
    u64 _nd_0 = heap_alloc(e, 1);
    e.mem[_nd_0 + 0] = rfc_seal(e, _f_2);
    e.mem[_nd_0 + 1] = rfc_seal(e, _h_0);
    r0 = term_ctr(CID_Con, _nd_0);
    WL_RETN(1);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_fasta_fa_batch)
    Term _cs_0 = r0;
    u32 _k_0 = r1;
    Term _fa_0 = r2;
    Term _fa_1 = r3;
    WL_OPEN
    Term _o_0[1];
    if (spin_pf_fasta_cl_rev(e, _o_0, _cs_0, term_pak(CID_Nil, 0)) == 0) {
      return 0;
    }
    if (seq) {
      WL_ROOM(4);
      STK(0) = _k_0;
      STK(1) = _fa_0;
      STK(2) = _fa_1;
      STK(3) = FID_pf_fasta_fa_batch_k1;
      WL_PUSHN(4);
    } else {
      u64 _t_0 = task_node(e, FID_pf_fasta_fa_batch_k1, WL_CONT, WL_IDX, 1);
      e.mem[_t_0 + 0] = _k_0;
      e.mem[_t_0 + 1] = _fa_0;
      e.mem[_t_0 + 2] = _fa_1;
      WL_CONT = term_tsk(FID_pf_fasta_fa_batch_k1, _t_0);
      WL_IDX = 3;
    }
    if (!DEVICE && !seq && fid_nofk(FID_pf_fasta_ct_tree)) {
      u64 _t_1 = task_node(e, FID_pf_fasta_ct_tree, WL_CONT, WL_IDX, 0);
      e.mem[_t_1 + 0] = 5ull;
      e.mem[_t_1 + 1] = _o_0[0];
      return term_tsk(FID_pf_fasta_ct_tree, _t_1);
    }
    r0 = 5ull;
    r1 = _o_0[0];
    WL_JMP(FID_pf_fasta_ct_tree);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_fasta_fa_batch_k1)
    WL_POPN(3);
    u32 _k_1 = STK(0);
    Term _fa_2 = STK(1);
    Term _fa_3 = STK(2);
    Term _h_0 = r0;
    Term _h_1 = r1;
    WL_OPEN
    term_sink(e, _h_1);
    if (seq) {
      WL_ROOM(4);
      STK(0) = _k_1;
      STK(1) = _fa_2;
      STK(2) = _fa_3;
      STK(3) = FID_pf_fasta_fa_batch_k3;
      WL_PUSHN(4);
    } else {
      u64 _t_2 = task_node(e, FID_pf_fasta_fa_batch_k3, WL_CONT, WL_IDX, 1);
      e.mem[_t_2 + 0] = _k_1;
      e.mem[_t_2 + 1] = _fa_2;
      e.mem[_t_2 + 2] = _fa_3;
      WL_CONT = term_tsk(FID_pf_fasta_fa_batch_k3, _t_2);
      WL_IDX = 3;
    }
    if (!DEVICE && !seq && fid_nofk(FID_pf_fasta_par_chunks)) {
      u64 _t_3 = task_node(e, FID_pf_fasta_par_chunks, WL_CONT, WL_IDX, 0);
      e.mem[_t_3 + 0] = _h_0;
      e.mem[_t_3 + 1] = _k_1;
      return term_tsk(FID_pf_fasta_par_chunks, _t_3);
    }
    r0 = _h_0;
    r1 = _k_1;
    WL_JMP(FID_pf_fasta_par_chunks);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_fasta_fa_batch_k3)
    WL_POPN(3);
    u32 _k_2 = STK(0);
    Term _fa_4 = STK(1);
    Term _fa_5 = STK(2);
    Term _h_2 = r0;
    WL_OPEN
    if (!DEVICE && !seq && fid_nofk(FID_pf_fasta_co_fold)) {
      u64 _t_4 = task_node(e, FID_pf_fasta_co_fold, WL_CONT, WL_IDX, 0);
      e.mem[_t_4 + 0] = _h_2;
      e.mem[_t_4 + 1] = _k_2;
      e.mem[_t_4 + 2] = _fa_4;
      e.mem[_t_4 + 3] = _fa_5;
      return term_tsk(FID_pf_fasta_co_fold, _t_4);
    }
    r0 = _h_2;
    r1 = _k_2;
    r2 = _fa_4;
    r3 = _fa_5;
    WL_JMP(FID_pf_fasta_co_fold);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_tree_of)
    u32 _n_0 = r0;
    Term _xs_0 = r1;
    WL_OPEN
    Term _o_0[1];
    if (spin_U32_max(e, _o_0, _n_0, 1ull) == 0) {
      return 0;
    }
    Term _o_1[1];
    if (spin_pf_fasta_depth(e, _o_1, (u32)_o_0[0]) == 0) {
      return 0;
    }
    Term _o_2[1];
    if (spin_U32_min(e, _o_2, 10ull, ((u64)(u32)(_o_1[0]))) == 0) {
      return 0;
    }
    if (seq) {
      WL_ROOM(1);
      STK(0) = FID_tree_of_k1;
      WL_PUSHN(1);
    } else {
      u64 _t_0 = task_node(e, FID_tree_of_k1, WL_CONT, WL_IDX, 1);
      WL_CONT = term_tsk(FID_tree_of_k1, _t_0);
      WL_IDX = 0;
    }
    if (!DEVICE && !seq && fid_nofk(FID_pf_core_build_st)) {
      u64 _t_1 = task_node(e, FID_pf_core_build_st, WL_CONT, WL_IDX, 0);
      e.mem[_t_1 + 0] = ((u64)((u32)_o_2[0]));
      e.mem[_t_1 + 1] = 0ull;
      e.mem[_t_1 + 2] = _n_0;
      e.mem[_t_1 + 3] = _xs_0;
      return term_tsk(FID_pf_core_build_st, _t_1);
    }
    r0 = ((u64)((u32)_o_2[0]));
    r1 = 0ull;
    r2 = _n_0;
    r3 = _xs_0;
    WL_JMP(FID_pf_core_build_st);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_tree_of_k1)
    Term _h_0 = r0;
    Term _h_1 = r1;
    WL_OPEN
    Term _o_3[1];
    if (spin_tree_fst(e, _o_3, _h_0, _h_1) == 0) {
      return 0;
    }
    r0 = _o_3[0];
    WL_RETN(1);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_core_count_pass)
    Term _st_0 = r0;
    u32 _c_0 = r1;
    u32 _c_1 = r2;
    u32 _c_2 = r3;
    u32 _c_3 = r4;
    u32 _c_4 = r5;
    u32 _c_5 = r6;
    u32 _c_6 = r7;
    u32 _c_7 = r8;
    u32 _c_8 = r9;
    u32 _c_9 = r10;
    u32 _c_10 = r11;
    u32 _c_11 = r12;
    u32 _c_12 = r13;
    u32 _ly_0 = r14;
    u32 _ly_1 = r15;
    u32 _ly_2 = r16;
    u32 _ly_3 = r17;
    WL_OPEN
    Term _o_0[1];
    if (spin_pf_core_shl(e, _o_0, 1ull, _ly_1) == 0) {
      return 0;
    }
    Term _o_1[1];
    if (spin_pf_core_shl(e, _o_1, 1ull, U32_BIN(_ly_0, +, _ly_1)) == 0) {
      return 0;
    }
    if (seq) {
      WL_ROOM(1);
      STK(0) = FID_pf_core_count_pass_k1;
      WL_PUSHN(1);
    } else {
      u64 _t_0 = task_node(e, FID_pf_core_count_pass_k1, WL_CONT, WL_IDX, 1);
      WL_CONT = term_tsk(FID_pf_core_count_pass_k1, _t_0);
      WL_IDX = 0;
    }
    if (!DEVICE && !seq && fid_nofk(FID_pf_core_par_pass)) {
      u64 _t_1 = task_node(e, FID_pf_core_par_pass, WL_CONT, WL_IDX, 0);
      e.mem[_t_1 + 0] = _st_0;
      e.mem[_t_1 + 1] = 0ull;
      e.mem[_t_1 + 2] = _c_0;
      e.mem[_t_1 + 3] = _c_1;
      e.mem[_t_1 + 4] = _c_2;
      e.mem[_t_1 + 5] = _c_3;
      e.mem[_t_1 + 6] = _c_4;
      e.mem[_t_1 + 7] = _c_5;
      e.mem[_t_1 + 8] = _c_6;
      e.mem[_t_1 + 9] = _c_7;
      e.mem[_t_1 + 10] = _c_8;
      e.mem[_t_1 + 11] = _c_9;
      e.mem[_t_1 + 12] = _c_10;
      e.mem[_t_1 + 13] = _c_11;
      e.mem[_t_1 + 14] = _c_12;
      e.mem[_t_1 + 15] = (u32)_o_0[0];
      e.mem[_t_1 + 16] = (u32)_o_1[0];
      return term_tsk(FID_pf_core_par_pass, _t_1);
    }
    r0 = _st_0;
    r1 = 0ull;
    r2 = _c_0;
    r3 = _c_1;
    r4 = _c_2;
    r5 = _c_3;
    r6 = _c_4;
    r7 = _c_5;
    r8 = _c_6;
    r9 = _c_7;
    r10 = _c_8;
    r11 = _c_9;
    r12 = _c_10;
    r13 = _c_11;
    r14 = _c_12;
    r15 = (u32)_o_0[0];
    r16 = (u32)_o_1[0];
    WL_JMP(FID_pf_core_par_pass);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_core_count_pass_k1)
    Term _h_0 = r0;
    Term _h_1 = r1;
    WL_OPEN
    Term _o_2[1];
    if (spin_pf_core_pr_st(e, _o_2, _h_0, _h_1) == 0) {
      return 0;
    }
    r0 = _o_2[0];
    WL_RETN(1);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_Nat_show_fin)
    Term _g_0 = r0;
    Term _acc_0 = r1;
    u32 _dq_0 = r2;
    Term _dq_1 = r3;
    WL_OPEN
    WL_SPIN
    if (_dq_1 == 0) {
      u64 _nd_0 = heap_alloc(e, 1);
      e.mem[_nd_0 + 0] = rfc_seal(e, _dq_0);
      e.mem[_nd_0 + 1] = rfc_seal(e, _acc_0);
      r0 = term_ctr(CID_SCon, _nd_0);
      WL_RETN(1);
    } else {
      u64 _nd_1 = heap_alloc(e, 1);
      e.mem[_nd_1 + 0] = rfc_seal(e, _dq_0);
      e.mem[_nd_1 + 1] = rfc_seal(e, _acc_0);
      if (_g_0 == 0) {
        Term _acc_1 = term_ctr(CID_SCon, _nd_1);
        r0 = _acc_1;
        WL_RETN(1);
      } else {
        Term _g_1 = (_g_0 - 1);
        Term _acc_2 = term_ctr(CID_SCon, _nd_1);
        Term _a_0 = (10ull == 0 ? 0 : _dq_1 / 10ull);
        Term _a_1 = (10ull == 0 ? _dq_1 : _dq_1 % 10ull);
        Term _o_0[2];
        if (spin_Nat_show_put(e, _o_0, _a_0, _a_1) == 0) {
          return 0;
        }
        r0 = _g_1;
        r1 = _acc_2;
        r2 = (u32)_o_0[0];
        r3 = _o_0[1];
        _g_0 = r0;
        _acc_0 = r1;
        _dq_0 = r2;
        _dq_1 = r3;
        WL_AGAIN(FID_Nat_show_fin);
      }
    }
    WL_SPUN
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_fasta_rb_loop)
    Term _n_0 = r0;
    Term _f_0 = r1;
    Term _cs_0 = r2;
    WL_OPEN
    if (_n_0 == 0) {
      u64 _nd_0 = heap_alloc(e, 1);
      e.mem[_nd_0 + 0] = _f_0;
      e.mem[_nd_0 + 1] = _cs_0;
      r0 = term_clo(FID_pf_fasta_rb_loop_c0, _nd_0);
      WL_RETN(1);
    } else {
      Term _p_0 = (_n_0 - 1);
      u64 _nd_2 = heap_alloc(e, 2);
      e.mem[_nd_2 + 0] = _p_0;
      e.mem[_nd_2 + 1] = _f_0;
      e.mem[_nd_2 + 2] = _cs_0;
      r0 = term_clo(FID_pf_fasta_rb_loop_c1, _nd_2);
      WL_RETN(1);
    }
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_fasta_rb_loop_c0)
    Term _f_1 = r0;
    Term _cs_1 = r1;
    Term _x_0 = r2;
    WL_OPEN
    u64 _nd_1 = heap_alloc(e, 2);
    e.mem[_nd_1 + 0] = _f_1;
    e.mem[_nd_1 + 1] = _cs_1;
    e.mem[_nd_1 + 2] = 0;
    if (!DEVICE && !seq && fid_nofk(FID_IO_pure)) {
      u64 _t_0 = task_node(e, FID_IO_pure, WL_CONT, WL_IDX, 0);
      e.mem[_t_0 + 0] = term_ctr(CID_pf_fasta_RB, _nd_1);
      e.mem[_t_0 + 1] = _x_0;
      return term_tsk(FID_IO_pure, _t_0);
    }
    r0 = term_ctr(CID_pf_fasta_RB, _nd_1);
    r1 = _x_0;
    WL_JMP(FID_IO_pure);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_fasta_rb_loop_c1)
    Term _p_1 = r0;
    Term _f_2 = r1;
    Term _cs_2 = r2;
    Term _x_1 = r3;
    WL_OPEN
    u64 _nd_3 = heap_alloc(e, 1);
    e.mem[_nd_3 + 0] = _f_2;
    e.mem[_nd_3 + 1] = 1048576ull;
    u64 _nd_4 = heap_alloc(e, 1);
    e.mem[_nd_4 + 0] = _p_1;
    e.mem[_nd_4 + 1] = _cs_2;
    if (!DEVICE && !seq && fid_nofk(FID_IO_bind)) {
      u64 _t_7 = task_node(e, FID_IO_bind, WL_CONT, WL_IDX, 0);
      e.mem[_t_7 + 0] = term_clo(FID_File_read_bytes, _nd_3);
      e.mem[_t_7 + 1] = term_clo(FID_pf_fasta_rb_loop_c2, _nd_4);
      e.mem[_t_7 + 2] = _x_1;
      return term_tsk(FID_IO_bind, _t_7);
    }
    r0 = term_clo(FID_File_read_bytes, _nd_3);
    r1 = term_clo(FID_pf_fasta_rb_loop_c2, _nd_4);
    r2 = _x_1;
    WL_JMP(FID_IO_bind);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_fasta_rb_loop_c2)
    Term _p_2 = r0;
    Term _cs_3 = r1;
    Term _x_2 = r2;
    WL_OPEN
    u64 _sp_0 = term_loc(_x_2);
    Term _f_3 = e.mem[_sp_0 + 0];
    Term _f_4 = e.mem[_sp_0 + 1];
    heap_free(e, 1, _sp_0);
    u32 _o_0 = 0;
    Term _o_1 = 0;
    Term _o_2 = 0;
    if (term_aux(_f_4) == CID_Fail) {
      _o_0 = 0;
      u64 _sp_1 = term_loc(_f_4);
      Term _f_5 = e.mem[_sp_1 + 0];
      heap_free(e, 0, _sp_1);
      u64 _sp_2 = term_loc(_f_5);
      Term _f_6 = e.mem[_sp_2 + 0];
      Term _f_7 = e.mem[_sp_2 + 1];
      heap_free(e, 1, _sp_2);
      _o_1 = _f_6;
      _o_2 = _f_7;
    } else {
      _o_0 = 1;
      u64 _sp_3 = term_loc(_f_4);
      Term _f_8 = e.mem[_sp_3 + 0];
      heap_free(e, 0, _sp_3);
      _o_1 = _f_8;
    }
    u64 _nd_5 = heap_alloc(e, 0);
    e.mem[_nd_5 + 0] = _p_2;
    if (_o_0 == 0) {
      term_sink(e, _o_2);
      Term _k_0 = term_clo(FID_pf_fasta_rb_loop_c3, _nd_5);
      term_sink(e, _k_0);
      u64 _nd_7 = heap_alloc(e, 1);
      e.mem[_nd_7 + 0] = _f_3;
      e.mem[_nd_7 + 1] = _cs_3;
      r0 = term_clo(FID_pf_fasta_rb_loop_c5, _nd_7);
      WL_RETN(1);
    } else {
      if (term_aux(_o_1) == CID_Nil) {
        Term _k_1 = term_clo(FID_pf_fasta_rb_loop_c3, _nd_5);
        term_sink(e, _k_1);
        u64 _nd_9 = heap_alloc(e, 1);
        e.mem[_nd_9 + 0] = _f_3;
        e.mem[_nd_9 + 1] = _cs_3;
        r0 = term_clo(FID_pf_fasta_rb_loop_c6, _nd_9);
        WL_RETN(1);
      } else {
        Term _fb_0[2];
        u64 _sp_4 = ctr_take(e, _o_1, 2, _fb_0);
        Term _f_11 = _fb_0[0];
        Term _f_12 = _fb_0[1];
        Term _k_2 = term_clo(FID_pf_fasta_rb_loop_c3, _nd_5);
        spare_free(e, 1, _sp_4);
        if (seq) {
          WL_ROOM(4);
          STK(0) = _f_11;
          STK(1) = _f_12;
          STK(2) = _cs_3;
          STK(3) = FID_pf_fasta_rb_loop_k8;
          WL_PUSHN(4);
        } else {
          u64 _t_4 = task_node(e, FID_pf_fasta_rb_loop_k8, WL_CONT, WL_IDX, 1);
          e.mem[_t_4 + 0] = _f_11;
          e.mem[_t_4 + 1] = _f_12;
          e.mem[_t_4 + 2] = _cs_3;
          WL_CONT = term_tsk(FID_pf_fasta_rb_loop_k8, _t_4);
          WL_IDX = 3;
        }
        if (!DEVICE && !seq && fid_nofk(FID_Clo_apply)) {
          u64 _t_5 = task_node(e, FID_Clo_apply, WL_CONT, WL_IDX, 0);
          e.mem[_t_5 + 0] = _k_2;
          e.mem[_t_5 + 1] = _f_3;
          return term_tsk(FID_Clo_apply, _t_5);
        }
        r0 = _k_2;
        r1 = _f_3;
        WL_JMP(FID_Clo_apply);
      }
    }
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_fasta_rb_loop_c3)
    Term _p_3 = r0;
    Term _x_3 = r1;
    WL_OPEN
    u64 _nd_6 = heap_alloc(e, 1);
    e.mem[_nd_6 + 0] = _p_3;
    e.mem[_nd_6 + 1] = _x_3;
    r0 = term_clo(FID_pf_fasta_rb_loop_c4, _nd_6);
    WL_RETN(1);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_fasta_rb_loop_c4)
    Term _p_4 = r0;
    Term _x_5 = r1;
    Term _x_4 = r2;
    WL_OPEN
    if (!DEVICE && !seq && fid_nofk(FID_pf_fasta_rb_loop)) {
      u64 _t_1 = task_node(e, FID_pf_fasta_rb_loop, WL_CONT, WL_IDX, 0);
      e.mem[_t_1 + 0] = _p_4;
      e.mem[_t_1 + 1] = _x_5;
      e.mem[_t_1 + 2] = _x_4;
      return term_tsk(FID_pf_fasta_rb_loop, _t_1);
    }
    r0 = _p_4;
    r1 = _x_5;
    r2 = _x_4;
    WL_JMP(FID_pf_fasta_rb_loop);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_fasta_rb_loop_c5)
    Term _f_9 = r0;
    Term _cs_4 = r1;
    Term _x_6 = r2;
    WL_OPEN
    u64 _nd_8 = heap_alloc(e, 2);
    e.mem[_nd_8 + 0] = _f_9;
    e.mem[_nd_8 + 1] = _cs_4;
    e.mem[_nd_8 + 2] = 1;
    if (!DEVICE && !seq && fid_nofk(FID_IO_pure)) {
      u64 _t_2 = task_node(e, FID_IO_pure, WL_CONT, WL_IDX, 0);
      e.mem[_t_2 + 0] = term_ctr(CID_pf_fasta_RB, _nd_8);
      e.mem[_t_2 + 1] = _x_6;
      return term_tsk(FID_IO_pure, _t_2);
    }
    r0 = term_ctr(CID_pf_fasta_RB, _nd_8);
    r1 = _x_6;
    WL_JMP(FID_IO_pure);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_fasta_rb_loop_c6)
    Term _f_10 = r0;
    Term _cs_5 = r1;
    Term _x_7 = r2;
    WL_OPEN
    u64 _nd_10 = heap_alloc(e, 2);
    e.mem[_nd_10 + 0] = _f_10;
    e.mem[_nd_10 + 1] = _cs_5;
    e.mem[_nd_10 + 2] = 1;
    if (!DEVICE && !seq && fid_nofk(FID_IO_pure)) {
      u64 _t_3 = task_node(e, FID_IO_pure, WL_CONT, WL_IDX, 0);
      e.mem[_t_3 + 0] = term_ctr(CID_pf_fasta_RB, _nd_10);
      e.mem[_t_3 + 1] = _x_7;
      return term_tsk(FID_IO_pure, _t_3);
    }
    r0 = term_ctr(CID_pf_fasta_RB, _nd_10);
    r1 = _x_7;
    WL_JMP(FID_IO_pure);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_fasta_rb_loop_k8)
    WL_POPN(3);
    u32 _f_13 = STK(0);
    Term _f_14 = STK(1);
    Term _cs_6 = STK(2);
    Term _h_0 = r0;
    WL_OPEN
    u64 _nd_11 = heap_alloc(e, 1);
    e.mem[_nd_11 + 0] = rfc_seal(e, _f_13);
    e.mem[_nd_11 + 1] = rfc_seal(e, _f_14);
    u64 _nd_12 = heap_alloc(e, 1);
    e.mem[_nd_12 + 0] = rfc_seal(e, term_ctr(CID_Con, _nd_11));
    e.mem[_nd_12 + 1] = rfc_seal(e, _cs_6);
    if (!DEVICE && !seq && fid_nofk(FID_Clo_apply)) {
      u64 _t_6 = task_node(e, FID_Clo_apply, WL_CONT, WL_IDX, 0);
      e.mem[_t_6 + 0] = _h_0;
      e.mem[_t_6 + 1] = term_ctr(CID_Con, _nd_12);
      return term_tsk(FID_Clo_apply, _t_6);
    }
    r0 = _h_0;
    r1 = term_ctr(CID_Con, _nd_12);
    WL_JMP(FID_Clo_apply);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_U32_read_go)
    Term _s_0 = r0;
    u32 _acc_0 = r1;
    WL_OPEN
    WL_SPIN
    if (term_aux(_s_0) == CID_SNil) {
      r0 = 1;
      r1 = _acc_0;
      WL_RETN(2);
    } else {
      Term _fb_0[2];
      u64 _sp_0 = ctr_take(e, _s_0, 2, _fb_0);
      u32 _f_0 = _fb_0[0];
      Term _f_1 = _fb_0[1];
      Term _a_0 = U32_BIN(_acc_0, *, 10ull);
      Term _a_1 = U32_BIN(_f_0, -, 48ull);
      u32 _n_0 = U32_BIN(_a_0, +, _a_1);
      Term _a_2 = ((u32)(10ull) == 0 ? 0 : (u64)U32_QUO((u32)(_n_0), (u32)(10ull)));
      u32 _s_1 = U32_BIN(_a_2, ==, _acc_0);
      if (_s_1 == 1) {
        spare_free(e, 1, _sp_0);
        r0 = _f_1;
        r1 = _n_0;
        _s_0 = r0;
        _acc_0 = r1;
        WL_AGAIN(FID_U32_read_go);
      } else {
        term_sink(e, _f_1);
        spare_free(e, 1, _sp_0);
        r0 = 0;
        r1 = 0;
        WL_RETN(2);
      }
    }
    WL_SPUN
  }}
#endif

#if !DEVICE
  WL_CASE(FID_IO_pure)
    Term _x_0 = r0;
    Term _k_0 = r1;
    WL_OPEN
    if (!DEVICE && !seq && fid_nofk(FID_Clo_apply)) {
      u64 _t_0 = task_node(e, FID_Clo_apply, WL_CONT, WL_IDX, 0);
      e.mem[_t_0 + 0] = _k_0;
      e.mem[_t_0 + 1] = _x_0;
      return term_tsk(FID_Clo_apply, _t_0);
    }
    r0 = _k_0;
    r1 = _x_0;
    WL_JMP(FID_Clo_apply);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_fasta_fa_loop)
    Term _n_0 = r0;
    Term _f_0 = r1;
    u32 _k_0 = r2;
    Term _fa_0 = r3;
    Term _fa_1 = r4;
    WL_OPEN
    if (_n_0 == 0) {
      u64 _nd_0 = heap_alloc(e, 2);
      e.mem[_nd_0 + 0] = _f_0;
      e.mem[_nd_0 + 1] = _fa_0;
      e.mem[_nd_0 + 2] = _fa_1;
      r0 = term_clo(FID_pf_fasta_fa_loop_c0, _nd_0);
      WL_RETN(1);
    } else {
      Term _p_0 = (_n_0 - 1);
      if (seq) {
        WL_ROOM(5);
        STK(0) = _p_0;
        STK(1) = _k_0;
        STK(2) = _fa_0;
        STK(3) = _fa_1;
        STK(4) = FID_pf_fasta_fa_loop_k4;
        WL_PUSHN(5);
      } else {
        u64 _t_2 = task_node(e, FID_pf_fasta_fa_loop_k4, WL_CONT, WL_IDX, 1);
        e.mem[_t_2 + 0] = _p_0;
        e.mem[_t_2 + 1] = _k_0;
        e.mem[_t_2 + 2] = _fa_0;
        e.mem[_t_2 + 3] = _fa_1;
        WL_CONT = term_tsk(FID_pf_fasta_fa_loop_k4, _t_2);
        WL_IDX = 4;
      }
      if (!DEVICE && !seq && fid_nofk(FID_pf_fasta_rb_loop)) {
        u64 _t_3 = task_node(e, FID_pf_fasta_rb_loop, WL_CONT, WL_IDX, 0);
        e.mem[_t_3 + 0] = 12ull;
        e.mem[_t_3 + 1] = _f_0;
        e.mem[_t_3 + 2] = term_pak(CID_Nil, 0);
        return term_tsk(FID_pf_fasta_rb_loop, _t_3);
      }
      r0 = 12ull;
      r1 = _f_0;
      r2 = term_pak(CID_Nil, 0);
      WL_JMP(FID_pf_fasta_rb_loop);
    }
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_fasta_fa_loop_c0)
    Term _f_1 = r0;
    Term _fa_2 = r1;
    Term _fa_3 = r2;
    Term _x_0 = r3;
    WL_OPEN
    u64 _nd_1 = heap_alloc(e, 0);
    e.mem[_nd_1 + 0] = _f_1;
    u64 _nd_2 = heap_alloc(e, 1);
    e.mem[_nd_2 + 0] = _fa_2;
    e.mem[_nd_2 + 1] = _fa_3;
    if (!DEVICE && !seq && fid_nofk(FID_IO_bind)) {
      u64 _t_1 = task_node(e, FID_IO_bind, WL_CONT, WL_IDX, 0);
      e.mem[_t_1 + 0] = term_clo(FID_File_close, _nd_1);
      e.mem[_t_1 + 1] = term_clo(FID_pf_fasta_fa_loop_c1, _nd_2);
      e.mem[_t_1 + 2] = _x_0;
      return term_tsk(FID_IO_bind, _t_1);
    }
    r0 = term_clo(FID_File_close, _nd_1);
    r1 = term_clo(FID_pf_fasta_fa_loop_c1, _nd_2);
    r2 = _x_0;
    WL_JMP(FID_IO_bind);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_fasta_fa_loop_c1)
    Term _fa_4 = r0;
    Term _fa_5 = r1;
    Term _x_1 = r2;
    WL_OPEN
    u64 _nd_3 = heap_alloc(e, 1);
    e.mem[_nd_3 + 0] = _fa_4;
    e.mem[_nd_3 + 1] = _fa_5;
    r0 = term_clo(FID_pf_fasta_fa_loop_c2, _nd_3);
    WL_RETN(1);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_fasta_fa_loop_c2)
    Term _fa_6 = r0;
    Term _fa_7 = r1;
    Term _x_2 = r2;
    WL_OPEN
    u64 _nd_4 = heap_alloc(e, 1);
    e.mem[_nd_4 + 0] = _fa_6;
    e.mem[_nd_4 + 1] = _fa_7;
    if (!DEVICE && !seq && fid_nofk(FID_IO_pure)) {
      u64 _t_0 = task_node(e, FID_IO_pure, WL_CONT, WL_IDX, 0);
      e.mem[_t_0 + 0] = term_ctr(CID_pf_fasta_FA, _nd_4);
      e.mem[_t_0 + 1] = _x_2;
      return term_tsk(FID_IO_pure, _t_0);
    }
    r0 = term_ctr(CID_pf_fasta_FA, _nd_4);
    r1 = _x_2;
    WL_JMP(FID_IO_pure);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_fasta_fa_loop_k4)
    WL_POPN(4);
    Term _p_1 = STK(0);
    u32 _k_1 = STK(1);
    Term _fa_8 = STK(2);
    Term _fa_9 = STK(3);
    Term _h_0 = r0;
    WL_OPEN
    u64 _nd_5 = heap_alloc(e, 3);
    e.mem[_nd_5 + 0] = _p_1;
    e.mem[_nd_5 + 1] = _k_1;
    e.mem[_nd_5 + 2] = _fa_8;
    e.mem[_nd_5 + 3] = _fa_9;
    e.mem[_nd_5 + 4] = _h_0;
    r0 = term_clo(FID_pf_fasta_fa_loop_c5, _nd_5);
    WL_RETN(1);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_fasta_fa_loop_c5)
    Term _p_2 = r0;
    u32 _k_2 = r1;
    Term _fa_10 = r2;
    Term _fa_11 = r3;
    Term _h_1 = r4;
    Term _x_3 = r5;
    WL_OPEN
    u64 _nd_6 = heap_alloc(e, 2);
    e.mem[_nd_6 + 0] = _p_2;
    e.mem[_nd_6 + 1] = _k_2;
    e.mem[_nd_6 + 2] = _fa_10;
    e.mem[_nd_6 + 3] = _fa_11;
    if (!DEVICE && !seq && fid_nofk(FID_IO_bind)) {
      u64 _t_14 = task_node(e, FID_IO_bind, WL_CONT, WL_IDX, 0);
      e.mem[_t_14 + 0] = _h_1;
      e.mem[_t_14 + 1] = term_clo(FID_pf_fasta_fa_loop_c6, _nd_6);
      e.mem[_t_14 + 2] = _x_3;
      return term_tsk(FID_IO_bind, _t_14);
    }
    r0 = _h_1;
    r1 = term_clo(FID_pf_fasta_fa_loop_c6, _nd_6);
    r2 = _x_3;
    WL_JMP(FID_IO_bind);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_fasta_fa_loop_c6)
    Term _p_3 = r0;
    u32 _k_3 = r1;
    Term _fa_12 = r2;
    Term _fa_13 = r3;
    Term _x_4 = r4;
    WL_OPEN
    u64 _sp_0 = term_loc(_x_4);
    Term _f_2 = e.mem[_sp_0 + 0];
    Term _f_3 = e.mem[_sp_0 + 1];
    u32 _f_4 = e.mem[_sp_0 + 2];
    heap_free(e, 2, _sp_0);
    u64 _nd_7 = heap_alloc(e, 1);
    e.mem[_nd_7 + 0] = _p_3;
    e.mem[_nd_7 + 1] = _k_3;
    if (_f_4 == 1) {
      Term _kk_0 = term_clo(FID_pf_fasta_fa_loop_c7, _nd_7);
      term_sink(e, _kk_0);
      u64 _nd_9 = heap_alloc(e, 3);
      e.mem[_nd_9 + 0] = _f_2;
      e.mem[_nd_9 + 1] = _f_3;
      e.mem[_nd_9 + 2] = _k_3;
      e.mem[_nd_9 + 3] = _fa_12;
      e.mem[_nd_9 + 4] = _fa_13;
      r0 = term_clo(FID_pf_fasta_fa_loop_c9, _nd_9);
      WL_RETN(1);
    } else {
      Term _kk_1 = term_clo(FID_pf_fasta_fa_loop_c7, _nd_7);
      if (seq) {
        WL_ROOM(5);
        STK(0) = _f_3;
        STK(1) = _k_3;
        STK(2) = _fa_12;
        STK(3) = _fa_13;
        STK(4) = FID_pf_fasta_fa_loop_k15;
        WL_PUSHN(5);
      } else {
        u64 _t_9 = task_node(e, FID_pf_fasta_fa_loop_k15, WL_CONT, WL_IDX, 1);
        e.mem[_t_9 + 0] = _f_3;
        e.mem[_t_9 + 1] = _k_3;
        e.mem[_t_9 + 2] = _fa_12;
        e.mem[_t_9 + 3] = _fa_13;
        WL_CONT = term_tsk(FID_pf_fasta_fa_loop_k15, _t_9);
        WL_IDX = 4;
      }
      if (!DEVICE && !seq && fid_nofk(FID_Clo_apply)) {
        u64 _t_10 = task_node(e, FID_Clo_apply, WL_CONT, WL_IDX, 0);
        e.mem[_t_10 + 0] = _kk_1;
        e.mem[_t_10 + 1] = _f_2;
        return term_tsk(FID_Clo_apply, _t_10);
      }
      r0 = _kk_1;
      r1 = _f_2;
      WL_JMP(FID_Clo_apply);
    }
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_fasta_fa_loop_c7)
    Term _p_4 = r0;
    u32 _k_4 = r1;
    Term _x_5 = r2;
    WL_OPEN
    u64 _nd_8 = heap_alloc(e, 2);
    e.mem[_nd_8 + 0] = _p_4;
    e.mem[_nd_8 + 1] = _k_4;
    e.mem[_nd_8 + 2] = _x_5;
    r0 = term_clo(FID_pf_fasta_fa_loop_c8, _nd_8);
    WL_RETN(1);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_fasta_fa_loop_c8)
    Term _p_5 = r0;
    u32 _k_5 = r1;
    Term _x_7 = r2;
    Term _x_6 = r3;
    WL_OPEN
    u64 _sp_1 = term_loc(_x_6);
    Term _f_5 = e.mem[_sp_1 + 0];
    Term _f_6 = e.mem[_sp_1 + 1];
    heap_free(e, 1, _sp_1);
    if (!DEVICE && !seq && fid_nofk(FID_pf_fasta_fa_loop)) {
      u64 _t_4 = task_node(e, FID_pf_fasta_fa_loop, WL_CONT, WL_IDX, 0);
      e.mem[_t_4 + 0] = _p_5;
      e.mem[_t_4 + 1] = _x_7;
      e.mem[_t_4 + 2] = _k_5;
      e.mem[_t_4 + 3] = _f_5;
      e.mem[_t_4 + 4] = _f_6;
      return term_tsk(FID_pf_fasta_fa_loop, _t_4);
    }
    r0 = _p_5;
    r1 = _x_7;
    r2 = _k_5;
    r3 = _f_5;
    r4 = _f_6;
    WL_JMP(FID_pf_fasta_fa_loop);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_fasta_fa_loop_c9)
    Term _f_7 = r0;
    Term _f_8 = r1;
    u32 _k_6 = r2;
    Term _fa_14 = r3;
    Term _fa_15 = r4;
    Term _x_8 = r5;
    WL_OPEN
    u64 _nd_10 = heap_alloc(e, 0);
    e.mem[_nd_10 + 0] = _f_7;
    u64 _nd_11 = heap_alloc(e, 2);
    e.mem[_nd_11 + 0] = _f_8;
    e.mem[_nd_11 + 1] = _k_6;
    e.mem[_nd_11 + 2] = _fa_14;
    e.mem[_nd_11 + 3] = _fa_15;
    if (!DEVICE && !seq && fid_nofk(FID_IO_bind)) {
      u64 _t_8 = task_node(e, FID_IO_bind, WL_CONT, WL_IDX, 0);
      e.mem[_t_8 + 0] = term_clo(FID_File_close, _nd_10);
      e.mem[_t_8 + 1] = term_clo(FID_pf_fasta_fa_loop_c10, _nd_11);
      e.mem[_t_8 + 2] = _x_8;
      return term_tsk(FID_IO_bind, _t_8);
    }
    r0 = term_clo(FID_File_close, _nd_10);
    r1 = term_clo(FID_pf_fasta_fa_loop_c10, _nd_11);
    r2 = _x_8;
    WL_JMP(FID_IO_bind);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_fasta_fa_loop_c10)
    Term _f_9 = r0;
    u32 _k_7 = r1;
    Term _fa_16 = r2;
    Term _fa_17 = r3;
    Term _x_9 = r4;
    WL_OPEN
    if (seq) {
      WL_ROOM(1);
      STK(0) = FID_pf_fasta_fa_loop_k12;
      WL_PUSHN(1);
    } else {
      u64 _t_5 = task_node(e, FID_pf_fasta_fa_loop_k12, WL_CONT, WL_IDX, 1);
      WL_CONT = term_tsk(FID_pf_fasta_fa_loop_k12, _t_5);
      WL_IDX = 0;
    }
    if (!DEVICE && !seq && fid_nofk(FID_pf_fasta_fa_batch)) {
      u64 _t_6 = task_node(e, FID_pf_fasta_fa_batch, WL_CONT, WL_IDX, 0);
      e.mem[_t_6 + 0] = _f_9;
      e.mem[_t_6 + 1] = _k_7;
      e.mem[_t_6 + 2] = _fa_16;
      e.mem[_t_6 + 3] = _fa_17;
      return term_tsk(FID_pf_fasta_fa_batch, _t_6);
    }
    r0 = _f_9;
    r1 = _k_7;
    r2 = _fa_16;
    r3 = _fa_17;
    WL_JMP(FID_pf_fasta_fa_batch);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_fasta_fa_loop_k12)
    Term _h_2 = r0;
    Term _h_3 = r1;
    WL_OPEN
    u64 _nd_12 = heap_alloc(e, 1);
    e.mem[_nd_12 + 0] = _h_2;
    e.mem[_nd_12 + 1] = _h_3;
    r0 = term_clo(FID_pf_fasta_fa_loop_c13, _nd_12);
    WL_RETN(1);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_fasta_fa_loop_c13)
    Term _h_4 = r0;
    Term _h_5 = r1;
    Term _x_10 = r2;
    WL_OPEN
    u64 _nd_13 = heap_alloc(e, 1);
    e.mem[_nd_13 + 0] = _h_4;
    e.mem[_nd_13 + 1] = _h_5;
    if (!DEVICE && !seq && fid_nofk(FID_IO_pure)) {
      u64 _t_7 = task_node(e, FID_IO_pure, WL_CONT, WL_IDX, 0);
      e.mem[_t_7 + 0] = term_ctr(CID_pf_fasta_FA, _nd_13);
      e.mem[_t_7 + 1] = _x_10;
      return term_tsk(FID_IO_pure, _t_7);
    }
    r0 = term_ctr(CID_pf_fasta_FA, _nd_13);
    r1 = _x_10;
    WL_JMP(FID_IO_pure);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_fasta_fa_loop_k15)
    WL_POPN(4);
    Term _f_10 = STK(0);
    u32 _k_8 = STK(1);
    Term _fa_18 = STK(2);
    Term _fa_19 = STK(3);
    Term _h_6 = r0;
    WL_OPEN
    if (seq) {
      WL_ROOM(2);
      STK(0) = _h_6;
      STK(1) = FID_pf_fasta_fa_loop_k17;
      WL_PUSHN(2);
    } else {
      u64 _t_11 = task_node(e, FID_pf_fasta_fa_loop_k17, WL_CONT, WL_IDX, 1);
      e.mem[_t_11 + 0] = _h_6;
      WL_CONT = term_tsk(FID_pf_fasta_fa_loop_k17, _t_11);
      WL_IDX = 1;
    }
    if (!DEVICE && !seq && fid_nofk(FID_pf_fasta_fa_batch)) {
      u64 _t_12 = task_node(e, FID_pf_fasta_fa_batch, WL_CONT, WL_IDX, 0);
      e.mem[_t_12 + 0] = _f_10;
      e.mem[_t_12 + 1] = _k_8;
      e.mem[_t_12 + 2] = _fa_18;
      e.mem[_t_12 + 3] = _fa_19;
      return term_tsk(FID_pf_fasta_fa_batch, _t_12);
    }
    r0 = _f_10;
    r1 = _k_8;
    r2 = _fa_18;
    r3 = _fa_19;
    WL_JMP(FID_pf_fasta_fa_batch);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_fasta_fa_loop_k17)
    WL_POPN(1);
    Term _h_9 = STK(0);
    Term _h_7 = r0;
    Term _h_8 = r1;
    WL_OPEN
    u64 _nd_14 = heap_alloc(e, 1);
    e.mem[_nd_14 + 0] = _h_7;
    e.mem[_nd_14 + 1] = _h_8;
    if (!DEVICE && !seq && fid_nofk(FID_Clo_apply)) {
      u64 _t_13 = task_node(e, FID_Clo_apply, WL_CONT, WL_IDX, 0);
      e.mem[_t_13 + 0] = _h_9;
      e.mem[_t_13 + 1] = term_ctr(CID_pf_fasta_FA, _nd_14);
      return term_tsk(FID_Clo_apply, _t_13);
    }
    r0 = _h_9;
    r1 = term_ctr(CID_pf_fasta_FA, _nd_14);
    WL_JMP(FID_Clo_apply);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_U32_read)
    Term _s_0 = r0;
    WL_OPEN
    if (term_aux(_s_0) == CID_SNil) {
      r0 = 0;
      r1 = 0;
      WL_RETN(2);
    } else {
      Term _fb_0[2];
      u64 _sp_0 = ctr_take(e, _s_0, 2, _fb_0);
      u32 _f_0 = _fb_0[0];
      Term _f_1 = _fb_0[1];
      u64 _nd_0 = _sp_0 >= HEAP_OFF ? _sp_0 : heap_alloc(e, 1);
      e.mem[_nd_0 + 0] = rfc_seal(e, _f_0);
      e.mem[_nd_0 + 1] = rfc_seal(e, _f_1);
      if (!DEVICE && !seq && fid_nofk(FID_U32_read_go)) {
        u64 _t_0 = task_node(e, FID_U32_read_go, WL_CONT, WL_IDX, 0);
        e.mem[_t_0 + 0] = term_ctr(CID_SCon, _nd_0);
        e.mem[_t_0 + 1] = 0ull;
        return term_tsk(FID_U32_read_go, _t_0);
      }
      r0 = term_ctr(CID_SCon, _nd_0);
      r1 = 0ull;
      WL_JMP(FID_U32_read_go);
    }
  }}
#endif

#if !DEVICE
  WL_CASE(FID_ms_since)
    Term _t0_0 = r0;
    Term _t1_0 = r1;
    WL_OPEN
    Term _n_0 = (_t1_0 < _t0_0 ? 0 : _t1_0 - _t0_0);
    Term _a_0 = (10ull == 0 ? 0 : _n_0 / 10ull);
    Term _a_1 = (10ull == 0 ? _n_0 : _n_0 % 10ull);
    Term _o_0[2];
    if (spin_Nat_show_put(e, _o_0, _a_0, _a_1) == 0) {
      return 0;
    }
    if (!DEVICE && !seq && fid_nofk(FID_Nat_show_fin)) {
      u64 _t_0 = task_node(e, FID_Nat_show_fin, WL_CONT, WL_IDX, 0);
      e.mem[_t_0 + 0] = _n_0;
      e.mem[_t_0 + 1] = term_pak(CID_SNil, 0);
      e.mem[_t_0 + 2] = (u32)_o_0[0];
      e.mem[_t_0 + 3] = _o_0[1];
      return term_tsk(FID_Nat_show_fin, _t_0);
    }
    r0 = _n_0;
    r1 = term_pak(CID_SNil, 0);
    r2 = (u32)_o_0[0];
    r3 = _o_0[1];
    WL_JMP(FID_Nat_show_fin);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_String_append)
    Term _a_0 = r0;
    Term _b_0 = r1;
    WL_OPEN
    WL_SPIN
    if (term_aux(_a_0) == CID_SNil) {
      r0 = _b_0;
      WL_RETN(1);
    } else {
      Term _fb_0[2];
      u64 _sp_0 = ctr_take(e, _a_0, 2, _fb_0);
      u32 _f_0 = _fb_0[0];
      Term _f_1 = _fb_0[1];
      spare_free(e, 1, _sp_0);
      if (seq) {
        WL_ROOM(2);
        STK(0) = _f_0;
        STK(1) = FID_String_append_k1;
        WL_PUSHN(2);
      } else {
        u64 _t_0 = task_node(e, FID_String_append_k1, WL_CONT, WL_IDX, 1);
        e.mem[_t_0 + 0] = _f_0;
        WL_CONT = term_tsk(FID_String_append_k1, _t_0);
        WL_IDX = 1;
      }
      r0 = _f_1;
      r1 = _b_0;
      _a_0 = r0;
      _b_0 = r1;
      WL_AGAIN(FID_String_append);
    }
    WL_SPUN
  }}
#endif

#if !DEVICE
  WL_CASE(FID_String_append_k1)
    WL_POPN(1);
    u32 _f_2 = STK(0);
    Term _h_0 = r0;
    WL_OPEN
    u64 _nd_0 = heap_alloc(e, 1);
    e.mem[_nd_0 + 0] = rfc_seal(e, _f_2);
    e.mem[_nd_0 + 1] = rfc_seal(e, _h_0);
    r0 = term_ctr(CID_SCon, _nd_0);
    WL_RETN(1);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_fasta_read_fasta)
    Term _path_0 = r0;
    u32 _k_0 = r1;
    WL_OPEN
    u64 _nd_0 = heap_alloc(e, 1);
    e.mem[_nd_0 + 0] = _path_0;
    e.mem[_nd_0 + 1] = _k_0;
    r0 = term_clo(FID_pf_fasta_read_fasta_c0, _nd_0);
    WL_RETN(1);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_fasta_read_fasta_c0)
    Term _path_1 = r0;
    u32 _k_1 = r1;
    Term _x_0 = r2;
    WL_OPEN
    u64 _nd_1 = heap_alloc(e, 1);
    e.mem[_nd_1 + 0] = _path_1;
    e.mem[_nd_1 + 1] = term_ctr(CID_SCon, STAT_OFF + 162);
    Term _o_0[1];
    if (spin_IO_try(e, _o_0, term_clo(FID_File_open, _nd_1)) == 0) {
      return 0;
    }
    u64 _nd_2 = heap_alloc(e, 0);
    e.mem[_nd_2 + 0] = _k_1;
    if (!DEVICE && !seq && fid_nofk(FID_IO_bind)) {
      u64 _t_4 = task_node(e, FID_IO_bind, WL_CONT, WL_IDX, 0);
      e.mem[_t_4 + 0] = _o_0[0];
      e.mem[_t_4 + 1] = term_clo(FID_pf_fasta_read_fasta_c1, _nd_2);
      e.mem[_t_4 + 2] = _x_0;
      return term_tsk(FID_IO_bind, _t_4);
    }
    r0 = _o_0[0];
    r1 = term_clo(FID_pf_fasta_read_fasta_c1, _nd_2);
    r2 = _x_0;
    WL_JMP(FID_IO_bind);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_fasta_read_fasta_c1)
    u32 _k_2 = r0;
    Term _x_1 = r1;
    WL_OPEN
    if (seq) {
      WL_ROOM(2);
      STK(0) = _k_2;
      STK(1) = FID_pf_fasta_read_fasta_k3;
      WL_PUSHN(2);
    } else {
      u64 _t_0 = task_node(e, FID_pf_fasta_read_fasta_k3, WL_CONT, WL_IDX, 1);
      e.mem[_t_0 + 0] = _k_2;
      WL_CONT = term_tsk(FID_pf_fasta_read_fasta_k3, _t_0);
      WL_IDX = 1;
    }
    if (!DEVICE && !seq && fid_nofk(FID_pf_fasta_fa_loop)) {
      u64 _t_1 = task_node(e, FID_pf_fasta_fa_loop, WL_CONT, WL_IDX, 0);
      e.mem[_t_1 + 0] = ((u64)(4194304ull));
      e.mem[_t_1 + 1] = _x_1;
      e.mem[_t_1 + 2] = _k_2;
      e.mem[_t_1 + 3] = term_pak(CID_Nil, 0);
      e.mem[_t_1 + 4] = term_pak(CID_pf_fasta_PLNil, 0);
      return term_tsk(FID_pf_fasta_fa_loop, _t_1);
    }
    r0 = ((u64)(4194304ull));
    r1 = _x_1;
    r2 = _k_2;
    r3 = term_pak(CID_Nil, 0);
    r4 = term_pak(CID_pf_fasta_PLNil, 0);
    WL_JMP(FID_pf_fasta_fa_loop);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_fasta_read_fasta_k3)
    WL_POPN(1);
    u32 _k_3 = STK(0);
    Term _h_0 = r0;
    WL_OPEN
    u64 _nd_3 = heap_alloc(e, 1);
    e.mem[_nd_3 + 0] = _k_3;
    e.mem[_nd_3 + 1] = _h_0;
    r0 = term_clo(FID_pf_fasta_read_fasta_c4, _nd_3);
    WL_RETN(1);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_fasta_read_fasta_c4)
    u32 _k_4 = r0;
    Term _h_1 = r1;
    Term _x_2 = r2;
    WL_OPEN
    u64 _nd_4 = heap_alloc(e, 0);
    e.mem[_nd_4 + 0] = _k_4;
    if (!DEVICE && !seq && fid_nofk(FID_IO_bind)) {
      u64 _t_3 = task_node(e, FID_IO_bind, WL_CONT, WL_IDX, 0);
      e.mem[_t_3 + 0] = _h_1;
      e.mem[_t_3 + 1] = term_clo(FID_pf_fasta_read_fasta_c5, _nd_4);
      e.mem[_t_3 + 2] = _x_2;
      return term_tsk(FID_IO_bind, _t_3);
    }
    r0 = _h_1;
    r1 = term_clo(FID_pf_fasta_read_fasta_c5, _nd_4);
    r2 = _x_2;
    WL_JMP(FID_IO_bind);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_fasta_read_fasta_c5)
    u32 _k_5 = r0;
    Term _x_3 = r1;
    WL_OPEN
    u64 _sp_0 = term_loc(_x_3);
    Term _f_0 = e.mem[_sp_0 + 0];
    Term _f_1 = e.mem[_sp_0 + 1];
    heap_free(e, 1, _sp_0);
    u64 _nd_5 = heap_alloc(e, 2);
    e.mem[_nd_5 + 0] = _k_5;
    e.mem[_nd_5 + 1] = _f_0;
    e.mem[_nd_5 + 2] = _f_1;
    r0 = term_clo(FID_pf_fasta_read_fasta_c6, _nd_5);
    WL_RETN(1);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_pf_fasta_read_fasta_c6)
    u32 _k_6 = r0;
    Term _f_2 = r1;
    Term _f_3 = r2;
    Term _x_4 = r3;
    WL_OPEN
    Term _o_1[3];
    if (spin_pf_fasta_fa_parsed(e, _o_1, _k_6, _f_2, _f_3) == 0) {
      return 0;
    }
    u64 _nd_6 = heap_alloc(e, 2);
    e.mem[_nd_6 + 0] = _o_1[0];
    e.mem[_nd_6 + 1] = _o_1[1];
    e.mem[_nd_6 + 2] = (u32)_o_1[2];
    if (!DEVICE && !seq && fid_nofk(FID_IO_pure)) {
      u64 _t_2 = task_node(e, FID_IO_pure, WL_CONT, WL_IDX, 0);
      e.mem[_t_2 + 0] = term_ctr(CID_pf_fasta_Parsed, _nd_6);
      e.mem[_t_2 + 1] = _x_4;
      return term_tsk(FID_IO_pure, _t_2);
    }
    r0 = term_ctr(CID_pf_fasta_Parsed, _nd_6);
    r1 = _x_4;
    WL_JMP(FID_IO_pure);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_u32_or)
    Term _s_0 = r0;
    u32 _d_0 = r1;
    WL_OPEN
    if (seq) {
      WL_ROOM(2);
      STK(0) = _d_0;
      STK(1) = FID_u32_or_k1;
      WL_PUSHN(2);
    } else {
      u64 _t_0 = task_node(e, FID_u32_or_k1, WL_CONT, WL_IDX, 1);
      e.mem[_t_0 + 0] = _d_0;
      WL_CONT = term_tsk(FID_u32_or_k1, _t_0);
      WL_IDX = 1;
    }
    if (!DEVICE && !seq && fid_nofk(FID_U32_read)) {
      u64 _t_1 = task_node(e, FID_U32_read, WL_CONT, WL_IDX, 0);
      e.mem[_t_1 + 0] = _s_0;
      return term_tsk(FID_U32_read, _t_1);
    }
    r0 = _s_0;
    WL_JMP(FID_U32_read);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_u32_or_k1)
    WL_POPN(1);
    u32 _d_1 = STK(0);
    u32 _h_0 = r0;
    u32 _h_1 = r1;
    WL_OPEN
    u32 _o_0 = 0;
    Term _o_1 = 0;
    if (_h_0 == 0) {
      _o_0 = 0;
    } else {
      _o_0 = 1;
      _o_1 = _h_1;
    }
    Term _o_2[1];
    if (spin_Maybe_default(e, _o_2, _o_0, _o_1, _d_1) == 0) {
      return 0;
    }
    r0 = _o_2[0];
    WL_RETN(1);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_is_flag)
    Term _f_0 = r0;
    Term _a_0 = r1;
    Term _b_0 = r2;
    WL_OPEN
    if (seq) {
      WL_ROOM(3);
      STK(0) = _f_0;
      STK(1) = _b_0;
      STK(2) = FID_is_flag_k1;
      WL_PUSHN(3);
    } else {
      u64 _t_0 = task_node(e, FID_is_flag_k1, WL_CONT, WL_IDX, 1);
      e.mem[_t_0 + 0] = _f_0;
      e.mem[_t_0 + 1] = _b_0;
      WL_CONT = term_tsk(FID_is_flag_k1, _t_0);
      WL_IDX = 2;
    }
    if (!DEVICE && !seq && fid_nofk(FID_String_eq)) {
      u64 _t_1 = task_node(e, FID_String_eq, WL_CONT, WL_IDX, 0);
      e.mem[_t_1 + 0] = _f_0;
      e.mem[_t_1 + 1] = _a_0;
      return term_tsk(FID_String_eq, _t_1);
    }
    r0 = _f_0;
    r1 = _a_0;
    WL_JMP(FID_String_eq);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_is_flag_k1)
    WL_POPN(2);
    Term _f_1 = STK(0);
    Term _b_1 = STK(1);
    u32 _h_0 = r0;
    WL_OPEN
    if (seq) {
      WL_ROOM(2);
      STK(0) = _h_0;
      STK(1) = FID_is_flag_k3;
      WL_PUSHN(2);
    } else {
      u64 _t_2 = task_node(e, FID_is_flag_k3, WL_CONT, WL_IDX, 1);
      e.mem[_t_2 + 0] = _h_0;
      WL_CONT = term_tsk(FID_is_flag_k3, _t_2);
      WL_IDX = 1;
    }
    if (!DEVICE && !seq && fid_nofk(FID_String_eq)) {
      u64 _t_3 = task_node(e, FID_String_eq, WL_CONT, WL_IDX, 0);
      e.mem[_t_3 + 0] = _f_1;
      e.mem[_t_3 + 1] = _b_1;
      return term_tsk(FID_String_eq, _t_3);
    }
    r0 = _f_1;
    r1 = _b_1;
    WL_JMP(FID_String_eq);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_is_flag_k3)
    WL_POPN(1);
    u32 _h_2 = STK(0);
    u32 _h_1 = r0;
    WL_OPEN
    r0 = ((_h_2) | (_h_1));
    WL_RETN(1);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_String_eq)
    Term _a_0 = r0;
    Term _b_0 = r1;
    WL_OPEN
    WL_SPIN
    if (term_aux(_a_0) == CID_SNil) {
      if (term_aux(_b_0) == CID_SNil) {
        r0 = 1;
        WL_RETN(1);
      } else {
        Term _fb_0[2];
        u64 _sp_0 = ctr_take(e, _b_0, 2, _fb_0);
        u32 _f_0 = _fb_0[0];
        Term _f_1 = _fb_0[1];
        term_sink(e, _f_1);
        spare_free(e, 1, _sp_0);
        r0 = 0;
        WL_RETN(1);
      }
    } else {
      u64 _sp_1 = term_peek(e.mem, _a_0);
      u32 _f_2 = e.mem[_sp_1 + 0];
      Term _f_3 = e.mem[_sp_1 + 1];
      if (term_aux(_b_0) == CID_SNil) {
        r0 = 0;
        WL_RETN(1);
      } else {
        Term _fb_1[2];
        u64 _sp_2 = ctr_take(e, _b_0, 2, _fb_1);
        u32 _f_4 = _fb_1[0];
        Term _f_5 = _fb_1[1];
        Term _o_0[1];
        if (spin_Char_is_eq(e, _o_0, _f_2, _f_4) == 0) {
          return 0;
        }
        if ((u32)_o_0[0] == 0) {
          term_sink(e, _f_5);
          spare_free(e, 1, _sp_2);
          r0 = 0;
          WL_RETN(1);
        } else {
          spare_free(e, 1, _sp_2);
          r0 = _f_3;
          r1 = _f_5;
          _a_0 = r0;
          _b_0 = r1;
          WL_AGAIN(FID_String_eq);
        }
      }
    }
    WL_SPUN
  }}
#endif

#if !DEVICE
  WL_CASE(FID_set_opt)
    Term _f_0 = r0;
    Term _v_0 = r1;
    Term _o_0 = r2;
    Term _o_1 = r3;
    Term _o_2 = r4;
    Term _o_3 = r5;
    Term _o_4 = r6;
    Term _o_5 = r7;
    Term _o_6 = r8;
    Term _o_7 = r9;
    WL_OPEN
    if (seq) {
      WL_ROOM(11);
      STK(0) = _f_0;
      STK(1) = _v_0;
      STK(2) = _o_0;
      STK(3) = _o_1;
      STK(4) = _o_2;
      STK(5) = _o_3;
      STK(6) = _o_4;
      STK(7) = _o_5;
      STK(8) = _o_6;
      STK(9) = _o_7;
      STK(10) = FID_set_opt_k1;
      WL_PUSHN(11);
    } else {
      u64 _t_0 = task_node(e, FID_set_opt_k1, WL_CONT, WL_IDX, 1);
      e.mem[_t_0 + 0] = _f_0;
      e.mem[_t_0 + 1] = _v_0;
      e.mem[_t_0 + 2] = _o_0;
      e.mem[_t_0 + 3] = _o_1;
      e.mem[_t_0 + 4] = _o_2;
      e.mem[_t_0 + 5] = _o_3;
      e.mem[_t_0 + 6] = _o_4;
      e.mem[_t_0 + 7] = _o_5;
      e.mem[_t_0 + 8] = _o_6;
      e.mem[_t_0 + 9] = _o_7;
      WL_CONT = term_tsk(FID_set_opt_k1, _t_0);
      WL_IDX = 10;
    }
    if (!DEVICE && !seq && fid_nofk(FID_is_flag)) {
      u64 _t_1 = task_node(e, FID_is_flag, WL_CONT, WL_IDX, 0);
      e.mem[_t_1 + 0] = _f_0;
      e.mem[_t_1 + 1] = term_ctr(CID_SCon, STAT_OFF + 496);
      e.mem[_t_1 + 2] = term_ctr(CID_SCon, STAT_OFF + 504);
      return term_tsk(FID_is_flag, _t_1);
    }
    r0 = _f_0;
    r1 = term_ctr(CID_SCon, STAT_OFF + 496);
    r2 = term_ctr(CID_SCon, STAT_OFF + 504);
    WL_JMP(FID_is_flag);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_set_opt_k1)
    WL_POPN(10);
    Term _f_1 = STK(0);
    Term _v_1 = STK(1);
    Term _o_8 = STK(2);
    Term _o_9 = STK(3);
    Term _o_10 = STK(4);
    Term _o_11 = STK(5);
    Term _o_12 = STK(6);
    Term _o_13 = STK(7);
    Term _o_14 = STK(8);
    Term _o_15 = STK(9);
    u32 _h_0 = r0;
    WL_OPEN
    if (seq) {
      WL_ROOM(12);
      STK(0) = _f_1;
      STK(1) = _v_1;
      STK(2) = _o_8;
      STK(3) = _o_9;
      STK(4) = _o_10;
      STK(5) = _o_11;
      STK(6) = _o_12;
      STK(7) = _o_13;
      STK(8) = _o_14;
      STK(9) = _o_15;
      STK(10) = _h_0;
      STK(11) = FID_set_opt_k3;
      WL_PUSHN(12);
    } else {
      u64 _t_2 = task_node(e, FID_set_opt_k3, WL_CONT, WL_IDX, 1);
      e.mem[_t_2 + 0] = _f_1;
      e.mem[_t_2 + 1] = _v_1;
      e.mem[_t_2 + 2] = _o_8;
      e.mem[_t_2 + 3] = _o_9;
      e.mem[_t_2 + 4] = _o_10;
      e.mem[_t_2 + 5] = _o_11;
      e.mem[_t_2 + 6] = _o_12;
      e.mem[_t_2 + 7] = _o_13;
      e.mem[_t_2 + 8] = _o_14;
      e.mem[_t_2 + 9] = _o_15;
      e.mem[_t_2 + 10] = _h_0;
      WL_CONT = term_tsk(FID_set_opt_k3, _t_2);
      WL_IDX = 11;
    }
    if (!DEVICE && !seq && fid_nofk(FID_is_flag)) {
      u64 _t_3 = task_node(e, FID_is_flag, WL_CONT, WL_IDX, 0);
      e.mem[_t_3 + 0] = _f_1;
      e.mem[_t_3 + 1] = term_ctr(CID_SCon, STAT_OFF + 508);
      e.mem[_t_3 + 2] = term_ctr(CID_SCon, STAT_OFF + 518);
      return term_tsk(FID_is_flag, _t_3);
    }
    r0 = _f_1;
    r1 = term_ctr(CID_SCon, STAT_OFF + 508);
    r2 = term_ctr(CID_SCon, STAT_OFF + 518);
    WL_JMP(FID_is_flag);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_set_opt_k3)
    WL_POPN(11);
    Term _f_2 = STK(0);
    Term _v_2 = STK(1);
    Term _o_16 = STK(2);
    Term _o_17 = STK(3);
    Term _o_18 = STK(4);
    Term _o_19 = STK(5);
    Term _o_20 = STK(6);
    Term _o_21 = STK(7);
    Term _o_22 = STK(8);
    Term _o_23 = STK(9);
    u32 _h_2 = STK(10);
    u32 _h_1 = r0;
    WL_OPEN
    if (seq) {
      WL_ROOM(13);
      STK(0) = _f_2;
      STK(1) = _v_2;
      STK(2) = _o_16;
      STK(3) = _o_17;
      STK(4) = _o_18;
      STK(5) = _o_19;
      STK(6) = _o_20;
      STK(7) = _o_21;
      STK(8) = _o_22;
      STK(9) = _o_23;
      STK(10) = _h_2;
      STK(11) = _h_1;
      STK(12) = FID_set_opt_k5;
      WL_PUSHN(13);
    } else {
      u64 _t_4 = task_node(e, FID_set_opt_k5, WL_CONT, WL_IDX, 1);
      e.mem[_t_4 + 0] = _f_2;
      e.mem[_t_4 + 1] = _v_2;
      e.mem[_t_4 + 2] = _o_16;
      e.mem[_t_4 + 3] = _o_17;
      e.mem[_t_4 + 4] = _o_18;
      e.mem[_t_4 + 5] = _o_19;
      e.mem[_t_4 + 6] = _o_20;
      e.mem[_t_4 + 7] = _o_21;
      e.mem[_t_4 + 8] = _o_22;
      e.mem[_t_4 + 9] = _o_23;
      e.mem[_t_4 + 10] = _h_2;
      e.mem[_t_4 + 11] = _h_1;
      WL_CONT = term_tsk(FID_set_opt_k5, _t_4);
      WL_IDX = 12;
    }
    if (!DEVICE && !seq && fid_nofk(FID_is_flag)) {
      u64 _t_5 = task_node(e, FID_is_flag, WL_CONT, WL_IDX, 0);
      e.mem[_t_5 + 0] = _f_2;
      e.mem[_t_5 + 1] = term_ctr(CID_SCon, STAT_OFF + 522);
      e.mem[_t_5 + 2] = term_ctr(CID_SCon, STAT_OFF + 524);
      return term_tsk(FID_is_flag, _t_5);
    }
    r0 = _f_2;
    r1 = term_ctr(CID_SCon, STAT_OFF + 522);
    r2 = term_ctr(CID_SCon, STAT_OFF + 524);
    WL_JMP(FID_is_flag);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_set_opt_k5)
    WL_POPN(12);
    Term _f_3 = STK(0);
    Term _v_3 = STK(1);
    Term _o_24 = STK(2);
    Term _o_25 = STK(3);
    Term _o_26 = STK(4);
    Term _o_27 = STK(5);
    Term _o_28 = STK(6);
    Term _o_29 = STK(7);
    Term _o_30 = STK(8);
    Term _o_31 = STK(9);
    u32 _h_4 = STK(10);
    u32 _h_5 = STK(11);
    u32 _h_3 = r0;
    WL_OPEN
    if (seq) {
      WL_ROOM(14);
      STK(0) = _f_3;
      STK(1) = _v_3;
      STK(2) = _o_24;
      STK(3) = _o_25;
      STK(4) = _o_26;
      STK(5) = _o_27;
      STK(6) = _o_28;
      STK(7) = _o_29;
      STK(8) = _o_30;
      STK(9) = _o_31;
      STK(10) = _h_4;
      STK(11) = _h_5;
      STK(12) = _h_3;
      STK(13) = FID_set_opt_k7;
      WL_PUSHN(14);
    } else {
      u64 _t_6 = task_node(e, FID_set_opt_k7, WL_CONT, WL_IDX, 1);
      e.mem[_t_6 + 0] = _f_3;
      e.mem[_t_6 + 1] = _v_3;
      e.mem[_t_6 + 2] = _o_24;
      e.mem[_t_6 + 3] = _o_25;
      e.mem[_t_6 + 4] = _o_26;
      e.mem[_t_6 + 5] = _o_27;
      e.mem[_t_6 + 6] = _o_28;
      e.mem[_t_6 + 7] = _o_29;
      e.mem[_t_6 + 8] = _o_30;
      e.mem[_t_6 + 9] = _o_31;
      e.mem[_t_6 + 10] = _h_4;
      e.mem[_t_6 + 11] = _h_5;
      e.mem[_t_6 + 12] = _h_3;
      WL_CONT = term_tsk(FID_set_opt_k7, _t_6);
      WL_IDX = 13;
    }
    if (!DEVICE && !seq && fid_nofk(FID_is_flag)) {
      u64 _t_7 = task_node(e, FID_is_flag, WL_CONT, WL_IDX, 0);
      e.mem[_t_7 + 0] = _f_3;
      e.mem[_t_7 + 1] = term_ctr(CID_SCon, STAT_OFF + 546);
      e.mem[_t_7 + 2] = term_ctr(CID_SCon, STAT_OFF + 546);
      return term_tsk(FID_is_flag, _t_7);
    }
    r0 = _f_3;
    r1 = term_ctr(CID_SCon, STAT_OFF + 546);
    r2 = term_ctr(CID_SCon, STAT_OFF + 546);
    WL_JMP(FID_is_flag);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_set_opt_k7)
    WL_POPN(13);
    Term _f_4 = STK(0);
    Term _v_4 = STK(1);
    Term _o_32 = STK(2);
    Term _o_33 = STK(3);
    Term _o_34 = STK(4);
    Term _o_35 = STK(5);
    Term _o_36 = STK(6);
    Term _o_37 = STK(7);
    Term _o_38 = STK(8);
    Term _o_39 = STK(9);
    u32 _h_7 = STK(10);
    u32 _h_8 = STK(11);
    u32 _h_9 = STK(12);
    u32 _h_6 = r0;
    WL_OPEN
    if (seq) {
      WL_ROOM(15);
      STK(0) = _f_4;
      STK(1) = _v_4;
      STK(2) = _o_32;
      STK(3) = _o_33;
      STK(4) = _o_34;
      STK(5) = _o_35;
      STK(6) = _o_36;
      STK(7) = _o_37;
      STK(8) = _o_38;
      STK(9) = _o_39;
      STK(10) = _h_7;
      STK(11) = _h_8;
      STK(12) = _h_9;
      STK(13) = _h_6;
      STK(14) = FID_set_opt_k9;
      WL_PUSHN(15);
    } else {
      u64 _t_8 = task_node(e, FID_set_opt_k9, WL_CONT, WL_IDX, 1);
      e.mem[_t_8 + 0] = _f_4;
      e.mem[_t_8 + 1] = _v_4;
      e.mem[_t_8 + 2] = _o_32;
      e.mem[_t_8 + 3] = _o_33;
      e.mem[_t_8 + 4] = _o_34;
      e.mem[_t_8 + 5] = _o_35;
      e.mem[_t_8 + 6] = _o_36;
      e.mem[_t_8 + 7] = _o_37;
      e.mem[_t_8 + 8] = _o_38;
      e.mem[_t_8 + 9] = _o_39;
      e.mem[_t_8 + 10] = _h_7;
      e.mem[_t_8 + 11] = _h_8;
      e.mem[_t_8 + 12] = _h_9;
      e.mem[_t_8 + 13] = _h_6;
      WL_CONT = term_tsk(FID_set_opt_k9, _t_8);
      WL_IDX = 14;
    }
    if (!DEVICE && !seq && fid_nofk(FID_is_flag)) {
      u64 _t_9 = task_node(e, FID_is_flag, WL_CONT, WL_IDX, 0);
      e.mem[_t_9 + 0] = _f_4;
      e.mem[_t_9 + 1] = term_ctr(CID_SCon, STAT_OFF + 566);
      e.mem[_t_9 + 2] = term_ctr(CID_SCon, STAT_OFF + 566);
      return term_tsk(FID_is_flag, _t_9);
    }
    r0 = _f_4;
    r1 = term_ctr(CID_SCon, STAT_OFF + 566);
    r2 = term_ctr(CID_SCon, STAT_OFF + 566);
    WL_JMP(FID_is_flag);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_set_opt_k9)
    WL_POPN(14);
    Term _f_5 = STK(0);
    Term _v_5 = STK(1);
    Term _o_40 = STK(2);
    Term _o_41 = STK(3);
    Term _o_42 = STK(4);
    Term _o_43 = STK(5);
    Term _o_44 = STK(6);
    Term _o_45 = STK(7);
    Term _o_46 = STK(8);
    Term _o_47 = STK(9);
    u32 _h_11 = STK(10);
    u32 _h_12 = STK(11);
    u32 _h_13 = STK(12);
    u32 _h_14 = STK(13);
    u32 _h_10 = r0;
    WL_OPEN
    if (seq) {
      WL_ROOM(16);
      STK(0) = _f_5;
      STK(1) = _v_5;
      STK(2) = _o_40;
      STK(3) = _o_41;
      STK(4) = _o_42;
      STK(5) = _o_43;
      STK(6) = _o_44;
      STK(7) = _o_45;
      STK(8) = _o_46;
      STK(9) = _o_47;
      STK(10) = _h_11;
      STK(11) = _h_12;
      STK(12) = _h_13;
      STK(13) = _h_14;
      STK(14) = _h_10;
      STK(15) = FID_set_opt_k11;
      WL_PUSHN(16);
    } else {
      u64 _t_10 = task_node(e, FID_set_opt_k11, WL_CONT, WL_IDX, 1);
      e.mem[_t_10 + 0] = _f_5;
      e.mem[_t_10 + 1] = _v_5;
      e.mem[_t_10 + 2] = _o_40;
      e.mem[_t_10 + 3] = _o_41;
      e.mem[_t_10 + 4] = _o_42;
      e.mem[_t_10 + 5] = _o_43;
      e.mem[_t_10 + 6] = _o_44;
      e.mem[_t_10 + 7] = _o_45;
      e.mem[_t_10 + 8] = _o_46;
      e.mem[_t_10 + 9] = _o_47;
      e.mem[_t_10 + 10] = _h_11;
      e.mem[_t_10 + 11] = _h_12;
      e.mem[_t_10 + 12] = _h_13;
      e.mem[_t_10 + 13] = _h_14;
      e.mem[_t_10 + 14] = _h_10;
      WL_CONT = term_tsk(FID_set_opt_k11, _t_10);
      WL_IDX = 15;
    }
    if (!DEVICE && !seq && fid_nofk(FID_is_flag)) {
      u64 _t_11 = task_node(e, FID_is_flag, WL_CONT, WL_IDX, 0);
      e.mem[_t_11 + 0] = _f_5;
      e.mem[_t_11 + 1] = term_ctr(CID_SCon, STAT_OFF + 588);
      e.mem[_t_11 + 2] = term_ctr(CID_SCon, STAT_OFF + 588);
      return term_tsk(FID_is_flag, _t_11);
    }
    r0 = _f_5;
    r1 = term_ctr(CID_SCon, STAT_OFF + 588);
    r2 = term_ctr(CID_SCon, STAT_OFF + 588);
    WL_JMP(FID_is_flag);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_set_opt_k11)
    WL_POPN(15);
    Term _f_6 = STK(0);
    Term _v_6 = STK(1);
    Term _o_48 = STK(2);
    Term _o_49 = STK(3);
    Term _o_50 = STK(4);
    Term _o_51 = STK(5);
    Term _o_52 = STK(6);
    Term _o_53 = STK(7);
    Term _o_54 = STK(8);
    Term _o_55 = STK(9);
    u32 _h_16 = STK(10);
    u32 _h_17 = STK(11);
    u32 _h_18 = STK(12);
    u32 _h_19 = STK(13);
    u32 _h_20 = STK(14);
    u32 _h_15 = r0;
    WL_OPEN
    if (seq) {
      WL_ROOM(17);
      STK(0) = _f_6;
      STK(1) = _v_6;
      STK(2) = _o_48;
      STK(3) = _o_49;
      STK(4) = _o_50;
      STK(5) = _o_51;
      STK(6) = _o_52;
      STK(7) = _o_53;
      STK(8) = _o_54;
      STK(9) = _o_55;
      STK(10) = _h_16;
      STK(11) = _h_17;
      STK(12) = _h_18;
      STK(13) = _h_19;
      STK(14) = _h_20;
      STK(15) = _h_15;
      STK(16) = FID_set_opt_k13;
      WL_PUSHN(17);
    } else {
      u64 _t_12 = task_node(e, FID_set_opt_k13, WL_CONT, WL_IDX, 1);
      e.mem[_t_12 + 0] = _f_6;
      e.mem[_t_12 + 1] = _v_6;
      e.mem[_t_12 + 2] = _o_48;
      e.mem[_t_12 + 3] = _o_49;
      e.mem[_t_12 + 4] = _o_50;
      e.mem[_t_12 + 5] = _o_51;
      e.mem[_t_12 + 6] = _o_52;
      e.mem[_t_12 + 7] = _o_53;
      e.mem[_t_12 + 8] = _o_54;
      e.mem[_t_12 + 9] = _o_55;
      e.mem[_t_12 + 10] = _h_16;
      e.mem[_t_12 + 11] = _h_17;
      e.mem[_t_12 + 12] = _h_18;
      e.mem[_t_12 + 13] = _h_19;
      e.mem[_t_12 + 14] = _h_20;
      e.mem[_t_12 + 15] = _h_15;
      WL_CONT = term_tsk(FID_set_opt_k13, _t_12);
      WL_IDX = 16;
    }
    if (!DEVICE && !seq && fid_nofk(FID_is_flag)) {
      u64 _t_13 = task_node(e, FID_is_flag, WL_CONT, WL_IDX, 0);
      e.mem[_t_13 + 0] = _f_6;
      e.mem[_t_13 + 1] = term_ctr(CID_SCon, STAT_OFF + 618);
      e.mem[_t_13 + 2] = term_ctr(CID_SCon, STAT_OFF + 618);
      return term_tsk(FID_is_flag, _t_13);
    }
    r0 = _f_6;
    r1 = term_ctr(CID_SCon, STAT_OFF + 618);
    r2 = term_ctr(CID_SCon, STAT_OFF + 618);
    WL_JMP(FID_is_flag);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_set_opt_k13)
    WL_POPN(16);
    Term _f_7 = STK(0);
    Term _v_7 = STK(1);
    Term _o_56 = STK(2);
    Term _o_57 = STK(3);
    Term _o_58 = STK(4);
    Term _o_59 = STK(5);
    Term _o_60 = STK(6);
    Term _o_61 = STK(7);
    Term _o_62 = STK(8);
    Term _o_63 = STK(9);
    u32 _h_22 = STK(10);
    u32 _h_23 = STK(11);
    u32 _h_24 = STK(12);
    u32 _h_25 = STK(13);
    u32 _h_26 = STK(14);
    u32 _h_27 = STK(15);
    u32 _h_21 = r0;
    WL_OPEN
    if (seq) {
      WL_ROOM(18);
      STK(0) = _f_7;
      STK(1) = _v_7;
      STK(2) = _o_56;
      STK(3) = _o_57;
      STK(4) = _o_58;
      STK(5) = _o_59;
      STK(6) = _o_60;
      STK(7) = _o_61;
      STK(8) = _o_62;
      STK(9) = _o_63;
      STK(10) = _h_22;
      STK(11) = _h_23;
      STK(12) = _h_24;
      STK(13) = _h_25;
      STK(14) = _h_26;
      STK(15) = _h_27;
      STK(16) = _h_21;
      STK(17) = FID_set_opt_k15;
      WL_PUSHN(18);
    } else {
      u64 _t_14 = task_node(e, FID_set_opt_k15, WL_CONT, WL_IDX, 1);
      e.mem[_t_14 + 0] = _f_7;
      e.mem[_t_14 + 1] = _v_7;
      e.mem[_t_14 + 2] = _o_56;
      e.mem[_t_14 + 3] = _o_57;
      e.mem[_t_14 + 4] = _o_58;
      e.mem[_t_14 + 5] = _o_59;
      e.mem[_t_14 + 6] = _o_60;
      e.mem[_t_14 + 7] = _o_61;
      e.mem[_t_14 + 8] = _o_62;
      e.mem[_t_14 + 9] = _o_63;
      e.mem[_t_14 + 10] = _h_22;
      e.mem[_t_14 + 11] = _h_23;
      e.mem[_t_14 + 12] = _h_24;
      e.mem[_t_14 + 13] = _h_25;
      e.mem[_t_14 + 14] = _h_26;
      e.mem[_t_14 + 15] = _h_27;
      e.mem[_t_14 + 16] = _h_21;
      WL_CONT = term_tsk(FID_set_opt_k15, _t_14);
      WL_IDX = 17;
    }
    if (!DEVICE && !seq && fid_nofk(FID_is_flag)) {
      u64 _t_15 = task_node(e, FID_is_flag, WL_CONT, WL_IDX, 0);
      e.mem[_t_15 + 0] = _f_7;
      e.mem[_t_15 + 1] = term_ctr(CID_SCon, STAT_OFF + 636);
      e.mem[_t_15 + 2] = term_ctr(CID_SCon, STAT_OFF + 636);
      return term_tsk(FID_is_flag, _t_15);
    }
    r0 = _f_7;
    r1 = term_ctr(CID_SCon, STAT_OFF + 636);
    r2 = term_ctr(CID_SCon, STAT_OFF + 636);
    WL_JMP(FID_is_flag);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_set_opt_k15)
    WL_POPN(17);
    Term _f_8 = STK(0);
    Term _v_8 = STK(1);
    Term _o_64 = STK(2);
    Term _o_65 = STK(3);
    Term _o_66 = STK(4);
    Term _o_67 = STK(5);
    Term _o_68 = STK(6);
    Term _o_69 = STK(7);
    Term _o_70 = STK(8);
    Term _o_71 = STK(9);
    u32 _h_29 = STK(10);
    u32 _h_30 = STK(11);
    u32 _h_31 = STK(12);
    u32 _h_32 = STK(13);
    u32 _h_33 = STK(14);
    u32 _h_34 = STK(15);
    u32 _h_35 = STK(16);
    u32 _h_28 = r0;
    WL_OPEN
    term_sink(e, _f_8);
    _v_8 = term_keep(e, _v_8, 1);
    Term _o_72[1];
    if (spin_pick_s(e, _o_72, _h_29, _v_8, _o_64) == 0) {
      return 0;
    }
    _v_8 = term_keep(e, _v_8, 1);
    Term _o_73[1];
    if (spin_pick_s(e, _o_73, _h_30, _v_8, _o_65) == 0) {
      return 0;
    }
    _v_8 = term_keep(e, _v_8, 1);
    Term _o_74[1];
    if (spin_pick_s(e, _o_74, _h_31, _v_8, _o_66) == 0) {
      return 0;
    }
    _v_8 = term_keep(e, _v_8, 1);
    Term _o_75[1];
    if (spin_pick_s(e, _o_75, _h_32, _v_8, _o_67) == 0) {
      return 0;
    }
    _v_8 = term_keep(e, _v_8, 1);
    Term _o_76[1];
    if (spin_pick_s(e, _o_76, _h_33, _v_8, _o_68) == 0) {
      return 0;
    }
    _v_8 = term_keep(e, _v_8, 1);
    Term _o_77[1];
    if (spin_pick_s(e, _o_77, _h_34, _v_8, _o_69) == 0) {
      return 0;
    }
    _v_8 = term_keep(e, _v_8, 1);
    Term _o_78[1];
    if (spin_pick_s(e, _o_78, _h_35, _v_8, _o_70) == 0) {
      return 0;
    }
    Term _o_79[1];
    if (spin_pick_s(e, _o_79, _h_28, _v_8, _o_71) == 0) {
      return 0;
    }
    r0 = _o_72[0];
    r1 = _o_73[0];
    r2 = _o_74[0];
    r3 = _o_75[0];
    r4 = _o_76[0];
    r5 = _o_77[0];
    r6 = _o_78[0];
    r7 = _o_79[0];
    WL_RETN(8);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_parse_args)
    Term _xs_0 = r0;
    Term _o_0 = r1;
    Term _o_1 = r2;
    Term _o_2 = r3;
    Term _o_3 = r4;
    Term _o_4 = r5;
    Term _o_5 = r6;
    Term _o_6 = r7;
    Term _o_7 = r8;
    WL_OPEN
    if (term_aux(_xs_0) == CID_Nil) {
      r0 = _o_0;
      r1 = _o_1;
      r2 = _o_2;
      r3 = _o_3;
      r4 = _o_4;
      r5 = _o_5;
      r6 = _o_6;
      r7 = _o_7;
      WL_RETN(8);
    } else {
      Term _fb_0[2];
      u64 _sp_0 = ctr_take(e, _xs_0, 2, _fb_0);
      Term _f_0 = _fb_0[0];
      Term _f_1 = _fb_0[1];
      if (term_aux(_f_1) == CID_Nil) {
        term_sink(e, _f_0);
        spare_free(e, 1, _sp_0);
        r0 = _o_0;
        r1 = _o_1;
        r2 = _o_2;
        r3 = _o_3;
        r4 = _o_4;
        r5 = _o_5;
        r6 = _o_6;
        r7 = _o_7;
        WL_RETN(8);
      } else {
        Term _fb_1[2];
        u64 _sp_1 = ctr_take(e, _f_1, 2, _fb_1);
        Term _f_2 = _fb_1[0];
        Term _f_3 = _fb_1[1];
        spare_free(e, 1, _sp_1);
        spare_free(e, 1, _sp_0);
        if (seq) {
          WL_ROOM(2);
          STK(0) = _f_3;
          STK(1) = FID_parse_args_k1;
          WL_PUSHN(2);
        } else {
          u64 _t_0 = task_node(e, FID_parse_args_k1, WL_CONT, WL_IDX, 1);
          e.mem[_t_0 + 0] = _f_3;
          WL_CONT = term_tsk(FID_parse_args_k1, _t_0);
          WL_IDX = 1;
        }
        if (!DEVICE && !seq && fid_nofk(FID_set_opt)) {
          u64 _t_1 = task_node(e, FID_set_opt, WL_CONT, WL_IDX, 0);
          e.mem[_t_1 + 0] = _f_0;
          e.mem[_t_1 + 1] = _f_2;
          e.mem[_t_1 + 2] = _o_0;
          e.mem[_t_1 + 3] = _o_1;
          e.mem[_t_1 + 4] = _o_2;
          e.mem[_t_1 + 5] = _o_3;
          e.mem[_t_1 + 6] = _o_4;
          e.mem[_t_1 + 7] = _o_5;
          e.mem[_t_1 + 8] = _o_6;
          e.mem[_t_1 + 9] = _o_7;
          return term_tsk(FID_set_opt, _t_1);
        }
        r0 = _f_0;
        r1 = _f_2;
        r2 = _o_0;
        r3 = _o_1;
        r4 = _o_2;
        r5 = _o_3;
        r6 = _o_4;
        r7 = _o_5;
        r8 = _o_6;
        r9 = _o_7;
        WL_JMP(FID_set_opt);
      }
    }
  }}
#endif

#if !DEVICE
  WL_CASE(FID_parse_args_k1)
    WL_POPN(1);
    Term _f_4 = STK(0);
    Term _h_0 = r0;
    Term _h_1 = r1;
    Term _h_2 = r2;
    Term _h_3 = r3;
    Term _h_4 = r4;
    Term _h_5 = r5;
    Term _h_6 = r6;
    Term _h_7 = r7;
    WL_OPEN
    if (!DEVICE && !seq && fid_nofk(FID_parse_args)) {
      u64 _t_2 = task_node(e, FID_parse_args, WL_CONT, WL_IDX, 0);
      e.mem[_t_2 + 0] = _f_4;
      e.mem[_t_2 + 1] = _h_0;
      e.mem[_t_2 + 2] = _h_1;
      e.mem[_t_2 + 3] = _h_2;
      e.mem[_t_2 + 4] = _h_3;
      e.mem[_t_2 + 5] = _h_4;
      e.mem[_t_2 + 6] = _h_5;
      e.mem[_t_2 + 7] = _h_6;
      e.mem[_t_2 + 8] = _h_7;
      return term_tsk(FID_parse_args, _t_2);
    }
    r0 = _f_4;
    r1 = _h_0;
    r2 = _h_1;
    r3 = _h_2;
    r4 = _h_3;
    r5 = _h_4;
    r6 = _h_5;
    r7 = _h_6;
    r8 = _h_7;
    WL_JMP(FID_parse_args);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_IO_bind)
    Term _m_0 = r0;
    Term _f_0 = r1;
    Term _k_0 = r2;
    WL_OPEN
    u64 _nd_0 = heap_alloc(e, 1);
    e.mem[_nd_0 + 0] = _f_0;
    e.mem[_nd_0 + 1] = _k_0;
    if (!DEVICE && !seq && fid_nofk(FID_Clo_apply)) {
      u64 _t_3 = task_node(e, FID_Clo_apply, WL_CONT, WL_IDX, 0);
      e.mem[_t_3 + 0] = _m_0;
      e.mem[_t_3 + 1] = term_clo(FID_IO_bind_c0, _nd_0);
      return term_tsk(FID_Clo_apply, _t_3);
    }
    r0 = _m_0;
    r1 = term_clo(FID_IO_bind_c0, _nd_0);
    WL_JMP(FID_Clo_apply);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_IO_bind_c0)
    Term _f_1 = r0;
    Term _k_1 = r1;
    Term _x_0 = r2;
    WL_OPEN
    if (seq) {
      WL_ROOM(2);
      STK(0) = _k_1;
      STK(1) = FID_IO_bind_k2;
      WL_PUSHN(2);
    } else {
      u64 _t_0 = task_node(e, FID_IO_bind_k2, WL_CONT, WL_IDX, 1);
      e.mem[_t_0 + 0] = _k_1;
      WL_CONT = term_tsk(FID_IO_bind_k2, _t_0);
      WL_IDX = 1;
    }
    if (!DEVICE && !seq && fid_nofk(FID_Clo_apply)) {
      u64 _t_1 = task_node(e, FID_Clo_apply, WL_CONT, WL_IDX, 0);
      e.mem[_t_1 + 0] = _f_1;
      e.mem[_t_1 + 1] = _x_0;
      return term_tsk(FID_Clo_apply, _t_1);
    }
    r0 = _f_1;
    r1 = _x_0;
    WL_JMP(FID_Clo_apply);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_IO_bind_k2)
    WL_POPN(1);
    Term _k_2 = STK(0);
    Term _h_0 = r0;
    WL_OPEN
    if (!DEVICE && !seq && fid_nofk(FID_Clo_apply)) {
      u64 _t_2 = task_node(e, FID_Clo_apply, WL_CONT, WL_IDX, 0);
      e.mem[_t_2 + 0] = _h_0;
      e.mem[_t_2 + 1] = _k_2;
      return term_tsk(FID_Clo_apply, _t_2);
    }
    r0 = _h_0;
    r1 = _k_2;
    WL_JMP(FID_Clo_apply);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_main)
    WL_OPEN
    r0 = term_clo(FID_main_c0, 0);
    WL_RETN(1);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_main_c0)
    Term _x_0 = r0;
    WL_OPEN
    if (!DEVICE && !seq && fid_nofk(FID_IO_bind)) {
      u64 _t_54 = task_node(e, FID_IO_bind, WL_CONT, WL_IDX, 0);
      e.mem[_t_54 + 0] = term_clo(FID_IO_args, 0);
      e.mem[_t_54 + 1] = term_clo(FID_main_c1, 0);
      e.mem[_t_54 + 2] = _x_0;
      return term_tsk(FID_IO_bind, _t_54);
    }
    r0 = term_clo(FID_IO_args, 0);
    r1 = term_clo(FID_main_c1, 0);
    r2 = _x_0;
    WL_JMP(FID_IO_bind);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_main_c1)
    Term _x_1 = r0;
    WL_OPEN
    Term _o_0[1];
    if (spin_drop1(e, _o_0, _x_1) == 0) {
      return 0;
    }
    if (seq) {
      WL_ROOM(1);
      STK(0) = FID_main_k3;
      WL_PUSHN(1);
    } else {
      u64 _t_0 = task_node(e, FID_main_k3, WL_CONT, WL_IDX, 1);
      WL_CONT = term_tsk(FID_main_k3, _t_0);
      WL_IDX = 0;
    }
    if (!DEVICE && !seq && fid_nofk(FID_parse_args)) {
      u64 _t_1 = task_node(e, FID_parse_args, WL_CONT, WL_IDX, 0);
      e.mem[_t_1 + 0] = _o_0[0];
      e.mem[_t_1 + 1] = term_pak(CID_SNil, 0);
      e.mem[_t_1 + 2] = term_pak(CID_SNil, 0);
      e.mem[_t_1 + 3] = term_ctr(CID_SCon, STAT_OFF + 640);
      e.mem[_t_1 + 4] = term_ctr(CID_SCon, STAT_OFF + 642);
      e.mem[_t_1 + 5] = term_ctr(CID_SCon, STAT_OFF + 648);
      e.mem[_t_1 + 6] = term_ctr(CID_SCon, STAT_OFF + 0);
      e.mem[_t_1 + 7] = term_ctr(CID_SCon, STAT_OFF + 650);
      e.mem[_t_1 + 8] = term_ctr(CID_SCon, STAT_OFF + 0);
      return term_tsk(FID_parse_args, _t_1);
    }
    r0 = _o_0[0];
    r1 = term_pak(CID_SNil, 0);
    r2 = term_pak(CID_SNil, 0);
    r3 = term_ctr(CID_SCon, STAT_OFF + 640);
    r4 = term_ctr(CID_SCon, STAT_OFF + 642);
    r5 = term_ctr(CID_SCon, STAT_OFF + 648);
    r6 = term_ctr(CID_SCon, STAT_OFF + 0);
    r7 = term_ctr(CID_SCon, STAT_OFF + 650);
    r8 = term_ctr(CID_SCon, STAT_OFF + 0);
    WL_JMP(FID_parse_args);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_main_k3)
    Term _o_1 = r0;
    Term _o_2 = r1;
    Term _o_3 = r2;
    Term _o_4 = r3;
    Term _o_5 = r4;
    Term _o_6 = r5;
    Term _o_7 = r6;
    Term _o_8 = r7;
    WL_OPEN
    if (seq) {
      WL_ROOM(9);
      STK(0) = _o_1;
      STK(1) = _o_2;
      STK(2) = _o_3;
      STK(3) = _o_4;
      STK(4) = _o_5;
      STK(5) = _o_6;
      STK(6) = _o_7;
      STK(7) = _o_8;
      STK(8) = FID_main_k5;
      WL_PUSHN(9);
    } else {
      u64 _t_2 = task_node(e, FID_main_k5, WL_CONT, WL_IDX, 1);
      e.mem[_t_2 + 0] = _o_1;
      e.mem[_t_2 + 1] = _o_2;
      e.mem[_t_2 + 2] = _o_3;
      e.mem[_t_2 + 3] = _o_4;
      e.mem[_t_2 + 4] = _o_5;
      e.mem[_t_2 + 5] = _o_6;
      e.mem[_t_2 + 6] = _o_7;
      e.mem[_t_2 + 7] = _o_8;
      WL_CONT = term_tsk(FID_main_k5, _t_2);
      WL_IDX = 8;
    }
    if (!DEVICE && !seq && fid_nofk(FID_String_eq)) {
      u64 _t_3 = task_node(e, FID_String_eq, WL_CONT, WL_IDX, 0);
      e.mem[_t_3 + 0] = _o_1;
      e.mem[_t_3 + 1] = term_pak(CID_SNil, 0);
      return term_tsk(FID_String_eq, _t_3);
    }
    r0 = _o_1;
    r1 = term_pak(CID_SNil, 0);
    WL_JMP(FID_String_eq);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_main_k5)
    WL_POPN(8);
    Term _o_9 = STK(0);
    Term _o_10 = STK(1);
    Term _o_11 = STK(2);
    Term _o_12 = STK(3);
    Term _o_13 = STK(4);
    Term _o_14 = STK(5);
    Term _o_15 = STK(6);
    Term _o_16 = STK(7);
    u32 _h_0 = r0;
    WL_OPEN
    if (_h_0 == 1) {
      term_sink(e, _o_9);
      term_sink(e, _o_10);
      term_sink(e, _o_11);
      term_sink(e, _o_12);
      term_sink(e, _o_13);
      term_sink(e, _o_14);
      term_sink(e, _o_15);
      term_sink(e, _o_16);
      u64 _nd_0 = heap_alloc(e, 0);
      e.mem[_nd_0 + 0] = term_ctr(CID_SCon, STAT_OFF + 492);
      r0 = term_clo(FID_IO_print_err, _nd_0);
      WL_RETN(1);
    } else {
      _o_11 = term_keep(e, _o_11, 1);
      if (seq) {
        WL_ROOM(9);
        STK(0) = _o_9;
        STK(1) = _o_10;
        STK(2) = _o_11;
        STK(3) = _o_12;
        STK(4) = _o_13;
        STK(5) = _o_14;
        STK(6) = _o_15;
        STK(7) = _o_16;
        STK(8) = FID_main_k7;
        WL_PUSHN(9);
      } else {
        u64 _t_4 = task_node(e, FID_main_k7, WL_CONT, WL_IDX, 1);
        e.mem[_t_4 + 0] = _o_9;
        e.mem[_t_4 + 1] = _o_10;
        e.mem[_t_4 + 2] = _o_11;
        e.mem[_t_4 + 3] = _o_12;
        e.mem[_t_4 + 4] = _o_13;
        e.mem[_t_4 + 5] = _o_14;
        e.mem[_t_4 + 6] = _o_15;
        e.mem[_t_4 + 7] = _o_16;
        WL_CONT = term_tsk(FID_main_k7, _t_4);
        WL_IDX = 8;
      }
      if (!DEVICE && !seq && fid_nofk(FID_u32_or)) {
        u64 _t_5 = task_node(e, FID_u32_or, WL_CONT, WL_IDX, 0);
        e.mem[_t_5 + 0] = _o_11;
        e.mem[_t_5 + 1] = 25ull;
        return term_tsk(FID_u32_or, _t_5);
      }
      r0 = _o_11;
      r1 = 25ull;
      WL_JMP(FID_u32_or);
    }
  }}
#endif

#if !DEVICE
  WL_CASE(FID_main_k7)
    WL_POPN(8);
    Term _o_17 = STK(0);
    Term _o_18 = STK(1);
    Term _o_19 = STK(2);
    Term _o_20 = STK(3);
    Term _o_21 = STK(4);
    Term _o_22 = STK(5);
    Term _o_23 = STK(6);
    Term _o_24 = STK(7);
    u32 _k_0 = r0;
    WL_OPEN
    u64 _nd_1 = heap_alloc(e, 4);
    e.mem[_nd_1 + 0] = _o_17;
    e.mem[_nd_1 + 1] = _o_18;
    e.mem[_nd_1 + 2] = _o_19;
    e.mem[_nd_1 + 3] = _o_20;
    e.mem[_nd_1 + 4] = _o_21;
    e.mem[_nd_1 + 5] = _o_22;
    e.mem[_nd_1 + 6] = _o_23;
    e.mem[_nd_1 + 7] = _o_24;
    e.mem[_nd_1 + 8] = _k_0;
    r0 = term_clo(FID_main_c8, _nd_1);
    WL_RETN(1);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_main_c8)
    Term _o_25 = r0;
    Term _o_26 = r1;
    Term _o_27 = r2;
    Term _o_28 = r3;
    Term _o_29 = r4;
    Term _o_30 = r5;
    Term _o_31 = r6;
    Term _o_32 = r7;
    u32 _k_1 = r8;
    Term _x_2 = r9;
    WL_OPEN
    u64 _nd_2 = heap_alloc(e, 4);
    e.mem[_nd_2 + 0] = _o_25;
    e.mem[_nd_2 + 1] = _o_26;
    e.mem[_nd_2 + 2] = _o_27;
    e.mem[_nd_2 + 3] = _o_28;
    e.mem[_nd_2 + 4] = _o_29;
    e.mem[_nd_2 + 5] = _o_30;
    e.mem[_nd_2 + 6] = _o_31;
    e.mem[_nd_2 + 7] = _o_32;
    e.mem[_nd_2 + 8] = _k_1;
    if (!DEVICE && !seq && fid_nofk(FID_IO_bind)) {
      u64 _t_53 = task_node(e, FID_IO_bind, WL_CONT, WL_IDX, 0);
      e.mem[_t_53 + 0] = term_clo(FID_IO_now, 0);
      e.mem[_t_53 + 1] = term_clo(FID_main_c9, _nd_2);
      e.mem[_t_53 + 2] = _x_2;
      return term_tsk(FID_IO_bind, _t_53);
    }
    r0 = term_clo(FID_IO_now, 0);
    r1 = term_clo(FID_main_c9, _nd_2);
    r2 = _x_2;
    WL_JMP(FID_IO_bind);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_main_c9)
    Term _o_33 = r0;
    Term _o_34 = r1;
    Term _o_35 = r2;
    Term _o_36 = r3;
    Term _o_37 = r4;
    Term _o_38 = r5;
    Term _o_39 = r6;
    Term _o_40 = r7;
    u32 _k_2 = r8;
    Term _x_3 = r9;
    WL_OPEN
    _o_33 = term_keep(e, _o_33, 1);
    if (seq) {
      WL_ROOM(11);
      STK(0) = _o_33;
      STK(1) = _o_34;
      STK(2) = _o_35;
      STK(3) = _o_36;
      STK(4) = _o_37;
      STK(5) = _o_38;
      STK(6) = _o_39;
      STK(7) = _o_40;
      STK(8) = _k_2;
      STK(9) = _x_3;
      STK(10) = FID_main_k11;
      WL_PUSHN(11);
    } else {
      u64 _t_6 = task_node(e, FID_main_k11, WL_CONT, WL_IDX, 1);
      e.mem[_t_6 + 0] = _o_33;
      e.mem[_t_6 + 1] = _o_34;
      e.mem[_t_6 + 2] = _o_35;
      e.mem[_t_6 + 3] = _o_36;
      e.mem[_t_6 + 4] = _o_37;
      e.mem[_t_6 + 5] = _o_38;
      e.mem[_t_6 + 6] = _o_39;
      e.mem[_t_6 + 7] = _o_40;
      e.mem[_t_6 + 8] = _k_2;
      e.mem[_t_6 + 9] = _x_3;
      WL_CONT = term_tsk(FID_main_k11, _t_6);
      WL_IDX = 10;
    }
    if (!DEVICE && !seq && fid_nofk(FID_pf_fasta_read_fasta)) {
      u64 _t_7 = task_node(e, FID_pf_fasta_read_fasta, WL_CONT, WL_IDX, 0);
      e.mem[_t_7 + 0] = _o_33;
      e.mem[_t_7 + 1] = _k_2;
      return term_tsk(FID_pf_fasta_read_fasta, _t_7);
    }
    r0 = _o_33;
    r1 = _k_2;
    WL_JMP(FID_pf_fasta_read_fasta);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_main_k11)
    WL_POPN(10);
    Term _o_41 = STK(0);
    Term _o_42 = STK(1);
    Term _o_43 = STK(2);
    Term _o_44 = STK(3);
    Term _o_45 = STK(4);
    Term _o_46 = STK(5);
    Term _o_47 = STK(6);
    Term _o_48 = STK(7);
    u32 _k_3 = STK(8);
    Term _x_4 = STK(9);
    Term _h_1 = r0;
    WL_OPEN
    u64 _nd_3 = heap_alloc(e, 4);
    e.mem[_nd_3 + 0] = _o_41;
    e.mem[_nd_3 + 1] = _o_42;
    e.mem[_nd_3 + 2] = _o_43;
    e.mem[_nd_3 + 3] = _o_44;
    e.mem[_nd_3 + 4] = _o_45;
    e.mem[_nd_3 + 5] = _o_46;
    e.mem[_nd_3 + 6] = _o_47;
    e.mem[_nd_3 + 7] = _o_48;
    e.mem[_nd_3 + 8] = _k_3;
    e.mem[_nd_3 + 9] = _x_4;
    e.mem[_nd_3 + 10] = _h_1;
    r0 = term_clo(FID_main_c12, _nd_3);
    WL_RETN(1);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_main_c12)
    Term _o_49 = r0;
    Term _o_50 = r1;
    Term _o_51 = r2;
    Term _o_52 = r3;
    Term _o_53 = r4;
    Term _o_54 = r5;
    Term _o_55 = r6;
    Term _o_56 = r7;
    u32 _k_4 = r8;
    Term _x_6 = r9;
    Term _h_2 = r10;
    Term _x_5 = r11;
    WL_OPEN
    u64 _nd_4 = heap_alloc(e, 4);
    e.mem[_nd_4 + 0] = _o_49;
    e.mem[_nd_4 + 1] = _o_50;
    e.mem[_nd_4 + 2] = _o_51;
    e.mem[_nd_4 + 3] = _o_52;
    e.mem[_nd_4 + 4] = _o_53;
    e.mem[_nd_4 + 5] = _o_54;
    e.mem[_nd_4 + 6] = _o_55;
    e.mem[_nd_4 + 7] = _o_56;
    e.mem[_nd_4 + 8] = _k_4;
    e.mem[_nd_4 + 9] = _x_6;
    if (!DEVICE && !seq && fid_nofk(FID_IO_bind)) {
      u64 _t_52 = task_node(e, FID_IO_bind, WL_CONT, WL_IDX, 0);
      e.mem[_t_52 + 0] = _h_2;
      e.mem[_t_52 + 1] = term_clo(FID_main_c13, _nd_4);
      e.mem[_t_52 + 2] = _x_5;
      return term_tsk(FID_IO_bind, _t_52);
    }
    r0 = _h_2;
    r1 = term_clo(FID_main_c13, _nd_4);
    r2 = _x_5;
    WL_JMP(FID_IO_bind);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_main_c13)
    Term _o_57 = r0;
    Term _o_58 = r1;
    Term _o_59 = r2;
    Term _o_60 = r3;
    Term _o_61 = r4;
    Term _o_62 = r5;
    Term _o_63 = r6;
    Term _o_64 = r7;
    u32 _k_5 = r8;
    Term _x_8 = r9;
    Term _x_7 = r10;
    WL_OPEN
    u64 _sp_0 = term_loc(_x_7);
    Term _f_0 = e.mem[_sp_0 + 0];
    Term _f_1 = e.mem[_sp_0 + 1];
    u32 _f_2 = e.mem[_sp_0 + 2];
    heap_free(e, 2, _sp_0);
    u64 _nd_5 = heap_alloc(e, 4);
    e.mem[_nd_5 + 0] = _o_57;
    e.mem[_nd_5 + 1] = _o_58;
    e.mem[_nd_5 + 2] = _o_59;
    e.mem[_nd_5 + 3] = _o_60;
    e.mem[_nd_5 + 4] = _o_61;
    e.mem[_nd_5 + 5] = _o_62;
    e.mem[_nd_5 + 6] = _o_63;
    e.mem[_nd_5 + 7] = _o_64;
    e.mem[_nd_5 + 8] = _k_5;
    e.mem[_nd_5 + 9] = _x_8;
    e.mem[_nd_5 + 10] = _f_0;
    e.mem[_nd_5 + 11] = _f_1;
    e.mem[_nd_5 + 12] = _f_2;
    r0 = term_clo(FID_main_c14, _nd_5);
    WL_RETN(1);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_main_c14)
    Term _o_65 = r0;
    Term _o_66 = r1;
    Term _o_67 = r2;
    Term _o_68 = r3;
    Term _o_69 = r4;
    Term _o_70 = r5;
    Term _o_71 = r6;
    Term _o_72 = r7;
    u32 _k_6 = r8;
    Term _x_10 = r9;
    Term _f_3 = r10;
    Term _f_4 = r11;
    u32 _f_5 = r12;
    Term _x_9 = r13;
    WL_OPEN
    u64 _nd_6 = heap_alloc(e, 4);
    e.mem[_nd_6 + 0] = _o_65;
    e.mem[_nd_6 + 1] = _o_66;
    e.mem[_nd_6 + 2] = _o_67;
    e.mem[_nd_6 + 3] = _o_68;
    e.mem[_nd_6 + 4] = _o_69;
    e.mem[_nd_6 + 5] = _o_70;
    e.mem[_nd_6 + 6] = _o_71;
    e.mem[_nd_6 + 7] = _o_72;
    e.mem[_nd_6 + 8] = _k_6;
    e.mem[_nd_6 + 9] = _x_10;
    e.mem[_nd_6 + 10] = _f_3;
    e.mem[_nd_6 + 11] = _f_4;
    e.mem[_nd_6 + 12] = _f_5;
    if (!DEVICE && !seq && fid_nofk(FID_IO_bind)) {
      u64 _t_51 = task_node(e, FID_IO_bind, WL_CONT, WL_IDX, 0);
      e.mem[_t_51 + 0] = term_clo(FID_IO_now, 0);
      e.mem[_t_51 + 1] = term_clo(FID_main_c15, _nd_6);
      e.mem[_t_51 + 2] = _x_9;
      return term_tsk(FID_IO_bind, _t_51);
    }
    r0 = term_clo(FID_IO_now, 0);
    r1 = term_clo(FID_main_c15, _nd_6);
    r2 = _x_9;
    WL_JMP(FID_IO_bind);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_main_c15)
    Term _o_73 = r0;
    Term _o_74 = r1;
    Term _o_75 = r2;
    Term _o_76 = r3;
    Term _o_77 = r4;
    Term _o_78 = r5;
    Term _o_79 = r6;
    Term _o_80 = r7;
    u32 _k_7 = r8;
    Term _x_12 = r9;
    Term _f_6 = r10;
    Term _f_7 = r11;
    u32 _f_8 = r12;
    Term _x_11 = r13;
    WL_OPEN
    u64 _nd_7 = heap_alloc(e, 4);
    e.mem[_nd_7 + 0] = _o_73;
    e.mem[_nd_7 + 1] = _o_74;
    e.mem[_nd_7 + 2] = _o_75;
    e.mem[_nd_7 + 3] = _o_76;
    e.mem[_nd_7 + 4] = _o_77;
    e.mem[_nd_7 + 5] = _o_78;
    e.mem[_nd_7 + 6] = _o_79;
    e.mem[_nd_7 + 7] = _o_80;
    e.mem[_nd_7 + 8] = _k_7;
    e.mem[_nd_7 + 9] = _x_12;
    e.mem[_nd_7 + 10] = _f_6;
    e.mem[_nd_7 + 11] = _f_7;
    e.mem[_nd_7 + 12] = _f_8;
    e.mem[_nd_7 + 13] = _x_11;
    r0 = term_clo(FID_main_c16, _nd_7);
    WL_RETN(1);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_main_c16)
    Term _o_81 = r0;
    Term _o_82 = r1;
    Term _o_83 = r2;
    Term _o_84 = r3;
    Term _o_85 = r4;
    Term _o_86 = r5;
    Term _o_87 = r6;
    Term _o_88 = r7;
    u32 _k_8 = r8;
    Term _x_14 = r9;
    Term _f_9 = r10;
    Term _f_10 = r11;
    u32 _f_11 = r12;
    Term _x_15 = r13;
    Term _x_13 = r14;
    WL_OPEN
    u64 _nd_8 = heap_alloc(e, 0);
    e.mem[_nd_8 + 0] = term_ctr(CID_SCon, STAT_OFF + 160);
    u64 _nd_9 = heap_alloc(e, 4);
    e.mem[_nd_9 + 0] = _o_81;
    e.mem[_nd_9 + 1] = _o_82;
    e.mem[_nd_9 + 2] = _o_83;
    e.mem[_nd_9 + 3] = _o_84;
    e.mem[_nd_9 + 4] = _o_85;
    e.mem[_nd_9 + 5] = _o_86;
    e.mem[_nd_9 + 6] = _o_87;
    e.mem[_nd_9 + 7] = _o_88;
    e.mem[_nd_9 + 8] = _k_8;
    e.mem[_nd_9 + 9] = _x_14;
    e.mem[_nd_9 + 10] = _f_9;
    e.mem[_nd_9 + 11] = _f_10;
    e.mem[_nd_9 + 12] = _f_11;
    e.mem[_nd_9 + 13] = _x_15;
    if (!DEVICE && !seq && fid_nofk(FID_IO_bind)) {
      u64 _t_50 = task_node(e, FID_IO_bind, WL_CONT, WL_IDX, 0);
      e.mem[_t_50 + 0] = term_clo(FID_IO_get_env, _nd_8);
      e.mem[_t_50 + 1] = term_clo(FID_main_c17, _nd_9);
      e.mem[_t_50 + 2] = _x_13;
      return term_tsk(FID_IO_bind, _t_50);
    }
    r0 = term_clo(FID_IO_get_env, _nd_8);
    r1 = term_clo(FID_main_c17, _nd_9);
    r2 = _x_13;
    WL_JMP(FID_IO_bind);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_main_c17)
    Term _o_89 = r0;
    Term _o_90 = r1;
    Term _o_91 = r2;
    Term _o_92 = r3;
    Term _o_93 = r4;
    Term _o_94 = r5;
    Term _o_95 = r6;
    Term _o_96 = r7;
    u32 _k_9 = r8;
    Term _x_17 = r9;
    Term _f_12 = r10;
    Term _f_13 = r11;
    u32 _f_14 = r12;
    Term _x_18 = r13;
    Term _x_16 = r14;
    WL_OPEN
    u32 _o_97 = 0;
    Term _o_98 = 0;
    Term _o_99 = 0;
    if (term_aux(_x_16) == CID_Fail) {
      _o_97 = 0;
      u64 _sp_1 = term_loc(_x_16);
      Term _f_15 = e.mem[_sp_1 + 0];
      heap_free(e, 0, _sp_1);
      u64 _sp_2 = term_loc(_f_15);
      Term _f_16 = e.mem[_sp_2 + 0];
      Term _f_17 = e.mem[_sp_2 + 1];
      heap_free(e, 1, _sp_2);
      _o_98 = _f_16;
      _o_99 = _f_17;
    } else {
      _o_97 = 1;
      u64 _sp_3 = term_loc(_x_16);
      Term _f_18 = e.mem[_sp_3 + 0];
      heap_free(e, 0, _sp_3);
      _o_98 = _f_18;
    }
    if (seq) {
      WL_ROOM(16);
      STK(0) = _o_89;
      STK(1) = _o_90;
      STK(2) = _o_91;
      STK(3) = _o_92;
      STK(4) = _o_93;
      STK(5) = _o_94;
      STK(6) = _o_95;
      STK(7) = _o_96;
      STK(8) = _k_9;
      STK(9) = _f_12;
      STK(10) = _f_13;
      STK(11) = _f_14;
      STK(12) = _o_97;
      STK(13) = _o_98;
      STK(14) = _o_99;
      STK(15) = FID_main_k19;
      WL_PUSHN(16);
    } else {
      u64 _t_8 = task_node(e, FID_main_k19, WL_CONT, WL_IDX, 1);
      e.mem[_t_8 + 0] = _o_89;
      e.mem[_t_8 + 1] = _o_90;
      e.mem[_t_8 + 2] = _o_91;
      e.mem[_t_8 + 3] = _o_92;
      e.mem[_t_8 + 4] = _o_93;
      e.mem[_t_8 + 5] = _o_94;
      e.mem[_t_8 + 6] = _o_95;
      e.mem[_t_8 + 7] = _o_96;
      e.mem[_t_8 + 8] = _k_9;
      e.mem[_t_8 + 9] = _f_12;
      e.mem[_t_8 + 10] = _f_13;
      e.mem[_t_8 + 11] = _f_14;
      e.mem[_t_8 + 12] = _o_97;
      e.mem[_t_8 + 13] = _o_98;
      e.mem[_t_8 + 14] = _o_99;
      WL_CONT = term_tsk(FID_main_k19, _t_8);
      WL_IDX = 15;
    }
    if (!DEVICE && !seq && fid_nofk(FID_ms_since)) {
      u64 _t_9 = task_node(e, FID_ms_since, WL_CONT, WL_IDX, 0);
      e.mem[_t_9 + 0] = _x_17;
      e.mem[_t_9 + 1] = _x_18;
      return term_tsk(FID_ms_since, _t_9);
    }
    r0 = _x_17;
    r1 = _x_18;
    WL_JMP(FID_ms_since);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_main_k19)
    WL_POPN(15);
    Term _o_100 = STK(0);
    Term _o_101 = STK(1);
    Term _o_102 = STK(2);
    Term _o_103 = STK(3);
    Term _o_104 = STK(4);
    Term _o_105 = STK(5);
    Term _o_106 = STK(6);
    Term _o_107 = STK(7);
    u32 _k_10 = STK(8);
    Term _f_19 = STK(9);
    Term _f_20 = STK(10);
    u32 _f_21 = STK(11);
    u32 _o_108 = STK(12);
    Term _o_109 = STK(13);
    Term _o_110 = STK(14);
    Term _h_3 = r0;
    WL_OPEN
    if (seq) {
      WL_ROOM(16);
      STK(0) = _o_100;
      STK(1) = _o_101;
      STK(2) = _o_102;
      STK(3) = _o_103;
      STK(4) = _o_104;
      STK(5) = _o_105;
      STK(6) = _o_106;
      STK(7) = _o_107;
      STK(8) = _k_10;
      STK(9) = _f_19;
      STK(10) = _f_20;
      STK(11) = _f_21;
      STK(12) = _o_108;
      STK(13) = _o_109;
      STK(14) = _o_110;
      STK(15) = FID_main_k21;
      WL_PUSHN(16);
    } else {
      u64 _t_10 = task_node(e, FID_main_k21, WL_CONT, WL_IDX, 1);
      e.mem[_t_10 + 0] = _o_100;
      e.mem[_t_10 + 1] = _o_101;
      e.mem[_t_10 + 2] = _o_102;
      e.mem[_t_10 + 3] = _o_103;
      e.mem[_t_10 + 4] = _o_104;
      e.mem[_t_10 + 5] = _o_105;
      e.mem[_t_10 + 6] = _o_106;
      e.mem[_t_10 + 7] = _o_107;
      e.mem[_t_10 + 8] = _k_10;
      e.mem[_t_10 + 9] = _f_19;
      e.mem[_t_10 + 10] = _f_20;
      e.mem[_t_10 + 11] = _f_21;
      e.mem[_t_10 + 12] = _o_108;
      e.mem[_t_10 + 13] = _o_109;
      e.mem[_t_10 + 14] = _o_110;
      WL_CONT = term_tsk(FID_main_k21, _t_10);
      WL_IDX = 15;
    }
    if (!DEVICE && !seq && fid_nofk(FID_String_append)) {
      u64 _t_11 = task_node(e, FID_String_append, WL_CONT, WL_IDX, 0);
      e.mem[_t_11 + 0] = term_ctr(CID_SCon, STAT_OFF + 170);
      e.mem[_t_11 + 1] = _h_3;
      return term_tsk(FID_String_append, _t_11);
    }
    r0 = term_ctr(CID_SCon, STAT_OFF + 170);
    r1 = _h_3;
    WL_JMP(FID_String_append);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_main_k21)
    WL_POPN(15);
    Term _o_111 = STK(0);
    Term _o_112 = STK(1);
    Term _o_113 = STK(2);
    Term _o_114 = STK(3);
    Term _o_115 = STK(4);
    Term _o_116 = STK(5);
    Term _o_117 = STK(6);
    Term _o_118 = STK(7);
    u32 _k_11 = STK(8);
    Term _f_22 = STK(9);
    Term _f_23 = STK(10);
    u32 _f_24 = STK(11);
    u32 _o_119 = STK(12);
    Term _o_120 = STK(13);
    Term _o_121 = STK(14);
    Term _h_4 = r0;
    WL_OPEN
    u64 _nd_10 = heap_alloc(e, 4);
    e.mem[_nd_10 + 0] = _o_111;
    e.mem[_nd_10 + 1] = _o_112;
    e.mem[_nd_10 + 2] = _o_113;
    e.mem[_nd_10 + 3] = _o_114;
    e.mem[_nd_10 + 4] = _o_115;
    e.mem[_nd_10 + 5] = _o_116;
    e.mem[_nd_10 + 6] = _o_117;
    e.mem[_nd_10 + 7] = _o_118;
    e.mem[_nd_10 + 8] = _k_11;
    e.mem[_nd_10 + 9] = _f_22;
    e.mem[_nd_10 + 10] = _f_23;
    e.mem[_nd_10 + 11] = _f_24;
    e.mem[_nd_10 + 12] = _o_119;
    e.mem[_nd_10 + 13] = _o_120;
    e.mem[_nd_10 + 14] = _o_121;
    e.mem[_nd_10 + 15] = _h_4;
    r0 = term_clo(FID_main_c22, _nd_10);
    WL_RETN(1);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_main_c22)
    Term _o_122 = r0;
    Term _o_123 = r1;
    Term _o_124 = r2;
    Term _o_125 = r3;
    Term _o_126 = r4;
    Term _o_127 = r5;
    Term _o_128 = r6;
    Term _o_129 = r7;
    u32 _k_12 = r8;
    Term _f_25 = r9;
    Term _f_26 = r10;
    u32 _f_27 = r11;
    u32 _o_130 = r12;
    Term _o_131 = r13;
    Term _o_132 = r14;
    Term _h_5 = r15;
    Term _x_19 = r16;
    WL_OPEN
    Term _o_133[1];
    if (spin_is_done(e, _o_133, _o_130, _o_131, _o_132) == 0) {
      return 0;
    }
    Term _o_134[1];
    if (spin_log_if(e, _o_134, (u32)_o_133[0], _h_5) == 0) {
      return 0;
    }
    u64 _nd_11 = heap_alloc(e, 4);
    e.mem[_nd_11 + 0] = _o_122;
    e.mem[_nd_11 + 1] = _o_123;
    e.mem[_nd_11 + 2] = _o_124;
    e.mem[_nd_11 + 3] = _o_125;
    e.mem[_nd_11 + 4] = _o_126;
    e.mem[_nd_11 + 5] = _o_127;
    e.mem[_nd_11 + 6] = _o_128;
    e.mem[_nd_11 + 7] = _o_129;
    e.mem[_nd_11 + 8] = _k_12;
    e.mem[_nd_11 + 9] = _f_25;
    e.mem[_nd_11 + 10] = _f_26;
    e.mem[_nd_11 + 11] = _f_27;
    if (!DEVICE && !seq && fid_nofk(FID_IO_bind)) {
      u64 _t_49 = task_node(e, FID_IO_bind, WL_CONT, WL_IDX, 0);
      e.mem[_t_49 + 0] = _o_134[0];
      e.mem[_t_49 + 1] = term_clo(FID_main_c23, _nd_11);
      e.mem[_t_49 + 2] = _x_19;
      return term_tsk(FID_IO_bind, _t_49);
    }
    r0 = _o_134[0];
    r1 = term_clo(FID_main_c23, _nd_11);
    r2 = _x_19;
    WL_JMP(FID_IO_bind);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_main_c23)
    Term _o_135 = r0;
    Term _o_136 = r1;
    Term _o_137 = r2;
    Term _o_138 = r3;
    Term _o_139 = r4;
    Term _o_140 = r5;
    Term _o_141 = r6;
    Term _o_142 = r7;
    u32 _k_13 = r8;
    Term _f_28 = r9;
    Term _f_29 = r10;
    u32 _f_30 = r11;
    Term _x_20 = r12;
    WL_OPEN
    term_sink(e, _o_135);
    term_sink(e, _o_137);
    Term _o_143[2];
    if (spin_raws_sum(e, _o_143, _f_28, term_pak(CID_pf_fasta_RawNil, 0), 0ull) == 0) {
      return 0;
    }
    Term _o_144[1];
    if (spin_lp_of(e, _o_144, (u32)_o_143[1]) == 0) {
      return 0;
    }
    u32 _lq_0 = 7ull;
    Term _o_145[1];
    if (spin_lr_of(e, _o_145, _f_30) == 0) {
      return 0;
    }
    Term _o_146[13];
    if (spin_cfg_of(e, _o_146, _k_13, _o_141) == 0) {
      return 0;
    }
    Term _o_147[13];
    if (spin_cfg_bits(e, _o_147, (u32)_o_146[0], (u32)_o_146[1], (u32)_o_146[2], (u32)_o_146[3], (u32)_o_146[4], (u32)_o_146[5], (u32)_o_146[6], (u32)_o_146[7], (u32)_o_146[8], (u32)_o_146[9], (u32)_o_146[10], (u32)_o_146[11], (u32)_o_146[12], U32_BIN((u32)_o_144[0], +, _lq_0), _lq_0) == 0) {
      return 0;
    }
    if (seq) {
      WL_ROOM(27);
      STK(0) = _o_136;
      STK(1) = _k_13;
      STK(2) = _f_30;
      STK(3) = _o_139;
      STK(4) = _o_140;
      STK(5) = _o_141;
      STK(6) = _o_142;
      STK(7) = _f_29;
      STK(8) = _o_143[0];
      STK(9) = (u32)_o_144[0];
      STK(10) = _lq_0;
      STK(11) = (u32)_o_145[0];
      STK(12) = _f_30;
      STK(13) = (u32)_o_147[0];
      STK(14) = (u32)_o_147[1];
      STK(15) = (u32)_o_147[2];
      STK(16) = (u32)_o_147[3];
      STK(17) = (u32)_o_147[4];
      STK(18) = (u32)_o_147[5];
      STK(19) = (u32)_o_147[6];
      STK(20) = (u32)_o_147[7];
      STK(21) = (u32)_o_147[8];
      STK(22) = (u32)_o_147[9];
      STK(23) = (u32)_o_147[10];
      STK(24) = (u32)_o_147[11];
      STK(25) = (u32)_o_147[12];
      STK(26) = FID_main_k25;
      WL_PUSHN(27);
    } else {
      u64 _t_12 = task_node(e, FID_main_k25, WL_CONT, WL_IDX, 1);
      e.mem[_t_12 + 0] = _o_136;
      e.mem[_t_12 + 1] = _k_13;
      e.mem[_t_12 + 2] = _f_30;
      e.mem[_t_12 + 3] = _o_139;
      e.mem[_t_12 + 4] = _o_140;
      e.mem[_t_12 + 5] = _o_141;
      e.mem[_t_12 + 6] = _o_142;
      e.mem[_t_12 + 7] = _f_29;
      e.mem[_t_12 + 8] = _o_143[0];
      e.mem[_t_12 + 9] = (u32)_o_144[0];
      e.mem[_t_12 + 10] = _lq_0;
      e.mem[_t_12 + 11] = (u32)_o_145[0];
      e.mem[_t_12 + 12] = _f_30;
      e.mem[_t_12 + 13] = (u32)_o_147[0];
      e.mem[_t_12 + 14] = (u32)_o_147[1];
      e.mem[_t_12 + 15] = (u32)_o_147[2];
      e.mem[_t_12 + 16] = (u32)_o_147[3];
      e.mem[_t_12 + 17] = (u32)_o_147[4];
      e.mem[_t_12 + 18] = (u32)_o_147[5];
      e.mem[_t_12 + 19] = (u32)_o_147[6];
      e.mem[_t_12 + 20] = (u32)_o_147[7];
      e.mem[_t_12 + 21] = (u32)_o_147[8];
      e.mem[_t_12 + 22] = (u32)_o_147[9];
      e.mem[_t_12 + 23] = (u32)_o_147[10];
      e.mem[_t_12 + 24] = (u32)_o_147[11];
      e.mem[_t_12 + 25] = (u32)_o_147[12];
      WL_CONT = term_tsk(FID_main_k25, _t_12);
      WL_IDX = 26;
    }
    if (!DEVICE && !seq && fid_nofk(FID_u32_or)) {
      u64 _t_13 = task_node(e, FID_u32_or, WL_CONT, WL_IDX, 0);
      e.mem[_t_13 + 0] = _o_138;
      e.mem[_t_13 + 1] = 20ull;
      return term_tsk(FID_u32_or, _t_13);
    }
    r0 = _o_138;
    r1 = 20ull;
    WL_JMP(FID_u32_or);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_main_k25)
    WL_POPN(26);
    Term _o_148 = STK(0);
    u32 _k_14 = STK(1);
    u32 _f_31 = STK(2);
    Term _o_149 = STK(3);
    Term _o_150 = STK(4);
    Term _o_151 = STK(5);
    Term _o_152 = STK(6);
    Term _f_32 = STK(7);
    Term _o_153 = STK(8);
    u32 _o_154 = STK(9);
    u32 _lq_1 = STK(10);
    u32 _o_155 = STK(11);
    u32 _f_33 = STK(12);
    u32 _o_156 = STK(13);
    u32 _o_157 = STK(14);
    u32 _o_158 = STK(15);
    u32 _o_159 = STK(16);
    u32 _o_160 = STK(17);
    u32 _o_161 = STK(18);
    u32 _o_162 = STK(19);
    u32 _o_163 = STK(20);
    u32 _o_164 = STK(21);
    u32 _o_165 = STK(22);
    u32 _o_166 = STK(23);
    u32 _o_167 = STK(24);
    u32 _o_168 = STK(25);
    u32 _h_6 = r0;
    WL_OPEN
    if (seq) {
      WL_ROOM(27);
      STK(0) = _o_148;
      STK(1) = _k_14;
      STK(2) = _f_31;
      STK(3) = _o_149;
      STK(4) = _o_150;
      STK(5) = _o_151;
      STK(6) = _f_32;
      STK(7) = _o_153;
      STK(8) = _o_154;
      STK(9) = _lq_1;
      STK(10) = _o_155;
      STK(11) = _f_33;
      STK(12) = _o_156;
      STK(13) = _o_157;
      STK(14) = _o_158;
      STK(15) = _o_159;
      STK(16) = _o_160;
      STK(17) = _o_161;
      STK(18) = _o_162;
      STK(19) = _o_163;
      STK(20) = _o_164;
      STK(21) = _o_165;
      STK(22) = _o_166;
      STK(23) = _o_167;
      STK(24) = _o_168;
      STK(25) = _h_6;
      STK(26) = FID_main_k27;
      WL_PUSHN(27);
    } else {
      u64 _t_14 = task_node(e, FID_main_k27, WL_CONT, WL_IDX, 1);
      e.mem[_t_14 + 0] = _o_148;
      e.mem[_t_14 + 1] = _k_14;
      e.mem[_t_14 + 2] = _f_31;
      e.mem[_t_14 + 3] = _o_149;
      e.mem[_t_14 + 4] = _o_150;
      e.mem[_t_14 + 5] = _o_151;
      e.mem[_t_14 + 6] = _f_32;
      e.mem[_t_14 + 7] = _o_153;
      e.mem[_t_14 + 8] = _o_154;
      e.mem[_t_14 + 9] = _lq_1;
      e.mem[_t_14 + 10] = _o_155;
      e.mem[_t_14 + 11] = _f_33;
      e.mem[_t_14 + 12] = _o_156;
      e.mem[_t_14 + 13] = _o_157;
      e.mem[_t_14 + 14] = _o_158;
      e.mem[_t_14 + 15] = _o_159;
      e.mem[_t_14 + 16] = _o_160;
      e.mem[_t_14 + 17] = _o_161;
      e.mem[_t_14 + 18] = _o_162;
      e.mem[_t_14 + 19] = _o_163;
      e.mem[_t_14 + 20] = _o_164;
      e.mem[_t_14 + 21] = _o_165;
      e.mem[_t_14 + 22] = _o_166;
      e.mem[_t_14 + 23] = _o_167;
      e.mem[_t_14 + 24] = _o_168;
      e.mem[_t_14 + 25] = _h_6;
      WL_CONT = term_tsk(FID_main_k27, _t_14);
      WL_IDX = 26;
    }
    if (!DEVICE && !seq && fid_nofk(FID_u32_or)) {
      u64 _t_15 = task_node(e, FID_u32_or, WL_CONT, WL_IDX, 0);
      e.mem[_t_15 + 0] = _o_152;
      e.mem[_t_15 + 1] = 0ull;
      return term_tsk(FID_u32_or, _t_15);
    }
    r0 = _o_152;
    r1 = 0ull;
    WL_JMP(FID_u32_or);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_main_k27)
    WL_POPN(26);
    Term _o_169 = STK(0);
    u32 _k_15 = STK(1);
    u32 _f_34 = STK(2);
    Term _o_170 = STK(3);
    Term _o_171 = STK(4);
    Term _o_172 = STK(5);
    Term _f_35 = STK(6);
    Term _o_173 = STK(7);
    u32 _o_174 = STK(8);
    u32 _lq_2 = STK(9);
    u32 _o_175 = STK(10);
    u32 _f_36 = STK(11);
    u32 _o_176 = STK(12);
    u32 _o_177 = STK(13);
    u32 _o_178 = STK(14);
    u32 _o_179 = STK(15);
    u32 _o_180 = STK(16);
    u32 _o_181 = STK(17);
    u32 _o_182 = STK(18);
    u32 _o_183 = STK(19);
    u32 _o_184 = STK(20);
    u32 _o_185 = STK(21);
    u32 _o_186 = STK(22);
    u32 _o_187 = STK(23);
    u32 _o_188 = STK(24);
    u32 _h_8 = STK(25);
    u32 _h_7 = r0;
    WL_OPEN
    Term _o_189[5];
    if (spin_pf_num_dec_parse(e, _o_189, _o_170) == 0) {
      return 0;
    }
    term_sink(e, _o_170);
    Term _o_190[4];
    if (spin_pf_num_dec_value(e, _o_190, (u32)_o_189[0], _o_189[1], (u32)_o_189[2], (u32)_o_189[3], (u32)_o_189[4]) == 0) {
      return 0;
    }
    Term _o_191[3];
    if (spin_pf_num_thr_of(e, _o_191, (u32)_o_190[0], (u32)_o_190[1], (u32)_o_190[2], (u32)_o_190[3]) == 0) {
      return 0;
    }
    if (seq) {
      WL_ROOM(30);
      STK(0) = _o_169;
      STK(1) = _k_15;
      STK(2) = _f_34;
      STK(3) = _o_172;
      STK(4) = _f_35;
      STK(5) = _o_173;
      STK(6) = _o_174;
      STK(7) = _lq_2;
      STK(8) = _o_175;
      STK(9) = _f_36;
      STK(10) = _o_176;
      STK(11) = _o_177;
      STK(12) = _o_178;
      STK(13) = _o_179;
      STK(14) = _o_180;
      STK(15) = _o_181;
      STK(16) = _o_182;
      STK(17) = _o_183;
      STK(18) = _o_184;
      STK(19) = _o_185;
      STK(20) = _o_186;
      STK(21) = _o_187;
      STK(22) = _o_188;
      STK(23) = _h_8;
      STK(24) = _k_15;
      STK(25) = (u32)_o_191[0];
      STK(26) = (u32)_o_191[1];
      STK(27) = (u32)_o_191[2];
      STK(28) = _h_7;
      STK(29) = FID_main_k29;
      WL_PUSHN(30);
    } else {
      u64 _t_16 = task_node(e, FID_main_k29, WL_CONT, WL_IDX, 1);
      e.mem[_t_16 + 0] = _o_169;
      e.mem[_t_16 + 1] = _k_15;
      e.mem[_t_16 + 2] = _f_34;
      e.mem[_t_16 + 3] = _o_172;
      e.mem[_t_16 + 4] = _f_35;
      e.mem[_t_16 + 5] = _o_173;
      e.mem[_t_16 + 6] = _o_174;
      e.mem[_t_16 + 7] = _lq_2;
      e.mem[_t_16 + 8] = _o_175;
      e.mem[_t_16 + 9] = _f_36;
      e.mem[_t_16 + 10] = _o_176;
      e.mem[_t_16 + 11] = _o_177;
      e.mem[_t_16 + 12] = _o_178;
      e.mem[_t_16 + 13] = _o_179;
      e.mem[_t_16 + 14] = _o_180;
      e.mem[_t_16 + 15] = _o_181;
      e.mem[_t_16 + 16] = _o_182;
      e.mem[_t_16 + 17] = _o_183;
      e.mem[_t_16 + 18] = _o_184;
      e.mem[_t_16 + 19] = _o_185;
      e.mem[_t_16 + 20] = _o_186;
      e.mem[_t_16 + 21] = _o_187;
      e.mem[_t_16 + 22] = _o_188;
      e.mem[_t_16 + 23] = _h_8;
      e.mem[_t_16 + 24] = _k_15;
      e.mem[_t_16 + 25] = (u32)_o_191[0];
      e.mem[_t_16 + 26] = (u32)_o_191[1];
      e.mem[_t_16 + 27] = (u32)_o_191[2];
      e.mem[_t_16 + 28] = _h_7;
      WL_CONT = term_tsk(FID_main_k29, _t_16);
      WL_IDX = 29;
    }
    if (!DEVICE && !seq && fid_nofk(FID_u32_or)) {
      u64 _t_17 = task_node(e, FID_u32_or, WL_CONT, WL_IDX, 0);
      e.mem[_t_17 + 0] = _o_171;
      e.mem[_t_17 + 1] = 0ull;
      return term_tsk(FID_u32_or, _t_17);
    }
    r0 = _o_171;
    r1 = 0ull;
    WL_JMP(FID_u32_or);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_main_k29)
    WL_POPN(29);
    Term _o_192 = STK(0);
    u32 _k_16 = STK(1);
    u32 _f_37 = STK(2);
    Term _o_193 = STK(3);
    Term _f_38 = STK(4);
    Term _o_194 = STK(5);
    u32 _o_195 = STK(6);
    u32 _lq_3 = STK(7);
    u32 _o_196 = STK(8);
    u32 _f_39 = STK(9);
    u32 _o_197 = STK(10);
    u32 _o_198 = STK(11);
    u32 _o_199 = STK(12);
    u32 _o_200 = STK(13);
    u32 _o_201 = STK(14);
    u32 _o_202 = STK(15);
    u32 _o_203 = STK(16);
    u32 _o_204 = STK(17);
    u32 _o_205 = STK(18);
    u32 _o_206 = STK(19);
    u32 _o_207 = STK(20);
    u32 _o_208 = STK(21);
    u32 _o_209 = STK(22);
    u32 _h_9 = STK(23);
    u32 _k_17 = STK(24);
    u32 _o_210 = STK(25);
    u32 _o_211 = STK(26);
    u32 _o_212 = STK(27);
    u32 _h_10 = STK(28);
    u32 _bs_0 = r0;
    WL_OPEN
    Term _o_213[1];
    if (spin_U32_max(e, _o_213, _f_37, 1ull) == 0) {
      return 0;
    }
    Term _o_214[1];
    if (spin_pf_core_sel(e, _o_214, U32_BIN(_bs_0, ==, 0ull), (u32)_o_213[0], _bs_0) == 0) {
      return 0;
    }
    Term _a_0 = U32_BIN(_f_37, +, (u32)_o_214[0]);
    Term _a_1 = U32_BIN(_a_0, -, 1ull);
    u32 _nb_0 = ((u32)((u32)_o_214[0]) == 0 ? 0 : (u64)U32_QUO((u32)(_a_1), (u32)((u32)_o_214[0])));
    if (seq) {
      WL_ROOM(30);
      STK(0) = _o_192;
      STK(1) = _k_16;
      STK(2) = _o_193;
      STK(3) = _f_38;
      STK(4) = _o_195;
      STK(5) = _lq_3;
      STK(6) = _o_196;
      STK(7) = _f_39;
      STK(8) = _o_197;
      STK(9) = _o_198;
      STK(10) = _o_199;
      STK(11) = _o_200;
      STK(12) = _o_201;
      STK(13) = _o_202;
      STK(14) = _o_203;
      STK(15) = _o_204;
      STK(16) = _o_205;
      STK(17) = _o_206;
      STK(18) = _o_207;
      STK(19) = _o_208;
      STK(20) = _o_209;
      STK(21) = _h_9;
      STK(22) = _k_17;
      STK(23) = _o_210;
      STK(24) = _o_211;
      STK(25) = _o_212;
      STK(26) = _h_10;
      STK(27) = (u32)_o_214[0];
      STK(28) = _nb_0;
      STK(29) = FID_main_k31;
      WL_PUSHN(30);
    } else {
      u64 _t_18 = task_node(e, FID_main_k31, WL_CONT, WL_IDX, 1);
      e.mem[_t_18 + 0] = _o_192;
      e.mem[_t_18 + 1] = _k_16;
      e.mem[_t_18 + 2] = _o_193;
      e.mem[_t_18 + 3] = _f_38;
      e.mem[_t_18 + 4] = _o_195;
      e.mem[_t_18 + 5] = _lq_3;
      e.mem[_t_18 + 6] = _o_196;
      e.mem[_t_18 + 7] = _f_39;
      e.mem[_t_18 + 8] = _o_197;
      e.mem[_t_18 + 9] = _o_198;
      e.mem[_t_18 + 10] = _o_199;
      e.mem[_t_18 + 11] = _o_200;
      e.mem[_t_18 + 12] = _o_201;
      e.mem[_t_18 + 13] = _o_202;
      e.mem[_t_18 + 14] = _o_203;
      e.mem[_t_18 + 15] = _o_204;
      e.mem[_t_18 + 16] = _o_205;
      e.mem[_t_18 + 17] = _o_206;
      e.mem[_t_18 + 18] = _o_207;
      e.mem[_t_18 + 19] = _o_208;
      e.mem[_t_18 + 20] = _o_209;
      e.mem[_t_18 + 21] = _h_9;
      e.mem[_t_18 + 22] = _k_17;
      e.mem[_t_18 + 23] = _o_210;
      e.mem[_t_18 + 24] = _o_211;
      e.mem[_t_18 + 25] = _o_212;
      e.mem[_t_18 + 26] = _h_10;
      e.mem[_t_18 + 27] = (u32)_o_214[0];
      e.mem[_t_18 + 28] = _nb_0;
      WL_CONT = term_tsk(FID_main_k31, _t_18);
      WL_IDX = 29;
    }
    if (!DEVICE && !seq && fid_nofk(FID_tree_of)) {
      u64 _t_19 = task_node(e, FID_tree_of, WL_CONT, WL_IDX, 0);
      e.mem[_t_19 + 0] = _f_37;
      e.mem[_t_19 + 1] = _o_194;
      return term_tsk(FID_tree_of, _t_19);
    }
    r0 = _f_37;
    r1 = _o_194;
    WL_JMP(FID_tree_of);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_main_k31)
    WL_POPN(29);
    Term _o_215 = STK(0);
    u32 _k_18 = STK(1);
    Term _o_216 = STK(2);
    Term _f_40 = STK(3);
    u32 _o_217 = STK(4);
    u32 _lq_4 = STK(5);
    u32 _o_218 = STK(6);
    u32 _f_41 = STK(7);
    u32 _o_219 = STK(8);
    u32 _o_220 = STK(9);
    u32 _o_221 = STK(10);
    u32 _o_222 = STK(11);
    u32 _o_223 = STK(12);
    u32 _o_224 = STK(13);
    u32 _o_225 = STK(14);
    u32 _o_226 = STK(15);
    u32 _o_227 = STK(16);
    u32 _o_228 = STK(17);
    u32 _o_229 = STK(18);
    u32 _o_230 = STK(19);
    u32 _o_231 = STK(20);
    u32 _h_12 = STK(21);
    u32 _k_19 = STK(22);
    u32 _o_232 = STK(23);
    u32 _o_233 = STK(24);
    u32 _o_234 = STK(25);
    u32 _h_13 = STK(26);
    u32 _o_235 = STK(27);
    u32 _nb_1 = STK(28);
    Term _h_11 = r0;
    WL_OPEN
    if (seq) {
      WL_ROOM(30);
      STK(0) = _o_215;
      STK(1) = _k_18;
      STK(2) = _o_216;
      STK(3) = _f_40;
      STK(4) = _o_217;
      STK(5) = _lq_4;
      STK(6) = _o_218;
      STK(7) = _f_41;
      STK(8) = _o_219;
      STK(9) = _o_220;
      STK(10) = _o_221;
      STK(11) = _o_222;
      STK(12) = _o_223;
      STK(13) = _o_224;
      STK(14) = _o_225;
      STK(15) = _o_226;
      STK(16) = _o_227;
      STK(17) = _o_228;
      STK(18) = _o_229;
      STK(19) = _o_230;
      STK(20) = _o_231;
      STK(21) = _h_12;
      STK(22) = _k_19;
      STK(23) = _o_232;
      STK(24) = _o_233;
      STK(25) = _o_234;
      STK(26) = _h_13;
      STK(27) = _o_235;
      STK(28) = _nb_1;
      STK(29) = FID_main_k33;
      WL_PUSHN(30);
    } else {
      u64 _t_20 = task_node(e, FID_main_k33, WL_CONT, WL_IDX, 1);
      e.mem[_t_20 + 0] = _o_215;
      e.mem[_t_20 + 1] = _k_18;
      e.mem[_t_20 + 2] = _o_216;
      e.mem[_t_20 + 3] = _f_40;
      e.mem[_t_20 + 4] = _o_217;
      e.mem[_t_20 + 5] = _lq_4;
      e.mem[_t_20 + 6] = _o_218;
      e.mem[_t_20 + 7] = _f_41;
      e.mem[_t_20 + 8] = _o_219;
      e.mem[_t_20 + 9] = _o_220;
      e.mem[_t_20 + 10] = _o_221;
      e.mem[_t_20 + 11] = _o_222;
      e.mem[_t_20 + 12] = _o_223;
      e.mem[_t_20 + 13] = _o_224;
      e.mem[_t_20 + 14] = _o_225;
      e.mem[_t_20 + 15] = _o_226;
      e.mem[_t_20 + 16] = _o_227;
      e.mem[_t_20 + 17] = _o_228;
      e.mem[_t_20 + 18] = _o_229;
      e.mem[_t_20 + 19] = _o_230;
      e.mem[_t_20 + 20] = _o_231;
      e.mem[_t_20 + 21] = _h_12;
      e.mem[_t_20 + 22] = _k_19;
      e.mem[_t_20 + 23] = _o_232;
      e.mem[_t_20 + 24] = _o_233;
      e.mem[_t_20 + 25] = _o_234;
      e.mem[_t_20 + 26] = _h_13;
      e.mem[_t_20 + 27] = _o_235;
      e.mem[_t_20 + 28] = _nb_1;
      WL_CONT = term_tsk(FID_main_k33, _t_20);
      WL_IDX = 29;
    }
    if (!DEVICE && !seq && fid_nofk(FID_pf_core_count_pass)) {
      u64 _t_21 = task_node(e, FID_pf_core_count_pass, WL_CONT, WL_IDX, 0);
      e.mem[_t_21 + 0] = _h_11;
      e.mem[_t_21 + 1] = _o_219;
      e.mem[_t_21 + 2] = _o_220;
      e.mem[_t_21 + 3] = _o_221;
      e.mem[_t_21 + 4] = _o_222;
      e.mem[_t_21 + 5] = _o_223;
      e.mem[_t_21 + 6] = _o_224;
      e.mem[_t_21 + 7] = _o_225;
      e.mem[_t_21 + 8] = _o_226;
      e.mem[_t_21 + 9] = _o_227;
      e.mem[_t_21 + 10] = _o_228;
      e.mem[_t_21 + 11] = _o_229;
      e.mem[_t_21 + 12] = _o_230;
      e.mem[_t_21 + 13] = _o_231;
      e.mem[_t_21 + 14] = _o_217;
      e.mem[_t_21 + 15] = _lq_4;
      e.mem[_t_21 + 16] = _o_218;
      e.mem[_t_21 + 17] = _f_41;
      return term_tsk(FID_pf_core_count_pass, _t_21);
    }
    r0 = _h_11;
    r1 = _o_219;
    r2 = _o_220;
    r3 = _o_221;
    r4 = _o_222;
    r5 = _o_223;
    r6 = _o_224;
    r7 = _o_225;
    r8 = _o_226;
    r9 = _o_227;
    r10 = _o_228;
    r11 = _o_229;
    r12 = _o_230;
    r13 = _o_231;
    r14 = _o_217;
    r15 = _lq_4;
    r16 = _o_218;
    r17 = _f_41;
    WL_JMP(FID_pf_core_count_pass);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_main_k33)
    WL_POPN(29);
    Term _o_236 = STK(0);
    u32 _k_20 = STK(1);
    Term _o_237 = STK(2);
    Term _f_42 = STK(3);
    u32 _o_238 = STK(4);
    u32 _lq_5 = STK(5);
    u32 _o_239 = STK(6);
    u32 _f_43 = STK(7);
    u32 _o_240 = STK(8);
    u32 _o_241 = STK(9);
    u32 _o_242 = STK(10);
    u32 _o_243 = STK(11);
    u32 _o_244 = STK(12);
    u32 _o_245 = STK(13);
    u32 _o_246 = STK(14);
    u32 _o_247 = STK(15);
    u32 _o_248 = STK(16);
    u32 _o_249 = STK(17);
    u32 _o_250 = STK(18);
    u32 _o_251 = STK(19);
    u32 _o_252 = STK(20);
    u32 _h_15 = STK(21);
    u32 _k_21 = STK(22);
    u32 _o_253 = STK(23);
    u32 _o_254 = STK(24);
    u32 _o_255 = STK(25);
    u32 _h_16 = STK(26);
    u32 _o_256 = STK(27);
    u32 _nb_2 = STK(28);
    Term _h_14 = r0;
    WL_OPEN
    if (seq) {
      WL_ROOM(30);
      STK(0) = _o_236;
      STK(1) = _o_237;
      STK(2) = _f_42;
      STK(3) = _o_240;
      STK(4) = _o_241;
      STK(5) = _o_242;
      STK(6) = _o_243;
      STK(7) = _o_244;
      STK(8) = _o_245;
      STK(9) = _o_246;
      STK(10) = _o_247;
      STK(11) = _o_248;
      STK(12) = _o_249;
      STK(13) = _o_250;
      STK(14) = _o_251;
      STK(15) = _o_252;
      STK(16) = _o_238;
      STK(17) = _lq_5;
      STK(18) = _o_239;
      STK(19) = _f_43;
      STK(20) = _h_15;
      STK(21) = _k_21;
      STK(22) = _o_253;
      STK(23) = _o_254;
      STK(24) = _o_255;
      STK(25) = _h_16;
      STK(26) = _o_256;
      STK(27) = _nb_2;
      STK(28) = _h_14;
      STK(29) = FID_main_k35;
      WL_PUSHN(30);
    } else {
      u64 _t_22 = task_node(e, FID_main_k35, WL_CONT, WL_IDX, 1);
      e.mem[_t_22 + 0] = _o_236;
      e.mem[_t_22 + 1] = _o_237;
      e.mem[_t_22 + 2] = _f_42;
      e.mem[_t_22 + 3] = _o_240;
      e.mem[_t_22 + 4] = _o_241;
      e.mem[_t_22 + 5] = _o_242;
      e.mem[_t_22 + 6] = _o_243;
      e.mem[_t_22 + 7] = _o_244;
      e.mem[_t_22 + 8] = _o_245;
      e.mem[_t_22 + 9] = _o_246;
      e.mem[_t_22 + 10] = _o_247;
      e.mem[_t_22 + 11] = _o_248;
      e.mem[_t_22 + 12] = _o_249;
      e.mem[_t_22 + 13] = _o_250;
      e.mem[_t_22 + 14] = _o_251;
      e.mem[_t_22 + 15] = _o_252;
      e.mem[_t_22 + 16] = _o_238;
      e.mem[_t_22 + 17] = _lq_5;
      e.mem[_t_22 + 18] = _o_239;
      e.mem[_t_22 + 19] = _f_43;
      e.mem[_t_22 + 20] = _h_15;
      e.mem[_t_22 + 21] = _k_21;
      e.mem[_t_22 + 22] = _o_253;
      e.mem[_t_22 + 23] = _o_254;
      e.mem[_t_22 + 24] = _o_255;
      e.mem[_t_22 + 25] = _h_16;
      e.mem[_t_22 + 26] = _o_256;
      e.mem[_t_22 + 27] = _nb_2;
      e.mem[_t_22 + 28] = _h_14;
      WL_CONT = term_tsk(FID_main_k35, _t_22);
      WL_IDX = 29;
    }
    if (!DEVICE && !seq && fid_nofk(FID_U32_show)) {
      u64 _t_23 = task_node(e, FID_U32_show, WL_CONT, WL_IDX, 0);
      e.mem[_t_23 + 0] = _k_20;
      return term_tsk(FID_U32_show, _t_23);
    }
    r0 = _k_20;
    WL_JMP(FID_U32_show);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_main_k35)
    WL_POPN(29);
    Term _o_257 = STK(0);
    Term _o_258 = STK(1);
    Term _f_44 = STK(2);
    u32 _o_259 = STK(3);
    u32 _o_260 = STK(4);
    u32 _o_261 = STK(5);
    u32 _o_262 = STK(6);
    u32 _o_263 = STK(7);
    u32 _o_264 = STK(8);
    u32 _o_265 = STK(9);
    u32 _o_266 = STK(10);
    u32 _o_267 = STK(11);
    u32 _o_268 = STK(12);
    u32 _o_269 = STK(13);
    u32 _o_270 = STK(14);
    u32 _o_271 = STK(15);
    u32 _o_272 = STK(16);
    u32 _lq_6 = STK(17);
    u32 _o_273 = STK(18);
    u32 _f_45 = STK(19);
    u32 _h_18 = STK(20);
    u32 _k_22 = STK(21);
    u32 _o_274 = STK(22);
    u32 _o_275 = STK(23);
    u32 _o_276 = STK(24);
    u32 _h_19 = STK(25);
    u32 _o_277 = STK(26);
    u32 _nb_3 = STK(27);
    Term _h_20 = STK(28);
    Term _h_17 = r0;
    WL_OPEN
    Term _o_278[5];
    if (spin_pf_num_dec_parse(e, _o_278, _o_258) == 0) {
      return 0;
    }
    term_sink(e, _o_258);
    if (seq) {
      WL_ROOM(30);
      STK(0) = _o_257;
      STK(1) = _f_44;
      STK(2) = _o_259;
      STK(3) = _o_260;
      STK(4) = _o_261;
      STK(5) = _o_262;
      STK(6) = _o_263;
      STK(7) = _o_264;
      STK(8) = _o_265;
      STK(9) = _o_266;
      STK(10) = _o_267;
      STK(11) = _o_268;
      STK(12) = _o_269;
      STK(13) = _o_270;
      STK(14) = _o_271;
      STK(15) = _o_272;
      STK(16) = _lq_6;
      STK(17) = _o_273;
      STK(18) = _f_45;
      STK(19) = _h_18;
      STK(20) = _k_22;
      STK(21) = _o_274;
      STK(22) = _o_275;
      STK(23) = _o_276;
      STK(24) = _h_19;
      STK(25) = _o_277;
      STK(26) = _nb_3;
      STK(27) = _h_20;
      STK(28) = _h_17;
      STK(29) = FID_main_k37;
      WL_PUSHN(30);
    } else {
      u64 _t_24 = task_node(e, FID_main_k37, WL_CONT, WL_IDX, 1);
      e.mem[_t_24 + 0] = _o_257;
      e.mem[_t_24 + 1] = _f_44;
      e.mem[_t_24 + 2] = _o_259;
      e.mem[_t_24 + 3] = _o_260;
      e.mem[_t_24 + 4] = _o_261;
      e.mem[_t_24 + 5] = _o_262;
      e.mem[_t_24 + 6] = _o_263;
      e.mem[_t_24 + 7] = _o_264;
      e.mem[_t_24 + 8] = _o_265;
      e.mem[_t_24 + 9] = _o_266;
      e.mem[_t_24 + 10] = _o_267;
      e.mem[_t_24 + 11] = _o_268;
      e.mem[_t_24 + 12] = _o_269;
      e.mem[_t_24 + 13] = _o_270;
      e.mem[_t_24 + 14] = _o_271;
      e.mem[_t_24 + 15] = _o_272;
      e.mem[_t_24 + 16] = _lq_6;
      e.mem[_t_24 + 17] = _o_273;
      e.mem[_t_24 + 18] = _f_45;
      e.mem[_t_24 + 19] = _h_18;
      e.mem[_t_24 + 20] = _k_22;
      e.mem[_t_24 + 21] = _o_274;
      e.mem[_t_24 + 22] = _o_275;
      e.mem[_t_24 + 23] = _o_276;
      e.mem[_t_24 + 24] = _h_19;
      e.mem[_t_24 + 25] = _o_277;
      e.mem[_t_24 + 26] = _nb_3;
      e.mem[_t_24 + 27] = _h_20;
      e.mem[_t_24 + 28] = _h_17;
      WL_CONT = term_tsk(FID_main_k37, _t_24);
      WL_IDX = 29;
    }
    if (!DEVICE && !seq && fid_nofk(FID_pf_num_dec_g)) {
      u64 _t_25 = task_node(e, FID_pf_num_dec_g, WL_CONT, WL_IDX, 0);
      e.mem[_t_25 + 0] = (u32)_o_278[0];
      e.mem[_t_25 + 1] = _o_278[1];
      e.mem[_t_25 + 2] = (u32)_o_278[2];
      e.mem[_t_25 + 3] = (u32)_o_278[3];
      e.mem[_t_25 + 4] = (u32)_o_278[4];
      return term_tsk(FID_pf_num_dec_g, _t_25);
    }
    r0 = (u32)_o_278[0];
    r1 = _o_278[1];
    r2 = (u32)_o_278[2];
    r3 = (u32)_o_278[3];
    r4 = (u32)_o_278[4];
    WL_JMP(FID_pf_num_dec_g);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_main_k37)
    WL_POPN(29);
    Term _o_279 = STK(0);
    Term _f_46 = STK(1);
    u32 _o_280 = STK(2);
    u32 _o_281 = STK(3);
    u32 _o_282 = STK(4);
    u32 _o_283 = STK(5);
    u32 _o_284 = STK(6);
    u32 _o_285 = STK(7);
    u32 _o_286 = STK(8);
    u32 _o_287 = STK(9);
    u32 _o_288 = STK(10);
    u32 _o_289 = STK(11);
    u32 _o_290 = STK(12);
    u32 _o_291 = STK(13);
    u32 _o_292 = STK(14);
    u32 _o_293 = STK(15);
    u32 _lq_7 = STK(16);
    u32 _o_294 = STK(17);
    u32 _f_47 = STK(18);
    u32 _h_22 = STK(19);
    u32 _k_23 = STK(20);
    u32 _o_295 = STK(21);
    u32 _o_296 = STK(22);
    u32 _o_297 = STK(23);
    u32 _h_23 = STK(24);
    u32 _o_298 = STK(25);
    u32 _nb_4 = STK(26);
    Term _h_24 = STK(27);
    Term _h_25 = STK(28);
    Term _h_21 = r0;
    WL_OPEN
    if (seq) {
      WL_ROOM(30);
      STK(0) = _o_279;
      STK(1) = _f_46;
      STK(2) = _o_280;
      STK(3) = _o_281;
      STK(4) = _o_282;
      STK(5) = _o_283;
      STK(6) = _o_284;
      STK(7) = _o_285;
      STK(8) = _o_286;
      STK(9) = _o_287;
      STK(10) = _o_288;
      STK(11) = _o_289;
      STK(12) = _o_290;
      STK(13) = _o_291;
      STK(14) = _o_292;
      STK(15) = _o_293;
      STK(16) = _lq_7;
      STK(17) = _o_294;
      STK(18) = _f_47;
      STK(19) = _h_22;
      STK(20) = _k_23;
      STK(21) = _o_295;
      STK(22) = _o_296;
      STK(23) = _o_297;
      STK(24) = _h_23;
      STK(25) = _o_298;
      STK(26) = _nb_4;
      STK(27) = _h_24;
      STK(28) = _h_25;
      STK(29) = FID_main_k39;
      WL_PUSHN(30);
    } else {
      u64 _t_26 = task_node(e, FID_main_k39, WL_CONT, WL_IDX, 1);
      e.mem[_t_26 + 0] = _o_279;
      e.mem[_t_26 + 1] = _f_46;
      e.mem[_t_26 + 2] = _o_280;
      e.mem[_t_26 + 3] = _o_281;
      e.mem[_t_26 + 4] = _o_282;
      e.mem[_t_26 + 5] = _o_283;
      e.mem[_t_26 + 6] = _o_284;
      e.mem[_t_26 + 7] = _o_285;
      e.mem[_t_26 + 8] = _o_286;
      e.mem[_t_26 + 9] = _o_287;
      e.mem[_t_26 + 10] = _o_288;
      e.mem[_t_26 + 11] = _o_289;
      e.mem[_t_26 + 12] = _o_290;
      e.mem[_t_26 + 13] = _o_291;
      e.mem[_t_26 + 14] = _o_292;
      e.mem[_t_26 + 15] = _o_293;
      e.mem[_t_26 + 16] = _lq_7;
      e.mem[_t_26 + 17] = _o_294;
      e.mem[_t_26 + 18] = _f_47;
      e.mem[_t_26 + 19] = _h_22;
      e.mem[_t_26 + 20] = _k_23;
      e.mem[_t_26 + 21] = _o_295;
      e.mem[_t_26 + 22] = _o_296;
      e.mem[_t_26 + 23] = _o_297;
      e.mem[_t_26 + 24] = _h_23;
      e.mem[_t_26 + 25] = _o_298;
      e.mem[_t_26 + 26] = _nb_4;
      e.mem[_t_26 + 27] = _h_24;
      e.mem[_t_26 + 28] = _h_25;
      WL_CONT = term_tsk(FID_main_k39, _t_26);
      WL_IDX = 29;
    }
    if (!DEVICE && !seq && fid_nofk(FID_String_append)) {
      u64 _t_27 = task_node(e, FID_String_append, WL_CONT, WL_IDX, 0);
      e.mem[_t_27 + 0] = _h_21;
      e.mem[_t_27 + 1] = term_ctr(CID_SCon, STAT_OFF + 14);
      return term_tsk(FID_String_append, _t_27);
    }
    r0 = _h_21;
    r1 = term_ctr(CID_SCon, STAT_OFF + 14);
    WL_JMP(FID_String_append);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_main_k39)
    WL_POPN(29);
    Term _o_299 = STK(0);
    Term _f_48 = STK(1);
    u32 _o_300 = STK(2);
    u32 _o_301 = STK(3);
    u32 _o_302 = STK(4);
    u32 _o_303 = STK(5);
    u32 _o_304 = STK(6);
    u32 _o_305 = STK(7);
    u32 _o_306 = STK(8);
    u32 _o_307 = STK(9);
    u32 _o_308 = STK(10);
    u32 _o_309 = STK(11);
    u32 _o_310 = STK(12);
    u32 _o_311 = STK(13);
    u32 _o_312 = STK(14);
    u32 _o_313 = STK(15);
    u32 _lq_8 = STK(16);
    u32 _o_314 = STK(17);
    u32 _f_49 = STK(18);
    u32 _h_27 = STK(19);
    u32 _k_24 = STK(20);
    u32 _o_315 = STK(21);
    u32 _o_316 = STK(22);
    u32 _o_317 = STK(23);
    u32 _h_28 = STK(24);
    u32 _o_318 = STK(25);
    u32 _nb_5 = STK(26);
    Term _h_29 = STK(27);
    Term _h_30 = STK(28);
    Term _h_26 = r0;
    WL_OPEN
    if (seq) {
      WL_ROOM(30);
      STK(0) = _o_299;
      STK(1) = _f_48;
      STK(2) = _o_300;
      STK(3) = _o_301;
      STK(4) = _o_302;
      STK(5) = _o_303;
      STK(6) = _o_304;
      STK(7) = _o_305;
      STK(8) = _o_306;
      STK(9) = _o_307;
      STK(10) = _o_308;
      STK(11) = _o_309;
      STK(12) = _o_310;
      STK(13) = _o_311;
      STK(14) = _o_312;
      STK(15) = _o_313;
      STK(16) = _lq_8;
      STK(17) = _o_314;
      STK(18) = _f_49;
      STK(19) = _h_27;
      STK(20) = _k_24;
      STK(21) = _o_315;
      STK(22) = _o_316;
      STK(23) = _o_317;
      STK(24) = _h_28;
      STK(25) = _o_318;
      STK(26) = _nb_5;
      STK(27) = _h_29;
      STK(28) = _h_30;
      STK(29) = FID_main_k41;
      WL_PUSHN(30);
    } else {
      u64 _t_28 = task_node(e, FID_main_k41, WL_CONT, WL_IDX, 1);
      e.mem[_t_28 + 0] = _o_299;
      e.mem[_t_28 + 1] = _f_48;
      e.mem[_t_28 + 2] = _o_300;
      e.mem[_t_28 + 3] = _o_301;
      e.mem[_t_28 + 4] = _o_302;
      e.mem[_t_28 + 5] = _o_303;
      e.mem[_t_28 + 6] = _o_304;
      e.mem[_t_28 + 7] = _o_305;
      e.mem[_t_28 + 8] = _o_306;
      e.mem[_t_28 + 9] = _o_307;
      e.mem[_t_28 + 10] = _o_308;
      e.mem[_t_28 + 11] = _o_309;
      e.mem[_t_28 + 12] = _o_310;
      e.mem[_t_28 + 13] = _o_311;
      e.mem[_t_28 + 14] = _o_312;
      e.mem[_t_28 + 15] = _o_313;
      e.mem[_t_28 + 16] = _lq_8;
      e.mem[_t_28 + 17] = _o_314;
      e.mem[_t_28 + 18] = _f_49;
      e.mem[_t_28 + 19] = _h_27;
      e.mem[_t_28 + 20] = _k_24;
      e.mem[_t_28 + 21] = _o_315;
      e.mem[_t_28 + 22] = _o_316;
      e.mem[_t_28 + 23] = _o_317;
      e.mem[_t_28 + 24] = _h_28;
      e.mem[_t_28 + 25] = _o_318;
      e.mem[_t_28 + 26] = _nb_5;
      e.mem[_t_28 + 27] = _h_29;
      e.mem[_t_28 + 28] = _h_30;
      WL_CONT = term_tsk(FID_main_k41, _t_28);
      WL_IDX = 29;
    }
    if (!DEVICE && !seq && fid_nofk(FID_String_append)) {
      u64 _t_29 = task_node(e, FID_String_append, WL_CONT, WL_IDX, 0);
      e.mem[_t_29 + 0] = term_ctr(CID_SCon, STAT_OFF + 120);
      e.mem[_t_29 + 1] = _h_26;
      return term_tsk(FID_String_append, _t_29);
    }
    r0 = term_ctr(CID_SCon, STAT_OFF + 120);
    r1 = _h_26;
    WL_JMP(FID_String_append);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_main_k41)
    WL_POPN(29);
    Term _o_319 = STK(0);
    Term _f_50 = STK(1);
    u32 _o_320 = STK(2);
    u32 _o_321 = STK(3);
    u32 _o_322 = STK(4);
    u32 _o_323 = STK(5);
    u32 _o_324 = STK(6);
    u32 _o_325 = STK(7);
    u32 _o_326 = STK(8);
    u32 _o_327 = STK(9);
    u32 _o_328 = STK(10);
    u32 _o_329 = STK(11);
    u32 _o_330 = STK(12);
    u32 _o_331 = STK(13);
    u32 _o_332 = STK(14);
    u32 _o_333 = STK(15);
    u32 _lq_9 = STK(16);
    u32 _o_334 = STK(17);
    u32 _f_51 = STK(18);
    u32 _h_32 = STK(19);
    u32 _k_25 = STK(20);
    u32 _o_335 = STK(21);
    u32 _o_336 = STK(22);
    u32 _o_337 = STK(23);
    u32 _h_33 = STK(24);
    u32 _o_338 = STK(25);
    u32 _nb_6 = STK(26);
    Term _h_34 = STK(27);
    Term _h_35 = STK(28);
    Term _h_31 = r0;
    WL_OPEN
    if (seq) {
      WL_ROOM(29);
      STK(0) = _o_319;
      STK(1) = _f_50;
      STK(2) = _o_320;
      STK(3) = _o_321;
      STK(4) = _o_322;
      STK(5) = _o_323;
      STK(6) = _o_324;
      STK(7) = _o_325;
      STK(8) = _o_326;
      STK(9) = _o_327;
      STK(10) = _o_328;
      STK(11) = _o_329;
      STK(12) = _o_330;
      STK(13) = _o_331;
      STK(14) = _o_332;
      STK(15) = _o_333;
      STK(16) = _lq_9;
      STK(17) = _o_334;
      STK(18) = _f_51;
      STK(19) = _h_32;
      STK(20) = _k_25;
      STK(21) = _o_335;
      STK(22) = _o_336;
      STK(23) = _o_337;
      STK(24) = _h_33;
      STK(25) = _o_338;
      STK(26) = _nb_6;
      STK(27) = _h_34;
      STK(28) = FID_main_k43;
      WL_PUSHN(29);
    } else {
      u64 _t_30 = task_node(e, FID_main_k43, WL_CONT, WL_IDX, 1);
      e.mem[_t_30 + 0] = _o_319;
      e.mem[_t_30 + 1] = _f_50;
      e.mem[_t_30 + 2] = _o_320;
      e.mem[_t_30 + 3] = _o_321;
      e.mem[_t_30 + 4] = _o_322;
      e.mem[_t_30 + 5] = _o_323;
      e.mem[_t_30 + 6] = _o_324;
      e.mem[_t_30 + 7] = _o_325;
      e.mem[_t_30 + 8] = _o_326;
      e.mem[_t_30 + 9] = _o_327;
      e.mem[_t_30 + 10] = _o_328;
      e.mem[_t_30 + 11] = _o_329;
      e.mem[_t_30 + 12] = _o_330;
      e.mem[_t_30 + 13] = _o_331;
      e.mem[_t_30 + 14] = _o_332;
      e.mem[_t_30 + 15] = _o_333;
      e.mem[_t_30 + 16] = _lq_9;
      e.mem[_t_30 + 17] = _o_334;
      e.mem[_t_30 + 18] = _f_51;
      e.mem[_t_30 + 19] = _h_32;
      e.mem[_t_30 + 20] = _k_25;
      e.mem[_t_30 + 21] = _o_335;
      e.mem[_t_30 + 22] = _o_336;
      e.mem[_t_30 + 23] = _o_337;
      e.mem[_t_30 + 24] = _h_33;
      e.mem[_t_30 + 25] = _o_338;
      e.mem[_t_30 + 26] = _nb_6;
      e.mem[_t_30 + 27] = _h_34;
      WL_CONT = term_tsk(FID_main_k43, _t_30);
      WL_IDX = 28;
    }
    if (!DEVICE && !seq && fid_nofk(FID_String_append)) {
      u64 _t_31 = task_node(e, FID_String_append, WL_CONT, WL_IDX, 0);
      e.mem[_t_31 + 0] = _h_35;
      e.mem[_t_31 + 1] = _h_31;
      return term_tsk(FID_String_append, _t_31);
    }
    r0 = _h_35;
    r1 = _h_31;
    WL_JMP(FID_String_append);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_main_k43)
    WL_POPN(28);
    Term _o_339 = STK(0);
    Term _f_52 = STK(1);
    u32 _o_340 = STK(2);
    u32 _o_341 = STK(3);
    u32 _o_342 = STK(4);
    u32 _o_343 = STK(5);
    u32 _o_344 = STK(6);
    u32 _o_345 = STK(7);
    u32 _o_346 = STK(8);
    u32 _o_347 = STK(9);
    u32 _o_348 = STK(10);
    u32 _o_349 = STK(11);
    u32 _o_350 = STK(12);
    u32 _o_351 = STK(13);
    u32 _o_352 = STK(14);
    u32 _o_353 = STK(15);
    u32 _lq_10 = STK(16);
    u32 _o_354 = STK(17);
    u32 _f_53 = STK(18);
    u32 _h_37 = STK(19);
    u32 _k_26 = STK(20);
    u32 _o_355 = STK(21);
    u32 _o_356 = STK(22);
    u32 _o_357 = STK(23);
    u32 _h_38 = STK(24);
    u32 _o_358 = STK(25);
    u32 _nb_7 = STK(26);
    Term _h_39 = STK(27);
    Term _h_36 = r0;
    WL_OPEN
    if (seq) {
      WL_ROOM(29);
      STK(0) = _o_339;
      STK(1) = _f_52;
      STK(2) = _o_340;
      STK(3) = _o_341;
      STK(4) = _o_342;
      STK(5) = _o_343;
      STK(6) = _o_344;
      STK(7) = _o_345;
      STK(8) = _o_346;
      STK(9) = _o_347;
      STK(10) = _o_348;
      STK(11) = _o_349;
      STK(12) = _o_350;
      STK(13) = _o_351;
      STK(14) = _o_352;
      STK(15) = _o_353;
      STK(16) = _lq_10;
      STK(17) = _o_354;
      STK(18) = _f_53;
      STK(19) = _h_37;
      STK(20) = _k_26;
      STK(21) = _o_355;
      STK(22) = _o_356;
      STK(23) = _o_357;
      STK(24) = _h_38;
      STK(25) = _o_358;
      STK(26) = _nb_7;
      STK(27) = _h_39;
      STK(28) = FID_main_k45;
      WL_PUSHN(29);
    } else {
      u64 _t_32 = task_node(e, FID_main_k45, WL_CONT, WL_IDX, 1);
      e.mem[_t_32 + 0] = _o_339;
      e.mem[_t_32 + 1] = _f_52;
      e.mem[_t_32 + 2] = _o_340;
      e.mem[_t_32 + 3] = _o_341;
      e.mem[_t_32 + 4] = _o_342;
      e.mem[_t_32 + 5] = _o_343;
      e.mem[_t_32 + 6] = _o_344;
      e.mem[_t_32 + 7] = _o_345;
      e.mem[_t_32 + 8] = _o_346;
      e.mem[_t_32 + 9] = _o_347;
      e.mem[_t_32 + 10] = _o_348;
      e.mem[_t_32 + 11] = _o_349;
      e.mem[_t_32 + 12] = _o_350;
      e.mem[_t_32 + 13] = _o_351;
      e.mem[_t_32 + 14] = _o_352;
      e.mem[_t_32 + 15] = _o_353;
      e.mem[_t_32 + 16] = _lq_10;
      e.mem[_t_32 + 17] = _o_354;
      e.mem[_t_32 + 18] = _f_53;
      e.mem[_t_32 + 19] = _h_37;
      e.mem[_t_32 + 20] = _k_26;
      e.mem[_t_32 + 21] = _o_355;
      e.mem[_t_32 + 22] = _o_356;
      e.mem[_t_32 + 23] = _o_357;
      e.mem[_t_32 + 24] = _h_38;
      e.mem[_t_32 + 25] = _o_358;
      e.mem[_t_32 + 26] = _nb_7;
      e.mem[_t_32 + 27] = _h_39;
      WL_CONT = term_tsk(FID_main_k45, _t_32);
      WL_IDX = 28;
    }
    if (!DEVICE && !seq && fid_nofk(FID_String_append)) {
      u64 _t_33 = task_node(e, FID_String_append, WL_CONT, WL_IDX, 0);
      e.mem[_t_33 + 0] = term_ctr(CID_SCon, STAT_OFF + 142);
      e.mem[_t_33 + 1] = _h_36;
      return term_tsk(FID_String_append, _t_33);
    }
    r0 = term_ctr(CID_SCon, STAT_OFF + 142);
    r1 = _h_36;
    WL_JMP(FID_String_append);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_main_k45)
    WL_POPN(28);
    Term _o_359 = STK(0);
    Term _f_54 = STK(1);
    u32 _o_360 = STK(2);
    u32 _o_361 = STK(3);
    u32 _o_362 = STK(4);
    u32 _o_363 = STK(5);
    u32 _o_364 = STK(6);
    u32 _o_365 = STK(7);
    u32 _o_366 = STK(8);
    u32 _o_367 = STK(9);
    u32 _o_368 = STK(10);
    u32 _o_369 = STK(11);
    u32 _o_370 = STK(12);
    u32 _o_371 = STK(13);
    u32 _o_372 = STK(14);
    u32 _o_373 = STK(15);
    u32 _lq_11 = STK(16);
    u32 _o_374 = STK(17);
    u32 _f_55 = STK(18);
    u32 _h_41 = STK(19);
    u32 _k_27 = STK(20);
    u32 _o_375 = STK(21);
    u32 _o_376 = STK(22);
    u32 _o_377 = STK(23);
    u32 _h_42 = STK(24);
    u32 _o_378 = STK(25);
    u32 _nb_8 = STK(26);
    Term _h_43 = STK(27);
    Term _h_40 = r0;
    WL_OPEN
    if (seq) {
      WL_ROOM(30);
      STK(0) = _o_359;
      STK(1) = _f_54;
      STK(2) = _o_360;
      STK(3) = _o_361;
      STK(4) = _o_362;
      STK(5) = _o_363;
      STK(6) = _o_364;
      STK(7) = _o_365;
      STK(8) = _o_366;
      STK(9) = _o_367;
      STK(10) = _o_368;
      STK(11) = _o_369;
      STK(12) = _o_370;
      STK(13) = _o_371;
      STK(14) = _o_372;
      STK(15) = _o_373;
      STK(16) = _lq_11;
      STK(17) = _o_374;
      STK(18) = _f_55;
      STK(19) = _h_41;
      STK(20) = _k_27;
      STK(21) = _o_375;
      STK(22) = _o_376;
      STK(23) = _o_377;
      STK(24) = _h_42;
      STK(25) = _o_378;
      STK(26) = _nb_8;
      STK(27) = _h_43;
      STK(28) = _h_40;
      STK(29) = FID_main_k47;
      WL_PUSHN(30);
    } else {
      u64 _t_34 = task_node(e, FID_main_k47, WL_CONT, WL_IDX, 1);
      e.mem[_t_34 + 0] = _o_359;
      e.mem[_t_34 + 1] = _f_54;
      e.mem[_t_34 + 2] = _o_360;
      e.mem[_t_34 + 3] = _o_361;
      e.mem[_t_34 + 4] = _o_362;
      e.mem[_t_34 + 5] = _o_363;
      e.mem[_t_34 + 6] = _o_364;
      e.mem[_t_34 + 7] = _o_365;
      e.mem[_t_34 + 8] = _o_366;
      e.mem[_t_34 + 9] = _o_367;
      e.mem[_t_34 + 10] = _o_368;
      e.mem[_t_34 + 11] = _o_369;
      e.mem[_t_34 + 12] = _o_370;
      e.mem[_t_34 + 13] = _o_371;
      e.mem[_t_34 + 14] = _o_372;
      e.mem[_t_34 + 15] = _o_373;
      e.mem[_t_34 + 16] = _lq_11;
      e.mem[_t_34 + 17] = _o_374;
      e.mem[_t_34 + 18] = _f_55;
      e.mem[_t_34 + 19] = _h_41;
      e.mem[_t_34 + 20] = _k_27;
      e.mem[_t_34 + 21] = _o_375;
      e.mem[_t_34 + 22] = _o_376;
      e.mem[_t_34 + 23] = _o_377;
      e.mem[_t_34 + 24] = _h_42;
      e.mem[_t_34 + 25] = _o_378;
      e.mem[_t_34 + 26] = _nb_8;
      e.mem[_t_34 + 27] = _h_43;
      e.mem[_t_34 + 28] = _h_40;
      WL_CONT = term_tsk(FID_main_k47, _t_34);
      WL_IDX = 29;
    }
    if (!DEVICE && !seq && fid_nofk(FID_names_line)) {
      u64 _t_35 = task_node(e, FID_names_line, WL_CONT, WL_IDX, 0);
      e.mem[_t_35 + 0] = _f_54;
      e.mem[_t_35 + 1] = term_ctr(CID_Con, STAT_OFF + 144);
      return term_tsk(FID_names_line, _t_35);
    }
    r0 = _f_54;
    r1 = term_ctr(CID_Con, STAT_OFF + 144);
    WL_JMP(FID_names_line);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_main_k47)
    WL_POPN(29);
    Term _o_379 = STK(0);
    Term _f_56 = STK(1);
    u32 _o_380 = STK(2);
    u32 _o_381 = STK(3);
    u32 _o_382 = STK(4);
    u32 _o_383 = STK(5);
    u32 _o_384 = STK(6);
    u32 _o_385 = STK(7);
    u32 _o_386 = STK(8);
    u32 _o_387 = STK(9);
    u32 _o_388 = STK(10);
    u32 _o_389 = STK(11);
    u32 _o_390 = STK(12);
    u32 _o_391 = STK(13);
    u32 _o_392 = STK(14);
    u32 _o_393 = STK(15);
    u32 _lq_12 = STK(16);
    u32 _o_394 = STK(17);
    u32 _f_57 = STK(18);
    u32 _h_45 = STK(19);
    u32 _k_28 = STK(20);
    u32 _o_395 = STK(21);
    u32 _o_396 = STK(22);
    u32 _o_397 = STK(23);
    u32 _h_46 = STK(24);
    u32 _o_398 = STK(25);
    u32 _nb_9 = STK(26);
    Term _h_47 = STK(27);
    Term _h_48 = STK(28);
    Term _h_44 = r0;
    WL_OPEN
    Term _o_399[1];
    if (spin_str_bytes(e, _o_399, _h_48, term_pak(CID_Nil, 0)) == 0) {
      return 0;
    }
    if (seq) {
      WL_ROOM(29);
      STK(0) = _o_379;
      STK(1) = _f_56;
      STK(2) = _o_380;
      STK(3) = _o_381;
      STK(4) = _o_382;
      STK(5) = _o_383;
      STK(6) = _o_384;
      STK(7) = _o_385;
      STK(8) = _o_386;
      STK(9) = _o_387;
      STK(10) = _o_388;
      STK(11) = _o_389;
      STK(12) = _o_390;
      STK(13) = _o_391;
      STK(14) = _o_392;
      STK(15) = _o_393;
      STK(16) = _lq_12;
      STK(17) = _o_394;
      STK(18) = _f_57;
      STK(19) = _h_45;
      STK(20) = _k_28;
      STK(21) = _o_395;
      STK(22) = _o_396;
      STK(23) = _o_397;
      STK(24) = _h_46;
      STK(25) = _o_398;
      STK(26) = _nb_9;
      STK(27) = _h_47;
      STK(28) = FID_main_k49;
      WL_PUSHN(29);
    } else {
      u64 _t_36 = task_node(e, FID_main_k49, WL_CONT, WL_IDX, 1);
      e.mem[_t_36 + 0] = _o_379;
      e.mem[_t_36 + 1] = _f_56;
      e.mem[_t_36 + 2] = _o_380;
      e.mem[_t_36 + 3] = _o_381;
      e.mem[_t_36 + 4] = _o_382;
      e.mem[_t_36 + 5] = _o_383;
      e.mem[_t_36 + 6] = _o_384;
      e.mem[_t_36 + 7] = _o_385;
      e.mem[_t_36 + 8] = _o_386;
      e.mem[_t_36 + 9] = _o_387;
      e.mem[_t_36 + 10] = _o_388;
      e.mem[_t_36 + 11] = _o_389;
      e.mem[_t_36 + 12] = _o_390;
      e.mem[_t_36 + 13] = _o_391;
      e.mem[_t_36 + 14] = _o_392;
      e.mem[_t_36 + 15] = _o_393;
      e.mem[_t_36 + 16] = _lq_12;
      e.mem[_t_36 + 17] = _o_394;
      e.mem[_t_36 + 18] = _f_57;
      e.mem[_t_36 + 19] = _h_45;
      e.mem[_t_36 + 20] = _k_28;
      e.mem[_t_36 + 21] = _o_395;
      e.mem[_t_36 + 22] = _o_396;
      e.mem[_t_36 + 23] = _o_397;
      e.mem[_t_36 + 24] = _h_46;
      e.mem[_t_36 + 25] = _o_398;
      e.mem[_t_36 + 26] = _nb_9;
      e.mem[_t_36 + 27] = _h_47;
      WL_CONT = term_tsk(FID_main_k49, _t_36);
      WL_IDX = 28;
    }
    if (!DEVICE && !seq && fid_nofk(FID_bytes_app)) {
      u64 _t_37 = task_node(e, FID_bytes_app, WL_CONT, WL_IDX, 0);
      e.mem[_t_37 + 0] = _o_399[0];
      e.mem[_t_37 + 1] = _h_44;
      return term_tsk(FID_bytes_app, _t_37);
    }
    r0 = _o_399[0];
    r1 = _h_44;
    WL_JMP(FID_bytes_app);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_main_k49)
    WL_POPN(28);
    Term _o_400 = STK(0);
    Term _f_58 = STK(1);
    u32 _o_401 = STK(2);
    u32 _o_402 = STK(3);
    u32 _o_403 = STK(4);
    u32 _o_404 = STK(5);
    u32 _o_405 = STK(6);
    u32 _o_406 = STK(7);
    u32 _o_407 = STK(8);
    u32 _o_408 = STK(9);
    u32 _o_409 = STK(10);
    u32 _o_410 = STK(11);
    u32 _o_411 = STK(12);
    u32 _o_412 = STK(13);
    u32 _o_413 = STK(14);
    u32 _o_414 = STK(15);
    u32 _lq_13 = STK(16);
    u32 _o_415 = STK(17);
    u32 _f_59 = STK(18);
    u32 _h_49 = STK(19);
    u32 _k_29 = STK(20);
    u32 _o_416 = STK(21);
    u32 _o_417 = STK(22);
    u32 _o_418 = STK(23);
    u32 _h_50 = STK(24);
    u32 _o_419 = STK(25);
    u32 _nb_10 = STK(26);
    Term _h_51 = STK(27);
    Term _hdr_0 = r0;
    WL_OPEN
    u64 _nd_12 = heap_alloc(e, 5);
    e.mem[_nd_12 + 0] = _o_400;
    e.mem[_nd_12 + 1] = _f_58;
    e.mem[_nd_12 + 2] = _o_401;
    e.mem[_nd_12 + 3] = _o_402;
    e.mem[_nd_12 + 4] = _o_403;
    e.mem[_nd_12 + 5] = _o_404;
    e.mem[_nd_12 + 6] = _o_405;
    e.mem[_nd_12 + 7] = _o_406;
    e.mem[_nd_12 + 8] = _o_407;
    e.mem[_nd_12 + 9] = _o_408;
    e.mem[_nd_12 + 10] = _o_409;
    e.mem[_nd_12 + 11] = _o_410;
    e.mem[_nd_12 + 12] = _o_411;
    e.mem[_nd_12 + 13] = _o_412;
    e.mem[_nd_12 + 14] = _o_413;
    e.mem[_nd_12 + 15] = _o_414;
    e.mem[_nd_12 + 16] = _lq_13;
    e.mem[_nd_12 + 17] = _o_415;
    e.mem[_nd_12 + 18] = _f_59;
    e.mem[_nd_12 + 19] = _h_49;
    e.mem[_nd_12 + 20] = _k_29;
    e.mem[_nd_12 + 21] = _o_416;
    e.mem[_nd_12 + 22] = _o_417;
    e.mem[_nd_12 + 23] = _o_418;
    e.mem[_nd_12 + 24] = _h_50;
    e.mem[_nd_12 + 25] = _o_419;
    e.mem[_nd_12 + 26] = _nb_10;
    e.mem[_nd_12 + 27] = _h_51;
    e.mem[_nd_12 + 28] = _hdr_0;
    r0 = term_clo(FID_main_c50, _nd_12);
    WL_RETN(1);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_main_c50)
    Term _o_420 = r0;
    Term _f_60 = r1;
    u32 _o_421 = r2;
    u32 _o_422 = r3;
    u32 _o_423 = r4;
    u32 _o_424 = r5;
    u32 _o_425 = r6;
    u32 _o_426 = r7;
    u32 _o_427 = r8;
    u32 _o_428 = r9;
    u32 _o_429 = r10;
    u32 _o_430 = r11;
    u32 _o_431 = r12;
    u32 _o_432 = r13;
    u32 _o_433 = r14;
    u32 _o_434 = r15;
    u32 _lq_14 = r16;
    u32 _o_435 = r17;
    u32 _f_61 = r18;
    u32 _h_52 = r19;
    u32 _k_30 = r20;
    u32 _o_436 = r21;
    u32 _o_437 = r22;
    u32 _o_438 = r23;
    u32 _h_53 = r24;
    u32 _o_439 = r25;
    u32 _nb_11 = r26;
    Term _h_54 = r27;
    Term _hdr_1 = r28;
    Term _x_21 = r29;
    WL_OPEN
    u64 _nd_13 = heap_alloc(e, 1);
    e.mem[_nd_13 + 0] = _o_420;
    e.mem[_nd_13 + 1] = term_ctr(CID_SCon, STAT_OFF + 146);
    Term _o_440[1];
    if (spin_IO_try(e, _o_440, term_clo(FID_File_open, _nd_13)) == 0) {
      return 0;
    }
    u64 _nd_14 = heap_alloc(e, 5);
    e.mem[_nd_14 + 0] = _f_60;
    e.mem[_nd_14 + 1] = _o_421;
    e.mem[_nd_14 + 2] = _o_422;
    e.mem[_nd_14 + 3] = _o_423;
    e.mem[_nd_14 + 4] = _o_424;
    e.mem[_nd_14 + 5] = _o_425;
    e.mem[_nd_14 + 6] = _o_426;
    e.mem[_nd_14 + 7] = _o_427;
    e.mem[_nd_14 + 8] = _o_428;
    e.mem[_nd_14 + 9] = _o_429;
    e.mem[_nd_14 + 10] = _o_430;
    e.mem[_nd_14 + 11] = _o_431;
    e.mem[_nd_14 + 12] = _o_432;
    e.mem[_nd_14 + 13] = _o_433;
    e.mem[_nd_14 + 14] = _o_434;
    e.mem[_nd_14 + 15] = _lq_14;
    e.mem[_nd_14 + 16] = _o_435;
    e.mem[_nd_14 + 17] = _f_61;
    e.mem[_nd_14 + 18] = _h_52;
    e.mem[_nd_14 + 19] = _k_30;
    e.mem[_nd_14 + 20] = _o_436;
    e.mem[_nd_14 + 21] = _o_437;
    e.mem[_nd_14 + 22] = _o_438;
    e.mem[_nd_14 + 23] = _h_53;
    e.mem[_nd_14 + 24] = _o_439;
    e.mem[_nd_14 + 25] = _nb_11;
    e.mem[_nd_14 + 26] = _h_54;
    e.mem[_nd_14 + 27] = _hdr_1;
    if (!DEVICE && !seq && fid_nofk(FID_IO_bind)) {
      u64 _t_48 = task_node(e, FID_IO_bind, WL_CONT, WL_IDX, 0);
      e.mem[_t_48 + 0] = _o_440[0];
      e.mem[_t_48 + 1] = term_clo(FID_main_c51, _nd_14);
      e.mem[_t_48 + 2] = _x_21;
      return term_tsk(FID_IO_bind, _t_48);
    }
    r0 = _o_440[0];
    r1 = term_clo(FID_main_c51, _nd_14);
    r2 = _x_21;
    WL_JMP(FID_IO_bind);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_main_c51)
    Term _f_62 = r0;
    u32 _o_441 = r1;
    u32 _o_442 = r2;
    u32 _o_443 = r3;
    u32 _o_444 = r4;
    u32 _o_445 = r5;
    u32 _o_446 = r6;
    u32 _o_447 = r7;
    u32 _o_448 = r8;
    u32 _o_449 = r9;
    u32 _o_450 = r10;
    u32 _o_451 = r11;
    u32 _o_452 = r12;
    u32 _o_453 = r13;
    u32 _o_454 = r14;
    u32 _lq_15 = r15;
    u32 _o_455 = r16;
    u32 _f_63 = r17;
    u32 _h_55 = r18;
    u32 _k_31 = r19;
    u32 _o_456 = r20;
    u32 _o_457 = r21;
    u32 _o_458 = r22;
    u32 _h_56 = r23;
    u32 _o_459 = r24;
    u32 _nb_12 = r25;
    Term _h_57 = r26;
    Term _hdr_2 = r27;
    Term _x_22 = r28;
    WL_OPEN
    if (seq) {
      WL_ROOM(29);
      STK(0) = _f_62;
      STK(1) = _o_441;
      STK(2) = _o_442;
      STK(3) = _o_443;
      STK(4) = _o_444;
      STK(5) = _o_445;
      STK(6) = _o_446;
      STK(7) = _o_447;
      STK(8) = _o_448;
      STK(9) = _o_449;
      STK(10) = _o_450;
      STK(11) = _o_451;
      STK(12) = _o_452;
      STK(13) = _o_453;
      STK(14) = _o_454;
      STK(15) = _lq_15;
      STK(16) = _o_455;
      STK(17) = _f_63;
      STK(18) = _h_55;
      STK(19) = _k_31;
      STK(20) = _o_456;
      STK(21) = _o_457;
      STK(22) = _o_458;
      STK(23) = _h_56;
      STK(24) = _o_459;
      STK(25) = _nb_12;
      STK(26) = _h_57;
      STK(27) = _x_22;
      STK(28) = FID_main_k53;
      WL_PUSHN(29);
    } else {
      u64 _t_38 = task_node(e, FID_main_k53, WL_CONT, WL_IDX, 1);
      e.mem[_t_38 + 0] = _f_62;
      e.mem[_t_38 + 1] = _o_441;
      e.mem[_t_38 + 2] = _o_442;
      e.mem[_t_38 + 3] = _o_443;
      e.mem[_t_38 + 4] = _o_444;
      e.mem[_t_38 + 5] = _o_445;
      e.mem[_t_38 + 6] = _o_446;
      e.mem[_t_38 + 7] = _o_447;
      e.mem[_t_38 + 8] = _o_448;
      e.mem[_t_38 + 9] = _o_449;
      e.mem[_t_38 + 10] = _o_450;
      e.mem[_t_38 + 11] = _o_451;
      e.mem[_t_38 + 12] = _o_452;
      e.mem[_t_38 + 13] = _o_453;
      e.mem[_t_38 + 14] = _o_454;
      e.mem[_t_38 + 15] = _lq_15;
      e.mem[_t_38 + 16] = _o_455;
      e.mem[_t_38 + 17] = _f_63;
      e.mem[_t_38 + 18] = _h_55;
      e.mem[_t_38 + 19] = _k_31;
      e.mem[_t_38 + 20] = _o_456;
      e.mem[_t_38 + 21] = _o_457;
      e.mem[_t_38 + 22] = _o_458;
      e.mem[_t_38 + 23] = _h_56;
      e.mem[_t_38 + 24] = _o_459;
      e.mem[_t_38 + 25] = _nb_12;
      e.mem[_t_38 + 26] = _h_57;
      e.mem[_t_38 + 27] = _x_22;
      WL_CONT = term_tsk(FID_main_k53, _t_38);
      WL_IDX = 28;
    }
    if (!DEVICE && !seq && fid_nofk(FID_bytes_app)) {
      u64 _t_39 = task_node(e, FID_bytes_app, WL_CONT, WL_IDX, 0);
      e.mem[_t_39 + 0] = _hdr_2;
      e.mem[_t_39 + 1] = term_ctr(CID_Con, STAT_OFF + 12);
      return term_tsk(FID_bytes_app, _t_39);
    }
    r0 = _hdr_2;
    r1 = term_ctr(CID_Con, STAT_OFF + 12);
    WL_JMP(FID_bytes_app);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_main_k53)
    WL_POPN(28);
    Term _f_64 = STK(0);
    u32 _o_460 = STK(1);
    u32 _o_461 = STK(2);
    u32 _o_462 = STK(3);
    u32 _o_463 = STK(4);
    u32 _o_464 = STK(5);
    u32 _o_465 = STK(6);
    u32 _o_466 = STK(7);
    u32 _o_467 = STK(8);
    u32 _o_468 = STK(9);
    u32 _o_469 = STK(10);
    u32 _o_470 = STK(11);
    u32 _o_471 = STK(12);
    u32 _o_472 = STK(13);
    u32 _o_473 = STK(14);
    u32 _lq_16 = STK(15);
    u32 _o_474 = STK(16);
    u32 _f_65 = STK(17);
    u32 _h_59 = STK(18);
    u32 _k_32 = STK(19);
    u32 _o_475 = STK(20);
    u32 _o_476 = STK(21);
    u32 _o_477 = STK(22);
    u32 _h_60 = STK(23);
    u32 _o_478 = STK(24);
    u32 _nb_13 = STK(25);
    Term _h_61 = STK(26);
    Term _x_23 = STK(27);
    Term _h_58 = r0;
    WL_OPEN
    u64 _nd_15 = heap_alloc(e, 5);
    e.mem[_nd_15 + 0] = _f_64;
    e.mem[_nd_15 + 1] = _o_460;
    e.mem[_nd_15 + 2] = _o_461;
    e.mem[_nd_15 + 3] = _o_462;
    e.mem[_nd_15 + 4] = _o_463;
    e.mem[_nd_15 + 5] = _o_464;
    e.mem[_nd_15 + 6] = _o_465;
    e.mem[_nd_15 + 7] = _o_466;
    e.mem[_nd_15 + 8] = _o_467;
    e.mem[_nd_15 + 9] = _o_468;
    e.mem[_nd_15 + 10] = _o_469;
    e.mem[_nd_15 + 11] = _o_470;
    e.mem[_nd_15 + 12] = _o_471;
    e.mem[_nd_15 + 13] = _o_472;
    e.mem[_nd_15 + 14] = _o_473;
    e.mem[_nd_15 + 15] = _lq_16;
    e.mem[_nd_15 + 16] = _o_474;
    e.mem[_nd_15 + 17] = _f_65;
    e.mem[_nd_15 + 18] = _h_59;
    e.mem[_nd_15 + 19] = _k_32;
    e.mem[_nd_15 + 20] = _o_475;
    e.mem[_nd_15 + 21] = _o_476;
    e.mem[_nd_15 + 22] = _o_477;
    e.mem[_nd_15 + 23] = _h_60;
    e.mem[_nd_15 + 24] = _o_478;
    e.mem[_nd_15 + 25] = _nb_13;
    e.mem[_nd_15 + 26] = _h_61;
    e.mem[_nd_15 + 27] = _x_23;
    e.mem[_nd_15 + 28] = _h_58;
    r0 = term_clo(FID_main_c54, _nd_15);
    WL_RETN(1);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_main_c54)
    Term _f_66 = r0;
    u32 _o_479 = r1;
    u32 _o_480 = r2;
    u32 _o_481 = r3;
    u32 _o_482 = r4;
    u32 _o_483 = r5;
    u32 _o_484 = r6;
    u32 _o_485 = r7;
    u32 _o_486 = r8;
    u32 _o_487 = r9;
    u32 _o_488 = r10;
    u32 _o_489 = r11;
    u32 _o_490 = r12;
    u32 _o_491 = r13;
    u32 _o_492 = r14;
    u32 _lq_17 = r15;
    u32 _o_493 = r16;
    u32 _f_67 = r17;
    u32 _h_62 = r18;
    u32 _k_33 = r19;
    u32 _o_494 = r20;
    u32 _o_495 = r21;
    u32 _o_496 = r22;
    u32 _h_63 = r23;
    u32 _o_497 = r24;
    u32 _nb_14 = r25;
    Term _h_64 = r26;
    Term _x_25 = r27;
    Term _h_65 = r28;
    Term _x_24 = r29;
    WL_OPEN
    Term _o_498[1];
    if (spin_put(e, _o_498, _x_25, _h_65) == 0) {
      return 0;
    }
    u64 _nd_16 = heap_alloc(e, 5);
    e.mem[_nd_16 + 0] = _f_66;
    e.mem[_nd_16 + 1] = _o_479;
    e.mem[_nd_16 + 2] = _o_480;
    e.mem[_nd_16 + 3] = _o_481;
    e.mem[_nd_16 + 4] = _o_482;
    e.mem[_nd_16 + 5] = _o_483;
    e.mem[_nd_16 + 6] = _o_484;
    e.mem[_nd_16 + 7] = _o_485;
    e.mem[_nd_16 + 8] = _o_486;
    e.mem[_nd_16 + 9] = _o_487;
    e.mem[_nd_16 + 10] = _o_488;
    e.mem[_nd_16 + 11] = _o_489;
    e.mem[_nd_16 + 12] = _o_490;
    e.mem[_nd_16 + 13] = _o_491;
    e.mem[_nd_16 + 14] = _o_492;
    e.mem[_nd_16 + 15] = _lq_17;
    e.mem[_nd_16 + 16] = _o_493;
    e.mem[_nd_16 + 17] = _f_67;
    e.mem[_nd_16 + 18] = _h_62;
    e.mem[_nd_16 + 19] = _k_33;
    e.mem[_nd_16 + 20] = _o_494;
    e.mem[_nd_16 + 21] = _o_495;
    e.mem[_nd_16 + 22] = _o_496;
    e.mem[_nd_16 + 23] = _h_63;
    e.mem[_nd_16 + 24] = _o_497;
    e.mem[_nd_16 + 25] = _nb_14;
    e.mem[_nd_16 + 26] = _h_64;
    if (!DEVICE && !seq && fid_nofk(FID_IO_bind)) {
      u64 _t_47 = task_node(e, FID_IO_bind, WL_CONT, WL_IDX, 0);
      e.mem[_t_47 + 0] = _o_498[0];
      e.mem[_t_47 + 1] = term_clo(FID_main_c55, _nd_16);
      e.mem[_t_47 + 2] = _x_24;
      return term_tsk(FID_IO_bind, _t_47);
    }
    r0 = _o_498[0];
    r1 = term_clo(FID_main_c55, _nd_16);
    r2 = _x_24;
    WL_JMP(FID_IO_bind);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_main_c55)
    Term _f_68 = r0;
    u32 _o_499 = r1;
    u32 _o_500 = r2;
    u32 _o_501 = r3;
    u32 _o_502 = r4;
    u32 _o_503 = r5;
    u32 _o_504 = r6;
    u32 _o_505 = r7;
    u32 _o_506 = r8;
    u32 _o_507 = r9;
    u32 _o_508 = r10;
    u32 _o_509 = r11;
    u32 _o_510 = r12;
    u32 _o_511 = r13;
    u32 _o_512 = r14;
    u32 _lq_18 = r15;
    u32 _o_513 = r16;
    u32 _f_69 = r17;
    u32 _h_66 = r18;
    u32 _k_34 = r19;
    u32 _o_514 = r20;
    u32 _o_515 = r21;
    u32 _o_516 = r22;
    u32 _h_67 = r23;
    u32 _o_517 = r24;
    u32 _nb_15 = r25;
    Term _h_68 = r26;
    Term _x_26 = r27;
    WL_OPEN
    u64 _nd_17 = heap_alloc(e, 5);
    e.mem[_nd_17 + 0] = _f_68;
    e.mem[_nd_17 + 1] = _o_499;
    e.mem[_nd_17 + 2] = _o_500;
    e.mem[_nd_17 + 3] = _o_501;
    e.mem[_nd_17 + 4] = _o_502;
    e.mem[_nd_17 + 5] = _o_503;
    e.mem[_nd_17 + 6] = _o_504;
    e.mem[_nd_17 + 7] = _o_505;
    e.mem[_nd_17 + 8] = _o_506;
    e.mem[_nd_17 + 9] = _o_507;
    e.mem[_nd_17 + 10] = _o_508;
    e.mem[_nd_17 + 11] = _o_509;
    e.mem[_nd_17 + 12] = _o_510;
    e.mem[_nd_17 + 13] = _o_511;
    e.mem[_nd_17 + 14] = _o_512;
    e.mem[_nd_17 + 15] = _lq_18;
    e.mem[_nd_17 + 16] = _o_513;
    e.mem[_nd_17 + 17] = _f_69;
    e.mem[_nd_17 + 18] = _h_66;
    e.mem[_nd_17 + 19] = _k_34;
    e.mem[_nd_17 + 20] = _o_514;
    e.mem[_nd_17 + 21] = _o_515;
    e.mem[_nd_17 + 22] = _o_516;
    e.mem[_nd_17 + 23] = _h_67;
    e.mem[_nd_17 + 24] = _o_517;
    e.mem[_nd_17 + 25] = _nb_15;
    e.mem[_nd_17 + 26] = _h_68;
    e.mem[_nd_17 + 27] = _x_26;
    r0 = term_clo(FID_main_c56, _nd_17);
    WL_RETN(1);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_main_c56)
    Term _f_70 = r0;
    u32 _o_518 = r1;
    u32 _o_519 = r2;
    u32 _o_520 = r3;
    u32 _o_521 = r4;
    u32 _o_522 = r5;
    u32 _o_523 = r6;
    u32 _o_524 = r7;
    u32 _o_525 = r8;
    u32 _o_526 = r9;
    u32 _o_527 = r10;
    u32 _o_528 = r11;
    u32 _o_529 = r12;
    u32 _o_530 = r13;
    u32 _o_531 = r14;
    u32 _lq_19 = r15;
    u32 _o_532 = r16;
    u32 _f_71 = r17;
    u32 _h_69 = r18;
    u32 _k_35 = r19;
    u32 _o_533 = r20;
    u32 _o_534 = r21;
    u32 _o_535 = r22;
    u32 _h_70 = r23;
    u32 _o_536 = r24;
    u32 _nb_16 = r25;
    Term _h_71 = r26;
    Term _x_28 = r27;
    Term _x_27 = r28;
    WL_OPEN
    u64 _nd_18 = heap_alloc(e, 0);
    e.mem[_nd_18 + 0] = term_ctr(CID_SCon, STAT_OFF + 160);
    u64 _nd_19 = heap_alloc(e, 5);
    e.mem[_nd_19 + 0] = _f_70;
    e.mem[_nd_19 + 1] = _o_518;
    e.mem[_nd_19 + 2] = _o_519;
    e.mem[_nd_19 + 3] = _o_520;
    e.mem[_nd_19 + 4] = _o_521;
    e.mem[_nd_19 + 5] = _o_522;
    e.mem[_nd_19 + 6] = _o_523;
    e.mem[_nd_19 + 7] = _o_524;
    e.mem[_nd_19 + 8] = _o_525;
    e.mem[_nd_19 + 9] = _o_526;
    e.mem[_nd_19 + 10] = _o_527;
    e.mem[_nd_19 + 11] = _o_528;
    e.mem[_nd_19 + 12] = _o_529;
    e.mem[_nd_19 + 13] = _o_530;
    e.mem[_nd_19 + 14] = _o_531;
    e.mem[_nd_19 + 15] = _lq_19;
    e.mem[_nd_19 + 16] = _o_532;
    e.mem[_nd_19 + 17] = _f_71;
    e.mem[_nd_19 + 18] = _h_69;
    e.mem[_nd_19 + 19] = _k_35;
    e.mem[_nd_19 + 20] = _o_533;
    e.mem[_nd_19 + 21] = _o_534;
    e.mem[_nd_19 + 22] = _o_535;
    e.mem[_nd_19 + 23] = _h_70;
    e.mem[_nd_19 + 24] = _o_536;
    e.mem[_nd_19 + 25] = _nb_16;
    e.mem[_nd_19 + 26] = _h_71;
    e.mem[_nd_19 + 27] = _x_28;
    if (!DEVICE && !seq && fid_nofk(FID_IO_bind)) {
      u64 _t_46 = task_node(e, FID_IO_bind, WL_CONT, WL_IDX, 0);
      e.mem[_t_46 + 0] = term_clo(FID_IO_get_env, _nd_18);
      e.mem[_t_46 + 1] = term_clo(FID_main_c57, _nd_19);
      e.mem[_t_46 + 2] = _x_27;
      return term_tsk(FID_IO_bind, _t_46);
    }
    r0 = term_clo(FID_IO_get_env, _nd_18);
    r1 = term_clo(FID_main_c57, _nd_19);
    r2 = _x_27;
    WL_JMP(FID_IO_bind);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_main_c57)
    Term _f_72 = r0;
    u32 _o_537 = r1;
    u32 _o_538 = r2;
    u32 _o_539 = r3;
    u32 _o_540 = r4;
    u32 _o_541 = r5;
    u32 _o_542 = r6;
    u32 _o_543 = r7;
    u32 _o_544 = r8;
    u32 _o_545 = r9;
    u32 _o_546 = r10;
    u32 _o_547 = r11;
    u32 _o_548 = r12;
    u32 _o_549 = r13;
    u32 _o_550 = r14;
    u32 _lq_20 = r15;
    u32 _o_551 = r16;
    u32 _f_73 = r17;
    u32 _h_72 = r18;
    u32 _k_36 = r19;
    u32 _o_552 = r20;
    u32 _o_553 = r21;
    u32 _o_554 = r22;
    u32 _h_73 = r23;
    u32 _o_555 = r24;
    u32 _nb_17 = r25;
    Term _h_74 = r26;
    Term _x_30 = r27;
    Term _x_29 = r28;
    WL_OPEN
    u32 _o_556 = 0;
    Term _o_557 = 0;
    Term _o_558 = 0;
    if (term_aux(_x_29) == CID_Fail) {
      _o_556 = 0;
      u64 _sp_4 = term_loc(_x_29);
      Term _f_74 = e.mem[_sp_4 + 0];
      heap_free(e, 0, _sp_4);
      u64 _sp_5 = term_loc(_f_74);
      Term _f_75 = e.mem[_sp_5 + 0];
      Term _f_76 = e.mem[_sp_5 + 1];
      heap_free(e, 1, _sp_5);
      _o_557 = _f_75;
      _o_558 = _f_76;
    } else {
      _o_556 = 1;
      u64 _sp_6 = term_loc(_x_29);
      Term _f_77 = e.mem[_sp_6 + 0];
      heap_free(e, 0, _sp_6);
      _o_557 = _f_77;
    }
    Term _o_559[1];
    if (spin_is_done(e, _o_559, _o_556, _o_557, _o_558) == 0) {
      return 0;
    }
    if (seq) {
      WL_ROOM(25);
      STK(0) = _o_537;
      STK(1) = _o_538;
      STK(2) = _o_539;
      STK(3) = _o_540;
      STK(4) = _o_541;
      STK(5) = _o_542;
      STK(6) = _o_543;
      STK(7) = _o_544;
      STK(8) = _o_545;
      STK(9) = _o_546;
      STK(10) = _o_547;
      STK(11) = _o_548;
      STK(12) = _o_549;
      STK(13) = _o_550;
      STK(14) = _lq_20;
      STK(15) = _o_551;
      STK(16) = _f_73;
      STK(17) = _h_72;
      STK(18) = _k_36;
      STK(19) = _o_552;
      STK(20) = _o_553;
      STK(21) = _o_554;
      STK(22) = _h_73;
      STK(23) = _o_555;
      STK(24) = FID_main_k59;
      WL_PUSHN(25);
    } else {
      u64 _t_40 = task_node(e, FID_main_k59, WL_CONT, WL_IDX, 1);
      e.mem[_t_40 + 0] = _o_537;
      e.mem[_t_40 + 1] = _o_538;
      e.mem[_t_40 + 2] = _o_539;
      e.mem[_t_40 + 3] = _o_540;
      e.mem[_t_40 + 4] = _o_541;
      e.mem[_t_40 + 5] = _o_542;
      e.mem[_t_40 + 6] = _o_543;
      e.mem[_t_40 + 7] = _o_544;
      e.mem[_t_40 + 8] = _o_545;
      e.mem[_t_40 + 9] = _o_546;
      e.mem[_t_40 + 10] = _o_547;
      e.mem[_t_40 + 11] = _o_548;
      e.mem[_t_40 + 12] = _o_549;
      e.mem[_t_40 + 13] = _o_550;
      e.mem[_t_40 + 14] = _lq_20;
      e.mem[_t_40 + 15] = _o_551;
      e.mem[_t_40 + 16] = _f_73;
      e.mem[_t_40 + 17] = _h_72;
      e.mem[_t_40 + 18] = _k_36;
      e.mem[_t_40 + 19] = _o_552;
      e.mem[_t_40 + 20] = _o_553;
      e.mem[_t_40 + 21] = _o_554;
      e.mem[_t_40 + 22] = _h_73;
      e.mem[_t_40 + 23] = _o_555;
      WL_CONT = term_tsk(FID_main_k59, _t_40);
      WL_IDX = 24;
    }
    if (!DEVICE && !seq && fid_nofk(FID_batch_loop)) {
      u64 _t_41 = task_node(e, FID_batch_loop, WL_CONT, WL_IDX, 0);
      e.mem[_t_41 + 0] = ((u64)(_nb_17));
      e.mem[_t_41 + 1] = _h_74;
      e.mem[_t_41 + 2] = 0ull;
      e.mem[_t_41 + 3] = _o_537;
      e.mem[_t_41 + 4] = _o_538;
      e.mem[_t_41 + 5] = _o_539;
      e.mem[_t_41 + 6] = _o_540;
      e.mem[_t_41 + 7] = _o_541;
      e.mem[_t_41 + 8] = _o_542;
      e.mem[_t_41 + 9] = _o_543;
      e.mem[_t_41 + 10] = _o_544;
      e.mem[_t_41 + 11] = _o_545;
      e.mem[_t_41 + 12] = _o_546;
      e.mem[_t_41 + 13] = _o_547;
      e.mem[_t_41 + 14] = _o_548;
      e.mem[_t_41 + 15] = _o_549;
      e.mem[_t_41 + 16] = _o_550;
      e.mem[_t_41 + 17] = _lq_20;
      e.mem[_t_41 + 18] = _o_551;
      e.mem[_t_41 + 19] = _f_73;
      e.mem[_t_41 + 20] = _h_72;
      e.mem[_t_41 + 21] = _k_36;
      e.mem[_t_41 + 22] = _o_552;
      e.mem[_t_41 + 23] = _o_553;
      e.mem[_t_41 + 24] = _o_554;
      e.mem[_t_41 + 25] = _h_73;
      e.mem[_t_41 + 26] = _o_555;
      e.mem[_t_41 + 27] = (u32)_o_559[0];
      e.mem[_t_41 + 28] = _x_30;
      e.mem[_t_41 + 29] = _f_72;
      e.mem[_t_41 + 30] = term_pak(CID_Nil, 0);
      return term_tsk(FID_batch_loop, _t_41);
    }
    r0 = ((u64)(_nb_17));
    r1 = _h_74;
    r2 = 0ull;
    r3 = _o_537;
    r4 = _o_538;
    r5 = _o_539;
    r6 = _o_540;
    r7 = _o_541;
    r8 = _o_542;
    r9 = _o_543;
    r10 = _o_544;
    r11 = _o_545;
    r12 = _o_546;
    r13 = _o_547;
    r14 = _o_548;
    r15 = _o_549;
    r16 = _o_550;
    r17 = _lq_20;
    r18 = _o_551;
    r19 = _f_73;
    r20 = _h_72;
    r21 = _k_36;
    r22 = _o_552;
    r23 = _o_553;
    r24 = _o_554;
    r25 = _h_73;
    r26 = _o_555;
    r27 = (u32)_o_559[0];
    r28 = _x_30;
    r29 = _f_72;
    r30 = term_pak(CID_Nil, 0);
    WL_JMP(FID_batch_loop);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_main_k59)
    WL_POPN(24);
    u32 _o_560 = STK(0);
    u32 _o_561 = STK(1);
    u32 _o_562 = STK(2);
    u32 _o_563 = STK(3);
    u32 _o_564 = STK(4);
    u32 _o_565 = STK(5);
    u32 _o_566 = STK(6);
    u32 _o_567 = STK(7);
    u32 _o_568 = STK(8);
    u32 _o_569 = STK(9);
    u32 _o_570 = STK(10);
    u32 _o_571 = STK(11);
    u32 _o_572 = STK(12);
    u32 _o_573 = STK(13);
    u32 _lq_21 = STK(14);
    u32 _o_574 = STK(15);
    u32 _f_78 = STK(16);
    u32 _h_76 = STK(17);
    u32 _k_37 = STK(18);
    u32 _o_575 = STK(19);
    u32 _o_576 = STK(20);
    u32 _o_577 = STK(21);
    u32 _h_77 = STK(22);
    u32 _o_578 = STK(23);
    Term _h_75 = r0;
    WL_OPEN
    u64 _nd_20 = heap_alloc(e, 5);
    e.mem[_nd_20 + 0] = _o_560;
    e.mem[_nd_20 + 1] = _o_561;
    e.mem[_nd_20 + 2] = _o_562;
    e.mem[_nd_20 + 3] = _o_563;
    e.mem[_nd_20 + 4] = _o_564;
    e.mem[_nd_20 + 5] = _o_565;
    e.mem[_nd_20 + 6] = _o_566;
    e.mem[_nd_20 + 7] = _o_567;
    e.mem[_nd_20 + 8] = _o_568;
    e.mem[_nd_20 + 9] = _o_569;
    e.mem[_nd_20 + 10] = _o_570;
    e.mem[_nd_20 + 11] = _o_571;
    e.mem[_nd_20 + 12] = _o_572;
    e.mem[_nd_20 + 13] = _o_573;
    e.mem[_nd_20 + 14] = _lq_21;
    e.mem[_nd_20 + 15] = _o_574;
    e.mem[_nd_20 + 16] = _f_78;
    e.mem[_nd_20 + 17] = _h_76;
    e.mem[_nd_20 + 18] = _k_37;
    e.mem[_nd_20 + 19] = _o_575;
    e.mem[_nd_20 + 20] = _o_576;
    e.mem[_nd_20 + 21] = _o_577;
    e.mem[_nd_20 + 22] = _h_77;
    e.mem[_nd_20 + 23] = _o_578;
    e.mem[_nd_20 + 24] = _h_75;
    r0 = term_clo(FID_main_c60, _nd_20);
    WL_RETN(1);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_main_c60)
    u32 _o_579 = r0;
    u32 _o_580 = r1;
    u32 _o_581 = r2;
    u32 _o_582 = r3;
    u32 _o_583 = r4;
    u32 _o_584 = r5;
    u32 _o_585 = r6;
    u32 _o_586 = r7;
    u32 _o_587 = r8;
    u32 _o_588 = r9;
    u32 _o_589 = r10;
    u32 _o_590 = r11;
    u32 _o_591 = r12;
    u32 _o_592 = r13;
    u32 _lq_22 = r14;
    u32 _o_593 = r15;
    u32 _f_79 = r16;
    u32 _h_78 = r17;
    u32 _k_38 = r18;
    u32 _o_594 = r19;
    u32 _o_595 = r20;
    u32 _o_596 = r21;
    u32 _h_79 = r22;
    u32 _o_597 = r23;
    Term _h_80 = r24;
    Term _x_31 = r25;
    WL_OPEN
    u64 _nd_21 = heap_alloc(e, 5);
    e.mem[_nd_21 + 0] = _o_579;
    e.mem[_nd_21 + 1] = _o_580;
    e.mem[_nd_21 + 2] = _o_581;
    e.mem[_nd_21 + 3] = _o_582;
    e.mem[_nd_21 + 4] = _o_583;
    e.mem[_nd_21 + 5] = _o_584;
    e.mem[_nd_21 + 6] = _o_585;
    e.mem[_nd_21 + 7] = _o_586;
    e.mem[_nd_21 + 8] = _o_587;
    e.mem[_nd_21 + 9] = _o_588;
    e.mem[_nd_21 + 10] = _o_589;
    e.mem[_nd_21 + 11] = _o_590;
    e.mem[_nd_21 + 12] = _o_591;
    e.mem[_nd_21 + 13] = _o_592;
    e.mem[_nd_21 + 14] = _lq_22;
    e.mem[_nd_21 + 15] = _o_593;
    e.mem[_nd_21 + 16] = _f_79;
    e.mem[_nd_21 + 17] = _h_78;
    e.mem[_nd_21 + 18] = _k_38;
    e.mem[_nd_21 + 19] = _o_594;
    e.mem[_nd_21 + 20] = _o_595;
    e.mem[_nd_21 + 21] = _o_596;
    e.mem[_nd_21 + 22] = _h_79;
    e.mem[_nd_21 + 23] = _o_597;
    if (!DEVICE && !seq && fid_nofk(FID_IO_bind)) {
      u64 _t_45 = task_node(e, FID_IO_bind, WL_CONT, WL_IDX, 0);
      e.mem[_t_45 + 0] = _h_80;
      e.mem[_t_45 + 1] = term_clo(FID_main_c61, _nd_21);
      e.mem[_t_45 + 2] = _x_31;
      return term_tsk(FID_IO_bind, _t_45);
    }
    r0 = _h_80;
    r1 = term_clo(FID_main_c61, _nd_21);
    r2 = _x_31;
    WL_JMP(FID_IO_bind);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_main_c61)
    u32 _o_598 = r0;
    u32 _o_599 = r1;
    u32 _o_600 = r2;
    u32 _o_601 = r3;
    u32 _o_602 = r4;
    u32 _o_603 = r5;
    u32 _o_604 = r6;
    u32 _o_605 = r7;
    u32 _o_606 = r8;
    u32 _o_607 = r9;
    u32 _o_608 = r10;
    u32 _o_609 = r11;
    u32 _o_610 = r12;
    u32 _o_611 = r13;
    u32 _lq_23 = r14;
    u32 _o_612 = r15;
    u32 _f_80 = r16;
    u32 _h_81 = r17;
    u32 _k_39 = r18;
    u32 _o_613 = r19;
    u32 _o_614 = r20;
    u32 _o_615 = r21;
    u32 _h_82 = r22;
    u32 _o_616 = r23;
    Term _x_32 = r24;
    WL_OPEN
    u64 _sp_7 = term_loc(_x_32);
    Term _f_81 = e.mem[_sp_7 + 0];
    Term _f_82 = e.mem[_sp_7 + 1];
    Term _f_83 = e.mem[_sp_7 + 2];
    heap_free(e, 2, _sp_7);
    Term _o_617[1];
    if (spin_run_maxs(e, _o_617, _o_598, _o_599, _o_600, _o_601, _o_602, _o_603, _o_604, _o_605, _o_606, _o_607, _o_608, _o_609, _o_610, _o_611, _lq_23, _o_612, _f_80, _h_81, _k_39, _o_613, _o_614, _o_615, _h_82, _o_616) == 0) {
      return 0;
    }
    Term _o_618[1];
    if (spin_run_n(e, _o_618, _o_598, _o_599, _o_600, _o_601, _o_602, _o_603, _o_604, _o_605, _o_606, _o_607, _o_608, _o_609, _o_610, _o_611, _lq_23, _o_612, _f_80, _h_81, _k_39, _o_613, _o_614, _o_615, _h_82, _o_616) == 0) {
      return 0;
    }
    Term _o_619[1];
    if (spin_run_maxs(e, _o_619, _o_598, _o_599, _o_600, _o_601, _o_602, _o_603, _o_604, _o_605, _o_606, _o_607, _o_608, _o_609, _o_610, _o_611, _lq_23, _o_612, _f_80, _h_81, _k_39, _o_613, _o_614, _o_615, _h_82, _o_616) == 0) {
      return 0;
    }
    u32 _s_0 = U32_BIN((u32)_o_617[0], !=, 0ull);
    if (_s_0 == 1) {
      Term _o_620[1];
      if (spin_rows_rev(e, _o_620, _f_83, term_pak(CID_Nil, 0)) == 0) {
        return 0;
      }
      Term _o_621[1];
      if (spin_pf_sel_select(e, _o_621, (u32)_o_618[0], (u32)_o_619[0], _o_620[0]) == 0) {
        return 0;
      }
      if (seq) {
        WL_ROOM(1);
        STK(0) = FID_main_k63;
        WL_PUSHN(1);
      } else {
        u64 _t_42 = task_node(e, FID_main_k63, WL_CONT, WL_IDX, 1);
        WL_CONT = term_tsk(FID_main_k63, _t_42);
        WL_IDX = 0;
      }
      if (!DEVICE && !seq && fid_nofk(FID_write_rows)) {
        u64 _t_43 = task_node(e, FID_write_rows, WL_CONT, WL_IDX, 0);
        e.mem[_t_43 + 0] = _o_621[0];
        e.mem[_t_43 + 1] = _f_81;
        e.mem[_t_43 + 2] = _f_82;
        return term_tsk(FID_write_rows, _t_43);
      }
      r0 = _o_621[0];
      r1 = _f_81;
      r2 = _f_82;
      WL_JMP(FID_write_rows);
    } else {
      term_sink(e, _f_83);
      Term _o_623[1];
      if (spin_close_wf(e, _o_623, _f_81, _f_82) == 0) {
        return 0;
      }
      r0 = _o_623[0];
      WL_RETN(1);
    }
  }}
#endif

#if !DEVICE
  WL_CASE(FID_main_k63)
    Term _h_83 = r0;
    WL_OPEN
    u64 _nd_22 = heap_alloc(e, 0);
    e.mem[_nd_22 + 0] = _h_83;
    r0 = term_clo(FID_main_c64, _nd_22);
    WL_RETN(1);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_main_c64)
    Term _h_84 = r0;
    Term _x_33 = r1;
    WL_OPEN
    if (!DEVICE && !seq && fid_nofk(FID_IO_bind)) {
      u64 _t_44 = task_node(e, FID_IO_bind, WL_CONT, WL_IDX, 0);
      e.mem[_t_44 + 0] = _h_84;
      e.mem[_t_44 + 1] = term_clo(FID_main_c65, 0);
      e.mem[_t_44 + 2] = _x_33;
      return term_tsk(FID_IO_bind, _t_44);
    }
    r0 = _h_84;
    r1 = term_clo(FID_main_c65, 0);
    r2 = _x_33;
    WL_JMP(FID_IO_bind);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_main_c65)
    Term _x_34 = r0;
    WL_OPEN
    u64 _sp_8 = term_loc(_x_34);
    Term _f_84 = e.mem[_sp_8 + 0];
    Term _f_85 = e.mem[_sp_8 + 1];
    heap_free(e, 1, _sp_8);
    Term _o_622[1];
    if (spin_close_wf(e, _o_622, _f_84, _f_85) == 0) {
      return 0;
    }
    r0 = _o_622[0];
    WL_RETN(1);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_IO_args)
    Term _k_0 = r0;
    WL_OPEN
    u64 _nd_0 = heap_alloc(e, 0);
    e.mem[_nd_0 + 0] = _k_0;
    r0 = term_ctr(CID_IO_args, _nd_0);
    WL_RETN(1);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_IO_print_err)
    Term _text_0 = r0;
    Term _k_0 = r1;
    WL_OPEN
    u64 _nd_0 = heap_alloc(e, 1);
    e.mem[_nd_0 + 0] = _text_0;
    e.mem[_nd_0 + 1] = _k_0;
    r0 = term_ctr(CID_IO_print_err, _nd_0);
    WL_RETN(1);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_IO_now)
    Term _k_0 = r0;
    WL_OPEN
    u64 _nd_0 = heap_alloc(e, 0);
    e.mem[_nd_0 + 0] = _k_0;
    r0 = term_ctr(CID_IO_now, _nd_0);
    WL_RETN(1);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_IO_get_env)
    Term _name_0 = r0;
    Term _k_0 = r1;
    WL_OPEN
    u64 _nd_0 = heap_alloc(e, 1);
    e.mem[_nd_0 + 0] = _name_0;
    e.mem[_nd_0 + 1] = _k_0;
    r0 = term_ctr(CID_IO_get_env, _nd_0);
    WL_RETN(1);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_File_open)
    Term _path_0 = r0;
    Term _mode_0 = r1;
    Term _k_0 = r2;
    WL_OPEN
    u64 _nd_0 = heap_alloc(e, 2);
    e.mem[_nd_0 + 0] = _path_0;
    e.mem[_nd_0 + 1] = _mode_0;
    e.mem[_nd_0 + 2] = _k_0;
    r0 = term_ctr(CID_File_open, _nd_0);
    WL_RETN(1);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_File_close)
    Term _file_0 = r0;
    Term _k_0 = r1;
    WL_OPEN
    u64 _nd_0 = heap_alloc(e, 1);
    e.mem[_nd_0 + 0] = _file_0;
    e.mem[_nd_0 + 1] = _k_0;
    r0 = term_ctr(CID_File_close, _nd_0);
    WL_RETN(1);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_File_read_bytes)
    Term _file_0 = r0;
    Term _max_0 = r1;
    Term _k_0 = r2;
    WL_OPEN
    u64 _nd_0 = heap_alloc(e, 2);
    e.mem[_nd_0 + 0] = _file_0;
    e.mem[_nd_0 + 1] = _max_0;
    e.mem[_nd_0 + 2] = _k_0;
    r0 = term_ctr(CID_File_read_bytes, _nd_0);
    WL_RETN(1);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_File_write_bytes)
    Term _file_0 = r0;
    Term _data_0 = r1;
    Term _k_0 = r2;
    WL_OPEN
    u64 _nd_0 = heap_alloc(e, 2);
    e.mem[_nd_0 + 0] = _file_0;
    e.mem[_nd_0 + 1] = _data_0;
    e.mem[_nd_0 + 2] = _k_0;
    r0 = term_ctr(CID_File_write_bytes, _nd_0);
    WL_RETN(1);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_spin_put_c0)
    Term _f_1 = r0;
    Term _bs_1 = r1;
    Term _x_0 = r2;
    WL_OPEN
    u64 _nd_1 = heap_alloc(e, 1);
    e.mem[_nd_1 + 0] = _f_1;
    e.mem[_nd_1 + 1] = _bs_1;
    if (!DEVICE && !seq && fid_nofk(FID_IO_bind)) {
      u64 _t_0 = task_node(e, FID_IO_bind, WL_CONT, WL_IDX, 0);
      e.mem[_t_0 + 0] = term_clo(FID_File_write_bytes, _nd_1);
      e.mem[_t_0 + 1] = term_clo(FID_spin_put_c1, 0);
      e.mem[_t_0 + 2] = _x_0;
      return term_tsk(FID_IO_bind, _t_0);
    }
    r0 = term_clo(FID_File_write_bytes, _nd_1);
    r1 = term_clo(FID_spin_put_c1, 0);
    r2 = _x_0;
    WL_JMP(FID_IO_bind);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_spin_put_c1)
    Term _x_1 = r0;
    WL_OPEN
    u64 _sp_0 = term_loc(_x_1);
    Term _f_2 = e.mem[_sp_0 + 0];
    Term _f_3 = e.mem[_sp_0 + 1];
    heap_free(e, 1, _sp_0);
    u32 _o_0 = 0;
    u32 _o_1 = 0;
    Term _o_2 = 0;
    if (term_aux(_f_3) == CID_Fail) {
      _o_0 = 0;
      u64 _sp_1 = term_loc(_f_3);
      Term _f_4 = e.mem[_sp_1 + 0];
      heap_free(e, 0, _sp_1);
      u64 _sp_2 = term_loc(_f_4);
      Term _f_5 = e.mem[_sp_2 + 0];
      Term _f_6 = e.mem[_sp_2 + 1];
      heap_free(e, 1, _sp_2);
      _o_1 = _f_5;
      _o_2 = _f_6;
    } else {
      _o_0 = 1;
      u64 _sp_3 = term_loc(_f_3);
      Term _f_7 = e.mem[_sp_3 + 0];
      heap_free(e, 0, _sp_3);
    }
    Term _o_3[1];
    if (spin_wrote(e, _o_3, _f_2, _o_0, _o_1, _o_2) == 0) {
      return 0;
    }
    r0 = _o_3[0];
    WL_RETN(1);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_spin_log_if_c0)
    Term _x_0 = r0;
    WL_OPEN
    if (!DEVICE && !seq && fid_nofk(FID_IO_pure)) {
      u64 _t_0 = task_node(e, FID_IO_pure, WL_CONT, WL_IDX, 0);
      e.mem[_t_0 + 0] = term_pak(CID_Unit, 0);
      e.mem[_t_0 + 1] = _x_0;
      return term_tsk(FID_IO_pure, _t_0);
    }
    r0 = term_pak(CID_Unit, 0);
    r1 = _x_0;
    WL_JMP(FID_IO_pure);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_spin_wrote_c0)
    Term _x_0 = r0;
    WL_OPEN
    Term _o_0[1];
    if (spin_IO_die(e, _o_0, 1ull, term_ctr(CID_SCon, STAT_OFF + 90), _x_0) == 0) {
      return 0;
    }
    r0 = _o_0[0];
    WL_RETN(1);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_spin_wrote_c1)
    Term _r_4 = r0;
    Term _x_1 = r1;
    WL_OPEN
    if (!DEVICE && !seq && fid_nofk(FID_IO_pure)) {
      u64 _t_0 = task_node(e, FID_IO_pure, WL_CONT, WL_IDX, 0);
      e.mem[_t_0 + 0] = _r_4;
      e.mem[_t_0 + 1] = _x_1;
      return term_tsk(FID_IO_pure, _t_0);
    }
    r0 = _r_4;
    r1 = _x_1;
    WL_JMP(FID_IO_pure);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_spin_IO_try_c0)
    Term _act_1 = r0;
    Term _x_0 = r1;
    WL_OPEN
    if (!DEVICE && !seq && fid_nofk(FID_IO_bind)) {
      u64 _t_0 = task_node(e, FID_IO_bind, WL_CONT, WL_IDX, 0);
      e.mem[_t_0 + 0] = _act_1;
      e.mem[_t_0 + 1] = term_clo(FID_spin_IO_try_c1, 0);
      e.mem[_t_0 + 2] = _x_0;
      return term_tsk(FID_IO_bind, _t_0);
    }
    r0 = _act_1;
    r1 = term_clo(FID_spin_IO_try_c1, 0);
    r2 = _x_0;
    WL_JMP(FID_IO_bind);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_spin_IO_try_c1)
    Term _x_1 = r0;
    WL_OPEN
    u32 _o_0 = 0;
    Term _o_1 = 0;
    Term _o_2 = 0;
    if (term_aux(_x_1) == CID_Fail) {
      _o_0 = 0;
      u64 _sp_0 = term_loc(_x_1);
      Term _f_0 = e.mem[_sp_0 + 0];
      heap_free(e, 0, _sp_0);
      u64 _sp_1 = term_loc(_f_0);
      Term _f_1 = e.mem[_sp_1 + 0];
      Term _f_2 = e.mem[_sp_1 + 1];
      heap_free(e, 1, _sp_1);
      _o_1 = _f_1;
      _o_2 = _f_2;
    } else {
      _o_0 = 1;
      u64 _sp_2 = term_loc(_x_1);
      Term _f_3 = e.mem[_sp_2 + 0];
      heap_free(e, 0, _sp_2);
      _o_1 = _f_3;
    }
    Term _o_3[1];
    if (spin_IO_pass(e, _o_3, _o_0, _o_1, _o_2) == 0) {
      return 0;
    }
    r0 = _o_3[0];
    WL_RETN(1);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_spin_IO_pass_c0)
    Term _r_3 = r0;
    Term _x_0 = r1;
    WL_OPEN
    if (!DEVICE && !seq && fid_nofk(FID_IO_pure)) {
      u64 _t_0 = task_node(e, FID_IO_pure, WL_CONT, WL_IDX, 0);
      e.mem[_t_0 + 0] = _r_3;
      e.mem[_t_0 + 1] = _x_0;
      return term_tsk(FID_IO_pure, _t_0);
    }
    r0 = _r_3;
    r1 = _x_0;
    WL_JMP(FID_IO_pure);
  }}
#endif

#if !DEVICE
  WL_CASE(FID_spin_IO_pass_c1)
    u32 _r_4 = r0;
    Term _r_5 = r1;
    Term _x_1 = r2;
    WL_OPEN
    Term _o_0[1];
    if (spin_IO_die(e, _o_0, _r_4, _r_5, _x_1) == 0) {
      return 0;
    }
    r0 = _o_0[0];
    WL_RETN(1);
  }}
#endif

  WL_CASE(FID_ENTER)
    Term t = r0;
    WL_OPEN
    u32 f   = term_aux(t);
    u64 a   = term_loc(t);
    u32 war = fid_arity(f);
    WL_FRAME(t)
    seq |= fid_nofk(f) << 1;
    u32 rw = fid_resw(f);
    if (rw) {
      WL_LOAD(a + war - rw, rw)
      WL_ARGS(a, war - rw)
    } else {
      WL_LOAD(a, war)
    }
    heap_free(e, cls_fit(war + 2), a);
    WL_DYN(f);
  }}

  WL_CASE(FID_IO_emit)
    Term x = r0;
    WL_OPEN
    u64 l = heap_alloc(e, 0);
    e.mem[l] = x;
    r0 = term_ctr(CID_Emit, l);
    WL_RETN(1);
  }}

  WL_CASE(FID_Clo_apply)
    Term fun = r0;
    Term arg = r1;
    WL_OPEN
    u32 f    = term_aux(fun);
    u32 war  = fid_arity(f) - 1;
    u64 a    = term_loc(fun);
    WL_LOAD(a, war)
    spare_free(e, cls_fit(war), a);
    WL_LAST(arg)
    WL_DYN(f);
  }}

  WL_CASE(FID_EXIT)
    u32  n = rn;
    Term rv[WL_RESW];
    WL_SAVE(rv)
    WL_OPEN
    if (err_seen(e.mem)) {
      return 0;
    }
    WL_POPN(2);
    Term cont = STK(0);
    u32  idx  = (u32)STK(1);
    u32  wf   = term_aux(cont);
    if (cont != TERM_HOLE && fid_resw(wf)) {
      u64 wa = term_loc(cont);
      u32 wn = fid_arity(wf);
      WL_FRAME(cont)
      seq = (seq & 1) | fid_nofk(wf) << 1;
      WL_ARGS(wa, wn - n)
      heap_free(e, cls_fit(wn + 2), wa);
      WL_TAKE(rv)
      WL_DYN(wf);
    }
    return task_deliver(e.mem, cont, idx, rv, n);
  }}

#if DEVICE
  default: {
    err_post(e.mem, ERR_FIDS);
    return 0;
  }
  }
  }
}
#endif

// Monk
// ====

// One turn on a ring: its head task below put0 runs (a growing lane skips a
// fork-free one, unless on the host a forking frame follows it).
INLINE u32 monk_step(Env e, DEV Term* stk, u32 rg, u32 put0, u32 base, u32 stride,
  TG u32* cur) {
  DEV u64* H   = e.mem;
  bool     seq = stride == 0;
  DEV u32* get = ring_get(H, rg);
  if (*get == put0) {
    return 0;
  }
  DEV u32* lo = (DEV u32*)ring_slot(H, rg, *get);
  u32      hi = a32_load_acq(lo + 1);
  Term     t  = (((u64)hi << 32) | a32_load(lo)) & ~RFC_BIT;
  if ((hi >> 31) != ring_lap(*get) || (!seq && fid_nofk(term_aux(t)))) {
    return 0;
  }
  a32_store_rel(get, *get + 1);
  for (;;) {
    Term r = work_loop(e, stk, t, seq);
    if (r == 0 || err_seen(H)) {
      return 2;
    }
    if ((u32)H[task_tail(r) + 1] == 0) {
      bool nofk = fid_nofk(term_aux(r));
      Term k    = H[task_tail(r)];
      if (stride != 0 && nofk && (DEVICE || k == TERM_HOLE
        || !fid_resw(term_aux(k)) || fid_nofk(term_aux(k)))) {
        ring_push(H, ring_pick(base, stride, cur), r);
        return 2;
      }
      t      = r;
      seq    = false;
      stride = nofk ? stride : 0;
      continue;
    }
    task_deal(H, r, base, stride, cur);
    return 1;
  }
}

// Dev
// ===

// One kernel: pass 0 grows the frontier until its group is full or nothing
// grew, pass 1 runs the c-th deal on lane c, pass 3 is pass 1 on the lane's
// own ring after a small grow, and pass 2 slides each bank's [top, wr) onto
// rd in one group. TG_HOLD words of threadgroup memory keep one group per
// Apple core.

#if DEVICE

INLINE void dev_cut(Env e) {
  if (err_seen(e.mem)) {
    return;
  }
  for (u32 c = 0; c < NCLS_ALL; c += 1) {
    u64 gen = (u64)KEEP(c) << c;
    while (ALC_LEN(e, c) >= gen) {
      u64 head = ALC_AT(e, c);
      u64 tail = head;
      for (u32 i = 1; i < KEEP(c); i += 1) {
        tail = e.mem[tail];
      }
      ALC_AT(e, c)    = e.mem[tail];
      ALC_LEN(e, c)  -= gen;
      e.mem[tail]     = 0;
      bank_push(e.mem, c, head);
    }
  }
}

INLINE void bank_pack(DEV u64* H, u32 lane) {
  for (u32 c = 0; c < NCLS_ALL; c += 1) {
    DEV Bank* b  = bank_at(H, c);
    u32       rd = b->rd;
    u32       n  = b->wr - b->top;
    for (u32 i = 0; i < n; i += CUBE_T) {
      Term v = i + lane < n ? H[b->off + b->top + i + lane] : 0;
      BAR();
      if (i + lane < n) {
        H[b->off + rd + i + lane] = v;
      }
    }
    BAR();
    if (lane == 0) {
      b->rd = b->wr = b->top = rd + n;
    }
  }
}

#ifdef __METAL_VERSION__
kernel void bend_dev(DEV u64* H [[buffer(0)]], constant u32& pass [[buffer(1)]],
  TG u32* vote [[threadgroup(0)]],
  u32 grids [[threadgroups_per_grid]],
  u32 row [[threadgroup_position_in_grid]],
  u32 lane [[thread_position_in_threadgroup]]) {
#else
extern "C" __global__ void bend_dev(DEV u64* H, u32 pass, u32 at) {
  __shared__ u32 vote[3];
  u32 grids = gridDim.x;
  u32 row   = blockIdx.x;
  u32 lane  = threadIdx.x;
  if (!turn_groups(dev_front, at)) {
    return;
  }
#endif
  if (pass == 2) {
    bank_pack(H, lane);
    if (lane == 0) {
      turn_set(H, root_done(H) || err_seen(H) ? 0
        : turn_take(H));
    }
    return;
  }
  u32 stride = grids == 1 ? CUBE_G : 1;
  u32 me     = row * CUBE_T + stride * lane;
  u32 rg     = pass == 1 ? ring_flip(me) : me;
  u32 stop   = 0;
  Env e      = { H, H + ALC_OFF + me, &stop };
  DEV Term* stk = (DEV Term*)(H + STAK_OFF + me);
  if (lane == 0) {
    for (u32 i = 0; i < 3; i += 1) {
      a32_store(vote + i, 0);
    }
  }
  BAR();
  u32 put0      = a32_load(pass == 3 ? ring_held(H, rg) : ring_put(H, rg));
  u32 seen_has  = 0;
  u32 seen_grew = 0;
  for (;;) {
    if (pass) {
      if (*ring_get(H, rg) == put0 || err_seen(H)) {
        break;
      }
    } else {
      put0 = a32_load(ring_put(H, rg));
      u32 has = put0 != a32_load(ring_get(H, rg));
      if (lane == 0 && (err_seen(H) || root_done(H))) {
        has = CUBE_T;
      }
      a32_add(vote + 2, has);
      BAR();
      has = a32_load(vote + 2);
      if (has - seen_has >= CUBE_T) {
        break;
      }
      seen_has = has;
    }
    u32 ran = monk_step(e, stk, rg, put0, row * CUBE_T, pass ? 0 : stride,
      vote);
    if (!pass) {
      if (ran == 1) {
        a32_add(vote + 1, 1);
      }
      BARD();
      u32 grew = a32_load(vote + 1);
      if (grew == seen_grew) {
        break;
      }
      seen_grew = grew;
    }
  }
  if (pass == 0) {
    a32_store(ring_held(H, rg), a32_load(ring_put(H, rg)));
  }
  dev_cut(e);
}

#endif

// Window
// ======

// Linux's window fill (the Mac's is window_msl): an Image is a quadtree over
// 2^k x 2^k (Qua splits tl, tr, bl, br; Pix is 0xRRGGBB).
#if __linux__ || BEND_RTC

INLINE u32 window_pix(DEV u64* H, Term t, u32 k, u32 x, u32 y) {
  for (u32 i = k; term_tag(t) == TAG_CTR;) {
    u32 j = 0;
    if (i > 0) {
      i -= 1;
      j = ((y >> i) & 1) * 2 + ((x >> i) & 1);
    }
    t = H[term_peek(H, t) + j];
  }
  return (u32)term_loc(t) & 0xFFFFFF;
}

#ifdef BEND_RTC
extern "C" __global__ void window_dev(DEV u64* H, Term root, u32 w, u32 h,
  u32 k, u32* out) {
  u32 x = blockIdx.x * blockDim.x + threadIdx.x;
  u32 y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x < w && y < h) {
    out[y * w + x] = window_pix(H, root, k, x, y);
  }
}
#endif

#endif

#if !DEVICE

// Row
// ===

static u64 io_tick(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec * 1000000000ull + ts.tv_nsec;
}

// A row runs what precedes its forks on one thread; with fewer rows than
// threads, a grow past 1 ms deals its forks over the rows for idle threads.
static u32 row_grow(Env e, DEV Term* stk, u32 base, u32 stride, u32 want,
  u32 rows) {
  u64* H = e.mem;
  u32 cur = 0;
  u64 end = rows < pool_size ? io_tick() + 1000000 : ~0ull;
  for (;;) {
    u32 put0[CUBE_T];
    u32 has = 0;
    for (u32 i = 0; i < CUBE_T; i += 1) {
      put0[i] = *ring_put(H, base + i * stride);
      has += put0[i] != *ring_get(H, base + i * stride);
    }
    if (root_done(H) || has >= want) {
      return cur;
    }
    bool slow = io_tick() > end;
    u32 grew = 0;
    u32 ran  = 0;
    for (u32 i = 0; i < CUBE_T && ran != 2; i += 1) {
      ran   = monk_step(e, stk, base + i * stride, put0[i], slow ? 0 : base,
        slow ? CUBE_G : stride, slow ? a32_at(H, H_CURSOR) : &cur);
      grew += ran == 1;
    }
    if (grew == 0 || slow) {
      return cur;
    }
  }
}

// Pool
// ====

static void* pool_try(void* at, u64 bytes) {
  return mmap(at, bytes, PROT_READ | PROT_WRITE,
    MAP_PRIVATE | MAP_ANON | MAP_NORESERVE, -1, 0);
}

static void* pool_mmap(u64 bytes) {
  void* p = pool_try(NULL, bytes);
  if (p == MAP_FAILED) {
    err_fail("reservation failed");
  }
  return p;
}

static Term* pool_stack(void) {
  u64   len = 1ull << 31;
  u64   alt = 4 * SIGSTKSZ;
  char* p   = pool_mmap(len + 16384 + alt);
  if (mprotect(p + len, 16384, PROT_NONE)) {
    err_fail("stack guard failed");
  }
  stack_t ss = { .ss_sp = p + len + 16384, .ss_size = alt };
  sigaltstack(&ss, NULL);
  struct sigaction sa = { .sa_handler = err_trap,
    .sa_flags = SA_ONSTACK | SA_NODEFER };
  sigaction(SIGSEGV, &sa, NULL);
  sigaction(SIGBUS, &sa, NULL);
  return (Term*)p;
}

// A wait yields a while before it sleeps, so a short turn pays no wake.

#define POOL_WAIT(c, cv) \
  for (u32 s = 0; s < 128 && (c); s += 1) { \
    sched_yield(); \
  } \
  pthread_mutex_lock(&pool_lock); \
  while (c) { \
    pthread_cond_wait(&cv, &pool_lock); \
  } \
  pthread_mutex_unlock(&pool_lock);

static u32 pool_step(u32 rows) {
  u32 per = rows * CUBE_T / (32 * pool_size);
  return CUBE_T >> (31 - clz(per < LINE ? per | 1 : LINE));
}

static u32 pool_rows(Env e, DEV Term* stk) {
  u32 n = 0;
  for (;;) {
    u32 c    = a32_add(&pool_row, 1);
    u32 r    = c & 32767;
    u32 rows = c >> 15 & 255;
    u32 step = c >> 23 & 1 ? 1 : pool_step(rows);
    if (r >= rows * step) {
      if (n != 0 && a32_sub_rel(&pool_done, n) == n) {
        pthread_mutex_lock(&pool_lock);
        pthread_cond_signal(&pool_join);
        pthread_mutex_unlock(&pool_lock);
      }
      return c >> 24;
    }
    a32_acq(&pool_row);
    if (c >> 23 & 1) {
      row_grow(e, stk, r * CUBE_T, 1, CUBE_T, rows);
    } else {
      u32 row = r / step * CUBE_T;
      for (u32 rg = row + r % step; rg < row + CUBE_T; rg += step) {
        u32 put0 = a32_load(ring_put(e.mem, rg));
        while (*ring_get(e.mem, rg) != put0) {
          monk_step(e, stk, rg, put0, rg, 0, NULL);
        }
      }
    }
    n += 1;
  }
}

static void* pool_work(void* arg) {
  Term* stk  = pool_stack();
  u32   seen = 0;
  for (;;) {
    POOL_WAIT(a32_load(&pool_row) >> 24 == seen, pool_wake)
    seen = pool_rows((Env){ CORPUS, ALC[(uintptr_t)arg] }, stk);
  }
}

OUTLINE void pool_open(void) {
  static bool up;
  if (up) {
    return;
  }
  up = true;
  for (u32 w = 1; w < pool_size; w += 1) {
    pthread_t tid;
    if (pthread_create(&tid, NULL, pool_work, (void*)(uintptr_t)w)) {
      err_fail("pthread_create");
    }
  }
}

static int cpu_read(const char* path, long* a, long* b) {
  FILE* f = fopen(path, "r");
  if (f == NULL) {
    return 0;
  }
  int n = fscanf(f, "%ld %ld", a, b);
  fclose(f);
  return n;
}

static long cpu_count(void) {
  long n = sysconf(_SC_NPROCESSORS_ONLN);
#ifdef __linux__
  cpu_set_t set;
  if (sched_getaffinity(0, sizeof set, &set) == 0) {
    n = CPU_COUNT(&set);
  }
  long q = 0;
  long p = 0;
  if (cpu_read("/sys/fs/cgroup/cpu.max", &q, &p) != 2) {
    cpu_read("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", &q, &p);
    cpu_read("/sys/fs/cgroup/cpu/cpu.cfs_period_us", &p, &p);
  }
  if (q > 0 && p > 0 && (q + p - 1) / p < n) {
    n = (q + p - 1) / p;
  }
#endif
  return n;
}

OUTLINE void pool_turn(bool grow, u32 rows) {
  static u32 turn;
  u32 n = rows < CUBE_G ? rows : CUBE_G;
  turn += 1;
  a32_store(&pool_done, grow ? n : n * pool_step(n));
  pthread_mutex_lock(&pool_lock);
  a32_store_rel(&pool_row, turn << 24 | grow << 23 | n << 15);
  pthread_cond_broadcast(&pool_wake);
  pthread_mutex_unlock(&pool_lock);
  pool_rows((Env){ CORPUS, ALC[0] }, io_stk);
  POOL_WAIT(a32_load_acq(&pool_done) != 0, pool_join)
}

// Gpu
// ===

// gpu_make compiles the device program into <binary>.gpu: Metal's binary
// archive, or CUDA's cubin behind a hash of the text. CUDA sizes the bag by
// L2 (a group per 64 KB, 16..128) and runs one stream, which starts faster.

static const char* gpu_path(void) {
  static char path[4096];
  u32 n = sizeof path - 8;
#ifdef __APPLE__
  _NSGetExecutablePath(path, &n);
#else
  path[readlink("/proc/self/exe", path, n)] = 0;
#endif
  return strcat(path, ".gpu");
}

static void gpu_note(const char* path) {
  fprintf(stderr, "bend: compiling the GPU program (%s is missing or"
    " stale)\n", path);
}

#if !BEND_CUDA
#define gpu_map pool_mmap
#endif

#if BEND_METAL || BEND_CUDA

static void gpu_kernel(u32 pass, u32 at);

static void gpu_run(void) {
  for (u32 i = 0; i < 5; i += 1) {
    gpu_kernel((u32[]){ 0, 0, 1, 3, 2 }[i], i);
  }
}

#endif

#if BEND_METAL

static void gpu_fail(NSError* err) {
  err_fail([[err localizedDescription] UTF8String]);
}

static const char* gpu_probe(void) {
  gpu_dev = MTLCreateSystemDefaultDevice();
  return gpu_dev == nil ? "this binary found no usable Metal GPU" : NULL;
}

static MTLComputePipelineDescriptor* gpu_desc(void) {
  NSError* err = nil;
  MTLCompileOptions* opts = [MTLCompileOptions new];
  opts.mathMode = MTLMathModeSafe;
  opts.preprocessorMacros = @{ @"CUBE_LOG": @(CUBE_LOG) };
  id<MTLLibrary> lib = [gpu_dev newLibraryWithSource:@(BEND_SRC) options:opts
    error:&err];
  if (!lib) {
    gpu_fail(err);
  }
  MTLComputePipelineDescriptor* d = [MTLComputePipelineDescriptor new];
  d.computeFunction = [lib newFunctionWithName:@"bend_dev"];
  return d;
}

static bool gpu_make(const char* path) {
  NSError* err = nil;
  id<MTLBinaryArchive> ar = [gpu_dev
    newBinaryArchiveWithDescriptor:[MTLBinaryArchiveDescriptor new] error:&err];
  if (![ar addComputePipelineFunctionsWithDescriptor:gpu_desc() error:&err]) {
    gpu_fail(err);
  }
  return [ar serializeToURL:[NSURL fileURLWithPath:@(path)] error:&err];
}

static id<MTLComputePipelineState> gpu_pipe(MTLComputePipelineDescriptor* d,
  id<MTLBinaryArchive> ar) {
  NSError* err = nil;
  d.binaryArchives = ar ? @[ar] : @[];
  id<MTLComputePipelineState> pso = [gpu_dev
    newComputePipelineStateWithDescriptor:d
    options:ar ? MTLPipelineOptionFailOnBinaryArchiveMiss : 0 reflection:nil
    error:&err];
  if (!pso && !ar) {
    gpu_fail(err);
  }
  return pso;
}

static u64 gpu_span(void) {
  u64 span = [gpu_dev recommendedMaxWorkingSetSize];
  u64 most = [gpu_dev maxBufferLength];
  span = span < most ? span : most;
  return span < (2ull << 30) ? span : 2ull << 30;
}

static void gpu_load(u64 bytes) {
  gpu_buf = [gpu_dev newBufferWithBytesNoCopy:CORPUS length:bytes
    options:MTLResourceStorageModeShared
      | MTLResourceHazardTrackingModeUntracked deallocator:nil];
  if (!gpu_buf) {
    u64  most = [gpu_dev maxBufferLength];
    char msg[96];
    snprintf(msg, sizeof msg, "--gpu %lluMB is over the device's %lluMB",
      (unsigned long long)(bytes >> 20), (unsigned long long)(most >> 20));
    err_fail(bytes > most ? msg : "the GPU span is more than the device has");
  }
  @autoreleasepool {
    gpu_que = [gpu_dev newCommandQueue];
    const char* path = gpu_path();
    MTLBinaryArchiveDescriptor* ad = [MTLBinaryArchiveDescriptor new];
    ad.url = [NSURL fileURLWithPath:@(path)];
    MTLComputePipelineDescriptor* d = gpu_desc();
    id<MTLBinaryArchive> ar = [gpu_dev newBinaryArchiveWithDescriptor:ad
      error:nil];
    gpu_pso = ar ? gpu_pipe(d, ar) : nil;
    if (!gpu_pso) {
      gpu_note(path);
      gpu_pso = gpu_pipe(d, nil);
    }
  }
}

static void gpu_kernel(u32 pass, u32 at) {
  [gpu_enc setBytes:&pass length:sizeof pass atIndex:1];
  [gpu_enc dispatchThreadgroupsWithIndirectBuffer:gpu_buf
    indirectBufferOffset:H_GROUPS * 8 + at * 12
    threadsPerThreadgroup:MTLSizeMake(CUBE_T, 1, 1)];
  [gpu_enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

// GPU_DEEP rounds in flight, chained by one event, until the frontier empties.

#define GPU_DEEP 3

static id<MTLEvent> gpu_ev;
static u64          gpu_ev_at;

static void gpu_pass(u64* H) {
  id<MTLCommandBuffer> cb[GPU_DEEP] = { nil };
  gpu_ev = gpu_ev ? gpu_ev : [gpu_dev newEvent];
  for (u32 i = 0, left = GPU_DEEP; left != 0; i += 1) {
    @autoreleasepool {
      id<MTLCommandBuffer> c = cb[i % GPU_DEEP];
      [c waitUntilCompleted];
      if ([c error]) {
        gpu_fail([c error]);
      }
      left -= left < GPU_DEEP || ((volatile u64*)H)[H_FRONT] == 0;
      cb[i % GPU_DEEP] = c = left == GPU_DEEP ? [gpu_que commandBuffer] : nil;
      if (c) {
        [c encodeWaitForEvent:gpu_ev value:gpu_ev_at];
        gpu_enc = [c computeCommandEncoder];
        [gpu_enc setComputePipelineState:gpu_pso];
        [gpu_enc setBuffer:gpu_buf offset:0 atIndex:0];
        [gpu_enc setThreadgroupMemoryLength:TG_HOLD * 8 atIndex:0];
        gpu_run();
        [gpu_enc endEncoding];
        [c encodeSignalEvent:gpu_ev value:++gpu_ev_at];
        [c commit];
      }
    }
  }
}

#elif BEND_CUDA

static u64 gpu_hash(void) {
  u64 key = 14695981039346656037ull ^ CUBE_LOG;
  for (const char* p = BEND_SRC; *p != 0; p += 1) {
    key = (key ^ (u8)*p) * 1099511628211ull;
  }
  return key;
}

#define GPU_CHECK(fn, ...) do { \
  if ((result = fn(__VA_ARGS__)) != CUDA_SUCCESS) { why = #fn; goto fail; } \
} while (0)

static const char* gpu_probe(void) {
  static char error[192];
  const char* why;
  CUresult result;
  int managed = 0;
  CUcontext ctx;
  setenv("CUDA_DEVICE_MAX_CONNECTIONS", "1", 0);
  GPU_CHECK(cuInit, 0);
  GPU_CHECK(cuDeviceGet, &gpu_dev, 0);
  GPU_CHECK(cuDeviceGetAttribute, &managed,
    CU_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS, gpu_dev);
  if (managed == 0) {
    return "CUDA device lacks concurrent managed access (WSL2 lacks it)";
  }
  int l2 = 1 << 23;
  cuDeviceGetAttribute(&l2, CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE, gpu_dev);
  int units = l2 >> 16;
  CUBE_LOG  = 31 - clz(units < 16 ? 16 : units > 128 ? 128 : units);
  GPU_CHECK(cuDevicePrimaryCtxRetain, &ctx, gpu_dev);
  result = cuCtxSetCurrent(ctx);
  if (result != CUDA_SUCCESS) {
    cuDevicePrimaryCtxRelease(gpu_dev);
    why = "cuCtxSetCurrent";
    goto fail;
  }
  return NULL;
fail:;
  const char* name = NULL;
  if (cuGetErrorName(result, &name) != CUDA_SUCCESS || name == NULL) {
    name = "unknown CUDA error";
  }
  snprintf(error, sizeof error, "%s failed: %s", why, name);
  return error;
}

#undef GPU_CHECK

static u64* gpu_map(u64 bytes) {
  CUdeviceptr p = 0;
  if (cuMemAllocManaged(&p, bytes, CU_MEM_ATTACH_GLOBAL) != CUDA_SUCCESS) {
    err_fail("corpus reservation failed");
  }
#if CUDA_VERSION >= 13000
  cuMemAdvise(p, bytes, CU_MEM_ADVISE_SET_PREFERRED_LOCATION,
    (CUmemLocation){ CU_MEM_LOCATION_TYPE_DEVICE, gpu_dev });
#else
  cuMemAdvise(p, bytes, CU_MEM_ADVISE_SET_PREFERRED_LOCATION, gpu_dev);
#endif
  cuMemsetD8(p, 0, STAK_OFF * 8);
  cuCtxSynchronize();
  return (u64*)(uintptr_t)p;
}

static bool gpu_make(const char* path) {
  int cc[2] = {0, 0};
  cuDeviceGetAttribute(cc,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, gpu_dev);
  cuDeviceGetAttribute(cc + 1,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, gpu_dev);
  char arch[40];
  char bag[24];
  snprintf(arch, sizeof arch, "--gpu-architecture=sm_%d%d", cc[0], cc[1]);
  snprintf(bag, sizeof bag, "-DCUBE_LOG=%u", CUBE_LOG);
  const char* opts[] = { arch, bag, "--fmad=false", "-default-device" };
  nvrtcProgram prog;
  if (nvrtcCreateProgram(&prog, BEND_SRC, "bend.cu", 0, NULL, NULL)
    != NVRTC_SUCCESS) {
    err_fail("cannot compile the CUDA library");
  }
  if (nvrtcCompileProgram(prog, 4, opts) != NVRTC_SUCCESS) {
    size_t n = 0;
    nvrtcGetProgramLogSize(prog, &n);
    char* log = calloc(n + 1, 1);
    if (log != NULL && nvrtcGetProgramLog(prog, log) == NVRTC_SUCCESS) {
      fprintf(stderr, "%s\n", log);
    }
    err_fail("cannot compile the CUDA library");
  }
  size_t len = 0;
  nvrtcGetCUBINSize(prog, &len);
  char* bin = malloc(len);
  if (bin == NULL || nvrtcGetCUBIN(prog, bin) != NVRTC_SUCCESS) {
    err_fail("cannot load the CUDA library");
  }
  nvrtcDestroyProgram(&prog);
  u64   key = gpu_hash();
  FILE* out = fopen(path, "wb");
  bool  ok  = out != NULL && fwrite(&key, 8, 1, out) == 1
    && fwrite(bin, 1, len, out) == len && fclose(out) == 0;
  if (cuModuleLoadData(&gpu_lib, bin) != CUDA_SUCCESS) {
    err_fail("cannot load the CUDA library");
  }
  free(bin);
  return ok;
}

static u64 gpu_span(void) {
  size_t span = 0;
  cuDeviceTotalMem(&span, gpu_dev);
  return span;
}

static void gpu_load(u64 bytes) {
  const char* path = gpu_path();
  int         fd   = open(path, O_RDONLY);
  struct stat st   = { 0 };
  u64         key  = 0;
  char*       bin  = fd < 0 || fstat(fd, &st) != 0 || st.st_size <= 8 ? NULL
    : mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
  if (bin != NULL && bin != MAP_FAILED) {
    memcpy(&key, bin, 8);
  }
  if (key != gpu_hash()
    || cuModuleLoadData(&gpu_lib, bin + 8) != CUDA_SUCCESS) {
    gpu_note(path);
    gpu_make(path);
  }
  if (cuModuleGetFunction(&gpu_pso, gpu_lib, "bend_dev") != CUDA_SUCCESS
    || cuModuleGetGlobal(&gpu_front, NULL, gpu_lib, "dev_front")
    != CUDA_SUCCESS) {
    err_fail("cannot load the GPU program");
  }
}

static void gpu_kernel(u32 pass, u32 at) {
  void* args[] = { &CORPUS, &pass, &at };
  if (cuLaunchKernel(gpu_pso, TURN_ROWS(at), 1, 1, CUBE_T, 1, 1, 0, NULL,
    args, NULL) != CUDA_SUCCESS) {
    err_fail("device launch failed");
  }
}

// A pass with no frontier returns at once.
static void gpu_pass(u64* H) {
  if (cuMemcpyHtoD(gpu_front, &H[H_FRONT], 8) != CUDA_SUCCESS) {
    err_fail("device fault");
  }
  for (u32 n = 1; H[H_FRONT] != 0; n = n < 32 ? 2 * n : 64) {
    for (u32 i = 0; i < n; i += 1) {
      gpu_run();
    }
    if (cuCtxSynchronize() != CUDA_SUCCESS) {
      err_fail("device fault");
    }
  }
}

#else

#define gpu_probe() "this binary has no CUDA or Metal GPU support"
#define gpu_make(p) true
#define gpu_span()  0
#define gpu_load(b)
#define gpu_pass(H)

#endif

// Cube
// ====

// The host's column grows only to a LINE of tasks a thread, as every task a
// grow starts is live at once; pool_step splits the few rows instead. A turn
// visits only the rows below its bound, which hold every task: a drain deals
// task g to ring_flip(g), at row g at most, and a grow's cur tasks land in
// rows 0 to cur - 1. A slow grow deals task g to row g % CUBE_T.

static void ring_rewind(u64* H, u32 rows) {
  Term keep[RING_LEN];
  for (u32 r = 0; r < (rows < CUBE_G ? rows : CUBE_G) * CUBE_T; r += 1) {
    u32 g = *ring_get(H, r);
    u32 n = *ring_put(H, r) - g;
    if (g == 0) {
      continue;
    }
    for (u32 i = 0; i < n; i += 1) {
      keep[i] = *ring_slot(H, r, g + i) & ~RFC_BIT;
    }
    for (u32 i = n; i < g + n && i < RING_LEN; i += 1) {
      ((u32*)ring_slot(H, r, i))[1] = 0;
    }
    *ring_get(H, r) = *ring_put(H, r) = 0;
    for (u32 i = 0; i < n; i += 1) {
      ring_push(H, r, keep[i]);
    }
  }
}

static void cube_run(u64* H, bool gpu) {
  u32 f = turn_take(H);
  if (gpu) {
    turn_set(H, f);
  }
  while (!root_done(H)) {
    if (f == 0) {
      err_fail("frontier drained without a result");
    }
    if (gpu) {
      gpu_pass(H);
      f = (u32)H[H_FRONT];
    } else {
      u32 rows = f;
      u32 want = (pool_size - 1) / (CUBE_T / LINE) + 1;
      if (f < want) {
        u32 cur = row_grow((Env){ H, ALC[0] }, io_stk, 0, CUBE_G, want, f);
        rows = cur > f ? cur : f;
      }
      for (u32 g = f; g != 0 && f < CUBE;
        g = turn_take(H)) {
        rows = g > rows ? g : rows;
        pool_turn(true, rows);
      }
      pool_turn(false, rows);
      f = turn_take(H);
      ring_rewind(H, f > rows ? f : rows);
    }
    u32 ec = a32_load(a32_at(H, H_ERROR_CODE));
    if (ec != 0) {
      err_post(H, ec);
    }
  }
  a32_store(a32_at(H, H_CURSOR), 0);
}

// Corpus
// ======

// The cores map 8 GiB at a high base and double it in place; the banks move
// up past the pages. The GPU maps its whole span once.

static u64 corpus_size;

static bool corpus_at(void* at, u64 size) {
  void* p = pool_try(at, size);
  if (p != MAP_FAILED && p != at) {
    munmap(p, size);
  }
  return p == at;
}

static void* corpus_map(u64 size) {
  for (u64 hint = 1ull << 45; hint > size; hint /= 2) {
    if (corpus_at((void*)hint, size)) {
      return (void*)hint;
    }
  }
  return pool_mmap(size);
}

static void corpus_lay(u64* H, u64 size) {
  u64 span = size / 8;
  u64 cap  = span > HEAP_OFF ? (span - HEAP_OFF) / (PAGE_LEN + 10) : 0;
  if (cap <= CUBE) {
    err_fail("the GPU span is under the rings, stacks and a page per lane");
  }
  cap = cap < ~0u ? cap : ~0u - 1;
  u64 at = HEAP_OFF + (cap << PAGE_BITS);
  for (u32 c = 0; c < NCLS_ALL; c += 1) {
    Bank* b = bank_at(H, c);
    memcpy(H + at, H + b->off, b->wr * sizeof(u64));
    b->off  = at;
    at     += 2 * (cap >> ((c < NCLS ? NCLS : c) - PAGE_BITS));
  }
  corpus_size = size;
  a32_store_rel(a32_at(H, H_CAP), (u32)cap);
}

static bool corpus_grow(u64* H, u64 need) {
  bool ok = true;
  LOCK(bank_lock);
  while (ok && need > a32_load(a32_at(H, H_CAP))) {
    u64 more = corpus_size;
    ok = !io_gpu && more < 1ull << 43 && corpus_at((char*)H + more, more);
    if (ok) {
      corpus_lay(H, more * 2);
    }
  }
  UNLOCK(bank_lock);
  return ok;
}

static u64* corpus_setup(bool gpu, long threads, u64 bytes) {
  io_gpu     = gpu;
  KEEP_WORDS = gpu ? CHUNK : CAP_WORDS;
  u64 size   = (!gpu ? 1ull << 33 : bytes != 0 ? bytes : gpu_span())
    & ~16383ull;
  CORPUS     = gpu ? gpu_map(size) : corpus_map(size);
  u64* H     = CORPUS;
  corpus_lay(H, size);
  memcpy(H + STAT_OFF, STAT_IMG, STAT_LEN * sizeof(u64));
  a32_store(a32_at(H, H_BUMP), 1);
  if (gpu) {
    gpu_load(size);
  }
  pool_size = threads < 1 ? 1 : threads < CUBE_T ? threads : CUBE_T;
  return H;
}

OUTLINE Term corpus_eval(u64* H, Term t) {
  Env  e = { H, ALC[0] };
  Term rv[WL_RESW];
  while ((t = work_loop(e, io_stk, t, !BANGS && pool_size == 1)) != 0) {
    u64 tl = task_tail(t);
    if ((u32)H[tl + 1] != 0) {
      task_deal(H, t, 0, 0, NULL);
      pool_open();
      cube_run(H, false);
      break;
    }
    if (io_gpu && FID_T[term_aux(t)].bangs) {
      Term cont = H[tl];
      u32  idx  = (u32)(H[tl + 1] >> 32) & 0xFFFF;
      H[tl]     = TERM_HOLE;
      a32_store(a32_at(H, H_CURSOR), 1);
      ring_push(H, 0, t);
      cube_run(H, true);
      t = task_deliver(H, cont, idx, rv, root_take(H, rv));
      if (t == 0) {
        break;
      }
    }
  }
  if (!root_done(H)) {
    err_fail("a delivery lost");
  }
  root_take(H, rv);
  return rv[0];
}

// Io
// ==

// Text uses WHATWG UTF-8. io_sys_addr rejects octal-looking leading zeros.
// macOS poll misses FIFO EOF: io_wait selects, sized to the highest fd.

#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <sys/socket.h>

#define IO_PARK TERM_HOLE

#define io_hand(v)   term_make(TAG_PAK, (u64)(v) >> 40, (u64)(v) & LOC_MASK)
#define io_hand_v(t) (((u64)term_aux(t) << 40) | term_loc(t))

typedef struct IoWork IoWork;
typedef void (*IoCall)(IoWork* w);
typedef Term (*IoPack)(Env e, IoWork* w);

struct IoWork {
  intptr_t hand;
  intptr_t made;
  u32      word;
  u64      size;
  char*    data;
  char*    text;
  u32      code;
  IoCall   call;
  IoPack   pack;
  Term     cont;
  Term     item;
  u64      time;
  short    evts;
  IoWork*  next;
  IoWork*  prev;
};

typedef Term (*Effect)(Env e, Term* f, IoWork* w);

Effect io_eff_rows[sizeof CID_T / sizeof *CID_T];
static u32    io_live;

OUTLINE void* io_mem(void* mem) {
  if (mem == NULL) {
    err_fail("host allocation failed");
  }
  return mem;
}

static int io_sys_addr(const char* host, u32 port, struct sockaddr_in* at) {
  *at = (struct sockaddr_in){ .sin_family = AF_INET,
    .sin_port = htons((uint16_t)port) };
  for (const char* p = host; *p != 0; p += 1) {
    if ((p == host || p[-1] == '.') && *p == '0'
      && p[1] >= '0' && p[1] <= '9') {
      return -1;
    }
  }
  return port > 65535 || inet_pton(AF_INET, host, &at->sin_addr) != 1
    ? -1 : 0;
}

static int    io_argc;
static char** io_argv;

static void io_eff(u32 cid, Effect run) {
  if (io_eff_rows[cid] != NULL) {
    err_fail("two effects register one request");
  }
  io_eff_rows[cid] = run;
}

static u64 io_sys_end(IoWork* w, ssize_t n) {
  w->code = n < 0 ? (u32)errno : 0;
  return n < 0 ? 0 : (u64)n;
}

static IoWork* io_runs;
static IoWork* io_park;
static IoWork* io_jobs;

static void io_push(IoWork** q, IoWork* a) {
  IoWork* l = *q != NULL ? *q : a;
  a->next = l->next;
  l->next = a;
  *q      = a;
}

static IoWork* io_pop(IoWork** q) {
  IoWork* a  = (*q)->next;
  (*q)->next = a->next;
  *q         = a != *q ? *q : NULL;
  return a;
}

static void io_spawn(Term m) {
  IoWork* a = io_mem(calloc(1, sizeof(IoWork)));
  a->cont  = m;
  a->item  = term_clo(FID_IO_emit, 0);
  io_push(&io_runs, a);
  io_live += 1;
}

// io_park stays in deadline order (time 0, none, sorts last; ties keep
// their park order).
static void io_park_add(IoWork* w) {
  IoWork* p = io_park;
  if (p == NULL || p->time - 1 <= w->time - 1) {
    io_push(&io_park, w);
  } else {
    while (p->next->time - 1 <= w->time - 1) {
      p = p->next;
    }
    io_push(&p, w);
  }
  w->prev       = w->next->prev;
  w->next->prev = w;
}

static void io_park_cut(IoWork* w) {
  w->prev->next = w->next;
  w->next->prev = w->prev;
  io_park = w->next == w ? NULL : io_park == w ? w->prev : io_park;
}

#define io_parked(a) for (IoWork* a = io_park; a != NULL; \
  a = a->next != io_park ? a->next : NULL)

static Term io_wait_on(IoWork* w, int fd, short evts, u64 time, IoPack more) {
  w->word = (u32)fd;
  w->pack = more;
  w->time = time;
  w->evts = evts;
  io_park_add(w);
  return IO_PARK;
}

static void io_lost(void) {
  if (errno == EPIPE) {
    signal(SIGPIPE, SIG_DFL);
    raise(SIGPIPE);
  }
  err_fail("a short write on a standard stream");
}

OUTLINE void io_out(FILE* h, const char* data, u64 len) {
  if (fwrite(data, 1, len, h) != len) {
    io_lost();
  }
}

OUTLINE void io_sync(void) {
  if (fflush(stdout) != 0) {
    io_lost();
  }
}

static u64 io_utf8(char* buf, u64 c) {
  c = c > 0x10FFFF || (c >= 0xD800 && c <= 0xDFFF) ? 0xFFFD : c;
  u64 k = c < 0x80 ? 1 : c < 0x800 ? 2 : c < 0x10000 ? 3 : 4;
  for (u64 i = k; i > 1; i -= 1) {
    buf[i - 1] = (char)(0x80 | (c & 0x3F));
    c >>= 6;
  }
  buf[0] = (char)(k == 1 ? c : (0xF00 >> k) | c);
  return k;
}

// A String as UTF-8 or a List as bytes, NULL past 255. Borrows shared cells.
FAR char* io_cbuf(Env e, Term s, u64* len, u64 cons) {
  u64   cap = 64, n = 0, bad = 0;
  char* buf = io_mem(malloc(cap));
  Term  root = 0, fb[2];
  for (;; root = s) {
    while (term_aux(s) == cons && (root || term_triv(s) || !term_rfc(s)
      || (a32_load(a32_at(e.mem, term_loc(s))) & RFC_CNT) == 1)) {
      if (root) {
        COPY(fb, e.mem + term_peek(e.mem, s), 2);
      } else {
        spare_free(e, cls_fit(2), ctr_take(e, s, 2, fb));
      }
      if (n + 5 > cap) {
        cap *= 2;
        buf = io_mem(realloc(buf, cap));
      }
      if (cons == CID_SCon) {
        n += io_utf8(buf + n, fb[0]);
      } else {
        bad |= fb[0] > 255;
        buf[n++] = (char)fb[0];
      }
      s = fb[1];
    }
    if (root || term_aux(s) != cons) {
      break;
    }
  }
  term_sink(e, root);
  buf[n] = 0;
  *len = n;
  if (bad) {
    free(buf);
    return NULL;
  }
  return buf;
}
#define io_cstr(e, s, len) io_cbuf(e, s, len, CID_SCon)

OUTLINE void io_errs(Env e, Term s) {
  u64   n;
  char* text = io_cstr(e, s, &n);
  io_sync();
  text[n] = '\n';
  io_out(stderr, text, n + 1);
  free(text);
}

#define io_nul(s, n) (strlen(s) != (n))

#define io_seal(e, t, cid) (CID_T[cid].hot ? rfc_seal(e, t) : (t))

static Term io_node(Env e, u64 cid, Term a, Term b) {
  u64 l = heap_alloc(e, 1);
  e.mem[l]     = io_seal(e, a, cid);
  e.mem[l + 1] = io_seal(e, b, cid);
  return term_ctr(cid, l);
}

static Term io_str(Env e, const char* p, u64 n) {
  Term  s;
  Term* hole = &s;
  u64  c = 0, need = 0, lo = 0x80, hi = 0xBF;
  for (u64 i = 0; i < n || need > 0; i += 1) {
    u64 b = i < n ? (uint8_t)p[i] : 0x100;
    if (need > 0 && (b < lo || b > hi)) {
      need = 0;
      c    = 0xFFFD;
      i   -= 1;
    } else if (need > 0) {
      lo = 0x80;
      hi = 0xBF;
      c  = (c << 6) | (b & 0x3F);
      if (--need > 0) {
        continue;
      }
    } else if (b < 0x80) {
      c = b;
    } else if (b < 0xC2 || b > 0xF4) {
      c = 0xFFFD;
    } else {
      need = b < 0xE0 ? 1 : b < 0xF0 ? 2 : 3;
      lo   = b == 0xE0 ? 0xA0 : b == 0xF0 ? 0x90 : 0x80;
      hi   = b == 0xED ? 0x9F : b == 0xF4 ? 0x8F : 0xBF;
      c    = b & (0x3F >> need);
      continue;
    }
    u64  l = heap_alloc(e, 1);
    Term t = term_ctr(CID_SCon, l);
    e.mem[l] = c;
    *hole = hole == &s ? t : io_seal(e, t, CID_SCon);
    hole = &e.mem[l + 1];
  }
  *hole = term_pak(CID_SNil, 0);
  return s;
}

#ifdef CID_Con

static Term io_list(Env e, const char* p, u64 n) {
  Term xs = term_pak(CID_Nil, 0);
  for (u64 i = n; i > 0; i -= 1) {
    xs = io_node(e, CID_Con, (uint8_t)p[i - 1], xs);
  }
  return xs;
}

#endif

#define io_tup(e, a, b) io_node(e, CID_Tuple, a, b)
#define io_done(e, v)   io_box(e, CID_Done, v)
#define io_res(e, w, v) ((w)->code ? io_fail(e, (w)->code, NULL) \
  : io_done(e, v))
#define io_until(ms)    (io_tick() + (u64)(ms) * 1000000ull)
#define io_again(w) ((w)->code == EAGAIN \
  && ((w)->time == 0 || io_tick() < (w)->time))
#define io_poll_end(e, w, rest, r) ((w)->code == EAGAIN \
  ? io_box(e, CID_Wait, rest) : (w)->time ? io_box(e, CID_Ready, r) : (r))

static Term io_box(Env e, u64 cid, Term v) {
  u64 l = heap_alloc(e, 0);
  e.mem[l] = io_seal(e, v, cid);
  return term_ctr(cid, l);
}

static Term io_err(Env e, u32 code, const char* text) {
  const char* s = text != NULL ? text : strerror((int)code);
  return io_tup(e, code, io_str(e, s, strlen(s)));
}

#define io_fail(e, code, text) io_box(e, CID_Fail, io_err(e, code, text))

static pthread_mutex_t io_gate = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  io_bell = PTHREAD_COND_INITIALIZER;
static u32             io_busy;
static u32             io_size;
static int             io_wake_fd[2];

static void io_take(Env e) {
  IoWork* acts[64];
  ssize_t n;
  while ((n = read(io_wake_fd[0], acts, sizeof acts)) > 0) {
    for (u32 i = 0; i < (u32)n / sizeof(IoWork*); i += 1) {
      IoWork* a = acts[i];
      a->item   = a->pack(e, a);
      io_push(&io_runs, a);
      io_busy -= 1;
    }
  }
}

static void* io_help(void* arg) {
  for (;;) {
    pthread_mutex_lock(&io_gate);
    while (io_jobs == NULL) {
      pthread_cond_wait(&io_bell, &io_gate);
    }
    IoWork* a = io_pop(&io_jobs);
    pthread_mutex_unlock(&io_gate);
    a->call(a);
    while (write(io_wake_fd[1], &a, sizeof a) != sizeof a) {
    }
  }
}

static Term io_work(IoWork* w, IoCall call, IoPack pack) {
  w->call  = call;
  w->pack  = pack;
  io_busy += 1;
  if (io_busy > io_size && io_size < IO_HELP) {
    pthread_t tid;
    if (pthread_create(&tid, NULL, io_help, NULL)) {
      err_fail("pthread_create");
    }
    pthread_detach(tid);
    io_size += 1;
  }
  pthread_mutex_lock(&io_gate);
  io_push(&io_jobs, w);
  pthread_cond_signal(&io_bell);
  pthread_mutex_unlock(&io_gate);
  return IO_PARK;
}

static bool io_bit(u8* set, int fd, bool put) {
  u8* at = set + fd / 8;
  *at |= put << fd % 8;
  return *at >> fd % 8 & 1;
}

static void io_wait(Env e, bool block) {
  int top  = io_wake_fd[0];
  u64 soon = io_park != NULL ? io_park->next->time : 0;
  io_parked(a) {
    if (a->evts != 0 && (int)a->word > top) {
      top = (int)a->word;
    }
  }
  u64 len = (u64)top / 64 * 8 + 8;
  u8* set = io_mem(calloc(2, len));
  io_bit(set, io_wake_fd[0], true);
  io_parked(a) {
    if (a->evts != 0) {
      io_bit(set + (a->evts == POLLOUT) * len, (int)a->word, true);
    }
  }
  u64 tick = io_tick();
  u64 ms = soon > tick && block ? (soon - tick) / 1000000 + 1 : 0;
  struct timeval tv = { ms / 1000, ms % 1000 * 1000 };
  io_sync();
  if (select(top + 1, (fd_set*)set, (fd_set*)(set + len), NULL,
    soon == 0 && block ? NULL : &tv) < 0) {
    if (errno != EINTR) {
      err_fail("the poller failed");
    }
    memset(set, 0, 2 * len);
  }
  if (io_bit(set, io_wake_fd[0], false)) {
    io_take(e);
  }
  u64     now  = io_tick();
  IoWork* todo = io_park;
  io_park = NULL;
  while (todo != NULL) {
    IoWork* a   = io_pop(&todo);
    bool    due = (a->evts != 0
        && io_bit(set + (a->evts == POLLOUT) * len, (int)a->word, false))
      || (a->time != 0 && a->time <= now);
    if (!due) {
      io_park_add(a);
      continue;
    }
    Term x = a->pack(e, a);
    if (x != IO_PARK) {
      a->item = x;
      io_push(&io_runs, a);
    }
  }
  free(set);
}

static int f32_text(char* buf, f32 v) {
  int n = 0;
  int p = 0;
  if (v != v) {
    return sprintf(buf, "nan");
  }
  for (; p < 9; p += 1) {
    n = snprintf(buf, 40, "%.*e", p, (double)v);
    if (strtof(buf, NULL) == v) {
      break;
    }
  }
  char* ep = strchr(buf, 'e');
  if (ep == NULL) {
    return n;
  }
  int ex = atoi(ep + 1);
  if (ex >= 21 || ex <= -7) {
    return (int)(ep - buf) + sprintf(ep, "e%+d", ex);
  }
  // The fixed form rounds where the scientific one does, at 10^(ex - p): %f
  // does so past the point, and a whole number pads the digits with zeros.
  if (ex <= p) {
    return snprintf(buf, 40, "%.*f", p - ex, (double)v);
  }
  int s = *buf == '-';
  memmove(buf + s + 1, buf + s + 2, p);
  memset(buf + s + 1 + p, '0', ex - p);
  buf[s + 1 + ex] = 0;
  return s + 1 + ex;
}

static Term f32_show(Env e, Term x) {
  char buf[40];
  return io_str(e, buf, f32_text(buf, f32_unbox(x)));
}

static Term f32_read(Env e, Term s) {
  u64 n;
  char* text = io_cstr(e, s, &n);
  char* end;
  f32 v = strtof(text, &end);
  Term out = n > 0 && (u64)(end - text) == n && strpbrk(text, "xX(") == NULL
    ? io_box(e, CID_Some, f32_rewrap(v)) : term_pak(CID_None, 0);
  free(text);
  return out;
}

// Run
// ===

static void io_step(Env e, IoWork* a) {
  for (u32 step = 0; step < 64; step += 1) {
    u64  ap  = task_node(e, FID_Clo_apply, TERM_HOLE, 0, 0);
    e.mem[ap]     = a->cont;
    e.mem[ap + 1] = a->item;
    Term req = corpus_eval(e.mem, term_tsk(FID_Clo_apply, ap));
    u32  c   = term_aux(req);
    if (c == CID_Emit) {
      term_drop(e, req);
      free(a);
      io_live -= 1;
      return;
    }
    Term fs[256];
    u32  n = cid_arity(c);
    if (term_tag(req) == TAG_PAK) fs[0] = term_loc(req);
    else spare_free(e, cls_fit(n), ctr_take(e, req, n, fs));
    if (c == CID_Halt || c == CID_Exit) {
      if (c == CID_Halt) io_errs(e, fs[1]);
      if ((u32)fs[0] > 255) err_fail("exit code must be in 0..255");
      io_sync();
      exit((int)(u32)fs[0]);
    }
    if (io_eff_rows[c] == NULL) {
      err_fail("an alien request");
    }
    a->cont = fs[n - 1];
    Term x  = io_eff_rows[c](e, fs, a);
    if (x == IO_PARK) {
      return;
    }
    a->item = x;
  }
  io_push(&io_runs, a);
}

OUTLINE void io_loop(u64* H) {
  Env e = { H, ALC[0] };
  io_stk = pool_stack();
  signal(SIGPIPE, SIG_IGN);
  if (pipe(io_wake_fd) || fcntl(io_wake_fd[0], F_SETFL, O_NONBLOCK)) {
    err_fail("the event loop failed to open");
  }
  Term m = corpus_eval(H, term_tsk(MAIN_FID, task_node(e, MAIN_FID,
    TERM_HOLE, 0, 0)));
  io_spawn(m);
  u64 look = 0;
  for (u32 n = 0;; n += 1) {
    if (io_runs == NULL) {
      if (io_live == 0) {
        return;
      }
      if (io_park == NULL && io_busy == 0) {
        io_sync();
        err_fail("deadlock: every computation waits on a channel");
      }
      io_wait(e, true);
      continue;
    }
    if ((n & 63) == 0) {
      if (io_busy != 0) {
        io_take(e);
      }
      if (io_park != NULL) {
        u64 now = io_tick();
        if (now >= look || io_park->next->time - 1 < now) {
          look = now + 10000000;
          io_wait(e, false);
        }
      }
    }
    io_step(e, io_pop(&io_runs));
  }
}

// Requests
// ========

// IO
// ==

// str makes an argument's value from its bytes: io_str's String, or
// io_list's bytes for IO.args_bytes.
static Term io_args_with(Env e, Term (*str)(Env e, const char* p, u64 n)) {
  Term xs = term_pak(CID_Nil, 0);
  for (int i = io_argc; i > 0; i -= 1) {
    const char* a = io_argv[i - 1];
    xs = io_node(e, CID_Con, str(e, a, strlen(a)), xs);
  }
  return xs;
}

#ifdef CID_IO_args

Term io_args_run(Env e, Term* f, IoWork* w) {
  return io_args_with(e, io_str);
}

static void __attribute__((constructor)) io_args_use(void) {
  io_eff(CID_IO_args, io_args_run);
}

#endif

#ifdef CID_IO_args_bytes

Term io_args_bytes_run(Env e, Term* f, IoWork* w) {
  return io_args_with(e, io_list);
}

static void __attribute__((constructor)) io_args_bytes_use(void) {
  io_eff(CID_IO_args_bytes, io_args_bytes_run);
}

#endif
// IO
// ==

Term io_print_err_run(Env e, Term* f, IoWork* w) {
  io_errs(e, f[0]);
  return term_pak(CID_Unit, 0);
}

static void __attribute__((constructor)) io_print_err_use(void) {
  io_eff(CID_IO_print_err, io_print_err_run);
}
// IO
// ==

Term io_now_run(Env e, Term* f, IoWork* w) {
  return (Term)(io_tick() / 1000000);
}

static void __attribute__((constructor)) io_now_use(void) {
  io_eff(CID_IO_now, io_now_run);
}
// IO
// ==

Term io_get_env_run(Env e, Term* f, IoWork* w) {
  uint64_t n = 0;
  char* name = io_cstr(e, f[0], &n);
  // getenv("A=B") may match the entry "A=B=C" and answer part of A's value.
  const char* got = io_nul(name, n) || strchr(name, '=') != NULL ? NULL
    : getenv(name);
  free(name);
  return got == NULL ? io_fail(e, ENOENT, NULL)
    : io_done(e, io_str(e, got, strlen(got)));
}

static void __attribute__((constructor)) io_get_env_use(void) {
  io_eff(CID_IO_get_env, io_get_env_run);
}
// File
// ====

static int file_open_mode(const char* mode) {
  if (strcmp(mode, "r") == 0) {
    return O_RDONLY;
  }
  if (strcmp(mode, "r+") == 0) {
    return O_RDWR;
  }
  if (strcmp(mode, "w") == 0) {
    return O_WRONLY | O_CREAT | O_TRUNC;
  }
  if (strcmp(mode, "a") == 0) {
    return O_WRONLY | O_CREAT | O_APPEND;
  }
  // "x" creates the file, and fails EEXIST if the path is there.
  if (strcmp(mode, "x") == 0) {
    return O_WRONLY | O_CREAT | O_EXCL;
  }
  return -1;
}

#ifdef CID_File_read_line
static void file_line_drop(int fd);
#endif

static void file_open_call(IoWork* w) {
  int fd;
  do {
    fd = open(w->data, (int)w->word, 0644);
  } while (fd < 0 && errno == EINTR);
#ifdef CID_File_read_line
  if (fd >= 0) {
    file_line_drop(fd);
  }
#endif
  w->made = (intptr_t)io_sys_end(w, fd);
}

static Term file_open_pack(Env e, IoWork* w) {
  free(w->data);
  return io_res(e, w, io_hand(w->made));
}

// cons is CID(SCon) for a String path, opened as its UTF-8, or CID(Con)
// for a List, opened as its bytes (NULL past 255).
static Term file_open_start(Env e, Term* f, IoWork* w, u64 cons) {
  uint64_t mn = 0;
  w->data = io_cbuf(e, f[0], &w->size, cons);
  char* mode = io_cstr(e, f[1], &mn);
  int flags = io_nul(mode, mn) ? -1 : file_open_mode(mode);
  free(mode);
  w->word = (uint32_t)flags;
  w->code = w->data == NULL ? EINVAL : io_nul(w->data, w->size) ? EILSEQ
    : flags < 0 ? EINVAL : 0;
  if (w->code != 0) {
    return file_open_pack(e, w);
  }
  io_sync();
  return io_work(w, file_open_call, file_open_pack);
}

#ifdef CID_File_open

Term file_open_run(Env e, Term* f, IoWork* w) {
  return file_open_start(e, f, w, CID_SCon);
}

static void __attribute__((constructor)) file_open_use(void) {
  io_eff(CID_File_open, file_open_run);
}

#endif

#ifdef CID_File_open_bytes

Term file_open_bytes_run(Env e, Term* f, IoWork* w) {
  return file_open_start(e, f, w, CID_Con);
}

static void __attribute__((constructor)) file_open_bytes_use(void) {
  io_eff(CID_File_open_bytes, file_open_bytes_run);
}

#endif
// File
// ====

#ifdef CID_File_read_line
static int  file_line_sync(int fd);
static void file_line_drop(int fd);
#endif

// What File.read_line buffered goes back to a regular file first, so an
// fd shared past this handle (a child, a dup) reads on from the last line.
Term file_close_run(Env e, Term* f, IoWork* w) {
  int fd = (int)io_hand_v(f[0]);
#ifdef CID_File_read_line
  file_line_sync(fd);
  file_line_drop(fd);
#endif
  close(fd);
  return term_pak(CID_Unit, 0);
}

static void __attribute__((constructor)) file_close_use(void) {
  io_eff(CID_File_close, file_close_run);
}
// File
// ====

#ifdef CID_File_read_line

// A handle File.read_line reads keeps what it read past its line in a
// buffer of its own, so a line costs one read(2) per FILE_LINE_CAP bytes,
// not one per byte, on a pipe or a terminal as on a file. The bytes in it
// are the handle's, not the fd's: File.read answers them first, a write
// and File.close give them back to a file that seeks (lseek), and on a
// pipe they stay for the next read. A handle runs one effect at a time,
// so only the table, which handles on other threads grow, needs the lock.
// A line whole in the buffer answers on the loop, which polls its timers
// and helpers every 64 answers, as for any effect that answers at once;
// at most FILE_LINE_CAP lines fit, then a refill goes through the helper.
#define FILE_LINE_CAP 16384

typedef struct {
  u64  head;
  u64  tail;
  char data[FILE_LINE_CAP];
} FileLine;

static FileLine**      file_lines;
static u32             file_lines_len;
static pthread_mutex_t file_lines_gate = PTHREAD_MUTEX_INITIALIZER;

static FileLine* file_line_of(int fd, bool make) {
  FileLine* b = NULL;
  pthread_mutex_lock(&file_lines_gate);
  if (fd >= 0 && (u32)fd < file_lines_len) {
    b = file_lines[fd];
  }
  if (b == NULL && make && fd >= 0) {
    if ((u32)fd >= file_lines_len) {
      u32 len = (u32)fd * 2 + 8;
      file_lines = io_mem(realloc(file_lines, len * sizeof *file_lines));
      memset(file_lines + file_lines_len, 0,
        (len - file_lines_len) * sizeof *file_lines);
      file_lines_len = len;
    }
    b = file_lines[fd] = io_mem(malloc(sizeof *b));
    b->head = b->tail = 0;
  }
  pthread_mutex_unlock(&file_lines_gate);
  return b;
}

// How many buffered bytes the next answer takes: up to max, through the
// first '\n' when line is set, which sets *end.
static u64 file_line_cut(FileLine* b, u64 max, int line, int* end) {
  u64   len  = b->tail - b->head < max ? b->tail - b->head : max;
  char* from = b->data + b->head;
  char* nl   = line ? memchr(from, '\n', len) : NULL;
  if (end != NULL) {
    *end = nl != NULL;
  }
  return nl != NULL ? (u64)(nl + 1 - from) : len;
}

// Moves file_line_cut's bytes to out; answers how many.
static u64 file_line_take(FileLine* b, char* out, u64 max, int line,
  int* end) {
  u64 len = file_line_cut(b, max, line, end);
  memcpy(out, b->data + b->head, len);
  b->head += len;
  return len;
}

// Before a write, the position goes back to the end of the last line read,
// and the bytes past it leave the buffer. A pipe or a terminal keeps them:
// its reads and writes are apart. So does a device whose seek answers
// without landing where it was asked. 0, or the errno of a failed seek on
// a file that seeks, which keeps the bytes.
static int file_line_sync(int fd) {
  FileLine* b = file_line_of(fd, false);
  if (b == NULL || b->head == b->tail || isatty(fd)) {
    return 0;
  }
  off_t at = lseek(fd, 0, SEEK_CUR);
  off_t to = at - (off_t)(b->tail - b->head);
  if (at < 0 || to < 0) {
    return 0;
  }
  off_t got = lseek(fd, to, SEEK_SET);
  if (got < 0) {
    return errno;
  }
  if (got == to) {
    b->head = b->tail = 0;
  }
  return 0;
}

// File.close, and File.open, which may get the number of an fd closed
// past File.close, drop the buffer of fd.
static void file_line_drop(int fd) {
  pthread_mutex_lock(&file_lines_gate);
  if (fd >= 0 && (u32)fd < file_lines_len) {
    free(file_lines[fd]);
    file_lines[fd] = NULL;
  }
  pthread_mutex_unlock(&file_lines_gate);
}

#endif

// read(2) answers what is there, not what was asked: a pipe, a terminal
// and a short read all stop before max. Fill the buffer or reach EOF, so
// a caller that asked for n bytes gets n unless the file ends first,
// starting with what File.read_line buffered. An error after some bytes
// answers them (a pipe has already given them up); at reads at w->made,
// past the buffer, and leaves the position.
static void file_read_fill(IoWork* w, int at) {
  int fd  = (int)w->hand;
  u64 got = 0;
  w->code = 0;
#ifdef CID_File_read_line
  FileLine* b = at ? NULL : file_line_of(fd, false);
  got = b != NULL ? file_line_take(b, w->data, w->word, 0, NULL) : 0;
  if (got > 0 && got == w->word) {
    w->size = got;
    return;
  }
#endif
  do {
    u64     want = w->word - got;
    ssize_t n;
    do {
      n = at ? pread(fd, w->data + got, want, (off_t)(w->made + got))
             : read(fd, w->data + got, want);
    } while (n < 0 && errno == EINTR);
    if (n <= 0) {
      w->size = got > 0 ? got : io_sys_end(w, n);
      return;
    }
    got += (u64)n;
  } while (got < w->word);
  w->size = got;
}

static void file_read_call(IoWork* w) {
  file_read_fill(w, 0);
}

static Term file_read_start(Term file, u64 max, IoWork* w,
  IoCall call, IoPack pack) {
  w->hand = (intptr_t)io_hand_v(file);
  w->word = max < INT32_MAX ? max : INT32_MAX;
  w->data = io_mem(malloc(w->word + 1));
  io_sync();
  return io_work(w, call, pack);
}

#if defined(CID_File_read) || defined(CID_File_read_line)

static Term file_read_pack(Env e, IoWork* w) {
  Term r = io_res(e, w, io_str(e, w->data, w->size));
  free(w->data);
  return io_tup(e, io_hand(w->hand), r);
}

#endif

#ifdef CID_File_read

Term file_read_run(Env e, Term* f, IoWork* w) {
  return file_read_start(f[0], f[1], w, file_read_call, file_read_pack);
}

static void __attribute__((constructor)) file_read_use(void) {
  io_eff(CID_File_read, file_read_run);
}

#endif

#ifdef CID_File_read_line

// One read(2) refills the buffer with what is there, so a terminal or a
// pipe answers a line as soon as it has come.
static void file_read_line_call(IoWork* w) {
  // The loop below reads nothing for max 0, so a bad handle would answer
  // "": file_read_fill makes the 0-byte read(2) that File.read does.
  if (w->word == 0) {
    file_read_fill(w, 0);
    return;
  }
  int       fd  = (int)w->hand;
  FileLine* b   = file_line_of(fd, true);
  u64       got = 0;
  int       end = 0;
  w->code = 0;
  while (got < w->word && !end) {
    if (b->head == b->tail) {
      ssize_t n;
      do {
        n = read(fd, b->data, FILE_LINE_CAP);
      } while (n < 0 && errno == EINTR);
      if (n <= 0) {
        w->size = got > 0 ? got : io_sys_end(w, n);
        return;
      }
      b->head = 0;
      b->tail = (u64)n;
    }
    got += file_line_take(b, w->data + got, w->word - got, 1, &end);
  }
  w->size = got;
}

// A line already whole in the buffer, or max bytes of one, answers here,
// straight from the buffer: it reads no fd, so it neither blocks nor
// flushes stdout, and skips the helper thread's round trip.
Term file_read_line_run(Env e, Term* f, IoWork* w) {
  u64       hand = io_hand_v(f[0]);
  FileLine* b    = file_line_of((int)hand, false);
  u64       max  = f[1] < INT32_MAX ? f[1] : INT32_MAX;
  int       end  = 0;
  u64       len  = b != NULL ? file_line_cut(b, max, 1, &end) : 0;
  if (b != NULL && b->head < b->tail && (end || len == max)) {
    w->code = 0;
    Term r = io_res(e, w, io_str(e, b->data + b->head, len));
    b->head += len;
    return io_tup(e, io_hand(hand), r);
  }
  return file_read_start(f[0], f[1], w, file_read_line_call, file_read_pack);
}

static void __attribute__((constructor)) file_read_line_use(void) {
  io_eff(CID_File_read_line, file_read_line_run);
}

#endif

#if defined(CID_File_read_bytes) || defined(CID_File_read_at)

static Term file_read_bytes_pack(Env e, IoWork* w) {
  Term r = io_res(e, w, io_list(e, w->data, w->size));
  free(w->data);
  return io_tup(e, io_hand(w->hand), r);
}

#endif

#ifdef CID_File_read_bytes

Term file_read_bytes_run(Env e, Term* f, IoWork* w) {
  return file_read_start(f[0], f[1], w, file_read_call, file_read_bytes_pack);
}

static void __attribute__((constructor)) file_read_bytes_use(void) {
  io_eff(CID_File_read_bytes, file_read_bytes_run);
}

#endif

#ifdef CID_File_read_at

// The bytes at an offset, as file_read_bytes gives them; the position of
// the file does not move.
static void file_read_at_call(IoWork* w) {
  file_read_fill(w, 1);
}

Term file_read_at_run(Env e, Term* f, IoWork* w) {
  w->made = (intptr_t)f[1];
  return file_read_start(f[0], f[2], w, file_read_at_call, file_read_bytes_pack);
}

static void __attribute__((constructor)) file_read_at_use(void) {
  io_eff(CID_File_read_at, file_read_at_run);
}

#endif
// File
// ====

#ifdef CID_File_read_line
static int file_line_sync(int fd);
#endif

// A write lands where the program has read to, past what File.read_line
// buffered (file_line_sync).
static void file_write_fill(IoWork* w, int at_offset) {
  int fd = (int)w->hand;
  ssize_t n = 0;
#ifdef CID_File_read_line
  w->code = (u32)file_line_sync(fd);
  if (w->code != 0) {
    return;
  }
#endif
  for (uint64_t at = 0; n >= 0 && at < w->size; at += (uint64_t)n) {
    do {
      n = at_offset ? pwrite(fd, w->data + at, w->size - at, (off_t)(w->made + at))
                    : write(fd, w->data + at, w->size - at);
    } while (n < 0 && errno == EINTR);
    // no progress would retry forever (#1445)
    if (n == 0) {
      w->code = EIO;
      return;
    }
  }
  io_sys_end(w, n);
}

static void file_write_call(IoWork* w) {
  file_write_fill(w, 0);
}

static Term file_write_pack(Env e, IoWork* w) {
  Term r = io_res(e, w, term_pak(CID_Unit, 0));
  free(w->data);
  return io_tup(e, io_hand(w->hand), r);
}

#ifdef CID_File_write

Term file_write_run(Env e, Term* f, IoWork* w) {
  w->hand = (intptr_t)io_hand_v(f[0]);
  w->data = io_cstr(e, f[1], &w->size);
  io_sync();
  return io_work(w, file_write_call, file_write_pack);
}

static void __attribute__((constructor)) file_write_use(void) {
  io_eff(CID_File_write, file_write_run);
}

#endif

#ifdef CID_File_write_bytes

// A value past 255 fails with EINVAL before any byte is written.
Term file_write_bytes_run(Env e, Term* f, IoWork* w) {
  w->hand = (intptr_t)io_hand_v(f[0]);
  w->data = io_cbuf(e, f[1], &w->size, CID_Con);
  w->code = w->data == NULL ? EINVAL : 0;
  if (w->code) {
    return file_write_pack(e, w);
  }
  io_sync();
  return io_work(w, file_write_call, file_write_pack);
}

static void __attribute__((constructor)) file_write_bytes_use(void) {
  io_eff(CID_File_write_bytes, file_write_bytes_run);
}

#endif

#ifdef CID_File_write_at

static void file_write_at_call(IoWork* w) {
  file_write_fill(w, 1);
}

Term file_write_at_run(Env e, Term* f, IoWork* w) {
  w->hand = (intptr_t)io_hand_v(f[0]);
  w->made = (intptr_t)f[1];
  w->data = io_cbuf(e, f[2], &w->size, CID_Con);
  int flags = fcntl((int)w->hand, F_GETFL);
  w->code = w->data == NULL || (flags >= 0 && (flags & O_APPEND)) ? EINVAL : 0;
  if (w->code) {
    return file_write_pack(e, w);
  }
  io_sync();
  return io_work(w, file_write_at_call, file_write_pack);
}

static void __attribute__((constructor)) file_write_at_use(void) {
  io_eff(CID_File_write_at, file_write_at_run);
}

#endif


// Main
// ====

int main(int argc, char** argv) {
  long   thr = cpu_count();
  int    gpu = -1;
  u64    mem = 0;
  char*  env = strdup(getenv("BENDRTS") != NULL ? getenv("BENDRTS") : "");
  char** rts = malloc((argc + strlen(env) + 1) * sizeof(char*));
  int    nr  = 0;
  bool   in  = false;
  for (char* w = strtok(env, " \t\n"); w != NULL; w = strtok(NULL, " \t\n")) {
    rts[nr++] = w;
  }
  rts[nr++] = NULL;
  io_argv = argv;
  io_argc = argc > 0;
  for (int i = 1; i < argc; i += 1) {
    char* a = argv[i];
    if (!strcmp(a, "--RTS")) {
      for (i += 1; i < argc; i += 1) {
        io_argv[io_argc++] = argv[i];
      }
    } else if (!strcmp(a, "+RTS") || !strcmp(a, "-RTS")) {
      in        = a[0] == '+';
      rts[nr++] = NULL;
    } else if (in) {
      rts[nr++] = a;
    } else {
      io_argv[io_argc++] = a;
    }
  }
  for (int i = 0; i < nr; i += 1) {
    const char* a = rts[i];
    const char* v = i + 1 < nr && rts[i + 1] != NULL ? rts[i + 1] : "";
    char*       end;
    if (a == NULL) {
      continue;
    } else if (!strcmp(a, "--help")) {
      printf(CLI_HELP, argv[0]);
      return 0;
    } else if (!strcmp(a, "--gpu-build")) {
      if (gpu_probe() == NULL && !gpu_make(gpu_path())) {
        fprintf(stderr, "bend: cannot write %s\n", gpu_path());
        return 1;
      }
      return 0;
    } else if (!strcmp(a, "--threads")) {
      thr = strtol(v, NULL, 10);
      if (thr < 1 || v[strspn(v, "0123456789")] != 0) {
        err_fail("expected a thread count of 1 or more after --threads");
      }
      i += 1;
    } else if (!strcmp(a, "--gpu")) {
      double n   = strtod(v, &end);
      u64    mul = !strcmp(end, "GB") ? 1ull << 30
        : !strcmp(end, "MB") ? 1ull << 20 : 0;
      mem = (u64)(n * (double)mul);
      if (!strcmp(v, "off")) {
        gpu = 0;
      } else if (!strcmp(v, "on")
        || (mem >= 16384 && end == v + strspn(v, "0123456789."))) {
        gpu = 1;
      } else {
        err_fail("expected on, off or a size like 4GB after --gpu");
      }
      i += 1;
    } else {
      fprintf(stderr, "bend: unknown runtime option %s\n", a);
      return 1;
    }
  }
  const char* why = gpu != 0 && BANGS != 0 ? gpu_probe() : "";
  if (gpu == 1 && BANGS != 0 && why != NULL) {
    err_fail(why);
  }
  io_loop(corpus_setup(why == NULL, thr, mem));
  io_sync();
  return 0;
}

#endif
