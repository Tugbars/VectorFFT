/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/**
 * @file vfft.h
 * @brief The VectorFFT public API: eight functions.
 *
 *   vfft_create         commit a configuration to one plan
 *   vfft_execute        run an INTERLEAVED plan
 *   vfft_execute_split  run a SPLIT plan
 *   vfft_destroy        free a plan
 *   vfft_malloc         memory at the alignment the plans were measured on
 *   vfft_free           release it
 *   vfft_info           a plan's facts, or the library's
 *   vfft_error          why the last create or execute on this thread was refused
 *
 * A cell is served natively or refused: vfft_create() returns NULL and
 * vfft_error() says why. Nothing converts a layout, reorders a spectrum or
 * falls back silently. A create plans by formulas and measures nothing (the
 * estimate), unless VFFT_FLAG_PATIENT or VFFT_FLAG_RECALIBRATE asks for the
 * measuring planner, which also plans every SPLIT request: such a create
 * serves the cell from wisdom, or measures its candidates and saves the winner
 * before it returns. execute is pure (no allocation, no measurement, no
 * decision). Which transforms are served: the User Guide,
 * how-to-use/VectorFFT-Guide.html, chapters 6 to 8 and 18.
 */
#ifndef VFFT_H
#define VFFT_H

#include <stddef.h>

/* VFFT_API marks the functions of the public headers: a shared library (CMake: -DVFFT_BUILD_SHARED=ON) exports
 * them and nothing else. A program that links the shared library is compiled with VFFT_SHARED, which the CMake
 * package and the pkg-config file set; with the static archive, VFFT_API is empty. */
#ifndef VFFT_API
#if defined(VFFT_SHARED_BUILD) && defined(_WIN32)
#define VFFT_API __declspec(dllexport)
#elif defined(VFFT_SHARED_BUILD)
#define VFFT_API __attribute__((visibility("default")))
#elif defined(VFFT_SHARED) && defined(_WIN32)
#define VFFT_API __declspec(dllimport)
#else
#define VFFT_API
#endif
#endif

#ifdef __cplusplus
extern "C"
{
#endif

  /* ── the axes of a configuration ─────────────────────────────────────── */

  /**
   * @brief The transform. Every backward direction is the unnormalized
   *        inverse: a roundtrip returns the input times the stated scale.
   *
   * - VFFT_C2C: X[k] = sum x[n] e^(-2 pi i n k / N); backward the conjugate
   *   sum; scale N.
   * - VFFT_R2C: real input, the half spectrum X[0..N/2] out (N/2 + 1 bins).
   * - VFFT_C2R: the half spectrum in, real output; backward of R2C, scale N.
   *   The imaginary parts of bin 0 and, at an even N, bin N/2 are outside the
   *   contract.
   * At rank 2 and above the data is row-major, the last axis contiguous, and
   * the real transforms halve the last axis (N_last/2 + 1 bins). VFFT_C2C,
   * VFFT_R2C and VFFT_C2R are served at ranks 1 to 7.
   *
   * Real-to-real, 1D only, N reals in and out, unnormalized. SERVED, each at
   * any N from its shortest length up, one transform per plan (howmany = 1),
   * either placement, any nthreads:
   * - VFFT_DCT1: Y[k] = x[0] + (-1)^k x[N-1] + 2 sum_{n=1..N-2} x[n] cos(pi n k / (N-1));
   *   self-inverse, scale 2(N-1). N of 2 or more.
   * - VFFT_DST1: Y[k] = 2 sum x[n] sin(pi (n+1)(k+1) / (N+1)); self-inverse, scale 2(N+1).
   *   N of 1 or more.
   * - VFFT_DST2: Y[k] = 2 sum x[n] sin(pi (k+1)(2n+1) / 2N); inverse DST-III, scale 2N.
   *   N of 1 or more.
   * - VFFT_DST3: Y[k] = (-1)^k X[N-1] + 2 sum_{n<=N-2} X[n] sin(pi (n+1)(2k+1) / 2N);
   *   inverse DST-II, scale 2N. N of 1 or more.
   * - VFFT_DCT2: Y[k] = 2 sum x[n] cos(pi k (2n+1) / 2N); inverse DCT-III, scale 2N.
   *   N of 1 or more.
   * - VFFT_DCT3: Y[k] = X[0] + 2 sum_{n>=1} X[n] cos(pi n (2k+1) / 2N); inverse DCT-II,
   *   scale 2N. N of 1 or more.
   * - VFFT_DCT4: Y[k] = 2 sum x[n] cos(pi (2k+1)(2n+1) / 4N); self-inverse, scale 2N.
   *   N of 1 or more.
   * - VFFT_DST4: Y[k] = 2 sum x[n] sin(pi (2k+1)(2n+1) / 4N); self-inverse, scale 2N.
   *   N of 1 or more.
   * NOT SERVED in this version (vfft_create refuses it, the enum stays for
   * the contract):
   * - VFFT_DHT: H[k] = sum x[n] (cos(2 pi n k / N) + sin(2 pi n k / N)); self-inverse, scale N.
   * VFFT_BACKWARD runs the inverse named above. Real-to-real plans take no
   * layout, order or batch geometry: those fields are ignored for them.
   */
  typedef enum
  {
    VFFT_C2C = 0,
    VFFT_R2C,
    VFFT_C2R,
    VFFT_DCT1,
    VFFT_DCT2,
    VFFT_DCT3,
    VFFT_DCT4,
    VFFT_DST1,
    VFFT_DST2,
    VFFT_DST3,
    VFFT_DST4,
    VFFT_DHT
  } vfft_transform_t;

  /** @brief How complex data is stored. */
  typedef enum
  {
    VFFT_LAYOUT_INTERLEAVED = 0, /**< one array of adjacent (re, im) pairs: vfft_execute() */
    VFFT_LAYOUT_SPLIT = 1        /**< separate re[] and im[] planes: vfft_execute_split() */
  } vfft_layout_t;

  /** @brief Whether the output overwrites the input. */
  typedef enum
  {
    VFFT_PLACEMENT_OUT = 0, /**< separate input and output buffers */
    VFFT_PLACEMENT_IN = 1   /**< one buffer: out == in */
  } vfft_placement_t;

  /** @brief The order of the output bins. */
  typedef enum
  {
    VFFT_ORDER_NATURAL = 0,  /**< bin k at position k */
    VFFT_ORDER_SCRAMBLED = 1 /**< the engine's own permutation, faster where served;
                                  decodable only by the backward of the same plan */
  } vfft_order_t;

  /**
   * @brief Where the K transforms of a batch sit (howmany > 1; at K == 1
   *        the geometries are the same addressing).
   *
   * - VFFT_BATCH_CONTIGUOUS: element e of transform t at z[2 (t N + e)], each
   *   transform a block of its own, one after another.
   * - VFFT_BATCH_LANE_MAJOR: element e of transform t at z[2 (e K + t)], the
   *   transforms side by side, sample by sample. Real data: x[e K + t], bins
   *   z[2 (f K + t)].
   * - VFFT_BATCH_DEFAULT: contiguous for C2C, lane-major for R2C and C2R and
   *   for a SPLIT batch (a split 1D C2C batch takes either geometry when named).
   * A batch of rank 2 is contiguous planes by default, or lane-major when named
   * (C2C; R2C and C2R at N1, N2 >= 2): element (r, c) of
   * transform t at z[2 ((r N2 + c) K + t)]. A batch of rank 3 is contiguous volumes by
   * default, or lane-major when named (C2C; R2C and C2R at N1, N2, N3 >= 2):
   * element (i, j, k) of transform t at
   * z[2 ((i N2 N3 + j N3 + k) K + t)], real data x[(i N2 N3 + j N3 + k) K + t],
   * bins z[2 ((i N2 H + j H + f) K + t)] with H = N3/2 + 1. A batch of rank 4 to 7
   * is contiguous transforms by default, each a block of its own, one after another
   * (C2C: N1 N2 .. Nr points; R2C and C2R: N1 .. Nr reals, and
   * N1 .. N(r-1) H bins with H = Nr/2 + 1), or lane-major when named (C2C; R2C and
   * C2R at every extent >= 2): the element at
   * row-major position e of transform t at z[2 (e K + t)], real data x[e K + t],
   * bin b at z[2 (b K + t)]. The buffer of a real batch in place is described at
   * vfft_execute().
   */
  typedef enum
  {
    VFFT_BATCH_DEFAULT = 0,
    VFFT_BATCH_CONTIGUOUS = 1,
    VFFT_BATCH_LANE_MAJOR = 2
  } vfft_batch_t;

  /** @brief The direction. VFFT_BACKWARD is the unnormalized inverse. */
  typedef enum
  {
    VFFT_FORWARD = 0,
    VFFT_BACKWARD = 1
  } vfft_dir_t;

  /** @brief vfft_config_t.flags: the planner's policy and the plan's permissions. */
  enum
  {
    VFFT_FLAG_PATIENT = 1u << 0,       /**< plan by measuring: the winner from wisdom, or on a
                                            wisdom miss the wide sweep, whose winner is saved.
                                            The SPLIT layout plans this way without the flag
                                            too, and vfftf_create() without VFFT_FLAG_ESTIMATE */
    VFFT_FLAG_EXHAUSTIVE = 1u << 1,    /**< not served: vfft_create() refuses it */
    VFFT_FLAG_RECALIBRATE = 1u << 2,   /**< plan by measuring, and measure this cell again, even
                                            on a wisdom hit or after this process measured it;
                                            the winner is saved */
    VFFT_FLAG_DESTROY_INPUT = 1u << 3, /**< an out-of-place plan may overwrite its input
                                            (a VFFT_C2R plan's default) */
    VFFT_FLAG_OWN_PITCH = 1u << 4,     /**< the plan may choose its row pitch (an in-place
                                            INTERLEAVED 2D or 3D real plan);
                                            the caller reads it with vfft_info() */
    VFFT_FLAG_VERBOSE = 1u << 5,       /**< print refusals and warnings to stderr as well
                                            (a create that opens a wisdom store or measures
                                            prints its [wisdom2] and [measure] lines whatever
                                            the flags: the User Guide, Section 11.4) */
    VFFT_FLAG_ESTIMATE = 1u << 6       /**< names the default of vfft_create() for every request
                                            but a SPLIT one: plan by formulas from the lengths,
                                            the thread and batch count, and this machine's
                                            caches and vector width. Nothing is measured at
                                            create, no wisdom is read or written, and wisdom_dir
                                            is not opened. It plans every transform that the
                                            INTERLEAVED layout serves, and VFFT_DCT1 to
                                            VFFT_DCT4 and VFFT_DST1 to VFFT_DST4 through the
                                            transforms inside them. The environment variables
                                            that steer a plan (VFFT_IL2D_WL, ...) are not read.
                                            vfft_create() refuses the flag on a SPLIT request,
                                            and with VFFT_FLAG_PATIENT or VFFT_FLAG_RECALIBRATE.
                                            vfftf_create() takes it for one 1D transform on one
                                            thread */,
    VFFT_FLAG_PRESERVE_INPUT = 1u << 7 /**< an out-of-place VFFT_C2R plan keeps its input,
                                            which it otherwise may overwrite; the other
                                            transforms keep theirs anyway, and in place the
                                            input is the output. vfft_create() refuses it
                                            beside VFFT_FLAG_DESTROY_INPUT */
  };

  /* ── the configuration ──────────────────────────────────────────────── */

  /**
   * @brief The data contract vfft_create() commits to.
   *
   * A zeroed struct with n[0] set is one 1D C2C transform of n[0] points,
   * interleaved, out of place, natural order, one thread, planned by formulas.
   * Zero the whole struct before you set its fields (vfft_config_t c = {0};).
   * The words of `reserved` are room for the fields of later versions: a later
   * library gives one of them a meaning, and zero is the value at which it
   * changes nothing, so a program compiled against this header runs on that
   * library as it is. vfft_create() refuses a configuration whose reserved
   * words are not zero.
   */
  typedef struct
  {
    vfft_transform_t transform;
    int rank;                   /**< 0 or 1 = 1D; 2 to 7 (real-to-real: 1D only) */
    int n[7];                   /**< the extents; the last axis is contiguous. At rank 2 to 7 an extent
                                     may be 1 (interleaved data, natural order): the transform is that
                                     of the shape without it. Not the last extent of R2C or C2R, and
                                     not every extent at once. */
    size_t howmany;             /**< the batch count K; 0 or 1 = one transform */
    vfft_layout_t layout;
    vfft_placement_t placement;
    vfft_order_t order;
    vfft_batch_t batch;
    int nthreads;               /**< the threads the plan runs on, the caller's included;
                                     0 or 1 = one. Every threaded decision is made at
                                     this count, by formulas or by measuring. */
    unsigned flags;             /**< VFFT_FLAG_* */
    const char *wisdom_dir;     /**< the measuring planner's store (the estimate opens none):
                                     a wisdom store directory; NULL = the library's own: the
                                     directory VFFT_WISDOM_DIR names, else this CPU's folder
                                     in the library's wisdom folder (a shared library looks
                                     for a folder named wisdom beside its own file first,
                                     then at the path compiled in when it was built). ""
                                     is refused. A directory that is missing or cannot be
                                     written does not fail the create: the winner is kept
                                     for this process only, and one [wisdom2] line on
                                     stderr says so */
    size_t reserved[6];         /**< zero: the room for later versions */
  } vfft_config_t;

  /* ── create, execute, destroy ───────────────────────────────────────── */

  typedef struct vfft_plan_s *vfft_plan; /**< opaque, execute-ready */

  /**
   * @brief Commit a configuration to one plan.
   *
   * Validates the contract and plans the cell, then builds the plan: kernels,
   * tables, scratch and threads are bound here. The cell is planned by formulas,
   * with nothing measured or saved; with VFFT_FLAG_PATIENT or
   * VFFT_FLAG_RECALIBRATE, and for a SPLIT request, it is served from wisdom, or
   * its candidates are measured on a miss (seconds at a small cell, minutes at
   * the largest) and the winner is saved. The plan owns what it allocated.
   * Creates take turns on one lock and may run beside executes. A create
   * leaves flush-to-zero and denormals-are-zero enabled on the calling thread,
   * the mode every kernel runs in.
   *
   * @return The plan, or NULL: vfft_error() says why.
   */
  VFFT_API vfft_plan vfft_create(const vfft_config_t *config);

  /**
   * @brief Run an INTERLEAVED plan.
   *
   * C2C: in and out are complex pairs. R2C: in is reals, out the half
   * spectrum; VFFT_FORWARD only. C2R: in is the half spectrum, out reals;
   * VFFT_BACKWARD only. Real-to-real: reals in and out. In place, out == in;
   * an in-place real plane holds 2 (N/2 + 1) doubles per transform (rank 2 to 7:
   * every row padded to 2 (N_last/2 + 1) doubles, a contiguous batch one such
   * padded transform after another; a lane-major real batch: 2 (N/2 + 1) K
   * doubles; a lane-major 2D real batch: N1 blocks of 2 (N2/2 + 1) K doubles; a
   * lane-major real batch of rank 3 to 7: rows of 2 (N_last/2 + 1) K doubles), the reals
   * first and the
   * bins over them, and vfft_info() gives its size. Out of place, a C2R plan
   * may overwrite in (created with VFFT_FLAG_PRESERVE_INPUT it does not), and
   * every other plan leaves in as it was (created with VFFT_FLAG_DESTROY_INPUT
   * it may overwrite it). A SPLIT plan is refused here.
   * Safe to call concurrently on different plans; a plan runs one execute at
   * a time. A call that runs on the plan's worker threads pins the calling
   * thread to the core the pool left to it, from its first fork-join to the
   * end of the call, and puts the thread's affinity back; a call the plan runs
   * serially leaves the thread alone, and a thread whose affinity does not hold
   * that core stays where it is.
   *
   * @return 0 when the plan ran; -1 when the call was refused: nothing was
   *         computed or written, and vfft_error() says why.
   */
  VFFT_API int vfft_execute(vfft_plan p, vfft_dir_t dir, void *in, void *out);

  /**
   * @brief Run a SPLIT plan: separate re and im planes.
   *
   * C2C, the one transform the split layout serves: all four planes (in
   * place: out_re == in_re, out_im == in_im). An INTERLEAVED plan is
   * refused here.
   *
   * @return 0 when the plan ran; -1 when the call was refused: nothing was
   *         computed or written, and vfft_error() says why.
   */
  VFFT_API int vfft_execute_split(vfft_plan p, vfft_dir_t dir,
                         const double *in_re, const double *in_im,
                         double *out_re, double *out_im);

  /** @brief Free a plan and everything it allocated. NULL is accepted. */
  VFFT_API void vfft_destroy(vfft_plan p);

  /* ── memory ─────────────────────────────────────────────────────────── */

  /**
   * @brief Allocate a buffer at the alignment every plan was measured on
   *        (vfft_info().alignment bytes). Uninitialised; release with
   *        vfft_free() only. NULL when memory runs out, or on a CPU that
   *        lacks an instruction set this build was compiled for.
   */
  VFFT_API void *vfft_malloc(size_t bytes);
  /** @brief Release a vfft_malloc() block. NULL is accepted. */
  VFFT_API void vfft_free(void *ptr);

  /* ── facts ──────────────────────────────────────────────────────────── */

  /** @brief What vfft_info() reports. */
  typedef struct
  {
    const char *version;  /**< "MAJOR.MINOR.PATCH" */
    size_t alignment;     /**< bytes: vfft_malloc()'s, and the buffers the plans were measured on */
    int cores;            /**< the performance cores this process may use: a hybrid CPU's P-cores,
                               every physical core otherwise; the nthreads that runs a plan on all of them */
    const char *route;    /**< the engine the plan committed to; "-" when it has no single name */
    int nthreads;         /**< the threads the plan runs on */
    size_t in_doubles;    /**< what execute reads, in doubles; per plane for a SPLIT plan */
    size_t out_doubles;   /**< what execute writes, in doubles; per plane for a SPLIT plan */
    size_t stride;        /**< a batch: element e of transform t at e * stride + t (complex
                               elements interleaved, doubles in a split plane); an in-place
                               real plan of rank 2 to 7: the doubles from one row to the
                               next. The tight value unless VFFT_FLAG_OWN_PITCH let the plan
                               choose; read it, never compute it. */
    size_t reserved[8];   /**< zero: the room for the facts of later versions */
  } vfft_info_t;

  /**
   * @brief Fill a plan's facts; with p == NULL, the library's facts only.
   * @return 0, or -1 when out is NULL or the CPU lacks an instruction set
   *         this build was compiled for (vfft_error() says which).
   */
  VFFT_API int vfft_info(vfft_plan p, vfft_info_t *out);

  /**
   * @brief Why the last vfft_create() or vfft_execute() on this thread was
   *        refused: read it when a create returns NULL or an execute -1.
   *        Static storage, "" when nothing was refused since the thread's
   *        last create (a call that runs leaves it as it was).
   */
  VFFT_API const char *vfft_error(void);

#ifdef __cplusplus
}
#endif
#endif /* VFFT_H */
