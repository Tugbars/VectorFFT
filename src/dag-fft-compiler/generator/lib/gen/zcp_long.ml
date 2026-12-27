(* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın *)
(* zcp_long.ml - the kernels of the two passes in which the longest transforms run,
 * and the longest batches of transforms side by side. AVX2, for doubles and for floats
 * (Zcp_ir.target).
 *
 * THE TWO PASSES. A transform of N = n1 n2 points goes over the memory twice:
 *
 *   pass 1   the n1 points of a column stand n2 elements apart in the input. The
 *            transforms of the columns go to the middle plane.
 *   pass 2   the n2 points that belong to one k1 come out of the middle plane. Each is
 *            multiplied by W_N^(k1 j), and their transform goes to the output.
 *
 * THE TWO STEPS OF A PASS. A pass takes 64 A points, A = 4 .. 64, and 16 columns or
 * more at one time, in a buffer that is meant for the L2:
 *
 *   step A   for each of the 64 groups its A points, which stand 64 apart: out of the
 *            memory into the buffer. Its stages: 4, 8, 4 4, 8 4 or 4 4 4
 *   step B   for each of the A results the 64 groups: out of the buffer into the
 *            memory. Its stages: 4 4 4
 *
 * So a pass reads the memory once and writes it once. The stages inside a step run in a
 * second buffer, which is meant for the L1.
 *
 * THE LINES. Between the first load and the last store 4 complex numbers stand in one
 * line of 64 bytes: their real parts and then their imaginary parts, in the order
 * 0, 2, 1, 3. The first load makes this order and the last store undoes it with
 * shuffles within the 16-byte lanes; the butterflies need no shuffles. Of floats a line
 * holds 8, in the order 0, 1, 4, 5, 2, 3, 6, 7, and a kernel takes twice as many columns.
 *
 * THE BACKWARD TRANSFORM is the forward one with the real and the imaginary parts
 * exchanged at both ends. Step A of pass 1 does it in its loads and step B of pass 2 in
 * its stores, at no cost, so the two steps between them serve both directions.
 *
 * THE TEXT. A kernel of this module is a template in C: loops over small butterflies,
 * and not a list of operations (Zcp_ir). The module chooses the pieces of C that a
 * kernel needs. The sizes are constant arguments of inline functions, so the kernels of
 * one kind differ in their calls only, and the order of the operations is the
 * compiler's; one butterfly orders its last additions so that it needs one register less
 * (radix4_twiddled). The templates are written for doubles, with LANES for the number of
 * values in a line, and [for_target] makes the text for the element type. What counts in
 * these passes is the way of the data through the caches, and the loops show it.
 *
 * The engine, src/core/il/rank1/zcp_long.h, cuts the work and chooses where the middle
 * plane stands. The kernels get distances and know nothing of it. *)

(* --- pieces of C -------------------------------------------------------------------- *)

(* a function of the C text, or a type *)
type piece =
  { name : string (* what a text that needs the piece contains *)
  ; text : string (* the definition *)
  }

let piece name text = { name; text }

(* the text of a template for the element type of the kernels *)
let for_target (template : string) : string =
  let spell text (a, b) = Kernel_header.replace_all text a b in
  let text = spell template ("LANES", string_of_int (Zcp_ir.lanes ())) in
  if Zcp_ir.single ()
  then
    List.fold_left
      spell
      text
      [ "__m256d", "__m256"
      ; "__m128d", "__m128"
      ; "_pd(", "_ps("
      ; "castpd128_pd256(", "castps128_ps256("
      ; "_sd(", "_ss("
      ; "double", "float"
      ]
  else text
;;

(* The pieces that [code] uses, directly or through another piece. A piece stands behind
   those that it uses itself. *)
let used_pieces (library : piece list) (code : string) : string =
  let uses text name =
    List.exists
      (fun before -> Kernel_header.find_from text 0 (before ^ name) >= 0)
      [ " "; "("; "\n" ]
  in
  List.fold_right
    (fun piece text -> if uses text piece.name then piece.text ^ "\n" ^ text else text)
    library
    code
;;

let arithmetic : piece list =
  [ piece
      "split_t"
      {|/* LANES complex numbers */
typedef struct
{
    __m256d re, im;
} split_t;
|}
  ; piece
      "load_line("
      {|/* a line: LANES real parts, then the LANES imaginary parts */
INLINE split_t load_line(const void *p)
{
    const split_t a = { _mm256_loadu_pd((const double *)p), _mm256_loadu_pd((const double *)p + LANES) };
    return a;
}
|}
  ; piece
      "store_line("
      {|INLINE void store_line(void *p, split_t a)
{
    _mm256_storeu_pd((double *)p, a.re);
    _mm256_storeu_pd((double *)p + LANES, a.im);
}
|}
  ; piece
      "load_number("
      {|/* one complex number, in all lanes */
INLINE split_t load_number(const double *p)
{
    const split_t a = { _mm256_broadcast_sd(p), _mm256_broadcast_sd(p + 1) };
    return a;
}
|}
  ; piece
      "add("
      {|INLINE split_t add(split_t a, split_t b)
{
    const split_t c = { _mm256_add_pd(a.re, b.re), _mm256_add_pd(a.im, b.im) };
    return c;
}
|}
  ; piece
      "subtract("
      {|INLINE split_t subtract(split_t a, split_t b)
{
    const split_t c = { _mm256_sub_pd(a.re, b.re), _mm256_sub_pd(a.im, b.im) };
    return c;
}
|}
  ; piece
      "add_fused("
      {|/* a + b as a multiply-add by one */
INLINE split_t add_fused(split_t a, split_t b)
{
    const __m256d one = K_one;
    const split_t c = { _mm256_fmadd_pd(b.re, one, a.re), _mm256_fmadd_pd(b.im, one, a.im) };
    return c;
}
|}
  ; piece
      "subtract_fused("
      {|/* a - b as a multiply-add by one */
INLINE split_t subtract_fused(split_t a, split_t b)
{
    const __m256d one = K_one;
    const split_t c = { _mm256_fnmadd_pd(b.re, one, a.re), _mm256_fnmadd_pd(b.im, one, a.im) };
    return c;
}
|}
  ; piece
      "multiply("
      {|/* w x */
INLINE split_t multiply(split_t x, split_t w)
{
    const split_t c = { _mm256_fnmadd_pd(x.im, w.im, _mm256_mul_pd(x.re, w.re)),
                        _mm256_fmadd_pd(x.re, w.im, _mm256_mul_pd(x.im, w.re)) };
    return c;
}
|}
  ; piece
      "multiply_add("
      {|/* u + w x */
INLINE split_t multiply_add(split_t u, split_t x, split_t w)
{
    const split_t c = { _mm256_fnmadd_pd(x.im, w.im, _mm256_fmadd_pd(x.re, w.re, u.re)),
                        _mm256_fmadd_pd(x.re, w.im, _mm256_fmadd_pd(x.im, w.re, u.im)) };
    return c;
}
|}
  ; piece
      "other_sign("
      {|/* 2 u - sum: this is u - w x where sum is u + w x */
INLINE split_t other_sign(split_t u, split_t sum)
{
    const split_t c = { _mm256_fmsub_pd(K_two, u.re, sum.re),
                        _mm256_fmsub_pd(K_two, u.im, sum.im) };
    return c;
}
|}
  ; piece
      "subtract_i("
      {|/* a - i b */
INLINE split_t subtract_i(split_t a, split_t b)
{
    const split_t c = { _mm256_add_pd(a.re, b.im), _mm256_sub_pd(a.im, b.re) };
    return c;
}
|}
  ; piece
      "add_i("
      {|/* a + i b */
INLINE split_t add_i(split_t a, split_t b)
{
    const split_t c = { _mm256_sub_pd(a.re, b.im), _mm256_add_pd(a.im, b.re) };
    return c;
}
|}
  ; piece
      "radix4("
      {|/* A butterfly of radix 4 without twiddles. It consists of additions only: one half of
 * them runs as multiply-adds, on the ports that would have nothing to do. */
INLINE void radix4(split_t y[4], split_t x0, split_t x1, split_t x2, split_t x3)
{
    const split_t a = add_fused(x0, x2), b = subtract_fused(x0, x2);
    const split_t p = add_fused(x1, x3), q = subtract_fused(x1, x3);
    y[0] = add(a, p);
    y[2] = subtract(a, p);
    y[1] = subtract_i(b, q);
    y[3] = add_i(b, q);
}
|}
  ; piece
      "radix4_twiddled("
      {|/* A butterfly of radix 4 with its legs 1, 2, 3 multiplied by w1, w2, w3. In front of the last
 * additions a, b, p and q take 8 registers, the twiddles and K_two 7. One is left, so they go part
 * by part: a sum, and then the difference, whose result can take the place of an operand. GCC
 * copies fewer registers when the imaginary parts of a and p come first. */
INLINE void radix4_twiddled(split_t y[4], split_t x0, split_t x1, split_t x2, split_t x3,
                            split_t w1, split_t w2, split_t w3)
{
    const split_t a = multiply_add(x0, x2, w2), b = other_sign(x0, a);
    const split_t u = multiply(x1, w1), p = multiply_add(u, x3, w3), q = other_sign(u, p);
    /* a + p and a - p */
    y[0].im = _mm256_add_pd(a.im, p.im);
    y[2].im = _mm256_sub_pd(a.im, p.im);
    y[0].re = _mm256_add_pd(a.re, p.re);
    y[2].re = _mm256_sub_pd(a.re, p.re);
    /* b - i q and b + i q */
    y[1].re = _mm256_add_pd(b.re, q.im);
    y[3].re = _mm256_sub_pd(b.re, q.im);
    y[1].im = _mm256_sub_pd(b.im, q.re);
    y[3].im = _mm256_add_pd(b.im, q.re);
}
|}
  ; piece
      "radix8_from_halves("
      {|/* a butterfly of radix 8 from the transforms of its even and of its odd legs */
INLINE void radix8_from_halves(split_t y[8], const split_t even[4], const split_t odd[4])
{
    y[0] = add(even[0], odd[0]);
    y[4] = subtract(even[0], odd[0]);
    y[2] = subtract_i(even[2], odd[2]);
    y[6] = add_i(even[2], odd[2]);
    {
        const __m256d sum = _mm256_add_pd(odd[1].re, odd[1].im);
        const __m256d difference = _mm256_sub_pd(odd[1].im, odd[1].re);
        y[1].re = _mm256_fmadd_pd(K_sqrt_half, sum, even[1].re);
        y[1].im = _mm256_fmadd_pd(K_sqrt_half, difference, even[1].im);
        y[5].re = _mm256_fnmadd_pd(K_sqrt_half, sum, even[1].re);
        y[5].im = _mm256_fnmadd_pd(K_sqrt_half, difference, even[1].im);
    }
    {
        const __m256d sum = _mm256_add_pd(odd[3].re, odd[3].im);
        const __m256d difference = _mm256_sub_pd(odd[3].im, odd[3].re);
        y[3].re = _mm256_fmadd_pd(K_sqrt_half, difference, even[3].re);
        y[3].im = _mm256_fnmadd_pd(K_sqrt_half, sum, even[3].im);
        y[7].re = _mm256_fnmadd_pd(K_sqrt_half, difference, even[3].re);
        y[7].im = _mm256_fmadd_pd(K_sqrt_half, sum, even[3].im);
    }
}
|}
  ]
;;

(* --- the prefetches ----------------------------------------------------------------- *)

let prefetches : piece list =
  [ piece
      "prefetch("
      {|/* where the prefetches of a function take the lines */
enum { NOWHERE, TO_L2, TO_L1 };

/* The prefetches of a butterfly come after its loads: the lines that are done with are then the
 * older ones of their set and leave the cache first. By name and volatile, because a compiler
 * moves the prefetches of the intrinsic to the top of an unrolled loop. */
INLINE void prefetch(const int target, const char *p)
{
    if (target == TO_L2) __asm__ __volatile__("prefetcht1 %0" : : "m"(*p));
    if (target == TO_L1) __asm__ __volatile__("prefetchnta %0" : : "m"(*p));
}
|}
  ; piece
      "distance("
      {|/* From a line that is read in butterfly b to the one that its prefetch asks for. */
INLINE ptrdiff_t distance(const int target, const int b, const int butterflies,
                          const ptrdiff_t leg, const ptrdiff_t ahead, const int lead)
{
    if (target != TO_L1) return ahead;
    return b + lead < butterflies ? lead * leg : (lead - butterflies) * leg + ahead;
}
|}
  ]
;;

(* --- step A: the first stage -------------------------------------------------------- *)

let load_input (direction : Zcp_stage.direction) : piece =
  (* the shuffles that give the first and the second numbers of the values *)
  let first, second = if Zcp_ir.single () then "EVEN", "ODD" else "UNLO", "UNHI" in
  let re, im, note =
    match direction with
    | Forward -> first, second, ""
    | Backward -> second, first, ", their real and imaginary parts exchanged"
  in
  piece
    "load_input("
    (Printf.sprintf
       {|/* LANES interleaved numbers of the input%s */
INLINE split_t load_input(const char *p)
{
    const __m256d a = _mm256_loadu_pd((const double *)p);
    const __m256d b = _mm256_loadu_pd((const double *)(p + 32));
    const split_t c = { %s(a, b), %s(a, b) };
    return c;
}
|}
       note
       re
       im)
;;

let first_stage_of_pass1 radix : piece =
  piece
    "first_stage("
    (if radix = 4
     then
       {|/* the first stage: the rows of the input, through butterflies of radix 4 without twiddles */
INLINE void first_stage(const int points, const int radix, const int lines, const int target,
                        const char *in, const size_t leg, char *out, const size_t row,
                        const ptrdiff_t ahead, const int lead)
{
    const int butterflies = points / radix;
    const size_t span = (size_t)butterflies * leg; /* from a leg of a butterfly to the next one */
    for (int b = 0; b < butterflies; b++) {
        const char *x0 = in + (size_t)b * leg;
        char *y = out + (size_t)(radix * b) * row;
        const ptrdiff_t next = distance(target, b, butterflies, (ptrdiff_t)leg, ahead, lead);
        const char *x1 = x0 + span, *x2 = x1 + span, *x3 = x2 + span;
        for (int l = 0; l < lines; l++) {
            split_t z[4];
            radix4(z, load_input(x0 + 64 * l), load_input(x1 + 64 * l), load_input(x2 + 64 * l),
                   load_input(x3 + 64 * l));
            store_line(y + 64 * l, z[0]);
            store_line(y + row + 64 * l, z[1]);
            store_line(y + 2 * row + 64 * l, z[2]);
            store_line(y + 3 * row + 64 * l, z[3]);
            prefetch(target, x0 + next + 64 * l);
            prefetch(target, x1 + next + 64 * l);
            prefetch(target, x2 + next + 64 * l);
            prefetch(target, x3 + next + 64 * l);
        }
    }
}
|}
     else
       {|/* the first stage: the rows of the input, through butterflies of radix 8 without twiddles */
INLINE void first_stage(const int points, const int radix, const int lines, const int target,
                        const char *in, const size_t leg, char *out, const size_t row,
                        const ptrdiff_t ahead, const int lead)
{
    const int butterflies = points / radix;
    const size_t span = (size_t)butterflies * leg; /* from a leg of a butterfly to the next one */
    for (int b = 0; b < butterflies; b++) {
        const char *x0 = in + (size_t)b * leg;
        char *y = out + (size_t)(radix * b) * row;
        const ptrdiff_t next = distance(target, b, butterflies, (ptrdiff_t)leg, ahead, lead);
        const char *x4 = x0 + 4 * span;
        for (int l = 0; l < lines; l++) {
            const char *low = x0 + 64 * l, *high = x4 + 64 * l;
            split_t even[4], odd[4], z[8];
            radix4(even, load_input(low), load_input(low + 2 * span), load_input(high),
                   load_input(high + 2 * span));
            radix4(odd, load_input(low + span), load_input(low + 3 * span), load_input(high + span),
                   load_input(high + 3 * span));
            radix8_from_halves(z, even, odd);
            for (int k = 0; k < 8; k++) store_line(y + (size_t)k * row + 64 * l, z[k]);
            prefetch(target, low + next);
            prefetch(target, low + span + next);
            prefetch(target, low + 2 * span + next);
            prefetch(target, low + 3 * span + next);
            prefetch(target, high + next);
            prefetch(target, high + span + next);
            prefetch(target, high + 2 * span + next);
            prefetch(target, high + 3 * span + next);
        }
    }
}
|})
;;

(* The lines of LANES neighbouring k1 as lines of LANES neighbouring points. *)
let load_transposed () : piece =
  piece
    "load_transposed("
    (if Zcp_ir.single ()
     then
       {|/* A line of the middle plane holds 8 neighbouring points of one k1. Out of the lines of 8
 * neighbouring k1, `lane` bytes apart, come the 8 points: z[r] with the lanes
 * k1 = 0, 1, 4, 5, 2, 3, 6, 7. Half a line gives the real or the imaginary parts of 4 points. */
INLINE void transpose_half(__m256 *z0, __m256 *z1, __m256 *z4, __m256 *z5, const char *p,
                           const ptrdiff_t lane)
{
    const char *p4 = p + 4 * lane;
    const __m256 a = load_halves(p, p + 2 * lane), b = load_halves(p + lane, p + 3 * lane);
    const __m256 c = load_halves(p4, p4 + 2 * lane), d = load_halves(p4 + lane, p4 + 3 * lane);
    const __m256 low_ab = UNLO(a, b), low_cd = UNLO(c, d);
    const __m256 high_ab = UNHI(a, b), high_cd = UNHI(c, d);
    *z0 = PAIRLO(low_ab, low_cd);
    *z1 = PAIRHI(low_ab, low_cd);
    *z4 = PAIRLO(high_ab, high_cd);
    *z5 = PAIRHI(high_ab, high_cd);
}
INLINE void load_transposed(split_t z[8], const char *p, const ptrdiff_t lane)
{
    transpose_half(&z[0].re, &z[1].re, &z[4].re, &z[5].re, p, lane);
    transpose_half(&z[2].re, &z[3].re, &z[6].re, &z[7].re, p + 16, lane);
    transpose_half(&z[0].im, &z[1].im, &z[4].im, &z[5].im, p + 32, lane);
    transpose_half(&z[2].im, &z[3].im, &z[6].im, &z[7].im, p + 48, lane);
}
|}
     else
       {|/* A line of the middle plane holds 4 neighbouring points of one k1. Out of the lines of 4
 * neighbouring k1, `lane` bytes apart, come the 4 points: z[r] with the lanes k1 = 0, 2, 1, 3. */
INLINE void load_transposed(split_t z[4], const char *p, const ptrdiff_t lane)
{
    const char *p1 = p + lane, *p2 = p + 2 * lane, *p3 = p2 + lane;
    __m256d a = load_halves(p, p1), b = load_halves(p2, p3);
    __m256d c = load_halves(p + 16, p1 + 16), d = load_halves(p2 + 16, p3 + 16);
    z[0].re = UNLO(a, b);
    z[2].re = UNHI(a, b);
    z[1].re = UNLO(c, d);
    z[3].re = UNHI(c, d);
    a = load_halves(p + 32, p1 + 32);
    b = load_halves(p2 + 32, p3 + 32);
    c = load_halves(p + 48, p1 + 48);
    d = load_halves(p2 + 48, p3 + 48);
    z[0].im = UNLO(a, b);
    z[2].im = UNHI(a, b);
    z[1].im = UNLO(c, d);
    z[3].im = UNHI(c, d);
}
|})
;;

let first_stage_of_pass2 radix : piece list =
  [ piece
      "load_halves("
      {|INLINE __m256d load_halves(const char *low, const char *high)
{
    return _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd((const double *)low)),
                                _mm_loadu_pd((const double *)high), 1);
}
|}
  ; load_transposed ()
  ; piece
      "butterfly("
      (if radix = 4
       then
         {|/* a butterfly of radix 4: its legs in the lines at x, their twiddles in the lines at w */
INLINE void butterfly(const char *x, const char *w, char *y, const size_t row)
{
    split_t z[4];
    radix4_twiddled(z, multiply(load_line(x), load_line(w)), load_line(x + 64), load_line(x + 128),
                    load_line(x + 192), load_line(w + 64), load_line(w + 128), load_line(w + 192));
    store_line(y, z[0]);
    store_line(y + row, z[1]);
    store_line(y + 2 * row, z[2]);
    store_line(y + 3 * row, z[3]);
}
|}
       else
         {|/* a butterfly of radix 8: its legs in the lines at x, their twiddles in the lines at w */
INLINE void butterfly(const char *x, const char *w, char *y, const size_t row)
{
    split_t even[4], odd[4], z[8];
    radix4_twiddled(even, multiply(load_line(x), load_line(w)), load_line(x + 128),
                    load_line(x + 256), load_line(x + 384), load_line(w + 128), load_line(w + 256),
                    load_line(w + 384));
    radix4_twiddled(odd, multiply(load_line(x + 64), load_line(w + 64)), load_line(x + 192),
                    load_line(x + 320), load_line(x + 448), load_line(w + 192), load_line(w + 320),
                    load_line(w + 448));
    radix8_from_halves(z, even, odd);
    for (int k = 0; k < 8; k++) store_line(y + (size_t)k * row, z[k]);
}
|})
  ; piece
      "first_stage("
      (Printf.sprintf
         {|/* The first stage. temp takes the legs of a butterfly, and behind them the twiddles:
 * those of the legs, multiplied by the one that depends on the group. */
INLINE void first_stage(const int points, const int radix, const int target, const char *in,
                        const ptrdiff_t leg, const ptrdiff_t lane, const double *of_group,
                        const double *of_leg, char *out, const size_t row, const size_t group,
                        char *temp, const ptrdiff_t ahead, const int lead)
{
    const int butterflies = points / radix;
    char *w = temp + %d;
    {
        const split_t g = load_line(of_group);
        for (int i = 0; i < LANES * radix; i++)
            store_line(w + 64 * i, multiply(load_line(of_leg + %d * i), g));
    }
    for (int b = 0; b < butterflies; b++) {
        const char *x = in + (ptrdiff_t)b * leg;
        char *y = out + (size_t)(radix * b) * row;
        const ptrdiff_t next = distance(target, b, butterflies, leg, ahead, lead);
        for (int h = 0; h < radix; h++, x += (ptrdiff_t)butterflies * leg) {
            split_t z[LANES];
            load_transposed(z, x, lane);
            for (int r = 0; r < LANES; r++) store_line(temp + 64 * (radix * r + h), z[r]);
%s        }
        for (int r = 0; r < LANES; r++, y += group)
            butterfly(temp + 64 * radix * r, w + 64 * radix * r, y, row);
    }
}
|}
         (512 * Zcp_ir.lanes ())
         (2 * Zcp_ir.lanes ())
         (Zcp_ir.indent
            12
            (List.init (Zcp_ir.lanes ()) (fun k ->
               match k with
               | 0 -> "prefetch(target, x + next);"
               | 1 -> "prefetch(target, x + next + lane);"
               | _ -> Printf.sprintf "prefetch(target, x + next + %d * lane);" k))))
  ]
;;

(* The same for transforms side by side: a line holds one point of LANES of them, so nothing
   is transposed, and a twiddle is one number for all lanes. A line of the table has the
   numbers of r = 0 .. 3 in its first 4 places. *)
let first_stage_side_by_side radix : piece list =
  [ piece
      "load_lane("
      {|/* lane r of a line, in all lanes */
INLINE split_t load_lane(const char *p, const int r)
{
    const split_t a = { _mm256_broadcast_sd((const double *)p + r),
                        _mm256_broadcast_sd((const double *)(p + 32) + r) };
    return a;
}
|}
  ; piece
      "first_stage("
      (Printf.sprintf
         {|/* The first stage, butterflies of radix %d. temp takes its twiddles: those of the legs,
 * multiplied by the one that depends on the group. */
INLINE void first_stage(const int points, const int radix, const int side, const int target,
                        const char *in, const ptrdiff_t leg, const ptrdiff_t *point,
                        const double *of_group, const double *of_leg, char *out, const size_t row,
                        const size_t group, char *temp, const ptrdiff_t ahead, const int lead)
{
    const int butterflies = points / radix;
    const ptrdiff_t span = (ptrdiff_t)butterflies * leg; /* from a leg of a butterfly to the next */
    {
        const split_t g = load_number(of_group);
        for (int h = 0; h < radix; h++)
            store_line(temp + 64 * h, multiply(load_line(of_leg + %d * h), g));
    }
    for (int b = 0; b < butterflies; b++) {
        const ptrdiff_t next = distance(target, b, butterflies, leg, ahead, lead);
        for (int r = 0; r < 4; r++) {
            const char *x = in + (ptrdiff_t)b * leg + point[r];
            char *y = out + (size_t)(radix * b) * row + (size_t)r * group;
%s        }
    }
}
|}
         radix
         (2 * Zcp_ir.lanes ())
         (if radix = 4
          then
            {|            for (int l = 0; l < side; l++, x += 64, y += 64) {
                split_t z[4];
                radix4_twiddled(z, multiply(load_line(x), load_lane(temp, r)), load_line(x + span),
                                load_line(x + 2 * span), load_line(x + 3 * span),
                                load_lane(temp + 64, r), load_lane(temp + 128, r),
                                load_lane(temp + 192, r));
                store_line(y, z[0]);
                store_line(y + row, z[1]);
                store_line(y + 2 * row, z[2]);
                store_line(y + 3 * row, z[3]);
                prefetch(target, x + next);
                prefetch(target, x + span + next);
                prefetch(target, x + 2 * span + next);
                prefetch(target, x + 3 * span + next);
            }
|}
          else
            {|            for (int l = 0; l < side; l++) {
                const char *x0 = x + 64 * l, *x4 = x + 4 * span + 64 * l;
                split_t even[4], odd[4], z[8];
                radix4_twiddled(even, multiply(load_line(x0), load_lane(temp, r)),
                                load_line(x0 + 2 * span), load_line(x4), load_line(x4 + 2 * span),
                                load_lane(temp + 128, r), load_lane(temp + 256, r),
                                load_lane(temp + 384, r));
                radix4_twiddled(odd, multiply(load_line(x0 + span), load_lane(temp + 64, r)),
                                load_line(x0 + 3 * span), load_line(x4 + span),
                                load_line(x4 + 3 * span), load_lane(temp + 192, r),
                                load_lane(temp + 320, r), load_lane(temp + 448, r));
                radix8_from_halves(z, even, odd);
                for (int k = 0; k < 8; k++) store_line(y + (size_t)k * row + 64 * l, z[k]);
                prefetch(target, x0 + next);
                prefetch(target, x0 + span + next);
                prefetch(target, x0 + 2 * span + next);
                prefetch(target, x0 + 3 * span + next);
                prefetch(target, x4 + next);
                prefetch(target, x4 + span + next);
                prefetch(target, x4 + 2 * span + next);
                prefetch(target, x4 + 3 * span + next);
            }
|}))
  ]
;;

(* --- step A: the later stages ------------------------------------------------------- *)

(* how the twiddles of a later stage stand in the table *)
type record =
  | Numbers (* one number for all lanes *)
  | Lines (* one for every lane *)

let load_record = function
  | Numbers ->
    piece
      "load_record("
      {|/* three twiddles, each one number for all lanes, and the doubles that they take */
enum { RECORD = 6 };
INLINE void load_record(split_t w[3], const double *tw)
{
    w[0] = load_number(tw);
    w[1] = load_number(tw + 2);
    w[2] = load_number(tw + 4);
}
|}
  | Lines ->
    let line = 2 * Zcp_ir.lanes () in
    piece
      "load_record("
      (Printf.sprintf
         {|/* three twiddles, each a line, and the doubles that they take */
enum { RECORD = %d };
INLINE void load_record(split_t w[3], const double *tw)
{
    w[0] = load_line(tw);
    w[1] = load_line(tw + %d);
    w[2] = load_line(tw + %d);
}
|}
         (3 * line)
         line
         (2 * line))
;;

let middle_stage : piece =
  piece
    "middle_stage("
    {|/* The middle one of three stages of radix 4, in place: the rows 4 j + 16 h + k, h = 0 .. 3,
 * under the twiddles of k. */
INLINE void middle_stage(const int lines, char *work, const double *tw)
{
    const size_t row = (size_t)lines * 64;
    for (int k = 0; k < 4; k++, tw += RECORD) {
        split_t w[3], z[4];
        load_record(w, tw);
        for (int j = 0; j < 4; j++) {
            char *x = work + (size_t)(4 * j + k) * row;
            for (int l = 0; l < lines; l++, x += 64) {
                radix4_twiddled(z, load_line(x), load_line(x + 16 * row), load_line(x + 32 * row),
                                load_line(x + 48 * row), w[0], w[1], w[2]);
                store_line(x, z[0]);
                store_line(x + 16 * row, z[1]);
                store_line(x + 32 * row, z[2]);
                store_line(x + 48 * row, z[3]);
            }
        }
    }
}
|}
;;

let last_stage : piece =
  piece
    "last_stage("
    {|/* The last stage: out of work into the buffer, where the lines of a row stand `line` bytes
 * apart. Leg h of butterfly k stands in the row k + h points / 4 or, after a middle stage, in
 * the row 16 k1 + k0 + 4 h with k = k0 + 4 k1. */
INLINE void last_stage(const int points, const int lines, const char *work, char *out,
                       const size_t row, const size_t line, const double *tw)
{
    const int butterflies = points / 4;
    const size_t from = (size_t)lines * 64, leg = (size_t)(points == 64 ? 4 : butterflies) * from;
    for (int k = 0; k < butterflies; k++, tw += RECORD) {
        const char *x = work + (size_t)(points == 64 ? (k >> 2) * 16 + (k & 3) : k) * from;
        char *y0 = out + (size_t)k * row, *y1 = y0 + (size_t)butterflies * row;
        char *y2 = y1 + (size_t)butterflies * row, *y3 = y2 + (size_t)butterflies * row;
        split_t w[3], z[4];
        load_record(w, tw);
        for (int l = 0; l < lines; l++, x += 64) {
            radix4_twiddled(z, load_line(x), load_line(x + leg), load_line(x + 2 * leg),
                            load_line(x + 3 * leg), w[0], w[1], w[2]);
            store_line(y0, z[0]);
            store_line(y1, z[1]);
            store_line(y2, z[2]);
            store_line(y3, z[3]);
            y0 += line;
            y1 += line;
            y2 += line;
            y3 += line;
        }
    }
}
|}
;;

let last_stage_side_by_side : piece =
  piece
    "last_stage("
    {|/* The last stage: out of work into the buffer. A row holds 4 points with `side` lines each;
 * in the buffer the points stand `group` bytes apart. Leg h of butterfly k stands in the row
 * k + h points / 4 or, after a middle stage, in the row 16 k1 + k0 + 4 h with k = k0 + 4 k1. */
INLINE void last_stage(const int points, const int side, const char *work, char *out,
                       const size_t row, const size_t group, const double *tw)
{
    const int butterflies = points / 4;
    const size_t from = (size_t)side * 256, leg = (size_t)(points == 64 ? 4 : butterflies) * from;
    for (int k = 0; k < butterflies; k++, tw += RECORD) {
        const char *x = work + (size_t)(points == 64 ? (k >> 2) * 16 + (k & 3) : k) * from;
        char *y0 = out + (size_t)k * row, *y1 = y0 + (size_t)butterflies * row;
        char *y2 = y1 + (size_t)butterflies * row, *y3 = y2 + (size_t)butterflies * row;
        split_t w[3], z[4];
        load_record(w, tw);
        for (int r = 0; r < 4; r++, y0 += group, y1 += group, y2 += group, y3 += group)
            for (int l = 0; l < side; l++, x += 64) {
                radix4_twiddled(z, load_line(x), load_line(x + leg), load_line(x + 2 * leg),
                                load_line(x + 3 * leg), w[0], w[1], w[2]);
                store_line(y0 + 64 * l, z[0]);
                store_line(y1 + 64 * l, z[1]);
                store_line(y2 + 64 * l, z[2]);
                store_line(y3 + 64 * l, z[3]);
            }
    }
}
|}
;;

(* --- step B ------------------------------------------------------------------------- *)

(* where the results of step B go *)
type output =
  | Plane (* the middle plane, in lines *)
  | Out of Zcp_stage.direction (* the caller's array, interleaved *)

let write_line = function
  | Plane ->
    piece
      "write_line("
      {|/* a line of results, into the caches or past them */
INLINE void write_line(const int stored, char *p, split_t y)
{
    if (stored) {
        store_line(p, y);
    } else {
        _mm256_stream_pd((double *)p, y.re);
        _mm256_stream_pd((double *)(p + 32), y.im);
    }
}
|}
  | Out direction ->
    piece
      "write_line("
      (Printf.sprintf
         {|/* LANES results as interleaved numbers, into the caches or past them%s */
INLINE void write_line(const int stored, char *p, split_t y)
{
    const __m256d a = %s;
    if (stored) {
        _mm256_storeu_pd((double *)p, a);
        _mm256_storeu_pd((double *)(p + 32), b);
    } else {
        _mm256_stream_pd((double *)p, a);
        _mm256_stream_pd((double *)(p + 32), b);
    }
}
|}
         (if direction = Forward
          then ""
          else ". Their real and imaginary parts\n * are exchanged")
         (if direction = Forward
          then "UNLO(y.re, y.im), b = UNHI(y.re, y.im)"
          else "UNLO(y.im, y.re), b = UNHI(y.im, y.re)"))
;;

let step_b : piece list =
  [ piece
      "first_stage("
      {|/* the first stage: out of the buffer, 16 butterflies of radix 4 */
INLINE void first_stage(const int lines, const char *in, const size_t group, char *work,
                        const double *tw)
{
    const size_t row = (size_t)lines * 64;
    const char *x0 = in, *x1 = in + 16 * group, *x2 = x1 + 16 * group, *x3 = x2 + 16 * group;
    char *y = work;
    split_t w[3], z[4];
    load_record(w, tw);
    for (int j = 0; j < 16; j++, x0 += group, x1 += group, x2 += group, x3 += group, y += 4 * row)
        for (int l = 0; l < lines; l++) {
            radix4_twiddled(z, load_line(x0 + 64 * l), load_line(x1 + 64 * l),
                            load_line(x2 + 64 * l), load_line(x3 + 64 * l), w[0], w[1], w[2]);
            store_line(y + 64 * l, z[0]);
            store_line(y + row + 64 * l, z[1]);
            store_line(y + 2 * row + 64 * l, z[2]);
            store_line(y + 3 * row + 64 * l, z[3]);
        }
}
|}
  ; piece
      "last_butterfly("
      {|/* A butterfly of the last stage. The first `stored` of its 4 results are written with ordinary
 * stores, the others past the caches. */
INLINE void last_butterfly(const int lines, const int stored, const char *x, const split_t w[3],
                           char *y0, char *y1, char *y2, char *y3, const ptrdiff_t line)
{
    const size_t row = (size_t)lines * 64;
    split_t z[4];
    for (int l = 0; l < lines; l++, x += 64) {
        radix4_twiddled(z, load_line(x), load_line(x + 4 * row), load_line(x + 8 * row),
                        load_line(x + 12 * row), w[0], w[1], w[2]);
        write_line(stored > 0, y0, z[0]);
        write_line(stored > 1, y1, z[1]);
        write_line(stored > 2, y2, z[2]);
        write_line(stored > 3, y3, z[3]);
        y0 += line;
        y1 += line;
        y2 += line;
        y3 += line;
    }
}
|}
  ]
;;

(* --- kernel files ------------------------------------------------------------------- *)

(* The parameters of a kernel: the type of each, up to its name, and its name. *)
type parameter = string * string

let declarations (parameters : parameter list) : string list =
  List.map (fun (kind, name) -> kind ^ name) parameters
;;

let names (parameters : parameter list) : string list = List.map snd parameters
let line_width = 100

(* [head], the items with commas between them, and [tail], in lines that end between two
   items; the items of a further line stand under the first item *)
let listed (head : string) (items : string list) (tail : string) : string list =
  let margin = String.make (String.length head) ' ' in
  let last = List.length items - 1 in
  let place (lines, line) (number, item) =
    let item = item ^ if number = last then tail else "," in
    if number = 0
    then lines, line ^ item
    else if String.length line + 1 + String.length item <= line_width - 4
    then lines, line ^ " " ^ item
    else line :: lines, margin ^ item
  in
  let lines, line =
    List.fold_left place ([], head) (List.mapi (fun i item -> i, item) items)
  in
  List.rev (line :: lines)
;;

(* the text of a function: the lines in front of the body, and those of the body *)
let definition (head : string list) (body : string list) : string =
  String.concat "\n" head ^ "\n{\n" ^ Zcp_ir.indent 4 body ^ "}\n"
;;

(* a function that other files call *)
let exported symbol parameters body =
  definition (listed ("void " ^ symbol ^ "(") (declarations parameters) ")") body
;;

(* What stands in a file in front of its own functions: the includes, the macros and the
   constants, as far as [code] uses them. With the shuffles as instructions by name GCC
   keeps every value of the last stage of step B in a register. The intrinsics come with
   casts, and with them it moves some to the stack and back. *)
let preamble (code : string) : string =
  let reads name = Kernel_header.find_from code 0 name >= 0 in
  let constants =
    [ "K_sqrt_half", Zcp_ir.all_lanes Zcp_ir.sqrt_half; "K_two", Zcp_ir.all_lanes 2. ]
  in
  Zcp_ir.includes
  ^ Zcp_ir.shuffle_macros ~by_name:[ "UNLO"; "UNHI" ] code
  ^ "#define INLINE static inline __attribute__((always_inline))\n"
  ^ Zcp_stage.constants
      [ { lines = []
        ; consts = List.filter (fun (name, _) -> reads name) constants
        ; one = reads Zcp_stage.one_name
        ; held = false
        }
      ]
  ^ "\n"
;;

let file ?(others = []) ~symbol ~title ~computes ~parameters ~library code : Zcp_file.t =
  let code = for_target (used_pieces library code) in
  { symbol
  ; others
  ; args = for_target (String.concat ", " (declarations parameters))
  ; title
  ; computes
  ; loop = Some ("the functions of the file, each statement once", Zcp_ir.counted code)
  ; code = preamble code ^ code
  }
;;

(* --- what the headers say ----------------------------------------------------------- *)

let suffix () = Zcp_stage.isa_suffix ()

(* the values of a line, and the columns that a kernel takes in one call: 4 lines *)
let lanes () = Zcp_ir.lanes ()
let columns () = 4 * lanes ()

let about_the_lines () =
  Printf.sprintf
    "A line of 64 bytes holds the real parts of %d values, then their imaginary parts, \
     in the order %s. All strides and distances are in bytes."
    (lanes ())
    (Zcp_stage.sequence ())
;;

let about_the_ends =
  "The backward transform is the forward one with the real and the imaginary parts \
   exchanged at both ends"
;;

let serves_both_directions =
  about_the_ends
  ^ ", so the steps between the ends serve both directions. This is one of them."
;;

let about_the_figures =
  "The code consists of inline functions. The figures count each statement of them once."
;;

(* The table of twiddles that a kernel reads: for each row how many there are, the formula, and
   the range of its variables. The rows begin with two spaces, which keeps their lines whole. *)
let table (rows : (string * string * string) list) : string =
  let width column =
    List.fold_left (fun w row -> max w (String.length (column row))) 0 rows
  in
  let count = width (fun (count, _, _) -> count)
  and formula = width (fun (_, formula, _) -> formula) in
  String.concat
    ""
    (List.map
       (fun (how_many, value, range) ->
          Printf.sprintf "\n  %-*s   %-*s   %s" count how_many formula value range)
       rows)
;;

(* --- the kernels of step A ---------------------------------------------------------- *)

let radices_of_step_a points =
  match points with
  | 4 | 8 -> [ points ]
  | 16 -> [ 4; 4 ]
  | 32 -> [ 8; 4 ]
  | _ -> [ 4; 4; 4 ]
;;

let first_radix points = List.hd (radices_of_step_a points)

(* Step A of one pass. The names that its body uses are those of the sizes, "target" and those
   of the parameters. *)
type step =
  { sizes : (string * int) list (* the constant arguments, which come first *)
  ; parameters : parameter list (* of the kernel *)
  ; body : string list (* the statements *)
  ; library : piece list (* the functions that they call *)
  }

(* the three functions of a file: the end of the name, and where the prefetches take the lines *)
let targets = [ "", "NOWHERE"; "_l2", "TO_L2"; "_nta", "TO_L1" ]

let about_the_functions ~points ~(symbol : string -> string) : string =
  let butterflies = points / first_radix points in
  Printf.sprintf
    "The three functions of the file differ in their prefetches. %s has none and does \
     not read ahead and lead. %s fetches into the L2, for each line that it reads, the \
     one that stands ahead bytes further on. %s fetches into the L1, past the L2, the \
     lines that the butterfly lead places further on will read: it belongs to the same \
     group or, behind the last butterfly, to the group that starts ahead bytes from this \
     one. lead is %s."
    (symbol "")
    (symbol "_l2")
    (symbol "_nta")
    (if butterflies = 1
     then "1, because a group is one butterfly"
     else Printf.sprintf "1 .. %d, the number of butterflies in a group" butterflies)
;;

let step_a_file ~points ~name ~ending ~title ~computes (step : step) : Zcp_file.t =
  let symbol kind = name ^ kind ^ ending in
  let sizes = List.map (fun (size, _) -> "const int " ^ size) step.sizes in
  let step_text =
    definition
      (listed
         "INLINE void step("
         (sizes @ [ "const int target" ] @ declarations step.parameters)
         ")")
      step.body
  in
  let kernel (kind, target) =
    let sizes = List.map (fun (_, value) -> string_of_int value) step.sizes in
    exported
      (symbol kind)
      step.parameters
      (listed "step(" (sizes @ [ target ] @ names step.parameters) ");")
  in
  file
    ~symbol:(symbol "")
    ~others:[ symbol "_l2"; symbol "_nta" ]
    ~title
    ~computes:
      (computes
       @ [ about_the_functions ~points ~symbol
         ; "Nothing has to be aligned; a line that starts at a multiple of 64 bytes is \
            one access."
         ; about_the_figures
         ])
    ~parameters:step.parameters
    ~library:(step.library @ [ piece "step(" step_text ])
    (String.concat "\n" (List.map kernel targets))
;;

let prefetch_parameters : parameter list = [ "ptrdiff_t ", "ahead"; "int ", "lead" ]

(* pass 1: out of the input *)
let step_a_of_pass1 ~points direction : step =
  let radix = first_radix points in
  let first_stage where =
    listed
      "first_stage("
      ([ "points"; "radix"; "4"; "target"; "in"; "leg" ] @ where @ [ "ahead"; "lead" ])
      ");"
  in
  let body =
    match radices_of_step_a points with
    | [ _ ] -> [ "(void)work;"; "(void)tw;" ] @ first_stage [ "out"; "row" ]
    | [ _; _ ] ->
      first_stage [ "work"; "256" ] @ [ "last_stage(points, 4, work, out, row, 64, tw);" ]
    | _ ->
      first_stage [ "work"; "256" ]
      @ [ "middle_stage(4, work, tw);"
        ; "last_stage(points, 4, work, out, row, 64, tw + 24);"
        ]
  in
  { sizes = [ "points", points; "radix", radix ]
  ; parameters =
      [ "const char *", "in"
      ; "size_t ", "leg"
      ; "char *", "work"
      ; "char *", "out"
      ; "size_t ", "row"
      ; "const double *", "tw"
      ]
      @ prefetch_parameters
  ; body
  ; library =
      arithmetic
      @ prefetches
      @ [ load_input direction
        ; first_stage_of_pass1 radix
        ; load_record Numbers
        ; middle_stage
        ; last_stage
        ]
  }
;;

let file_of_pass1 ~points direction : Zcp_file.t =
  let row radix count =
    ( Printf.sprintf "%2d x 3 numbers" count
    , Printf.sprintf "W_%d^(h k)" radix
    , Printf.sprintf "k = 0 .. %d, for each the h = 1, 2, 3" (count - 1) )
  in
  let tables =
    match radices_of_step_a points with
    | [ _ ] -> [ "tw and work are not used." ]
    | radices ->
      let middle = if List.length radices = 3 then [ row 16 4 ] else [] in
      [ "tw holds the twiddles of the later stages, W_n = exp(-2 pi i / n):"
        ^ table (middle @ [ row points (points / 4) ])
      ; Printf.sprintf
          "work has %d bytes, for the values between the stages."
          (256 * points)
      ]
  in
  let exchange =
    match (direction : Zcp_stage.direction) with
    | Forward -> []
    | Backward ->
      [ about_the_ends
        ^ ". This kernel does it when it reads, step B of pass 2 when it writes the \
           results."
      ]
  in
  step_a_file
    ~points
    ~name:(Printf.sprintf "zcp_long_first_%d" points)
    ~ending:("_" ^ Zcp_stage.word direction ^ suffix ())
    ~title:(Printf.sprintf "step A of pass 1 over a long transform, %d points" points)
    ~computes:
      ([ Printf.sprintf
           "A transform of N = n1 n2 points goes over the memory in two passes. Pass 1 \
            takes the transforms of n1 = %d points along the columns of the input. This \
            step takes one of the 64 groups into which these points fall, for %d \
            neighbouring columns: a DFT of %d points for each. Step B, \
            zcp_long_points64_plane, joins the groups."
           (64 * points)
           (columns ())
           points
       ; Printf.sprintf
           "in holds %d rows of %d interleaved values, leg bytes apart. out takes the \
            results in natural order: %d rows, row bytes apart, of 4 lines."
           points
           (columns ())
           points
       ; about_the_lines ()
       ]
       @ exchange
       @ tables)
    (step_a_of_pass1 ~points direction)
;;

(* pass 2: out of the middle plane *)
let step_a_of_pass2 ~points : step =
  let radix = first_radix points in
  let first_stage where =
    listed
      "first_stage("
      ([ "points"; "radix"; "target"; "in"; "leg"; "lane"; "of_group"; "of_leg" ]
       @ where
       @ [ "temp"; "ahead"; "lead" ])
      ");"
  in
  (* the numbers of a line; the table begins with a line for each quad *)
  let line = 2 * lanes () in
  let tables =
    Printf.sprintf
      "const double *of_group = tw + %d * quad, *of_leg = tw + %d;"
      line
      (64 / lanes () * line)
  and later = Printf.sprintf "const double *later = of_leg + %d * radix;" (lanes () * line)
  and work = [ "work"; string_of_int (64 * lanes ()); "64" ] in
  let body =
    match radices_of_step_a points with
    | [ _ ] -> [ tables; "(void)work;" ] @ first_stage [ "out"; "row"; "group" ]
    | [ _; _ ] ->
      [ tables; later ]
      @ first_stage work
      @ [ "last_stage(points, LANES, work, out, row, group, later);" ]
    | _ ->
      [ tables; later ]
      @ first_stage work
      @ [ "middle_stage(LANES, work, later);"
        ; Printf.sprintf
            "last_stage(points, LANES, work, out, row, group, later + %d);"
            (12 * line)
        ]
  in
  { sizes = [ "points", points; "radix", radix ]
  ; parameters =
      [ "const char *", "in"
      ; "ptrdiff_t ", "leg"
      ; "ptrdiff_t ", "lane"
      ; "const double *", "tw"
      ; "int ", "quad"
      ; "char *", "work"
      ; "char *", "out"
      ; "size_t ", "row"
      ; "size_t ", "group"
      ; "char *", "temp"
      ]
      @ prefetch_parameters
  ; body
  ; library =
      arithmetic
      @ prefetches
      @ first_stage_of_pass2 radix
      @ [ load_record Lines; middle_stage; last_stage ]
  }
;;

(* the rows of a header's table for the later stages of step A in pass 2; [entry] is what holds
   one twiddle *)
let later_twiddles ~points entry =
  let row radix count =
    ( Printf.sprintf "%2d x 3 %s" count entry
    , Printf.sprintf "W_(%d n1)^(h (k1 + n1 d))" radix
    , Printf.sprintf "d = 0 .. %d, for each the h = 1, 2, 3" (count - 1) )
  in
  match radices_of_step_a points with
  | [ _ ] -> []
  | [ _; _ ] -> [ row points (points / 4) ]
  | _ -> [ row 16 4; row points (points / 4) ]
;;

let file_of_pass2 ~points : Zcp_file.t =
  let radix = first_radix points in
  let lanes = lanes () in
  let quads = 64 / lanes in
  let twiddles =
    [ ( Printf.sprintf "%2d lines" quads
      , Printf.sprintf "W_N^(%d k1 q)" lanes
      , Printf.sprintf "q = 0 .. %d; the kernel reads line quad" (quads - 1) )
    ; ( Printf.sprintf " %d x %d lines" lanes radix
      , Printf.sprintf "W_N^(k1 (r + %d m))" (64 * points / radix)
      , Printf.sprintf "r = 0 .. %d, for each the m = 0 .. %d" (lanes - 1) (radix - 1) )
    ]
    @ later_twiddles ~points "lines"
  in
  step_a_file
    ~points
    ~name:(Printf.sprintf "zcp_long_second_%d" points)
    ~ending:(suffix ())
    ~title:(Printf.sprintf "step A of pass 2 over a long transform, %d points" points)
    ~computes:
      [ Printf.sprintf
          "A transform of N = n1 n2 points goes over the memory in two passes. Pass 2 \
           takes the values that pass 1 has left in the middle plane, multiplies the one \
           of k1 < n1 at j < n2 by W_N^(k1*j), and takes the transforms of n2 = %d \
           points along j. This step takes %d of the 64 groups into which these points \
           fall, for %d neighbouring values of k1: the DFT over a < %d of the points j = \
           %d quad + r + 64 a, for r = 0 .. %d. Step B, zcp_long_points64_out, joins the \
           groups."
          (64 * points)
          lanes
          lanes
          points
          lanes
          (lanes - 1)
      ; Printf.sprintf
          "in is a line of the middle plane: the first k1 at the points %d quad .. %d \
           quad + %d. The lines of the %d values of k1 stand lane bytes apart, those of \
           neighbouring a leg bytes."
          lanes
          lanes
          (lanes - 1)
          lanes
      ; Printf.sprintf
          "out takes the results in natural order: %d rows, row bytes apart. A row has a \
           line for each r, group bytes apart, with the %d values of k1."
          points
          lanes
      ; about_the_lines ()
      ; Printf.sprintf
          "tw holds lines of twiddles for the %d values of k1, W_n = exp(-2 pi i / n):"
          lanes
        ^ table twiddles
      ; (if points <= 8
         then "work is not used"
         else
           Printf.sprintf
             "work has %d bytes, for the values between the stages"
             (64 * lanes * points))
        ^ Printf.sprintf
            "; temp has %d bytes, for the values and the twiddles of a butterfly."
            (1024 * lanes)
      ; serves_both_directions
      ]
    (step_a_of_pass2 ~points)
;;

(* pass 2 for transforms side by side: [side] lines of them at one time *)
let step_a_side_by_side ~points ~side : step =
  let radix = first_radix points in
  let first_stage where =
    listed
      "first_stage("
      ([ "points"; "radix"; "side"; "target"; "in"; "leg"; "point"; "of_group"; "of_leg" ]
       @ where
       @ [ "temp"; "ahead"; "lead" ])
      ");"
  in
  let tables = "const double *of_group = tw + 2 * quad, *of_leg = tw + 32;"
  and later = Printf.sprintf "const double *later = of_leg + %d * radix;" (2 * lanes ())
  and work = [ "work"; "(size_t)side * 256"; "(size_t)side * 64" ] in
  let body =
    match radices_of_step_a points with
    | [ _ ] -> [ tables; "(void)work;" ] @ first_stage [ "out"; "row"; "group" ]
    | [ _; _ ] ->
      [ tables; later ]
      @ first_stage work
      @ [ "last_stage(points, side, work, out, row, group, later);" ]
    | _ ->
      [ tables; later ]
      @ first_stage work
      @ [ "middle_stage(4 * side, work, later);"
        ; "last_stage(points, side, work, out, row, group, later + 24);"
        ]
  in
  { sizes = [ "points", points; "radix", radix; "side", side ]
  ; parameters =
      [ "const char *", "in"
      ; "ptrdiff_t ", "leg"
      ; "const ptrdiff_t *", "point"
      ; "const double *", "tw"
      ; "int ", "quad"
      ; "char *", "work"
      ; "char *", "out"
      ; "size_t ", "row"
      ; "size_t ", "group"
      ; "char *", "temp"
      ]
      @ prefetch_parameters
  ; body
  ; library =
      arithmetic
      @ prefetches
      @ first_stage_side_by_side radix
      @ [ load_record Numbers; middle_stage; last_stage_side_by_side ]
  }
;;

let file_side_by_side ~points ~side : Zcp_file.t =
  let radix = first_radix points in
  let lines = if side = 1 then "a line" else Printf.sprintf "%d lines" side in
  let twiddles =
    [ "16 numbers", "W_N^(4 k1 q)", "q = 0 .. 15; the kernel reads number quad"
    ; ( Printf.sprintf "%2d lines" radix
      , Printf.sprintf "W_N^(k1 (r + %d m))" (64 * points / radix)
      , Printf.sprintf "m = 0 .. %d, each with r = 0, 1, 2, 3" (radix - 1) )
    ]
    @ later_twiddles ~points "numbers"
  in
  step_a_file
    ~points
    ~name:(Printf.sprintf "zcv_long_second_%d_v%d" points side)
    ~ending:(suffix ())
    ~title:
      (Printf.sprintf
         "step A of pass 2 over long transforms side by side, %d points, %d transforms \
          at one time"
         points
         (lanes () * side))
    ~computes:
      [ Printf.sprintf
          "K transforms of N = n1 n2 points, side by side, go over the memory in two \
           passes. Pass 2 takes the values that pass 1 has left in the middle plane, \
           multiplies those of k1 < n1 at j < n2 by W_N^(k1*j), and takes the transforms \
           of n2 = %d points along j. This step takes 4 of the 64 groups into which \
           these points fall, for one k1 and %d of the K transforms: the DFT over a < %d \
           of the points j = 4 quad + r + 64 a, for r = 0 .. 3. Step B, \
           zcp_long_points64_out, joins the groups."
          (64 * points)
          (lanes () * side)
          points
      ; Printf.sprintf
          "The point of r and a is %s of the middle plane, at in + point[r] + a leg. out \
           takes the results in natural order: %d rows, row bytes apart. A row has %s \
           for each r, group bytes apart."
          lines
          points
          lines
      ; Printf.sprintf
          "A line of 64 bytes holds the real parts of %d transforms, then their \
           imaginary parts, in the order %s. All strides and distances are in bytes."
          (lanes ())
          (Zcp_stage.sequence ())
      ; "tw holds the twiddles of k1, W_n = exp(-2 pi i / n). A number serves all \
         transforms:"
        ^ table twiddles
      ; (if points <= 8
         then "work is not used"
         else
           Printf.sprintf
             "work has %d bytes, for the values between the stages"
             (256 * side * points))
        ^ Printf.sprintf
            "; temp has %d bytes, for the twiddles of the first stage."
            (64 * radix)
      ; serves_both_directions
      ]
    (step_a_side_by_side ~points ~side)
;;

(* --- the kernels of step B ---------------------------------------------------------- *)

(* how step B writes *)
type stores =
  | Stored (* with ordinary stores *)
  | Streamed (* past the caches *)
  | Mixed (* the first ones with ordinary stores, the others past the caches *)

let last_stage_of_step_b (stores : stores) (output : output) : piece =
  let butterfly stored =
    Printf.sprintf
      "last_butterfly(lines, %d, x, w, y0, y1, y2, y3, %s);"
      stored
      (if output = Plane then "line" else "64")
  in
  let butterflies =
    match stores with
    | Stored -> [ butterfly 4 ]
    | Streamed -> [ butterfly 0 ]
    | Mixed ->
      [ "if (kept <= k) " ^ butterfly 0
      ; "else if (kept <= k + 16) " ^ butterfly 1
      ; "else if (kept <= k + 32) " ^ butterfly 2
      ; "else if (kept <= k + 48) " ^ butterfly 3
      ; "else " ^ butterfly 4
      ]
  in
  let more_parameters =
    match output, stores with
    | Out _, _ -> ""
    | Plane, Mixed -> ", const ptrdiff_t line, const int kept"
    | Plane, (Stored | Streamed) -> ", const ptrdiff_t line"
  in
  piece
    "last_stage("
    (Printf.sprintf
       {|/* the last stage: 16 butterflies of radix 4; result i goes to out + place[i] */
INLINE void last_stage(const int lines, const char *work, const double *tw, char *out,
                       const ptrdiff_t *place%s)
{
    const size_t row = (size_t)lines * 64;
    for (int k = 0; k < 16; k++, tw += RECORD) {
        const char *x = work + (size_t)((k >> 2) * 16 + (k & 3)) * row;
        char *y0 = out + place[k], *y1 = out + place[k + 16];
        char *y2 = out + place[k + 32], *y3 = out + place[k + 48];
        split_t w[3];
        load_record(w, tw);
%s    }
}
|}
       more_parameters
       (Zcp_ir.indent 8 butterflies))
;;

let about_the_stores (stores : stores) (output : output) : string =
  let kept = if output = Plane then " kept is not read." else "" in
  let streams =
    "Every line that is written must start at a multiple of 32 bytes; at a multiple of \
     64 the stores fill it whole, and only then do they save the read of the line. The \
     caller has to put an sfence before another thread reads the results."
  in
  match stores with
  | Stored ->
    "The results are written with ordinary stores. Nothing has to be aligned; a line \
     that starts at a multiple of 64 bytes is one access."
    ^ kept
  | Streamed ->
    "The results are written past the caches, with non-temporal stores. " ^ streams ^ kept
  | Mixed ->
    "The results i < kept, 0 <= kept <= 64, are written with ordinary stores, and stay \
     in the caches; the others are written past them, with non-temporal stores. "
    ^ streams
;;

let step_b_file (stores : stores) (output : output) : Zcp_file.t =
  let parameters : parameter list =
    [ "const char *", "in"
    ; "size_t ", "group"
    ; "const double *", "tw"
    ; "char *", "work"
    ; "char *", "out"
    ; "const ptrdiff_t *", "place"
    ]
    @ if output = Plane then [ "ptrdiff_t ", "line"; "int ", "kept" ] else []
  in
  let more_arguments =
    match output, stores with
    | Out _, _ -> ""
    | Plane, Mixed -> ", line, kept"
    | Plane, (Stored | Streamed) -> ", line"
  in
  let body =
    (if output = Plane && stores <> Mixed then [ "(void)kept;" ] else [])
    @ [ "first_stage(4, in, group, work, tw);"
      ; "middle_stage(4, work, tw + 6);"
      ; Printf.sprintf "last_stage(4, work, tw + 30, out, place%s);" more_arguments
      ]
  in
  let symbol =
    "zcp_long_points64_"
    ^ (match output with
       | Plane -> "plane"
       | Out _ -> "out")
    ^ (match stores with
       | Stored -> ""
       | Streamed -> "_stream"
       | Mixed -> "_mixed")
    ^ (match output with
       | Plane -> ""
       | Out direction -> "_" ^ Zcp_stage.word direction)
    ^ suffix ()
  in
  let pass, goal =
    match output with
    | Plane -> 1, "to the middle plane"
    | Out _ -> 2, "to the output"
  in
  let results =
    match output with
    | Plane ->
      "Result i goes to out + place[i]: 4 lines, line bytes apart. In the whole pass it \
       is number ka + A i of the column."
    | Out _ ->
      Printf.sprintf
        "Result i goes to out + place[i]: %d interleaved values one after the other. In \
         the whole pass it is number ka + A i."
        (columns ())
  and direction =
    match output with
    | Plane -> serves_both_directions
    | Out Forward -> about_the_ends ^ "; this kernel is for the forward one."
    | Out Backward ->
      about_the_ends
      ^ ". Step A of pass 1 does it when it reads, this kernel when it writes the \
         results."
  in
  file
    ~symbol
    ~title:
      (Printf.sprintf "step B of pass %d over a long transform, 64 points, %s" pass goal)
    ~computes:
      [ Printf.sprintf
          "A transform of N = n1 n2 points goes over the memory in two passes, each a \
           transform of 64 A points along the columns. Step A of pass %d has taken the \
           DFTs of A points in each of the 64 groups into which the points of a column \
           fall. This step joins the groups for one of the A results, ka, and for %d \
           columns: a DFT of 64 points for each, with the twiddles W_(64*A)^(g*ka) of \
           the groups g."
          pass
          (columns ())
      ; "in holds the 64 groups, group bytes apart, of 4 lines each. " ^ results
      ; about_the_lines ()
      ; "tw holds the twiddles of ka, W_n = exp(-2 pi i / n). A number serves all \
         columns:"
        ^ table
            [ " 1 x 3 numbers", "W_(4 A)^(h ka)", "the h = 1, 2, 3"
            ; ( " 4 x 3 numbers"
              , "W_(16 A)^(h (ka + A k))"
              , "k = 0 .. 3, for each the h = 1, 2, 3" )
            ; ( "16 x 3 numbers"
              , "W_(64 A)^(h (ka + A k))"
              , "k = 0 .. 15, for each the h = 1, 2, 3" )
            ]
      ; "work has 16384 bytes, for the values between the stages."
      ; about_the_stores stores output
      ; direction
      ; about_the_figures
      ]
    ~parameters
    ~library:
      (arithmetic
       @ [ load_record Numbers; write_line output ]
       @ step_b
       @ [ middle_stage; last_stage_of_step_b stores output ])
    (exported symbol parameters body)
;;

(* --- the family --------------------------------------------------------------------- *)

let sizes_of_step_a = [ 4; 8; 16; 32; 64 ]

let kernels () : Zcp_file.t list =
  let for_each_size files = List.concat_map files sizes_of_step_a in
  for_each_size (fun points -> Zcp_stage.both_ways (file_of_pass1 ~points))
  @ for_each_size (fun points -> [ file_of_pass2 ~points ])
  @ for_each_size (fun points ->
    List.map (fun side -> file_side_by_side ~points ~side) [ 1; 2 ])
  @ List.map (fun stores -> step_b_file stores Plane) [ Stored; Streamed; Mixed ]
  @ List.concat_map
      (fun stores ->
         Zcp_stage.both_ways (fun direction -> step_b_file stores (Out direction)))
      [ Stored; Streamed ]
;;
