(* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın *)
(* c2c_il.ml — M8.4: the C2c_il feature module (§9 #36), renamed from
 * codelet_cil.ml — content unchanged (a rename by the doc's own pricing:
 * §9.1 counts C2c_il as a rename, not a decomposition).  Pipeline-hosted
 * INTERLEAVED-COMPLEX (full-IL) codelets.
 *
 * Full IL is THE mainstream layout, not an alternative: interleaved is the
 * default callers expect, it is the natural order + the natural K=1 handling
 * standard, it pays no R2C/C2R packing tax, and roughly 80% of users are on
 * it. Split-complex is the specialization for high-throughput batched work.
 * The goal is IL coverage that is COMPLETE, not partial. This module emits the
 * interleaved family the way the rest of the generator works, replacing
 * codelet_zil.ml's hand-scheduled raw-string emission.
 *
 * KINDS: n1 (solo monolithic), n1t (bailey2 stage-1 leaf, four-step
 * transpose fused into the stores), t2 (bailey2 stage-2 mid, streamed VTW2
 * twiddles) — each in BOTH directions.
 *
 * WHAT IS SHARED WITH THE REST OF THE PIPELINE
 * --------------------------------------------
 *   Schedule.Make  — the SR (Starve-Retire) list scheduler, instantiated on
 *                    THIS module's complex IR via the SCHED_NODE signature.
 *                    Replaces codelet_zil's hand A/B interleaving; the same
 *                    scheduler that drives every split-real codelet. MEASURED
 *                    WIN at large radix: -39% reg-reg moves at r32, -49% at
 *                    r64, -34% stack traffic at r16 vs the hand order.
 *   Isa.*          — every intrinsic is built through the ISA layer, so the
 *                    emitted code is width-parametric (AVX2 today, AVX-512
 *                    by passing a different Isa.t) instead of 486 literal
 *                    _mm256_ calls.
 *
 * WHAT IS *NOT* SHARED — Ir / Algsimp / Dft, and the honest reasons
 * -----------------------------------------------------------------
 * Those are REAL-VALUED by construction: the DAG has already split complex
 * into re/im subtrees, and `of_expr` hard-matches the split-cmul shape, so a
 * packed-complex DAG cannot flow through them. Merging packed-complex kinds
 * into Ir.node_kind was measured at ~150-180 exhaustive-match arms across 7
 * modules (dune's dev profile makes non-exhaustive matches fatal).
 *
 * Do NOT read that as "algsimp is unnecessary" — it is NOT (see
 * regalloc.ml §1/§4 and the measurements in zil_pipeline_port.md §11):
 * fma_lift's real job is to leave gcc no mul+add to fuse, so gcc stops
 * re-scheduling off the SU+GH order and stops churning the register
 * allocator. Disabling it costs +8..22% ops on pow2 and +33..71% on
 * odd/prime.
 *
 * This module does not NEED those passes for two specific reasons:
 *   1. pow2 IL is FMA-shaped BY CONSTRUCTION — the twiddle classes fold
 *      sqrt(1/2) into FMAs and BYTW2 is exactly 1 mul + 1 fma (optimal for a
 *      complex multiply). Verified: mul/fma counts identical to the hand
 *      kernels, reg-reg moves stuck at 2-7. There is no FMA-lift headroom
 *      left to recover.
 *   2. For odd radices the same discipline is delivered by the
 *      CONJUGATE-PAIR construction below (dft_cx_odd + cscale_chain: sign
 *      rides in the opcode, magnitude becomes the FMA constant, 0/±1
 *      weights collapse) — see the ODD/PRIME section. What does NOT exist,
 *      on either the IL or the real side, is true Winograd/Rader
 *      multiplication-minimal structure INSIDE a codelet radix; algsimp
 *      never discovered it for the real side either (dft_recurse
 *      hand-builds the same conjugate-pair shape). That remains the open
 *      math-layer question. (An earlier version of this note claimed emit
 *      hard-fails on non-pow2 — stale since the odd-IL arc landed.)
 *
 * Acknowledged duplication: `dft_cx` below re-expresses the DIT recursion
 * that dft.ml already has for the real-valued side. ~40 lines, no cleverness,
 * but it IS a second copy — keep the twiddle-class selection in sync if the
 * real-side one ever changes. CSE is not lost: hash-consing here gives the
 * same sharing Ir gets (verified by bit-identical output vs the hand kernels).
 *
 * IL PRIMITIVES (the only ops with no real-lane equivalent)
 * ---------------------------------------------------------
 * A vector holds vec_width/2 complex as [re,im,re,im,...]:
 *   complex add/sub  = plain vector add/sub          (Isa.add_pd / sub_pd)
 *   c*x + e (real c) = plain FMA                     (Isa.fmadd_pd)
 *   x * (-i)         = xor(cflip x, _M_IM)   fwd quarter-turn
 *   x * (+i)         = xor(cflip x, _M_RE)   bwd quarter-turn
 *   x * (c + i·s)    = fmadd(cvec, x, mul(svec, cflip x))   -- BYTW2 shape,
 *                      cvec/svec either emit-time VLIT constants (n1) or
 *                      loaded from the streamed VTW2 table (t2).
 * ------------------------------------------------------------------
 * MODULE CARD (codelet_cil.ml — grep "MODULE CARD" for the full set)
 * ROLE: interleaved-complex (full-IL) codelet emitter — solo + bailey2,
 * fwd + bwd, pow2 radices.
 * PIPELINE: cx math -> hash-cons -> Schedule.Make(Node).su_schedule ->
 * Isa-parametric emission.
 * PUBLIC SURFACE: emit ~kind ~dir ~radix ~isa ~uarch
 * (gen_main --cil-n1 / --cil-n1t / --cil-t2 [--cil-bwd]).
 * DEPS: Schedule (functor), Isa, Uarch, Expr (elem_ref labels only).
 * GOTCHA 1: `reset ()` MUST run before each codelet — the hash-cons table
 * and tag counter are module-global, exactly like Ir.reset.
 * GOTCHA 2: bwd conjugation for t2 is TABLE-SIDE (caller passes a conjugated
 * table); the kernel's BYTW2 is bit-for-bit the forward one, only its
 * POSITION moves (pre-butterfly fwd, post-butterfly bwd).
 * ------------------------------------------------------------------ *)

(* Phase 0 decomposition (2026-08-09, byte-identity gated): the IR, the
 * scheduler instance, the math builders, and the renderer now live in
 * cx_ir.ml / cx_sched.ml / cx_math.ml / cx_render.ml. This module keeps the
 * public surface (kinds, emit, emit_k1) and the emission orchestration.
 * The seam for optimizer passes is between the DAG build (Cx_math.dft_small / dft_chain)
 * and Sched.su_schedule below — a cx pass slots there (cx_passes.ml). *)
open Cx_ir
open Cx_math
open Cx_render
module Sched = Cx_sched.Sched

(* Scheduler dispatch: default = the shared SR (byte-identity of every
   shipped emission preserved); VFFT_CX_SCHED=cpl selects the critical-path
   list scheduler (cx_cpl.ml) — the ILP objective for spill-free tangent
   bodies. Racing decides per slot; wisdom ships the winner. *)
let cx_schedule (uarch : Uarch.t) (assigns : (Expr.elem_ref * Cx_ir.t) list) =
  match Sys.getenv_opt "VFFT_CX_SCHED" with
  | Some "cpl" | Some "cpl2" -> Cx_cpl.schedule uarch assigns
  | Some "asis" -> Cx_cpl.schedule_asis assigns
  | _ -> Sched.su_schedule uarch assigns
;;

(* ═══════════════════════════════════════════════════════════════
 *  KINDS
 *
 *   N1   — solo / monolithic leaf: leg-major z in, leg-major z out.
 *   N1T  — bailey2 stage-1 leaf: same butterfly, but the four-step's
 *          TRANSPOSE is fused into the stores (corner-turn), so stage 2
 *          reads columns contiguously and no separate transpose pass is
 *          needed. Output element (leg p, column k) lands at
 *          zout[2*(k*OLs + p)].
 *   T2   — bailey2 stage-2 mid: legs 1..R-1 pre-twiddled from the
 *          streamed VTW2 table (cursor advances one record-set per
 *          column-group), then the same butterfly. Leg-major stores.
 * ═══════════════════════════════════════════════════════════════ *)
type kind =
  | N1
  | N1C (* 2D column-stage leaf: n1 math, count axis = adjacent columns of
           the plane, in-place same-slot BOTH directions
           (docs/roadmap/fft2d_il_c2c_design.md §3). Under --cil-n1ccs
           (colstride, 2026-09-23) the count axis is WHOLE TRANSFORMS at
           pitch Gs -- lane k reads zin[2*(l*Ls + k*Gs)], two transforms per
           vector through the loadu2/storeu2 pairs: the batched row pass of
           the 2D interleaved tier (no per-row door, no per-row prologue,
           full width) and the K-batch form of the mono. *)
  | N1T
  | T2
  | T2C (* 2D column-stage MID: same-slot in-place DIF stage along the
           column axis (fft2d_il_c2c_design.md §3). Legs at Ls = D*N2;
           Gs = N2 row pitch (the in-kernel d-advance); OGs = D digit
           count; one call = one stage over ONE block (driver loops
           blocks). Twiddle W_L^{d*r} applied POST-butterfly BOTH
           directions (DIF; bwd = conjugated driver-built table), one
           16-byte record [c, s] per (d, leg), broadcast at each use. *)
  | RN1 (* the REAL MONO (2026-09-30): the n1 body on REAL input with the
           CCE half output (fwd: outputs 0..R/2 of the DFT of (x, 0)), and on
           the Hermitian half input with REAL output (bwd: bins 0..R/2 loaded,
           bins R/2+1..R-1 the conjugates of their mirrors, the real lane of
           every output stored). One straight-line kernel is the whole small
           real transform: no promote pass, no c2c child, no fold. Monolithic
           only; count = 1 runs the VEX-128 tail (the K=1 solo). *)

let kind_of_string = function
  | "n1" -> N1
  | "n1c" -> N1C
  | "n1t" -> N1T
  | "t2" -> T2
  | "t2c" -> T2C
  | "rn1" -> RN1
  | s ->
    failwith
      (Printf.sprintf "codelet_cil: unknown kind %s (n1 | n1c | n1t | t2 | t2c | rn1)" s)
;;

let kind_name = function
  | N1 -> "n1"
  | N1C -> "n1c"
  | N1T -> "n1t"
  | T2 -> "t2"
  | T2C -> "t2c"
  | RN1 -> "rn1"
;;

(* DIRECTION.
   n1 / n1t bwd are just the inverse butterfly (unnormalized: no 1/N).
   t2 bwd is the exact inverse of t2 fwd. Since fwd computes
     y = DFT(w (.) x)
   the inverse is
     x = conj(w) (.) IDFT(y)
   i.e. the twiddle moves to AFTER the butterfly and is conjugated. We do NOT
   conjugate in-kernel: the caller passes a conjugated table (the same
   table-side convention the split cascade uses for twspb/twqb), so the BYTW2
   apply is bit-for-bit the forward one and only its POSITION changes. *)
type dir =
  | Fwd
  | Bwd

(* Emit a solo (monolithic, twiddle-free) interleaved n1 codelet.
   ABI: the frozen 11-arg z ABI shared with codelet_zil, so emitted files
   are drop-in against the same benches/drivers. *)
(* FORM TAG (2026-08-20) — make the emitted SYMBOL name the FORM, not just the
   kind.  Without it `--cil-split 4.8` and `--cil-split 2.16` emit the SAME
   symbol, which is why nine shipped codelets carry a post-emit `sed` rename in
   their recipe and are corpus-EXCLUDED for it (a sed step cannot round-trip
   through Codelet.to_argv, so the cell can never be a corpus cell, so the
   generated registry cannot declare it either).  It is also what blocks a
   blocked BACKWARD family: t2bt at 4.8 and at 2.16 would collide.

   The tag names the FORM, not the individual flags:
     blocked, not tangent  -> the split digits   (4.8 -> "48", 4.4 -> "44")
     tangent, not blocked  -> "tan"
     tangent AND blocked   -> "w32"              (the wing32 form)

   Placement is AFTER the b/p/t/g letters and BEFORE _log3 — that ordering
   reproduces all nine hand-sed names EXACTLY, which is the acceptance test.

   DEFAULT OFF: every existing emission is byte-identical without the flag, so
   this cannot move the corpus until a recipe opts in. *)
let form_tag_of ~(on : bool) ~(blocked : bool) ~(tangent : bool)
      ~(split : (int * int) option)
  : string
  =
  if not on
  then ""
  else if tangent && blocked
  then "w32"
  else if tangent
  then "tan"
  else if blocked
  then (
    match split with
    | Some (m, p) -> Printf.sprintf "%d%d" m p
    | None -> "")
  else ""
;;

let emit
      ~(log3 : bool)
      ~(pretw : bool)
      ~(colstride : bool)
      ~(gen2 : bool)
      ~(grouploop : bool)
      ~(transposed : bool)
      ~(herm : bool)
      ~(st128 : bool)
      ~(rowloop : bool)
      ~(tangent : bool)
      ~(conj : bool)
      ~(lazy_ : bool)
      ~(form_tag : bool)
      ~(turnst : bool)
      ~(turnst_gs : bool)
      ~(kind : kind)
      ~(dir : dir)
      ~(blocked : bool)
      ~(split : (int * int) option)
      ~(split3 : (int * int * int) option)
      ~(radix : int)
      ~(port : int)
      ~(isa : Isa.t)
      ~(uarch : Uarch.t)
  : string
  =
  (* FP32 (2026-11-10): the interleaved c2c kinds of the power-of-two scope, t2c at other radixes too, and
     nothing else -- n1, n1c, t2c (plain and blocked, and forward with the twiddle before the butterfly: t2cp, the
     stage of the column passes that run in reverse), n1t and t2 (plain and blocked), and the
     backward t2's turned stores t2t / t2tg (plain and blocked). Every other FP32 request
     refuses here, loudly, before any FP64-only rendering can be reached. *)
  let f32 = Isa.is_f32 isa in
  if f32
  then (
    let why =
      if radix < 2 || (radix land (radix - 1) <> 0 && kind <> T2C)
      then Some (Printf.sprintf "the %s kind at radix %d (not a power of two)" (kind_name kind) radix)
      else if kind = RN1
      then Some "the real mono (rn1)"
      else if herm
      then Some "the Hermitian edge (t2csgh / t2csght)"
      else if st128
      then Some "the half stores (--cil-st128, shared/col/half)"
      else if colstride || gen2 || grouploop || transposed
      then Some "the column-stride / flat kinds (t2cs*, n1ccs)"
      else if pretw && kind <> T2C
      then Some "the pre-twiddle placement off the column stage"
      else if rowloop
      then Some "the row loop (rows)"
      else if tangent
      then Some "the tangent bodies"
      else if log3
      then Some "the log3 twiddle sourcing"
      else if (turnst || turnst_gs) && not (kind = T2 && dir = Bwd)
      then Some "a turned store other than the backward t2's (t2t / t2tg)"
      else
        List.find_map
          (fun v ->
             if Sys.getenv_opt v <> None then Some (v ^ " (an FP64 form knob)") else None)
          [ "VFFT_CX_TURN128"; "VFFT_CX_STORE128"; "VFFT_TAIL256"; "VFFT_TAIL512"; "VFFT_CX_WING"
          ; "VFFT_CX_W32TG"; "VFFT_CX_TANGENT" ]
    in
    match why with
    | Some w ->
      failwith
        (Printf.sprintf
           "codelet_cil: no FP32 form for %s at %s. FP32 emits the power-of-two n1 / n1c / t2c / \
            n1t / t2 kinds (plain and blocked), t2c at other radixes too, t2c with the twiddle before the \
            butterfly (t2cp) and the backward t2's turned stores t2t / t2tg"
           w
           isa.Isa.name)
    | None -> ());
  (* THE COSINE AND SINE PARTS (--cil-conj, 2026-11-11, Cx_conj): the body of the monolithic column
     leaf n1c at a power-of-two radix, built so that every output pair shares one swap. Every
     other combination refuses here (the twiddled, blocked and row kinds follow one at a time,
     docs/design/il_avx512_kernel_operations.md). *)
  if conj
  then (
    let why =
      if kind <> N1C
      then Some (Printf.sprintf "the %s kind (n1c only so far)" (kind_name kind))
      else if radix < 4 || radix land (radix - 1) <> 0
      then Some (Printf.sprintf "radix %d (a power of two >= 4)" radix)
      else if blocked || split <> None || split3 <> None
      then Some "the blocked forms"
      else if tangent
      then Some "--cil-tangent"
      else if colstride || gen2 || grouploop || transposed || herm || st128 || rowloop || log3 || pretw
      then Some "a column-stride, flat, half-store, row-loop or twiddle-sourcing form"
      else if turnst || turnst_gs
      then Some "a turned store"
      else None
    in
    match why with
    | Some w -> failwith ("codelet_cil: --cil-conj does not take " ^ w)
    | None -> ());
  (* THE PENDING REAL SCALES (--cil-lazy, 2026-11-11, Cx_lazy): the body of the monolithic column
     leaf n1c at a power-of-two radix, FP64, built on lazy terms -- a constant twiddle leaves a real
     scale on its value and the next butterfly's FMA absorbs it, so the multiplies of the eager form
     disappear (the FP32 one-call kernels' construction, emit_k1). The same scope as --cil-conj;
     the two together refuse until the combined form and its tag are settled. *)
  if lazy_
  then (
    let why =
      if conj
      then Some "--cil-conj (the combined form is not settled)"
      else if f32
      then Some "FP32 (its one-call kernels already build on Cx_lazy)"
      else if kind <> N1C
      then Some (Printf.sprintf "the %s kind (n1c only so far)" (kind_name kind))
      else if radix < 4 || radix land (radix - 1) <> 0
      then Some (Printf.sprintf "radix %d (a power of two >= 4)" radix)
      else if radix > 16 && not blocked
      then
        Some
          (Printf.sprintf
             "a monolithic radix %d (above 16 the column leaf is blocked: b48 / b84 / b88, \
              vfft_il2p_col_forms; a monolithic body spills)"
             radix)
      else if split3 <> None
      then Some "the three-pass blocked form (--cil-split3)"
      else if blocked && (match split with Some (m, _) -> m < 4 | None -> true)
      then Some "a blocked form whose pass-2 DFT is below radix 4 (or no --cil-split)"
      else if (not blocked) && split <> None
      then Some "--cil-split without --cil-blocked"
      else if tangent
      then Some "--cil-tangent"
      else if colstride || gen2 || grouploop || transposed || herm || st128 || rowloop || log3 || pretw
      then Some "a column-stride, flat, half-store, row-loop or twiddle-sourcing form"
      else if turnst || turnst_gs
      then Some "a turned store"
      else None
    in
    match why with
    | Some w -> failwith ("codelet_cil: --cil-lazy does not take " ^ w)
    | None -> ());
  if port < 0 || port > 100 then failwith "codelet_cil: --cil-port takes a percentage 0..100";
  if port > 0 && not f32
  then failwith "codelet_cil: --cil-port is an FP32 setting; an FP64 target refuses it";
  Cx_render.port_pct := port;
  Cx_render.port_seen := 0;
  Cx_render.port_conv := 0;
  Cx_render.port_reset ();
  let elem = Isa.elem isa in
  (* --cil-split3 m.m2.q (2026-10-01): the THREE-PASS blocked form of the
     column leaf, R = m * m2 * q. The two-pass form's pass 1 runs m sub-DFTs
     of p = m2 * q points; at p = 16 a sub-DFT holds more values than the
     file has registers and the compiler spills on its own (116 spills a
     column pair at 128 = 8.16, measured 2026-10-01). Split again, no pass
     holds more than max(m, m2, q) values: every parked value sits in S[].
     To the rest of the emitter it is the split m.p. *)
  let split =
    match split3 with
    | None -> split
    | Some (m, m2, q) ->
      if (kind <> N1C && kind <> RN1) || (not blocked) || colstride || pretw
      then
        failwith
          "codelet_cil: --cil-split3 is the three-pass form of the blocked n1c column leaf or of \
           the blocked real mono";
      if m < 2 || m2 < 2 || q < 2 || m * m2 * q <> radix
      then
        failwith
          (Printf.sprintf
             "codelet_cil: --cil-split3 %d.%d.%d does not factor radix %d"
             m
             m2
             q
             radix);
      Some (m, m2 * q)
  in
  (* --cil-st128 (2026-10-01): the column leaf's plane STORES leave as two
     128-bit halves (Cx_render.store128 on AZoutLeg) -- the 2D real column
     pass runs at the odd CCE pitch hp1 = N2/2 + 1, where a 256-bit store of a
     column pair crosses a cache line on every other row. The forward n1c leaf
     only (the 2D real r2c leaf, in place, storing last): the measured cost of
     the odd pitch is on the leaf's stores (the mids lose ~3% to it), and the
     halves cost the mids 9-16% everywhere. The backward leaf (c2r's first
     stage, out of place into its scratch plane) is a separate question. *)
  if st128 && (kind <> N1C || colstride)
  then failwith "codelet_cil: --cil-st128 is the n1c column leaf's store edge (plain or blocked)";
  if st128 && dir = Bwd
  then failwith "codelet_cil: --cil-st128 is the forward leaf's (the 2D real r2c column pass); no backward twin";
  if st128 && isa.Isa.vec_width <> 4
  then failwith "codelet_cil: --cil-st128 renders at 256 bits (the halves of a column pair)";
  (* Required, not optional: an optional arg here cannot be erased (OCaml
     warning 16), and making the policy explicit at every call site is better
     anyway. Only T2 streams a runtime table, so log3 is meaningless on the
     other kinds — refuse rather than silently ignore. *)
  (* THE BLOCKED REAL MONO (2026-10-06): rn1 takes the blocked construction
     (emit_blocked) on its own edges -- the real legs enter pass 1 through
     laddr, the backward's CCE bins and their Hermitian mirrors likewise; pass
     2 stores through oaddr and keeps the forward's CCE half only (keep_out,
     applied per pass as the scheduled sinks). Its remainder arm is the
     blocked passes at VEX-128: zrm calls the mono with count = 1, so the
     tail is the kernel there. *)
  if log3 && kind <> T2
  then
    failwith
      "codelet_cil: --cil-log3 applies to the T2 mid only (it is a sourcing policy for \
       the streamed VTW2 table; n1/n1t carry no runtime twiddles)";
  (* t2cs = the column-stride tail form of the T2 mid, fwd only for now
     (2026-09-04, il_flatdit.h: the flat chain's D < vw stages). *)
  if colstride && ((kind <> T2 && kind <> N1C) || log3 || blocked || turnst || turnst_gs)
  then
    failwith
      "codelet_cil: --cil-t2cs is the plain T2 fwd mid with column-stride addressing and \
       --cil-n1ccs the n1c leaf with it (lanes = whole transforms at pitch Gs); \
       no log3/blocked/turn on either (they would be new forms, not these kinds)";
  (* gen2 rides the column-stride tail kind only (t2csg): its two-table
     stream replaces the per-pair records that kind would otherwise read. *)
  if gen2 && not colstride
  then failwith "codelet_cil: --cil-t2csg (gen2) is the t2cs tail kind's twiddle policy";
  (* t2csgn (2026-09-05): t2csg with the in-kernel GROUP LOOP over a
     natural-base table — the flat DIT's count-1 last stage in ONE call
     (blocks per call was the lever: ~20-80 ns per t2csg call at one group
     per call). The body is the t2csg kernel emitted static always_inline;
     the exported symbol is the wrapper (the msg group-loop precedent). *)
  if grouploop && not gen2
  then failwith "codelet_cil: --cil-t2csgn is the t2csg tail kind with the in-kernel group loop";
  (* BACKWARD tails (2026-09-05): the flat DIT's inverse is the CONJUGATE
     pipeline (same stage order, conj tables driver-side, IDFT blocks), so a
     backward tail is PRE-twiddle by definition — the placement --cil-pretw
     forces on a backward T2 (dft.ml: DIF x Bwd = PRE). Forced here, never
     spelled on the cell: t2cs/t2csg/t2csgn _bwd carry no "p" tag. *)
  (* TRANSPOSED tails (2026-09-05): the scrambled class's backward consumes
     the comb by running the stages in reverse, each transposed — the T2
     backward's own placement (IDFT then conj POST-twiddle), so the pre
     forcing is skipped. Backward only; the symbol carries a "t". *)
  if transposed && (not colstride || dir <> Bwd)
  then failwith "codelet_cil: --cil-t2csgt / --cil-t2csgnt are backward column-stride tails";
  (* the HERMITIAN last stage of the real flat DIT (2026-10-01): t2csgn whose
     store edge writes the half spectrum (fwd), and the transposed t2csgnt
     whose load edge reads it (bwd). Cx_render.herm renders the edges. *)
  if herm && not (grouploop && ((dir = Fwd && not transposed) || (dir = Bwd && transposed)))
  then failwith "codelet_cil: --cil-t2csgh is the forward t2csgn, --cil-t2csght the backward t2csgnt, with the Hermitian edge";
  (* the Hermitian edge renders at 512, 256 and 128 bits (Cx_render.render_load /
     render_store); a wider vector would take the plain column-stride edge,
     the legs above R/2 stored (fwd) or loaded (bwd) past the half spectrum
     with no mirror or conjugate *)
  if herm && isa.Isa.vec_width > 8
  then failwith "codelet_cil: --cil-t2csgh / --cil-t2csght render the Hermitian edge at 512 / 256 / 128 bits only";
  (* the in-kernel ROW LOOP (2026-09-23): the lane loop (wide + tail) wrapped in
     a loop over rows. The row-loop ABI on the frozen 11-arg signature: count =
     TOTAL lanes = rows x Ls; Ls = the leg stride = the lanes per row (the
     two-pass identity: a stage's legs are strided by the other factor, which is
     its lane count); Gs = the INPUT row pitch; OGs = the OUTPUT row pitch; OLs
     the output leg / turn stride as before. One call = the stage over count/Ls
     rows, lanes contiguous within a row, the T2 cursor derived from k so it
     restarts per row. The batched two-pass row route of the 2D tier (its leaf
     n1t, mid t2, backward t2t + n1), staged through a contiguous scratch.
     Plain and tangent bodies only: t2c has its own digit loop on Gs/OGs, the
     column-stride and group-loop tails their own addressing, blocked its own
     pass loop, log3 rides t2c, the leg-strided turn owns OGs. *)
  if rowloop && (kind = T2C || colstride || grouploop || blocked || log3 || turnst_gs)
  then
    failwith
      "codelet_cil: --cil-rowloop wraps the plain n1 / n1t / t2 (+turnst) lane loop in a row \
       loop (count = rows x Ls lanes, in pitch Gs, out pitch OGs); not with t2c, \
       column-stride, group loop, blocked, log3, turnst-gs";
  let pretw = pretw || (colstride && kind = T2 && dir = Bwd && not transposed) in
  Cx_render.colstride := colstride;
  Cx_render.store128 := st128 || Cx_render.store128_env;
  Cx_render.herm := (if herm then (if transposed then 2 else 1) else 0);
  Cx_render.herm_hl := radix / 2;
  Cx_render.herm_main_vw := isa.Isa.vec_width;
  if kind = T2C && (turnst || turnst_gs)
  then
    failwith
      "codelet_cil: t2c takes no turned store (2D has no corner turn); \
       blocked and tangent are the raced body variants \
       (fft2d_il_c2c_design.md 2a).";
  (* t2c PRE-twiddle at fwd = "t2cp" (2026-09-04, the flat mixed-radix DIT
     chain, docs/design/odd_n_cascade_geometry.md): the same per-digit
     broadcast records applied BEFORE the forward butterfly — a stage whose
     twiddle depends only on the block's slow digits (one digit per call).
     bwd t2c is pre-twiddle already (the Hermitian transpose), so pretw on
     the bwd side would emit the same body under a second name: refused. *)
  (* t2cp BACKWARD (2026-09-05) = the TRANSPOSE of t2cp: IDFT block, then the
     conjugated twiddle on the OUTPUT legs (POST). It is the scrambled
     class's backward mid in the flat DIT (the comb is consumed by running
     the stages in reverse, each transposed). Placement: --cil-pretw on T2C
     TOGGLES the direction's default (fwd post -> pre = t2cp; bwd pre -> post
     = t2cp_bwd), see pre_tw below. *)
  let ctx =
    make_ctx
      ~tw_group:(kind = T2C)
      ~tw_log3:log3
      ~tw_pre:pretw
      ~tw_gen2:gen2
      ~colstride
      ~st_turn:(turnst || turnst_gs)
      ~st_turn_gs:turnst_gs
      ~tangent
      ~rotfma:
        (rotfma_default
           ~isa_name:isa.Isa.name
           ~radix
           ~factored:
             (!Cx_math.odd_ct_enabled && radix mod 2 = 1 && Cx_math.odd_spf radix <> radix))
  in
  let vw = isa.Isa.vec_width in
  if vw mod 2 <> 0 then failwith "codelet_cil: interleaved needs an even vec_width";
  let per = vw / 2 in
  (* gen2: the base records per pair (T1) and per group (T2) — 1 for the
     shipped "chain" policy, more under VFFT_CX_GEN2POL (cx_render.ml). *)
  let g2pol = if ctx.tw_gen2_pol = "" then gen2_default_policy radix else ctx.tw_gen2_pol in
  let nb2 = if ctx.tw_gen2 then gen2_nbase g2pol radix else 1 in
  let gen2_t2_decls (nisa : Isa.t) (suf : string) : string =
    if g2pol = "chain"
    then
      Printf.sprintf
        "    %s\n    %s\n"
        (Isa.const_decl nisa ("_wgc" ^ suf) (Isa.loadu_pd nisa "tw_im[0]"))
        (Isa.const_decl nisa ("_wgs" ^ suf) (Isa.loadu_pd nisa (Printf.sprintf "tw_im[%d]" vw)))
    else
      String.concat
        ""
        (List.init nb2 (fun t ->
           Printf.sprintf
             "    %s\n    %s\n"
             (Isa.const_decl
                nisa
                (Printf.sprintf "_wgc%d%s" t suf)
                (Isa.loadu_pd nisa (Printf.sprintf "tw_im[%d]" (t * 2 * vw))))
             (Isa.const_decl
                nisa
                (Printf.sprintf "_wgs%d%s" t suf)
                (Isa.loadu_pd nisa (Printf.sprintf "tw_im[%d]" ((t * 2 * vw) + vw))))))
  in
  (* complex per vector *)
  if (kind = N1T || ctx.st_turn) && (per < 2 || per land (per - 1) <> 0)
  then
    (* The corner-turn store transposes per x per complex blocks with
       log2(per) rounds of Isa.cx_deint_pd (Cx_math.turn_transpose): any
       power-of-two per >= 2 (avx2 = 2, avx512 = 4). *)
    failwith "codelet_cil: the corner-turn store needs a power-of-two complex count per vector";
  (* RADIX GATE: >= 2 only. Pow2 -> dft_cx, odd -> conjugate pair, and (as
     of 2026-07-29) EVEN COMPOSITES -> dft_small's mixed radix-2 recursion
     bottoming out in the odd builder — the old "would drop legs" refusal
     described dft_cx alone, which the dispatcher no longer exposes to
     mixed halves. *)
  if radix < 2 then failwith "codelet_cil: radix must be >= 2";
  (* --cil-lazy: the construction per size (radix 4, split radix or radix 2, the fewest operations
     by dry run). Cx_lazy.strategies builds and discards DAGs, so it runs BEFORE this kernel's own
     reset and builds (Cx_lazy's GOTCHA). 512 bits has no addsub: p + i z is one FMA there. *)
  let lazy_st =
    if lazy_
    then (
      Cx_lazy.addsub := Isa.bits isa <= 256;
      Some (Cx_lazy.strategies ~bwd:(dir = Bwd) ~per radix))
    else None
  in
  reset ();
  let sign = if dir = Fwd then `Fwd else `Bwd in
  (* Position is independent of direction — see `tw_pre`. `--cil-pretw` forces
     PRE on a backward T2, which is the combination the pure-IL inverse needs. *)
  let pre_tw =
    (kind = T2 && (dir = Fwd || ctx.tw_pre)) || (kind = T2C && (dir = Bwd) <> ctx.tw_pre)
  in
  (* T2C fwd is DIF: butterfly THEN stage twiddle W_L^{d*r}. T2C bwd is
     the HERMITIAN TRANSPOSE stage (the matched-roundtrip law — bwd
     consumes fwd's comb): conjugated table (DRIVER-side, never text
     derivation) applied PRE-butterfly; the driver runs the stages in
     REVERSE order. *)
  let post_tw =
    (kind = T2 && dir = Bwd && not ctx.tw_pre) || (kind = T2C && (dir = Fwd) <> ctx.tw_pre)
  in
  (* ODD BLOCKED (2026-09-23): the odd direct DFT emitted as PASSES (see
     emit_odd_blocked below). Block width VFFT_CX_ODDBLK (default 6, 0 =
     off), from radix VFFT_CX_ODDBLK_MIN (default 9). Leg-major store kinds
     only; the --cil-oddct factored form and the tangent bodies keep theirs. *)
  let oddblk_bw =
    match Sys.getenv_opt "VFFT_CX_ODDBLK" with
    | Some v -> (try int_of_string v with _ -> 6)
    | None -> 6
  in
  let oddblk_min =
    match Sys.getenv_opt "VFFT_CX_ODDBLK_MIN" with
    | Some v -> (try int_of_string v with _ -> 9)
    | None -> 9
  in
  (* The odd blocked form's FRAME at 256 bits. ROLL: the term loops stay
     rolled (#pragma GCC unroll 1) and S[] is 64-B aligned. Unrolled (gcc
     does it at h <= ~16), the loops index S[] by constants, S[] dissolves
     into registers, and gcc spills them to its own slots -- only 16-B
     aligned under the Win64 ABI, so every 32-B spill splits a line in one of
     the two stack states a caller can hand the kernel (radix-29 t2: 797 vs
     1153 ns on the caller's rsp alone). P1: PASS 1 in pair order (see
     emit_odd_blocked). Both leave every output bit unchanged. Taken where
     they measured faster in the worse stack state (the tail_policy
     harness, n1 / t2 at radix 9..47): P1 on the twiddled kinds at every
     radix and on the twiddle-free ones from radix 23; ROLL on the twiddled
     kinds from radix 21 and the twiddle-free ones from radix 37. Below
     those the unrolled form fits the 16 registers and is the faster.
     VFFT_CX_ODDROLL / VFFT_CX_ODDP1 = 1 or 0 override. *)
  let twiddled = pre_tw || post_tw in
  let frame_knob name rule =
    match Sys.getenv_opt name with
    | Some "1" -> true
    | Some "0" -> false
    | _ -> vw <= 4 && rule
  in
  let odd_roll = frame_knob "VFFT_CX_ODDROLL" (if twiddled then radix >= 21 else radix >= 37) in
  let odd_p1 = frame_knob "VFFT_CX_ODDP1" (twiddled || radix >= 23) in
  let odd_blocked =
    (not blocked)
    && kind <> RN1
    && radix mod 2 = 1
    && radix >= oddblk_min
    && oddblk_bw > 0
    && (not (kind = N1T || ctx.st_turn || ctx.st_turn_gs))
    && (not ctx.tangent)
    && (not (!Cx_math.odd_ct_enabled && Cx_math.odd_spf radix <> radix))
    && not (radix = 5 && !Cx_math.winograd_enabled)
  in
  (* COMPLETE-IR (2026-08-09): monolithic inputs are CLoad nodes carrying
     their symbolic address — the load edge prints FROM the DAG instead of
     inventing the string. Created in the same order cin was, so every tag
     (= every zN name) is unchanged: byte-identity by construction. *)
  (* WING-T2 FULL KERNEL (VFFT_CX_WING + tangent + T2 + R16 + Fwd): the wing
     construction owns its loads AND the streamed BYTW2 ingest, emitted in the
     ORIGIN's listing order, so asis reproduces the hand kernel's interleaved
     load/ingest/butterfly stream (peak 15). Bypasses the normal input+ingest
     pre-pass, which front-loads all 16 ingests and forces peak 16. *)
  (* THE REAL MONO's edges (RN1): leg l loads as a real lane (fwd) or, on the
     backward, as the CCE bin l for l <= R/2 and the conjugate of bin R-l
     above; outputs store as CCE bins 0..R/2 (fwd) or as real lanes (bwd).
     Every other kind keeps the leg forms, so nothing else changes. *)
  let half = radix / 2 in
  let laddr (l : int) : caddr =
    if kind <> RN1
    then AZinLeg l
    else if dir = Fwd
    then AZinReal l
    else if l <= half
    then AZinLeg l
    else AZinHerm (l, radix)
  in
  let oaddr (l : int) : caddr = if kind = RN1 && dir = Bwd then AZoutReal l else AZoutLeg l in
  let keep_out (l : int) : bool = (not (kind = RN1 && dir = Fwd)) || l <= half in
  let use_wing_t2 =
    kind = T2 && dir = Fwd && radix = 16 && ctx.tangent && ctx.wing_enabled
  in
  let outs =
    if use_wing_t2
    then Cx_math.dft_cx16_wing_t2 ()
    else (
      let inputs =
        Array.init radix (fun i ->
          (* T2 fwd PRE-twiddles legs 1..R-1 from the streamed table; leg 0 is
             untwiddled (w^0 = 1), which is why records start at leg 1. *)
          if pre_tw && i > 0 then ctwl i (cload (laddr i)) else cload (laddr i))
      in
      if conj
      then Cx_conj.dft ~sign radix inputs
      else (
        match lazy_st with
        | Some st ->
          (* plain terms in; each output materialized (one multiply where a scale is still
             pending) THE MOMENT IT EXISTS, through dft's out callback: its node is built next
             to the output's, so in construction order (the lazy kernels' schedule, below) it
             is stored and dies early instead of living to the end of the body *)
          let mats = Array.make radix None in
          let (_ : Cx_lazy.term array) =
            Cx_lazy.dft
              ~out:(fun k t -> mats.(k) <- Some (Cx_lazy.mat t))
              ~bwd:(dir = Bwd)
              ~st
              (Array.map (Cx_lazy.plain_of ~per) inputs)
          in
          Array.map
            (function
              | Some z -> z
              | None -> failwith "codelet_cil: --cil-lazy: an output the DFT did not report")
            mats
        | None -> dft_small ~sign ~ctx radix inputs))
  in
  (* T2 bwd POST-twiddles: conj(w) (.) IDFT(y). Same BYTW2 apply, same table
     slots, just after the butterfly — see the `dir` note above. *)
  let outs =
    if post_tw then Array.mapi (fun i e -> if i > 0 then ctwl i e else e) outs else outs
  in
  (* Label outputs with Expr.elem_ref so the shared scheduler can identify
     sinks; only the index is meaningful here (one complex output per leg). *)
  let assigns = Array.to_list (Array.mapi (fun i e -> Expr.Output (i, true), e) outs) in
  (* the real mono's forward keeps the CCE half: the scheduler sees only
     those sinks, so the other half's arithmetic is never emitted *)
  let assigns =
    List.filter
      (fun (eref, _) ->
         match eref with
         | Expr.Output (i, _) -> keep_out i
         | _ -> true)
      assigns
  in
  (* THE PIPELINE SEAM: every cil body flows through the cx pass cascade
     between construction and scheduling — cil is pipeline-hosted. *)
  let assigns =
    Cx_pipeline.prepare_codelet
      ~who:(Printf.sprintf "r%d_%s" radix (kind_name kind))
      ~uarch
      assigns
  in
  (* --cil-lazy kernels keep their construction order (the asis schedule) unless VFFT_CX_SCHED
     names another: measured on the 6980P, it spills the least of the three (radix 64: 692 zmm
     spills against SR's 926 and CPL's 1211), and with the outputs materialized at the out callback
     the order also stores each output early. *)
  let scheduled =
    if lazy_ && Sys.getenv_opt "VFFT_CX_SCHED" = None
    then Cx_cpl.schedule_asis assigns
    else cx_schedule uarch assigns
  in
  let rot_dead_mono = rotfma_dead ~ctx ~roots:(List.map snd assigns) (List.map snd scheduled) in
  (* LEG-LOAD TAGS FOR THE NARROW TAIL, captured HERE and not at the tail.
     The tail body renders `scheduled` at VEX-128 and must name the same zN
     variables it does. On the BLOCKED path emit_blocked runs first, and each
     of its emit_pass calls does `reset ()` -- which clears the hashcons AND
     sets next_tag back to 0 -- so a `cload (AZinLeg l)` issued down there
     would mint fresh tags that collide with the ones already inside
     `scheduled`. Capturing before the fork is the whole difficulty of giving
     blocked a tail.
     On the MONOLITHIC path nothing has reset, so this is a hashcons hit and
     the tag is identical to what the tail computed inline before -- the
     existing monolithic files stay byte-identical. *)
  let leg_tags = Array.init radix (fun l -> (cload (laddr l)).tag) in
  let tbl : consts = Hashtbl.create 16 in
  (* Render the body first: it populates the constant table that the file
     preamble must declare. *)
  let body = Buffer.create 4096 in
  (* ─── THE TURNED STORE OF ONE LEG GROUP (width-generic) ────────────
     legs = r <= per ADJACENT legs l0 .. l0+r-1, each vector holding the
     iteration's per columns. Column c of the group lands contiguously at
     zout[2*((k+c)*OLs + l0)] (AZoutTurn (l0, c)).
       r = 1       : quarter scatter — complex lane c of the leg to column
                     c (Isa.cx_part_pd; store-form extracts, no shuffle).
                     At per = 2 this is the historical odd-leg CLo/CHi edge.
       r >= 2      : Cx_math.turn_transpose (log2(per) CTurn rounds; the
                     non-final rounds declared first), column c stored
                     whole (r = per) or as its r-lane prefix
                     (Isa.storeu_cx_prefix). At per = 2 this is exactly the
                     paired permute2f128 0x20/0x31 edge, byte-for-byte. *)
  let turned_group_store (dst : Buffer.t) ~(l0 : int) (legs : t array) : unit =
    let r = Array.length legs in
    if f32 && r = 1
    then
      (* FP32 lone leg: complex lane c (one 64-bit unit) to column c, a movlps / movhps
         each. Unreachable for power-of-two radixes (r is a power of two >= 2). *)
      for c = 0 to per - 1 do
        let q = cpart legs.(0) c in
        let (_ : t) = cstore (AZoutTurn (l0, c)) q in
        Buffer.add_string
          dst
          (Printf.sprintf
             "        %s;\n"
             (Isa.storeu_cx_lane isa (addr_str (AZoutTurn (l0, c))) (Printf.sprintf "z%d" legs.(0).tag) c))
      done
    else if f32 && Isa.bits isa = 256
    then (
      (* FP32 AVX2 (per = 4): the HALF-STORE corner turn. One unpack round on 64-bit units
         (one complex) pairs legs (2j, 2j+1): lo_j = [L2j c0, L2j+1 c0 | L2j c2, L2j+1 c2],
         hi_j = [.. c1 .. | .. c3 ..]; then 128-bit unit q of lo_j (hi_j) IS legs 2j, 2j+1 of
         column 2q (2q+1), stored whole: cast / store-form vextractf128 stores, no
         permute2f128 -- one shuffle per leg vector and two 16-byte stores per column pair
         of legs. The FP32 prototype measured these half stores 10-24 % faster than
         vperm2f128 + 32-byte stores in its transposes (2026-11-08). Column c of the group
         lands at zout[2*((k+c)*OLs + l0)], legs l0 .. l0+r-1. *)
      if r mod 2 <> 0
      then
        failwith
          (Printf.sprintf "codelet_cil: the FP32 half-store turn pairs legs; a group of %d legs" r);
      let pairs =
        Array.init (r / 2) (fun j ->
          let lo = cunpack legs.(2 * j) legs.((2 * j) + 1) false
          and hi = cunpack legs.(2 * j) legs.((2 * j) + 1) true in
          List.iter
            (fun (x : t) ->
               Buffer.add_string
                 dst
                 (Printf.sprintf
                    "        %s\n"
                    (Isa.const_decl isa (Printf.sprintf "z%d" x.tag) (render ~ctx isa tbl x))))
            [ lo; hi ];
          lo, hi)
      in
      for c = 0 to per - 1 do
        Array.iteri
          (fun j ((lo : t), (hi : t)) ->
             let src = if c land 1 = 0 then lo else hi in
             Buffer.add_string
               dst
               (Printf.sprintf
                  "        %s;\n"
                  (Isa.storeu_cx_unit
                     isa
                     (addr_str (AZoutTurn (l0 + (2 * j), c)))
                     (Printf.sprintf "z%d" src.tag)
                     (c / 2))))
          pairs
      done)
    else if r = 1
    then
      for c = 0 to per - 1 do
        let q = cpart legs.(0) c in
        let (_ : t) = cstore (AZoutTurn (l0, c)) q in
        Buffer.add_string
          dst
          (Printf.sprintf
             "        %s;\n"
             (render_store Isa.sse2 (AZoutTurn (l0, c)) (render ~ctx isa tbl q)))
      done
    else (
      let cols, inter = Cx_math.turn_transpose ~per legs in
      List.iter
        (fun (x : t) ->
           Buffer.add_string
             dst
             (Printf.sprintf
                "        %s\n"
                (Isa.const_decl isa (Printf.sprintf "z%d" x.tag) (render ~ctx isa tbl x))))
        inter;
      Array.iteri
        (fun c (col : t) ->
           let ad = AZoutTurn (l0, c) in
           let (_ : t) = cstore ad col in
           Buffer.add_string
             dst
             (Printf.sprintf
                "        %s;\n"
                (if r = per
                 then render_store isa ad (render ~ctx isa tbl col)
                 else Isa.storeu_cx_prefix isa (addr_str ad) (render ~ctx isa tbl col) r)))
        cols)
  in
  (* ─── ONE SCHEDULED PASS ──────────────────────────────────────────
     Build a sub-DAG, run it through the SHARED scheduler, and emit
     loads / defs / stores for it. Used by the BLOCKED construction,
     which is several passes joined through a spill array.

     Each pass calls `reset ()`, so tag numbering (and therefore the
     `zN` variable names) RESTARTS — every pass must therefore be
     emitted inside its own C brace scope, and fully emitted before the
     next pass begins. Same discipline as sterm2's two DAGs. *)
  (* Per-pass lazy load/store (VFFT_CX_LAZYLOAD / VFFT_CX_LAZYSTORE, default
     OFF => the up-front loads + batched stores below => byte-identical to
     every existing blocked kernel). Ports the mono peak-pressure fix into the
     blocked passes: interleaving each pass's loads with compute and storing
     its outputs the moment they are ready frees registers so gcc hoists the
     loop-invariant constants (the R16 lesson: rip-const 27->4). ~lazy_store
     is opt-in per caller because the corner-turned N1T store pairs groups and
     must NOT be interleaved per-index. *)
  (* The leg accesses of a pass. A remainder pass under LS_masked reaches
     zin / zout through the mask; S[] and the twiddle stream stay whole
     vectors (both are padded to whole vectors). *)
  let pass_load (isa : Isa.t) (mode : Isa.ls_mode) (a : caddr) : string =
    match mode, a with
    | Isa.LS_masked _, (AZinLeg _ | AZoutLeg _) -> Isa.loadu_pd ~mode isa (addr_str a)
    | _ -> render_load isa a
  in
  let pass_store (isa : Isa.t) (mode : Isa.ls_mode) (a : caddr) (v : string) : string =
    match mode, a with
    | Isa.LS_masked _, (AZinLeg _ | AZoutLeg _) -> Isa.storeu_pd ~mode isa (addr_str a) v
    | _ -> render_store isa a v
  in
  (* ~body ~isa ~mode ~msuf ~tw_vw target a pass: emit_pass (below) is the
     bulk loop at the kernel's own width; the blocked remainder arms (see
     tail_policy) emit the same passes into their own buffer at the tail's
     width. *)
  let emit_pass_to_k
        ~(keep : int -> bool)
        ~(body : Buffer.t)
        ~(isa : Isa.t)
        ~(mode : Isa.ls_mode)
        ~(msuf : string)
        ~(tw_vw : int)
        ~(lazy_store : bool)
        ~(label : string)
        ~(nin : int)
        ~(laddr_of : int -> caddr)
        ~(build : t array -> t array)
        ~(store : int -> t -> unit)
    : unit
    =
    reset ();
    let ll = Sys.getenv_opt "VFFT_CX_LAZYLOAD" = Some "1" in
    let ls = lazy_store && Sys.getenv_opt "VFFT_CX_LAZYSTORE" = Some "1" in
    (* COMPLETE-IR: pass inputs are CLoad nodes carrying their address
       (same creation order cin had ⇒ same tags ⇒ same zN names). *)
    let ins = Array.init nin (fun i -> cload (laddr_of i)) in
    let outs = build ins in
    let assigns = Array.to_list (Array.mapi (fun i e -> Expr.Output (i, true), e) outs) in
    (* the kept sinks only (the real mono's forward keeps the CCE half): the
       scheduler never sees the others' arithmetic; every other caller keeps all *)
    let assigns =
      List.filter
        (fun (eref, _) ->
           match eref with
           | Expr.Output (i, _) -> keep i
           | _ -> true)
        assigns
    in
    let assigns = Cx_pipeline.prepare_codelet ~who:label ~uarch assigns in
    let sch = cx_schedule uarch assigns in
    let rot_dead = rotfma_dead ~ctx ~roots:(List.map snd assigns) (List.map snd sch) in
    Buffer.add_string body (Printf.sprintf "        { /* %s */\n" label);
    (* up-front loads only when NOT lazy *)
    if not ll
    then
      Array.iteri
        (fun i (e : t) ->
           Buffer.add_string
             body
             (Printf.sprintf
                "        %s\n"
                (Isa.const_decl
                   isa
                   (Printf.sprintf "z%d" e.tag)
                   (* render_load, not a bare loadu: the COLUMN-STRIDE kinds
                      (the t2cs kinds) load each leg as the (k, k+1) column pair at
                      stride Gs, and a full-width load there reads column k's
                      neighbour instead of column k+1 (found by flatdit_gate
                      the day the odd blocked passes reached them, 2026-09-23;
                      the pow2 blocked form refuses those kinds). Byte-identical
                      elsewhere: render_load falls back to the same string. *)
                   (pass_load isa mode (laddr_of i)))))
        ins;
    let load_emitted : (int, unit) Hashtbl.t = Hashtbl.create 64 in
    let emit_load_p (l : t) =
      match l.node with
      | CLoad a when ll && not (Hashtbl.mem load_emitted l.tag) ->
        Hashtbl.replace load_emitted l.tag ();
        Buffer.add_string
          body
          (Printf.sprintf
             "        %s\n"
             (Isa.const_decl
                isa
                (Printf.sprintf "z%d" l.tag)
                (pass_load isa mode a)))
      | _ -> ()
    in
    let stored : (int, unit) Hashtbl.t = Hashtbl.create 32 in
    let seen : (int, unit) Hashtbl.t = Hashtbl.create 256 in
    List.iter
      (fun ((eref : Expr.elem_ref option), (e : t)) ->
         if ll then List.iter emit_load_p (Cx_sched.Node.preds e);
         (match e.node with
          | CIn _ | CLoad _ -> ()
          | _ ->
            if not (Hashtbl.mem seen e.tag || Hashtbl.mem rot_dead e.tag)
            then (
              Hashtbl.replace seen e.tag ();
              Buffer.add_string
                body
                (Printf.sprintf
                   "        %s\n"
                   (Isa.const_decl
                      isa
                      (Printf.sprintf "z%d" e.tag)
                      (render ~ctx ~mode ~tw_vw ~msuf isa tbl e)))));
         if ls
         then (
           match eref with
           | Some (Expr.Output (i, _)) ->
             store i e;
             Hashtbl.replace stored i ()
           | _ -> ()))
      sch;
    Array.iteri (fun i (e : t) -> if keep i && not (Hashtbl.mem stored i) then store i e) outs;
    Buffer.add_string body "        }\n"
  in
  let emit_pass_to ~body ~isa ~mode ~msuf ~tw_vw ~lazy_store ~label ~nin ~laddr_of ~build ~store =
    emit_pass_to_k
      ~keep:(fun _ -> true)
      ~body ~isa ~mode ~msuf ~tw_vw ~lazy_store ~label ~nin ~laddr_of ~build ~store
  in
  (* ─── BLOCKED (2-pass) construction ──────────────────────────────
     Straight-line radix-R needs R values live at once; there are only 16
     vector registers, so from R=16 up gcc spills hard — MEASURED stack
     traffic per kernel: r8 12-14, r16 35-53, r32 158-197, r64 537-554.
     Blocking splits the DIT recursion at its natural seam: the even-leg
     half-DFT and the odd-leg half-DFT each need only R/2 live, are emitted
     as separate scheduled passes, and park to a small function-scope spill
     array; a third pass reloads pairs and runs the top-level butterfly.
     Peak live drops R -> R/2, which is what makes r32/r64 usable as chain
     stages at all. Mirrors codelet_zil's emit_z_blocked_body, but each pass
     is scheduled by the SHARED scheduler and the twiddles stay compile-time
     constants. *)
  let emit_blocked ?(body = body) ?(isa = isa) ?(mode = Isa.LS_vector) ?(msuf = "") ?(tw_vw = 0) () =
    (* the pass target: the bulk loop by default; the blocked remainder arm
       (tail_blocked) re-emits the same passes into its own buffer at the
       tail's width. S[] keeps the bulk loop's slot spacing (vw). *)
    let emit_pass = emit_pass_to ~body ~isa ~mode ~msuf ~tw_vw in
    let emit_pass_k ~keep = emit_pass_to_k ~keep ~body ~isa ~mode ~msuf ~tw_vw in
    (* Cooley-Tukey split R = m * p, decimating legs by residue mod m:
         n = a*m + i    ->   A_i[j] = DFT_p over a of x[a*m+i]
         X[j + p*k2]    =   DFT_m over i of ( A_i[j] * W_R^{i*j} )
       PASS 1 emits m sub-DFTs of size p (each needs only p live) parking to
       S[i*p + j]; PASS 2 emits p groups, each reloading m values, applying
       the compile-time W_R^{i*j}, and running an m-point DFT.
       m = 2 is the plain halving (its DFT_2 is exactly butterfly_pair);
       m = 8 at R=64 is the 8x8 form — needed because halving 64 leaves
       32-point halves that still spill. Peak live goes R -> max(p, m). *)
    (* THE SPLIT IS A PLAN INPUT, NOT AN EMITTER DECISION.
       For pow2 the historical rule is kept verbatim so every existing kernel
       stays byte-identical. For a NON-pow2 radix there is no defensible
       default — `radix / m` with a hand-picked m would either truncate (odd
       radix, integer division) or re-commit the "squarest split" mistake this
       same file records under emit_k1: a factorization invented inside an
       emitter, which contradicted the calibrated chains and caused measured
       losses. So a non-pow2 blocked emission REQUIRES an explicit ~split, and
       the emitter only VALIDATES it. *)
    let m, p =
      match split with
      | Some (sm, sp) ->
        if sm < 2 || sp < 2 || sm * sp <> radix
        then
          failwith
            (Printf.sprintf
               "codelet_cil: --cil-split %d.%d does not factor radix %d (need m,p >= 2 \
                and m*p = radix)"
               sm
               sp
               radix);
        sm, sp
      | None ->
        if radix land (radix - 1) <> 0
        then
          failwith
            (Printf.sprintf
               "codelet_cil: --cil-blocked at radix %d needs an explicit --cil-split \
                m.p. There is no defensible default for a non-pow2 radix, and the \
                factorization is a PLAN input, not an emitter decision."
               radix)
        else (
          let m = if radix >= 64 then 8 else 2 in
          m, radix / m)
    in
    if m * p <> radix then failwith "codelet_cil: blocked split must multiply to radix";
    let pi = 4.0 *. atan 1.0 in
    let sgn = if dir = Fwd then -1.0 else 1.0 in
    (* PASS 1: sub-DFT i over legs { a*m + i } *)
    (match split3 with
     | None ->
    (* PASS 1: sub-DFT i over legs { a*m + i } *)
    for i = 0 to m - 1 do
      emit_pass
        ~lazy_store:true
        ~label:
          (Printf.sprintf
             "PASS 1.%d: legs {a*%d+%d} -> S[%d..%d]"
             i
             m
             i
             (i * p)
             ((i * p) + p - 1))
        ~nin:p
        ~laddr_of:(fun a -> laddr ((a * m) + i))
        ~build:(fun ins ->
          let ins =
            if pre_tw
            then
              Array.mapi
                (fun a x ->
                   let l = (a * m) + i in
                   if l > 0 then ctwl l x else x)
                ins
            else ins
          in
          dft_small ~sign ~ctx p ins)
        ~store:(fun j e ->
          let ad = AS (vw * ((i * p) + j)) in
          let (_ : t) = cstore ad e in
          Buffer.add_string
            body
            (Printf.sprintf
               "        %s;\n"
               (render_store isa ad (Printf.sprintf "z%d" e.tag))))
    done
     | Some (_, m2, q) ->
       (* PASS 1 in two: p = m2 * q. With a = b*m2 + c,
            B_{i,c}[t]      = DFT_q over b of x[(b*m2+c)*m + i]
            A_i[t + q*k]    = DFT_m2 over c of ( B_{i,c}[t] * W_p^{c*t} )
          1a parks B at S[i*p + c*q + t]; 1b reloads the m2 values of (i, t),
          twiddles, and stores A_i back into the SAME slots (every load of a
          group precedes its stores: each output depends on all m2 inputs). *)
       for i = 0 to m - 1 do
         for c = 0 to m2 - 1 do
           emit_pass
             ~lazy_store:true
             ~label:
               (Printf.sprintf
                  "PASS 1a.%d.%d: legs {(b*%d+%d)*%d+%d} -> S[%d..%d]"
                  i
                  c
                  m2
                  c
                  m
                  i
                  ((i * p) + (c * q))
                  ((i * p) + (c * q) + q - 1))
             ~nin:q
             ~laddr_of:(fun b -> laddr ((((b * m2) + c) * m) + i))
             ~build:(fun ins -> dft_small ~sign ~ctx q ins)
             ~store:(fun tt e ->
               let ad = AS (vw * ((i * p) + (c * q) + tt)) in
               let (_ : t) = cstore ad e in
               Buffer.add_string
                 body
                 (Printf.sprintf
                    "        %s;\n"
                    (render_store isa ad (Printf.sprintf "z%d" e.tag))))
         done
       done;
       for i = 0 to m - 1 do
         for tt = 0 to q - 1 do
           emit_pass
             ~lazy_store:true
             ~label:
               (Printf.sprintf
                  "PASS 1b.%d.%d: S[%d + c*%d + %d] -> S[%d + %d + %d*k]"
                  i
                  tt
                  (i * p)
                  q
                  tt
                  (i * p)
                  tt
                  q)
             ~nin:m2
             ~laddr_of:(fun c -> AS (vw * ((i * p) + (c * q) + tt)))
             ~build:(fun ins ->
               let tw =
                 Array.mapi
                   (fun c x ->
                      let e = c * tt mod p in
                      if e = 0
                      then x
                      else if 4 * e = p
                      then if sign = `Fwd then crot x else crotp x
                      else (
                        let a = sgn *. 2.0 *. pi *. float_of_int e /. float_of_int p in
                        ctw (cos a) (sin a) x))
                   ins
               in
               dft_small ~sign ~ctx m2 tw)
             ~store:(fun k e ->
               let ad = AS (vw * ((i * p) + tt + (q * k))) in
               let (_ : t) = cstore ad e in
               Buffer.add_string
                 body
                 (Printf.sprintf
                    "        %s;\n"
                    (render_store isa ad (Printf.sprintf "z%d" e.tag))))
         done
       done);
    (* Shared PASS-2 math: twiddle group j by W_R^{i*j}, DFT_m, and (T2 bwd)
       post-twiddle — factored so the plain and TURNED store paths below run
       the IDENTICAL dataflow and differ only in the store edge. *)
    let pass2_math ~(jv : int) (ins : t array) : t array =
      let o =
        if m = 2
        then
          if ctx.w32_combine
          then (
            (* VFFT_CX_W32TG: the hand w32tg pass-B combine — canonical
               angles + composed -i rotations (see butterfly_pair_w32);
               the backward is its conjugate (+i, mirrored render fold). *)
            if radix <> 32
            then
              failwith
                "codelet_cil: VFFT_CX_W32TG is the radix-32 wing combine (hand w32tg \
                 pass-B, both directions since 2026-09-11); other radices keep \
                 butterfly_pair";
            let a, b = Cx_math.butterfly_pair_w32 ~sign ~k:jv ins.(0) ins.(1) in
            [| a; b |])
          else (
            (* m=2 is a single top-level butterfly, so use the CLASS-aware
               form: it turns W^{R/4} into a free rotation and folds the
               W^{R/8} pair into FMAs, which a general complex multiply
               would not. Keeps the blocked output bit-identical to the
               monolithic one. *)
            let a, b = butterfly_pair ~sign ~ctx ~n:radix ~k:jv ins.(0) ins.(1) in
            [| a; b |])
        else (
          match lazy_st with
          | Some st ->
            (* --cil-lazy, the blocked form's pass 2: the constant twiddle W_R^(i jv) of each
               input becomes the term's pending scale (Cx_lazy.mulw: +-1 and +-i free, a
               general one a swap and an FMA), the DFT_m's FMAs absorb the scales, and each
               output is materialized the moment it exists (dft's out callback) *)
            let mats = Array.make m None in
            let (_ : Cx_lazy.term array) =
              Cx_lazy.dft
                ~out:(fun k t -> mats.(k) <- Some (Cx_lazy.mat t))
                ~bwd:(dir = Bwd)
                ~st
                (Array.mapi
                   (fun i x -> Cx_lazy.mulw ~bwd:(dir = Bwd) (Cx_lazy.plain_of ~per x) (i * jv) radix)
                   ins)
            in
            Array.map
              (function
                | Some z -> z
                | None -> failwith "codelet_cil: --cil-lazy: a pass-2 output the DFT did not report")
              mats
          | None ->
            let tw =
              Array.mapi
                (fun i x ->
                   let e = i * jv mod radix in
                   if e = 0
                   then x
                   else if 4 * e = radix
                   then if sign = `Fwd then crot x else crotp x
                   else (
                     let a = sgn *. 2.0 *. pi *. float_of_int e /. float_of_int radix in
                     ctw (cos a) (sin a) x))
                ins
            in
            dft_small ~sign ~ctx m tw)
      in
      if post_tw
      then
        Array.mapi
          (fun k2 e ->
             let l = jv + (p * k2) in
             if l > 0 then ctwl l e else e)
          o
      else o
    in
    let turned = kind = N1T || ctx.st_turn in
    (* VFFT_CX_TURN128: the HAND w32tgL store idiom (A-0,
       docs/roadmap/r32_tangent_parity_plan.md) — each output leg's two
       columns leave as two 128-bit halves (CLo/CHi) the moment the value
       is ready. No pass-pairing, no permute2f128 (port-5-only on RPL, and
       pass 2's wall IS p15), lazy-store legal, and no even-p requirement.
       Default OFF ⇒ the paired 256-bit edge below stays byte-identical. *)
    let turn128 = Sys.getenv_opt "VFFT_CX_TURN128" = Some "1" in
    if turned && ctx.st_turn_gs
    then
      failwith
        "codelet_cil: --cil-blocked does not implement the leg-strided (t2tg) turn; only \
         the contiguous corner-turn is supported blocked.";
    (* FP32 with p < per (2026-11-10; radix16_z_n1tb44 at 512 bits: p = 4, 8 complex per
       vector): ONE pass-tuple holds all p groups -- every leg -- and the legs leave in turned
       groups of per adjacent legs (below). Needs per % p = 0 and R % per = 0. *)
    let all_groups_tuple = f32 && turned && (not turn128) && p mod per <> 0 && per mod p = 0 && radix mod per = 0 in
    if turned && (not turn128) && p mod per <> 0 && not all_groups_tuple
    then
      failwith
        (Printf.sprintf
           "codelet_cil: blocked turned stores group %d pass-2 groups (j .. j+%d), which \
            needs p %% %d = 0; split %d.%d has p = %d. Pick such a split (or \
            VFFT_CX_TURN128=1, the ungrouped quarter-scatter edge)."
           per
           (per - 1)
           per
           m
           p
           p);
    if not turned
    then
      (* PASS 2 (plain leg-major stores): per j, one scheduled group. *)
      for j = 0 to p - 1 do
        emit_pass_k
          ~keep:(fun k2 -> keep_out (j + (p * k2)))
          ~lazy_store:true
          ~label:(Printf.sprintf "PASS 2.%d: S[i*%d+%d] -> X[%d + %d*k2]" j p j j p)
          ~nin:m
          ~laddr_of:(fun i -> AS (vw * ((i * p) + j)))
          ~build:(fun ins -> pass2_math ~jv:j ins)
          ~store:(fun k2 e ->
            let ad = oaddr (j + (p * k2)) in
            let (_ : t) = cstore ad e in
            Buffer.add_string
              body
              (Printf.sprintf
                 "        %s;\n"
                 (* pass_store: a remainder pass under LS_masked (the FP32 AVX-512 blocked
                    leaf's masked tail) stores its legs through the mask; LS_vector renders
                    the plain store exactly as render_store does *)
                 (pass_store isa mode ad (Printf.sprintf "z%d" e.tag))))
      done
    else if turn128
    then
      (* ─── PASS 2, TURNED-128: per-j passes like the plain path, each
         output stored as its two column halves immediately. *)
      for j = 0 to p - 1 do
        emit_pass
          ~lazy_store:true
          ~label:
            (Printf.sprintf "PASS 2.%d TURNED-128: S[i*%d+%d] -> columns k,k+1" j p j)
          ~nin:m
          ~laddr_of:(fun i -> AS (vw * ((i * p) + j)))
          ~build:(fun ins -> pass2_math ~jv:j ins)
          ~store:(fun k2 e ->
            let l = j + (p * k2) in
            for c = 0 to per - 1 do
              let q = cpart e c in
              let (_ : t) = cstore (AZoutTurn (l, c)) q in
              Buffer.add_string
                body
                (Printf.sprintf
                   "        _mm_storeu_pd(&%s, %s);\n"
                   (addr_str (AZoutTurn (l, c)))
                   (render ~ctx isa tbl q))
            done)
      done
    else if all_groups_tuple
    then (
      (* ─── PASS 2, TURNED, ALL GROUPS (FP32, p < per): the p groups j = 0..p-1 in ONE
         scheduled sub-DAG (nin = m*p = R: the radix's every leg), built last group first as
         the pass-tuple below is; output (g, k2) is leg g + p*k2. Every leg is stashed; when
         the last arrives, the legs leave as R/per turned groups of per ADJACENT legs
         (l0 = per*t) through turned_group_store. *)
      let by_leg : t option array = Array.make radix None in
      let got = ref 0 in
      emit_pass
        ~lazy_store:false
        ~label:
          (Printf.sprintf
             "PASS 2.0..%d TURNED (all groups): S[i*%d+g] -> columns k..k+%d"
             (p - 1)
             p
             (per - 1))
        ~nin:(p * m)
        ~laddr_of:(fun idx ->
          let i = idx mod m
          and g = idx / m in
          AS (vw * ((i * p) + g)))
        ~build:(fun ins ->
          let parts = Array.make p [||] in
          for g = p - 1 downto 0 do
            parts.(g) <- pass2_math ~jv:g (Array.sub ins (g * m) m)
          done;
          Array.concat (Array.to_list parts))
        ~store:(fun idx e ->
          let g = idx / m
          and k2 = idx mod m in
          by_leg.(g + (p * k2)) <- Some e;
          incr got;
          if !got = p * m
          then
            for t = 0 to (radix / per) - 1 do
              let legs =
                Array.init per (fun i ->
                  match by_leg.((per * t) + i) with
                  | Some x -> x
                  | None -> failwith "codelet_cil: all-groups turned tuple: leg missing")
              in
              turned_group_store body ~l0:(per * t) legs
            done))
    else
      (* ─── PASS 2, TURNED (N1T / t2t): the corner-turn pairs ADJACENT legs
         (l, l+1), but pass 2.j produces legs {j + p*k2} — stride p apart.
         Adjacent legs live in ADJACENT groups: l = j+p*k2 pairs with
         (j+1)+p*k2 from group j+1. So emit pass 2 as PASS-PAIRS (j, j+1):
         one scheduled sub-DAG computes both groups (2m outputs live at the
         pass tail — fits the file for m <= 4: 2m + temps ~ 12 ymm at 4.8;
         an m = 8 split would hold 16 + temps and start spilling, which is
         the caller's split choice, not a guard), then each k2 emits the
         same paired permute2f128 stores the monolithic N1T edge uses:
         [c_k legs l,l+1] at zout[2*(k*OLs + l)] (0x20) and the c_{k+1}
         twin (0x31). j even and p even make every l = j + p*k2 even —
         exactly the monolithic lattice. Group-A names are stashed by the
         store callback until their group-B partner arrives. *)
      for jj = 0 to (p / per) - 1 do
        let j = per * jj in
        (* Groups 0 .. per-2 are stashed until group per-1 (the last one the
           pass's store sweep reaches) delivers the partner; then the legs
           l .. l+per-1 (l = j + p*k2, a multiple of per) leave through the
           width-generic turned_group_store. per = 2 is the historical
           pass-PAIR (j, j+1), byte-for-byte. *)
        let stash : t option array array = Array.init (per - 1) (fun _ -> Array.make m None) in
        let grp_list sep = String.concat sep (List.init per (fun g -> string_of_int (j + g))) in
        emit_pass
          ~lazy_store:false
          ~label:
            (Printf.sprintf
               "PASS 2.%s TURNED: S[i*%d+{%s}] -> columns %s"
               (grp_list "+")
               p
               (grp_list ",")
               (if per = 2 then "k,k+1" else Printf.sprintf "k..k+%d" (per - 1)))
          ~nin:(per * m)
          ~laddr_of:(fun idx ->
            let i = idx mod m
            and g = idx / m in
            AS (vw * ((i * p) + j + g)))
          ~build:(fun ins ->
            (* built LAST group first: the historical pair form was
               `Array.append (pass2_math A) (pass2_math B)`, whose arguments
               OCaml evaluates right-to-left — B's nodes (hence zN tags) were
               minted first. Reproduced here for byte-identity at per = 2. *)
            let parts = Array.make per [||] in
            for g = per - 1 downto 0 do
              parts.(g) <- pass2_math ~jv:(j + g) (Array.sub ins (g * m) m)
            done;
            Array.concat (Array.to_list parts))
          ~store:(fun idx e ->
            let g = idx / m
            and k2 = idx mod m in
            if g < per - 1
            then stash.(g).(k2) <- Some e
            else (
              let l = j + (p * k2) in
              let legs =
                Array.init per (fun g' ->
                  if g' = per - 1
                  then e
                  else (
                    match stash.(g').(k2) with
                    | Some a -> a
                    | None -> failwith "codelet_cil: turned pass-tuple stash miss"))
              in
              turned_group_store body ~l0:l legs))
      done
  in
  (* The old refusal ("emit_blocked never inspects kind") is RESOLVED for the
     contiguous corner-turn: blocked N1T/t2t emit pass-pairs with the paired
     permute2f128 store edge (2026-08-05, il_coverage_plan.md E9). The
     leg-strided t2tg turn and odd-p splits still refuse loudly inside
     emit_blocked itself. *)
  (* ─── ODD BLOCKED construction (2026-09-23) ──────────────────────
     The odd direct DFT is 2h accumulator chains over the SAME 2h pair
     values (s_j, r_j). Emitted monolithically the scheduler opens every
     chain at once and the 2h + 2h live values spill -- measured on the
     radix-47 n1c 2-column loop: 4416 ymm instructions per iteration for
     1081 FMAs, 975 spill loads, 1389 spill stores; per point 25 loads + 15
     stores against an FMA floor of 5.8 cycles. A register-blocked twin of
     the same sums ran 2-3.4x faster at radix 23..47 (scratch
     odd_col_blocked_probe, 64 columns; 47: 1.26 vs 4.29 ns/pt).
     PASS 1 (pairs): the legs (pre-twiddled for T2 kinds) -> X[0] stored,
     x0 and every s_j, r_j parked to S[] (slot 0 = x0, 1..h = s, h+1..2h =
     r; vw doubles per slot). PASSES 2..: blocks of `bw` output pairs
     (X[m], X[n-m]), each one scheduled sub-DAG that reloads x0, s, r from
     S[] -- 2*bw accumulators live, the pair values streamed. The chains are
     dft_cx_odd's own (Cx_math.dft_cx_odd_pair), so the blocked body and the
     monolithic tail compute bit-identical values. Everything goes through
     S[] and no leg is re-read after a store, so the in-place kinds are
     safe. *)
  let emit_odd_blocked
        ?(body = body)
        ?(isa = isa)
        ?(mode = Isa.LS_vector)
        ?(msuf = "")
        ?(tw_vw = 0)
        ~(bw : int)
        ()
    =
    let h = (radix - 1) / 2 in
    let store_to (ad : caddr) (e : t) =
      let (_ : t) = cstore ad e in
      Buffer.add_string
        body
        (Printf.sprintf "        %s;\n" (pass_store isa mode ad (Printf.sprintf "z%d" e.tag)))
    in
    (* PASS 1 in PAIR order (VFFT_CX_ODDP1): legs j and n-j loaded
       (pre-twiddled for the T2 kinds), s_j and r_j parked the moment they
       exist, the DC summed in j order. The nodes are the scheduled pass's
       own (dft_cx_odd_pairs, the dft_cx_odd_dc fold), so the values are
       bit-identical; the scheduled order loads every leg first and keeps
       all R live against 16 registers. *)
    if odd_p1
    then (
      reset ();
      let ins = Array.init radix (fun l -> cload (AZinLeg l)) in
      let ins =
        if pre_tw then Array.mapi (fun l x -> if l > 0 then ctwl l x else x) ins else ins
      in
      let x0, s, r = Cx_math.dft_cx_odd_pairs ~sign radix ins in
      let seen : (int, unit) Hashtbl.t = Hashtbl.create 256 in
      let rec decl (e : t) =
        if not (Hashtbl.mem seen e.tag)
        then (
          List.iter decl (Cx_sched.Node.preds e);
          Hashtbl.replace seen e.tag ();
          Buffer.add_string
            body
            (Printf.sprintf
               "        %s\n"
               (Isa.const_decl
                  isa
                  (Printf.sprintf "z%d" e.tag)
                  (match e.node with
                   | CLoad a -> pass_load isa mode a
                   | _ -> render ~ctx ~mode ~tw_vw ~msuf isa tbl e))))
      in
      Buffer.add_string
        body
        (Printf.sprintf
           "        { /* ODD PASS 1 (pair order): legs -> X[0], pairs -> S[0..%d] */\n"
           (2 * h));
      decl x0;
      store_to (AS 0) x0;
      let dc = ref x0 in
      for i = 0 to h - 1 do
        decl s.(i);
        store_to (AS (vw * (1 + i))) s.(i);
        decl r.(i);
        store_to (AS (vw * (1 + h + i))) r.(i);
        dc := cadd !dc s.(i);
        decl !dc
      done;
      store_to (AZoutLeg 0) !dc;
      Buffer.add_string body "        }\n")
    else
    emit_pass_to
      ~body
      ~isa
      ~mode
      ~msuf
      ~tw_vw
      ~lazy_store:true
      ~label:(Printf.sprintf "ODD PASS 1: legs -> X[0], pairs -> S[0..%d]" (2 * h))
      ~nin:radix
      ~laddr_of:(fun l -> AZinLeg l)
      ~build:(fun ins ->
        let ins =
          if pre_tw then Array.mapi (fun l x -> if l > 0 then ctwl l x else x) ins else ins
        in
        let x0, s, r = Cx_math.dft_cx_odd_pairs ~sign radix ins in
        let dc = Cx_math.dft_cx_odd_dc x0 s in
        Array.concat [ [| dc; x0 |]; s; r ])
      ~store:(fun idx e ->
        if idx = 0 then store_to (AZoutLeg 0) e else store_to (AS (vw * (idx - 1))) e);
    (* PASSES 2..: each block of `bw` output pairs is PRINTED as a term
       loop -- p_j += cf[m][i] * s_i, q_j += sf[m][i] * r_i for i = 0..h-1,
       the weights broadcast from the file-scope tables _ODDC_R / _ODDS_R --
       then X[m] = p + q, X[n-m] = p - q (post-twiddled for the T2 kinds
       through the DAG renderer). A scheduled straight-line form of the
       same block was measured to re-spill under gcc whatever its order
       (420 loads / 367 stores per iteration); the rolled loop keeps the
       2*bw accumulators in registers (the twin: 1 spill). Bit-identical to
       the DAG form: fma(|c|, x, acc) and fma(-|c|, x, acc) are the ladder's
       cfma / cfnma, fma(+-1, x, acc) its add / sub, fma(0, x, acc) its skip,
       and fma(c, r, 0) the seed's single-rounded product. *)
    let vt = isa.Isa.vec_type in
    (* BALANCED blocks: nb = ceil(h / bw) blocks of h/nb pairs, the first
       h mod nb one larger (h = 13, bw = 6 -> 5,4,4; not 6,6,1 -- a 1-pair
       block runs its loads and loop for one FMA pair). *)
    let nb = (h + bw - 1) / bw in
    let sizes = List.init nb (fun b -> (h / nb) + if b < h mod nb then 1 else 0) in
    let m0 = ref 1 in
    List.iter (fun mb ->
      let mlo = !m0 in
      let pn j = Printf.sprintf "p%d" j
      and qn j = Printf.sprintf "q%d" j in
      Buffer.add_string
        body
        (Printf.sprintf
           "        { /* ODD PASS 2: output pairs m = %d..%d, term loop over S[] */\n"
           mlo
           (mlo + mb - 1));
      Buffer.add_string
        body
        (Printf.sprintf "        %s\n" (Isa.const_decl isa "x0" (Isa.loadu_pd isa "S[0]")));
      for j = 0 to mb - 1 do
        Buffer.add_string
          body
          (Printf.sprintf
             "        %s %s = x0;\n        %s %s = %s;\n"
             vt
             (pn j)
             vt
             (qn j)
             (Isa.set1_pd_str isa "0.0"))
      done;
      if odd_roll then Buffer.add_string body "        #pragma GCC unroll 1\n";
      Buffer.add_string body (Printf.sprintf "        for (int i = 0; i < %d; i++) {\n" h);
      Buffer.add_string
        body
        (Printf.sprintf
           "            %s\n            %s\n"
           (Isa.const_decl isa "sv" (Isa.loadu_pd isa (Printf.sprintf "S[%d * (1 + i)]" vw)))
           (Isa.const_decl
              isa
              "rv"
              (Isa.loadu_pd isa (Printf.sprintf "S[%d * (%d + i)]" vw (1 + h)))));
      for j = 0 to mb - 1 do
        let m = mlo + j in
        Buffer.add_string
          body
          (Printf.sprintf
             "            %s = %s;\n            %s = %s;\n"
             (pn j)
             (Isa.fmadd_pd
                isa
                (Isa.set1_pd_str isa (Printf.sprintf "_ODDC_%d[%d][i]" radix (m - 1)))
                "sv"
                (pn j))
             (qn j)
             (Isa.fmadd_pd
                isa
                (Isa.set1_pd_str isa (Printf.sprintf "_ODDS_%d[%d][i]" radix (m - 1)))
                "rv"
                (qn j)))
      done;
      Buffer.add_string body "        }\n";
      for j = 0 to mb - 1 do
        let m = mlo + j in
        let an = Printf.sprintf "a%d" j
        and bn = Printf.sprintf "b%d" j in
        Buffer.add_string
          body
          (Printf.sprintf
             "        %s\n        %s\n"
             (Isa.const_decl isa an (Isa.add_pd isa (pn j) (qn j)))
             (Isa.const_decl isa bn (Isa.sub_pd isa (pn j) (qn j))));
        (* the T2 kinds' post-twiddle: one CTwL node over a NAMED operand,
           rendered by the shared renderer so the cursor / prologue names
           are the kind's own *)
        let out_expr (leg : int) (src : string) : string =
          if post_tw
          then (
            reset ();
            let x = cin 0 in
            let tw = ctwl leg x in
            render
              ~ctx
              ~mode
              ~tw_vw
              ~msuf
              ~name:(fun t -> if t = x.tag then src else Printf.sprintf "z%d" t)
              isa
              tbl
              tw)
          else src
        in
        let emit_out (leg : int) (src : string) (vn : string) =
          Buffer.add_string
            body
            (Printf.sprintf "        %s\n" (Isa.const_decl isa vn (out_expr leg src)));
          Buffer.add_string
            body
            (Printf.sprintf "        %s;\n" (pass_store isa mode (AZoutLeg leg) vn))
        in
        emit_out m an (Printf.sprintf "oa%d" j);
        emit_out (radix - m) bn (Printf.sprintf "ob%d" j)
      done;
      Buffer.add_string body "        }\n";
      m0 := !m0 + mb)
      sizes
  in
  (* the weight tables of the ODD block passes: file scope, one row per
     output m, one column per term; emitted beside the constant table *)
  let odd_tables =
    if not odd_blocked
    then ""
    else (
      let h = (radix - 1) / 2 in
      let row (w : float array) =
        "{ " ^ String.concat ", " (Array.to_list (Array.map (fun c -> Printf.sprintf "%.17g" c) w)) ^ " }"
      in
      let rows sel =
        String.concat
          ",\n  "
          (List.init h (fun j ->
             let cf, sf = Cx_math.odd_weights radix (j + 1) in
             row (sel (cf, sf))))
      in
      Printf.sprintf
        "/* odd blocked: the weights of output m (row m-1) at term i (column i), \
         cos / sin of 2*pi*((i+1)*m mod %d)/%d */\n\
         static const double _ODDC_%d[%d][%d] = {\n  %s\n};\n\
         static const double _ODDS_%d[%d][%d] = {\n  %s\n};\n"
        radix
        radix
        radix
        h
        h
        (rows fst)
        radix
        h
        h
        (rows snd))
  in
  ctx.mono_spill_slots <- 0;
  (* lazy-store bookkeeping is shared between the mono emit loop (which stores
     outputs inline) and the store edge (which skips those). Hoisted here so
     both see it. *)
  let lazy_stores =
    (use_wing_t2 || Sys.getenv_opt "VFFT_CX_LAZYSTORE" = Some "1")
    && (not blocked)
    && (not ctx.st_turn)
    && (kind = T2 || kind = N1 || kind = N1C || kind = T2C)
  in
  let stored_inline : (int, unit) Hashtbl.t = Hashtbl.create 32 in
  (* the FMA-port counter (FP32 --cil-port) restarts per arm: here the wide loop's body *)
  Cx_render.port_reset ();
  if blocked
  then emit_blocked ()
  else if odd_blocked
  then emit_odd_blocked ~bw:oddblk_bw ()
  else (
    (* cx_spill plan (VFFT_CX_SPILL=<budget>, default OFF => None => the plain
     byte-identical loop below). When present, an S[] round-trip caps peak
     register pressure so gcc keeps a free register for constant hoisting.
     MONO path only — blocked already parks halves to its own S[]. *)
    let spill_plan = Cx_spill.plan scheduled in
    ctx.mono_spill_slots
    <- (match spill_plan with
        | Some p -> p.Cx_spill.nslots
        | None -> 0);
    let seen : (int, unit) Hashtbl.t = Hashtbl.create 256 in
    (* tag -> current C name; reloads install a fresh name that later uses pick up *)
    let names : (int, string) Hashtbl.t = Hashtbl.create 256 in
    let cur_name t =
      match Hashtbl.find_opt names t with
      | Some s -> s
      | None -> Printf.sprintf "z%d" t
    in
    let reload_ctr = ref 0 in
    let sarr slot = Printf.sprintf "S[%d]" (vw * slot) in
    (* LAZY LOAD MATERIALISATION (VFFT_CX_LAZYLOAD=1, default OFF): the input
     leg loads are normally emitted ALL up front (the load-edge loop below),
     which pins radix vectors live from the first instruction — the mono
     tangent bodies peak at radix live and lose gcc's constant-hoist register.
     With lazy loads on, each CLoad is emitted just before its first consumer
     in scheduled order, matching the hand kernel's interleaved load/compute
     (peak radix -> ~radix-1). OFF keeps every existing kernel byte-identical:
     the up-front loop still runs and this set stays empty. *)
    let lazy_loads = Sys.getenv_opt "VFFT_CX_LAZYLOAD" = Some "1" && not blocked in
    let load_emitted : (int, unit) Hashtbl.t = Hashtbl.create 64 in
    let emit_load (l : t) =
      match l.node with
      | CLoad a when lazy_loads && not (Hashtbl.mem load_emitted l.tag) ->
        Hashtbl.replace load_emitted l.tag ();
        Buffer.add_string
          body
          (Printf.sprintf
             "        %s\n"
             (Isa.const_decl
                isa
                (Printf.sprintf "z%d" l.tag)
                (Isa.loadu_pd isa (addr_str a))))
      | _ -> ()
    in
    (* LAZY STORES (auto-on for the wing-T2 full kernel; also VFFT_CX_LAZYSTORE=1):
     emit each output's store the moment its value is defined, instead of
     batching all 16 stores after the body. Batched stores keep every output
     live to the end, which forces peak pressure and evicts gcc's hoisted
     loop-invariant constants (measured: rip-const 19 batched -> 4 interleaved,
     matching the hand kernel). Leg-major T2/N1 store form only (the wing is a
     T2 fwd); turned/blocked keep the batched edge. Bindings hoisted above. *)
    List.iteri
      (fun pos ((eref : Expr.elem_ref option), (e : t)) ->
         (* lazy loads: materialise any not-yet-emitted CLoad this node reads *)
         if lazy_loads then List.iter emit_load (Cx_sched.Node.preds e);
         (* reloads scheduled BEFORE this position: pull each evicted value back
          into a fresh SSA name and repoint its tag *)
         (match spill_plan with
          | Some pl ->
            (match Hashtbl.find_opt pl.Cx_spill.reload_before pos with
             | Some rs ->
               List.iter
                 (fun (t, slot) ->
                    let nm =
                      Printf.sprintf
                        "z%d_r%d"
                        t
                        (let c = !reload_ctr in
                         incr reload_ctr;
                         c)
                    in
                    Buffer.add_string
                      body
                      (Printf.sprintf
                         "        %s\n"
                         (Isa.const_decl isa nm (Isa.loadu_pd isa (sarr slot))));
                    Hashtbl.replace names t nm)
                 rs
             | None -> ())
          | None -> ());
         (match e.node with
          | CIn _ | CLoad _ -> () (* materialized by the load edge *)
          | _ ->
            if not (Hashtbl.mem seen e.tag || Hashtbl.mem rot_dead_mono e.tag)
            then (
              Hashtbl.replace seen e.tag ();
              Buffer.add_string
                body
                (Printf.sprintf
                   "        %s\n"
                   (Isa.const_decl
                      isa
                      (Printf.sprintf "z%d" e.tag)
                      (render ~ctx ~name:cur_name isa tbl e)))));
         (* spills scheduled AFTER this position: store the value to its slot *)
         (match spill_plan with
          | Some pl ->
            (match Hashtbl.find_opt pl.Cx_spill.spill_after pos with
             | Some ss ->
               List.iter
                 (fun (t, slot) ->
                    Buffer.add_string
                      body
                      (Printf.sprintf
                         "        %s;\n"
                         (Isa.storeu_pd isa (sarr slot) (cur_name t))))
                 ss
             | None -> ())
          | None -> ());
         (* lazy store: if this node is an output sink, store it now and free it *)
         if lazy_stores
         then (
           match eref with
           | Some (Expr.Output (i, _)) ->
             let (_ : t) = cstore (oaddr i) e in
             Buffer.add_string
               body
               (Printf.sprintf
                  "        %s;\n"
                  (render_store isa (oaddr i) (cur_name e.tag)));
             Hashtbl.replace stored_inline i ()
           | _ -> ()))
      scheduled);
  (* ─── ODD-COUNT TAIL body (docs/roadmap/tail_handling/il_odd_count_tail.md
     §3): the SAME scheduled DAG re-rendered at Isa.sse2 — one complex per
     iteration, emitted INLINE in the enclosing avx2,fma function (VEX-128,
     no AVX↔SSE transition), no scratch, no call, no duplicated column.
     Rendered BEFORE the preamble is assembled so its 1-lane constants land
     in `tbl` (declared per-entry as __m128d).

     EVERY form, blocked included, since 2026-08-23 (see the emission site
     below); benches/blocked_tail_gate.c gates it at counts 1..9 over r32,
     r64 and the wing32 tangent arms. The note that used to sit here said
     "MONOLITHIC kernels only" and was simply missed when blocked gained the
     tail.

     🔴 Isa.sse2 names the WIDTH and intrinsic family (__m128d, _mm_*, one
     complex per iteration), NOT the encoding. Its target_attr is cosmetic
     and the record is never emitted standalone, so these intrinsics are
     VEX-encoded by the enclosing avx2,fma function — measured from object
     code: 0 legacy-SSE instructions in any tail loop. That is what keeps
     the loop boundary free of an AVX↔SSE transition stall; emitting the
     tail as a separate sse2-target function would reintroduce it.
     At per = 2 the leftover is exactly ONE column whose index is EVEN, so
     the T2 cursor's (k / per) group arithmetic and record lane 0 hold
     unchanged; the VTW2 record is already narrow-readable ([c,c] at off,
     [-s,+s] at off + tw_vw) — only the ADDRESSING must keep the wide
     geometry, hence ~tw_vw below. Own C block + own constants = the RA
     mitigation emit_c.ml §4052/4058 uses (hot loop must stay unchanged). *)
  (* ── ISA-parameterized tail arms (2026-09-26, zil_avx512_design.md §8.6) ──
     tail_arm ~nisa ~msuf ~mode buf renders ONE remainder pass of the SAME
     scheduled DAG. nisa = the render ISA (sse2 narrow, avx2 ymm, or the wide
     isa itself under LS_masked); msuf names that arm's own mask/prologue twins
     ("" = reuse the wide names). ~lane_off: add 2*(k % per) to the stream
     cursor (per-lane VTW2/gen2 records read at the column's own lane). *)
  let tail_prologue ~(nisa : Isa.t) ~(msuf : string) ~(mode : Isa.ls_mode) ~(lane_off : bool) body_n =
    (* every tail arm starts the FMA-port count afresh (FP32 --cil-port) *)
    Cx_render.port_reset ();
    if kind = T2
    then
      Buffer.add_string
        body_n
        (Printf.sprintf
           "        const %s *twp = tw_re + (k / %d) * (size_t)%d%s;\n"
           elem
           per
           (if ctx.tw_gen2 then nb2 * 2 * vw else (radix - 1) * 2 * vw)
           (if lane_off then Printf.sprintf " + 2 * (k %% %d)" per else ""));
    if kind = T2 && ctx.tw_log3
    then emit_log3_prologue ~mode ~tw_vw:vw ~msuf body_n nisa radix;
    if kind = T2 && ctx.tw_gen2
    then emit_gen2_prologue ~mode ~tw_vw:vw ~msuf ~pol:g2pol body_n nisa radix
  in
  (* the BLOCKED remainder pass: the bulk loop's own blocked construction
     re-emitted at the tail's width (odd-blocked kernels only; the monolithic
     tail_arm below is the other construction) *)
  let tail_blocked ~(nisa : Isa.t) ~(msuf : string) ~(mode : Isa.ls_mode) body_n =
    if (not odd_blocked) && not (blocked && (kind = N1C || kind = RN1) && not ctx.colstride)
    then
      failwith
        (Printf.sprintf
           "codelet_cil: VFFT_TAIL256=%s re-emits the blocked passes in the \
            remainder; radix %d %s has no blocked form to re-emit"
           (Option.value ~default:"" (Sys.getenv_opt "VFFT_TAIL256"))
           radix
           (kind_name kind));
    tail_prologue ~nisa ~msuf ~mode ~lane_off:false body_n;
    if odd_blocked
    then emit_odd_blocked ~body:body_n ~isa:nisa ~mode ~msuf ~tw_vw:vw ~bw:oddblk_bw ()
    else
      (* the power-of-two blocked column leaf: its own passes at the tail's
         width. The monolithic tail of a blocked leaf is the unblocked kernel
         at half width -- at radix 128 it costs three wide iterations (374 ns
         against 121, measured 2026-10-01), and a real plane's column count
         is always odd, so every call runs it. *)
      emit_blocked ~body:body_n ~isa:nisa ~mode ~msuf ~tw_vw:vw ()
  in
  let tail_arm ~(nisa : Isa.t) ~(msuf : string) ~(mode : Isa.ls_mode) ~(lane_off : bool) body_n =
    tail_prologue ~nisa ~msuf ~mode ~lane_off body_n;
    for l = 0 to radix - 1 do
      Buffer.add_string
        body_n
        (Printf.sprintf
           "        %s\n"
           (Isa.const_decl
              nisa
              (Printf.sprintf "z%d" leg_tags.(l))
              (match mode with
               | Isa.LS_vector -> render_load nisa (laddr l)
               | _ -> Isa.loadu_pd ~mode nisa (addr_str (laddr l)))))
    done;
    let seen_n : (int, unit) Hashtbl.t = Hashtbl.create 256 in
    List.iter
      (fun ((_ : Expr.elem_ref option), (e : t)) ->
         match e.node with
         | CIn _ | CLoad _ -> ()
         | _ ->
           if not (Hashtbl.mem seen_n e.tag || Hashtbl.mem rot_dead_mono e.tag)
           then (
             Hashtbl.replace seen_n e.tag ();
             Buffer.add_string
               body_n
               (Printf.sprintf
                  "        %s\n"
                  (Isa.const_decl
                     nisa
                     (Printf.sprintf "z%d" e.tag)
                     (render ~ctx ~mode ~tw_vw:vw ~msuf nisa tbl e)))))
      scheduled;
    match if ctx.st_turn then N1T else kind with
    | N1 | N1C | T2 | T2C | RN1 ->
      Array.iteri
        (fun l (e : t) ->
           if keep_out l
           then
             Buffer.add_string
               body_n
               (Printf.sprintf
                  "        %s;\n"
                  (match mode with
                   | Isa.LS_vector -> render_store nisa (oaddr l) (Printf.sprintf "z%d" e.tag)
                   | _ -> Isa.storeu_pd ~mode nisa (addr_str (oaddr l)) (Printf.sprintf "z%d" e.tag))))
        outs
    | N1T ->
      Array.iteri
        (fun l (e : t) ->
           let a = if ctx.st_turn_gs then AZoutTurnG (l, 0) else AZoutTurn (l, 0) in
           Buffer.add_string
             body_n
             (Printf.sprintf
                "        %s;\n"
                (match mode with
                 | Isa.LS_vector -> render_store nisa a (Printf.sprintf "z%d" e.tag)
                 | _ -> Isa.storeu_pd ~mode nisa (addr_str a) (Printf.sprintf "z%d" e.tag))))
        outs
  in
  (* Remainder policy at per > 2 — the law is written once, as L10 in
     src/core/planning/policy.h (vfft_policy_il_tail_arm); this is its
     implementation, and docs/design/avx512_tail_handling.md is the record of
     how it was chosen. Default "ladder_m3": 1 leftover column -> one xmm pass,
     2 -> one ymm pass, 3 -> one k-masked zmm pass (the ladder loses to masked
     at 3 on large radices, masked loses at 1-2 everywhere). The corner-turned
     kinds keep the per-column xmm arm with the lane offset ("narrowfix"): a
     ymm rung would store two columns through a one-column turn address. The
     column-stride kinds take the plain "ladder" (3 -> ymm + xmm): their
     columns sit Gs apart, so a contiguous masked zmm access cannot reach them.
     The real mono (RN1) runs each leftover column alone at VEX-128, as at
     vw = 4: the monolithic DAG ("narrow"), and at 32 and 64 (rn1b48,
     rn1b444) its blocked passes ("blk_narrow", here a loop over the 1..3
     columns), so its tail is the avx2 kernel's, bit for bit.
     VFFT_TAIL512 overrides (recorded in the provenance Env line).
     At vw = 4 the leftover is at most ONE column, and it runs at VEX-128:
     the odd blocked kernels from radix 11 and the power-of-two blocked column
     leaves (n1c at 32, 64, 128) re-run their blocked passes ("blk_narrow"),
     every other kernel the monolithic DAG ("narrow"). The leaf's monolithic
     tail is the unblocked kernel at half width: the lone column of a real
     plane (its column count is always odd) cost 64 ns at radix 64 against 49
     blocked, 26 against 21 at radix 32, 374 against 139-203 at radix 128
     (measured 2026-10-02). A
     256-bit arm cannot win a one-column remainder on this core: a ymm pass
     costs what an xmm pass costs, and the mask adds 4-14% (measured, the
     tail_policy harness). The blocked tail costs 1.9-2.3 ordinary columns
     where the monolithic one spills to 2.2-3.3 from radix 11; at radix 9
     the monolithic tail is the cheaper. VFFT_TAIL256 overrides:
     "masked" (the monolithic DAG in one ymm pass, lane 1 masked off),
     "blk_narrow" / "blk_masked" (the odd blocked passes at VEX-128 / masked
     ymm), "overrun" / "blk_overrun" (the monolithic DAG / the blocked passes
     in one unmasked ymm pass: reads and WRITES one column past the end -- a
     cost floor, never a kernel). *)
  (* THE FP32 TAIL (2026-11-10). One complex is 64 bits, so a kernel's count leaves 1..per-1
     columns (AVX2 per = 4, AVX-512 per = 8) -- any of them, odd ones included (the FP64
     AVX2 law of one even leftover column does not hold). Every FP32 kernel takes EVERY
     count >= 1:
       f32_ladder      AVX2 n1 / n1c / t2 / t2c (and their blocked forms but the blocked
                       n1c): one 128-bit pass of 2 complex (sse_f32) when 2+ columns are
                       left, then one 64-bit pass of the last complex (sse_f32x1); the T2
                       record read at the column's own lane (lane_off)
       f32_blk_ladder  AVX2 blocked n1c leaf: the same two rungs, each the blocked passes
       f32_masked      AVX-512 vertical kinds: ONE k-masked zmm pass (__mmask16 over the
                       2r floats of the r leftover columns; the T2 records masked alike)
       f32_blk_masked  AVX-512 blocked n1c leaf: the blocked passes in one masked zmm pass
       f32_col         the corner-turned kinds (n1t, t2t, t2tg, and blocked), both ISAs: the
                       leftover columns one at a time at 64 bits -- a turned column store of
                       one complex per leg (a wider rung would store several columns through
                       a one-column turn address). *)
  let tail_policy =
    if f32
    then (
      let turned = kind = N1T || ctx.st_turn in
      let blk = blocked && kind = N1C in
      if turned
      then "f32_col"
      else if Isa.bits isa = 256
      then if blk then "f32_blk_ladder" else "f32_ladder"
      else if blk
      then "f32_blk_masked"
      else "f32_masked")
    else if vw <= 4
    then (
      match Sys.getenv_opt "VFFT_TAIL256" with
      | None ->
        if (odd_blocked && radix >= 11) || (blocked && (kind = N1C || kind = RN1) && not ctx.colstride)
        then "blk_narrow"
        else "narrow"
      | Some (("narrow" | "masked" | "overrun" | "blk_narrow" | "blk_masked" | "blk_overrun") as s) -> s
      | Some s ->
        failwith
          (Printf.sprintf
             "codelet_cil: VFFT_TAIL256=%s is not an AVX2 arm (narrow masked overrun blk_narrow \
              blk_masked blk_overrun)"
             s))
    else match Sys.getenv_opt "VFFT_TAIL512" with
      | Some s -> s
      | None ->
        if kind = RN1 then (if blocked then "blk_narrow" else "narrow")
        else if kind = N1T || ctx.st_turn then "narrowfix"
        else if ctx.colstride then "ladder"
        else "ladder_m3"
  in
  let body_n = Buffer.create 2048 in
  let body_y = Buffer.create 2048 in
  let body_m = Buffer.create 2048 in
  (match tail_policy with
   | "f32_ladder" ->
     tail_arm ~nisa:Isa.sse_f32 ~msuf:"_n" ~mode:Isa.LS_vector ~lane_off:true body_y;
     tail_arm ~nisa:Isa.sse_f32x1 ~msuf:"_n" ~mode:Isa.LS_vector ~lane_off:true body_n
   | "f32_blk_ladder" ->
     tail_blocked ~nisa:Isa.sse_f32 ~msuf:"_n" ~mode:Isa.LS_vector body_y;
     tail_blocked ~nisa:Isa.sse_f32x1 ~msuf:"_n" ~mode:Isa.LS_vector body_n
   | "f32_masked" -> tail_arm ~nisa:isa ~msuf:"" ~mode:(Isa.LS_masked "_tm") ~lane_off:false body_m
   | "f32_blk_masked" -> tail_blocked ~nisa:isa ~msuf:"" ~mode:(Isa.LS_masked "_tm") body_m
   | "f32_col" -> tail_arm ~nisa:Isa.sse_f32x1 ~msuf:"_n" ~mode:Isa.LS_vector ~lane_off:true body_n
   | "masked" -> tail_arm ~nisa:isa ~msuf:"" ~mode:(Isa.LS_masked "_tm") ~lane_off:false body_n
   | "ladder" ->
     tail_arm ~nisa:Isa.avx2 ~msuf:"_y" ~mode:Isa.LS_vector ~lane_off:true body_y;
     tail_arm ~nisa:Isa.sse2 ~msuf:"_n" ~mode:Isa.LS_vector ~lane_off:true body_n
   | "hyb2" ->
     tail_arm ~nisa:Isa.avx512vl256 ~msuf:"_y" ~mode:(Isa.LS_masked "_tm") ~lane_off:false body_y;
     tail_arm ~nisa:isa ~msuf:"" ~mode:(Isa.LS_masked "_tm") ~lane_off:false body_n
   | "zunmasked" -> tail_arm ~nisa:isa ~msuf:"" ~mode:Isa.LS_vector ~lane_off:false body_n
   | "ladder_m3" ->
     tail_arm ~nisa:Isa.avx2 ~msuf:"_y" ~mode:Isa.LS_vector ~lane_off:true body_y;
     tail_arm ~nisa:Isa.sse2 ~msuf:"_n" ~mode:Isa.LS_vector ~lane_off:true body_n;
     tail_arm ~nisa:isa ~msuf:"" ~mode:(Isa.LS_masked "_tm") ~lane_off:false body_m
   | "narrowfix" -> tail_arm ~nisa:Isa.sse2 ~msuf:"_n" ~mode:Isa.LS_vector ~lane_off:true body_n
   | "blk_narrow" -> tail_blocked ~nisa:Isa.sse2 ~msuf:"_n" ~mode:Isa.LS_vector body_n
   | "blk_masked" -> tail_blocked ~nisa:isa ~msuf:"" ~mode:(Isa.LS_masked "_tm") body_n
   | "blk_overrun" -> tail_blocked ~nisa:isa ~msuf:"" ~mode:Isa.LS_vector body_n
   | "overrun" when vw <= 4 -> tail_arm ~nisa:isa ~msuf:"" ~mode:Isa.LS_vector ~lane_off:false body_n
   | _ (* narrow: the shipped avx2 behaviour, byte-identical at vw=4 *) ->
     tail_arm ~nisa:Isa.sse2 ~msuf:"_n" ~mode:Isa.LS_vector ~lane_off:false body_n);
  let buf = Buffer.create 8192 in
  (* the function that holds the loops; with the loop over groups (t2csgn) the exported
     function is the wrapper below it *)
  let body_symbol =
    (if grouploop
     then Printf.sprintf (if herm then (if transposed then "_t2csght%d_body" else "_t2csgh%d_body") else "_t2csgn%d_body") radix
     else
       Printf.sprintf
       "radix%d_z_%s_%s_%s"
       radix
       (kind_name kind
        ^ (if blocked then "b" else "")
        ^ (if ctx.tw_pre && (dir = Bwd || kind = T2C) && not ctx.colstride then "p" else "")
        ^ (if ctx.colstride then "cs" else "")
        ^ (if ctx.tw_gen2 then "g" else "")
        ^ (if transposed then "t" else "")
        ^ (if ctx.tw_gen2 && ctx.tw_gen2_pol <> "" then "_" ^ ctx.tw_gen2_pol else "")
        ^ (if ctx.st_turn then "t" else "")
        ^ (if ctx.st_turn_gs then "g" else "")
        ^ (if rowloop then "r" else "")
        (* "ct" = dft_small FACTORED this odd composite instead of taking
           dft_cx_odd's direct O(n^2/2) form. Tagged only where the two
           constructions actually differ: a pow2/even/odd-PRIME radix
           emits the identical body either way, and giving that a second
           name would put a duplicate in the registry. *)
        ^ (if !odd_ct_enabled
              && radix mod 2 = 1
              && odd_spf radix <> radix
           then "_ct"
           else "")
        ^ (match split3 with
           | Some (m, m2, q) when form_tag -> Printf.sprintf "%d%d%d" m m2 q
           | _ -> form_tag_of ~on:form_tag ~blocked ~tangent:ctx.tangent ~split)
        ^ (if conj then "conj" else "")
        ^ (if lazy_ then "lazy" else "")
        ^ (if st128 then "h" else "")
        ^ if ctx.tw_log3 then "_log3" else "")
       (if dir = Fwd then "fwd" else "bwd")
       isa.Isa.name)
  in
  let symbol =
    if grouploop
    then
      Printf.sprintf
        "radix%d_z_t2csg%s%s%s_%s_%s"
        radix
        (if herm then "h" else "n")
        (if transposed then "t" else "")
        (if ctx.tw_gen2_pol <> "" then "_" ^ ctx.tw_gen2_pol else "")
        (if dir = Fwd then "fwd" else "bwd")
        isa.Isa.name
    else body_symbol
  in
  (* ── the header (Kernel_header): what the kernel computes, in the words of its caller ── *)
  let fwd = dir = Fwd in
  let dft = if fwd then "forward DFT" else "backward DFT" in
  let unnorm = if fwd then "" else " The backward DFT is not normalized." in
  let in_addr = if ctx.colstride then "zin[2*(l*Ls + k*Gs)]" else "zin[2*(l*Ls + k)]" in
  let out_addr =
    if ctx.st_turn_gs
    then "zout[2*(k*OLs + p*OGs)]"
    else if kind = N1T || ctx.st_turn
    then "zout[2*(k*OLs + p)]"
    else if ctx.colstride
    then "zout[2*(p*OLs + k*OGs)]"
    else "zout[2*(p*OLs + k)]"
  in
  let turned_note =
    if ctx.st_turn_gs
    then
      " The outputs of one column stand OGs apart: this is a middle stage of a backward chain, \
       and the next stage reads its legs at that stride."
    else if kind = N1T || ctx.st_turn
    then
      " The outputs of one column are adjacent, so the next pass reads whole columns and no pass \
       transposes."
    else ""
  in
  let alias_note =
    if (kind = T2 && fwd) || (kind = N1 && not fwd) || kind = N1C || kind = T2C || kind = RN1
    then " zout may be zin: an iteration loads all its inputs before it stores."
    else ""
  in
  let an = Kernel_header.an radix in
  let title =
    match kind with
    | N1 -> Printf.sprintf "%s %d-point %s on interleaved complex data, without twiddles" an radix dft
    | N1C when ctx.colstride ->
      Printf.sprintf
        "a batch of whole %d-point %ss that stand a pitch apart, without twiddles"
        radix
        dft
    | N1C ->
      Printf.sprintf "%s %d-point %s down the columns of a plane, without twiddles" an radix dft
    | N1T ->
      Printf.sprintf "%s %d-point %s on interleaved complex data, stored transposed" an radix dft
    | T2 ->
      Printf.sprintf
        "%s %d-point %s with twiddles%s%s%s%s%s"
        an
        radix
        dft
        (if ctx.tw_gen2 then " that the kernel generates" else "")
        (if ctx.colstride then ", on columns that stand a stride apart" else "")
        (if grouploop then ", for all the groups of a stage in one call" else "")
        (if ctx.st_turn_gs
         then ", stored transposed with its outputs a stride apart"
         else if ctx.st_turn
         then ", stored transposed"
         else "")
        (if herm then ", at the edge of a half spectrum" else "")
    | T2C ->
      Printf.sprintf
        "one %s stage of radix %d, in place, with one twiddle for each leg and group"
        (if fwd then "forward" else "backward")
        radix
    | RN1 ->
      if fwd
      then Printf.sprintf "the whole forward transform of %d real points" radix
      else Printf.sprintf "the whole backward transform to %d real points" radix
  in
  (* the data: where the inputs are read and the outputs written *)
  let data =
    match kind with
    | N1 | N1T ->
      [ Printf.sprintf
          "For each of `count` columns k: the %s of the %d values %s, l = 0..%d. Output p of \
           column k goes to %s.%s%s No twiddle table: tw_re and tw_im are not used.%s"
          dft
          radix
          in_addr
          (radix - 1)
          out_addr
          turned_note
          unnorm
          alias_note
      ]
    | N1C when ctx.colstride ->
      [ Printf.sprintf
          "Column k is one whole transform: the %s of the %d points %s, l = 0..%d, with output p \
           at %s. With Ls = OLs = 1 the points of a transform are adjacent and the transforms \
           stand Gs apart: the rows of a plane, or the transforms of a batch. The lanes of a \
           vector hold different transforms.%s No twiddle table: tw_re and tw_im are not used. \
           In place: zout may be zin."
          dft
          radix
          in_addr
          (radix - 1)
          out_addr
          unnorm
      ]
    | N1C ->
      [ Printf.sprintf
          "For each of `count` adjacent columns k of a plane whose rows are Ls apart: the %s of \
           the %d values %s, l = 0..%d. Output p of column k goes to %s.%s No twiddle table: \
           tw_re and tw_im are not used. The stage works in place: zout may be zin."
          dft
          radix
          in_addr
          (radix - 1)
          out_addr
          unnorm
      ]
    | T2 ->
      [ Printf.sprintf
          "For each of `count` columns k: %s Output p of column k goes to %s.%s%s%s%s"
          (if pre_tw
           then
             Printf.sprintf
               "leg l, for l = 1..%d, is multiplied by its twiddle, and then the %s of the %d \
                legs %s is taken."
               (radix - 1)
               dft
               radix
               in_addr
           else
             Printf.sprintf
               "the %s of the %d legs %s is taken, and then output p, for p = 1..%d, is \
                multiplied by its twiddle."
               dft
               radix
               in_addr
               (radix - 1))
          out_addr
          turned_note
          (if ctx.colstride
           then
             " A column is one block of a stage of the flat chain: the columns stand Gs apart in \
              the input and OGs apart in the output."
           else "")
          unnorm
          alias_note
      ]
    | T2C ->
      [ Printf.sprintf
          "One call is one stage, in place, over OGs groups that stand Gs apart. For group d the \
           %d legs start at zin + 2*(l*Ls + d*Gs), l = 0..%d, and `count` is the number of \
           adjacent columns of a group. %s Output p goes to the place of leg p.%s A column chain \
           of a 2D plan passes the digits of its stage as the groups, with Gs the distance \
           between two rows; the flat chain passes its blocks."
          radix
          (radix - 1)
          (if pre_tw
           then
             Printf.sprintf
               "Leg l, for l = 1..%d, is multiplied by its twiddle, and then the %s of the legs \
                is taken."
               (radix - 1)
               dft
           else
             Printf.sprintf
               "The %s of the legs is taken, and then output p, for p = 1..%d, is multiplied by \
                its twiddle."
               dft
               (radix - 1))
          unnorm
      ]
    | RN1 ->
      [ (if fwd
         then
           Printf.sprintf
             "For each of `count` columns k: the forward DFT of the %d real values zin[l*Ls + k], \
              l = 0..%d (real numbers, so no factor 2 in the address). The outputs 0..%d are \
              stored, output p at zout[2*(p*OLs + k)]: the half of the spectrum that a real input \
              does not repeat. No twiddle table. With count = 1 the kernel is one whole real \
              transform."
             radix
             (radix - 1)
             half
         else
           Printf.sprintf
             "For each of `count` columns k: the backward DFT that gives %d real values. Its \
              input is the half spectrum, bin p at zin[2*(p*Ls + k)] for p = 0..%d; a bin above \
              %d is the conjugate of its mirror. The real output l goes to zout[l*OLs + k], \
              l = 0..%d. Not normalized. No twiddle table. With count = 1 the kernel is one \
              whole real transform."
             radix
             half
             half
             (radix - 1))
      ]
  in
  (* the twiddles: the table that the caller passes *)
  let twiddles =
    match kind with
    | T2 when ctx.tw_gen2 ->
      [ Printf.sprintf
          "The twiddles are generated from two tables. tw_re, for the stage: for each group of \
           %d columns, %s for each base twiddle of the radix (%d of them), with the step of the \
           twiddle from column to column raised to the base. tw_im, for the call: the twiddle of \
           the first column raised to each base. The kernel forms a base twiddle as the product \
           of the two, and the twiddles of the other legs from the bases. A record is %d values: \
           the cosines of the columns, each twice, then their sines with alternating sign."
          per
          "one record"
          nb2
          (2 * vw)
      ]
    | T2 ->
      [ Printf.sprintf
          "tw_re is a stream of twiddle records, one set for each group of %d columns: for each \
           leg 1..%d one record of %d values, the cosines of the columns, each twice, and then \
           their sines with alternating sign, [c c ..][-s +s ..]. A set is %d values, and the \
           kernel reads the set of its group of columns. A twiddle costs one fused multiply-add \
           and one swap of the real and the imaginary parts.%s%s tw_im is not used."
          per
          (radix - 1)
          (2 * vw)
          ((radix - 1) * 2 * vw)
          (if fwd
           then ""
           else
             " The caller passes the conjugated table: the conjugation is in the table, not in \
              the kernel.")
          (if ctx.tw_log3
           then
             " The kernel loads the records of the legs that are powers of two, and derives the \
              others from them."
           else "")
      ]
    | T2C ->
      [ Printf.sprintf
          "tw_re holds, for each group d and each leg 1..%d, one record [c, s] of two %s: the \
           twiddle c + i s, which the kernel broadcasts to all the columns. The caller builds \
           the table%s. tw_im is not used."
          (radix - 1)
          (if f32 then "floats" else "doubles")
          (if fwd then "" else ", conjugated, and runs the stages of a chain in reverse")
      ]
    | N1 | N1C | N1T | RN1 -> []
  in
  (* the loops around the columns *)
  let loops =
    (if grouploop
     then
       [ Printf.sprintf
           "The exported function runs a whole stage in one call: Gs groups of `count` columns. \
            Group g reads its columns from zin + 2*g*count*%d*Ls and writes them at \
            zout + 2*obase[g*count], where obase is a table of positions that is passed as the \
            second argument; its part of tw_im starts %d*g values in. All this is repeated for \
            the Ls positions inside a block.%s"
           radix
           (nb2 * 2 * vw)
           (if herm && not transposed
            then
              " This is the last stage of a real transform: the stores write the half spectrum, \
               and an output of the other half is stored as its conjugate at the mirror \
               position, which the fourth argument locates."
            else if herm
            then
              " This is the first backward stage of a real transform: the loads read the half \
               spectrum, and an input of the other half is the conjugate of its mirror, which \
               the fourth argument locates."
            else
              " When the fourth argument is not null it is a table of group numbers, and the \
               groups run in that sequence: the caller passes the sequence of the output \
               positions, so that consecutive groups fill adjacent cache lines of the output.")
       ]
     else [])
    @ (if rowloop
       then
         [ "One call runs count / Ls rows: `count` is the total number of columns, the rows \
            times Ls, and Ls is both the stride between the legs and the number of columns of a \
            row. A row of the input starts Gs after the one before it, and a row of the output \
            OGs after."
         ]
       else [])
  in
  (* the columns that the main loop leaves *)
  let rest_of_count =
    let leftover =
      match tail_policy with
      | "f32_ladder" -> "two columns in one 128-bit pass, and then one in a 64-bit pass"
      | "f32_blk_ladder" ->
        "two columns in one 128-bit pass and then one in a 64-bit pass, each with the same passes"
      | "f32_masked" -> Printf.sprintf "1 to %d columns in one masked 512-bit pass" (per - 1)
      | "f32_blk_masked" ->
        Printf.sprintf "1 to %d columns in one masked 512-bit pass, with the same passes" (per - 1)
      | "f32_col" -> "one column at a time, 64 bits for each leg"
      | "masked" when vw <= 4 -> "the last column in one masked 256-bit pass"
      | "masked" -> Printf.sprintf "1 to %d columns in one masked 512-bit pass" (per - 1)
      | "blk_narrow" when vw > 4 && kind = RN1 ->
        "one column at a time in 128-bit vectors, with the same passes"
      | "blk_narrow" -> "the last column in 128-bit vectors, with the same passes"
      | "blk_masked" -> "the last column in one masked 256-bit pass, with the same passes"
      | "hyb2" ->
        "up to two columns in one masked 256-bit pass, three columns in one masked 512-bit pass"
      | "ladder" -> "two columns in one 256-bit pass, and then one in a 128-bit pass"
      | "ladder_m3" ->
        "three columns in one masked 512-bit pass; otherwise two in one 256-bit pass, and then \
         one in a 128-bit pass"
      | "overrun" | "blk_overrun" | "zunmasked" ->
        "one unmasked pass that reads and writes past the data: a kernel for measurement only"
      | _ -> "one column at a time in 128-bit vectors"
    in
    [ Printf.sprintf
        "Any count of at least 1%s. The main loop takes %d columns for each iteration; what it \
         leaves: %s."
        (if kind = T2C then ", for each group" else "")
        per
        leftover
    ]
  in
  (* how the transform itself is built, where it is not the plain one-pass body *)
  let construction =
    (match split3, split with
     | Some (m, m2, q), _ when blocked ->
       [ Printf.sprintf
           "Blocked, %d x %d x %d: the kernel takes its transform in three passes inside itself, \
            with the values between the passes in the array S[] on its stack. No pass holds more \
            than %d values, where a body of one pass holds %d."
           m
           m2
           q
           (max m (max m2 q))
           radix
       ]
     | _, Some (m, p) when blocked ->
       [ Printf.sprintf
           "Blocked, %d x %d: the kernel takes its transform in two passes inside itself. Pass 1 \
            runs %d transforms of %d points, each on the legs of one residue modulo %d, and \
            parks their results in the array S[] on its stack; pass 2 runs the %d transforms of \
            %d points across them, and stores. A pass holds at most %d values, where a body of \
            one pass holds %d and the compiler moves the excess to and from the stack."
           m
           p
           m
           p
           m
           p
           m
           (max m p)
           radix
       ]
     | _ when blocked ->
       [ "Blocked: the kernel takes its transform in two passes inside itself, with the values \
          between the passes in the array S[] on its stack, so that a pass holds half of the \
          values of a body of one pass."
       ]
     | _ -> [])
    @ (if odd_blocked
       then
         [ Printf.sprintf
             "The odd transform is taken in passes. Pass 1 forms the sums and the differences \
              of the pairs of legs l and %d - l, stores output 0, and parks the pairs in the \
              array S[] on the stack. The later passes each take a block of %d pairs of outputs \
              p and %d - p and read the parked values back. So the kernel holds about %d values \
              at once, where a body of one pass opens the sums of all %d outputs together.%s%s"
             radix
             oddblk_bw
             radix
             (2 * oddblk_bw)
             radix
             (if odd_p1 then " Pass 1 loads the legs pair by pair." else "")
             (if odd_roll
              then
                " The loops over the parked values are kept as loops, and S[] is aligned to 64 \
                 bytes."
              else "")
         ]
       else [])
    @ (if ctx.tangent
       then
         [ "Tangent form: a rotation by a twiddle is taken as cos x (1 + i tan), so that the \
            shear by the tangent is one fused multiply-add and the cosine is folded into the \
            fused multiply-adds of the next butterfly. The butterflies then have no add or \
            subtract without a multiply."
         ]
       else [])
    @ (if conj
       then
         [ "Built on the cosine and the sine parts of its values, so that the two outputs of a \
            pair share one swap of the real and the imaginary parts."
         ]
       else [])
    @ (if lazy_
       then
         [ "Built on pending scales: a constant twiddle leaves a real scale on its value, and \
            the fused multiply-add of the next butterfly takes it in. The separate multiplies \
            of the plain body are gone."
         ]
       else [])
    @ (if st128
       then
         [ "The stores to the plane leave as two 128-bit halves. On a plane with an odd number \
            of columns in a row, a 256-bit store of two columns crosses a cache line on every \
            other row; a 128-bit store of one complex value never does."
         ]
       else [])
    @ (if !odd_ct_enabled && radix mod 2 = 1 && odd_spf radix <> radix
       then
         [ Printf.sprintf
             "The radix is taken as the product of its factors, %d x %d, not as one direct \
              transform of %d points."
             (odd_spf radix)
             (radix / odd_spf radix)
             radix
         ]
       else [])
    @
    if port > 0
    then
      [ Printf.sprintf
          "--cil-port %d: %d of the %d plain additions and subtractions of the data are written \
           as fused multiply-adds by 1, fmadd(b, 1, a), which gives the same bits and runs on \
           the multiplier ports."
          port
          !Cx_render.port_conv
          !Cx_render.port_seen
      ]
    else []
  in
  Buffer.add_string
    buf
    (Kernel_header.make
       ~isa
       ~symbol
       ~title
       (data @ twiddles @ loops @ rest_of_count @ construction));
  Buffer.add_string buf "#include <immintrin.h>\n#include <stddef.h>\n\n";
  (* Only the quarter-turn mask this direction actually uses — emitting both
     would leave an unused static const (warning noise). The monolithic tail
     re-renders the DAG at Isa.sse2 and needs the __m128d twin. *)
  (* The narrow twin is needed by ANY form that emits a tail, which since
     2026-08-23 includes blocked. It used to be gated on `not blocked` purely
     to avoid an unused static const; blocked now renders the same DAG at
     Isa.sse2 in its tail and references _M_IM_n / _M_RE_n by name, so
     withholding the declaration is a compile error rather than tidiness. *)
  if f32
  then (
    (* FP32: the wide mask, and the __m128 twin (_n) that BOTH narrow rungs read (the
       2-complex arm and the one-complex arm are __m128 values alike) when a narrow arm
       exists; the AVX-512 masked arm reads the wide one *)
    let decl, nm, what =
      if dir = Fwd
      then Isa.im_mask_decl, "_M_IM", "negate im lanes: x*(-i)"
      else Isa.re_mask_decl, "_M_RE", "negate re lanes: x*(+i)"
    in
    Buffer.add_string buf (decl isa nm);
    Buffer.add_string buf (Printf.sprintf "  /* %s */\n" what);
    if List.mem tail_policy [ "f32_ladder"; "f32_blk_ladder"; "f32_col" ]
    then (
      Buffer.add_string buf (decl Isa.sse_f32 (nm ^ "_n"));
      Buffer.add_string buf "  /* 128-bit tail twin (both narrow arms) */\n"))
  else (
  if herm && dir = Bwd
  then (
    (* the Hermitian load edge conjugates: the imaginary mask beside the backward's own *)
    Buffer.add_string buf (Isa.im_mask_decl isa "_M_IM");
    Buffer.add_string buf "  /* conj at the mirror */\n";
    Buffer.add_string buf (Isa.im_mask_decl Isa.sse2 "_M_IM_n");
    Buffer.add_string buf "  /* tail twin */\n";
    if vw > 4
    then (
      Buffer.add_string buf (Isa.im_mask_decl Isa.avx2 "_M_IM_y");
      Buffer.add_string buf "  /* conj at the mirror, ymm tail twin */\n"));
  if dir = Fwd
  then (
    Buffer.add_string buf (Isa.im_mask_decl isa "_M_IM");
    Buffer.add_string buf "  /* negate im lanes: x*(-i) */\n";
    if not (List.mem tail_policy ["masked"; "hyb2"; "zunmasked"; "overrun"; "blk_masked"; "blk_overrun"]) then (
    Buffer.add_string buf (Isa.im_mask_decl Isa.sse2 "_M_IM_n");
    Buffer.add_string buf "  /* tail twin */\n");
    if List.mem tail_policy ["ladder"; "ladder_m3"; "hyb2"] then (
    Buffer.add_string buf (Isa.im_mask_decl Isa.avx2 "_M_IM_y");
    Buffer.add_string buf "  /* ymm tail twin */\n"))
  else (
    Buffer.add_string buf (Isa.re_mask_decl isa "_M_RE");
    Buffer.add_string buf "  /* negate re lanes: x*(+i) */\n";
    if not (List.mem tail_policy ["masked"; "hyb2"; "zunmasked"; "overrun"; "blk_masked"; "blk_overrun"]) then (
    Buffer.add_string buf (Isa.re_mask_decl Isa.sse2 "_M_RE_n");
    Buffer.add_string buf "  /* tail twin */\n");
    if List.mem tail_policy ["ladder"; "ladder_m3"; "hyb2"] then (
    Buffer.add_string buf (Isa.re_mask_decl Isa.avx2 "_M_RE_y");
    Buffer.add_string buf "  /* ymm tail twin */\n")));
  Buffer.add_string buf (emit_const_decls isa tbl);
  Buffer.add_string buf odd_tables;
  (* M4 phase 3: the FROZEN 11-arg z ABI comes from Abi.z11_signature — the
     one source (this block was one of THREE byte-identical hand prints; the
     kind-conditional silencers stay here, they are body contract). *)
  Buffer.add_string buf "\n";
  Buffer.add_string
    buf
    (Abi.z11_signature
       ~static_inline:grouploop
       ~elem
       (* il2p calls the forward T2 and the backward N1 with zin == zout on
          its out-of-place fast path (il2p.h), so those two must not promise
          the compiler their planes are disjoint. The real mono RN1 is the
          in-place real solo (il/real/zrm.h calls it with zin == zout; every
          load of a loop body precedes every store, so the alias is legal
          once the promise is gone). Every other kind keeps __restrict__ --
          it is load-bearing for them. *)
       ~alias_tolerant:
         ((kind = T2 && dir = Fwd)
          || (kind = N1 && dir = Bwd)
          || kind = N1C
          || kind = T2C
          || kind = RN1)
       ~symbol:body_symbol
       ~target_attr:(Isa.cx_target_attr isa)
       ());
  Buffer.add_string
    buf
    (Printf.sprintf
       "    (void)zin_unused; (void)zout_unused; (void)tw_im;%s%s%s\n"
       (if kind = T2C then "" else " (void)Gs;")
       (if ctx.st_turn_gs || kind = T2C then "" else " (void)OGs;")
       (if kind = T2 || kind = T2C then "" else " (void)tw_re;"));
  if herm
  then
    Buffer.add_string
      buf
      (if transposed
       then "    const size_t _d0 = (size_t)(zin - zout_unused) / 2;   /* this column's place in the half spectrum */\n"
       else "    const size_t _d0 = (size_t)(zout - zin_unused) / 2;   /* this column's place in the half spectrum */\n");
  if blocked || odd_blocked
  then
    Buffer.add_string
      buf
      (Printf.sprintf
         "    %s S[%d]%s;  /* half-DFT spill: function-scope, L1-hot across iterations \
          */\n"
         elem
         (vw * radix)
         (if odd_blocked && odd_roll then " __attribute__((aligned(64)))" else ""))
  else if ctx.mono_spill_slots > 0
  then
    Buffer.add_string
      buf
      (Printf.sprintf
         "    %s S[%d];  /* cx_spill Belady scratch (peak-pressure cap) */\n"
         elem
         (vw * ctx.mono_spill_slots));
  if kind = T2C
  then (
    (* per-(d,leg) 16-byte records, one per leg, shared by the whole column
       tile; each use broadcasts its own (Cx_ir.ctx.tw_group) *)
    Buffer.add_string buf (Printf.sprintf "    const %s *twp = tw_re;\n" elem);
    Buffer.add_string buf "    for (size_t d = 0; d < OGs; d++) {\n");
  if rowloop
  then
    Buffer.add_string
      buf
      "    const size_t rows_ = count / Ls, cnt_ = Ls;   /* the ROW LOOP: rows x Ls lanes, in \
       pitch Gs, out pitch OGs */\n    for (size_t r_ = 0; r_ < rows_; r_++) {\n";
  Buffer.add_string
    buf
    (* k is hoisted for EVERY form so the tail loop below can resume it.
       Blocked used to keep a self-contained `for (size_t k = 0; ...)` because
       it had no tail to resume. *)
    (Printf.sprintf
       "%s    size_t k = 0;\n    for (; k + %d <= %s; k += %d) {\n"
       (if kind = T2 && ctx.tw_gen2 then gen2_t2_decls isa "" else "")
       per
       (if rowloop then "cnt_" else "count")
       per);
  let main_lo = Buffer.length buf in
  (* T2's streamed cursor: one record-set per column-group. *)
  if kind = T2
  then
    Buffer.add_string
      buf
      (Printf.sprintf
         "        const %s *twp = tw_re + (k / %d) * (size_t)%d;\n"
         elem
         per
         (if ctx.tw_gen2 then nb2 * 2 * vw else (radix - 1) * 2 * vw));
  (* LOG3 binds every leg's record up front — loaded for power-of-two legs,
     derived for the rest — so the butterflies below reference names instead
     of the table. Loop-invariant per column-group, hence off the data
     critical path. *)
  if kind = T2 && ctx.tw_log3 then emit_log3_prologue buf isa radix;
  if kind = T2 && ctx.tw_gen2 then emit_gen2_prologue ~pol:g2pol buf isa radix;
  (* Blocked carries its own per-pass loads and stores; the monolithic form
     needs the leg load edge here — UNLESS lazy-load materialisation is on
     (VFFT_CX_LAZYLOAD=1), in which case each load is emitted just before its
     first consumer in the scheduled body (peak-pressure cap; see the mono
     emit loop). Default OFF => this loop runs => byte-identical. *)
  if (not (blocked || odd_blocked)) && not (Sys.getenv_opt "VFFT_CX_LAZYLOAD" = Some "1")
  then
    for l = 0 to radix - 1 do
      Buffer.add_string
        buf
        (Printf.sprintf
           "        %s\n"
           (Isa.const_decl
              isa
              (Printf.sprintf "z%d" (cload (laddr l)).tag)
              (render_load isa (laddr l))))
    done;
  Buffer.add_buffer buf body;
  (* Store edge (blocked emits its own inside PASS 2). Dispatch on the store
     FORM, not the kind: `--cil-turnst` gives a T2 the corner-turned store. *)
  if not (blocked || odd_blocked)
  then (
    match if ctx.st_turn then N1T else kind with
    | N1 | N1C | T2 | T2C | RN1 ->
      (* leg-major: leg l's `per` columns stay contiguous. COMPLETE-IR: the
        store is a CStore NODE (address in the DAG); built post-schedule so
        no existing tag shifts, printed via render_store (addr_str carries
        the byte-identity contract). *)
      Array.iteri
        (fun l (e : t) ->
           if keep_out l && not (Hashtbl.mem stored_inline l)
           then (
             let (_ : t) = cstore (oaddr l) e in
             Buffer.add_string
               buf
               (Printf.sprintf
                  "        %s;\n"
                  (render_store isa (oaddr l) (Printf.sprintf "z%d" e.tag)))))
        outs
    | N1T ->
      if ctx.st_turn_gs
      then
        (* LEG-STRIDED turn (T2TG): legs sit at stride OGs, so they are NOT
          contiguous and the paired full-width store below would interleave
          the wrong legs. Every leg's two columns scatter as two 128-bit
          halves instead (the odd-tail pattern applied to all legs):
          (leg p, col k) -> zout[2*(k*OLs + p*OGs)]. Costs 2R narrow stores
          vs R wide — the price of the chain-bwd middle stage; measured at
          the plan level, not assumed away. *)
        (* COMPLETE-IR: the halves are CLo/CHi nodes, the scatters CStore
          nodes at AZoutTurnG — rendered narrow, byte-identical strings. *)
        Array.iteri
          (fun l (e : t) ->
             for c = 0 to per - 1 do
               let q = cpart e c in
               let (_ : t) = cstore (AZoutTurnG (l, c)) q in
               Buffer.add_string
                 buf
                 (Printf.sprintf
                    "        %s;\n"
                    (if f32
                     then
                       (* FP32: each complex is one 64-bit unit -- movlps / movhps of the
                          128-bit unit holding lane c *)
                       Isa.storeu_cx_lane isa (addr_str (AZoutTurnG (l, c))) (Printf.sprintf "z%d" e.tag) c
                     else render_store Isa.sse2 (AZoutTurnG (l, c)) (render ~ctx isa tbl q)))
             done)
          outs
      else (
        (* CORNER-TURN (the four-step transpose, fused into the stores).
        Each output vector holds one leg's 2 columns: out_p = [c_k, c_{k+1}].
        Pairing legs p,p+1 and swapping 128-bit lanes regroups them into
        [leg p, leg p+1] of ONE column — so column k's legs land
        contiguously at zout[2*(k*OLs + p)]. Two stores per leg-pair, both
        full-width: no scalar tail, no separate transpose pass. *)
        (* groups of per ADJACENT legs; a radix that is not a multiple of per
           leaves r = radix mod per legs, which go through the same edge as a
           partial group (r = 1: quarter scatter; r >= 2: self-padded
           transpose + prefix store). *)
        let n = Array.length outs in
        let l = ref 0 in
        (* VFFT_CX_TURNQ=1 (prototype knob, default OFF => byte-identical):
           every leg leaves as per quarter stores (the TURN128 idiom on the
           monolithic edge) — no shuffles, per x more stores. A raced axis. *)
        let turnq = Sys.getenv_opt "VFFT_CX_TURNQ" = Some "1" in
        while !l < n do
          let r = if turnq then 1 else min per (n - !l) in
          turned_group_store buf ~l0:!l (Array.sub outs !l r);
          l := !l + r
        done));
  Kernel_header.main_body
    ~what:(Printf.sprintf "one iteration of the main loop: %d columns" per)
    (Buffer.sub buf main_lo (Buffer.length buf - main_lo));
  Buffer.add_string buf "    }\n";
  (* ─── ODD-COUNT TAIL loop (monolithic only): resumes k after the wide
     bulk. `for (; k < count; ++k)` rather than `if` so it generalises when
     per > 2; at per = 2 it runs at most once and predicts perfectly, and a
     count < per call skips the wide loop entirely (the low-trip bypass for
     free). *)
  (* Emitted for BLOCKED too since 2026-08-23. Note what the tail computes:
     the bulk of a blocked kernel runs the blocked construction, while the
     tail runs the MONOLITHIC one at narrow width. Both compute the same DFT;
     they differ at the ~1e-16 level, which is the same magnitude every
     blocked form already differs from its monolithic twin (they were A/B'd
     12/12 at rel ~1e-16 when introduced). The alternative -- rendering the
     blocked passes at narrow width -- would need its own reset/tag
     management for no numerical gain. *)
  (
    let cnt = if rowloop then "cnt_" else "count" in
    (* at vw = 4 the leftover is one column: a constant lane mask *)
    let ymm_mask = "        const __m256i _tm = _mm256_setr_epi64x(-1, -1, 0, 0);\n" in
    (match tail_policy with
     | "f32_ladder" | "f32_blk_ladder" ->
       (* FP32 AVX2: after the wide loop k is a multiple of 4, so 0..3 columns are left *)
       Buffer.add_string buf
         (Printf.sprintf "    if (k + 2 <= %s) {  /* FP32 tail: one 128-bit pass, 2 complex%s */\n" cnt
            (if tail_policy = "f32_blk_ladder" then " (the blocked passes)" else ""));
       Buffer.add_buffer buf body_y;
       Buffer.add_string buf "        k += 2;\n    }\n";
       Buffer.add_string buf
         (Printf.sprintf "    if (k < %s) {  /* FP32 tail: one 64-bit pass, the last complex%s */\n" cnt
            (if tail_policy = "f32_blk_ladder" then " (the blocked passes)" else ""));
       Buffer.add_buffer buf body_n;
       Buffer.add_string buf "    }\n"
     | "f32_masked" | "f32_blk_masked" ->
       (* FP32 AVX-512: 1..7 leftover columns = 2..14 floats under one __mmask16 *)
       Buffer.add_string buf
         (Printf.sprintf
            "    if (k < %s) {  /* FP32 tail: 1..%d leftover complex in ONE k-masked zmm pass%s */\n\
            \        const __mmask16 _tm = (__mmask16)((1u << (2u * (unsigned)(%s - k))) - 1u);\n"
            cnt
            (per - 1)
            (if tail_policy = "f32_blk_masked" then " (the blocked passes)" else "")
            cnt);
       Buffer.add_buffer buf body_m;
       Buffer.add_string buf "    }\n"
     | "f32_col" ->
       Buffer.add_string buf
         (Printf.sprintf
            "    for (; k < %s; ++k) {  /* FP32 tail: the leftover columns one at a time, one complex (64 bits) per leg */\n"
            cnt);
       Buffer.add_buffer buf body_n;
       Buffer.add_string buf "    }\n"
     | "masked" when vw <= 4 ->
       Buffer.add_string buf
         (Printf.sprintf "    if (k < %s) {  /* masked tail: the leftover column in ONE ymm pass */\n" cnt);
       Buffer.add_string buf ymm_mask;
       Buffer.add_buffer buf body_n;
       Buffer.add_string buf "    }\n"
     | "blk_narrow" when vw > 4 && kind = RN1 ->
       (* the real mono at vw = 8: up to 3 leftover columns, one pass each *)
       Buffer.add_string buf
         (Printf.sprintf
            "    for (; k < %s; ++k) {  /* the leftover columns: the blocked passes at VEX-128, one complex per iteration */\n"
            cnt);
       Buffer.add_buffer buf body_n;
       Buffer.add_string buf "    }\n"
     | "blk_narrow" ->
       if kind = T2 && ctx.tw_gen2 then Buffer.add_string buf (gen2_t2_decls Isa.sse2 "_n");
       Buffer.add_string buf
         (Printf.sprintf "    if (k < %s) {  /* %s at VEX-128, one complex */\n" cnt
            (if odd_blocked then "the odd blocked passes" else "the lone column: the blocked passes"));
       Buffer.add_buffer buf body_n;
       Buffer.add_string buf "    }\n"
     | "blk_masked" ->
       Buffer.add_string buf
         (Printf.sprintf "    if (k < %s) {  /* the odd blocked passes in ymm, lane 1 masked off */\n" cnt);
       Buffer.add_string buf ymm_mask;
       Buffer.add_buffer buf body_n;
       Buffer.add_string buf "    }\n"
     | "overrun" when vw <= 4 ->
       Buffer.add_string buf
         (Printf.sprintf "    if (k < %s) {  /* MEASUREMENT ONLY: the DAG in one unmasked ymm pass (overruns) */\n" cnt);
       Buffer.add_buffer buf body_n;
       Buffer.add_string buf "    }\n"
     | "blk_overrun" ->
       Buffer.add_string buf
         (Printf.sprintf "    if (k < %s) {  /* MEASUREMENT ONLY: the odd blocked passes unmasked (overruns) */\n" cnt);
       Buffer.add_buffer buf body_n;
       Buffer.add_string buf "    }\n"
     | "masked" ->
       Buffer.add_string buf
         (Printf.sprintf "    if (k < %s) {  /* masked tail: 1..%d leftover complex in ONE zmm pass */\n        const __mmask8 _tm = (__mmask8)((1u << (2u * (unsigned)(%s - k))) - 1u);\n" cnt (per - 1) cnt);
       Buffer.add_buffer buf body_n;
       Buffer.add_string buf "    }\n"
     | "hyb2" ->
       if kind = T2 && ctx.tw_gen2 then Buffer.add_string buf (gen2_t2_decls Isa.avx2 "_y");
       Buffer.add_string buf
         (Printf.sprintf "    if (k < %s) {  /* hyb2: rem<=2 -> k-masked ymm pass; rem==3 -> k-masked zmm pass */\n        const __mmask8 _tm = (__mmask8)((1u << (2u * (unsigned)(%s - k))) - 1u);\n        if (%s - k <= 2) {\n" cnt cnt cnt);
       Buffer.add_buffer buf body_y;
       Buffer.add_string buf "        } else {\n";
       Buffer.add_buffer buf body_n;
       Buffer.add_string buf "        }\n    }\n"
     | "zunmasked" ->
       Buffer.add_string buf (Printf.sprintf "    if (k < %s) {  /* MEASUREMENT ONLY: unmasked zmm tail (overruns) */\n" cnt);
       Buffer.add_buffer buf body_n;
       Buffer.add_string buf "    }\n"
     | "ladder" | "ladder_m3" ->
       if kind = T2 && ctx.tw_gen2 then
         Buffer.add_string buf (gen2_t2_decls Isa.avx2 "_y" ^ gen2_t2_decls Isa.sse2 "_n");
       if tail_policy = "ladder_m3" then (
         Buffer.add_string buf
           (Printf.sprintf "    if (%s - k == %d) {  /* 3 leftover complex: ONE k-masked zmm pass (policy.h L10) */\n        const __mmask8 _tm = (__mmask8)((1u << (2u * (unsigned)(%s - k))) - 1u);\n" cnt (per - 1) cnt);
         Buffer.add_buffer buf body_m;
         Buffer.add_string buf (Printf.sprintf "        k = %s;\n    }\n" cnt));
       Buffer.add_string buf (Printf.sprintf "    if (k + 2 <= %s) {  /* ladder: ymm pass, 2 complex */\n" cnt);
       Buffer.add_buffer buf body_y;
       Buffer.add_string buf "        k += 2;\n    }\n";
       Buffer.add_string buf (Printf.sprintf "    if (k < %s) {  /* ladder: xmm pass, 1 complex */\n" cnt);
       Buffer.add_buffer buf body_n;
       Buffer.add_string buf "    }\n"
     | _ ->
       Buffer.add_string buf "    /* odd-count tail: same DAG at VEX-128, one complex per iteration */\n";
       if kind = T2 && ctx.tw_gen2 then Buffer.add_string buf (gen2_t2_decls Isa.sse2 "_n");
       Buffer.add_string buf (Printf.sprintf "    for (; k < %s; ++k) {\n" cnt);
       Buffer.add_buffer buf body_n;
       Buffer.add_string buf "    }\n"));
  if rowloop
  then (
    Buffer.add_string buf "    zin += 2 * Gs;\n";
    Buffer.add_string buf "    zout += 2 * OGs;\n";
    Buffer.add_string buf "    }\n");
  if kind = T2C
  then (
    Buffer.add_string
      buf
      (Printf.sprintf "    twp += %d;\n" ((radix - 1) * 2));
    Buffer.add_string buf "    zin += 2 * Gs;\n";
    Buffer.add_string buf "    zout += 2 * Gs;\n";
    Buffer.add_string buf "    }\n");
  Buffer.add_string buf "}\n";
  if grouploop
  then (
    (* ── t2csgn wrapper: the in-kernel group loop over the natural-base
          table. zin_unused carries obase (a const size_t pointer), indexed
          g*count (the driver's natbase, one entry per block); group g's
          blocks start at zin + 2*g*count*R*Ls, its outputs at
          zout + 2*obase[g*count], its T2 record at tw_im + 2*VW*g; Gs is
          the GROUP COUNT (the column stride the body wants is R*Ls). ── *)
    Buffer.add_string buf "\n";
    Buffer.add_string
      buf
      (Abi.z11_signature
         ~alias_tolerant:true
         ~symbol:
           (Printf.sprintf
              "radix%d_z_t2csg%s%s%s_%s_%s"
              radix
              (if herm then "h" else "n")
              (if transposed then "t" else "")
              (if ctx.tw_gen2_pol <> "" then "_" ^ ctx.tw_gen2_pol else "")
              (if dir = Fwd then "fwd" else "bwd")
              isa.Isa.name)
         ~target_attr:(Isa.cx_target_attr isa)
         ());
    if herm && not transposed
    then
      Buffer.add_string
        buf
        (Printf.sprintf
           "    /* t2csgh: the group loop of t2csgn, the stores into the HALF SPECTRUM: zin_unused = \
            obase (the natural bases scaled to the caller's bins, stride count), zout = the \
            caller's spectrum, zout_unused = its mirror base (out + 2N); OLs / OGs = the leg \
            stride and column pitch there. Gs = groups; one call per stage. */\n\
           \    const size_t *obase = (const size_t *)zin_unused;\n\
           \    for (size_t g = 0; g < Gs; g++) {\n\
           \        for (size_t c = 0; c < Ls; c++)\n\
           \            _t2csgh%d_body(zin + 2 * (g * count * %d * Ls + c), zout,\n\
           \                           zout + 2 * (obase[g * count] + c), zout_unused,\n\
           \                           tw_re, tw_im + %d * g, Ls, %d * Ls, OLs, OGs, count);\n\
           \    }\n\
            }\n"
           radix
           radix
           (nb2 * 2 * vw)
           radix)
    else if herm
    then
      Buffer.add_string
        buf
        (Printf.sprintf
           "    /* t2csght: the transposed group loop reading the HALF SPECTRUM: zin = the \
            caller's spectrum, zin_unused = obase (its natural bases, scaled, stride count), \
            zout_unused = its mirror base (in + 2N); Ls / OLs = the leg stride and column \
            pitch there; the blocks go out in block order (a last stage: one column per \
            block, leg stride 1, column pitch R). Gs = groups; one call per stage. */\n\
           \    const size_t *obase = (const size_t *)zin_unused;\n\
           \    for (size_t g = 0; g < Gs; g++)   /* a last stage: one column per block */\n\
           \        _t2csght%d_body(zin + 2 * obase[g * count], zout_unused,\n\
           \                        zout + 2 * (g * count * %d), zin,\n\
           \                        tw_re, tw_im + %d * g, Ls, OLs, 1, %d, count);\n\
            }\n"
           radix
           radix
           (nb2 * 2 * vw)
           radix)
    else
    Buffer.add_string
      buf
      (Printf.sprintf
         "    /* t2csgn: in-kernel group loop over the natural-base table (zin_unused = \
          obase, stride count); Gs = groups; one call per stage. zout_unused, when \
          non-null, is the GROUP ORDER (size_t per group): the loop walks the groups in \
          that order — the driver passes natural-base order so consecutive groups fill \
          adjacent output lines (one write-allocate per line instead of one per \
          complex); the input reads scatter instead, one contiguous block each. */\n\
         \    const size_t *obase = (const size_t *)zin_unused;\n\
         \    const size_t *gord = (const size_t *)zout_unused;\n\
         \    for (size_t gq = 0; gq < Gs; gq++) {\n\
         \        const size_t g = gord ? gord[gq] : gq;\n\
         \        for (size_t c = 0; c < Ls; c++)\n\
         \            _t2csgn%d_body(zin + 2 * (g * count * %d * Ls + c), 0,\n\
         \                           zout + 2 * (obase[g * count] + c), 0,\n\
         \                           tw_re, tw_im + %d * g, Ls, %d * Ls, OLs, OGs, count);\n\
         \    }\n\
          }\n"
         radix
         radix
         (nb2 * 2 * vw)
         radix));
  Buffer.contents buf
;;

(* ═══════════════════════════════════════════════════════════════
 *  FUSED K=1 — the whole N-point transform as ONE function
 *
 * This is the IL-NATIVE shape, and it is deliberately NOT built by calling
 * the n1t/t2 codelets in sequence. Those carry the split family's staged
 * vocabulary — an 11-arg batched ABI, a memory plane crossed between two
 * function calls, and a RUNTIME twiddle table. At K=1 with N fixed at
 * generation time none of that is wanted:
 *
 *   - the reference library's own K=1 interleaved path is ONE function
 *     (docs/research/mkl_highN_cascade_anatomy.md: "the whole 2^k K=1
 *     cascade is ONE function", in-place on a contiguous plane);
 *   - every twiddle is a COMPILE-TIME constant when N is known, so a
 *     runtime table is pure waste — they become file-scope VLITs (CTwV);
 *   - the stage boundary is a register transpose, not an ABI crossing.
 *
 * STRUCTURE — four-step over N = n1*n2, both stages inside one function.
 * Index input as x[j1*n2 + j2] and output as X[k2*n1 + k1].
 *   stage A : for each PAIR of columns (j2, j2+1) — adjacent complexes, so
 *             one vector load per leg — run DFT_n1 over j1 lane-wise. Park
 *             to a function-scope plane P[k1][c].
 *   turn    : two permute2f128 per (k1-pair, c) regroup lanes from
 *             "two j2 of one k1" to "two k1 of one j2" — the four-step
 *             transpose, in REGISTERS.
 *   stage B : multiply by w_N^{k1*j2} (per-lane VLIT, since the two lanes
 *             carry k1 = 2d and 2d+1) and run DFT_n2 over j2. Stores land
 *             at complex k2*n1 + 2d — adjacent, so full-width, and that
 *             address IS natural order. No output permutation, ever.
 * ═══════════════════════════════════════════════════════════════ *)

(* ~chain: the factorization to emit, supplied BY THE CALLER. This emitter
   does NOT choose it.

   Plan selection is the planner's job, decided by MEASURED whole-plan search
   (docs/roadmap/z_chain_planner_notes.md: "DP prunes the search; it never
   composes costs"). An earlier version of this function picked a "squarest
   split" internally — a composed cost model, which both contradicted the
   calibrated chains and caused the measured losses: the N whose split landed
   on spill-free radices (16 = 4x4, 64 = 8x8) BEAT the reference library,
   while those landing on r16/r32 (256, 1024) sat at 0.85x of it. Emitters
   take the plan as INPUT. *)
(* the pieces the FP32 one-call kernels and their row loops share: what a row loop does with its
   arguments, the arguments a kernel leaves alone, the head of the loop *)
let rows_line ~(n : int) ~(bwd : bool) : string =
  Printf.sprintf
    "One call transforms count rows of %d single-precision complex points, each in natural order: \
     row k is read from zin + 2 k Gs and stored to zout + 2 k OGs, so Gs and OGs are the pitches of \
     the two planes in complex values. No other argument is used.%s"
    n
    (if bwd then " The backward DFT is not normalized." else "")
;;

let k1_unused ~(rows : bool) : string =
  if rows
  then
    "    (void)zin_unused; (void)zout_unused; (void)tw_re; (void)tw_im;\n\
    \    (void)Ls; (void)OLs;\n"
  else
    "    (void)zin_unused; (void)zout_unused; (void)tw_re; (void)tw_im;\n\
    \    (void)Ls; (void)Gs; (void)OLs; (void)OGs; (void)count;\n"
;;

let rows_loop = "    for (size_t k = 0; k < count; ++k, zin += 2 * Gs, zout += 2 * OGs) {\n"

(* ═══════════════════════════════════════════════════════════════
 *  THE FP32 FUSED K=1 (2026-11-11) -- --cil-k1 --cil-chain A:M at avx2_f32 / avx512_f32
 *
 * The whole N = A x M transform in one call, built on LAZY TERMS (cx_lazy.ml): the kernels of
 * the FP32 mono study (2026-11-08), which beat the two-call plans at N = 16 .. 1024. per = the
 * complex floats per vector: 4 (256 bits) or 8 (512 bits). Input index n = M a + m (leg a < A,
 * column m < M), output index k = k1 + A k2.
 *
 *   FUSED (N / per vectors <= twice the registers: N <= 128 at 256 bits, N <= 512 at 512): one DAG.
 *     pass 1, per column group q (columns per q .. per q + per - 1): leg a is ONE load,
 *             zin + 2 (M a + per q); DFT_A across the A registers; output k1 times W_N^(m k1) per
 *             lane (the lazy lane-varying twiddle: one FMA, the scale carried on); one per x per
 *             complex transpose per block of per k1 (Cx_math.transpose4_unpack: 8 shuffles;
 *             transpose8_unpack: 24) -> row m as A / per vectors, its scales transposed with it.
 *     pass 2, per lane vector t (k1 = per t .. per t + per - 1): DFT_M across the M rows; row k2
 *             stored at zout + 2 (A k2 + per t). Natural order in and out.
 *     Every output depends on every input, so every load precedes every store in any order of
 *     the DAG: zin == zout is legal (the signature carries no restrict).
 *
 *   BUFFERED (larger N): the same math, the data no longer fits the registers. Two loops in one
 *     function, constant strides and bounds, a plane of N complex between them:
 *     level 1, loop over the column groups q: the A legs, DFT_A, then output k1 >= 1 times the
 *             twiddles LOADED from the kernel's rodata table (record (q, k1) = WR [c c] per
 *             lane, WI [s s] per lane; the DFT's own lazy factor of output k1, the same in every
 *             group, is multiplied into the table), the unpack round of the transpose and the
 *             rest as 16-byte stores (store-form extracts: no shuffle): row m, A contiguous
 *             complex, at plane + 2 A m.
 *     level 2, loop over the lane vectors t: the M rows from plane + 2 A m + 2 per t, DFT_M, row
 *             k2 stored at zout + 2 A k2 + 2 per t.
 *     The plane is zout (plane = false): OUT OF PLACE ONLY, level 1 writes rows the later groups
 *     have not read. Or the kernel's own array on its stack (plane = true, the tag's i): level 1
 *     has read all of zin before level 2 stores, so zin == zout is legal -- the in-place kernel
 *     of the shape, the same operations.
 *
 * A, M powers of two, per .. 64. The 256-bit construction is also emitted under the avx512_f32
 * name (the tag's y: the AVX2 kernel with 32 registers to hold its values). The 11-argument z
 * ABI, every argument but zin and zout ignored: one transform per call. --cil-port P as on the
 * other FP32 kinds.
 *
 * rows (--cil-rowloop): the same body in a loop over the `count` rows of a plane, row k from
 * zin + 2 k Gs to zout + 2 k OGs, one row in each iteration: the row pass of a plane in one call
 * (the tag row<A>x<M>). A call for each row would load the constants again and pay the call and
 * its saved registers each time. A row's loads precede its stores, so zout may be zin with the same
 * pitch; the two-loop construction therefore takes this form with its own plane only. *)
let emit_k1_f32
      ~(rows : bool)
      ~(dir : dir)
      ~(a : int)
      ~(m : int)
      ~(port : int)
      ~(plane : bool)
      ~(isa : Isa.t)
      ~(uarch : Uarch.t)
  : string
  =
  if not (Isa.is_f32 isa && (Isa.bits isa = 256 || Isa.bits isa = 512))
  then
    failwith
      (Printf.sprintf
         "codelet_cil: the FP32 fused K=1 kernel is written for 4 complex per 256-bit vector and 8 \
          per 512-bit vector; target %s has no form"
         isa.Isa.name);
  let per = Isa.cpv isa in
  let ok x = x >= per && x <= 64 && x land (x - 1) = 0 in
  if not (ok a && ok m)
  then
    failwith
      (Printf.sprintf
         "codelet_cil: FP32 --cil-k1 --cil-chain A:M needs A and M powers of two in %d .. 64 at %d \
          complex per vector (%d:%d)"
         per
         per
         a
         m);
  if port < 0 || port > 100 then failwith "codelet_cil: --cil-port takes a percentage 0..100";
  let n = a * m in
  let bwd = dir = Bwd in
  let buffered = n / per > 2 * isa.Isa.vec_regs in
  if plane && not buffered
  then
    failwith
      (Printf.sprintf
         "codelet_cil: --cil-plane is the in-place form of a two-loop kernel; N = %d is one DAG here \
          and legal in place as it is"
         n);
  if rows && buffered && not plane
  then
    failwith
      (Printf.sprintf
         "codelet_cil: the row loop runs in place and out of place with one kernel: at N = %d, a \
          two-loop kernel, it needs --cil-plane"
         n);
  (* the 256-bit construction under the avx512_f32 name: the tag's y *)
  let ymm512 = isa.Isa.name = "avx512_f32" && Isa.bits isa = 256 in
  Cx_lazy.addsub := Isa.bits isa <= 256;
  (* the constructions first: their dry runs reset the IR *)
  let st = Cx_lazy.strategies ~bwd ~per (max a m) in
  Cx_render.colstride := false;
  Cx_render.herm := 0;
  Cx_render.port_pct := port;
  let ctx =
    make_ctx
      ~tw_group:false
      ~tw_log3:false
      ~tw_gen2:false
      ~colstride:false
      ~tw_pre:false
      ~st_turn:false
      ~st_turn_gs:false
      ~tangent:false
      ~rotfma:(rotfma_default ~isa_name:isa.Isa.name ~radix:n ~factored:false)
  in
  let tbl : consts = Hashtbl.create 64 in
  let plain = Cx_lazy.plain_of ~per in
  let nstores = ref 0 in
  (* One scheduled DAG into buf. sinks = (value, the C statements of its stores given its name).
     A load is declared where the schedule places it and a store right after its value. *)
  let emit_dag
        ~(buf : Buffer.t)
        ~(label : string)
        ~(ind : string)
        (sinks : (t * (string -> string list)) list)
    : unit
    =
    Cx_render.port_reset ();
    let idx : (int, int) Hashtbl.t = Hashtbl.create 64 in
    let roots = ref [] in
    let stores : (int, (string -> string list) list) Hashtbl.t = Hashtbl.create 64 in
    List.iter
      (fun ((e : t), g) ->
         let i =
           match Hashtbl.find_opt idx e.tag with
           | Some i -> i
           | None ->
             let i = Hashtbl.length idx in
             Hashtbl.replace idx e.tag i;
             roots := e :: !roots;
             i
         in
         Hashtbl.replace stores i (g :: Option.value ~default:[] (Hashtbl.find_opt stores i)))
      sinks;
    let assigns = List.mapi (fun i e -> Expr.Output (i, true), e) (List.rev !roots) in
    let assigns = Cx_pipeline.prepare_codelet ~who:label ~uarch assigns in
    let st_of : (int, (string -> string list) list) Hashtbl.t = Hashtbl.create 64 in
    List.iteri
      (fun i ((_ : Expr.elem_ref), (e : t)) ->
         Hashtbl.replace
           st_of
           e.tag
           (Option.value ~default:[] (Hashtbl.find_opt st_of e.tag)
            @ List.rev (Option.value ~default:[] (Hashtbl.find_opt stores i))))
      assigns;
    (* THE ORDER: construction order (Cx_cpl.schedule_asis), the builder's own depth-first order,
       in which a block of leg outputs is twiddled and turned as soon as it is complete and an
       output is stored as soon as it exists. These DAGs hold up to 64 live vectors on 16
       registers; measured 2026-11-11 on the 14900KF against the SR schedule (VFFT_CX_SCHED=sr)
       and the critical-path one (cpl): construction order is 5 to 20 % faster at N = 128
       (every shape) and from 512 up. *)
    let sch =
      match Sys.getenv_opt "VFFT_CX_SCHED" with
      | Some "sr" -> Sched.su_schedule uarch assigns
      | Some "cpl" | Some "cpl2" -> Cx_cpl.schedule uarch assigns
      | _ -> Cx_cpl.schedule_asis assigns
    in
    let rot_dead = rotfma_dead ~ctx ~roots:(List.map snd assigns) (List.map snd sch) in
    let seen : (int, unit) Hashtbl.t = Hashtbl.create 256 in
    let loaded : (int, unit) Hashtbl.t = Hashtbl.create 64 in
    let lazy_loads = Sys.getenv_opt "VFFT_CX_K1LOADS" <> Some "sched" in
    (* THE IN-PLACE LAW: every output of a DFT depends on every input, so in any order every load
       precedes every store, and a DAG may store over the plane it loaded (the fused kernel called
       with zin == zout; level 2 in zout). Checked, not assumed. *)
    let stored = ref false in
    Buffer.add_string buf (Printf.sprintf "%s{ /* %s */\n" ind label);
    List.iter
      (fun ((_ : Expr.elem_ref option), (e : t)) ->
         if not (Hashtbl.mem seen e.tag)
         then (
           Hashtbl.replace seen e.tag ();
           let z = Printf.sprintf "z%d" e.tag in
           let load (l : t) (ad : caddr) =
             if !stored
             then failwith "codelet_cil: emit_k1_f32: a load after a store (the in-place law)";
             Buffer.add_string
               buf
               (Printf.sprintf
                  "%s%s\n"
                  ind
                  (Isa.const_decl isa (Printf.sprintf "z%d" l.tag) (render_load isa ad)))
           in
           (match e.node with
            | CIn _ -> failwith "codelet_cil: emit_k1_f32: an unbound input"
            | CLoad ad -> if not lazy_loads then load e ad
            | _ ->
              (* a load is declared right before its first reader, wherever the order holds
                 it: no loaded value waits in a register for its partner *)
              if lazy_loads
              then
                List.iter
                  (fun (p : t) ->
                     match p.node with
                     | CLoad ad when not (Hashtbl.mem loaded p.tag) ->
                       Hashtbl.replace loaded p.tag ();
                       load p ad
                     | _ -> ())
                  (Cx_sched.Node.preds e);
              if not (Hashtbl.mem rot_dead e.tag)
              then
                Buffer.add_string
                  buf
                  (Printf.sprintf "%s%s\n" ind (Isa.const_decl isa z (render ~ctx isa tbl e))));
           match Hashtbl.find_opt st_of e.tag with
           | None -> ()
           | Some gs ->
             List.iter
               (fun g ->
                  List.iter
                    (fun s ->
                       stored := true;
                       incr nstores;
                       Buffer.add_string buf (Printf.sprintf "%s%s;\n" ind s))
                    (g z))
               gs;
             Hashtbl.remove st_of e.tag))
      sch;
    if Hashtbl.length st_of <> 0
    then failwith "codelet_cil: emit_k1_f32: an output was not scheduled";
    Buffer.add_string buf (Printf.sprintf "%s}\n" ind)
  in
  let body = Buffer.create 65536 in
  let table = Buffer.create 4096 in
  let sym =
    Printf.sprintf
      "radix%d_z_%s%dx%d%s%s_%s_%s"
      n
      (if rows then "row" else "mono")
      a
      m
      (if ymm512 then "y" else "")
      (if plane then "i" else "")
      (if bwd then "bwd" else "fwd")
      isa.Isa.name
  in
  let quads = m / per in
  let lanes = Array.init per (fun j -> j) in
  if not buffered
  then (
    reset ();
    let c : (int * int, Cx_lazy.term) Hashtbl.t = Hashtbl.create 64 in
    let sinks = ref [] in
    let pass2 (t : int) : unit =
      let rows = Array.init m (fun mm -> Hashtbl.find c (mm, t)) in
      let (_ : Cx_lazy.term array) =
        Cx_lazy.dft
          ~out:(fun k2 term ->
            let ad = AZoutAbs (2 * ((a * k2) + (per * t))) in
            sinks := (Cx_lazy.mat term, fun z -> [ render_store isa ad z ]) :: !sinks)
          ~bwd
          ~st
          rows
      in
      ()
    in
    for q = 0 to quads - 1 do
      let xs = Array.init a (fun aa -> plain (cload (AZinAbs (2 * ((m * aa) + (per * q)))))) in
      let y : Cx_lazy.term option array = Array.make a None in
      (* pass-1 output k1 exists: once the per outputs of its block t all do, twiddle and turn
         the block (and, with a single column group, run its pass 2) right there, so the block's
         values die early *)
      let block (k1 : int) (term : Cx_lazy.term) : unit =
        y.(k1) <- Some term;
        let t = k1 / per in
        if Array.for_all (fun j -> y.((per * t) + j) <> None) lanes
        then (
          let ys =
            Array.init per (fun j ->
              let k = (per * t) + j in
              let yk = Option.get y.(k) in
              if k = 0
              then plain (Cx_lazy.mat yk)
              else Cx_lazy.twiddle ~bwd yk (Array.init per (fun i -> ((per * q) + i) * k)) n)
          in
          let zs = Array.map (fun (y : Cx_lazy.term) -> y.Cx_lazy.z) ys in
          let cols = if per = 4 then Cx_math.transpose4_unpack zs else Cx_math.transpose8_unpack zs in
          for i = 0 to per - 1 do
            (* row per q + i, lane j = k1 per t + j: the scales transpose with the values *)
            Hashtbl.replace
              c
              ((per * q) + i, t)
              { Cx_lazy.z = cols.(i); s = Array.init per (fun j -> ys.(j).Cx_lazy.s.(i)); r = 0 }
          done;
          if quads = 1 then pass2 t)
      in
      let (_ : Cx_lazy.term array) = Cx_lazy.dft ~out:block ~bwd ~st xs in
      ()
    done;
    if quads > 1
    then
      for t = 0 to (a / per) - 1 do
        pass2 t
      done;
    emit_dag
      ~buf:body
      ~label:(Printf.sprintf "N = %d = %d x %d, fused" n a m)
      ~ind:"    "
      (List.rev !sinks);
    if !nstores <> n / per then failwith "codelet_cil: emit_k1_f32: store count")
  else (
    (* ── level 1 ── *)
    reset ();
    let rec_f = 4 * per in
    (* a twiddle record in floats: WR, then WI *)
    let xs = Array.init a (fun aa -> plain (cload (ANamed ("pi", 2 * m * aa)))) in
    let fac = Array.make a (1.0, 0) in
    let yp : t option array = Array.make a None in
    (* the 128-bit unit u of z (complex lanes 2u, 2u+1) stored at po + off *)
    let st128 (u : int) (off : int) (z : string) : string =
      Isa.storeu_cx_unit isa (Printf.sprintf "po[%d]" off) z u
    in
    let sinks = ref [] in
    (* leg output k1 exists: its table twiddle at once; once the per outputs of its block t all
       exist, the block's unpack round and its 16-byte stores *)
    let block (k1 : int) (term : Cx_lazy.term) : unit =
      if not (Cx_lazy.all_eq term.Cx_lazy.s.(0) term.Cx_lazy.s)
      then failwith "codelet_cil: emit_k1_f32: a lane-varying factor out of the leg DFT";
      fac.(k1) <- term.Cx_lazy.s.(0), term.Cx_lazy.r;
      yp.(k1)
      <- Some
           (if k1 = 0
            then Cx_lazy.mat term
            else
              ctwa
                (ANamed ("pt", (k1 - 1) * rec_f))
                (ANamed ("pt", ((k1 - 1) * rec_f) + (2 * per)))
                term.Cx_lazy.z);
      let t = k1 / per in
      if Array.for_all (fun j -> yp.((per * t) + j) <> None) lanes
      then (
      let g j = Option.get yp.((per * t) + j) in
      (* row i of the group, A contiguous complex at po + 2 A i; this block is its floats
         2 per t .. 2 per t + 2 per - 1 *)
      let row i = (2 * a * i) + (2 * per * t) in
      if per = 4
      then (
      let u0 = cunpack (g 0) (g 1) false
      and u1 = cunpack (g 0) (g 1) true
      and u2 = cunpack (g 2) (g 3) false
      and u3 = cunpack (g 2) (g 3) true in
      sinks := (u0, fun z -> [ st128 0 (row 0) z; st128 1 (row 2) z ]) :: !sinks;
      sinks := (u2, fun z -> [ st128 0 (row 0 + 4) z; st128 1 (row 2 + 4) z ]) :: !sinks;
      sinks := (u1, fun z -> [ st128 0 (row 1) z; st128 1 (row 3) z ]) :: !sinks;
      sinks := (u3, fun z -> [ st128 0 (row 1 + 4) z; st128 1 (row 3 + 4) z ]) :: !sinks)
      else
        (* the pair (g 2j, g 2j+1): unit u of its low unpack = (g 2j [2u], g 2j+1 [2u]) = the
           complex 2j, 2j+1 of row 2u in this block; of its high unpack, of row 2u+1 *)
        for j = 0 to (per / 2) - 1 do
          let lo = cunpack (g (2 * j)) (g ((2 * j) + 1)) false in
          sinks
          := ( lo
             , fun z -> List.init (per / 2) (fun u -> st128 u (row (2 * u) + (4 * j)) z) )
             :: !sinks;
          let hi = cunpack (g (2 * j)) (g ((2 * j) + 1)) true in
          sinks
          := ( hi
             , fun z -> List.init (per / 2) (fun u -> st128 u (row ((2 * u) + 1) + (4 * j)) z) )
             :: !sinks
        done)
    in
    let (_ : Cx_lazy.term array) = Cx_lazy.dft ~out:block ~bwd ~st xs in
    Buffer.add_string
      body
      (Printf.sprintf
         "    for (size_t q = 0; q < %d; ++q) {\n\
         \        const float *pi = zin + %d * q;\n\
         \        const float *pt = TW_%s + q * %d;\n\
         \        float *po = %s + q * %d;\n"
         quads
         (2 * per)
         sym
         ((a - 1) * rec_f)
         (if plane then "P" else "zout")
         (2 * per * a));
    emit_dag
      ~buf:body
      ~label:
        (Printf.sprintf
           "level 1: columns %dq .. %dq+%d: DFT_%d of the legs, the table twiddles, rows %dq .. %dq+%d into %s"
           per
           per
           (per - 1)
           a
           per
           per
           (per - 1)
           (if plane then "the plane" else "zout"))
      ~ind:"        "
      (List.rev !sinks);
    Buffer.add_string body "    }\n";
    if !nstores <> a * per / 2 then failwith "codelet_cil: emit_k1_f32: level-1 store count";
    (* the table: record (q, k1) at float (q (A-1) + k1-1) rec_f: WR, then WI *)
    Buffer.add_string
      table
      (Printf.sprintf
         "/* W_%d^(m k1) for m = %dq .. %dq+%d (the lanes), times the leg DFT's pending factor of output k1:\n\
         \ * record (q, k1 >= 1) at float (q * %d + k1 - 1) * %d = WR [c c] per lane, then WI [s s] per lane */\n\
          static const float TW_%s[%d] __attribute__((aligned(64))) = {\n"
         n
         per
         per
         (per - 1)
         (a - 1)
         rec_f
         sym
         (quads * (a - 1) * rec_f));
    for q = 0 to quads - 1 do
      for k1 = 1 to a - 1 do
        let s0, r = fac.(k1) in
        let ws =
          Array.init per (fun i ->
            let c, s = Cx_lazy.cs ~bwd (((per * q) + i) * k1) n in
            let c, s = c *. s0, s *. s0 in
            if r <> 0 then -.s, c else c, s)
        in
        let line f =
          String.concat
            ", "
            (Array.to_list
               (Array.map
                  (fun w ->
                     let x = Isa.flit isa (f w) in
                     x ^ ", " ^ x)
                  ws))
        in
        Buffer.add_string table (Printf.sprintf "    %s,\n    %s,\n" (line fst) (line snd))
      done
    done;
    Buffer.add_string table "};\n";
    (* ── level 2 ── *)
    nstores := 0;
    reset ();
    let rows = Array.init m (fun mm -> plain (cload (ANamed ("pr", 2 * a * mm)))) in
    let sinks2 = ref [] in
    let (_ : Cx_lazy.term array) =
      Cx_lazy.dft
        ~out:(fun k2 term ->
          let ad = ANamed ((if plane then "pw" else "pr"), 2 * a * k2) in
          sinks2 := (Cx_lazy.mat term, fun z -> [ render_store isa ad z ]) :: !sinks2)
        ~bwd
        ~st
        rows
    in
    let sinks = List.rev !sinks2 in
    Buffer.add_string
      body
      (if plane
       then
         Printf.sprintf
           "    for (size_t t = 0; t < %d; ++t) {\n\
           \        const float *pr = P + %d * t;\n\
           \        float *pw = zout + %d * t;\n"
           (a / per)
           (2 * per)
           (2 * per)
       else
         Printf.sprintf
           "    for (size_t t = 0; t < %d; ++t) {\n        float *pr = zout + %d * t;\n"
           (a / per)
           (2 * per));
    emit_dag
      ~buf:body
      ~label:
        (Printf.sprintf
           "level 2: lanes k1 = %dt .. %dt+%d: DFT_%d of the rows, %s"
           per
           per
           (per - 1)
           m
           (if plane then "from the plane into zout" else "in place in zout"))
      ~ind:"        "
      sinks;
    Buffer.add_string body "    }\n";
    if !nstores <> m then failwith "codelet_cil: emit_k1_f32: level-2 store count");
  let strat_line =
    String.concat
      ", "
      (List.filter_map
         (fun r ->
            if r <= max a m
            then Some (Printf.sprintf "DFT_%d %s" r (Cx_lazy.strat_name (st r)))
            else None)
         [ 4; 8; 16; 32; 64 ])
  in
  let buf = Buffer.create 65536 in
  Kernel_header.main_body
    ~what:(if rows then "one row, each statement once" else "the whole transform, each statement once")
    (Buffer.contents body);
  Buffer.add_string
    buf
    (Kernel_header.make
       ~isa
       ~symbol:sym
       ~title:
         (Printf.sprintf
            (if rows
             then ("the %d-point %s DFT of every row of a plane, as %d x %d" : _ format4)
             else "the whole %d-point %s DFT in one call, as %d x %d")
            n
            (if bwd then "backward" else "forward")
            a
            m)
       ([ (if rows
           then rows_line ~n ~bwd
           else
             Printf.sprintf
               "One call is one transform of %d single-precision complex points in natural order: \
                zin is the input and zout the output, and no other argument is used.%s"
               n
               (if bwd then " The backward DFT is not normalized." else ""))
        ; (if not buffered
           then
             Printf.sprintf
               "Both passes are one straight-line body. Pass 1 takes, for each group of %d \
                columns, the DFT of %d points across the registers, multiplies each output by its \
                twiddle, and transposes the registers. Pass 2 takes the DFT of %d points across \
                the rows, and stores. Every twiddle is a constant of the file. Every output \
                depends on every input, so all the loads%s come before the first store: zout may \
                be zin%s."
               per
               a
               m
               (if rows then " of a row" else "")
               (if rows then ", with the same pitch" else "")
           else if plane
           then
             Printf.sprintf
               "The transform is two loops with a work plane between them, an array on the stack \
                of the kernel. Loop 1, over the groups of %d columns: the DFT of %d points, the \
                twiddles from a table of the file, the transpose, and the rows stored to the \
                plane. Loop 2: the DFT of %d points across the rows of the plane, stored to zout. \
                Loop 1 has read all of %s before loop 2 stores, so zout may be zin%s."
               per
               a
               m
               (if rows then "the row" else "zin")
               (if rows then ", with the same pitch" else ": this is the in-place kernel of the size")
           else
             Printf.sprintf
               "The transform is two loops with a work plane between them, and the plane is zout. \
                Loop 1, over the groups of %d columns: the DFT of %d points, the twiddles from a \
                table of the file, the transpose, and the rows stored to zout. Loop 2: the DFT of \
                %d points across those rows, in place in zout. Loop 1 writes rows that later \
                groups have not read yet, so the kernel runs out of place only: zout must not be \
                zin."
               per
               a
               m)
        ; Printf.sprintf
            "The transforms inside it are built on pending scales: a constant twiddle leaves a \
             real scale on its value, and the fused multiply-add of the next butterfly takes it \
             in. For each size the construction with the fewest operations is taken: %s."
            strat_line
        ]
        @ (if ymm512
           then
             [ "This is the 256-bit kernel under the name of the 512-bit build: the same body, \
                with 32 registers to hold its values."
             ]
           else [])
        @
        if port > 0
        then
          [ Printf.sprintf
              "--cil-port %d: that share, in percent, of the plain additions and subtractions of \
               the data is written as fused multiply-adds by 1, which gives the same bits and \
               runs on the multiplier ports."
              port
          ]
        else []));
  Buffer.add_string buf "#include <immintrin.h>\n#include <stddef.h>\n\n";
  Buffer.add_string buf (emit_const_decls isa tbl);
  Buffer.add_buffer buf table;
  Buffer.add_string buf "\n";
  Buffer.add_string
    buf
    (Abi.z11_signature
       ~alias_tolerant:true
       ~elem:(Isa.elem isa)
       ~symbol:sym
       ~target_attr:(Isa.cx_target_attr isa)
       ());
  Buffer.add_string buf (k1_unused ~rows);
  if plane
  then
    Buffer.add_string
      buf
      (Printf.sprintf
         "    float P[%d] __attribute__((aligned(64)));   /* the plane between the two loops: N complex */\n"
         (2 * n));
  if rows then Buffer.add_string buf rows_loop;
  Buffer.add_buffer buf body;
  if rows then Buffer.add_string buf "    }\n";
  Buffer.add_string buf "}\n";
  Buffer.contents buf
;;

(* ═══════════════════════════════════════════════════════════════
 *  THE FP32 SMALL K=1 (2026-11-11) -- --cil-k1 --cil-chain 1:2 / 1:4 / 2:4
 *
 * N = 2, 4, 8 in one call with the points in the LANES of one or two vectors (4 complex floats
 * per 256 bits): too few points for a DFT across registers, so the stages run inside the vector
 * through half exchanges and unpacks, and every sign and quarter turn is the constant of an FMA.
 *   N = 2 (1:2)  one 128-bit vector [x0 x1]: its halves exchanged, one FMA.
 *   N = 4 (1:4)  two 128-bit vectors [x0 x1] [x2 x3]: sum and difference, the two interleaves,
 *                one swap, two FMAs.
 *   N = 8 (2:4)  two 256-bit vectors: a = x + y (the even outputs' inputs), b = (x - y) W_8^lane
 *                (the odd ones'); both four-point transforms at once in the interleaved pairs
 *                [a b]: 15 operations.
 * Every load precedes every store: zin == zout is legal. The same 256-bit text under both FP32
 * ISA names. The 11-argument z ABI, every argument but zin and zout ignored.
 *
 * rows (--cil-rowloop): the loop over the rows of a plane, as in emit_k1_f32. A row of 2 or 4
 * points fills half a vector, so two rows go through together, one in each 128-bit half: the
 * halves are loaded from the two rows and stored to them, and the operations between are those of
 * one row. An odd last row runs the one-row text, so a row's bits do not depend on its neighbours. *)
let emit_k1_f32_small
      ~(rows : bool)
      ~(dir : dir)
      ~(a : int)
      ~(m : int)
      ~(isa : Isa.t)
      ~uarch:(_ : Uarch.t)
  : string
  =
  if not (Isa.is_f32 isa && Isa.bits isa = 256)
  then failwith "codelet_cil: the FP32 small K=1 kernels are 256-bit text (emit_k1 passes that form)";
  let n = a * m in
  if not (List.mem (a, m) [ 1, 2; 1, 4; 2, 4 ])
  then
    failwith
      (Printf.sprintf
         "codelet_cil: FP32 --cil-k1 below 16 points takes --cil-chain 1:2, 1:4 or 2:4 (%d:%d)"
         a
         m);
  let bwd = dir = Bwd in
  let f = Isa.flit isa in
  let sym =
    Printf.sprintf
      "radix%d_z_%s%dx%d_%s_%s"
      n
      (if rows then "row" else "mono")
      a
      m
      (if bwd then "bwd" else "fwd")
      isa.Isa.name
  in
  let consts, body =
    match n with
    | 2 ->
      ( Printf.sprintf "static const __m128 _K2 = { %s, %s, %s, %s };\n" (f 1.0) (f 1.0) (f (-1.0)) (f (-1.0))
      , "    const __m128 x = _mm_loadu_ps(zin);              /* x0 x1 */\n\
        \    const __m128 t = _mm_shuffle_ps(x, x, 0x4E);     /* x1 x0 */\n\
        \    _mm_storeu_ps(zout, _mm_fmadd_ps(x, _K2, t));    /* x0 + x1, x0 - x1 */\n" )
    | 4 ->
      (* X1 = d0 -+ i d1, X3 = d0 +- i d1 (forward: -, +): i d1 through the swap, its signs in _K4 *)
      let k = if bwd then [ 1.0; 1.0; -1.0; 1.0 ] else [ 1.0; 1.0; 1.0; -1.0 ] in
      ( Printf.sprintf "static const __m128 _K4 = { %s };\n" (String.concat ", " (List.map f k))
      , "    const __m128 lo = _mm_loadu_ps(zin);             /* x0 x1 */\n\
        \    const __m128 hi = _mm_loadu_ps(zin + 4);         /* x2 x3 */\n\
        \    const __m128 s = _mm_add_ps(lo, hi);             /* s0 = x0 + x2, s1 = x1 + x3 */\n\
        \    const __m128 d = _mm_sub_ps(lo, hi);             /* d0 = x0 - x2, d1 = x1 - x3 */\n\
        \    const __m128 p = _mm_movelh_ps(s, d);            /* s0 d0 */\n\
        \    const __m128 q = _mm_permute_ps(_mm_movehl_ps(d, s), 0xB4);   /* s1, d1 with re and im swapped */\n\
        \    _mm_storeu_ps(zout, _mm_fmadd_ps(q, _K4, p));        /* X0 = s0 + s1, X1 */\n\
        \    _mm_storeu_ps(zout + 4, _mm_fnmadd_ps(q, _K4, p));   /* X2 = s0 - s1, X3 */\n" )
    | _ ->
      let w = Array.init 4 (fun j -> Cx_lazy.cs ~bwd j 8) in
      let wc = String.concat ", " (Array.to_list (Array.map (fun (c, _) -> f c ^ ", " ^ f c) w)) in
      let ws = String.concat ", " (Array.to_list (Array.map (fun (_, s) -> f (-.s) ^ ", " ^ f s) w)) in
      let kf = if bwd then [ -1.0; 1.0; -1.0; 1.0 ] else [ 1.0; -1.0; 1.0; -1.0 ] in
      ( Printf.sprintf
          "static const __m256 _W8_c = { %s };   /* W_8^lane: [c c] per lane */\n\
           static const __m256 _W8_s = { %s };   /* [-s s] per lane */\n\
           static const __m256 _KH = { %s, %s, %s, %s, %s, %s, %s, %s };   /* + on the low half, - on the high */\n\
           static const __m256 _KF = { %s, %s, %s, %s, %s };   /* the high half's quarter turn: its signs */\n"
          wc
          ws
          (f 1.0) (f 1.0) (f 1.0) (f 1.0) (f (-1.0)) (f (-1.0)) (f (-1.0)) (f (-1.0))
          (f 1.0) (f 1.0) (f 1.0) (f 1.0)
          (String.concat ", " (List.map f kf))
      , "    const __m256 x = _mm256_loadu_ps(zin);           /* x0 .. x3 */\n\
        \    const __m256 y = _mm256_loadu_ps(zin + 8);       /* x4 .. x7 */\n\
        \    const __m256 a = _mm256_add_ps(x, y);            /* a_j = x_j + x_j+4: X0 X2 X4 X6 = DFT_4(a) */\n\
        \    const __m256 e = _mm256_sub_ps(x, y);\n\
        \    const __m256 b = _mm256_fmadd_ps(e, _W8_c, _mm256_mul_ps(_mm256_permute_ps(e, 0xB1), _W8_s));   /* b_j = e_j W_8^j: X1 X3 X5 X7 = DFT_4(b) */\n\
        \    const __m256 u0 = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(a), _mm256_castps_pd(b)));   /* a0 b0 | a2 b2 */\n\
        \    const __m256 u1 = _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(a), _mm256_castps_pd(b)));   /* a1 b1 | a3 b3 */\n\
        \    const __m256 p = _mm256_fmadd_ps(u0, _KH, _mm256_permute2f128_ps(u0, u0, 0x01));   /* a0+a2 b0+b2 | a0-a2 b0-b2 */\n\
        \    const __m256 g = _mm256_fmadd_ps(u1, _KH, _mm256_permute2f128_ps(u1, u1, 0x01));   /* a1+a3 b1+b3 | a1-a3 b1-b3 */\n\
        \    const __m256 h = _mm256_permutevar_ps(g, _mm256_setr_epi32(0, 1, 2, 3, 1, 0, 3, 2));   /* the high half's re and im swapped */\n\
        \    _mm256_storeu_ps(zout, _mm256_fmadd_ps(h, _KF, p));        /* X0 X1 X2 X3 */\n\
        \    _mm256_storeu_ps(zout + 8, _mm256_fnmadd_ps(h, _KF, p));   /* X4 X5 X6 X7 */\n" )
  in
  (* the row loop of 2 and 4 points: rows k and k + 1 in the low and the high half *)
  let consts, body, pair_note =
    if not rows
    then consts, body, ""
    else (
      let one = String.concat "\n" (List.map (fun l -> if l = "" then l else "    " ^ l) (String.split_on_char '\n' body)) in
      let two at name note =
        Printf.sprintf
          "        const __m256 %s = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(zin%s)), \
           _mm_loadu_ps(zin + 2 * Gs%s), 1);   /* %s */\n"
          name
          at
          at
          note
      in
      let halves at v =
        Printf.sprintf
          "        _mm_storeu_ps(zout%s, _mm256_castps256_ps128(%s));\n\
          \        _mm_storeu_ps(zout + 2 * OGs%s, _mm256_extractf128_ps(%s, 1));\n"
          at
          v
          at
          v
      in
      let wide name k =
        Printf.sprintf
          "static const __m256 %s = { %s };   /* the same for two rows */\n"
          name
          (String.concat ", " (List.map f (k @ k)))
      in
      let pairs text =
        "    for (; count >= 2; count -= 2, zin += 4 * Gs, zout += 4 * OGs) {\n"
        ^ text
        ^ "    }\n    if (count) {\n"
        ^ one
        ^ "    }\n"
      in
      match n with
      | 2 ->
        ( consts ^ wide "_K2w" [ 1.0; 1.0; -1.0; -1.0 ]
        , pairs
            (two "" "x" "x0 x1 of both rows"
             ^ "        const __m256 t = _mm256_shuffle_ps(x, x, 0x4E);\n\
               \        const __m256 y = _mm256_fmadd_ps(x, _K2w, t);\n"
             ^ halves "" "y")
        , " Two rows run together, one in each half of a vector, and an odd last row alone." )
      | 4 ->
        ( consts ^ wide "_K4w" (if bwd then [ 1.0; 1.0; -1.0; 1.0 ] else [ 1.0; 1.0; 1.0; -1.0 ])
        , pairs
            (two "" "lo" "x0 x1 of both rows"
             ^ two " + 4" "hi" "x2 x3 of both rows"
             ^ "        const __m256 s = _mm256_add_ps(lo, hi);\n\
               \        const __m256 d = _mm256_sub_ps(lo, hi);\n\
               \        const __m256 p = _mm256_shuffle_ps(s, d, 0x44);   /* s0 d0 */\n\
               \        const __m256 q = _mm256_shuffle_ps(s, d, 0xBE);   /* s1, d1 with re and im swapped */\n\
               \        const __m256 y0 = _mm256_fmadd_ps(q, _K4w, p);\n\
               \        const __m256 y1 = _mm256_fnmadd_ps(q, _K4w, p);\n"
             ^ halves "" "y0"
             ^ halves " + 4" "y1")
        , " Two rows run together, one in each half of a vector, and an odd last row alone." )
      | _ -> consts, rows_loop ^ one ^ "    }\n", "")
  in
  let buf = Buffer.create 4096 in
  Kernel_header.main_body ~what:(if rows then "the loop over the rows" else "the whole transform") body;
  Buffer.add_string
    buf
    (Kernel_header.make
       ~isa
       ~symbol:sym
       ~title:
         (Printf.sprintf
            (if rows
             then ("the %d-point %s DFT of every row of a plane, in the lanes of %s" : _ format4)
             else "the whole %d-point %s DFT in one call, in the lanes of %s")
            n
            (if bwd then "backward" else "forward")
            (match n with
             | 2 -> "one 128-bit vector"
             | 4 -> "two 128-bit vectors"
             | _ -> "two 256-bit vectors"))
       [ (if rows
          then
            rows_line ~n ~bwd
            ^ " There are too few points for a transform across registers, so the stages run inside \
               the vectors, through exchanges of halves and interleaves, and every sign and quarter \
               turn is the constant of a fused multiply-add."
            ^ pair_note
            ^ " The loads of a row come before its first store: zout may be zin, with the same pitch."
          else
            Printf.sprintf
              "One call is one transform of %d single-precision complex points in natural order: zin \
               is the input and zout the output, and no other argument is used. There are too few \
               points for a transform across registers, so the stages run inside the vectors, \
               through exchanges of halves and interleaves, and every sign and quarter turn is the \
               constant of a fused multiply-add. All the loads come before the first store: zout \
               may be zin.%s"
              n
              (if bwd then " The backward DFT is not normalized." else ""))
       ]);
  Buffer.add_string buf "#include <immintrin.h>\n#include <stddef.h>\n\n";
  Buffer.add_string buf consts;
  Buffer.add_string buf "\n";
  Buffer.add_string
    buf
    (Abi.z11_signature
       ~alias_tolerant:true
       ~elem:(Isa.elem isa)
       ~symbol:sym
       ~target_attr:(Isa.cx_target_attr isa)
       ());
  Buffer.add_string buf (k1_unused ~rows);
  Buffer.add_string buf body;
  Buffer.add_string buf "}\n";
  Buffer.contents buf
;;

let emit_k1
      ~(port : int)
      ~(plane : bool)
      ~(ymm : bool)
      ~(rows : bool)
      ~(tangent : bool)
      ~(dir : dir)
      ~(chain_a : int list)
      ~(chain_b : int list)
      ~(isa : Isa.t)
      ~(uarch : Uarch.t)
  : string
  =
  if Isa.is_f32 isa
  then (
    (* FP32: the lazy-term kernel above; one factor per pass (its DFT constructions are chosen
       per size by operation count, cx_lazy.ml) *)
    match chain_a, chain_b with
    | [ a ], [ m ] ->
      (* the 256-bit text under this ISA's name: the small kernels always, and the --cil-ymm form
         of the others at avx512_f32 (the AVX2 kernel with 32 registers to hold its values) *)
      let isa256 =
        if Isa.bits isa = 256
        then isa
        else { Isa.avx2_f32 with Isa.name = isa.Isa.name; target_attr = Isa.cx_target_attr isa }
      in
      if a < 4 || m < 4
      then (
        if port <> 0 || plane || ymm
        then failwith "codelet_cil: the FP32 small K=1 kernels (below 16 points) take no setting";
        emit_k1_f32_small ~rows ~dir ~a ~m ~isa:isa256 ~uarch)
      else (
        if ymm && Isa.bits isa = 256
        then failwith "codelet_cil: --cil-ymm is the 256-bit form at avx512_f32; avx2_f32 is 256 bits already";
        emit_k1_f32 ~rows ~dir ~a ~m ~port ~plane ~isa:(if ymm then isa256 else isa) ~uarch)
    | _ -> failwith "codelet_cil: FP32 --cil-k1 takes --cil-chain A:M, one factor per pass")
  else (
  if port <> 0 then failwith "codelet_cil: --cil-port is an FP32 setting";
  if plane || ymm then failwith "codelet_cil: --cil-plane and --cil-ymm are FP32 settings";
  if rows then failwith "codelet_cil: --cil-rowloop on --cil-k1 is an FP32 setting (FP64: --cil-row)";
  Cx_render.colstride := false;
  (* the mono path never column-strides *)
  let ctx =
    make_ctx
      ~tw_group:false
      ~tw_log3:false
      ~tw_gen2:false
      ~colstride:false
      ~tw_pre:false
      ~st_turn:false
      ~st_turn_gs:false
      ~tangent
      ~rotfma:
        (rotfma_default
           ~isa_name:isa.Isa.name
           ~radix:(List.fold_left ( * ) 1 (chain_a @ chain_b))
           ~factored:false)
  in
  ignore ctx.mono_spill_slots;
  let vw = isa.Isa.vec_width in
  if vw <> 4 then failwith "codelet_cil: fused K=1 is written for 2 complex/vector (avx2)";
  if chain_a = [] || chain_b = []
  then failwith "codelet_cil: emit_k1 needs a factorization for BOTH passes";
  List.iter
    (fun r ->
       if r < 2 || r > 64 || r land (r - 1) <> 0
       then
         failwith
           (Printf.sprintf
              "codelet_cil: chain factor %d must be a power of two in [2,64]"
              r))
    (chain_a @ chain_b);
  let n1 = List.fold_left ( * ) 1 chain_a
  and n2 = List.fold_left ( * ) 1 chain_b in
  let n = n1 * n2 in
  (* The chain is part of the IDENTITY, not a comment: candidates for one N
     must coexist in one binary to be raced, and the wisdom that names a
     winner has to be able to name it. *)
  let tag_of l = String.concat "x" (List.map string_of_int l) in
  let chain_tag = "a" ^ tag_of chain_a ^ "_b" ^ tag_of chain_b in
  let sign = if dir = Fwd then `Fwd else `Bwd in
  let sgn = if dir = Fwd then -1.0 else 1.0 in
  let pi = 4.0 *. atan 1.0 in
  let tbl : consts = Hashtbl.create 64 in
  let body = Buffer.create 16384 in
  (* VFFT_CX_K1DAG=1 (opt-in): stage B's register transpose becomes DAG data
     — ins are CTurn(CLoad P, CLoad P) nodes, scheduled and rendered like
     everything else. NOT byte-identical to the legacy _a/_b/_t glue (every
     def renames), which is why it is a MODE, gated semantically (bitwise
     output equality) rather than textually. Default = legacy, byte-identical. *)
  let k1dag = Sys.getenv_opt "VFFT_CX_K1DAG" = Some "1" in
  (* One scheduled sub-DAG. Tags restart per call, so each gets its own C
     brace scope; `pre` emits glue (the legacy register transpose) inside it. *)
  let pass
        ~(label : string)
        ~(nin : int)
        ~(pre : unit -> unit)
        ~(lsrc_of : int -> [ `Addr of caddr | `Name of string | `Node of t ])
        ~(build : t array -> t array)
        ~(store : int -> t -> unit)
    : unit
    =
    reset ();
    (* COMPLETE-IR: `Addr inputs are CLoad nodes (stage A — plane loads);
       `Name inputs stay CIn aliases of pre()'s transpose locals (legacy
       stage B); `Node inputs are caller-built subgraphs (K1DAG stage B —
       the in-DAG transpose). Addr/Name keep cin/cload creation order ⇒
       same tags ⇒ byte-identical legacy text. *)
    let ins =
      Array.init nin (fun i ->
        match lsrc_of i with
        | `Addr a -> cload a
        | `Name _ -> cin i
        | `Node e -> e)
    in
    let outs = build ins in
    let assigns = Array.to_list (Array.mapi (fun i e -> Expr.Output (i, true), e) outs) in
    let assigns = Cx_pipeline.prepare_codelet ~who:label ~uarch assigns in
    let sch = cx_schedule uarch assigns in
    let rot_dead = rotfma_dead ~ctx ~roots:(List.map snd assigns) (List.map snd sch) in
    Buffer.add_string body (Printf.sprintf "    { /* %s */\n" label);
    pre ();
    (* Addr/Name ins print here (the load edge) and are pre-marked so the
       def walk never reprints them; `Node ins render in the def walk with
       their CLoad children. *)
    let seen : (int, unit) Hashtbl.t = Hashtbl.create 256 in
    Array.iteri
      (fun i (e : t) ->
         match lsrc_of i with
         | `Node _ -> ()
         | `Addr a ->
           Hashtbl.replace seen e.tag ();
           Buffer.add_string
             body
             (Printf.sprintf
                "    %s\n"
                (Isa.const_decl
                   isa
                   (Printf.sprintf "z%d" e.tag)
                   (Isa.loadu_pd isa (addr_str a))))
         | `Name s ->
           Hashtbl.replace seen e.tag ();
           Buffer.add_string
             body
             (Printf.sprintf
                "    %s\n"
                (Isa.const_decl isa (Printf.sprintf "z%d" e.tag) s)))
      ins;
    List.iter
      (fun ((_ : Expr.elem_ref option), (e : t)) ->
         match e.node with
         | CIn _ -> ()
         | _ ->
           if not (Hashtbl.mem seen e.tag || Hashtbl.mem rot_dead e.tag)
           then (
             Hashtbl.replace seen e.tag ();
             Buffer.add_string
               body
               (Printf.sprintf
                  "    %s\n"
                  (Isa.const_decl
                     isa
                     (Printf.sprintf "z%d" e.tag)
                     (render ~ctx isa tbl e)))))
      sch;
    Array.iteri (fun i (e : t) -> store i e) outs;
    Buffer.add_string body "    }\n"
  in
  (* ── stage A: DFT_n1 down each column pair, park to the plane ── *)
  for c = 0 to (n2 / 2) - 1 do
    pass
      ~label:
        (Printf.sprintf "stage A: columns j2=%d,%d -> P[k1][%d]" (2 * c) ((2 * c) + 1) c)
      ~nin:n1
      ~pre:(fun () -> ())
      ~lsrc_of:(fun j1 -> `Addr (AZinAbs (2 * ((j1 * n2) + (2 * c)))))
      ~build:(fun ins -> dft_chain ~sign ~ctx ~chain:chain_a ins)
      ~store:(fun k1 e ->
        let ad = AP (vw * ((k1 * (n2 / 2)) + c)) in
        let (_ : t) = cstore ad e in
        Buffer.add_string
          body
          (Printf.sprintf "    %s;\n" (render_store isa ad (Printf.sprintf "z%d" e.tag))))
  done;
  (* ── stage B: register turn + per-lane constant twiddle + DFT_n2 ── *)
  let p2f = Isa.intr isa "permute2f128_pd" in
  for d = 0 to (n1 / 2) - 1 do
    pass
      ~label:
        (Printf.sprintf
           "stage B: k1=%d,%d -> X[k2*%d + %d]"
           (2 * d)
           ((2 * d) + 1)
           n1
           (2 * d))
      ~nin:n2
      ~pre:(fun () ->
        if k1dag
        then ()
        else
          for c = 0 to (n2 / 2) - 1 do
            Buffer.add_string
              body
              (Printf.sprintf
                 "    %s\n    %s\n"
                 (Isa.const_decl
                    isa
                    (Printf.sprintf "_a%d" c)
                    (Isa.loadu_pd
                       isa
                       (Printf.sprintf "P[%d]" (vw * ((2 * d * (n2 / 2)) + c)))))
                 (Isa.const_decl
                    isa
                    (Printf.sprintf "_b%d" c)
                    (Isa.loadu_pd
                       isa
                       (Printf.sprintf "P[%d]" (vw * ((((2 * d) + 1) * (n2 / 2)) + c))))));
            Buffer.add_string
              body
              (Printf.sprintf
                 "    %s\n    %s\n"
                 (Isa.const_decl
                    isa
                    (Printf.sprintf "_t%d" (2 * c))
                    (Printf.sprintf "%s(_a%d, _b%d, 0x20)" p2f c c))
                 (Isa.const_decl
                    isa
                    (Printf.sprintf "_t%d" ((2 * c) + 1))
                    (Printf.sprintf "%s(_a%d, _b%d, 0x31)" p2f c c)))
          done)
      ~lsrc_of:(fun j2 ->
        if k1dag
        then (
          (* in-DAG register turn: _t{j2} = permute2f128(P-load a, P-load b);
             hash-consing makes the repeated lsrc_of calls hit the same nodes *)
          let c = j2 / 2 in
          let a = cload (AP (vw * ((2 * d * (n2 / 2)) + c)))
          and b = cload (AP (vw * ((((2 * d) + 1) * (n2 / 2)) + c))) in
          `Node (cturn a b (j2 land 1 <> 0)))
        else `Name (Printf.sprintf "_t%d" j2))
      ~build:(fun ins ->
        let tw =
          Array.mapi
            (fun j2 x ->
               if j2 = 0
               then x
               else
                 ctwv
                   (Array.init (vw / 2) (fun lane ->
                      let k1 = (2 * d) + lane in
                      let a =
                        sgn *. 2.0 *. pi *. float_of_int (k1 * j2) /. float_of_int n
                      in
                      cos a, sin a))
                   x)
            ins
        in
        dft_chain ~sign ~ctx ~chain:chain_b tw)
      ~store:(fun k2 e ->
        let ad = AZoutAbs (2 * ((k2 * n1) + (2 * d))) in
        let (_ : t) = cstore ad e in
        Buffer.add_string
          body
          (Printf.sprintf "    %s;\n" (render_store isa ad (Printf.sprintf "z%d" e.tag))))
  done;
  let buf = Buffer.create 32768 in
  Kernel_header.main_body ~what:"the whole transform, each statement once" (Buffer.contents body);
  Buffer.add_string
    buf
    (Kernel_header.make
       ~isa
       ~symbol:
         (Printf.sprintf
            "vfft_cil_%d_%s_%s_%s"
            n
            chain_tag
            (if dir = Fwd then "fwd" else "bwd")
            isa.Isa.name)
       ~title:
         (Printf.sprintf
            "the whole %d-point %s DFT in one function, as %d x %d"
            n
            (if dir = Fwd then "forward" else "backward")
            n1
            n2)
       [ Printf.sprintf
           "One call is one transform of %d complex points in natural order, from zin to zout, \
            which must be different arrays.%s"
           n
           (if dir = Fwd then "" else " The backward DFT is not normalized.")
       ; Printf.sprintf
           "Stage A takes, for each pair of adjacent columns, the DFT of %d points, and keeps the \
            results in the array P[] on the stack. A transpose in the registers regroups them, \
            each value is multiplied by its twiddle, and stage B takes the DFT of %d points and \
            stores. Every twiddle is a constant of the file: there is no table at run time, and \
            no pass that reorders."
           n1
           n2
       ]);
  Buffer.add_string buf "#include <immintrin.h>\n#include <stddef.h>\n\n";
  Buffer.add_string
    buf
    (if dir = Fwd
     then Isa.im_mask_decl isa "_M_IM" ^ "  /* x*(-i) */\n"
     else Isa.re_mask_decl isa "_M_RE" ^ "  /* x*(+i) */\n");
  Buffer.add_string buf (emit_const_decls isa tbl);
  Buffer.add_string
    buf
    (Printf.sprintf
       "\n\
        __attribute__((target(\"%s\")))\n\
        void vfft_cil_%d_%s_%s_%s(const double * __restrict__ zin,\n\
       \                              double * __restrict__ zout)\n\
        {\n\
       \    double P[%d];  /* stage-A results; L1-resident, never escapes.\n\
       \                       Flat doubles so &P[i] is the double* that the\n\
       \                       load/store intrinsics take. */\n"
       isa.Isa.target_attr
       n
       chain_tag
       (if dir = Fwd then "fwd" else "bwd")
       isa.Isa.name
       (2 * n));
  Buffer.add_buffer buf body;
  Buffer.add_string buf "}\n";
  Buffer.contents buf)
;;

(* ─── THE ROW KIND (2026-11-08) ──────────────────────────────────────────
   The batched ROW kernel of the 2D interleaved tier (the successor of
   n1ccs), in the form MKL's AVX-512 row kernels take (mg_rowbatch_plain,
   read 2026-11-08): ONE row per iteration, loaded as p = R/per contiguous
   vectors (vector v = the row's points v*per .. v*per+per-1), so a lane is
   a POINT of the row and nothing is gathered. With n = per*v + j (j = the
   lane) the DIF split R = p x per is:
     stage 1   Y_j[k1] = DFT_p over v of x[per*v + j]: lane-parallel across
               the p registers (the stride-per legs sit in different
               registers) -- the n1 math of radix p, no shuffles;
     turn      the per registers k1 = per*b .. per*b+per-1 form block b;
               ONE per x per complex transpose per block
               (Cx_math.turn_transpose, log2(per) CTurn rounds) puts j in
               the register and k1 in the lane;
     twiddle   W_R^{j*k1}: k1 varies with the lane, so each (block, j) is
               one LANE-VARYING compile-time constant vector (CTwV);
     stage 2   X[k1 + p*k2] = DFT_per over j: the n1 math of radix per
               across the block's registers. Register k2 of block b holds
               the consecutive points per*b + p*k2 .. +per-1: one contiguous
               store, natural order.
   p must be a multiple of per (R a multiple of per^2) for the blocks to be
   whole: 16, 32, 64 at 4 complex per vector; 4, 8, 12, 16, 32, 64 at 2.
   `count` is the row count; Gs / OGs are the row pitches in complex; Ls /
   OLs are taken and ignored (the frozen 11-argument ABI). In place is
   legal: every output depends on every input, so each row's loads all
   precede its stores.

   ~rows (--cil-rows N, 2026-11-08): N rows per iteration in ONE scheduled
   DAG (independent rows, so the scheduler interleaves them: the per-row
   loop overhead of a short row amortised), and a one-row loop for the
   leftover rows. The clean form only.

   ~split (--cil-split m1.p1 on the row kind, 2026-11-08): stage 1 holds p
   registers live, which at 2 complex per vector means 16 (R32) or 32 (R64)
   of the file's 16, and the compiler spills. The split runs stage 1 as the
   blocked construction: PASS 1a parks the m1 sub-DFTs of p1 registers
   (vectors {a*m1 + i}) in S[]; PASS 1b, per t, reloads the m1 values
   A_i[t], twiddles W_p^{i*t}, runs DFT_m1 -- its outputs Y[t + p1*k'] are
   the row's k1 = t + p1*k' (k' < m1), which it finishes IN THE SAME PASS:
   per block of per consecutive k' the turn, the twiddles W_R^{j*k1} (k1 per
   lane) and DFT_per. The lanes of an output register are then p1 points
   apart, so each lane leaves through its own 128-bit store (the TURN128
   idiom: store-form extracts, no shuffle port). m1 must be a multiple of
   per. One S[] round trip of p vectors per row; the live set is
   max(p1, m1) plus temporaries.

   ~whole (--cil-rowswap, 2026-11-08): WHOLE-VECTOR LOADS AND SWAPS, for the
   radixes the form above does not fit (R not a multiple of per^2): lanes =
   rows, per rows per iteration, like n1ccs, but row r's vector g (points
   per*g .. per*g+per-1) is ONE whole load and the per such loads (one per
   row) are transposed in registers (turn_transpose: log2(per) rounds of
   the 128-bit-lane exchange) into the legs per*g .. per*g+per-1 with lane
   r = row k+r; the radix-R n1 math runs lane-parallel; the outputs are
   transposed back and stored as whole row vectors. The R mod per leftover
   points of a row are one leg each, loaded and stored the n1ccs way (the
   lane gather over the per rows: the column-stride AZinLeg / AZoutLeg, so
   Ls = OLs = 1 is required there as for n1ccs). The leftover rows (count
   mod per) run the same body one row at a time: lane 0 valid, the gather
   legs as 128-bit loads and stores. Monolithic n1 math only (no odd blocked
   passes here): a first race form.

   ~turnst (--cil-turnst on the row kinds, 2026-11-08): the TURNED-STORE
   twins for the 2D tier's turn route, which stores point l of rows k.. at
   zout[2*(l*OLs + k*OGs)] with OLs = the point pitch of its scratch and
   OGs = 1, so the per rows' values of a point are adjacent (AZoutRowT).
   The whole-load form already holds that vector (lanes = rows): its twin
   stores every leg whole and skips the swap back. The row form runs per
   rows per iteration and transposes the rows' output vectors once per
   vector position before storing. The split form keeps its per-lane
   128-bit stores at the turned addresses, one row per iteration. The
   leftover rows store lane 0 per point. Symbols end in t: rowt, rowb44t,
   rowswapt. *)
let emit_row
      ~(port : int)
      ~(tangent : bool)
      ~(dir : dir)
      ~(radix : int)
      ~(rows : int)
      ~(whole : bool)
      ~(turnst : bool)
      ~(split : (int * int) option)
      ~(isa : Isa.t)
      ~(uarch : Uarch.t)
  : string
  =
  (* FP32 (2026-11-11): the plain row form alone -- one row per iteration, every load, store and
     value through the ISA layer. With count = 1 it is the whole R-point transform in one call
     (R = 16, 32, 64 at 4 complex per vector: the 4x4, 8x4, 16x4 shapes of the FP32 mono study).
     The split, whole-vector and turned variants carry FP64 literals (double S[], _mm_storeu_pd). *)
  if Isa.is_f32 isa && (whole || turnst || split <> None || rows > 1)
  then
    failwith
      (Printf.sprintf
         "codelet_cil: at FP32 the row kind has its plain form only (--cil-row; no --cil-rows, \
          --cil-split, --cil-rowswap, --cil-turnst) (target %s)"
         isa.Isa.name);
  (* FP32 (2026-11-11): the FMA-unit share of the plain adds (--cil-port) and the tangent
     butterflies (--cil-tangent), as on the other FP32 cil kinds; both default off *)
  if port < 0 || port > 100 then failwith "codelet_cil: --cil-port takes a percentage 0..100";
  if (port > 0 || tangent) && not (Isa.is_f32 isa)
  then failwith "codelet_cil: the row kind takes --cil-port / --cil-tangent at FP32 only";
  Cx_render.port_pct := port;
  Cx_render.port_reset ();
  Cx_render.colstride := whole;
  Cx_render.herm := 0;
  let ctx =
    make_ctx
      ~tw_group:false
      ~tw_log3:false
      ~tw_gen2:false
      ~colstride:whole
      ~tw_pre:false
      ~st_turn:false
      ~st_turn_gs:false
      ~tangent
      ~rotfma:(rotfma_default ~isa_name:isa.Isa.name ~radix ~factored:false)
  in
  let vw = isa.Isa.vec_width in
  let per = vw / 2 in
  if per < 2 then failwith "codelet_cil: the row kind needs at least 2 complex per vector";
  if radix < 2 then failwith "codelet_cil: the row kind needs radix >= 2";
  if (not whole) && radix mod (per * per) <> 0
  then
    failwith
      (Printf.sprintf
         "codelet_cil: the row kind needs radix = p * %d with p a multiple of %d (radix a \
          multiple of %d); radix %d is not -- --cil-rowswap is the form for it"
         per
         per
         (per * per)
         radix);
  if rows < 1 then failwith "codelet_cil: --cil-rows needs at least 1";
  if rows > 1 && split <> None
  then failwith "codelet_cil: the row kind takes --cil-rows or --cil-split, not both (not built)";
  if whole && (rows > 1 || split <> None)
  then failwith "codelet_cil: --cil-rowswap takes neither --cil-rows nor --cil-split";
  if turnst && rows > 1
  then failwith "codelet_cil: the turned row twin sets its own rows per iteration; no --cil-rows";
  let p = radix / per in
  let nb = p / per in
  let m1, p1 =
    match split with
    | None -> 1, p
    | Some (m1, p1) ->
      if m1 < 2 || p1 < 2 || m1 * p1 <> p
      then
        failwith
          (Printf.sprintf
             "codelet_cil: --cil-split %d.%d does not factor the row kind's stage 1 (p = %d = \
              radix / %d)"
             m1
             p1
             p
             per);
      if m1 mod per <> 0
      then
        failwith
          (Printf.sprintf
             "codelet_cil: the row kind's stage-1 split needs m1 a multiple of %d (pass 1b's \
              blocks): %d.%d"
             per
             m1
             p1);
      m1, p1
  in
  let sign = if dir = Fwd then `Fwd else `Bwd in
  let sgn = if dir = Fwd then -1.0 else 1.0 in
  let pi = 4.0 *. atan 1.0 in
  let tbl : consts = Hashtbl.create 64 in
  (* W_R^{j*k1} with k1 per lane *)
  let twv ~(k1_of : int -> int) (j : int) : (float * float) array =
    Array.init per (fun i ->
      let e = j * k1_of i mod radix in
      let a = sgn *. 2.0 *. pi *. float_of_int e /. float_of_int radix in
      cos a, sin a)
  in
  (* the second stage of one block: the turn, the twiddles, DFT_per;
     legs.(i) holds Y[k1_of i] in lane j; the result's register k2 holds
     X[k1_of i + p*k2] in lane i *)
  let stage2 ~(k1_of : int -> int) (legs : t array) : t array =
    let cols =
      if Isa.is_f32 isa && vw = 8
      then Cx_math.transpose4_unpack legs (* 8 shuffles; two CTurn rounds are 16 at 256-bit FP32 *)
      else fst (Cx_math.turn_transpose ~per legs)
    in
    let tw = Array.mapi (fun j x -> if j = 0 then x else ctwv (twv ~k1_of j) x) cols in
    dft_small ~sign ~ctx per tw
  in
  (* one scheduled pass into `buf`: the inputs are declared first -- a CLoad
     through render_load, a CIn through the caller's C expression (the
     in-place guarantee: every load precedes every store) -- then the
     scheduled defs, then the store edge *)
  let pass
        ~(buf : Buffer.t)
        ~(label : string)
        ~(ins : (t * string option) array)
        ~(outs : t array)
        ~(store : Buffer.t -> int -> t -> unit)
    : unit
    =
    let assigns = Array.to_list (Array.mapi (fun u e -> Expr.Output (u, true), e) outs) in
    let assigns = Cx_pipeline.prepare_codelet ~who:label ~uarch assigns in
    let sch = cx_schedule uarch assigns in
    let rot_dead = rotfma_dead ~ctx ~roots:(List.map snd assigns) (List.map snd sch) in
    let seen : (int, unit) Hashtbl.t = Hashtbl.create 256 in
    Buffer.add_string buf (Printf.sprintf "        { /* %s */\n" label);
    Array.iter
      (fun ((e : t), (hand : string option)) ->
         if not (Hashtbl.mem seen e.tag)
         then (
           match e.node, hand with
           | CLoad a, None ->
             Hashtbl.replace seen e.tag ();
             Buffer.add_string
               buf
               (Printf.sprintf
                  "        %s\n"
                  (Isa.const_decl isa (Printf.sprintf "z%d" e.tag) (render_load isa a)))
           | CIn _, Some s ->
             Hashtbl.replace seen e.tag ();
             Buffer.add_string
               buf
               (Printf.sprintf "        %s\n" (Isa.const_decl isa (Printf.sprintf "z%d" e.tag) s))
           | _ -> failwith "codelet_cil: emit_row: an input is neither a load nor a named value"))
      ins;
    List.iter
      (fun ((_ : Expr.elem_ref option), (e : t)) ->
         match e.node with
         | CIn _ | CLoad _ -> ()
         | _ ->
           if not (Hashtbl.mem seen e.tag || Hashtbl.mem rot_dead e.tag)
           then (
             Hashtbl.replace seen e.tag ();
             Buffer.add_string
               buf
               (Printf.sprintf
                  "        %s\n"
                  (Isa.const_decl isa (Printf.sprintf "z%d" e.tag) (render ~ctx isa tbl e)))))
      sch;
    Array.iteri (fun u e -> store buf u e) outs;
    Buffer.add_string buf "        }\n"
  in
  let vstore (buf : Buffer.t) (ad : caddr) (e : t) : unit =
    let (_ : t) = cstore ad e in
    Buffer.add_string
      buf
      (Printf.sprintf "        %s;\n" (render_store isa ad (Printf.sprintf "z%d" e.tag)))
  in
  let store128 (buf : Buffer.t) (ad : caddr) (e : t) : unit =
    let part = cpart e 0 in
    let (_ : t) = cstore ad part in
    Buffer.add_string
      buf
      (Printf.sprintf "        _mm_storeu_pd(&%s, %s);\n" (addr_str ad) (render ~ctx isa tbl part))
  in
  (* the turned store of a lanes = rows vector for point l: whole when the
     iteration holds per rows, lane 0 alone for a leftover row *)
  let tstore (buf : Buffer.t) (nr : int) (l : int) (e : t) : unit =
    if nr = per then vstore buf (AZoutRowT (0, l)) e else store128 buf (AZoutRowT (0, l)) e
  in
  (* ── the clean form: nr rows in one DAG ── *)
  let clean_body (buf : Buffer.t) (nr : int) : unit =
    reset ();
    let ins =
      Array.init (nr * p) (fun idx ->
        let r = idx / p
        and v = idx mod p in
        cload (AZinRow (r, v * per)))
    in
    let outs = Array.make (nr * p) ins.(0) in
    for r = 0 to nr - 1 do
      let y = dft_small ~sign ~ctx p (Array.sub ins (r * p) p) in
      for b = 0 to nb - 1 do
        let z = stage2 ~k1_of:(fun i -> (per * b) + i) (Array.sub y (per * b) per) in
        Array.iteri (fun k2 e -> outs.((r * p) + (k2 * nb) + b) <- e) z
      done
    done;
    if not turnst
    then
      pass
        ~buf
        ~label:(if nr = 1 then "one row" else Printf.sprintf "%d rows" nr)
        ~ins:(Array.map (fun x -> x, None) ins)
        ~outs
        ~store:(fun buf u e ->
          let r = u / p
          and v = u mod p in
          vstore buf (AZoutRow (r, v * per)) e)
    else (
      (* the turned twin: per vector position v, the nr rows' output vectors
         transposed into the per points' lanes = rows vectors *)
      let sinks = ref [] in
      for v = 0 to p - 1 do
        let cols, _ = Cx_math.turn_transpose ~per (Array.init nr (fun r -> outs.((r * p) + v))) in
        Array.iteri (fun c col -> sinks := (col, (per * v) + c) :: !sinks) cols
      done;
      let sinks = Array.of_list (List.rev !sinks) in
      pass
        ~buf
        ~label:
          (if nr = 1
           then "one leftover row, turned stores: lane 0"
           else Printf.sprintf "%d rows, turned stores: one %dx%d turn per vector position" nr per per)
        ~ins:(Array.map (fun x -> x, None) ins)
        ~outs:(Array.map fst sinks)
        ~store:(fun buf u e -> tstore buf nr (snd sinks.(u)) e))
  in
  (* ── the split form: stage 1 through S[]; one row per iteration ── *)
  let split_body (buf : Buffer.t) : unit =
    for i = 0 to m1 - 1 do
      reset ();
      let ins = Array.init p1 (fun a -> cload (AZinRow (0, ((a * m1) + i) * per))) in
      let outs = dft_small ~sign ~ctx p1 ins in
      pass
        ~buf
        ~label:
          (Printf.sprintf
             "PASS 1a.%d: vectors {a*%d+%d} -> S[%d..%d]"
             i
             m1
             i
             (i * p1)
             ((i * p1) + p1 - 1))
        ~ins:(Array.map (fun x -> x, None) ins)
        ~outs
        ~store:(fun buf t e -> vstore buf (AS (vw * ((i * p1) + t))) e)
    done;
    for t = 0 to p1 - 1 do
      reset ();
      let ins = Array.init m1 (fun i -> cload (AS (vw * ((i * p1) + t)))) in
      (* Y[t + p1*k'] = DFT_m1 over i of A_i[t] * W_p^{i*t} *)
      let tw =
        Array.mapi
          (fun i x ->
             let e = i * t mod p in
             if e = 0
             then x
             else if 4 * e = p
             then if sign = `Fwd then crot x else crotp x
             else (
               let a = sgn *. 2.0 *. pi *. float_of_int e /. float_of_int p in
               ctw (cos a) (sin a) x))
          ins
      in
      let y = dft_small ~sign ~ctx m1 tw in
      let nq = m1 / per in
      let outs = Array.make (nq * per) y.(0) in
      let k1_of ~q i = t + (p1 * ((per * q) + i)) in
      for q = 0 to nq - 1 do
        let z = stage2 ~k1_of:(k1_of ~q) (Array.sub y (per * q) per) in
        Array.iteri (fun k2 e -> outs.((q * per) + k2) <- e) z
      done;
      pass
        ~buf
        ~label:
          (Printf.sprintf
             "PASS 1b.%d + stage 2: S[i*%d+%d] -> X[%d + %d*k' + %d*k2], lanes %d apart%s"
             t
             p1
             t
             t
             p1
             p
             p1
             (if turnst then ", turned stores" else ""))
        ~ins:(Array.map (fun x -> x, None) ins)
        ~outs
        ~store:(fun buf u e ->
          let q = u / per
          and k2 = u mod per in
          for i = 0 to per - 1 do
            let part = cpart e i in
            let c = k1_of ~q i + (p * k2) in
            let ad = if turnst then AZoutRowT (0, c) else AZoutRow (0, c) in
            let (_ : t) = cstore ad part in
            Buffer.add_string
              buf
              (Printf.sprintf
                 "        _mm_storeu_pd(&%s, %s);\n"
                 (addr_str ad)
                 (render ~ctx isa tbl part))
          done)
    done
  in
  (* ── whole-vector loads and swaps: nr rows (per, or 1 for the leftover) ── *)
  let whole_body (buf : Buffer.t) (nr : int) : unit =
    reset ();
    let ng = radix / per in
    let cast128 = Isa.intr isa (if vw = 8 then "castpd128_pd512" else "castpd128_pd256") in
    let ins = ref [] in
    let legs = Array.make radix (cin 0) in
    for g = 0 to ng - 1 do
      let srcs = Array.init nr (fun r -> cload (AZinRow (r, per * g))) in
      Array.iter (fun x -> ins := (x, None) :: !ins) srcs;
      let cols, _ = Cx_math.turn_transpose ~per srcs in
      Array.iteri (fun c col -> legs.((per * g) + c) <- col) cols
    done;
    for l = per * ng to radix - 1 do
      if nr = per
      then (
        (* the leftover point of every row: the lane gather over rows k .. k+per-1 *)
        let x = cload (AZinLeg l) in
        ins := (x, None) :: !ins;
        legs.(l) <- x)
      else (
        (* one row: its leftover point as a 128-bit load in lane 0 *)
        let x = cin l in
        ins :=
          (x, Some (Printf.sprintf "%s(_mm_loadu_pd(&%s))" cast128 (addr_str (AZinRow (0, l)))))
          :: !ins;
        legs.(l) <- x)
    done;
    let outs = dft_small ~sign ~ctx radix legs in
    let sinks = ref [] in
    if turnst
    then
      (* the turned twin: every leg is already the point's lanes = rows vector *)
      for l = 0 to radix - 1 do
        sinks := (outs.(l), fun buf e -> tstore buf nr l e) :: !sinks
      done
    else (
      for g = 0 to ng - 1 do
        let cols, _ = Cx_math.turn_transpose ~per (Array.sub outs (per * g) per) in
        for r = 0 to nr - 1 do
          sinks := (cols.(r), fun buf e -> vstore buf (AZoutRow (r, per * g)) e) :: !sinks
        done
      done;
      for l = per * ng to radix - 1 do
        if nr = per
        then sinks := (outs.(l), fun buf e -> vstore buf (AZoutLeg l) e) :: !sinks
        else sinks := (outs.(l), fun buf e -> store128 buf (AZoutRow (0, l)) e) :: !sinks
      done);
    let sinks = Array.of_list (List.rev !sinks) in
    pass
      ~buf
      ~label:
        (if nr = 1
         then "one leftover row: lane 0"
         else
           Printf.sprintf
             "%d rows: whole-vector loads, %dx%d turns%s"
             nr
             per
             per
             (if turnst then ", turned stores" else ""))
      ~ins:(Array.of_list (List.rev !ins))
      ~outs:(Array.map fst sinks)
      ~store:(fun buf u e -> (snd sinks.(u)) buf e)
  in
  let body = Buffer.create 16384 in
  let body_t = Buffer.create 4096 in
  let step =
    if whole
    then (
      whole_body body per;
      whole_body body_t 1;
      per)
    else if split <> None
    then (
      split_body body;
      1)
    else if turnst
    then (
      clean_body body per;
      clean_body body_t 1;
      per)
    else (
      clean_body body rows;
      if rows > 1 then clean_body body_t 1;
      rows)
  in
  let tag =
    (if whole then "swap" else "")
    ^ (if rows > 1 then string_of_int rows else "")
    ^ (match split with
       | Some (a, b) -> Printf.sprintf "b%d%d" a b
       | None -> "")
    ^ if turnst then "t" else ""
  in
  let buf = Buffer.create 32768 in
  let symbol =
    Printf.sprintf
      "radix%d_z_row%s_%s_%s"
      radix
      tag
      (if dir = Fwd then "fwd" else "bwd")
      isa.Isa.name
  in
  let dft = if dir = Fwd then "forward DFT" else "backward DFT" in
  let out_where =
    if turnst
    then
      "Its output is stored turned: point l of row k goes to zout[2*(l*OLs + k*OGs)], where OLs is \
       the distance between the points in the buffer of the turn and OGs = 1, so that the values \
       of one point from adjacent rows are adjacent."
    else "Its output goes to the row that starts at zout + 2*k*OGs."
  in
  Kernel_header.main_body
    ~what:
      (if step > 1
       then Printf.sprintf "one iteration of the main loop: %d rows" step
       else "one iteration of the loop: one row")
    (Buffer.contents body);
  Buffer.add_string
    buf
    (Kernel_header.make
       ~isa
       ~symbol
       ~title:
         (Printf.sprintf
            "%s %d-point %s of each row of a batch%s"
            (Kernel_header.an radix)
            radix
            dft
            (if turnst then ", stored turned" else ""))
       ([ Printf.sprintf
            "Each of `count` rows is one whole transform of %d adjacent points: row k starts at \
             zin + 2*k*Gs. %s Natural order in and out. No twiddle table: tw_re and tw_im are not \
             used, and neither %s. zout may be zin.%s"
            radix
            out_where
            (if turnst then "is Ls" else "are Ls and OLs")
            (if dir = Fwd then "" else " The backward DFT is not normalized.")
        ]
        @
        if whole
        then
          [ Printf.sprintf
              "A lane is a row: the main loop takes %d rows for each iteration. The vectors of a \
               row are loaded whole, and the %d loads of one position are transposed in the \
               registers into %d legs, with one exchange of 128-bit halves for each vector. The \
               transform of %d points then runs across the registers, all lanes alike. %s"
              per
              per
              per
              radix
              (if turnst
               then
                 "Each output is then already the vector of one point from the rows of the \
                  iteration, and is stored whole."
               else "The outputs are transposed back, and stored as whole vectors of a row.")
          ]
          @ (if radix mod per > 0
             then
               [ (if radix mod per = 1
                  then
                    "The last point of a row, which fills no whole vector, is loaded and stored \
                     in halves, one row to a lane."
                  else
                    Printf.sprintf
                      "The last %d points of a row, which fill no whole vector, are loaded and \
                       stored in halves, one row to a lane."
                      (radix mod per))
               ]
             else [])
          @ [ "The rows that the main loop leaves run one at a time." ]
        else
          [ Printf.sprintf
              "A lane is a point of the row: the row is %d adjacent vectors, and nothing is \
               gathered. Stage 1 is the transform of %d points across those vectors, all lanes \
               alike%s. Then one transpose of %d x %d complex values for each block of %d \
               registers puts the outputs of stage 1 in the lanes. The twiddles between the \
               stages vary with the lane, and are constants of the file. Stage 2 is the transform \
               of %d points across each block."
              p
              p
              (match split with
               | Some (a, b) ->
                 Printf.sprintf
                   ", taken as %d transforms of %d points whose results wait in the array S[] on \
                    the stack"
                   a
                   b
               | None -> "")
              per
              per
              per
              per
          ; (if step > 1
             then
               Printf.sprintf
                 "The main loop takes %d rows for each iteration; the rows that it leaves run one \
                  at a time."
                 step
             else "The loop takes one row for each iteration, so any count is legal.")
          ]));
  Buffer.add_string buf "#include <immintrin.h>\n#include <stddef.h>\n\n";
  Buffer.add_string
    buf
    (if dir = Fwd
     then Isa.im_mask_decl isa "_M_IM" ^ "  /* negate im lanes: x*(-i) */\n"
     else Isa.re_mask_decl isa "_M_RE" ^ "  /* negate re lanes: x*(+i) */\n");
  Buffer.add_string buf (emit_const_decls isa tbl);
  Buffer.add_string buf "\n";
  Buffer.add_string
    buf
    (Abi.z11_signature
       ~alias_tolerant:true
       ~elem:(Isa.elem isa)
       ~symbol:
         (Printf.sprintf
            "radix%d_z_row%s_%s_%s"
            radix
            tag
            (if dir = Fwd then "fwd" else "bwd")
            isa.Isa.name)
       ~target_attr:(Isa.cx_target_attr isa)
       ());
  Buffer.add_string
    buf
    "    (void)zin_unused; (void)zout_unused; (void)tw_re; (void)tw_im; (void)Ls; (void)OLs;\n";
  if split <> None
  then
    Buffer.add_string
      buf
      (Printf.sprintf
         "    double S[%d];  /* stage 1's parked sub-DFTs: function-scope, L1-hot across rows */\n"
         (vw * p));
  Buffer.add_string buf "    size_t k = 0;\n";
  Buffer.add_string
    buf
    (if step > 1
     then Printf.sprintf "    for (; k + %d <= count; k += %d) {\n" step step
     else "    for (; k < count; ++k) {\n");
  Buffer.add_buffer buf body;
  Buffer.add_string buf "    }\n";
  if step > 1
  then (
    Buffer.add_string buf "    for (; k < count; ++k) {  /* the leftover rows, one at a time */\n";
    Buffer.add_buffer buf body_t;
    Buffer.add_string buf "    }\n");
  Buffer.add_string buf "}\n";
  Buffer.contents buf
;;
