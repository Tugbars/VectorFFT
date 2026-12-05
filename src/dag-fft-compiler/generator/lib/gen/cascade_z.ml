(* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın *)
(* cascade_z.ml — the BLOCK-SPLIT stage-kernel emitter (the Cascade_z feature
 * module, §9 #35; the file keeps its historical name, and the emitted files
 * keep the "codelet_zsplit.ml" provenance stem they have always carried).
 *
 * Emits the stage kernels of the interleaved K=1 engines whose INTERIOR is
 * split (64-B [re x4][im x4] blocks) and whose EDGES are the caller's packed
 * interleaved z:
 *
 *   ZTURN-T, natural class (docs/design/CONTRACT.md, ztt_odd_design.md):
 *     t0tp/t0tpb  ingest  — twiddle-free radix R0 on natural z legs, the turn
 *                           lattice, RUN-CONTIGUOUS stores through rb[] (E_runs)
 *     tmg/tmgb    mid     — in-place group-looped combine, column-varying
 *                           pre-twiddle stream (odd radices 3/5/7/9/15 too)
 *     tlf/tlfb    last    — the combine + REINT packed stores = natural out
 *     tlfi/tlfib  last    — tlf with its output streams prefetched (in place)
 *   ZTURN-T, plain = scrambled class (docs/design/ztt_scrambled_design.md):
 *     t0d         ingest  — DFT then POST-twiddle, block-split leg-major stores
 *     tmgd        mid     — tmg with the twiddle AFTER the butterfly
 *     tld/tldb    last    — TR4 block loads, twiddle-free DFT, unpack-only
 *                           interleaved stores IN PLACE (tldb = its mirror)
 *   il2p's odd mids (the flat DIT front door):
 *     msz/mszb/mszt       — the split-body mid between interleaved edges,
 *                           unordered lanes, odd-count narrow arms
 *
 * Every kernel is derived through the production DAG pipeline:
 *
 *   Dft.dft_expand / dft_expand_twiddled (math layer, elem-ref space)
 *     -> Pipeline.prepare_codelet (hash-cons + algsimp/FMA cascade)
 *     -> Schedule.su_schedule (SR list scheduler over the DAG)
 *     -> Emit_render.render_node_def (Isa-parameterized rendering)
 *
 * with this family's EDGES (the block-split / z / block / column-run
 * load-store shapes below) and TWIDDLE RENDERING (Emit_state.current_tw_zsplit:
 * [c x VW][s x VW] records in tw_re; the z ABI's tw_im slot carries rb[] for
 * t0tp and is dead elsewhere). The one body the DAG cannot express — the
 * ingest's turn lattice, whose values are interleaved 2-complex vectors — is a
 * closed-form template (emit_t0tp4_body / emit_t0tp8_body).
 *
 * ABI: the frozen 11-arg z ABI (Abi.z11_signature). The group-looped kinds
 * export a static always_inline BODY plus the thin wrapper that walks the Gs
 * groups; the fused ZTURN-T drivers (ztt_drivers.ml) re-emit the same bodies
 * with ~body_only:true, so a fused cell and the staged executor run identical
 * arithmetic (ztt_gate holds staged == fused bitwise).
 *
 * TIER GATE: radix 4/8 only, monolithic BY DESIGN (16 planes fit the ymm
 * file), except the MIDS, which carry no lane lattice and emit the odd
 * radices 3/5/7/9/15, and the FP64 natural terminators tlf/tlfi, which emit
 * radix 2 as well (the last stage of the 8-lane 2^4 * odd chains 8 . odd
 * mids . 2). Dft.should_spill is NOT consulted (its n>=5 clause would put
 * R=8 on the spill recipe).
 *
 * Bwd kinds run with ~table_conj because the runtime tables are ALREADY
 * conjugated by the create — the double-conj trap, zil_pipeline_port.md §6.1.
 * ------------------------------------------------------------------
 * MODULE CARD (codelet_zsplit.ml — grep "MODULE CARD" for the full set)
 * ROLE: DAG-pipeline emitter for the block-split stage kernels.
 * PIPELINE: Dft -> Pipeline.prepare_codelet -> Schedule.su_schedule ->
 * this family's edges + Emit_render.render_node_def.
 * PUBLIC SURFACE: emit_codelet (gen_main --zp-* flags; ztt_drivers.ml).
 * DEPS: Dft, Algsimp, Pipeline, Schedule, Emit_c (render + provenance +
 * compute_inline_set + current_tw_zsplit via the Emit_state chain), Isa,
 * Uarch.
 * GOTCHA: sets Emit_state.current_tw_zsplit for the duration of emission
 * (Fun.protect-reset); no other family may leave it non-None.
 * ------------------------------------------------------------------ *)

(* ─── kind table ──────────────────────────────────────────────────── *)

(* Edge shapes for the column loop's memory boundary:
     E_planes — block-split planes: re at 2*(l*S+k), im +VW. Plain vector
                loads/stores, shuffle-free (the interior contract).
     E_z      — natural interleaved z at the same leg addressing: two z
                vectors per leg, DEINT on load / REINT on store (the API
                boundary; shuffles paid once per transform).
     E_blocks — col-block edge: per column, R consecutive complexes as R/VW
                [re×VW][im×VW] blocks at 2·R·(k+c); TR4 register transposes
                swap column-lane ↔ leg-index (load: blocks → leg-major lanes;
                store: the inverse). tld's load side, tldb's store side.
   Each stride-using edge carries the C stride NAME ("Ls" | "OLs") —
   the ingest/mids run on Ls, the terminator's packed output on OLs. *)
type zs_edge =
  | E_splanes of string
    (* zturn-ts (2026-11-04), TRUE split planes: leg l's column k at
       in_re / in_im[l*STRIDE + k], 4 consecutive columns per vector. Plain
       vector loads/stores, no shuffle: the SPLIT library's K=1 engine. *)
  | E_sruns
    (* zturn-ts ingest store on true planes: column c's R0 digits land
       contiguous at out_re / out_im[R0*rb[c] ..]; per quartet of digits a
       TR4 PER PLANE turns 4 digit vectors (over columns k..k+3) into 4
       column vectors — the split twin of the turn lattice. *)
  | E_vplanes of string
    (* zturn-ts LANE-BATCHED data[n*VW + lane] (K = VW transforms): column k
       of leg l is ONE vector per plane at buf[VW*(l*STRIDE + k)]; lane =
       transform, so no turn anywhere and the twiddles are broadcast. *)
  | E_vplanes_ep of string
    (* zturn-ts LANE-MAJOR CALLER planes at a RUNTIME element pitch (the K=8+
       form, 2026-11-04): column k of leg l is ONE vector (the group's VW
       lanes) at buf[ep*(l*STRIDE + k)], ep = K doubles per element, the
       group's lane offset folded into the base pointer by the driver. The
       ingest's load edge and the terminator's store edge; the interior keeps
       E_vplanes (pitch VW). The kernel takes `size_t ep`. *)
  | E_vruns
    (* zturn-ts ingest store, lane-batched: the column's R0 digits are R0
       consecutive vectors per plane at rb[k]*R0. *)
  | E_bruns
    (* zturn-ts ingest store into the BLOCK plane (the 64-B [re x4][im x4]
       interior ZTURN-T uses): column c's R0 digits land at plane complex
       rb[c]*R0 as R0/4 consecutive blocks — a column's re and im lines are
       ADJACENT (one 128-B pair at R0 = 8), which is what the L2 spatial
       prefetcher pairs; two planes 32 KB apart (E_sruns) doubled the RFO
       streams and cost 1.28x on the ingest (measured 2026-11-04). The turn is
       a TR4 per plane per quartet, as E_sruns. *)
  | E_planes of string
  | E_z of string
  | E_blocks
  | E_runs
    (* ZTURN-T run-contiguous ingest store (t0tp, CONTRACT.md 5 / 7.1):
       column c's R0 outputs land at PLANE complex rb[c]*R0 .. +R0-1 =
       R0/4 consecutive 64-B blocks from doubles zout + 2*R0*rb[c]; rb[]
       (one size_t per column) rides in the tw_im slot. The whole edge is
       the turn lattice's store side, template-emitted. *)
  | E_zcol
    (* ZTURN-T PLAIN (scrambled) column run, INTERLEAVED, IN PLACE
       (docs/design/ztt_scrambled_design.md): column c's R consecutive
       complexes at doubles 2*R*(k+c) -- the same span E_blocks addresses,
       in the caller's z format. Leg p's four column outputs leave as TWO
       registers by unpacklo/hi ALONE: [col k, col k+2] at 2*R*k + 8p and
       [col k+1, col k+3] at +4 -- no permute; the lane order inside the
       4-column span is part of the plan's permutation (tabulated at
       create, never read at run time). Store side = tld (the plain last),
       load side = tldb (its mirror): two loads + unpacklo/hi per leg give
       the ORDERED lanes k..k+3 back. Because the 4 columns' span is exactly
       what the E_blocks edge on the other side reads/writes, both kinds are
       in place. *)

(* zturn-ts (2026-11-04): the SAME stage algebra on other memory planes.
   P_block = ZTURN-T's 64-B [re x4][im x4] interior with packed z edges (the
   IL family, unchanged); P_split = TRUE split planes re[] / im[] (the SPLIT
   library's K=1 engine: the lanes are 4 consecutive columns of one
   transform); P_vec = lane-batched data[n*VW + lane] (K = VW transforms, a
   column is ONE vector per plane, lane = transform). *)
type zs_plane =
  | P_block
  | P_split
  | P_vec

type zs_kind =
  { base : string
    (* C-name stem: "t0tp" | "tmg" | "tlf" | "tlfi" | "t0d" | "tmgd" | "tld"
       | "msz" | "mszt" *)
  ; plane : zs_plane
  ; fam : string (* symbol / body prefix: "z" (P_block), "zts" (P_split), "ztv" (P_vec) *)
  ; bwd : bool
  ; twiddled : bool (* false: n1 math + (void)tw_re (t0tp, tld) *)
  ; tw_off : string
    (* C base-offset expression for the twiddle record stream: "" for
       table-start records (msz: per-group splat-pair sets), "%TWF*(size_t)k"
       for the column-varying stream (the ZTURN-T kinds). *)
  ; in_edge : zs_edge
  ; out_edge : zs_edge
  ; tw_group_reset : bool
    (* ZTURN-T mids/last (tmg/tlf): the twiddle w_{RL}^{r*b} depends on the
       column b inside the run and NOT on the group, so ONE stream serves
       every group -- the record offset advances with k inside the body
       (tw_off = %TWF*k) and the group-loop wrapper does NOT bump twg
       (CONTRACT.md 3). *)
  ; dif : bool
    (* twiddle PLACEMENT direction for dft_expand_twiddled. false = DIT
       (pre-twiddle at Fwd). true = DIF (POST-twiddle at Fwd: t0d/tmgd, the
       plain class). Placement travels with (direction, sign) in
       dft.ml:271-277, so the backward twins that must keep the DIT order
       (PRE-twiddle conj then IDFT: tmgb/tlfb/tlfib/mszb) also set it — at
       Bwd, (DIF, Bwd) lands on PRE. *)
  ; lanes_u : bool
    (* UNORDERED PLANE LANES (2026-09-05, split-body form detail): the z
       edges leave the lanes as unpacklo/hi produce them ([0,2,1,3]) and
       skip the two 0xD8 permutes per leg per 4 columns (zu_noperm); the
       per-block record-sets are broadcast, so lane order is moot. msz is
       unordered by construction. *)
  ; narrow_arms : bool
    (* il_odd_count_tail.md §3 for the SPLIT family (2026-09-05): after the
       VW-column wide loop, the SAME scheduled DAG is re-rendered as two
       trailing arms — 2 columns at Isa.sse2 (VEX-128: unpacklo/hi of two
       1-complex loads IS the whole deinterleave) and 1 column at
       Isa.scalar (re/im loaded directly) — so count becomes ANY >= 1.
       Twiddle records stay the wide table's (Cfg.tw_vw). E_z kinds only;
       msz only — the ZTURN-T kinds keep the count % 4 == 0 form. *)
  ; prefetch_out : int
    (* IN-PLACE terminator (tlfi, 2026-09-09, zturn_t_ship_plan.md 9): the
       distance, in COLUMN QUADS, at which every output stream's line is
       prefetched (T0) at the top of each column-quad iteration — R
       prefetches of zout[2*(r*OLs + k + VW*prefetch_out)]. 0 = none. Why:
       in place the terminator's stores land in the caller's buffer, whose
       lines left L1 while the plane was the working set, and each store
       waits on its line fill (+17..25% measured); out of place the same
       stores hit lines the terminator's own loads just filled, so the
       dest driver needs nothing. Arithmetic is untouched: the in-place
       result stays bitwise the out-of-place one. Measured band 4..8 quads;
       32 overshoots the L1 set. *)
  }

let kind_of_string (s : string) : zs_kind =
  let dflt =
    { base = ""
    ; plane = P_block
    ; fam = "z"
    ; bwd = false
    ; twiddled = true
    ; tw_off = ""
    ; tw_group_reset = false
    ; in_edge = E_planes "Ls"
    ; out_edge = E_planes "Ls"
    ; dif = false
    ; lanes_u = false
    ; narrow_arms = false
    ; prefetch_out = 0
    }
  in
  match s with
  | "msz" ->
    (* the split-body mid on our contract (2026-09-05, owner: "kernel-level
       boundary IL, split body is fine"): the group-looped split mid with
       INTERLEAVED z on BOTH edges — deinterleave on load, the shuffle-free
       split body, reinterleave on store — no split planes in memory, no
       extra pass. The lane order inside is left as unpacklo/hi produce it
       ([0,2,1,3]): the two 0xD8 permutes of the ordered z edges are skipped
       (zu_noperm), which is what takes the boundary from 2.0 to 1.0
       shuffles per point; the per-block record-sets are broadcast, so lane
       order is moot. *)
    { dflt with
      base = "msz"
    ; in_edge = E_z "Ls"
    ; out_edge = E_z "Ls"
    ; lanes_u = true
    ; narrow_arms = true
    }
  | "mszb" ->
    (* the flat DIT's backward msz (2026-09-05): the CONJUGATE pipeline keeps
       the stage order, so this is PRE-twiddle (conj table, driver-side) +
       IDFT — dft.ml places (DIF, Bwd) PRE, hence dif = true here. Same
       edges, lanes and arms. *)
    { dflt with
      base = "msz"
    ; bwd = true
    ; dif = true
    ; in_edge = E_z "Ls"
    ; out_edge = E_z "Ls"
    ; lanes_u = true
    ; narrow_arms = true
    }
  | "mszt" ->
    (* msz's TRANSPOSED backward (2026-09-05): IDFT block then the
       conjugated twiddle POST (dft.ml places (DIT, Bwd) POST) — the flat
       DIT's scrambled class consumes the comb by running the stages in
       reverse, each transposed. Own stem so it links beside mszb. *)
    { dflt with
      base = "mszt"
    ; bwd = true
    ; in_edge = E_z "Ls"
    ; out_edge = E_z "Ls"
    ; lanes_u = true
    ; narrow_arms = true
    }
  | "t0tp" | "t0tpb" ->
    (* ZTURN-T INGEST (CONTRACT.md 5, 7.1): natural packed z legs at
       stride Ls = N/R0, twiddle-free radix R0 (the ingest's own radix IS
       R0 -- no _r0 tag), the turn lattice, stores run-contiguous through
       rb[] (E_runs). The packed-through form the sub-2048 campaign raced
       in ("t0tp": 1.42-1.78x over the split-butterfly t0t). bwd = the same
       leaf with conjugate roots (the +i mask): the inverse pipeline keeps
       the DIT order, natural in and out, tables conjugated by the create. *)
    { dflt with
      base = "t0tp"
    ; bwd = s = "t0tpb"
    ; twiddled = false
    ; in_edge = E_z "Ls"
    ; out_edge = E_runs
    }
  | "tmg" | "tmgb" ->
    (* ZTURN-T MID (CONTRACT.md 3, 7.2): the group-looped in-place block
       combine with the COLUMN-VARYING pre-twiddle: records advance with k
       inside the body ((R-1) records of [c x4][s x4] per column quad) and
       the cursor RESETS per group. *)
    { dflt with
      base = "tmg"
    ; bwd = s = "tmgb"
      (* the inverse keeps the DIT ORDER: PRE-twiddle (conj, table_conj) then
         the IDFT butterfly. Placement travels with (direction, sign) in
         dft.ml, so (DIT, Bwd) would be IDFT-then-POST (the transposed
         pipeline); dif = true at Bwd lands on PRE -- mszb's rule. *)
    ; dif = s = "tmgb"
    ; tw_off = "%TWF*(size_t)k"
    ; tw_group_reset = true
    }
  | "tlf" | "tlfb" ->
    (* ZTURN-T LAST (CONTRACT.md 6, 7.3): tmg's combine with the REINT
       packed store at leg*OLs + k -- natural interleaved output, no
       reordering pass anywhere. Group-looped over distinct in/out
       pointers (Gs = 1 at the terminal stage of a K-stage chain). Alias-
       tolerant: with Ls == OLs an in-place call rewrites exactly the
       blocks it read (zt_last.c, "ALIASING"), which is what lets the
       fused driver run the whole pipeline in the destination. *)
    { dflt with
      base = "tlf"
    ; bwd = s = "tlfb"
    ; dif = s = "tlfb"   (* PRE-twiddle at Bwd, as tmgb *)
    ; tw_off = "%TWF*(size_t)k"
    ; tw_group_reset = true
    ; out_edge = E_z "OLs"
    }
  | "tlfi" | "tlfib" ->
    (* ZTURN-T IN-PLACE LAST (2026-09-09, zturn_t_ship_plan.md 9): tlf with
       its OUTPUT STREAMS PREFETCHED four column quads ahead — the one thing
       that separates the placements' terminators (see prefetch_out). Bound
       by the `plane` drivers; the `dest` drivers keep tlf. Same arithmetic,
       same edges, same stream: in place bitwise the out-of-place result. *)
    { dflt with
      base = "tlfi"
    ; bwd = s = "tlfib"
    ; dif = s = "tlfib"   (* PRE-twiddle at Bwd, as tmgb *)
    ; tw_off = "%TWF*(size_t)k"
    ; tw_group_reset = true
    ; out_edge = E_z "OLs"
    ; prefetch_out = 4
    }
  (* ── ZTURN-T PLAIN = the scrambled class (docs/design/ztt_scrambled_design.md):
        Sande-Tukey in place on the chain. Stage 0 t0d (interleaved legs at
        stride Ls = N/R0, DFT, POST-twiddle, block-split LEG-MAJOR stores at
        2*(p*Ls + k): R0 sequential streams, no rb[]); mids tmgd (tmg with the
        twiddle AFTER the butterfly); last tld (adjacent legs, twiddle-free,
        interleaved stores IN PLACE). The backward is the stage-by-stage
        inverse: tldb (tld's mirror) then the SHIPPED tmgb (PRE conj + IDFT)
        and tlfb (PRE conj + IDFT, natural interleaved out). No table, no
        plane, no buffer-mode axis. ── *)
  | "t0d" ->
    { dflt with
      base = "t0d"
    ; dif = true
    ; tw_off = "%TWF*(size_t)k"
    ; tw_group_reset = true
    ; in_edge = E_z "Ls"
    ; out_edge = E_planes "Ls"
      (* Two twins were MEASURED here 2026-09-14 (zt_scr_spike_results.md)
         and REFUTED, do not re-try: prefetch_out = 4 (the tlfi mechanism) —
         no gain out of place, none in place; and a packed-w^1 ingest with
         the powers from a squaring tree (the stream 7x smaller) — correct
         and 12..48% SLOWER at every L2-resident cell. The stage is bound by
         neither store-miss latency nor its twiddle bytes. *)
    }
  | "tmgd" ->
    (* tmg's dataflow with DIF placement (dft.ml: (DIF, Fwd) lands on POST) *)
    { dflt with
      base = "tmgd"
    ; dif = true
    ; tw_off = "%TWF*(size_t)k"
    ; tw_group_reset = true
    }
  | "tld" ->
    { dflt with base = "tld"; twiddled = false; in_edge = E_blocks; out_edge = E_zcol }
  | "tldb" ->
    { dflt with
      base = "tld"
    ; bwd = true
    ; twiddled = false
    ; in_edge = E_zcol
    ; out_edge = E_blocks
    }
  (* ── zturn-ts: ZTURN-T's natural class on true split planes (ts*, the
        SPLIT library's K=1 engine) and on lane-batched data (tv*, K = VW):
        the DAG, the stream shape and the group structure are ZTURN-T's,
        the edges are the plane's. Kind = "ts"|"tv" ^ base without its
        leading 't' ^ "b" for the backward twin. ── *)
  (* The S family's INTERIOR is the block plane (E_planes, ZTURN-T's own
     [re x4][im x4] lines): only the EDGES touch true split planes — the
     ingest loads split legs (no deinterleave) into block runs (E_bruns), the
     terminator loads blocks and stores split planes (no reinterleave); the
     mids are the block combine, emitted under the split library's own
     symbols. The V family stays on its lane-batched planes throughout. *)
  | "ts0tp" | "ts0tpb" | "tv0tp" | "tv0tpb" ->
    let v = s.[1] = 'v' in
    { dflt with
      base = "t0tp"
    ; plane = (if v then P_vec else P_split)
    ; fam = (if v then "ztv" else "zts")
    ; bwd = String.length s = 6
    ; twiddled = false
    ; in_edge = (if v then E_vplanes_ep "Ls" else E_splanes "Ls")
    ; out_edge = (if v then E_vruns else E_bruns)
    }
  | "tsmg" | "tsmgb" | "tvmg" | "tvmgb" ->
    let v = s.[1] = 'v' in
    let bwd = String.length s = 5 in
    { dflt with
      base = "tmg"
    ; plane = (if v then P_vec else P_split)
    ; fam = (if v then "ztv" else "zts")
    ; bwd
    ; dif = bwd (* PRE-twiddle at Bwd, as tmgb *)
    ; tw_off = "%TWF*(size_t)k"
    ; tw_group_reset = true
    ; in_edge = (if v then E_vplanes "Ls" else E_planes "Ls")
    ; out_edge = (if v then E_vplanes "Ls" else E_planes "Ls")
    }
  | "tslf" | "tslfb" | "tvlf" | "tvlfb" | "tslfi" | "tslfib" | "tvlfi" | "tvlfib" ->
    let v = s.[1] = 'v' in
    let bwd = s.[String.length s - 1] = 'b' in
    let ip = String.length s >= 5 && s.[4] = 'i' in
    { dflt with
      base = (if ip then "tlfi" else "tlf")
    ; plane = (if v then P_vec else P_split)
    ; fam = (if v then "ztv" else "zts")
    ; bwd
    ; dif = bwd
    ; tw_off = "%TWF*(size_t)k"
    ; tw_group_reset = true
    ; in_edge = (if v then E_vplanes "Ls" else E_planes "Ls")
    ; out_edge = (if v then E_vplanes_ep "OLs" else E_splanes "OLs")
    ; prefetch_out = (if ip then 4 else 0)
    }
  | other ->
    failwith
      (Printf.sprintf
         "codelet_zsplit: unknown kind %s (supported: msz mszb mszt t0tp t0tpb tmg tmgb \
          tlf tlfb tlfi tlfib t0d tmgd tld tldb)"
         other)
;;

(* ─── emission ────────────────────────────────────────────────────── *)

(* msz: the z edges skip the lane-order permutes (see kind_of_string). Set
   per emission from the kind; gen_set runs many cells in one process. *)
(* "%TWF" in a kind's tw_off = the loaded-stream group pitch, 2*(R-1)
   doubles per column ((R-1) records of 2*VW doubles per 4-column group),
   resolved at emission where the radix is known. *)
let resolve_tw_off (radix : int) (s : string) : string =
  let tag = "%TWF" in
  let n = String.length s
  and m = String.length tag in
  let b = Buffer.create n in
  let i = ref 0 in
  while !i < n do
    if !i + m <= n && String.sub s !i m = tag
    then (
      Buffer.add_string b (string_of_int (2 * (radix - 1)));
      i := !i + m)
    else (
      Buffer.add_char b s.[!i];
      incr i)
  done;
  Buffer.contents b
;;

let zu_noperm = ref false

(* the 1/sqrt2 splat of the radix-8 ingest lattice (|W8^1|): the literal FP64 has
   always printed, and at FP32 that value rounded once to float (Isa.flit) *)
let rh_lit (isa : Isa.t) : string =
  if Isa.is_f32 isa then Isa.flit isa 0.70710678118654752440 else "0.70710678118654752440"
;;

(* FP32: THE ZTURN-T TARGET of an ISA record, shared by the stage kernels (emit_codelet
   below) and the fused drivers (ztt_drivers.ml). FP32 AVX-512 runs the 16-LANE form
   (2026-11-11): zmm plane blocks [re x16][im x16], a radix-16 ingest (the 16-lane law
   R0 % 16 = 0 admits no radix-4 or radix-8 ingest) and radix-4 / radix-8 mids and
   terminators; the natural class only. Its sign flips are vxorps on zmm, so the target
   carries avx512dq. (Until that day it ran the 8-lane avx2_f32 form under the avx512_f32
   name.) Every other record passes through unchanged (idempotent: the drivers retarget
   before calling here). *)
let ztt_isa (isa : Isa.t) : Isa.t =
  if isa.Isa.name = "avx512_f32"
  then { Isa.avx512_f32 with Isa.target_attr = "avx512f,avx512dq" }
  else isa
;;

(* ZTURN-T body names (the probe's: zt_ingest2.c / zt_mid.c / zt_last.c):
   the fused driver TU (ztt_drivers.ml) re-emits these bodies beside the
   per-kind codelets, so the name is shared here. *)
let ztt_body_name ~(fam : string) ~(base : string) ~(radix : int) ~(bwd : bool) : string =
  Printf.sprintf "_%s%s%d%s_body" fam base radix (if bwd then "b" else "f")
;;

let emit_codelet
      ~(body_only : bool)
      ~store_on_compute
      ~(kind : string)
      ~(radix : int)
      ~(isa : Isa.t)
      ~(uarch : Uarch.t)
  : string
  =
  (* M6.1: per-emission scratch — this family's own instance *)
  let sc = Emit_render.Scratch.create () in
  (* M6.2: this family's config view — tw is FORWARD-passed, not a back-edge;
     the Tw_zsplit payload is set at the point the record offset is known. *)
  let cfg = ref { Emit_render.Cfg.default with Emit_render.Cfg.store_on_compute } in
  let k = kind_of_string kind in
  (* FP32 (2026-11-10): the ZTURN-T kinds on the block plane (t0tp/tmg/tlf/tlfi,
     t0d/tmgd/tld/tldb), radix 4/8, at 8 float lanes (avx2_f32), and at 16 float lanes
     (avx512_f32, 2026-11-11) the NATURAL kinds only: t0tp at radix 16, tmg/tlf/tlfi at
     radix 4/8. Emitted both as the fused drivers' bodies (body_only) and as the
     exported stage kernels the staged executor and the threaded walk call (the frozen
     11-arg z ABI with float pointers, Abi.z11_signature ~elem). The split-body mids
     (msz, mszb, mszt), the zturn-ts kinds and the odd radices are FP64 only. Element
     and pointer types come from Isa.elem, so the FP64 text is unchanged. *)
  let isa = ztt_isa isa in
  if Isa.is_f32 isa
  then begin
    if k.plane <> P_block
       || not (List.mem k.base [ "t0tp"; "tmg"; "tlf"; "tlfi"; "t0d"; "tmgd"; "tld" ])
    then
      failwith
        (Printf.sprintf
           "codelet_zsplit: kind %s has no FP32 form (FP32 = the ZTURN-T block-plane kinds)"
           kind);
    if isa.Isa.vec_width <> 8 && isa.Isa.vec_width <> 16
    then
      failwith
        (Printf.sprintf
           "codelet_zsplit: no %d-lane FP32 ZTURN-T form (target %s; the FP32 forms are 8-lane ymm and 16-lane zmm)"
           isa.Isa.vec_width isa.Isa.name);
    if isa.Isa.vec_width = 16 && List.mem k.base [ "t0d"; "tmgd"; "tld" ]
    then
      failwith
        (Printf.sprintf
           "codelet_zsplit: kind %s has no 16-lane FP32 form (16 lanes = the natural class: t0tp, tmg, tlf, tlfi)"
           kind);
    if radix <> 4 && radix <> 8 && not (isa.Isa.vec_width = 16 && k.base = "t0tp" && radix = 16)
    then
      failwith
        (Printf.sprintf
           "codelet_zsplit: FP32 radix %d (FP32 = radix 4 and 8, and 16 for the 16-lane ingest; pow2 only)"
           radix)
  end;
  let el = Isa.elem isa in
  zu_noperm := k.lanes_u;
  if radix <> 4 && radix <> 8
     (* the 16-lane FP32 ingest is radix 16 (its law: R0 % 16 = 0) *)
     && not (Isa.is_f32 isa && isa.Isa.vec_width = 16 && k.base = "t0tp" && radix = 16)
     && not
          ((k.base = "msz" || k.base = "mszt" || k.base = "tmg" || k.base = "tmgd"
            (* the LANE-MAJOR family (P_vec) has no lane lattice anywhere: its
               ingest stores R0 vectors per column through rb[], its terminator
               loads any leg count — so its ENDS take the odd radices too (the
               split side's lane-major flat DIT, 2026-11-06) *)
            || k.plane = P_vec)
           && List.mem radix [ 3; 5; 7; 9; 15 ])
     (* the NATURAL TERMINATOR at radix 2 (FP64): tlf/tlfi combine R runs of
        L >= VW columns each and REINT-store each leg on its own -- the
        radix-agnostic edge the lattice law below names. Radix 2 closes the
        8-lane 2^4 * odd chains (8 . odd mids . 2: the ingest takes 2^3 and
        leaves 2^1, which no 4/8 end can take). On the split planes too
        (zturn-ts tslf / tslfi, 2026-11-23): the same combine with plane stores,
        where it also closes N = 16 = 8.2 at 8 lanes. The lane-major family has
        no lane law and no radix 2 *)
     && not ((k.base = "tlf" || k.base = "tlfi") && k.plane <> P_vec && radix = 2
             && not (Isa.is_f32 isa))
  then
    failwith
      "codelet_zsplit: split family is radix 4/8 only (see TIER GATE) — except the \
       MIDS (msz/mszt; ZTURN-T's tmg/tmgb/tmgd since 2026-09-14, ztt_odd_design.md; \
       t0tp/tld are lane lattices and stay 4/8), which carry no lane geometry \
       and emit odd radices 3/5/7/9/15, and the FP64 natural terminators tlf/tlfi \
       (block plane and split planes), which emit radix 2 as well";
  let vw = isa.Isa.vec_width in
  if vw <> 4 && vw <> 8 && not (vw = 16 && Isa.is_f32 isa)
  then failwith (Printf.sprintf "codelet_zsplit: no block geometry at vec_width %d" vw);
  (* the LANE-LATTICE kinds need whole blocks: t0tp writes one R0-run per
     column as R0/VW blocks, tld/tldb read/write R-runs as R/VW blocks. At
     VW=4 every radix in {4,8} qualifies; at VW=8 only 8. The mids and the
     natural terminator have radix-agnostic edges, and so does the whole
     LANE-MAJOR family (P_vec): its ingest stores R0 vectors per column, no
     blocks, any radix (2026-11-06). *)
  if (k.base = "t0tp" || k.base = "tld") && k.plane <> P_vec && radix mod vw <> 0
  then
    failwith
      (Printf.sprintf
         "codelet_zsplit: %s radix %d is not a whole number of %d-lane blocks (law: R %% VW == 0)"
         k.base radix vw);
  (* THE COLUMN TAIL of the 8-lane split ingest (ts0tp at FP64 AVX-512, 2026-11-23): a
     column's run is whole blocks whatever the column count (R0 % VW = 0), so count % VW
     is no law of the ingest: the 1..7 leftover columns run the same body once more with
     k-masked plane loads (one bit a column: no read past a leg's end) and store only the
     valid columns' blocks (rb[] read for those alone). Bitwise the same per column:
     masking zeroes only the lanes of columns not stored. Every later stage's count is a
     multiple of R0 = 8, so the ingest alone meets N / R0. It lets 8 lanes reach N = 16,
     N = 32 and the 2^4 and 2^5 * odd lengths. The fused drivers' bodies carry it too:
     their literal count leaves the compiler one of the two arms. *)
  let split_coltail = k.plane = P_split && k.base = "t0tp" && vw = 8 && not (Isa.is_f32 isa) in
  let dir_s = if k.bwd then "bwd" else "fwd" in
  let fname = Printf.sprintf "radix%d_%s_%s_%s_%s" radix k.fam k.base dir_s isa.Isa.name in
  let sign : [ `Fwd | `Bwd ] = if k.bwd then `Bwd else `Fwd in
  let force_fma_lift =
    try Sys.getenv "VFFT_FORCE_FMA_LIFT" = "1" with
    | Not_found -> false
  in
  let disable_fma_lift =
    try Sys.getenv "VFFT_DISABLE_FMA_LIFT" = "1" with
    | Not_found -> false
  in
  (* ─── DAG preparation (math layer + shared cascade + SU schedule) ──
     Called once per emitted body. Twiddled kinds: dft_expand_twiddled with
     the flat splat-pair records — (DIT, Fwd) = pre-twiddle (tmg/tlf/msz),
     (DIF, Fwd) = post-twiddle (t0d/tmgd) — and at Bwd ~table_conj because
     the create hands the kernels an already-conjugated table. Twiddle-free
     kinds (t0tp/tld): dft_expand. *)
  let prepare ()
    : (Expr.elem_ref * Ir.t) list
      * (Expr.elem_ref option * Ir.t) list
      * (int, unit) Hashtbl.t
    =
    let raw_assigns =
      if k.twiddled
      then
        Dft.dft_expand_twiddled
          ~policy:Dft.TP_Flat
          ~direction:(if k.dif then Dft.DIF else Dft.DIT)
          ~sign
          ~table_conj:k.bwd
          radix
      else Dft.dft_expand ~sign radix
    in
    Ir.reset ();
    let pipe : Pipeline.prepared =
      Pipeline.prepare_codelet
        ~recipe:Pipeline.default_recipe
        ~raw_assigns
        ~spill_markers_raw:[]
        ~spill_ct:None
        ~reassoc:
          (match Sys.getenv_opt "VFFT_FORCE_REASSOC" with
           | Some "0" -> false
           | Some "1" -> true
           | _ -> Dft_select.needs_reassoc radix)
        ~aggressive:false
        ~algorithm:(Dft_select.pick_algorithm radix)
        ~force_fma_lift
        ~disable_fma_lift
        ~build_spill_info:false
        ~fuse:0
    in
    let assigns = pipe.Pipeline.assigns in
    let scheduled = Schedule.su_schedule uarch assigns in
    let inline_set = Emit_render.compute_inline_set ~sc assigns in
    assigns, scheduled, inline_set
  in
  (* ─── emit ────────────────────────────────────────────────────────── *)
  let buf = Buffer.create 8192 in
  (* ── the header (Kernel_header): what the stage does, in the words of the engine ── *)
  let dft = if k.bwd then "backward DFT" else "forward DFT" in
  let unnorm = if k.bwd then " Not normalized." else "" in
  let conj_note = if k.bwd then " The caller passes the table conjugated." else "" in
  let format =
    match k.plane with
    | P_block ->
      Printf.sprintf
        "A kernel of the interleaved library: the caller's data is interleaved complex, and the \
         work plane of ZTURN-T is in blocks of %d real parts and then %d imaginary parts."
        vw
        vw
    | P_split ->
      Printf.sprintf
        "A kernel of the split library, for one transform: the caller's data is two arrays, the \
         real and the imaginary parts, and the work plane is in blocks of %d real parts and then \
         %d imaginary parts."
        vw
        vw
    | P_vec ->
      Printf.sprintf
        "A kernel of the split library, for a batch of %d transforms side by side: one vector \
         holds one element of all the transforms, so nothing is turned and the twiddles are \
         broadcast. An element of the caller's arrays is a number of values that the caller \
         passes; in the work plane it is %d."
        vw
        vw
  in
  let stream =
    Printf.sprintf
      "tw_re is one stream for the stage: for each group of %d columns, %d records of %d cosines \
       and then %d sines. The twiddle varies along a run and is the same in every group, so the \
       stream starts again for each group.%s"
      vw
      (radix - 1)
      vw
      vw
      conj_note
  in
  let title, what =
    match k.base, k.bwd with
    | "t0tp", _ ->
      ( Printf.sprintf
          "the first stage of ZTURN-T, of radix %d: %s %d-point %s without twiddles, into runs \
           of the work plane"
          radix
          (Kernel_header.an radix)
          radix
          dft
      , [ Printf.sprintf
            "For each of `count` columns c: the %s of the %d legs of the column, which stand \
             Ls = N / %d apart in the caller's input. The %d outputs of a column are stored as \
             one contiguous run of the work plane, at the position %d*rb[c] in complex elements: \
             rb is a table with one size_t for each column%s. From here on every stage finds the \
             data of a partial transform side by side, and no pass reorders. No twiddles: tw_re \
             is not used.%s"
            dft
            radix
            radix
            radix
            radix
            (if k.plane = P_block then ", passed in the place of tw_im" else "")
            unnorm
        ] )
    | ("tmg" | "tmgd"), _ ->
      ( Printf.sprintf
          "a middle stage of %s, of radix %d: combines %d adjacent runs of the work plane into \
           one, in place"
          (if k.base = "tmgd" then "the plain schedule of ZTURN-T" else "ZTURN-T")
          radix
          radix
      , [ Printf.sprintf
            "The plane holds runs of Ls complex elements side by side. One call runs Gs groups: \
             in each, %d adjacent runs become one run of %d x Ls elements, in place. For each of \
             the `count` columns of a run, %s%s"
            radix
            radix
            (if k.dif = k.bwd
             then
               Printf.sprintf
                 "leg l, for l = 1..%d, is multiplied by its twiddle, and then the %s of the %d \
                  legs is taken."
                 (radix - 1)
                 dft
                 radix
             else
               Printf.sprintf
                 "the %s of the %d legs is taken, and then output p, for p = 1..%d, is \
                  multiplied by its twiddle."
                 dft
                 radix
                 (radix - 1))
            unnorm
        ; stream ^ " tw_im is not used."
        ] )
    | ("tlf" | "tlfi"), _ ->
      ( Printf.sprintf
          "the last stage of ZTURN-T, of radix %d: combines %d runs of the work plane and \
           stores the output in natural order%s"
          radix
          radix
          (if k.base = "tlfi" then ", with a prefetch of the destination" else "")
      , [ Printf.sprintf
            "The combination is that of a middle stage: for each of the `count` columns of a \
             run of Ls elements, leg l, for l = 1..%d, is multiplied by its twiddle, and then \
             the %s of the %d legs is taken. But the output leaves the plane: output p of column \
             k goes to the caller's output, with the outputs OLs apart, which is natural order.%s"
            (radix - 1)
            dft
            radix
            unnorm
        ; stream ^ " tw_im is not used."
        ]
        @
        if k.prefetch_out > 0
        then
          [ Printf.sprintf
              "This is the kernel for a transform in place. The destination is then the caller's \
               array, which left the cache while the plane was worked on, and a store into it \
               would wait for its line. So before each group of columns the kernel prefetches \
               the lines that it will write %d groups later. The arithmetic is that of tlf, bit \
               for bit."
              k.prefetch_out
          ]
        else [] )
    | "t0d", _ ->
      ( Printf.sprintf "the first stage of the plain schedule of ZTURN-T, of radix %d" radix
      , [ Printf.sprintf
            "The plain schedule gives its output in scrambled order. For each of `count` columns \
             k: the forward DFT of the %d legs zin[2*(l*Ls + k)], Ls = N / %d, is taken, and \
             then output p, for p = 1..%d, is multiplied by its twiddle. Output p goes to the \
             place of leg p, in the block format of the plane: the stage writes %d sequential \
             streams and needs no table of positions. In place when zout is zin."
            radix
            radix
            (radix - 1)
            radix
        ; stream ^ " tw_im is not used."
        ] )
    | "tld", false ->
      ( Printf.sprintf
          "the last stage of the plain schedule of ZTURN-T, of radix %d, in place"
          radix
      , [ Printf.sprintf
            "For each of `count` columns: the %d adjacent complex values of the column are \
             loaded from the blocks of the plane, their forward DFT is taken, and the results \
             are stored back into the same span in the caller's interleaved format. That is the \
             output, in scrambled order. No twiddles: tw_re and tw_im are not used."
            radix
        ] )
    | "tld", true ->
      ( Printf.sprintf
          "the first backward stage of the plain schedule of ZTURN-T, of radix %d, in place"
          radix
      , [ Printf.sprintf
            "The mirror of the forward last stage. For each of `count` columns: the %d adjacent \
             complex values of the column, the interleaved input in scrambled order, are loaded, \
             their backward DFT is taken, and the results are stored into the same span in the \
             block format of the plane. No twiddles: tw_re and tw_im are not used. Not \
             normalized."
            radix
        ] )
    | ("msz" | "mszt"), _ ->
      ( Printf.sprintf
          "a %s stage of the flat chain, of radix %d, in place, with the real and the imaginary \
           parts apart in the registers"
          (if k.bwd then "backward" else "forward")
          radix
      , [ Printf.sprintf
            "The data is interleaved in memory on both sides: the kernel takes the real and the \
             imaginary parts apart as it loads, works on them without a shuffle, and joins them \
             as it stores. One call runs Gs blocks. For each of the `count` columns k of a \
             block, %s Output p goes to the place of leg p.%s"
            (if k.dif = k.bwd
             then
               Printf.sprintf
                 "leg l, for l = 1..%d, is multiplied by its twiddle, and then the %s of the %d \
                  legs zin[2*(l*Ls + k)] is taken."
                 (radix - 1)
                 dft
                 radix
             else
               Printf.sprintf
                 "the %s of the %d legs zin[2*(l*Ls + k)] is taken, and then output p, for \
                  p = 1..%d, is multiplied by its twiddle: the transposed stage, for the \
                  backward transform of scrambled order."
                 dft
                 radix
                 (radix - 1))
            unnorm
        ; Printf.sprintf
            "tw_re holds, for each block, %d records of %d values: one cosine and then one sine, \
             each broadcast to all the lanes. The kernel moves on by one set for each block.%s \
             tw_im is not used."
            (radix - 1)
            (2 * vw)
            conj_note
        ] )
    | b, d ->
      failwith
        (Printf.sprintf
           "codelet_zsplit: no header text for kind %s %s"
           b
           (if d then "bwd" else "fwd"))
  in
  let counts =
    if k.narrow_arms
    then
      if vw = 4
      then
        "Any count of at least 1: 4 columns for each iteration of the main loop, then two columns \
         in 128-bit vectors, and then one column in scalar code."
      else
        Printf.sprintf
          "Any count of at least 1: %d columns for each iteration of the main loop, then one \
           masked pass for the 1 to %d columns that are left."
          vw
          (vw - 1)
    else if split_coltail || (k.base = "t0tp" && k.plane = P_block && vw = 8 && not (Isa.is_f32 isa))
    then
      "Any count of at least 1: 8 columns for each iteration of the main loop, then one masked \
       pass for the 1 to 7 columns that are left."
    else
      Printf.sprintf
        "count must be a multiple of %d: the loop takes %d columns for each iteration."
        vw
        vw
  in
  if not body_only
  then Kernel_header.first_loop ~what:(Printf.sprintf "one iteration of the column loop: %d columns" vw);
  Buffer.add_string
    buf
    (Kernel_header.make ~isa ~symbol:fname ~title (what @ [ format; counts ]));
  Buffer.add_string buf "#include <immintrin.h>\n#include <stddef.h>\n\n";
  (* t0tp: the turn lattice needs the (im,re)-swap sign mask; the quarter-turn
     mask picks the sign (x(-i) fwd = im_mask, x(+i) bwd = re_mask). File-scope
     const so gcc hoists ONE load out of the loop. *)
  if k.base = "t0tp" && k.plane = P_block && not body_only
  then
    Buffer.add_string
      buf
      ((if k.bwd then Isa.re_mask_decl isa "_zs0t_pim" else Isa.im_mask_decl isa "_zs0t_mim")
       ^ "\n\n");
  if k.base = "t0tp" && k.plane = P_block && radix = 8 && not body_only
  then
    Buffer.add_string
      buf
      (Isa.const_splat_decl isa "_zs0t_rh" (rh_lit isa) ^ "  /* 1/sqrt2: |W8^1| */\n\n");
  let body_start = ref 0 in
  (* TR4 rendering helper (E_blocks): 4 unpacks + 4 permute2f128 turning
     four column vectors into four leg/index vectors (or back). srcs/dsts
     are C variable names; dsts are declared const. *)
  (* the E_blocks lane lattice: a VW x VW transpose (Isa.transpose — TR4 at
     VW=4, byte-identical to the old tr4_str; the 3-stage 8x8 at VW=8) *)
  let tr4_str ~(qid : string) (srcs : string array) (dsts : string array) : string =
    Isa.transpose isa ~qid srcs dsts
  in
  (* column-c block address: base 2·R·(k+c), halves at h·2·VW, im +VW *)
  let blk_addr (buf_name : string) (c : int) (off : int) : string =
    if c = 0
    then Printf.sprintf "%s[%d*(size_t)k + %d]" buf_name (2 * radix) off
    else Printf.sprintf "%s[%d*((size_t)k + %d) + %d]" buf_name (2 * radix) c off
  in
  (* leg-addressed edge address: 2*(leg*STRIDE + k), im/hi +VW *)
  let leg_addr (buf_name : string) (leg : int) (stride : string) (plus : int) : string =
    let base =
      if leg = 0
      then "2*(size_t)k"
      else Printf.sprintf "2*((size_t)%d*%s + k)" leg stride
    in
    if plus = 0
    then Printf.sprintf "%s[%s]" buf_name base
    else Printf.sprintf "%s[%s + %d]" buf_name base plus
  in
  (* zturn-ts addresses: a TRUE split plane holds column k of leg l at
     buf[l*STRIDE + k] (P_split, 4 consecutive columns per vector); the
     lane-batched plane at buf[VW*(l*STRIDE + k)] (P_vec, one vector per column) *)
  let sleg_addr (buf_name : string) (leg : int) (stride : string) : string =
    if leg = 0
    then Printf.sprintf "%s[(size_t)k]" buf_name
    else Printf.sprintf "%s[(size_t)%d*%s + k]" buf_name leg stride
  in
  let vleg_addr (buf_name : string) (leg : int) (stride : string) : string =
    if leg = 0
    then Printf.sprintf "%s[%d*(size_t)k]" buf_name vw
    else Printf.sprintf "%s[%d*((size_t)%d*%s + k)]" buf_name vw leg stride
  in
  (* the caller's lane-major planes at the runtime element pitch ep *)
  let vleg_addr_ep (buf_name : string) (leg : int) (stride : string) : string =
    if leg = 0
    then Printf.sprintf "%s[ep*(size_t)k]" buf_name
    else Printf.sprintf "%s[ep*((size_t)%d*%s + k)]" buf_name leg stride
  in
  (* ── column loop: load edge + SU-scheduled body + store edge for ONE
        prepared DAG (radix slots = the VW columns k..k+VW-1). open_line is
        the C for-statement (the narrow arms share one function-scope k). ── *)
  let emit_col_loop
        ?(nisa : Isa.t option)
        ?(mode0 : Isa.ls_mode option)
        ?(mode1 : Isa.ls_mode option)
        ?(coltail : string option)
        ~(open_line : string)
        ((assigns, scheduled, inline_set) :
          (Expr.elem_ref * Ir.t) list
          * (Expr.elem_ref option * Ir.t) list
          * (int, unit) Hashtbl.t)
    : unit
    =
    (* nisa: render this loop at a NARROWER ISA (the §3 arms). isa/vw are
       shadowed for the whole loop body; the twiddle records stay the wide
       table's through Cfg.tw_vw = wide_vw. *)
    let wide_vw = vw in
    let isa =
      match nisa with
      | Some i -> i
      | None -> isa
    in
    let vw = isa.Isa.vec_width in
    (* coltail = Some m: the split ingest's column tail -- the plane loads k-masked by m,
       the run stores (and their rb[] reads) of the columns below _rem alone *)
    let ctmode = Option.map (fun m -> Isa.LS_masked m) coltail in
    (* zturn-ts BLOCKED lane-major edges (2026-11-05): a kind whose caller edge is
       E_vplanes_ep walks nb lane groups per column -- the caller's planes at
       g*VW, the group planes at g*gp -- so one row visit reads or writes
       nb*VW lanes (the TLB law of the lane-major column pass: one vector per
       row visit at a plane-wide pitch thrashes the second-level TLB) *)
    let blocked_in = (match k.in_edge with E_vplanes_ep _ -> true | _ -> false)
    and blocked_out = (match k.out_edge with E_vplanes_ep _ -> true | _ -> false) in
    let blocked = blocked_in || blocked_out in
    Buffer.add_string buf open_line;
    if blocked
    then
      Buffer.add_string
        buf
        (Printf.sprintf
           "    for (size_t g = 0; g < nb; g++) {\n\
           \        const double *in_re = in_re0 + g * %s, *in_im = in_im0 + g * %s;\n\
           \        double *out_re = out_re0 + g * %s, *out_im = out_im0 + g * %s;\n"
           (if blocked_in then string_of_int wide_vw else "gp")
           (if blocked_in then string_of_int wide_vw else "gp")
           (if blocked_out then string_of_int wide_vw else "gp")
           (if blocked_out then string_of_int wide_vw else "gp"));
    (* tlfi: R output-stream prefetches per column quad, prefetch_out quads
       ahead (in the WIDE loop's columns: wide_vw * prefetch_out) *)
    if k.prefetch_out > 0
    then (
      let ostride =
        match k.out_edge with
        | E_planes s | E_z s | E_splanes s | E_vplanes s | E_vplanes_ep s -> s
        | E_blocks | E_runs | E_zcol | E_sruns | E_vruns | E_bruns -> "OLs"
      in
      let out_ep = (match k.out_edge with E_vplanes_ep _ -> true | _ -> false) in
      match k.plane with
      | P_split ->
        (* zturn-ts: both output planes, 2*VW*prefetch_out columns ahead =
           ZTURN-T's byte distance (a quad's 32 B is half a line; the repeat
           prefetch of a line is cheap) *)
        for r = 0 to radix - 1 do
          List.iter
            (fun pl ->
               Buffer.add_string
                 buf
                 (Printf.sprintf
                    "        _mm_prefetch((const char *)&%s[(size_t)%d*%s + k + %d], _MM_HINT_T0);\n"
                    pl
                    r
                    ostride
                    (2 * wide_vw * k.prefetch_out)))
            [ "out_re"; "out_im" ]
        done
      | P_vec ->
        (* lane-batched: one 32-B vector per column per plane; 2*prefetch_out
           columns ahead = the same byte distance *)
        for r = 0 to radix - 1 do
          List.iter
            (fun pl ->
               Buffer.add_string
                 buf
                 (Printf.sprintf
                    "        _mm_prefetch((const char *)&%s[%s*((size_t)%d*%s + k + %d)], _MM_HINT_T0);\n"
                    pl
                    (if out_ep then "ep" else string_of_int wide_vw)
                    r
                    ostride
                    (2 * k.prefetch_out)))
            [ "out_re"; "out_im" ]
        done
      | P_block ->
      (* one prefetch per 64-B line of the leg's output span: 16*VW bytes at FP64
         (VW/4 lines, 8 doubles apart), 8*VW at FP32 (VW/8 lines, 16 floats apart) *)
      let nlines, lstep = if Isa.is_f32 isa then max 1 (wide_vw / 8), 16 else max 1 (wide_vw / 4), 8 in
      for r = 0 to radix - 1 do
        for ln = 0 to nlines - 1 do
          Buffer.add_string
            buf
            (Printf.sprintf
               "        _mm_prefetch((const char *)&zout[2*((size_t)%d*%s + k + %d)%s], _MM_HINT_T0);\n"
               r
               ostride
               (wide_vw * k.prefetch_out)
               (if ln = 0 then "" else Printf.sprintf " + %d" (lstep * ln)))
        done
      done);
    (match k.in_edge with
     | E_splanes s ->
       (* ── zturn-ts split-plane load edge: leg l's columns k..k+3 at
             in_re / in_im[l*S + k] — plain vector loads, no shuffle ── *)
       Buffer.add_string buf "        /* zturn-ts split-plane load edge */\n";
       for leg = 0 to radix - 1 do
         Buffer.add_string
           buf
           (Printf.sprintf
              "        %s\n        %s\n"
              (Isa.const_decl
                 isa
                 (Printf.sprintf "lane_re_%d" leg)
                 (Isa.loadu_pd ?mode:ctmode isa (sleg_addr "in_re" leg s)))
              (Isa.const_decl
                 isa
                 (Printf.sprintf "lane_im_%d" leg)
                 (Isa.loadu_pd ?mode:ctmode isa (sleg_addr "in_im" leg s))))
       done
     | E_vplanes s ->
       (* ── zturn-ts lane-batched load edge: column k of leg l is ONE
             vector per plane at in_re / in_im[VW*(l*S + k)] ── *)
       Buffer.add_string buf "        /* zturn-ts lane-batched load edge */\n";
       for leg = 0 to radix - 1 do
         Buffer.add_string
           buf
           (Printf.sprintf
              "        %s\n        %s\n"
              (Isa.const_decl
                 isa
                 (Printf.sprintf "lane_re_%d" leg)
                 (Isa.loadu_pd isa (vleg_addr "in_re" leg s)))
              (Isa.const_decl
                 isa
                 (Printf.sprintf "lane_im_%d" leg)
                 (Isa.loadu_pd isa (vleg_addr "in_im" leg s))))
       done
     | E_vplanes_ep s ->
       (* ── zturn-ts lane-major load edge at the runtime element pitch:
             column k of leg l is ONE vector per plane at in_re / in_im[ep*(l*S + k)] ── *)
       Buffer.add_string buf "        /* zturn-ts lane-major load edge (element pitch ep) */\n";
       for leg = 0 to radix - 1 do
         Buffer.add_string
           buf
           (Printf.sprintf
              "        %s\n        %s\n"
              (Isa.const_decl
                 isa
                 (Printf.sprintf "lane_re_%d" leg)
                 (Isa.loadu_pd isa (vleg_addr_ep "in_re" leg s)))
              (Isa.const_decl
                 isa
                 (Printf.sprintf "lane_im_%d" leg)
                 (Isa.loadu_pd isa (vleg_addr_ep "in_im" leg s))))
       done
     | E_sruns | E_vruns | E_bruns ->
       failwith "codelet_zsplit: E_sruns / E_vruns / E_bruns are store-only edges (the zturn-ts ingest)"
     | E_planes s ->
       (* ── ZBlockSplit load edge: lane_{re,im}_l from the split planes.
             Leg l's re half at zin + 2*(l*S + k), im half +VW. ── *)
       Buffer.add_string buf "        /* ZBlockSplit load edge */\n";
       for leg = 0 to radix - 1 do
         Buffer.add_string
           buf
           (Printf.sprintf
              "        %s\n        %s\n"
              (Isa.const_decl
                 isa
                 (Printf.sprintf "lane_re_%d" leg)
                 (Isa.loadu_pd isa (leg_addr "zin" leg s 0)))
              (Isa.const_decl
                 isa
                 (Printf.sprintf "lane_im_%d" leg)
                 (Isa.loadu_pd isa (leg_addr "zin" leg s vw))))
       done
     | E_z s ->
       (* ── Z load edge (DEINT): two z vectors per leg, deinterleaved into
             the lane planes — unpacklo/hi + permute4x64 0xD8, the shuffles
             paid once at the API boundary. ── *)
       Buffer.add_string buf "        /* Z load edge (DEINT) */\n";
       let unlo = Isa.intr isa "unpacklo_pd"
       and unhi = Isa.intr isa "unpackhi_pd" in
       for leg = 0 to radix - 1 do
         Buffer.add_string
           buf
           (Printf.sprintf
              "        %s\n        %s\n        %s\n        %s\n"
              (Isa.const_decl
                 isa
                 (Printf.sprintf "_zl_%d" leg)
                 (Isa.loadu_pd ?mode:mode0 isa (leg_addr "zin" leg s 0)))
              (Isa.const_decl
                 isa
                 (Printf.sprintf "_zh_%d" leg)
                 (Isa.loadu_pd ?mode:mode1 isa (leg_addr "zin" leg s vw)))
              (Isa.const_decl
                 isa
                 (Printf.sprintf "lane_re_%d" leg)
                 (if vw = 1
                  then Printf.sprintf "_zl_%d" leg (* scalar arm: re loaded directly *)
                  else if !zu_noperm
                  then Printf.sprintf "%s(_zl_%d, _zh_%d)" unlo leg leg
                  else fst (Isa.deint_ordered isa (Printf.sprintf "_zl_%d" leg) (Printf.sprintf "_zh_%d" leg))))
              (Isa.const_decl
                 isa
                 (Printf.sprintf "lane_im_%d" leg)
                 (if vw = 1
                  then Printf.sprintf "_zh_%d" leg (* scalar arm: im = the +1 double *)
                  else if !zu_noperm
                  then Printf.sprintf "%s(_zl_%d, _zh_%d)" unhi leg leg
                  else snd (Isa.deint_ordered isa (Printf.sprintf "_zl_%d" leg) (Printf.sprintf "_zh_%d" leg)))))
       done
     | E_blocks ->
       (* ── Block load edge (TR4): per column, load the R/VW block halves
             and TR4 each quad into leg-major lanes (lane = column). ── *)
       Buffer.add_string buf "        /* Block load edge (TR4) */\n";
       let halves = radix / vw in
       for c = 0 to vw - 1 do
         for h = 0 to halves - 1 do
           Buffer.add_string
             buf
             (Printf.sprintf
                "        %s\n        %s\n"
                (Isa.const_decl
                   isa
                   (Printf.sprintf "_br%d_%d" h c)
                   (Isa.loadu_pd isa (blk_addr "zin" c (h * 2 * vw))))
                (Isa.const_decl
                   isa
                   (Printf.sprintf "_bi%d_%d" h c)
                   (Isa.loadu_pd isa (blk_addr "zin" c ((h * 2 * vw) + vw)))))
         done
       done;
       for h = 0 to halves - 1 do
         Buffer.add_string
           buf
           (tr4_str
              ~qid:(Printf.sprintf "lr%d_0" h)
              (Array.init vw (fun j -> Printf.sprintf "_br%d_%d" h j))
              (Array.init vw (fun j -> Printf.sprintf "lane_re_%d" ((h * vw) + j))));
         Buffer.add_string
           buf
           (tr4_str
              ~qid:(Printf.sprintf "li%d_0" h)
              (Array.init vw (fun j -> Printf.sprintf "_bi%d_%d" h j))
              (Array.init vw (fun j -> Printf.sprintf "lane_im_%d" ((h * vw) + j))))
       done
     | E_zcol ->
       (* ── Column-run z load edge (tldb, the plain backward ingest): column
             c's R consecutive INTERLEAVED complexes at 2*R*(k+c), laid out by
             tld as leg-pair registers -- leg p's pair at doubles 2*R*k + 8p:
             [col k, col k+2] then [col k+1, col k+3]. Two loads + unpacklo/hi
             per leg give the ORDERED lanes k..k+3 back; no permute. ── *)
       Buffer.add_string buf "        /* Column-run z load edge (leg-pair unpack, no permute) */\n";
       for p = 0 to radix - 1 do
         (* the exact inverse of tld's store (Isa.zcol_deint: unpacklo/hi_pd at
            FP64, vshufps 0x88/0xDD at FP32) *)
         let lre, lim =
           Isa.zcol_deint isa (Printf.sprintf "_zl_%d" p) (Printf.sprintf "_zh_%d" p)
         in
         Buffer.add_string
           buf
           (Printf.sprintf
              "        %s\n        %s\n        %s\n        %s\n"
              (Isa.const_decl
                 isa
                 (Printf.sprintf "_zl_%d" p)
                 (Isa.loadu_pd isa (blk_addr "zin" 0 (2 * vw * p))))
              (Isa.const_decl
                 isa
                 (Printf.sprintf "_zh_%d" p)
                 (Isa.loadu_pd isa (blk_addr "zin" 0 ((2 * vw * p) + vw))))
              (Isa.const_decl isa (Printf.sprintf "lane_re_%d" p) lre)
              (Isa.const_decl isa (Printf.sprintf "lane_im_%d" p) lim))
       done
     | E_runs -> failwith "codelet_zsplit: E_runs is a store-only edge (t0tp)");
    (* per-slot output tag arrays (all edge shapes consume pairs) *)
    let re_tag = Array.make radix (-1)
    and im_tag = Array.make radix (-1) in
    List.iter
      (fun (lhs, (e : Ir.t)) ->
         match lhs with
         | Expr.Output (l, true) -> re_tag.(l) <- e.Ir.tag
         | Expr.Output (l, false) -> im_tag.(l) <- e.Ir.tag
         | _ -> failwith "codelet_zsplit: assign LHS is not Output")
      assigns;
    (* ── store edge, pre-rendered per unit (a slot, or a TR4 quad) and
          written after the body walk ── *)
    let store_hdr, (store_units : string array) =
      match k.out_edge with
      | E_planes s ->
        ( "        /* ZBlockSplit store edge */\n"
        , Array.init radix (fun leg ->
            Printf.sprintf
              "        %s;\n        %s;\n"
              (Isa.storeu_pd
                 isa
                 (leg_addr "zout" leg s 0)
                 (Printf.sprintf "t%d" re_tag.(leg)))
              (Isa.storeu_pd
                 isa
                 (leg_addr "zout" leg s vw)
                 (Printf.sprintf "t%d" im_tag.(leg)))) )
      | E_z s ->
        (* ── Z store edge (REINT): permute4x64 0xD8 each plane, then
              unpacklo/hi re-interleaves back to natural z. For the
              terminator this addressing (leg-major on OLs = N/R) IS the
              natural output. ── *)
        let unlo = Isa.intr isa "unpacklo_pd"
        and unhi = Isa.intr isa "unpackhi_pd" in
        let pair a b =
          if !zu_noperm || vw = 1
          then Printf.sprintf "%s(%s, %s)" unlo a b, Printf.sprintf "%s(%s, %s)" unhi a b
          else Isa.reint_ordered isa a b
        in
        ( "        /* Z store edge (REINT) */\n"
        , Array.init radix (fun leg ->
            Printf.sprintf
              "        %s\n        %s\n        %s;\n        %s;\n"
              (Isa.const_decl
                 isa
                 (Printf.sprintf "_pr_%d" leg)
                 (if !zu_noperm
                  then Printf.sprintf "t%d" re_tag.(leg)
                  else Isa.reint_pre isa (Printf.sprintf "t%d" re_tag.(leg))))
              (Isa.const_decl
                 isa
                 (Printf.sprintf "_qi_%d" leg)
                 (if !zu_noperm
                  then Printf.sprintf "t%d" im_tag.(leg)
                  else Isa.reint_pre isa (Printf.sprintf "t%d" im_tag.(leg))))
              (Isa.storeu_pd
                 ?mode:mode0
                 isa
                 (leg_addr "zout" leg s 0)
                 (if vw = 1
                  then Printf.sprintf "_pr_%d" leg
                  else fst (pair (Printf.sprintf "_pr_%d" leg) (Printf.sprintf "_qi_%d" leg))))
              (Isa.storeu_pd
                 ?mode:mode1
                 isa
                 (leg_addr "zout" leg s vw)
                 (if vw = 1
                  then Printf.sprintf "_qi_%d" leg
                  else snd (pair (Printf.sprintf "_pr_%d" leg) (Printf.sprintf "_qi_%d" leg))))) )
      | E_blocks ->
        (* ── Block store edge (TR4 back): leg-major result vectors
              transpose to column vectors, stored as each column's R/VW
              block halves (tldb's output side). Unit = one half h: its two
              TR4 networks + their 2·VW stores. ── *)
        let halves = radix / vw in
        ( "        /* Block store edge (TR4) */\n"
        , Array.init halves (fun h ->
            let slot j = (h * vw) + j in
            let sr =
              tr4_str
                ~qid:(Printf.sprintf "sr%d_0" h)
                (Array.init vw (fun j -> Printf.sprintf "t%d" re_tag.(slot j)))
                (Array.init vw (fun j -> Printf.sprintf "_cr%d_%d" h j))
            and si =
              tr4_str
                ~qid:(Printf.sprintf "si%d_0" h)
                (Array.init vw (fun j -> Printf.sprintf "t%d" im_tag.(slot j)))
                (Array.init vw (fun j -> Printf.sprintf "_ci%d_%d" h j))
            in
            let stores =
              String.concat
                ""
                (List.init vw (fun c ->
                   Printf.sprintf
                     "        %s;\n        %s;\n"
                     (Isa.storeu_pd
                        isa
                        (blk_addr "zout" c (h * 2 * vw))
                        (Printf.sprintf "_cr%d_%d" h c))
                     (Isa.storeu_pd
                        isa
                        (blk_addr "zout" c ((h * 2 * vw) + vw))
                        (Printf.sprintf "_ci%d_%d" h c))))
            in
            sr ^ si ^ stores) )
      | E_zcol ->
        (* ── Column-run z store edge (tld, the plain last, IN PLACE): the
              4 columns' span [2*R*k, 2*R*k + 8R) doubles is exactly what the
              E_blocks load edge read, so the stage is in place. Leg p's four
              column outputs leave as TWO interleaved registers by unpacklo/hi
              alone -- [col k, col k+2] at 2*R*k + 8p, [col k+1, col k+3] at
              +4 -- no permute; the lane order inside the span is part of the
              plan's permutation. Unit = one slot (leg), as E_z. ── *)
        ( "        /* Column-run z store edge (leg-pair unpack, in place, no permute) */\n"
        , Array.init radix (fun sl ->
            (* Isa.zcol_reint: unpacklo/hi_pd at FP64, unpacklo/hi_ps at FP32 (lo =
               columns {0,1,4,5}, hi = {2,3,6,7} of the 8-column span) *)
            let zlo, zhi =
              Isa.zcol_reint isa (Printf.sprintf "t%d" re_tag.(sl)) (Printf.sprintf "t%d" im_tag.(sl))
            in
            Printf.sprintf
              "        %s;\n        %s;\n"
              (Isa.storeu_pd isa (blk_addr "zout" 0 (2 * vw * sl)) zlo)
              (Isa.storeu_pd isa (blk_addr "zout" 0 ((2 * vw * sl) + vw)) zhi)) )
      | E_splanes s ->
        ( "        /* zturn-ts split-plane store edge */\n"
        , Array.init radix (fun leg ->
            Printf.sprintf
              "        %s;\n        %s;\n"
              (Isa.storeu_pd isa (sleg_addr "out_re" leg s) (Printf.sprintf "t%d" re_tag.(leg)))
              (Isa.storeu_pd isa (sleg_addr "out_im" leg s) (Printf.sprintf "t%d" im_tag.(leg)))) )
      | E_vplanes s ->
        ( "        /* zturn-ts lane-batched store edge */\n"
        , Array.init radix (fun leg ->
            Printf.sprintf
              "        %s;\n        %s;\n"
              (Isa.storeu_pd isa (vleg_addr "out_re" leg s) (Printf.sprintf "t%d" re_tag.(leg)))
              (Isa.storeu_pd isa (vleg_addr "out_im" leg s) (Printf.sprintf "t%d" im_tag.(leg)))) )
      | E_vplanes_ep s ->
        ( "        /* zturn-ts lane-major store edge (element pitch ep) */\n"
        , Array.init radix (fun leg ->
            Printf.sprintf
              "        %s;\n        %s;\n"
              (Isa.storeu_pd isa (vleg_addr_ep "out_re" leg s) (Printf.sprintf "t%d" re_tag.(leg)))
              (Isa.storeu_pd isa (vleg_addr_ep "out_im" leg s) (Printf.sprintf "t%d" im_tag.(leg)))) )
      | E_sruns ->
        (* ── zturn-ts ingest store (P_split): column c's R0 digits land
              contiguous at out_re / out_im[R0*rb[k+c] ..] — per quartet q of
              digits a TR4 per plane turns 4 digit vectors (over columns
              k..k+3) into 4 column vectors; the split twin of the turn
              lattice, 8 shuffles per plane per quartet ── *)
        let quartets = radix / vw in
        (* ONE run INDEX per column (scaled-index addressing off both plane
           bases), not two pointers: the ingest's loop body spilled 8 run
           pointers + 7 leg offsets to the stack (73 scalar insns per quad
           against IL's 10, measured 2026-11-04) *)
        ( "        /* zturn-ts run-contiguous store edge (TR4 per plane through rb[]) */\n"
          ^ String.concat
              ""
              (List.init vw (fun c ->
                 Printf.sprintf "        const size_t _rbi_%d = (size_t)%d * rb[k + %d];\n" c radix c))
        , Array.init quartets (fun q ->
            let slot j = (q * vw) + j in
            let sr =
              tr4_str
                ~qid:(Printf.sprintf "sr%d" q)
                (Array.init vw (fun j -> Printf.sprintf "t%d" re_tag.(slot j)))
                (Array.init vw (fun c -> Printf.sprintf "_cr%d_%d" q c))
            and si =
              tr4_str
                ~qid:(Printf.sprintf "si%d" q)
                (Array.init vw (fun j -> Printf.sprintf "t%d" im_tag.(slot j)))
                (Array.init vw (fun c -> Printf.sprintf "_ci%d_%d" q c))
            in
            let stores =
              String.concat
                ""
                (List.init vw (fun c ->
                   Printf.sprintf
                     "        %s;\n        %s;\n"
                     (Isa.storeu_pd
                        isa
                        (if q = 0
                         then Printf.sprintf "out_re[_rbi_%d]" c
                         else Printf.sprintf "out_re[_rbi_%d + %d]" c (q * vw))
                        (Printf.sprintf "_cr%d_%d" q c))
                     (Isa.storeu_pd
                        isa
                        (if q = 0
                         then Printf.sprintf "out_im[_rbi_%d]" c
                         else Printf.sprintf "out_im[_rbi_%d + %d]" c (q * vw))
                        (Printf.sprintf "_ci%d_%d" q c))))
            in
            sr ^ si ^ stores) )
      | E_bruns ->
        (* ── zturn-ts ingest store into the BLOCK plane: column c's run at
              plane complex R0*rb[k+c] = doubles 2*R0*rb[k+c]; quartet q's re
              vector at +8q, its im at +8q+4 (one 64-B block per quartet, the
              column's blocks adjacent) ── *)
        let quartets = radix / vw in
        ( "        /* zturn-ts block-run store edge (TR4 per plane through rb[]) */\n"
          ^ String.concat
              ""
              (List.init vw (fun c ->
                 if coltail = None
                 then Printf.sprintf "        const size_t _rbi_%d = (size_t)%d * rb[k + %d];\n" c (2 * radix) c
                 else
                   Printf.sprintf
                     "        const size_t _rbi_%d = _rem > %d ? (size_t)%d * rb[k + %d] : 0;\n"
                     c c (2 * radix) c))
        , Array.init quartets (fun q ->
            let slot j = (q * vw) + j in
            let sr =
              tr4_str
                ~qid:(Printf.sprintf "sr%d" q)
                (Array.init vw (fun j -> Printf.sprintf "t%d" re_tag.(slot j)))
                (Array.init vw (fun c -> Printf.sprintf "_cr%d_%d" q c))
            and si =
              tr4_str
                ~qid:(Printf.sprintf "si%d" q)
                (Array.init vw (fun j -> Printf.sprintf "t%d" im_tag.(slot j)))
                (Array.init vw (fun c -> Printf.sprintf "_ci%d_%d" q c))
            in
            let stores =
              String.concat
                ""
                (List.init vw (fun c ->
                   (fun st ->
                      if coltail = None
                      then st
                      else Printf.sprintf "        if (_rem > %d) {\n%s        }\n" c st)
                   @@ Printf.sprintf
                     "        %s;\n        %s;\n"
                     (Isa.storeu_pd
                        isa
                        (if q = 0
                         then Printf.sprintf "zout[_rbi_%d]" c
                         else Printf.sprintf "zout[_rbi_%d + %d]" c (2 * q * vw))
                        (Printf.sprintf "_cr%d_%d" q c))
                     (Isa.storeu_pd
                        isa
                        (Printf.sprintf "zout[_rbi_%d + %d]" c ((2 * q * vw) + vw))
                        (Printf.sprintf "_ci%d_%d" q c))))
            in
            sr ^ si ^ stores) )
      | E_vruns ->
        (* ── zturn-ts ingest store (P_vec): the column's R0 digits are R0
              consecutive vectors per plane at rb[k]*R0 — no turn ── *)
        ( Printf.sprintf
            "        /* zturn-ts lane-batched run store (rb[]) */\n        const size_t _rbi = (size_t)%d * rb[k];\n"
            (vw * radix)
        , Array.init radix (fun d ->
            Printf.sprintf
              "        %s;\n        %s;\n"
              (Isa.storeu_pd
                 isa
                 (if d = 0 then "out_re[_rbi]" else Printf.sprintf "out_re[_rbi + %d]" (vw * d))
                 (Printf.sprintf "t%d" re_tag.(d)))
              (Isa.storeu_pd
                 isa
                 (if d = 0 then "out_im[_rbi]" else Printf.sprintf "out_im[_rbi + %d]" (vw * d))
                 (Printf.sprintf "t%d" im_tag.(d)))) )
      | E_runs ->
        failwith "codelet_zsplit: E_runs is template-emitted (t0tp's turn lattice)"
    in
    (* ── SU-scheduled body. Defs in schedule order (first occurrence per
          tag); single-use tags render inline at their consumer. Twiddle
          loads render via the zsplit record mode. ── *)
    (* zturn-ts STORE ON COMPUTE (2026-11-04): a store unit is emitted the
       moment every tag it consumes has been rendered — a leg's pair for the
       plane edges, a quartet's eight for the turn edges — so the outputs
       stop piling up live until the body's end and the turn's shuffles
       spread through the arithmetic. The IL kinds keep the trailing edge
       (byte-identical corpus). *)
    let soc = k.plane <> P_block in
    let unit_tags : int list array =
      match k.out_edge with
      | E_planes _ | E_z _ | E_splanes _ | E_vplanes _ | E_vplanes_ep _ | E_zcol | E_vruns ->
        Array.init radix (fun leg -> [ re_tag.(leg); im_tag.(leg) ])
      | E_sruns | E_bruns | E_blocks ->
        Array.init (radix / vw) (fun q ->
          List.concat (List.init vw (fun j -> [ re_tag.((q * vw) + j); im_tag.((q * vw) + j) ])))
      | E_runs -> [||]
    in
    let unit_done = Array.make (Array.length store_units) false in
    let rendered : (int, unit) Hashtbl.t = Hashtbl.create 256 in
    let flush_ready () =
      Array.iteri
        (fun u tags ->
           if (not unit_done.(u)) && List.for_all (fun t -> Hashtbl.mem rendered t) tags
           then (
             unit_done.(u) <- true;
             Buffer.add_string buf store_units.(u)))
        unit_tags
    in
    if soc then Buffer.add_string buf store_hdr;
    Buffer.add_string buf "        /* SU-scheduled body (pipeline) */\n";
    Fun.protect
      ~finally:(fun () ->
        cfg := { !cfg with Emit_render.Cfg.tw = Emit_render.Cfg.Tw_default })
      (fun () ->
         cfg :=
           { !cfg with
             Emit_render.Cfg.tw =
               (if k.plane = P_vec
                then Emit_render.Cfg.Tw_zsplit_bcast (resolve_tw_off radix k.tw_off)
                else Emit_render.Cfg.Tw_zsplit (resolve_tw_off radix k.tw_off))
           ; Emit_render.Cfg.tw_vw = wide_vw
           };
         let seen : (int, unit) Hashtbl.t = Hashtbl.create 256 in
         List.iter
           (fun ((_ : Expr.elem_ref option), (e : Ir.t)) ->
              if
                (not (Hashtbl.mem seen e.Ir.tag))
                && not (Hashtbl.mem inline_set e.Ir.tag)
              then (
                Hashtbl.replace seen e.Ir.tag ();
                (* render_node_def embeds its own 8-space indent *)
                Buffer.add_string
                  buf
                  (Emit_render.render_node_def
                     ~sc
                     ~cfg:!cfg
                     ~isa
                     ~in_place:false
                     ~t1s:false
                     ~strided:true
                     ~inline_set:(Some inline_set)
                     e);
                Buffer.add_char buf '\n';
                Hashtbl.replace rendered e.Ir.tag ();
                if soc then flush_ready ()))
           scheduled);
    (* trailing store edge = the unit table in order (what store-on-compute left) *)
    if not soc then Buffer.add_string buf store_hdr;
    Array.iteri (fun u s -> if not unit_done.(u) then Buffer.add_string buf s) store_units;
    if blocked then Buffer.add_string buf "    }\n";
    Buffer.add_string buf "    }\n"
  in
  (* ── the shared 11-arg z ABI signature + computed (void) list ── *)
  let uses stride =
    let edge_uses = function
      | E_planes s | E_z s | E_splanes s | E_vplanes s | E_vplanes_ep s -> s = stride
      | E_blocks | E_runs | E_zcol | E_sruns | E_vruns | E_bruns -> false
    in
    edge_uses k.in_edge || edge_uses k.out_edge
  in
  let plain_voids =
    String.concat
      " "
      (List.map
         (fun p -> Printf.sprintf "(void)%s;" p)
         (List.concat
            [ ([ "zin_unused"; "zout_unused" ] @ if k.base = "t0tp" then [] else [ "tw_im" ])
            ; (if uses "Ls" then [] else [ "Ls" ])
            ; [ "Gs" ]
            ; (if uses "OLs" then [] else [ "OLs" ])
            ; [ "OGs" ]
            ; (if k.twiddled then [] else [ "tw_re" ])
            ]))
  in
  (* ── t0tp's turn lattice: CLOSED-FORM TEMPLATE (the tr4_str precedent —
        a body the col-loop IR cannot express). Every value in the 18-op
        lattice is an interleaved [re,im,re,im] 2-complex vector; the IR
        models re/im as separate slots per Output, and the cross-pair
        permute2f128 stores target two runs per iteration — no slot
        decomposition exists. Source order is LOAD-BEARING (commuted-twins
        proof, 18-p5 census, gcc ordering doctrine): loads; t0..t3; r; Y0,
        Y2, Y1, Y3 (Y2 BEFORE Y1); u0..u3; the two run bases; stores. ── *)
  let s0t_mask = if k.bwd then "_zs0t_pim" else "_zs0t_mim" in
  let emit_t0tp4_body () =
    let unlo = Isa.intr isa "unpacklo_pd"
    and unhi = Isa.intr isa "unpackhi_pd"
    and p2f = Isa.intr isa "permute2f128_pd" in
    let line s = Buffer.add_string buf ("        " ^ s ^ "\n") in
    let sline s = Buffer.add_string buf ("        " ^ s ^ ";\n") in
    Buffer.add_string buf "    for (size_t k = 0; k + 4 <= count; k += 4) {\n";
    List.iter
      (fun (p, plus, pos_a, pos_b) ->
         let v n = p ^ n in
         (* E_runs: the two columns' run bases, one scalar rb[] load each *)
         let st half off = Printf.sprintf "%s[%d]" (v half) off in
         Buffer.add_string
           buf
           (Printf.sprintf
              "        /* ---- half %s: columns %s, %s -> runs rb[%s], rb[%s] ---- */\n"
              (String.uppercase_ascii p)
              pos_a
              pos_b
              pos_a
              pos_b);
         for l = 0 to 3 do
           line
             (Isa.const_decl
                isa
                (v (string_of_int l))
                (Isa.loadu_pd isa (leg_addr "zin" l "Ls" plus)))
         done;
         line (Isa.const_decl isa (v "t0") (Isa.add_pd isa (v "0") (v "2")));
         line (Isa.const_decl isa (v "t1") (Isa.sub_pd isa (v "0") (v "2")));
         line (Isa.const_decl isa (v "t2") (Isa.add_pd isa (v "1") (v "3")));
         line (Isa.const_decl isa (v "t3") (Isa.sub_pd isa (v "1") (v "3")));
         line
           (Isa.const_decl
              isa
              (v "r")
              (Isa.xor_mask_pd isa (Isa.cflip_pd isa (v "t3")) s0t_mask));
         line (Isa.const_decl isa (v "Y0") (Isa.add_pd isa (v "t0") (v "t2")));
         line (Isa.const_decl isa (v "Y2") (Isa.sub_pd isa (v "t0") (v "t2")));
         line (Isa.const_decl isa (v "Y1") (Isa.add_pd isa (v "t1") (v "r")));
         line (Isa.const_decl isa (v "Y3") (Isa.sub_pd isa (v "t1") (v "r")));
         line
           (Isa.const_decl
              isa
              (v "u0")
              (Printf.sprintf "%s(%s, %s)" unlo (v "Y0") (v "Y1")));
         line
           (Isa.const_decl
              isa
              (v "u1")
              (Printf.sprintf "%s(%s, %s)" unhi (v "Y0") (v "Y1")));
         line
           (Isa.const_decl
              isa
              (v "u2")
              (Printf.sprintf "%s(%s, %s)" unlo (v "Y2") (v "Y3")));
         line
           (Isa.const_decl
              isa
              (v "u3")
              (Printf.sprintf "%s(%s, %s)" unhi (v "Y2") (v "Y3")));
         line
           (Printf.sprintf "%s * __restrict__ %s = zout + %d*rb[%s];" el (v "pl") (2 * radix) pos_a);
         line
           (Printf.sprintf "%s * __restrict__ %s = zout + %d*rb[%s];" el (v "ph") (2 * radix) pos_b);
         sline
           (Isa.storeu_pd
              isa
              (st "pl" 0)
              (Printf.sprintf "%s(%s, %s, 0x20)" p2f (v "u0") (v "u2")));
         sline
           (Isa.storeu_pd
              isa
              (st "pl" vw)
              (Printf.sprintf "%s(%s, %s, 0x20)" p2f (v "u1") (v "u3")));
         sline
           (Isa.storeu_pd
              isa
              (st "ph" 0)
              (Printf.sprintf "%s(%s, %s, 0x31)" p2f (v "u0") (v "u2")));
         sline
           (Isa.storeu_pd
              isa
              (st "ph" vw)
              (Printf.sprintf "%s(%s, %s, 0x31)" p2f (v "u1") (v "u3"))))
      [ "a", 0, "k", "k+1"; "b", vw, "k+2", "k+3" ];
    Buffer.add_string buf "    }\n"
  in
  let emit_t0tp8_body () =
    (* ── the ingest at RADIX 8: legs a0..a7 at stride Ls = N/8; the radix-8
          DIF as two radix-4 butterflies over b_m = a_m + a_{m+4} (even
          outputs) and c_m = (a_m - a_{m+4}) W8^m (odd outputs), the W8
          powers as the (-i) mask (x(-i) = cflip + sign) and ONE 1/sqrt2
          multiply; then the radix-4 turn lattice TWICE per half: digits
          0..3 to block 0 of the column's run, digits 4..7 to block 1.
          Output digit d = 2e (even) / 2e+1 (odd) with e the radix-4 output
          of the b / c butterfly. ── *)
    let unlo = Isa.intr isa "unpacklo_pd"
    and unhi = Isa.intr isa "unpackhi_pd"
    and p2f = Isa.intr isa "permute2f128_pd" in
    let line s = Buffer.add_string buf ("        " ^ s ^ "\n") in
    let sline s = Buffer.add_string buf ("        " ^ s ^ ";\n") in
    Buffer.add_string buf "    for (size_t k = 0; k + 4 <= count; k += 4) {\n";
    List.iter
      (fun (p, plus, pos_a, pos_b) ->
         let v n = p ^ n in
         let r4 (i0, i1, i2, i3) (o0, o1, o2, o3) =
           (* the radix-4 DIF butterfly in the lattice's source order *)
           line (Isa.const_decl isa (v (o0 ^ "t0")) (Isa.add_pd isa (v i0) (v i2)));
           line (Isa.const_decl isa (v (o0 ^ "t1")) (Isa.sub_pd isa (v i0) (v i2)));
           line (Isa.const_decl isa (v (o0 ^ "t2")) (Isa.add_pd isa (v i1) (v i3)));
           line (Isa.const_decl isa (v (o0 ^ "t3")) (Isa.sub_pd isa (v i1) (v i3)));
           line
             (Isa.const_decl
                isa
                (v (o0 ^ "r"))
                (Isa.xor_mask_pd isa (Isa.cflip_pd isa (v (o0 ^ "t3"))) s0t_mask));
           line (Isa.const_decl isa (v o0) (Isa.add_pd isa (v (o0 ^ "t0")) (v (o0 ^ "t2"))));
           line (Isa.const_decl isa (v o2) (Isa.sub_pd isa (v (o0 ^ "t0")) (v (o0 ^ "t2"))));
           line (Isa.const_decl isa (v o1) (Isa.add_pd isa (v (o0 ^ "t1")) (v (o0 ^ "r"))));
           line (Isa.const_decl isa (v o3) (Isa.sub_pd isa (v (o0 ^ "t1")) (v (o0 ^ "r"))))
         in
         (* E_runs: quartet q (digits 4q..4q+3) = block q of the column's run,
            doubles 2*R0*rb[c] + 8q (+0 re, +VW im) *)
         let st half off = Printf.sprintf "%s[%d]" (v half) off in
         let turn (ya, yb, yc, yd) qoff tag =
           line (Isa.const_decl isa (v (tag ^ "u0")) (Printf.sprintf "%s(%s, %s)" unlo (v ya) (v yb)));
           line (Isa.const_decl isa (v (tag ^ "u1")) (Printf.sprintf "%s(%s, %s)" unhi (v ya) (v yb)));
           line (Isa.const_decl isa (v (tag ^ "u2")) (Printf.sprintf "%s(%s, %s)" unlo (v yc) (v yd)));
           line (Isa.const_decl isa (v (tag ^ "u3")) (Printf.sprintf "%s(%s, %s)" unhi (v yc) (v yd)));
           sline (Isa.storeu_pd isa (st "pl" qoff)
                    (Printf.sprintf "%s(%s, %s, 0x20)" p2f (v (tag ^ "u0")) (v (tag ^ "u2"))));
           sline (Isa.storeu_pd isa (st "pl" (qoff + vw))
                    (Printf.sprintf "%s(%s, %s, 0x20)" p2f (v (tag ^ "u1")) (v (tag ^ "u3"))));
           sline (Isa.storeu_pd isa (st "ph" qoff)
                    (Printf.sprintf "%s(%s, %s, 0x31)" p2f (v (tag ^ "u0")) (v (tag ^ "u2"))));
           sline (Isa.storeu_pd isa (st "ph" (qoff + vw))
                    (Printf.sprintf "%s(%s, %s, 0x31)" p2f (v (tag ^ "u1")) (v (tag ^ "u3"))))
         in
         Buffer.add_string
           buf
           (Printf.sprintf
              "        /* ---- half %s: columns %s, %s -> runs rb[%s], rb[%s] (2 blocks each) ---- */\n"
              (String.uppercase_ascii p) pos_a pos_b pos_a pos_b);
         line
           (Printf.sprintf "%s * __restrict__ %s = zout + %d*rb[%s];" el (v "pl") (2 * radix) pos_a);
         line
           (Printf.sprintf "%s * __restrict__ %s = zout + %d*rb[%s];" el (v "ph") (2 * radix) pos_b);
         for l = 0 to 7 do
           line (Isa.const_decl isa (v (string_of_int l)) (Isa.loadu_pd isa (leg_addr "zin" l "Ls" plus)))
         done;
         (* b_m = a_m + a_{m+4}; c_m = (a_m - a_{m+4}) W8^m *)
         for m = 0 to 3 do
           line (Isa.const_decl isa (v ("b" ^ string_of_int m))
                   (Isa.add_pd isa (v (string_of_int m)) (v (string_of_int (m + 4)))));
           line (Isa.const_decl isa (v ("d" ^ string_of_int m))
                   (Isa.sub_pd isa (v (string_of_int m)) (v (string_of_int (m + 4)))))
         done;
         line (Isa.const_decl isa (v "c0") (v "d0"));
         line (Isa.const_decl isa (v "d1i") (Isa.xor_mask_pd isa (Isa.cflip_pd isa (v "d1")) s0t_mask));
         line (Isa.const_decl isa (v "c1") (Isa.mul_pd isa (Isa.add_pd isa (v "d1") (v "d1i")) "_zs0t_rh"));
         line (Isa.const_decl isa (v "c2") (Isa.xor_mask_pd isa (Isa.cflip_pd isa (v "d2")) s0t_mask));
         line (Isa.const_decl isa (v "d3i") (Isa.xor_mask_pd isa (Isa.cflip_pd isa (v "d3")) s0t_mask));
         line (Isa.const_decl isa (v "c3") (Isa.mul_pd isa (Isa.sub_pd isa (v "d3i") (v "d3")) "_zs0t_rh"));
         (* even digits Y0,Y2,Y4,Y6 = DFT4(b); odd digits Y1,Y3,Y5,Y7 = DFT4(c) *)
         r4 ("b0", "b1", "b2", "b3") ("E0", "E1", "E2", "E3");
         r4 ("c0", "c1", "c2", "c3") ("O0", "O1", "O2", "O3");
         (* digit d = 2e (E_e) / 2e+1 (O_e): quartet 0 = Y0..Y3 = E0,O0,E1,O1;
            quartet 1 = Y4..Y7 = E2,O2,E3,O3 *)
         turn ("E0", "O0", "E1", "O1") 0 "q0";
         turn ("E2", "O2", "E3", "O3") 8 "q1")
      [ "a", 0, "k", "k+1"; "b", vw, "k+2", "k+3" ];
    Buffer.add_string buf "    }\n"
  in
  (* t0tp at VW=8 (R0 = 8 by the law above): a zmm z-vector holds 4 columns
     of one leg; the radix-8 DIF runs on those interleaved vectors exactly as
     at VW=4 (width-agnostic Isa ops), and the TURN is one 8x8 transpose of
     the 8 digit vectors per half: T_2i = re of column i over digits 0..7,
     T_2i+1 = its im — column i's whole run is ONE 128-B block. Two halves
     (plus 0 / plus VW) = VW columns per iteration.
     THE COLUMN TAIL (FP64 AVX-512): the arithmetic's unit is one half = 4
     columns (a zmm holds 4 interleaved complex), and a column's run is one
     whole block whatever the column count, so count % VW is no law of the
     ingest: the 1..7 leftover columns run the same halves once more with
     k-masked loads (the c2c_il.ml tail's mask, 2 doubles a column: no read
     past a leg's end) and store only the valid columns' blocks. Bitwise the
     same per column: masking zeroes only the lanes of columns not stored. *)
  (* The fused drivers' bodies (body_only) carry no column tail: a fused cell is a
     power of two of 64 or more, so its count N / R0 is whole VW-column iterations
     and the tail could never run there; their code stays the main loop alone. *)
  let emit_t0tp8_vw8_body () =
    let line s = Buffer.add_string buf ("        " ^ s ^ "\n") in
    let sline s = Buffer.add_string buf ("        " ^ s ^ ";\n") in
    let tail = not (Isa.is_f32 isa) && not body_only in
    Buffer.add_string buf (Isa.shuffle_consts isa ~deint:false ~reint:false ~transpose:true);
    if tail
    then Buffer.add_string buf (Printf.sprintf "    size_t k = 0;\n    for (; k + %d <= count; k += %d) {\n" vw vw)
    else Buffer.add_string buf (Printf.sprintf "    for (size_t k = 0; k + %d <= count; k += %d) {\n" vw vw);
    let half ~(mask : string option) (p, plus, c0) =
         let v n = p ^ n in
         let ld addr =
           match mask with
           | None -> Isa.loadu_pd isa addr
           | Some m -> Printf.sprintf "_mm512_maskz_loadu_pd(%s, &%s)" m addr
         in
         let r4 (i0, i1, i2, i3) (o0, o1, o2, o3) =
           line (Isa.const_decl isa (v (o0 ^ "t0")) (Isa.add_pd isa (v i0) (v i2)));
           line (Isa.const_decl isa (v (o0 ^ "t1")) (Isa.sub_pd isa (v i0) (v i2)));
           line (Isa.const_decl isa (v (o0 ^ "t2")) (Isa.add_pd isa (v i1) (v i3)));
           line (Isa.const_decl isa (v (o0 ^ "t3")) (Isa.sub_pd isa (v i1) (v i3)));
           line
             (Isa.const_decl
                isa
                (v (o0 ^ "r"))
                (Isa.xor_mask_pd isa (Isa.cflip_pd isa (v (o0 ^ "t3"))) s0t_mask));
           line (Isa.const_decl isa (v o0) (Isa.add_pd isa (v (o0 ^ "t0")) (v (o0 ^ "t2"))));
           line (Isa.const_decl isa (v o2) (Isa.sub_pd isa (v (o0 ^ "t0")) (v (o0 ^ "t2"))));
           line (Isa.const_decl isa (v o1) (Isa.add_pd isa (v (o0 ^ "t1")) (v (o0 ^ "r"))));
           line (Isa.const_decl isa (v o3) (Isa.sub_pd isa (v (o0 ^ "t1")) (v (o0 ^ "r"))))
         in
         Buffer.add_string
           buf
           (Printf.sprintf "        /* ---- half %s: columns k+%d..k+%d -> runs rb[k+%d..k+%d] (1 block each)%s ---- */\n"
              (String.uppercase_ascii p) c0 (c0 + 3) c0 (c0 + 3)
              (if mask = None then "" else ", the valid ones of the tail"));
         for l = 0 to 7 do
           line (Isa.const_decl isa (v (string_of_int l)) (ld (leg_addr "zin" l "Ls" plus)))
         done;
         for m = 0 to 3 do
           line (Isa.const_decl isa (v ("b" ^ string_of_int m))
                   (Isa.add_pd isa (v (string_of_int m)) (v (string_of_int (m + 4)))));
           line (Isa.const_decl isa (v ("d" ^ string_of_int m))
                   (Isa.sub_pd isa (v (string_of_int m)) (v (string_of_int (m + 4)))))
         done;
         line (Isa.const_decl isa (v "c0") (v "d0"));
         line (Isa.const_decl isa (v "d1i") (Isa.xor_mask_pd isa (Isa.cflip_pd isa (v "d1")) s0t_mask));
         line (Isa.const_decl isa (v "c1") (Isa.mul_pd isa (Isa.add_pd isa (v "d1") (v "d1i")) "_zs0t_rh"));
         line (Isa.const_decl isa (v "c2") (Isa.xor_mask_pd isa (Isa.cflip_pd isa (v "d2")) s0t_mask));
         line (Isa.const_decl isa (v "d3i") (Isa.xor_mask_pd isa (Isa.cflip_pd isa (v "d3")) s0t_mask));
         line (Isa.const_decl isa (v "c3") (Isa.mul_pd isa (Isa.sub_pd isa (v "d3i") (v "d3")) "_zs0t_rh"));
         r4 ("b0", "b1", "b2", "b3") ("E0", "E1", "E2", "E3");
         r4 ("c0", "c1", "c2", "c3") ("O0", "O1", "O2", "O3");
         (* digits Y0..Y7 = E0,O0,E1,O1,E2,O2,E3,O3 -> the 8x8 turn *)
         Buffer.add_string
           buf
           (Isa.transpose isa ~qid:p
              (Array.map v [| "E0"; "O0"; "E1"; "O1"; "E2"; "O2"; "E3"; "O3" |])
              (Array.init 8 (fun j -> v (Printf.sprintf "T%d" j))));
         for i = 0 to 3 do
           if mask <> None then line (Printf.sprintf "if (_rem > %d) {" (c0 + i));
           line (Printf.sprintf "%s * __restrict__ %s = zout + %d*rb[k+%d];" el (v (Printf.sprintf "p%d" i)) (2 * radix) (c0 + i));
           sline (Isa.storeu_pd isa (Printf.sprintf "%s[0]" (v (Printf.sprintf "p%d" i))) (v (Printf.sprintf "T%d" (2 * i))));
           sline (Isa.storeu_pd isa (Printf.sprintf "%s[%d]" (v (Printf.sprintf "p%d" i)) vw) (v (Printf.sprintf "T%d" ((2 * i) + 1))));
           if mask <> None then line "}"
         done
    in
    List.iter (half ~mask:None) [ "a", 0, 0; "b", vw, vw / 2 ];
    Buffer.add_string buf "    }\n";
    if tail
    then begin
      Buffer.add_string
        buf
        "    if (k < count) {   /* THE COLUMN TAIL: 1..7 leftover columns, k-masked */\n\
        \        const size_t _rem = count - k;\n\
        \        const __mmask8 _tmA = _rem >= 4 ? (__mmask8)0xFF : (__mmask8)((1u << (2u * (unsigned)_rem)) - 1u);\n";
      half ~mask:(Some "_tmA") ("a", 0, 0);
      Buffer.add_string
        buf
        "        if (_rem > 4) {\n\
        \        const __mmask8 _tmB = (__mmask8)((1u << (2u * (unsigned)(_rem - 4))) - 1u);\n";
      half ~mask:(Some "_tmB") ("b", vw, vw / 2);
      Buffer.add_string buf "        }\n    }\n"
    end
  in
  (* t0tp at VW=16 (R0 = 16 by the law above; FP32 avx512, 2026-11-11): a zmm z-vector
     holds 8 columns of one leg as (re, im) pairs. The radix-16 DIF runs on those
     interleaved vectors: b_m = a_m + a_{m+8}, c_m = (a_m - a_{m+8}) W16^m, the even
     digits = DFT8(b), the odd digits = DFT8(c), each DFT8 the radix-8 form above
     (b', c' then two radix-4 butterflies). A rotation by W = cos - i sin is a cflip,
     one multiply and one FMA against a splat cos and a sign-patterned sin ([s, -s]
     forward, [-s, s] backward: the conjugate); a quarter turn that only feeds a sum and
     a difference is folded into them (cflip, then fmadd / fnmadd against the [1, -1]
     pattern), so the body holds no sign flip. The TURN is one 16 x 16 transpose of the
     16 digit vectors per half: T_2i = re of column i over digits 0..15, T_2i+1 its im
     -- column i's whole run is ONE [re x16][im x16] block (128 B). Two halves (plus 0 /
     plus VW) = VW columns per iteration: count % VW == 0. 16 legs + 16 digits live at
     most, on 32 registers: no spill by construction. *)
  let emit_t0tp16_vw16_body () =
    let line s = Buffer.add_string buf ("        " ^ s ^ "\n") in
    let sline s = Buffer.add_string buf ("        " ^ s ^ ";\n") in
    let cline s = Buffer.add_string buf ("    " ^ s ^ "\n") in
    let pi = 4.0 *. atan 1.0 in
    let sg0, sg1 = if k.bwd then -1.0, 1.0 else 1.0, -1.0 in
    let pat a b =
      (* the (a, b) pair pattern over the 8 complex of a zmm *)
      Printf.sprintf
        "_mm512_setr_ps(%s)"
        (String.concat ", " (List.init 16 (fun i -> Isa.flit isa (if i land 1 = 0 then a else b))))
    in
    (* cflip(x) * _zq = x(-i) forward, x(+i) backward *)
    cline (Isa.const_decl isa "_zq" (pat sg0 sg1));
    List.iter
      (fun m ->
         let th = 2.0 *. pi *. float_of_int m /. 16.0 in
         cline (Isa.const_decl isa (Printf.sprintf "_zc%d" m) (Isa.set1_pd_str isa (Isa.flit isa (cos th))));
         cline (Isa.const_decl isa (Printf.sprintf "_zs%d" m) (pat (sg0 *. sin th) (sg1 *. sin th))))
      [ 1; 2; 3; 5; 6; 7 ];
    Buffer.add_string buf (Printf.sprintf "    for (size_t k = 0; k + %d <= count; k += %d) {\n" vw vw);
    List.iter
      (fun (p, plus, c0) ->
         let v n = p ^ n in
         let d name e = line (Isa.const_decl isa (v name) e) in
         let add a b = Isa.add_pd isa (v a) (v b)
         and sub a b = Isa.sub_pd isa (v a) (v b) in
         (* dst = src W16^m *)
         let rot dst src m =
           d (dst ^ "f") (Isa.cflip_pd isa (v src));
           d dst
             (Isa.fmadd_pd isa (v (dst ^ "f")) (Printf.sprintf "_zs%d" m)
                (Isa.mul_pd isa (v src) (Printf.sprintf "_zc%d" m)))
         in
         (* x + q(-i) and x - q(-i), qf = the flipped q *)
         let qadd x qf = Isa.fmadd_pd isa (v qf) "_zq" (v x)
         and qsub x qf = Isa.fnmadd_pd isa (v qf) "_zq" (v x) in
         (* the radix-4 DIF butterfly; fold: i2 is a FLIPPED vector standing for i2(-i) *)
         let r4 ~fold (i0, i1, i2, i3) (o0, o1, o2, o3) =
           if fold
           then (
             d (o0 ^ "t0") (qadd i0 i2);
             d (o0 ^ "t1") (qsub i0 i2))
           else (
             d (o0 ^ "t0") (add i0 i2);
             d (o0 ^ "t1") (sub i0 i2));
           d (o0 ^ "t2") (add i1 i3);
           d (o0 ^ "t3") (sub i1 i3);
           d (o0 ^ "r") (Isa.cflip_pd isa (v (o0 ^ "t3")));
           d o0 (add (o0 ^ "t0") (o0 ^ "t2"));
           d o2 (sub (o0 ^ "t0") (o0 ^ "t2"));
           d o1 (qadd (o0 ^ "t1") (o0 ^ "r"));
           d o3 (qsub (o0 ^ "t1") (o0 ^ "r"))
         in
         (* o = DFT8(x): b'_m = x_m + x_{m+4}, c'_m = (x_m - x_{m+4}) W8^m; the even
            outputs = DFT4(b'), the odd = DFT4(c'). fold4: x.(4) is a FLIPPED vector
            standing for x_4(-i) (the odd branch's c_4 = d_4 W16^4) *)
         let dft8 ~fold4 tag (x : string array) (o : string array) =
           for m = 0 to 3 do
             let bb = Printf.sprintf "%sb%d" tag m
             and dd = Printf.sprintf "%sd%d" tag m in
             if fold4 && m = 0
             then (
               d bb (qadd x.(0) x.(4));
               d dd (qsub x.(0) x.(4)))
             else (
               d bb (add x.(m) x.(m + 4));
               d dd (sub x.(m) x.(m + 4)))
           done;
           rot (tag ^ "c1") (tag ^ "d1") 2;   (* W8^1 = W16^2 *)
           d (tag ^ "c2") (Isa.cflip_pd isa (v (tag ^ "d2")));   (* d'_2(-i), folded into the butterfly *)
           rot (tag ^ "c3") (tag ^ "d3") 6;   (* W8^3 = W16^6 *)
           r4 ~fold:false (tag ^ "b0", tag ^ "b1", tag ^ "b2", tag ^ "b3") (o.(0), o.(2), o.(4), o.(6));
           r4 ~fold:true (tag ^ "d0", tag ^ "c1", tag ^ "c2", tag ^ "c3") (o.(1), o.(3), o.(5), o.(7))
         in
         Buffer.add_string
           buf
           (Printf.sprintf
              "        /* ---- half %s: columns k+%d..k+%d -> runs rb[k+%d..k+%d] (1 block pair each) ---- */\n"
              (String.uppercase_ascii p) c0 (c0 + 7) c0 (c0 + 7));
         for l = 0 to 15 do
           d (string_of_int l) (Isa.loadu_pd isa (leg_addr "zin" l "Ls" plus))
         done;
         for m = 0 to 7 do
           d (Printf.sprintf "b%d" m) (add (string_of_int m) (string_of_int (m + 8)));
           d (Printf.sprintf "d%d" m) (sub (string_of_int m) (string_of_int (m + 8)))
         done;
         (* c_m = d_m W16^m: c_0 = d_0; c_4 = d_4(-i) stays flipped and is folded *)
         List.iter (fun m -> rot (Printf.sprintf "c%d" m) (Printf.sprintf "d%d" m) m) [ 1; 2; 3; 5; 6; 7 ];
         d "c4" (Isa.cflip_pd isa (v "d4"));
         dft8 ~fold4:false "e"
           (Array.init 8 (fun m -> Printf.sprintf "b%d" m))
           (Array.init 8 (fun e -> Printf.sprintf "B%d" e));
         dft8 ~fold4:true "o"
           (Array.init 8 (fun m -> if m = 0 then "d0" else Printf.sprintf "c%d" m))
           (Array.init 8 (fun e -> Printf.sprintf "C%d" e));
         (* digits Y_2e = B_e, Y_2e+1 = C_e -> the 16 x 16 turn *)
         Buffer.add_string
           buf
           (Isa.transpose isa ~qid:p
              (Array.init 16 (fun dg -> v (Printf.sprintf "%s%d" (if dg land 1 = 0 then "B" else "C") (dg / 2))))
              (Array.init 16 (fun j -> v (Printf.sprintf "T%d" j))));
         for i = 0 to 7 do
           line
             (Printf.sprintf "%s * __restrict__ %s = zout + %d*rb[k+%d];" el (v (Printf.sprintf "p%d" i)) (2 * radix) (c0 + i));
           sline (Isa.storeu_pd isa (Printf.sprintf "%s[0]" (v (Printf.sprintf "p%d" i))) (v (Printf.sprintf "T%d" (2 * i))));
           sline
             (Isa.storeu_pd isa (Printf.sprintf "%s[%d]" (v (Printf.sprintf "p%d" i)) vw) (v (Printf.sprintf "T%d" ((2 * i) + 1))))
         done)
      [ "a", 0, 0; "b", vw, vw / 2 ];
    Buffer.add_string buf "    }\n"
  in
  if k.base = "t0tp" && k.plane = P_block
  then (
    (* -- t0tp: the turn lattice as an always_inline BODY (the fused driver
          TU inlines it), stores through rb[]; the exported wrapper hands rb
          over from the tw_im slot (CONTRACT.md 7.1). -- *)
    let body_name = ztt_body_name ~fam:"z" ~base:"t0tp" ~radix ~bwd:k.bwd in
    body_start := Buffer.length buf;
    Buffer.add_string
      buf
      (Printf.sprintf
         "static __attribute__((always_inline)) inline void %s(\n\
         \    const %s * __restrict__ zin, %s * __restrict__ zout,\n\
         \    const size_t * __restrict__ rb, size_t Ls, size_t count)\n\
          {\n"
         body_name el el);
    if vw = 16 then emit_t0tp16_vw16_body ()
    else if vw = 8 then emit_t0tp8_vw8_body ()
    else if radix = 8 then emit_t0tp8_body () else emit_t0tp4_body ();
    Buffer.add_string buf "}\n\n";
    if not body_only
    then (
      (* M4 phase 3: the FROZEN z ABI from Abi.z11_signature; the DERIVED
         silencer list (plain_voids) stays this family's own. *)
      Buffer.add_string
        buf
        (Abi.z11_signature
           ~alias_tolerant:false
           ~elem:el
           ~symbol:fname
           ~target_attr:isa.Isa.target_attr
           ());
      Buffer.add_string buf (Printf.sprintf "    %s\n" plain_voids);
      Buffer.add_string
        buf
        (Printf.sprintf "    %s(zin, zout, (const size_t *)tw_im, Ls, count);\n}\n" body_name)))
  else (
    (* ── group-looped kinds: static always_inline body + thin group-loop
           wrapper. The body carries NO target attribute (always_inline
           requires the callee's target ⊆ caller's; it inlines into the
           attributed wrapper). ── *)
    let ts = k.plane <> P_block in
    let ztt = ts || List.mem k.base [ "tmg"; "tlf"; "tlfi"; "t0d"; "tmgd"; "tld" ] in
    let body_name =
      if ztt
      then ztt_body_name ~fam:k.fam ~base:k.base ~radix ~bwd:k.bwd
      else Printf.sprintf "_zsg%d%s_body" radix (if k.bwd then "b" else "f")
    in
    body_start := Buffer.length buf;
    (* zturn-ts pointer lists, derived from the edges: a true split plane is
       a pointer pair, the block plane one pointer (no __restrict__ anywhere:
       the mids run in place). Thunks: only the zturn-ts (ts) branches below
       read them; the ZTURN-T kinds with interleaved or column-run edges
       (tlf, tlfi, t0d, tld) share this group-looped path and have no such
       list (2026-11-06: an eager binding here refused their regeneration). *)
    let ts_in () =
      match k.in_edge with
      | E_splanes _ | E_vplanes _ | E_vplanes_ep _ -> "const double *in_re, const double *in_im"
      | E_planes _ -> "const double *zin"
      | _ -> failwith "codelet_zsplit: zturn-ts input edge"
    and ts_out () =
      match k.out_edge with
      | E_splanes _ | E_vplanes _ | E_vplanes_ep _ | E_sruns | E_vruns -> "double *out_re, double *out_im"
      | E_planes _ | E_bruns -> "double *zout"
      | _ -> failwith "codelet_zsplit: zturn-ts output edge"
    in
    let has_ep =
      (match k.in_edge with E_vplanes_ep _ -> true | _ -> false)
      || (match k.out_edge with E_vplanes_ep _ -> true | _ -> false)
    in
    if ts
    then
      Buffer.add_string
        buf
        (Printf.sprintf
           "static __attribute__((always_inline)) inline void %s(\n\
           \    %s, %s,\n\
           \    %s, size_t Ls, %s%ssize_t count)\n\
            {\n"
           body_name
           (ts_in ())
           (ts_out ())
           (if k.base = "t0tp" then "const size_t *rb" else "const double *tw_re")
           (if uses "OLs" then "size_t OLs, " else "")
           (if has_ep then "size_t ep, size_t nb, size_t gp, " else ""))
    else
    Buffer.add_string
      buf
      (Printf.sprintf
         "static __attribute__((always_inline)) inline void %s(\n\
         \    const %s *%szin, %s *%szout,\n\
         \    const %s *tw_re, size_t Ls, %ssize_t count)\n\
          {\n"
         body_name
         el
         (* 🔴 The ZTURN-T stages run IN PLACE: the executor and the fused
            drivers call them f(plane, 0, plane, 0, ...) -- the SAME pointer
            for input and output -- so they must not promise the compiler
            their planes are disjoint. The helper is ALWAYS_INLINE, so its
            qualifiers apply to the inlined code regardless of what the
            wrapper says: BOTH levels drop __restrict__. (Measured 2026-08-22
            on the in-place mids: fewer insns AND fewer spills without the
            qualifier — __restrict__ licensed hoisting every load above the
            stores.) *)
         (if ztt then " " else " __restrict__ ")
         el
         (if ztt then " " else " __restrict__ ")
         el
         (if uses "OLs" then "size_t OLs, " else ""));
    (* a twiddle-free group-looped body (tld/tldb) keeps the shared body
       signature; silence its unused stream pointer *)
    if (not k.twiddled) && not (ts && k.base = "t0tp") then Buffer.add_string buf "    (void)tw_re;\n";
    (* the blocked edges: the group loop in the column loop shadows the four
       pointers from these bases (cascade_z.ml emit_col_loop) *)
    if has_ep
    then
      Buffer.add_string
        buf
        "    const double *const in_re0 = in_re, *const in_im0 = in_im;\n\
        \    double *const out_re0 = out_re, *const out_im0 = out_im;\n";
    (let ordered = function E_z _ -> not k.lanes_u | _ -> false in
     (* the VW x VW turn (Isa.transpose): the block lattice, and the zturn-ts ingest's run
        stores (E_sruns / E_bruns); its 8-lane form reads two index vectors declared here
        (4 lanes declare nothing) *)
     let blocks = function E_blocks | E_sruns | E_bruns -> true | _ -> false in
     Buffer.add_string
       buf
       (Isa.shuffle_consts isa ~deint:(ordered k.in_edge) ~reint:(ordered k.out_edge)
          ~transpose:(blocks k.in_edge || blocks k.out_edge)));
    let dag = prepare () in
    (* P_vec: one column (vector) per iteration; the others VW columns *)
    let step = if k.plane = P_vec then 1 else vw in
    if split_coltail
    then (
      Buffer.add_string buf "    size_t k = 0;\n";
      emit_col_loop
        ~open_line:(Printf.sprintf "    for (; k + %d <= count; k += %d) {\n" vw vw)
        dag;
      emit_col_loop
        ~coltail:"_tm"
        ~open_line:
          "    if (k < count) {   /* THE COLUMN TAIL: 1..7 leftover columns, k-masked */\n\
          \        const size_t _rem = count - k;\n\
          \        const __mmask8 _tm = (__mmask8)((1u << (unsigned)_rem) - 1u);\n"
        dag)
    else if not k.narrow_arms
    then
      emit_col_loop
        ~open_line:
          (Printf.sprintf "    for (size_t k = 0; k + %d <= count; k += %d) {\n" step step)
        dag
    else (
      (* il_odd_count_tail.md §3 arms: function-scope k, the wide loop,
         then the SAME DAG at 2 columns (VEX-128) and at 1 column (scalar).
         A count below VW skips the wide loop at its condition (the §3
         low-trip bypass; there is no wide prologue to skip). *)
      Buffer.add_string buf "    size_t k = 0;\n";
      if vw = 8
      then (
        emit_col_loop
          ~open_line:(Printf.sprintf "    for (; k + %d <= count; k += %d) {\n" vw vw)
          dag;
        (* ONE masked zmm arm for the 1..VW-1 remainder: the z edge spans
           2*(count-k) doubles = lo vector bits 0..7, hi vector bits 8..; the
           records are per-group splats, loaded whole (never per column) *)
        emit_col_loop
          ~mode0:(Isa.LS_masked "_zm0")
          ~mode1:(Isa.LS_masked "_zm1")
          ~open_line:
            "    if (k < count) {   /* masked remainder: 1..7 columns */\n\
            \        const unsigned _zmb = (1u << (2u * (unsigned)(count - k))) - 1u;\n\
            \        const __mmask8 _zm0 = (__mmask8)_zmb, _zm1 = (__mmask8)(_zmb >> 8);\n"
          dag)
      else begin
      emit_col_loop
        ~open_line:(Printf.sprintf "    for (; k + %d <= count; k += %d) {\n" vw vw)
        dag;
      Buffer.add_string
        buf
        "    /* odd-count arms (il_odd_count_tail.md §3): 2 columns at VEX-128, then 1 \
         column scalar */\n";
      emit_col_loop
        ~nisa:Isa.sse2
        ~open_line:"    for (; k + 2 <= count; k += 2) {\n"
        dag;
      emit_col_loop ~nisa:Isa.scalar ~open_line:"    for (; k < count; ++k) {\n" dag end);
    Buffer.add_string buf "}\n\n";
    if (not body_only) && ts
    then begin
      (* zturn-ts exported stage kernel = the staged executor's form: the
         group loop over the plane pair; rb[] rides its own slot. The group
         pitch is R*Ls complexes = R*Ls doubles per plane (P_split) or
         VW*R*Ls (P_vec). *)
      (* group pitch in doubles per plane pointer: a true split plane R*Ls
         (P_split) or VW*R*Ls (P_vec); the block plane 2*R*Ls *)
      let sc = if k.plane = P_vec then vw else 1 in
      let in_ptrs, in_adv =
        match k.in_edge with
        | E_planes _ -> "zin", Printf.sprintf "zin + g * %d * Ls" (2 * radix)
        | E_vplanes_ep _ -> "in_re, in_im", Printf.sprintf "in_re + g * ep * %d * Ls, in_im + g * ep * %d * Ls" radix radix
        | _ -> "in_re, in_im", Printf.sprintf "in_re + g * %d * Ls, in_im + g * %d * Ls" (sc * radix) (sc * radix)
      and out_ptrs, out_adv =
        match k.out_edge with
        | E_planes _ | E_bruns -> "zout", Printf.sprintf "zout + g * %d * OLs" (2 * radix)
        | E_vplanes_ep _ -> "out_re, out_im", Printf.sprintf "out_re + g * ep * %d * OLs, out_im + g * ep * %d * OLs" radix radix
        | _ -> "out_re, out_im", Printf.sprintf "out_re + g * %d * OLs, out_im + g * %d * OLs" (sc * radix) (sc * radix)
      in
      Buffer.add_string
        buf
        (Printf.sprintf
           "__attribute__((target(\"%s\")))\n\
            void %s(\n\
           \    %s, %s,\n\
           \    const double *tw_re, const size_t *rb, size_t Ls, size_t Gs, size_t OLs, size_t count%s)\n\
            {\n"
           isa.Isa.target_attr
           fname
           (ts_in ())
           (ts_out ())
           (if has_ep then ", size_t ep, size_t nb, size_t gp" else ""));
      if k.base = "t0tp"
      then
        Buffer.add_string
          buf
          (Printf.sprintf
             "    (void)tw_re; (void)Gs; (void)OLs;\n    %s(%s, %s, rb, Ls, %scount);\n}\n"
             body_name
             in_ptrs
             out_ptrs
             (if has_ep then "ep, nb, gp, " else ""))
      else if k.base = "tlf" || k.base = "tlfi"
      then
        Buffer.add_string
          buf
          (Printf.sprintf
             "    (void)rb;\n\
             \    for (size_t g = 0; g < Gs; g++)\n\
             \        %s(%s, %s, tw_re, Ls, OLs, %scount);\n\
              }\n"
             body_name
             in_adv
             out_adv
             (if has_ep then "ep, nb, gp, " else ""))
      else
        (* the in-place mids: the group pitch on Ls for both sides *)
        Buffer.add_string
          buf
          (Printf.sprintf
             "    (void)rb; (void)OLs;\n\
             \    for (size_t g = 0; g < Gs; g++)\n\
             \        %s(%s, %s, tw_re, Ls, count);\n\
              }\n"
             body_name
             in_adv
             (let s = out_adv in
              (* the mids advance the output on Ls, not OLs *)
              let b = Buffer.create 64 in
              let n = String.length s in
              let i = ref 0 in
              while !i < n do
                if !i + 3 <= n && String.sub s !i 3 = "OLs"
                then (Buffer.add_string b "Ls"; i := !i + 3)
                else (Buffer.add_char b s.[!i]; incr i)
              done;
              Buffer.contents b))
    end
    else if not body_only
    then begin
      (* M4 phase 3: the driver wrapper's FROZEN z ABI also comes from
         Abi.z11_signature. *)
      Buffer.add_string
        buf
        (Abi.z11_signature
           ~alias_tolerant:ztt   (* the in-place stages: see the body header *)
           ~elem:el
           ~symbol:fname
           ~target_attr:isa.Isa.target_attr
           ());
      if k.base = "tlf" || k.base = "tlfi"
      then
        (* distinct in/out pointers: the plane is read at 2*R*Ls per group,
           the packed output written at 2*R*OLs; ONE stream for every group *)
        Buffer.add_string
          buf
          (Printf.sprintf
             "    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)OGs;\n\
             \    const %s *ip = zin;\n\
             \    %s *op = zout;\n\
             \    for (size_t g = 0; g < Gs; g++) {\n\
             \        %s(ip, op, tw_re, Ls, OLs, count);\n\
             \        ip += 2 * (size_t)%d * Ls;\n\
             \        op += 2 * (size_t)%d * OLs;\n\
             \    }\n\
              }\n"
             el
             el
             body_name
             radix
             radix)
      else if k.base = "t0d" || k.base = "tld"
      then
        (* the PLAIN boundary kinds: distinct in/out pointers (t0d reads the
           caller's z and writes the block-split working buffer; tld/tldb are in
           place when the caller passes one pointer). Gs groups; the group pitch
           is 2*R*Ls for t0d (its columns stride Ls, Gs = 1 at stage 0) and
           2*R*count for tld (a "column" is one R-run, count of them per group). *)
        Buffer.add_string
          buf
          (Printf.sprintf
             "    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)OLs; (void)OGs;\n\
             \    const %s *ip = zin;\n\
             \    %s *op = zout;\n\
             \    for (size_t g = 0; g < Gs; g++) {\n\
             \        %s(ip, op, tw_re, Ls, count);\n\
             \        ip += 2 * (size_t)%d * %s;\n\
             \        op += 2 * (size_t)%d * %s;\n\
             \    }\n\
              }\n"
             el
             el
             body_name
             radix
             (if k.base = "t0d" then "Ls" else "count")
             radix
             (if k.base = "t0d" then "Ls" else "count"))
      else
        (* the in-place mids (tmg/tmgd, msz): in place on zout (zin voided),
           bp += 2·R·Ls per group; the twiddle cursor bumps per group unless
           the kind's ONE stream serves every group *)
        Buffer.add_string
          buf
          (Printf.sprintf
             "    (void)zin; (void)zin_unused; (void)zout_unused; (void)tw_im;\n\
             \    (void)OLs; (void)OGs;\n\
             \    %s *bp = zout;\n\
             \    const %s *twg = tw_re;\n\
             \    for (size_t g = 0; g < Gs; g++) {\n\
             \        %s(bp, bp, twg, Ls, count);\n\
             \        bp += 2 * (size_t)%d * Ls;\n\
             %s\
             \    }\n\
              }\n"
             el
             el
             body_name
             radix
             (if k.tw_group_reset
              then "        /* ZTURN-T: the cursor RESETS per group (CONTRACT.md 3) */\n"
              else Printf.sprintf "        twg += %d;\n" ((radix - 1) * 2 * vw)))
    end);
  if body_only
  then Buffer.sub buf !body_start (Buffer.length buf - !body_start)
  else Buffer.contents buf
;;
