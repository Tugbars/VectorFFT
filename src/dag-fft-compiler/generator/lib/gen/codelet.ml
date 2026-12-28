(* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın *)
(* codelet.ml — M5 (generator_lib_architecture.md §10.2).  LAYER 4.
   THE WORD FOR THE THING WE COMPILE.

   Measured out of the corpus (X2, §22): every shipped codelet carries exactly
   ONE kind selector; global modifiers are FIVE fields; family-scoped
   modifiers live in the kind's payload record (the zs_kind pattern
   generalized).  `of_argv`/`to_argv` round-trip the 1,199 recorded
   provenance argv lines VERBATIM (flag order included) — the M5 acceptance
   (bin_test/argv_roundtrip.ml); a failure there is a red flag, not a
   formatting nit, because provenance == coverage == regen recipe is the
   design's one-fact rule.

   M5 scope: the descriptor + the round-trip + gen_main setting the config
   globals FROM it.  Symbol naming and recipes stay where they are until
   M8/M10. *)

type direction =
  | Fwd
  | Bwd

type tw_table =
  | Flat
  | Log3

(* the five GLOBAL modifiers — X2/OQ-2's measured answer *)
type modifiers =
  { dir : direction (* --bwd / --cil-bwd *)
  ; dif : bool (* --dif *)
  ; table : tw_table (* --log3 / --cil-log3 *)
  ; t1s : bool (* --t1s *)
  ; su : bool (* --su *)
  }

type il3 =
  [ `None
  | `In
  | `Out
  ]

type sw3 =
  [ `No
  | `Il
  | `Il_sw
  ]

type oop_edge =
  | UG
  | UL

type oop_tw =
  | Tw_group (* --twiddled *)
  | Tw_pos (* --twiddled-pos *)
  | Post_tw (* --post-tw *)
  | Tw_linear (* --oop-tw-linear *)

type trig8 =
  | Dct1
  | Dct2
  | Dct3
  | Dct4
  | Dst1
  | Dst2
  | Dst3
  | Dst4
  | Dht

type cil_form =
  | Cil_n1
  | Cil_n1c
  | Cil_t2c
  | Cil_n1t
  | Cil_t2
  | Cil_t2h (* --cil-t2h: the interleaved real pair's Hermitian top stage (real_il.ml) *)
  | Cil_t2m (* --cil-t2m: the real pair's top over the real leaf's half spectra *)
  | Cil_r2z (* --cil-r2z: the real pair's real leaf *)
  | Cil_rn1 (* --cil-rn1: the real MONO, the whole small real transform as one n1 body (c2c_il.ml RN1) *)
  | Cil_r1c (* --cil-r1c: the real FLAT leaf, real legs -> the digit runs (real_il.ml R1c) *)
  | Cil_r2zr (* --cil-r2zr: the real ROWS, the real leaf over row-major rows (real_il.ml R2zr) *)
  | Cil_row
    (* --cil-row: the batched ROW kernel of the 2D tier (c2c_il.ml emit_row, 2026-11-08): one row per
       iteration, a lane is a point, stage 1 across the registers, one turn per block, stage 2 across the
       block; --cil-split m1.p1 runs stage 1 through S[] (the tag rowb<m1><p1>). Radix a multiple of per^2. *)
  | Cil_rowswap
    (* --cil-rowswap: the row kernel with WHOLE-VECTOR LOADS AND SWAPS (lanes = rows, per rows per
       iteration) for the radixes the row form does not fit; raced at 256 bits on 2026-11-08 *)

type cil_turn =
  | Turnst
  | Turnst_gs

type zs_kind =
  | Msz (* il2p's odd mids: the split body between interleaved edges *)
  | Mszb
  | Mszt
  | T0tp (* ZTURN-T ingest / mid / last and their bwd twins (zturn_t_ship_plan.md) *)
  | T0tpb
  | Tmg
  | Tmgb
  | Tlf
  | Tlfb
  | Tlfi (* the IN-PLACE last: tlf + output-stream prefetch (2026-09-09) *)
  | Tlfib
  | T0d (* ZTURN-T PLAIN = the scrambled class (ztt_scrambled_design.md, 2026-09-13):
           ingest t0d, mid tmgd, last tld, backward ingest tldb *)
  | Tmgd
  | Tld
  | Tldb
  (* zturn-ts (2026-11-04): ZTURN-T's natural class on the SPLIT layout, the
     split library's own stage kernels (cascade_z.ml P_split / P_vec):
     ts* = K=1 true split planes at the edges, the block plane inside;
     tv* = lane-major K=VW (lane = transform). Kind string = flag suffix. *)
  | Ts0tp
  | Ts0tpb
  | Tsmg
  | Tsmgb
  | Tslf
  | Tslfb
  | Tslfi
  | Tslfib
  | Tv0tp
  | Tv0tpb
  | Tvmg
  | Tvmgb
  | Tvlf
  | Tvlfb
  | Tvlfi
  | Tvlfib

type kind =
  | C2c_inplace_su of { il : il3 } (* --in-place --su [--ip-il-*] *)
  | C2c_inplace_tw of { il : il3 } (* --twiddled --in-place *)
  | C2c_oop of
      { load : oop_edge
      ; store : oop_edge
      ; tw : oop_tw option
      ; fuse : int option (* --fuse N *)
      ; store_fused : bool (* --oop-store-fused *)
      ; strides : (int * int * int * int) option (* --oop-strides L,G,OL,OG *)
      ; spec_named : bool (* --oop-spec-named *)
      ; il_in : sw3 (* --oop-il-in[-sw] *)
      ; il_out : sw3 (* --oop-il-out[-sw] *)
      }
  | R2cf
  | R2cb
  | Hc2hc of { ranged : bool }
  | Hc2c
  | Hc2c_nat of { ranged : bool }
  | R2c_term of
      { rt : bool (* --r2c-term-rt *)
      ; k : int option (* --r2c-term-k N *)
      }
  | R2c_term_ls of { r : int } (* --r2c-term-ls --r2c-term-ls-r N *)
  | Trig of trig8
  | Strided of { il : [ `No | `In | `Out | `Out_nt ] }
  | Strided_r2c (* direction in mods *)
  | N1_oop_strided (* --oop-strided *)
  | Cil of
      { form : cil_form
      ; tangent : bool (* --cil-tangent: tangent-scaled butterfly interior *)
      ; conj : bool
        (* --cil-conj (2026-11-11): the DFT body as cosine and sine parts, the outputs made in
           conjugate pairs with one swap each (Cx_conj; tag conj) *)
      ; lazy_ : bool
        (* --cil-lazy (2026-11-11): the DFT body on lazy terms, a constant twiddle's real scale
           absorbed by the next FMA (Cx_lazy; tag lazy) *)
      ; blocked : bool (* --cil-blocked *)
      ; oddct : bool
        (* --cil-oddct: dft_small FACTORS an odd COMPOSITE radix (9->3x3,
           25->5x5, 27->3x9) instead of taking dft_cx_odd's direct O(n^2/2)
           form. Distinct from `blocked`, which also factors but parks the
           passes in a spill array -- that composite lost its race (+13.5%,
           the n1b E9 verdict) while the unspilled form wins 2.2-2.6x at
           R=25/27. Same factorization, different materialization. *)
      ; split : (int * int) option (* --cil-split A.B *)
      ; split3 : (int * int * int) option
        (* --cil-split3 A.B.C: the blocked n1c column leaf's THREE-pass form
           (pass 1 split in two, in place in the park) *)
      ; turn : cil_turn option
      ; pre_tw : bool (* --cil-pretw (bwd pre-twiddle) *)
      ; colstride : bool
        (* --cil-t2cs: the column-stride tail form of t2; --cil-n1ccs: the
           BATCHED n1c (2026-09-23) -- lane k = one whole transform at pitch
           Gs, two per vector (the 2D tier's batched row pass) *)
      ; gen2 : bool (* --cil-t2csg: t2cs with the generated twiddle stream *)
      ; grouploop : bool (* --cil-t2csgn: t2csg with the in-kernel group loop *)
      ; transposed : bool (* --cil-t2csgt / --cil-t2csgnt: the transposed backward tails *)
      ; herm : bool (* --cil-t2csgh / --cil-t2csght: the Hermitian edge (the real flat DIT's last stage) *)
      ; st128 : bool (* --cil-st128: the n1c column leaf's plane stores as two 128-bit halves (tag h) *)
      ; own : bool
        (* --cil-own: a rows kernel (r2zr) asks, at the top of an iteration of its main loop, for
           the lines of the rows that the iteration stores (real_il.ml own_rows) *)
      ; rowloop : bool
        (* --cil-rowloop (2026-09-23): the in-kernel ROW LOOP -- one call runs the
           stage over count/Ls rows (in pitch Gs, out pitch OGs); the 2D tier's
           batched two-pass rows *)
      ; form_tag : bool
        (* --cil-form-tag: name the FORM in the emitted symbol, so a split /
           tangent / wing variant is distinguishable without a post-emit sed *)
      ; port : int
        (* --cil-port P (FP32 only, 2026-11-10): about P percent of the plain data add/sub
           of the DFT body as fmadd(b, 1, a) / fnmadd(b, 1, a), bit-identical; 0 (every FP64
           cell, and the FP32 corpus) prints nothing, so no recorded argv changes *)
      }
  | Zsplit of { k : zs_kind } (* --zp-<kind> *)
  | Cil_k1 of
      { a : int
        (* --cil-k1 --cil-chain A:M (FP32, 2026-11-11): the fused K=1 kernel, the whole
           N = A x M transform in one call -- pass 1 = DFT_A across the legs, pass 2 = DFT_M
           (c2c_il.ml emit_k1_f32). The positional number is N. *)
      ; m : int
      ; port : int (* --cil-port P, as on Cil *)
      ; plane : bool
        (* --cil-plane: the in-place form of a two-loop kernel, its plane on its own stack (the
           tag's i) *)
      ; ymm : bool
        (* --cil-ymm: at avx512_f32, the 256-bit construction under that name (the tag's y) *)
      ; rows : bool
        (* --cil-rowloop: the same transform over the `count` rows of a plane, in pitch Gs, out
           pitch OGs (the tag row<A>x<M>): the row pass of a plane in one call *)
      }
  | K1_mono of
      { r1 : int option (* --k1-r1 N *)
      ; il : bool (* --k1-il *)
      ; sw : bool (* --k1-sw *)
      }
(* C2c_split.emit_k1_mono — the 6th emission entry point *)

type t =
  { radix : int
  ; isa : string option (* --isa I ; None on lines that never carried it *)
  ; uarch : string option (* --uarch U *)
  ; kind : kind
  ; mods : modifiers
  ; emit_c : bool (* --emit-c *)
  }

exception Parse_error of string

let fail fmt = Printf.ksprintf (fun s -> raise (Parse_error s)) fmt

(* ── the four measured invariants (§12.2) + the M3 layout laws ── *)
let validate (c : t) =
  (match c.kind with
   | C2c_inplace_su _ when not c.mods.su ->
     fail "in-place without --su must be --twiddled (su (+) twiddled, 648 files exact)"
   | C2c_inplace_tw _ when c.mods.su ->
     fail "--twiddled --in-place with --su violates su (+) twiddled"
   | Hc2c_nat _ ->
     let bwd = c.mods.dir = Bwd in
     if bwd <> c.mods.dif then fail "hc2c-nat: --bwd <=> --dif (measured invariant)"
   | _ -> ());
  (match c.kind with
   | Hc2hc { ranged = true } | Hc2c_nat { ranged = true } -> ()
   | _ when false -> ()
   | _ -> ());
  c
;;

let zs_name = function
  | Msz -> "msz"
  | Mszb -> "mszb"
  | Mszt -> "mszt"
  | T0tp -> "t0tp"
  | T0tpb -> "t0tpb"
  | Tmg -> "tmg"
  | Tmgb -> "tmgb"
  | Tlf -> "tlf"
  | Tlfb -> "tlfb"
  | Tlfi -> "tlfi"
  | Tlfib -> "tlfib"
  | T0d -> "t0d"
  | Tmgd -> "tmgd"
  | Tld -> "tld"
  | Tldb -> "tldb"
  | Ts0tp -> "ts0tp"
  | Ts0tpb -> "ts0tpb"
  | Tsmg -> "tsmg"
  | Tsmgb -> "tsmgb"
  | Tslf -> "tslf"
  | Tslfb -> "tslfb"
  | Tslfi -> "tslfi"
  | Tslfib -> "tslfib"
  | Tv0tp -> "tv0tp"
  | Tv0tpb -> "tv0tpb"
  | Tvmg -> "tvmg"
  | Tvmgb -> "tvmgb"
  | Tvlf -> "tvlf"
  | Tvlfb -> "tvlfb"
  | Tvlfi -> "tvlfi"
  | Tvlfib -> "tvlfib"
;;

let zs_of_name = function
  | "msz" -> Msz
  | "mszb" -> Mszb
  | "mszt" -> Mszt
  | "t0tp" -> T0tp
  | "t0tpb" -> T0tpb
  | "tmg" -> Tmg
  | "tmgb" -> Tmgb
  | "tlf" -> Tlf
  | "tlfb" -> Tlfb
  | "tlfi" -> Tlfi
  | "tlfib" -> Tlfib
  | "t0d" -> T0d
  | "tmgd" -> Tmgd
  | "tld" -> Tld
  | "tldb" -> Tldb
  | "ts0tp" -> Ts0tp
  | "ts0tpb" -> Ts0tpb
  | "tsmg" -> Tsmg
  | "tsmgb" -> Tsmgb
  | "tslf" -> Tslf
  | "tslfb" -> Tslfb
  | "tslfi" -> Tslfi
  | "tslfib" -> Tslfib
  | "tv0tp" -> Tv0tp
  | "tv0tpb" -> Tv0tpb
  | "tvmg" -> Tvmg
  | "tvmgb" -> Tvmgb
  | "tvlf" -> Tvlf
  | "tvlfb" -> Tvlfb
  | "tvlfi" -> Tvlfi
  | "tvlfib" -> Tvlfib
  | s -> fail "unknown zp kind %s" s
;;

let trig_name = function
  | Dct1 -> "dct1"
  | Dct2 -> "dct2"
  | Dct3 -> "dct3"
  | Dct4 -> "dct4"
  | Dst1 -> "dst1"
  | Dst2 -> "dst2"
  | Dst3 -> "dst3"
  | Dst4 -> "dst4"
  | Dht -> "dht"
;;

(* ── of_argv: strict over the corpus flag surface; ORDER-INSENSITIVE parse
   (to_argv owns the canonical order). *)
let of_argv ?(strict = true) (argv : string list) : t =
  let radix = ref 0
  and isa = ref None
  and uarch = ref None
  and emitc = ref false in
  let dir = ref Fwd
  and dif = ref false
  and table = ref Flat in
  let t1s = ref false
  and su = ref false in
  let sel : string list ref = ref [] in
  let push s = sel := s :: !sel in
  let ip_il = ref `None
  and str_il = ref `No in
  let oop_load = ref UG
  and oop_store = ref UG
  and oop_tw = ref None in
  let fuse = ref None
  and store_fused = ref false
  and strides = ref None in
  let spec_named = ref false in
  let oop_il_in = ref `No
  and oop_il_out = ref `No in
  (* ── CONFLICTING-FLAG DETECTION — the layout law, hoisted to the descriptor.
     Since M5 each IL axis is ONE three-way field, so a second, DISAGREEING
     flag was silently last-flag-wins: gen_radix emitted a codelet nobody
     asked for and stamped a provenance header naming BOTH flags.  Neither
     Layout's anti-hybrid law nor emit_body's strided guards could fire — the
     conflict was resolved away before either was consulted (layout_smoke.sh
     saw exactly this as 3 red negatives).  Repeating the SAME flag stays
     legal; only a genuine disagreement raises.  [name_of] renders whichever
     flag already claimed the axis, so the message names both sides. *)
  let excl r ~axis ~name_of ~v ~flag =
    if !r <> v
    then (
      match name_of !r with
      | "" -> ()
      | prev ->
        fail
          "%s and %s are mutually exclusive: the banned hybrid %s layout (a codelet \
           carries ONE plane)"
          prev
          flag
          axis);
    r := v
  in
  let set_ip_il v flag =
    excl
      ip_il
      ~axis:"in-place IL"
      ~name_of:(function
        | `In -> "--ip-il-in"
        | `Out -> "--ip-il-out"
        | `None -> "")
      ~v
      ~flag
  in
  let set_str_il v flag =
    excl
      str_il
      ~axis:"strided IL"
      ~name_of:(function
        | `In -> "--strided-il-in"
        | `Out -> "--strided-il-out"
        | `Out_nt -> "--strided-il-out-nt"
        | `No -> "")
      ~v
      ~flag
  in
  let set_oop_il_in v flag =
    excl
      oop_il_in
      ~axis:"oop IL-in"
      ~name_of:(function
        | `Il -> "--oop-il-in"
        | `Il_sw -> "--oop-il-in-sw"
        | `No -> "")
      ~v
      ~flag
  in
  let set_oop_il_out v flag =
    excl
      oop_il_out
      ~axis:"oop IL-out"
      ~name_of:(function
        | `Il -> "--oop-il-out"
        | `Il_sw -> "--oop-il-out-sw"
        | `No -> "")
      ~v
      ~flag
  in
  let ranged = ref false in
  let term_rt = ref false
  and term_k = ref None
  and term_ls_r = ref 0 in
  let cil_tangent = ref false
  and cil_conj = ref false
  and cil_lazy = ref false
  and cil_form_tag = ref false in
  let blocked = ref false
  and oddct = ref false
  and split = ref None
  and split3 = ref None
  and turn = ref None
  and pre_tw = ref false
  and colstride = ref false
  and gen2 = ref false
  and grouploop = ref false
  and transposed = ref false
  and herm = ref false
  and st128 = ref false
  and rowloop = ref false
  and own = ref false
  and port = ref 0 in
  let k1_r1 = ref None
  and k1_il = ref false
  and k1_sw = ref false in
  let k1_chain = ref None in
  let k1_plane = ref false
  and k1_ymm = ref false in
  let rec go = function
    | [] -> ()
    | n :: tl when !radix = 0 && int_of_string_opt n <> None ->
      radix := int_of_string n;
      go tl
    | "--emit-c" :: tl ->
      emitc := true;
      go tl
    | "--isa" :: v :: tl ->
      isa := Some v;
      go tl
    | "--uarch" :: v :: tl ->
      uarch := Some v;
      go tl
    | "--bwd" :: tl | "--cil-bwd" :: tl ->
      dir := Bwd;
      go tl
    | "--dif" :: tl ->
      dif := true;
      go tl
    | "--log3" :: tl | "--cil-log3" :: tl ->
      table := Log3;
      go tl
    | "--t1s" :: tl ->
      t1s := true;
      go tl
    | "--su" :: tl ->
      su := true;
      go tl
    | "--ranged" :: tl ->
      ranged := true;
      go tl
    | "--in-place" :: tl ->
      push "in-place";
      go tl
    | "--twiddled" :: tl ->
      push "twiddled";
      go tl
    | "--ip-il-in" :: tl ->
      set_ip_il `In "--ip-il-in";
      go tl
    | "--ip-il-out" :: tl ->
      set_ip_il `Out "--ip-il-out";
      go tl
    | "--oop" :: tl ->
      push "oop";
      go tl
    | "--oop-buffer-oop" :: tl -> go tl
    | "--oop-load" :: e :: tl ->
      oop_load := if e = "UL" then UL else UG;
      go tl
    | "--oop-store" :: e :: tl ->
      oop_store := if e = "UL" then UL else UG;
      go tl
    | "--twiddled-pos" :: tl ->
      oop_tw := Some Tw_pos;
      go tl
    | "--post-tw" :: tl ->
      oop_tw := Some Post_tw;
      go tl
    | "--oop-tw-linear" :: tl ->
      oop_tw := Some Tw_linear;
      go tl
    | "--fuse" :: v :: tl ->
      fuse := Some (int_of_string v);
      go tl
    | "--oop-store-fused" :: tl ->
      store_fused := true;
      go tl
    | "--oop-strides" :: v :: tl ->
      (match List.map int_of_string (String.split_on_char ',' v) with
       | [ a; b; c; d ] -> strides := Some (a, b, c, d)
       | _ -> fail "--oop-strides expects four ints");
      go tl
    | "--oop-spec-named" :: tl ->
      spec_named := true;
      go tl
    | "--oop-il-in" :: tl ->
      set_oop_il_in `Il "--oop-il-in";
      go tl
    | "--oop-il-in-sw" :: tl ->
      set_oop_il_in `Il_sw "--oop-il-in-sw";
      go tl
    | "--oop-il-out" :: tl ->
      set_oop_il_out `Il "--oop-il-out";
      go tl
    | "--oop-il-out-sw" :: tl ->
      set_oop_il_out `Il_sw "--oop-il-out-sw";
      go tl
    | "--r2cf" :: tl ->
      push "r2cf";
      go tl
    | "--r2cb" :: tl ->
      push "r2cb";
      go tl
    | "--hc2hc" :: tl ->
      push "hc2hc";
      go tl
    | "--hc2c" :: tl ->
      push "hc2c";
      go tl
    | "--hc2c-nat" :: tl ->
      push "hc2c-nat";
      go tl
    | "--r2c-term" :: tl ->
      push "r2c-term";
      go tl
    | "--r2c-term-rt" :: tl ->
      push "r2c-term";
      term_rt := true;
      go tl
    | "--r2c-term-k" :: v :: tl ->
      term_k := Some (int_of_string v);
      go tl
    | "--r2c-term-ls" :: tl ->
      push "r2c-term-ls";
      go tl
    | "--r2c-term-ls-r" :: v :: tl ->
      term_ls_r := int_of_string v;
      go tl
    | "--strided" :: tl ->
      push "strided";
      go tl
    | "--strided-il-in" :: tl ->
      set_str_il `In "--strided-il-in";
      go tl
    | "--strided-il-out" :: tl ->
      set_str_il `Out "--strided-il-out";
      go tl
    | "--strided-il-out-nt" :: tl ->
      set_str_il `Out_nt "--strided-il-out-nt";
      go tl
    | "--strided-r2c" :: tl ->
      push "strided-r2c";
      go tl
    | "--oop-strided" :: tl ->
      push "oop-strided";
      go tl
    | t :: tl
      when List.mem
             t
             [ "--dct1"
             ; "--dct2"
             ; "--dct3"
             ; "--dct4"
             ; "--dst1"
             ; "--dst2"
             ; "--dst3"
             ; "--dst4"
             ; "--dht"
             ] ->
      push (String.sub t 2 (String.length t - 2));
      go tl
    | t :: tl when List.mem t [ "--cil-n1"; "--cil-n1c"; "--cil-n1t"; "--cil-t2"; "--cil-t2c"; "--cil-t2h"; "--cil-t2m"; "--cil-r2z"; "--cil-rn1"; "--cil-r1c"; "--cil-r2zr"; "--cil-row"; "--cil-rowswap" ] ->
      push (String.sub t 2 (String.length t - 2));
      go tl
    | "--cil-t2cs" :: tl ->
      push "cil-t2";
      colstride := true;
      go tl
    | "--cil-rowloop" :: tl ->
      rowloop := true;
      go tl
    | "--cil-own" :: tl ->
      own := true;
      go tl
    | "--cil-n1ccs" :: tl ->
      (* n1c with column-stride addressing (2026-09-23): lane k = ONE WHOLE
         R-point transform at pitch Gs (a row of a plane, a transform of a
         batch), two per vector through the loadu2/storeu2 pairs the t2cs
         tails render. Call: fn(z, NULL, z, NULL, NULL, NULL, 1, pitch, 1,
         pitch, count). The batched row pass of the 2D interleaved tier. *)
      push "cil-n1c";
      colstride := true;
      go tl
    | "--cil-t2csg" :: tl ->
      push "cil-t2";
      colstride := true;
      gen2 := true;
      go tl
    | "--cil-t2csgn" :: tl ->
      push "cil-t2";
      colstride := true;
      gen2 := true;
      grouploop := true;
      go tl
    | "--cil-t2csgt" :: tl ->
      push "cil-t2";
      colstride := true;
      gen2 := true;
      transposed := true;
      go tl
    | "--cil-t2csgnt" :: tl ->
      push "cil-t2";
      colstride := true;
      gen2 := true;
      grouploop := true;
      transposed := true;
      go tl
    | "--cil-t2csgh" :: tl ->
      push "cil-t2";
      colstride := true;
      gen2 := true;
      grouploop := true;
      herm := true;
      go tl
    | "--cil-t2csght" :: tl ->
      push "cil-t2";
      colstride := true;
      gen2 := true;
      grouploop := true;
      transposed := true;
      herm := true;
      go tl
    | "--cil-t2cp" :: tl ->
      (* t2c + PRE-twiddle at fwd (2026-09-04): the canonical spelling of
         that cell — --cil-pretw stays the retired t2p flag. *)
      push "cil-t2c";
      pre_tw := true;
      go tl
    | "--cil-tangent" :: tl ->
      cil_tangent := true;
      go tl
    | "--cil-conj" :: tl ->
      cil_conj := true;
      go tl
    | "--cil-lazy" :: tl ->
      cil_lazy := true;
      go tl
    | "--cil-form-tag" :: tl ->
      cil_form_tag := true;
      go tl
    | "--cil-blocked" :: tl ->
      blocked := true;
      go tl
    | "--cil-st128" :: tl ->
      st128 := true;
      go tl
    | "--cil-port" :: v :: tl ->
      (match int_of_string_opt v with
       | Some p when p >= 0 && p <= 100 -> port := p
       | _ -> fail "--cil-port expects a percentage 0..100");
      go tl
    | "--cil-oddct" :: tl ->
      oddct := true;
      go tl
    | "--cil-split" :: v :: tl ->
      (match String.split_on_char '.' v with
       | [ a; b ] -> split := Some (int_of_string a, int_of_string b)
       | _ -> fail "--cil-split expects A.B");
      go tl
    | "--cil-split3" :: v :: tl ->
      (match String.split_on_char '.' v with
       | [ a; b; c ] -> split3 := Some (int_of_string a, int_of_string b, int_of_string c)
       | _ -> fail "--cil-split3 expects A.B.C");
      go tl
    | "--cil-turnst" :: tl ->
      turn := Some Turnst;
      go tl
    | "--cil-turnst-gs" :: tl ->
      turn := Some Turnst_gs;
      go tl
    | "--cil-pretw" :: tl ->
      pre_tw := true;
      go tl
    | "--cil-k1" :: tl ->
      push "cil-k1";
      go tl
    | "--cil-chain" :: v :: tl ->
      k1_chain := Some v;
      go tl
    | "--cil-plane" :: tl ->
      k1_plane := true;
      go tl
    | "--cil-ymm" :: tl ->
      k1_ymm := true;
      go tl
    | "--k1-mono" :: tl ->
      push "k1-mono";
      go tl
    | "--k1-r1" :: v :: tl ->
      k1_r1 := Some (int_of_string v);
      go tl
    | "--k1-il" :: tl ->
      k1_il := true;
      go tl
    | "--k1-sw" :: tl ->
      k1_sw := true;
      go tl
    | t :: tl when String.length t > 5 && String.sub t 0 5 = "--zp-" ->
      push ("zp:" ^ String.sub t 5 (String.length t - 5));
      go tl
    | t :: tl -> if strict then fail "unknown flag %s" t else go tl
  in
  go argv;
  let kind =
    match List.sort_uniq compare !sel with
    | [ "in-place" ] when !su -> C2c_inplace_su { il = !ip_il }
    | [ "in-place"; "twiddled" ] -> C2c_inplace_tw { il = !ip_il }
    | [ "oop" ] | [ "oop"; "twiddled" ] ->
      let tw =
        if !oop_tw <> None
        then !oop_tw
        else if List.mem "twiddled" !sel
        then Some Tw_group
        else None
      in
      C2c_oop
        { load = !oop_load
        ; store = !oop_store
        ; tw
        ; fuse = !fuse
        ; store_fused = !store_fused
        ; strides = !strides
        ; spec_named = !spec_named
        ; il_in = !oop_il_in
        ; il_out = !oop_il_out
        }
    | [ "r2cf" ] -> R2cf
    | [ "r2cb" ] -> R2cb
    | [ "hc2hc" ] -> Hc2hc { ranged = !ranged }
    | [ "hc2c" ] -> Hc2c
    | [ "hc2c-nat" ] -> Hc2c_nat { ranged = !ranged }
    | [ "r2c-term" ] -> R2c_term { rt = !term_rt; k = !term_k }
    | [ "r2c-term-ls" ] -> R2c_term_ls { r = !term_ls_r }
    | [ "strided" ] -> Strided { il = !str_il }
    | [ "strided"; "strided-r2c" ] | [ "strided-r2c" ] ->
      (* cross-family twin of the axis check above: --strided-r2c selects the
         Real plane, so an interleaved-complex plane cannot also be asked for.
         emit_body's guard for this (the strided arm) was equally unreachable. *)
      if !str_il <> `No
      then
        fail
          "--strided-il-in/out cannot combine with --strided-r2c: the banned hybrid (an \
           interleaved-complex plane and a real plane in one codelet)";
      Strided_r2c
    | [ "oop-strided" ] -> N1_oop_strided
    | [ t ]
      when List.mem
             t
             [ "dct1"; "dct2"; "dct3"; "dct4"; "dst1"; "dst2"; "dst3"; "dst4"; "dht" ] ->
      Trig
        (match t with
         | "dct1" -> Dct1
         | "dct2" -> Dct2
         | "dct3" -> Dct3
         | "dct4" -> Dct4
         | "dst1" -> Dst1
         | "dst2" -> Dst2
         | "dst3" -> Dst3
         | "dst4" -> Dst4
         | _ -> Dht)
    | [ t ] when List.mem t [ "cil-n1"; "cil-n1c"; "cil-n1t"; "cil-t2"; "cil-t2c"; "cil-t2h"; "cil-t2m"; "cil-r2z"; "cil-rn1"; "cil-r1c"; "cil-r2zr"; "cil-row"; "cil-rowswap" ] ->
      Cil
        { form =
            (if t = "cil-n1"
             then Cil_n1
             else if t = "cil-n1c"
             then Cil_n1c
             else if t = "cil-t2c"
             then Cil_t2c
             else if t = "cil-n1t"
             then Cil_n1t
             else if t = "cil-t2h"
             then Cil_t2h
             else if t = "cil-t2m"
             then Cil_t2m
             else if t = "cil-r2z"
             then Cil_r2z
             else if t = "cil-rn1"
             then Cil_rn1
             else if t = "cil-r1c"
             then Cil_r1c
             else if t = "cil-r2zr"
             then Cil_r2zr
             else if t = "cil-row"
             then Cil_row
             else if t = "cil-rowswap"
             then Cil_rowswap
             else Cil_t2)
        ; tangent = !cil_tangent
        ; conj = !cil_conj
        ; lazy_ = !cil_lazy
        ; blocked = !blocked
        ; oddct = !oddct
        ; split = !split
        ; split3 = !split3
        ; turn = !turn
        ; pre_tw = !pre_tw
        ; colstride = !colstride
        ; gen2 = !gen2
        ; grouploop = !grouploop
        ; transposed = !transposed
        ; herm = !herm
        ; st128 = !st128
        ; rowloop = !rowloop
        ; own = !own
        ; form_tag = !cil_form_tag
        ; port = !port
        }
    | [ "cil-k1" ] ->
      (* one factor per pass: the form the FP32 fused kernel takes (the FP64 emitter's dotted
         chains have no corpus cell) *)
      (match !k1_chain with
       | None -> fail "--cil-k1 requires --cil-chain A:M"
       | Some v ->
         (match List.map int_of_string_opt (String.split_on_char ':' v) with
          | [ Some a; Some m ] when a * m = !radix ->
            Cil_k1 { a; m; port = !port; plane = !k1_plane; ymm = !k1_ymm; rows = !rowloop }
          | _ -> fail "--cil-k1 expects --cil-chain A:M with A x M = N (one factor per pass)"))
    | [ "k1-mono" ] -> K1_mono { r1 = !k1_r1; il = !k1_il; sw = !k1_sw }
    | [ t ] when String.length t > 3 && String.sub t 0 3 = "zp:" ->
      Zsplit { k = zs_of_name (String.sub t 3 (String.length t - 3)) }
    | sels -> fail "selector set: %s" (String.concat "+" sels)
  in
  validate
    { radix = !radix
    ; isa = !isa
    ; uarch = !uarch
    ; kind
    ; mods = { dir = !dir; dif = !dif; table = !table; t1s = !t1s; su = !su }
    ; emit_c = !emitc
    }
;;

(* ── to_argv: the CANONICAL per-kind flag sequence, INCLUDING where --isa,
   --su and --emit-c sit — read off the recorded corpus lines (surprises the
   harness surfaced: --isa is MID-sequence for most families; the in-place
   family puts it before its modifiers; r2c-term-ls puts it AFTER --emit-c).
   Any change here must come from a round-trip failure, never taste. *)
let to_argv (c : t) : string list =
  let m = c.mods in
  let g cond flag = if cond then [ flag ] else [] in
  let isa =
    match c.isa with
    | None -> []
    | Some i -> [ "--isa"; i ]
  in
  let uarch =
    match c.uarch with
    | None -> []
    | Some u -> [ "--uarch"; u ]
  in
  let emitc = g c.emit_c "--emit-c" in
  let n = [ string_of_int c.radix ] in
  match c.kind with
  | C2c_inplace_su { il } ->
    n
    @ [ "--in-place" ]
    @ isa
    @ [ "--su" ]
    @ (match il with
       | `None -> []
       | `In -> [ "--ip-il-in" ]
       | `Out -> [ "--ip-il-out" ])
    @ g (m.dir = Bwd) "--bwd"
    @ emitc
  | C2c_inplace_tw { il } ->
    n
    @ [ "--twiddled"; "--in-place" ]
    @ isa
    @ (match il with
       | `None -> []
       | `In -> [ "--ip-il-in" ]
       | `Out -> [ "--ip-il-out" ])
    @ g m.t1s "--t1s"
    @ g m.dif "--dif"
    @ g (m.dir = Bwd) "--bwd"
    @ g (m.table = Log3) "--log3"
    @ emitc
  | C2c_oop { load; store; tw; fuse; store_fused; strides; spec_named; il_in; il_out } ->
    let edge = function
      | UG -> "UG"
      | UL -> "UL"
    in
    n
    @ (if tw = Some Post_tw then [ "--twiddled"; "--post-tw" ] else [])
    @ [ "--oop"; "--oop-buffer-oop"; "--oop-load"; edge load; "--oop-store"; edge store ]
    @ (match il_in with
       | `No -> []
       | `Il -> [ "--oop-il-in" ]
       | `Il_sw -> [ "--oop-il-in-sw" ])
    @ (match il_out with
       | `No -> []
       | `Il -> [ "--oop-il-out" ]
       | `Il_sw -> [ "--oop-il-out-sw" ])
    @ isa
    @ (match fuse with
       | None -> []
       | Some k -> [ "--fuse"; string_of_int k ])
    @ g store_fused "--oop-store-fused"
    (* --log3 HUGS its twiddle token (corpus: "--twiddled --log3 --oop-strides"
        for the group form; "--twiddled-pos --log3" for the positional form) *)
    @ (if tw = Some Tw_group then [ "--twiddled" ] @ g (m.table = Log3) "--log3" else [])
    @ (match strides with
       | None -> []
       | Some (a, b, cc, d) -> [ "--oop-strides"; Printf.sprintf "%d,%d,%d,%d" a b cc d ])
    @ g (tw = Some Tw_pos) "--twiddled-pos"
    @ (if tw = Some Tw_linear then [ "--twiddled"; "--oop-tw-linear" ] else [])
    @ g (m.table = Log3 && tw <> Some Tw_group) "--log3"
    @ g spec_named "--oop-spec-named"
    @ g (m.dir = Bwd) "--bwd"
    @ emitc
  | R2cf -> n @ [ "--r2cf" ] @ isa @ g m.su "--su" @ emitc
  | R2cb -> n @ [ "--r2cb" ] @ isa @ g m.su "--su" @ emitc
  | Hc2hc { ranged } ->
    n
    @ [ "--hc2hc" ]
    @ g m.dif "--dif"
    @ g (m.dir = Bwd) "--bwd"
    @ g (m.table = Log3) "--log3"
    @ g ranged "--ranged"
    @ g m.t1s "--t1s"
    @ isa
    @ g m.su "--su"
    @ emitc
  | Hc2c -> n @ [ "--hc2c" ] @ g m.t1s "--t1s" @ isa @ g m.su "--su" @ emitc
  | Hc2c_nat { ranged } ->
    n
    @ [ "--hc2c-nat" ]
    @ g (m.dir = Bwd) "--bwd"
    @ g m.dif "--dif"
    @ g (m.table = Log3) "--log3"
    @ g ranged "--ranged"
    @ g m.t1s "--t1s"
    @ isa
    @ g m.su "--su"
    @ emitc
  | R2c_term { rt; k } ->
    n
    @ (if rt then [ "--r2c-term-rt" ] else [ "--r2c-term" ])
    @ (match k with
       | None -> []
       | Some v -> [ "--r2c-term-k"; string_of_int v ])
    @ isa
    @ emitc
  | R2c_term_ls { r } ->
    (* the ONE family that records --isa AFTER --emit-c *)
    n @ [ "--r2c-term-ls"; "--r2c-term-ls-r"; string_of_int r ] @ emitc @ isa
  | Trig k -> n @ [ "--" ^ trig_name k ] @ isa @ g m.su "--su" @ emitc
  | Strided { il } ->
    n
    @ [ "--strided" ]
    @ (match il with
       | `No -> []
       | `In -> [ "--strided-il-in" ]
       | `Out -> [ "--strided-il-out" ]
       | `Out_nt -> [ "--strided-il-out-nt" ])
    @ isa
    @ g (m.dir = Bwd) "--bwd"
    @ emitc
  | Strided_r2c -> n @ [ "--strided-r2c" ] @ g (m.dir = Bwd) "--bwd" @ isa @ emitc
  | N1_oop_strided -> n @ [ "--oop-strided" ] @ isa @ emitc
  | Cil { form; tangent; conj; lazy_; blocked; oddct; split; split3; turn; pre_tw; colstride; gen2; grouploop; transposed; herm; st128; rowloop; own; form_tag; port } ->
    n
    @ [ (match form with
         | Cil_n1 -> "--cil-n1"
         | Cil_n1c -> if colstride then "--cil-n1ccs" else "--cil-n1c"
         | Cil_t2c -> if pre_tw then "--cil-t2cp" else "--cil-t2c"
         | Cil_n1t -> "--cil-n1t"
         | Cil_t2h -> "--cil-t2h"
         | Cil_t2m -> "--cil-t2m"
         | Cil_r2z -> "--cil-r2z"
         | Cil_rn1 -> "--cil-rn1"
         | Cil_r1c -> "--cil-r1c"
         | Cil_r2zr -> "--cil-r2zr"
         | Cil_row -> "--cil-row"
         | Cil_rowswap -> "--cil-rowswap"
         | Cil_t2 ->
           if grouploop && herm
           then (if transposed then "--cil-t2csght" else "--cil-t2csgh")
           else if grouploop
           then (if transposed then "--cil-t2csgnt" else "--cil-t2csgn")
           else if gen2
           then (if transposed then "--cil-t2csgt" else "--cil-t2csg")
           else if colstride
           then "--cil-t2cs"
           else "--cil-t2")
      ]
    @ g tangent "--cil-tangent"
    @ g conj "--cil-conj"
    @ g lazy_ "--cil-lazy"
    @ g rowloop "--cil-rowloop"
    @ g blocked "--cil-blocked"
    @ g oddct "--cil-oddct"
    @ (match split with
       | None -> []
       | Some (a, b) -> [ "--cil-split"; Printf.sprintf "%d.%d" a b ])
    @ (match split3 with
       | None -> []
       | Some (a, b, c) -> [ "--cil-split3"; Printf.sprintf "%d.%d.%d" a b c ])
    @ g own "--cil-own"
    @ (match turn with
       | None -> []
       | Some Turnst -> [ "--cil-turnst" ]
       | Some Turnst_gs -> [ "--cil-turnst-gs" ])
    @ g (m.table = Log3) "--cil-log3"
    @ g (pre_tw && form <> Cil_t2c) "--cil-pretw"
    @ g form_tag "--cil-form-tag"
    @ g st128 "--cil-st128"
    @ (if port <> 0 then [ "--cil-port"; string_of_int port ] else [])
    @ g (m.dir = Bwd) "--cil-bwd"
    @ isa
    @ uarch
    @ emitc
  | Zsplit { k } ->
    n
    @ [ "--zp-" ^ zs_name k ]
    @ isa
    @ uarch
    @ emitc
  | Cil_k1 { a; m = mm; port; plane; ymm; rows } ->
    n
    @ [ "--cil-k1"; "--cil-chain"; Printf.sprintf "%d:%d" a mm ]
    @ g plane "--cil-plane"
    @ g ymm "--cil-ymm"
    @ g rows "--cil-rowloop"
    @ (if port <> 0 then [ "--cil-port"; string_of_int port ] else [])
    @ g (m.dir = Bwd) "--cil-bwd"
    @ isa
    @ uarch
    @ emitc
  | K1_mono { r1; il; sw } ->
    n
    @ [ "--k1-mono" ]
    @ (match r1 with
       | None -> []
       | Some v -> [ "--k1-r1"; string_of_int v ])
    @ g il "--k1-il"
    @ g sw "--k1-sw"
    @ isa
    @ emitc
;;
