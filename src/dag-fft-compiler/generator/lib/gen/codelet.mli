(* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın *)
(* codelet.mli — M5.  THE WORD FOR THE THING WE COMPILE (§10.2).

   Constructors are exposed CONCRETELY (G9): the totality laws downstream
   (`recipes` at M10, the shape dispatch) rely on warning-8 exhaustiveness,
   which an abstract type would silently disable.

   ROUND-TRIP CONTRACT (M5 acceptance, bin_test/argv_roundtrip.ml):
   `to_argv (of_argv l) == l` VERBATIM — flag order included — for every
   live recorded argv line (1,183 provenance + 221 derive = 1,404/1,404).
   The 16 orphaned rfft/avx512_regen files are excluded: dead-era flag
   order, 0/16 in the gate, pool-sunset candidates. *)

type direction =
  | Fwd
  | Bwd

type tw_table =
  | Flat
  | Log3

type modifiers =
  { dir : direction
  ; dif : bool
  ; table : tw_table
  ; t1s : bool
  ; su : bool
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
  | Tw_group
  | Tw_pos
  | Post_tw
  | Tw_linear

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
  | Cil_row (* --cil-row: the 2D tier's batched ROW kernel, one row per iteration (c2c_il.ml emit_row, 2026-11-08) *)
  | Cil_rowswap (* --cil-rowswap: the row kernel with whole-vector loads and swaps, lanes = rows *)

type cil_turn =
  | Turnst
  | Turnst_gs

type zs_kind =
  | Msz
  | Mszb
  | Mszt
  | T0tp
  | T0tpb
  | Tmg
  | Tmgb
  | Tlf
  | Tlfb
  | Tlfi
  | Tlfib
  | T0d
  | Tmgd
  | Tld
  | Tldb
  | Ts0tp (* zturn-ts: the split library's ZTURN-T stage kernels (cascade_z.ml) *)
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
  | C2c_inplace_su of { il : il3 }
  | C2c_inplace_tw of { il : il3 }
  | C2c_oop of
      { load : oop_edge
      ; store : oop_edge
      ; tw : oop_tw option
      ; fuse : int option
      ; store_fused : bool
      ; strides : (int * int * int * int) option
      ; spec_named : bool
      ; il_in : sw3
      ; il_out : sw3
      }
  | R2cf
  | R2cb
  | Hc2hc of { ranged : bool }
  | Hc2c
  | Hc2c_nat of { ranged : bool }
  | R2c_term of
      { rt : bool
      ; k : int option
      }
  | R2c_term_ls of { r : int }
  | Trig of trig8
  | Strided of { il : [ `No | `In | `Out | `Out_nt ] }
  | Strided_r2c
  | N1_oop_strided
  | Cil of
      { form : cil_form
      ; tangent : bool (* --cil-tangent: tangent-scaled butterfly interior *)
      ; conj : bool (* --cil-conj: the cosine and sine parts (Cx_conj) *)
      ; lazy_ : bool (* --cil-lazy: the pending real scales (Cx_lazy) *)
      ; blocked : bool
      ; oddct : bool
      ; split : (int * int) option
      ; split3 : (int * int * int) option (* --cil-split3 A.B.C: the blocked column leaf's three-pass form *)
      ; turn : cil_turn option
      ; pre_tw : bool
      ; colstride : bool (* --cil-t2cs: the column-stride tail form of t2 *)
      ; gen2 : bool (* --cil-t2csg: t2cs with the generated twiddle stream *)
      ; grouploop : bool (* --cil-t2csgn: t2csg with the in-kernel group loop *)
      ; transposed : bool (* --cil-t2csgt / --cil-t2csgnt: the transposed backward tails *)
      ; herm : bool (* --cil-t2csgh / --cil-t2csght: the Hermitian edge (the real flat DIT's last stage) *)
      ; st128 : bool (* --cil-st128: the n1c column leaf's plane stores as two 128-bit halves (tag h) *)
      ; own : bool (* --cil-own: a rows kernel asks for the rows that an iteration stores *)
      ; rowloop : bool (* --cil-rowloop: the in-kernel row loop (2026-09-23) *)
      ; form_tag : bool
        (* --cil-form-tag: name the FORM in the emitted symbol, so a split /
           tangent / wing variant is distinguishable without a post-emit sed *)
      ; port : int
        (* --cil-port P (FP32 only, 2026-11-10): about P percent of the plain data
           add/sub rendered as fmadd(b, 1, a) / fnmadd(b, 1, a); 0 = absent from the argv *)
      }
  | Zsplit of { k : zs_kind }
  | Cil_k1 of
      { a : int (* --cil-k1 --cil-chain A:M (FP32): the fused K=1 kernel, N = A x M in one call *)
      ; m : int
      ; port : int (* --cil-port P, as on Cil *)
      ; plane : bool (* --cil-plane: the in-place form of a two-loop kernel (the tag's i) *)
      ; ymm : bool (* --cil-ymm: at avx512_f32, the 256-bit construction (the tag's y) *)
      ; rows : bool (* --cil-rowloop: over the `count` rows of a plane (the tag row<A>x<M>) *)
      }
  | K1_mono of
      { r1 : int option
      ; il : bool
      ; sw : bool
      }

type t =
  { radix : int
  ; isa : string option
  ; uarch : string option
  ; kind : kind
  ; mods : modifiers
  ; emit_c : bool
  }

exception Parse_error of string

(** Order-insensitive parse over the corpus flag surface.  [strict] (default
    true) raises [Parse_error] on an unknown flag; [~strict:false] skips
    unknown tokens — the Driver's mode, since gen_main's full CLI carries
    knobs orthogonal to the descriptor. Validates the measured invariants
    (in-place su (+) twiddled; hc2c-nat bwd <=> dif). *)
val of_argv : ?strict:bool -> string list -> t

(** The canonical per-kind flag sequence — reproduces recorded provenance
    lines verbatim.  provenance == coverage == regen recipe, one fact. *)
val to_argv : t -> string list

val validate : t -> t
