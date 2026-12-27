(* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın *)
(* zcp_stage.ml - the stage kernels of ZCP: ZTURN-T for powers of two, with
 * conjugate pairs of twiddles. AVX2, for doubles and for floats (Zcp_ir.target).
 *
 * THE PAIRS. The input is taken in signed digits: a digit of radix R lies in
 * -(R/2 - 1) .. R/2 and not in 0 .. R - 1. Leg R - k of a stage then belongs to the
 * digit -k, and its twiddle is the conjugate of leg k's. With W = c + i t:
 *
 *   a W + b conj(W) = c ((a + b) + i (t/c) (a - b))
 *   a W - b conj(W) = c ((a - b) + i (t/c) (a + b))
 *
 * The two legs cost 4 additions and 4 fused operations, and the factor c goes into the
 * next butterfly, which multiplies by a constant there anyway. A leg with a twiddle of
 * its own costs 2 multiplications and 2 fused operations, all on the ports of the
 * multipliers; the additions of a pair run on the other ones.
 *
 * THE PLANE. Between the stages 4 complex values stand in one line of 64 bytes: their
 * real parts and then their imaginary parts, in the order 0, 2, 1, 3. The first stage
 * makes this order and the last stage undoes it with shuffles within the 16-byte lanes.
 * Of floats a line holds 8 complex values, in the order 0, 1, 4, 5, 2, 3, 6, 7, for the
 * same reason. With AVX-512 a line has 128 bytes, a vector of 8 real parts and one of
 * imaginary parts, in the order 0, 4, 1, 5, 2, 6, 3, 7.
 *
 * THE BACKWARD TRANSFORM is the forward one with the real and the imaginary parts
 * exchanged at both ends. The first and the last stage do the exchange in their stores,
 * at no cost, so the stages between them, and the twiddle table, serve both directions.
 *
 * All strides and distances are in bytes. *)

open Zcp_ir

type direction =
  | Forward
  | Backward

let word = function
  | Forward -> "fwd"
  | Backward -> "bwd"
;;

(* --- butterflies on (real, imaginary) pairs -------------------------------------
 * Every step is a binding of its own: the order of the bindings is the order of the
 * list, to which Zcp_orders refers. *)

(* a + b and a - b *)
let plain d (a0, a1) (b0, b1) =
  let p0 = add d a0 b0 in
  let p1 = add d a1 b1 in
  let q0 = sub d a0 b0 in
  let q1 = sub d a1 b1 in
  (p0, p1), (q0, q1)
;;

(* a - i b and a + i b *)
let plain_minus_i d (a0, a1) (b0, b1) =
  let p0 = add d a0 b1 in
  let p1 = sub d a1 b0 in
  let q0 = sub d a0 b1 in
  let q1 = add d a1 b0 in
  (p0, p1), (q0, q1)
;;

(* (a W + b conj W) / c and (a W - b conj W) / c, with W = c + i t and ratio = t / c *)
let conjugate_pair d (a0, a1) (b0, b1) ratio =
  let p0 = add d a0 b0 in
  let p1 = add d a1 b1 in
  let q0 = sub d a0 b0 in
  let q1 = sub d a1 b1 in
  let s0 = fnma d ratio q1 p0 in
  let s1 = fma d ratio q0 p1 in
  let d0 = fnma d ratio p1 q0 in
  let d1 = fma d ratio p0 q1 in
  (s0, s1), (d0, d1)
;;

(* u + x W, and u - x W with its sign changed. [chained]: the second value from the
   first, 2 u - (u + x W), which overwrites no value that is still needed. *)
let middle_leg ~chained d (u0, u1) (x0, x1) (c, t) =
  if chained
  then (
    let two = const d "K_two" (all_lanes 2.) in
    let r0 = fma d x0 c u0 in
    let r = fnma d x1 t r0 in
    let i0 = fma d x1 c u1 in
    let i = fma d x0 t i0 in
    let nr = fnma d two u0 r in
    let ni = fnma d two u1 i in
    (r, i), (nr, ni))
  else (
    let m0 = mul d x0 c in
    let y0 = fnma d x1 t m0 in
    let m1 = mul d x1 c in
    let y1 = fma d x0 t m1 in
    let a0 = add d y0 u0 in
    let a1 = add d y1 u1 in
    let b0 = sub d y0 u0 in
    let b1 = sub d y1 u1 in
    (a0, a1), (b0, b1))
;;

(* a + c y and a - c y *)
let scaled d (a0, a1) c (y0, y1) =
  let p0 = fma d c y0 a0 in
  let p1 = fma d c y1 a1 in
  let q0 = fnma d c y0 a0 in
  let q1 = fnma d c y1 a1 in
  (p0, p1), (q0, q1)
;;

(* b - i c y and b + i c y *)
let scaled_minus_i d (b0, b1) c (y0, y1) =
  let p0 = fma d c y1 b0 in
  let p1 = fnma d c y0 b1 in
  let q0 = fnma d c y1 b0 in
  let q1 = fma d c y0 b1 in
  (p0, p1), (q0, q1)
;;

(* the same with b = -n *)
let scaled_minus_i_of_negative d (n0, n1) c (y0, y1) =
  let p0 = fms d c y1 n0 in
  let p1 = fnms d c y0 n1 in
  let q0 = fnms d c y1 n0 in
  let q1 = fms d c y0 n1 in
  (p0, p1), (q0, q1)
;;

(* --- the stages with twiddles --------------------------------------------------- *)

(* where the output of a stage goes: into the plane, or as interleaved values to the
   caller's array. [Backward] exchanges the two parts of the caller's values. *)
type output =
  | Plane
  | Interleaved of direction

(* the bases of the pointers: one array for input and output, or two *)
type buffers =
  { input : string
  ; output : string
  }

let one_buffer = { input = "io"; output = "io" }
let two_buffers = { input = "in"; output = "out" }

(* bytes of a twiddle record: 4 vectors for radix 4, 9 for radix 8 *)
let record_bytes radix = (if radix = 4 then 4 else 9) * vector ()

let stage_legs d buffers radix u =
  Array.init radix (fun leg ->
    let re = load d { base = buffers.input; leg; offset = line_bytes () * u } in
    let im =
      load d { base = buffers.input; leg; offset = (line_bytes () * u) + vector () }
    in
    re, im)
;;

let twiddle_record d radix u =
  Array.init
    (record_bytes radix / vector ())
    (fun i ->
       load
         d
         { base = "tw"; leg = 0; offset = (record_bytes radix * u) + (vector () * i) })
;;

let stage_store d buffers output u leg (re, im) =
  let at offset = { base = buffers.output; leg; offset = (line_bytes () * u) + offset } in
  match output with
  | Plane ->
    store d (at 0) re;
    store d (at (vector ())) im
  | Interleaved direction ->
    let first, second = if direction = Forward then re, im else im, re in
    let low = interleaved_low d first second in
    let high = interleaved_high d first second in
    store d (at 0) low;
    store d (at (vector ())) high
;;

(* One butterfly for the columns of a line; [u] counts the butterflies of one turn of the
   loop. The record of radix 4 is c1, t1/c1, c2, t2. *)
let radix4 d buffers output u =
  let x = stage_legs d buffers 4 u in
  let w = twiddle_record d 4 u in
  let chained = output <> Plane in
  let s, df = conjugate_pair d x.(1) x.(3) w.(1) in
  let a, nb = middle_leg ~chained d x.(0) x.(2) (w.(2), w.(3)) in
  let y0, y2 = scaled d a w.(0) s in
  let y1, y3 = scaled_minus_i_of_negative d nb w.(0) df in
  List.iteri (stage_store d buffers output u) [ y0; y1; y2; y3 ]
;;

(* The record of radix 8 is c1, t1/c1, c3/c1, t3/c3, sqrt(1/2) c1, c2, t2/c2, c4, t4. *)
let radix8 d buffers output u =
  let x = stage_legs d buffers 8 u in
  let w = twiddle_record d 8 u in
  let chained = output <> Plane in
  let c1 = w.(0)
  and ratio1 = w.(1)
  and c3_c1 = w.(2)
  and ratio3 = w.(3)
  and half_c1 = w.(4)
  and c2 = w.(5)
  and ratio2 = w.(6) in
  let s1, d1 = conjugate_pair d x.(1) x.(7) ratio1 in
  let s3, d3 = conjugate_pair d x.(3) x.(5) ratio3 in
  let p, v = scaled d s1 c3_c1 s3 in
  let q, g = scaled d d1 c3_c1 d3 in
  let m10 = add d (fst v) (snd q) in
  let m11 = sub d (snd v) (fst q) in
  let m30 = sub d (fst v) (snd q) in
  let m31 = add d (snd v) (fst q) in
  let s2, d2 = conjugate_pair d x.(2) x.(6) ratio2 in
  let a0, na1 = middle_leg ~chained d x.(0) x.(4) (w.(7), w.(8)) in
  let e0, e2 = scaled d a0 c2 s2 in
  let e1, e3 = scaled_minus_i_of_negative d na1 c2 d2 in
  let y0, y4 = scaled d e0 c1 p in
  let y2, y6 = scaled_minus_i d e2 c1 g in
  let y1, y5 = scaled d e1 half_c1 (m10, m11) in
  let y7, y3 = scaled d e3 half_c1 (m30, m31) in
  List.iter
    (fun (leg, y) -> stage_store d buffers output u leg y)
    [ 0, y0; 4, y4; 2, y2; 6, y6; 1, y1; 5, y5; 3, y3; 7, y7 ]
;;

let twiddled ?(turns = 1) radix buffers output : t =
  let d = create () in
  for u = 0 to turns - 1 do
    (if radix = 4 then radix4 else radix8) d buffers output u
  done;
  d
;;

(* --- the first stage of one transform --------------------------------------------
 * One column of the caller's array fills one register: 16-byte broadcasts put an input
 * into both lanes, and one fused operation with the constants (1, 1, -1, -1) gives the
 * sum in the low lane and the difference in the high one. *)

(* Which columns one turn takes, relative to the pointer in. A column of a negative
   number stands one row earlier: the legs are then turned by one ([turned]), and for
   the turn of column 0 only leg 0 is moved, to the end of the array ([wrapped]). *)
type walk =
  { columns : int array
  ; turned : bool
  ; wrapped : bool
  }

let first_column d radix walk direction j =
  let c = walk.columns.(j) in
  let at l =
    let row = if walk.turned then (l + radix - 1) mod radix else l in
    { base = "in"
    ; leg = (if walk.wrapped && c < 0 && row = 0 then radix else row)
    ; offset = 16 * c
    }
  in
  (* a run of the plane is one leg of the next stage; the run's line of 4 values *)
  let store_line line re im =
    let part offset = { base = "run"; leg = j; offset = (64 * line) + offset } in
    let re_at, im_at = if direction = Forward then part 0, part 32 else part 32, part 0 in
    let r = shuffle d re im 0 in
    store d re_at r;
    let i = shuffle d re im 15 in
    store d im_at i
  in
  let forward = direction = Forward in
  let sign = const d "K_sum_difference" [| 1.; 1.; -1.; -1. |] in
  let quarter =
    const
      d
      "K_quarter_turn"
      (if forward then [| 1.; 1.; 1.; -1. |] else [| 1.; 1.; -1.; 1. |])
  in
  let a = Array.init radix (fun l -> load_both d (at l)) in
  if radix = 4
  then (
    let v = fma d a.(2) sign a.(0) in
    let w0 = fma d a.(3) sign a.(1) in
    let w = shuffle d w0 w0 6 in
    let y01 = fma d w quarter v in
    let y23 = fnma d w quarter v in
    let re = shuffle d y01 y23 0 in
    let im = shuffle d y01 y23 15 in
    let part offset = { base = "run"; leg = j; offset } in
    store d (part (if forward then 0 else 32)) re;
    store d (part (if forward then 32 else 0)) im)
  else (
    let h = sqrt_half in
    let turn1 =
      const
        d
        "K_eighth_turn_1"
        (if forward then [| 0.; 0.; 1.; -1. |] else [| 0.; 0.; -1.; 1. |])
    in
    let half1 = const d "K_sqrt_half_1" [| 1.; 1.; h; h |] in
    let v0 = fma d a.(4) sign a.(0) in
    let v2 = fma d a.(6) sign a.(2) in
    let v1 = fma d a.(5) sign a.(1) in
    let v3 = fma d a.(7) sign a.(3) in
    let w2 = shuffle d v2 v2 6 in
    let e01 = fma d w2 quarter v0 in
    let e23 = fnma d w2 quarter v0 in
    let w3 = shuffle d v3 v3 6 in
    let f01 = fma d w3 quarter v1 in
    let f23 = fnma d w3 quarter v1 in
    let t = shuffle d f01 f01 6 in
    let q1 = fma d t turn1 f01 in
    let y01 = fma d q1 half1 e01 in
    let y45 = fnma d q1 half1 e01 in
    let p = shuffle d f23 f23 5 in
    let turn3 =
      const
        d
        "K_eighth_turn_3"
        (if forward then [| 0.; 0.; -1.; 1. |] else [| 0.; 0.; 1.; -1. |])
    in
    let q2 = fma d f23 turn3 p in
    let half3 =
      const
        d
        "K_sqrt_half_3"
        (if forward then [| 1.; -1.; h; -.h |] else [| -1.; 1.; -.h; h |])
    in
    let y23 = fma d q2 half3 e23 in
    let y67 = fnma d q2 half3 e23 in
    store_line 0 y01 y23;
    store_line 1 y45 y67)
;;

(* THE FIRST STAGE WHERE A LINE HOLDS 8 VALUES. A line of the plane is one run of radix 8,
   so that is the only radix that a first stage has. A register takes 4 neighbouring
   columns of the caller's array as they stand, interleaved, and the butterfly keeps them
   so: it needs a shuffle only where a value is multiplied by i.
     Floats. Two rounds of shuffles within the 16-byte lanes make half lines of the
   results. Each half is stored by itself: to join two of them in a register would take a
   third round, of shuffles across the lanes, which only one port runs.
     Doubles, with AVX-512. A round of shuffles within the lanes pairs the results k and
   k + 4, and two rounds across them collect the four pairs of a column, which are its line. *)

(* 4 neighbouring columns, the leftmost one [column]; j: column -> its run *)
let first_columns d walk direction ~(run_of : int -> int) column =
  let forward = direction = Forward in
  let x =
    Array.init 8 (fun l ->
      let row = if walk.turned then (l + 7) mod 8 else l in
      let offset = point () * column in
      if walk.wrapped && column < 0 && row = 0
      then push d (Load_wrapped ({ base = "in"; leg = 8; offset }, -column)) []
      else load d { base = "in"; leg = row; offset })
  in
  (* a - i b and a + i b, forward; backward the other way round *)
  let quarter =
    const
      d
      "K_quarter_turn"
      (Array.init 8 (fun i -> if i land 1 = 0 = forward then 1. else -1.))
  in
  let h = const d "K_sqrt_half" (all_lanes sqrt_half) in
  let swap b = if single () then named d "SWAP" [ b ] else shuffle d b b 5 in
  let minus_i a b =
    let s = swap b in
    let p = fma d s quarter a in
    let q = fnma d s quarter a in
    p, q
  in
  let two a b =
    let p = add d a b in
    let q = sub d a b in
    p, q
  in
  let b0, d0 = two x.(0) x.(4) in
  let b2, d2 = two x.(2) x.(6) in
  let b1, d1 = two x.(1) x.(5) in
  let b3, d3 = two x.(3) x.(7) in
  let e0, e2 = two b0 b2 in
  let f0, f2 = two b1 b3 in
  let g1, g3 = minus_i d0 d2 in
  let h1, h3 = minus_i d1 d3 in
  let y0, y4 = two e0 f0 in
  let y2, y6 = minus_i e2 f2 in
  let s1 = swap h1 in
  let p1 = fma d s1 quarter h1 in
  let y1 = fma d p1 h g1 in
  let y5 = fnma d p1 h g1 in
  let s3 = swap h3 in
  let p3 = fnma d s3 quarter h3 in
  let y3 = fnma d p3 h g3 in
  let y7 = fma d p3 h g3 in
  (* from the 4 columns of 8 results to a line for each column *)
  let re_at, im_at = if forward then 0, vector () else vector (), 0 in
  let at c offset = { base = "run"; leg = run_of (column + c); offset } in
  let lines c unpack =
    (* the columns c and c + 2 *)
    let a = named d unpack [ y0; y1 ] in
    let b = named d unpack [ y4; y5 ] in
    let re_low = named d "PAIRLO" [ a; b ] in
    let im_low = named d "PAIRHI" [ a; b ] in
    let a = named d unpack [ y2; y3 ] in
    let b = named d unpack [ y6; y7 ] in
    let re_high = named d "PAIRLO" [ a; b ] in
    let im_high = named d "PAIRHI" [ a; b ] in
    List.iter
      (fun (offset, low, high) ->
         List.iter
           (fun lane ->
              store_half d (at (c + (2 * lane)) offset) lane low;
              store_half d (at (c + (2 * lane)) (offset + 16)) lane high)
           [ 0; 1 ])
      [ re_at, re_low, re_high; im_at, im_low, im_high ]
  in
  (* one part of the values, the real or the imaginary one, of all 4 columns *)
  let part unpack offset =
    let a = unpack d y0 y4 in
    let b = unpack d y1 y5 in
    let c = unpack d y2 y6 in
    let e = unpack d y3 y7 in
    let ab_low = named d "LANES_LOW" [ a; b ] in
    let ce_low = named d "LANES_LOW" [ c; e ] in
    let ab_high = named d "LANES_HIGH" [ a; b ] in
    let ce_high = named d "LANES_HIGH" [ c; e ] in
    let line0 = named d "LANES_EVEN" [ ab_low; ce_low ] in
    store d (at 0 offset) line0;
    let line1 = named d "LANES_ODD" [ ab_low; ce_low ] in
    store d (at 1 offset) line1;
    let line2 = named d "LANES_EVEN" [ ab_high; ce_high ] in
    store d (at 2 offset) line2;
    let line3 = named d "LANES_ODD" [ ab_high; ce_high ] in
    store d (at 3 offset) line3
  in
  if single ()
  then (
    lines 0 "UNLO";
    lines 1 "UNHI")
  else (
    part interleaved_low re_at;
    part interleaved_high im_at)
;;

let first_stage_ops radix walk direction : t =
  let d = create () in
  if wide ()
  then (
    (* the columns of one turn are neighbours: 4 of them fill a register *)
    let n = Array.length walk.columns in
    let leftmost = Array.fold_left min 0 walk.columns in
    for i = 0 to (n / 4) - 1 do
      first_columns d walk direction ~run_of:(fun c -> (c + n) mod n) (leftmost + (4 * i))
    done)
  else Array.iteri (fun j _ -> first_column d radix walk direction j) walk.columns;
  d
;;

(* --- the first stage of transforms side by side -----------------------------------
 * One element of neighbouring transforms, 4 or of floats 8, fills a pair of registers: two
 * shuffles separate the real parts from the imaginary ones. [step]: bytes between two
 * outputs. *)
let side_first_ops radix direction step : t =
  let d = create () in
  let x =
    Array.init radix (fun leg ->
      let at offset = { base = (if leg = 0 then "in0" else "in"); leg; offset } in
      let a = load d (at 0) in
      let b = load d (at (vector ())) in
      let part of_first = (if of_first then first_numbers else second_numbers) d a b in
      let re = part (direction = Forward) in
      let im = part (direction <> Forward) in
      re, im)
  in
  let y =
    if radix = 4
    then (
      let t0, t1 = plain d x.(0) x.(2) in
      let t2, t3 = plain d x.(1) x.(3) in
      let y0, y2 = plain d t0 t2 in
      let y1, y3 = plain_minus_i d t1 t3 in
      [ y0; y1; y2; y3 ])
    else (
      let c = const d "K_sqrt_half" (all_lanes sqrt_half) in
      let b0, d0 = plain d x.(0) x.(4) in
      let b2, d2 = plain d x.(2) x.(6) in
      let b1, d1 = plain d x.(1) x.(5) in
      let b3, d3 = plain d x.(3) x.(7) in
      let e0, e2 = plain d b0 b2 in
      let f0, f2 = plain d b1 b3 in
      let (g1r, g1i), (g3r, g3i) = plain_minus_i d d0 d2 in
      let (h1r, h1i), (h3r, h3i) = plain_minus_i d d1 d3 in
      let y0, y4 = plain d e0 f0 in
      let y2, y6 = plain_minus_i d e2 f2 in
      let p0 = add d h1r h1i in
      let p1 = sub d h1i h1r in
      let y1r = fma d p0 c g1r in
      let y1i = fma d p1 c g1i in
      let y5r = fnma d p0 c g1r in
      let y5i = fnma d p1 c g1i in
      let q0 = sub d h3i h3r in
      let q1 = add d h3r h3i in
      let y3r = fma d q0 c g3r in
      let y3i = fnma d q1 c g3i in
      let y7r = fnma d q0 c g3r in
      let y7i = fma d q1 c g3i in
      [ y0; y1r, y1i; y2; y3r, y3i; y4; y5r, y5i; y6; y7r, y7i ])
  in
  List.iteri
    (fun l (re, im) ->
       let at offset = { base = "out"; leg = 0; offset = (l * step) + offset } in
       store d (at 0) re;
       store d (at (vector ())) im)
    y;
  d
;;

(* --- C text: addresses and constants ----------------------------------------------- *)

(* The C name of the distance between two legs, by base. *)
let default_stride = function
  | "run" -> "Q"
  | _ -> "S"
;;

(* Legs 4 .. 7 are addressed from a second pointer and leg 8 from a third, so an
   address needs one of the distances S, 2 S and 3 S and nothing has to be multiplied. *)
let address_text stride (a : address) : string =
  if a.base = "tw"
  then Printf.sprintf "tw + %d" a.offset
  else (
    let s = stride a.base in
    let pointer = a.base ^ [| ""; "4"; "8" |].(a.leg / 4) in
    let legs = [| ""; " + " ^ s; " + 2 * " ^ s; " + " ^ s ^ "3" |].(a.leg mod 4) in
    if a.offset >= 0
    then Printf.sprintf "%s%s + %d" pointer legs a.offset
    else Printf.sprintf "%s%s - %d" pointer legs (-a.offset))
;;

(* The constant one, defined in a file of its own (zcp_one_avx2.c): a compiler that
   knows the value would turn a multiply-add by it back into an addition, which runs on
   other ports. *)
let isa_suffix () = "_" ^ !target.name
let one_symbol () = "zcp_one" ^ isa_suffix ()
let one_name = "K_one"

(* The statements of one turn of a loop, and what they need around them. *)
type turn =
  { lines : string list
  ; consts : (string * float array) list (* the constants that the lines read *)
  ; one : bool (* the lines read the constant one *)
  ; held : bool (* the constants are kept in registers *)
  }

let reads (lines : string list) (word : string) : bool =
  List.exists (fun l -> Kernel_header.find_from l 0 word >= 0) lines
;;

(* [held]: the constants stand in registers, loaded in front of the loop. A radix-4
   stage has registers to spare for them, a radix-8 stage reads them from the memory. *)
let turn ?(stride = default_stride) ?(stream = false) ?between ~held ~order (d : t) : turn
  =
  let register n = "c_" ^ String.sub n 2 (String.length n - 2) in
  let style =
    { at = address_text stride
    ; bytes = true
    ; load = (fun _ -> "loadu")
    ; store = (fun base -> if stream && base = "out" then "stream" else "storeu")
    ; const = (if held then register else Fun.id)
    ; temp = Printf.sprintf "v%d"
    }
  in
  (* the orders were searched for AVX2 *)
  let order = if zmm () then "" else order in
  let ops = Zcp_orders.with_fused_additions ~one:one_name ~order (ops d) in
  let lines = statements ?order:(Zcp_orders.find order ops) ?between style ops in
  let read (n, _) =
    reads lines (if held then register n ^ ")" else n ^ ")")
    || reads lines (if held then register n ^ "," else n ^ ",")
  in
  { lines
  ; consts = List.sort compare (List.filter read d.consts)
  ; one = read (one_name, [||])
  ; held
  }
;;

(* the lines that load the held constants *)
let held_constants (t : turn) : string list =
  if not t.held
  then []
  else
    List.map
      (fun n ->
         let r = "c_" ^ String.sub n 2 (String.length n - 2) in
         Printf.sprintf
           "%s %s = %s; __asm__(\"\" : \"+%s\"(%s));"
           !target.vec_type
           r
           n
           (if zmm () then "v" else "x")
           r)
      (List.sort compare (List.map fst t.consts @ if t.one then [ one_name ] else []))
;;

(* --- C text: the functions ------------------------------------------------------------ *)

(* A function without its name: it is written once as a kernel of its own, and as an
   inline function with constant arguments in the kernels of a fixed size. *)
type func =
  { args : string
  ; body : string (* the text between the braces *)
  ; turn : turn (* one turn of the main loop *)
  }

(* the second and third pointers of [base] that the lines use *)
let more_pointers (lines : string list) (base : string) : string list =
  List.filter (fun p -> reads lines ("(" ^ p ^ " ")) [ base ^ "4"; base ^ "8" ]
;;

let declare_pointers lines ~writes base stride : string list =
  List.map
    (fun p ->
       let legs = String.sub p (String.length base) 1 in
       Printf.sprintf
         "%schar *%s = %s + %s * %s;"
         (if writes then "" else "const ")
         p
         base
         legs
         stride)
    (more_pointers lines base)
;;

(* "io += by; io4 += by;" for every pointer of the bases *)
let advance lines (bases : (string * string) list) : string =
  String.concat
    " "
    (List.concat_map
       (fun (base, by) ->
          List.map
            (fun p -> Printf.sprintf "%s += %s;" p by)
            (base :: more_pointers lines base))
       bases)
;;

let three_times lines s =
  if reads lines (s ^ "3")
  then [ Printf.sprintf "const size_t %s3 = 3 * %s;" s s ]
  else []
;;

let once = "#pragma GCC unroll 1\n"

(* whether the constants of a stage stand in registers: 32 registers have room in every one *)
let held_in radix = radix = 4 || zmm ()

(* a middle stage, or the last stage in place *)
let in_place_stage ?(turns = 1) ~radix ~output ~order () : func =
  let held = held_in radix in
  let turn = turn ~held ~order (twiddled ~turns radix one_buffer output) in
  let step = advance turn.lines [ "io", string_of_int (line_bytes () * turns) ]
  and record = turns * record_bytes radix in
  let head =
    indent
      4
      (declare_pointers turn.lines ~writes:true "io" "S"
       @ three_times turn.lines "S"
       @ held_constants turn)
  in
  let body =
    if output = Plane
    then
      head
      ^ "    for (;;) {\n        const char *const t0 = tw;\n"
      ^ once
      ^ Printf.sprintf
          "        for (size_t i = S / %d; i; i--) {\n"
          (line_bytes () * turns)
      ^ indent 12 (turn.lines @ [ Printf.sprintf "%s tw += %d;" step record ])
      ^ "        }\n        if (!--G) return;\n"
      ^ Printf.sprintf
          "        %s tw = t0;\n    }\n"
          (advance turn.lines [ "io", Printf.sprintf "%d * S" (radix - 1) ])
    else
      head
      ^ once
      ^ "    for (; n; n--) {\n"
      ^ indent 8 (turn.lines @ [ Printf.sprintf "%s tw += %d;" step record ])
      ^ "    }\n"
  in
  { args =
      ("char *io, const char *tw, size_t S, int " ^ if output = Plane then "G" else "n")
  ; body
  ; turn
  }
;;

(* A stage from one array to another: the last stage of a line block, and the last stage
   of a transform with its output elsewhere. [ahead]: every leg of the output is asked
   for this many lines ahead. *)
let stage_between ?(stream = false) ?(ahead = 0) ~radix ~output ~order () : func =
  let between =
    if ahead = 0
    then []
    else
      List.concat
        (List.init radix (fun leg ->
           List.init
             (line_bytes () / 64)
             (fun half ->
                Printf.sprintf
                  "_m_prefetchw((void *)(%s));"
                  (address_text
                     default_stride
                     { base = "out"; leg; offset = (line_bytes () * ahead) + (64 * half) }))))
  in
  let turn =
    turn ~stream ~between ~held:(held_in radix) ~order (twiddled radix two_buffers output)
  in
  let body =
    indent
      4
      (declare_pointers turn.lines ~writes:false "in" "S"
       @ declare_pointers turn.lines ~writes:true "out" "S"
       @ three_times turn.lines "S"
       @ held_constants turn)
    ^ once
    ^ Printf.sprintf "    for (size_t i = S / %d; i; i--) {\n" (line_bytes ())
    ^ indent
        8
        (turn.lines
         @ [ (let by = string_of_int (line_bytes ()) in
              Printf.sprintf
                "%s tw += %d;"
                (advance turn.lines [ "in", by; "out", by ])
                (record_bytes radix))
           ])
    ^ "    }\n"
  in
  { args = "const char *in, char *out, const char *tw, size_t S"; body; turn }
;;

let strip_stride = function
  | "out" -> "OS"
  | _ -> "S"
;;

(* a strip of the plane is 128 bytes wide *)
let strip_lines () = 128 / line_bytes ()

(* The butterflies of 8 rows of the plane, two side by side or with AVX-512 one: out of the
   plane into a buffer ([Plane]), or the last stage out of the buffer into the caller's
   array. *)
let strip ~radix ~output ~order () : func =
  let turn =
    turn
      ~stride:strip_stride
      ~held:(held_in radix)
      ~order
      (twiddled radix two_buffers output)
  in
  let pull = output = Plane in
  let count = if pull then "G" else "J" in
  let next =
    if pull
    then
      advance
        turn.lines
        [ "in", Printf.sprintf "%d * S - 128" radix
        ; "out", Printf.sprintf "%d * OS - 128" radix
        ]
      ^ " tw = t0;"
    else advance turn.lines [ "out", "pitch - 128" ]
  in
  let body =
    indent
      4
      (declare_pointers turn.lines ~writes:false "in" "S"
       @ declare_pointers turn.lines ~writes:true "out" "OS"
       @ three_times turn.lines "S"
       @ three_times turn.lines "OS"
       @ held_constants turn)
    ^ once
    ^ Printf.sprintf "    for (; %s; %s--) {\n" count count
    ^ (if pull then "        const char *const t0 = tw;\n" else "")
    ^ Printf.sprintf
        "#pragma GCC unroll %d\n        for (int i = 0; i < %d; i++) {\n"
        (strip_lines ())
        (strip_lines ())
    ^ indent
        12
        (turn.lines
         @ [ (let by = string_of_int (line_bytes ()) in
              Printf.sprintf
                "%s tw += %d;"
                (advance turn.lines [ "in", by; "out", by ])
                (record_bytes radix))
           ])
    ^ "        }\n        "
    ^ next
    ^ "\n    }\n"
  in
  { args =
      ("const char *in, char *out, const char *tw, size_t S, size_t OS, "
       ^ if pull then "int G" else "size_t pitch, int J")
  ; body
  ; turn
  }
;;

(* The first stage. [columns] of one turn, relative to in. [whole]: the kernel covers all
   columns of the array, with those of negative numbers in the same turn as their
   positive counterparts; else it covers one line of the input and its rows. *)
let first_stage ~radix ~direction ~columns ~order ~whole () : func =
  let loop (turned, wrapped, count) =
    let t =
      turn
        ~held:(radix = 4 || wide ())
        ~order
        (first_stage_ops radix { columns; turned; wrapped } direction)
    in
    let text =
      once
      ^ Printf.sprintf "    for (int n = %s; n > 0; n--) {\n" count
      ^ indent
          8
          (declare_pointers t.lines ~writes:false "in" "S"
           @ [ "char *run = W + *tab;" ]
           @ declare_pointers t.lines ~writes:true "run" "Q"
           @ t.lines
           @ [ "in += step; tab++;" ])
      ^ "    }\n"
    in
    t, text
  in
  let loops =
    List.map
      loop
      ((if whole then [ false, true, "1" ] else [])
       @ [ false, false, "na"; true, false, "nb" ])
  in
  let turn = fst (List.hd (List.rev loops)) in
  let all = List.concat_map (fun (t, _) -> t.lines) loops in
  { args =
      "const char *in, char *W, const size_t *tab, size_t S, size_t Q, size_t step, int \
       na, int nb"
  ; body =
      indent 4 (three_times all "S" @ three_times all "Q" @ held_constants turn)
      ^ String.concat "" (List.map snd loops)
  ; turn
  }
;;

(* --- C text: transforms side by side ------------------------------------------------
 * A line of the plane holds one element of 4 neighbouring transforms. For 4 of them the
 * middle stages and the last stage in place are the kernels of one transform: the 4
 * transforms take the place of 4 columns, and a record holds each factor 4 times. These
 * are the kernels for 8 of them (two lines under one record), and the two ends. *)

let groups_loop lines groups steps =
  Printf.sprintf
    "#pragma GCC unroll %d\n        for (int g = 0; g < %d; g++%s) {\n"
    groups
    groups
    (String.concat
       ""
       (List.concat_map
          (fun (base, by) ->
             List.map
               (fun p -> Printf.sprintf ", %s += %d" p by)
               (base :: more_pointers lines base))
          steps))
;;

let side_in_place ~radix ~output ~order () : func =
  let turn = turn ~held:(held_in radix) ~order (twiddled radix one_buffer output) in
  let head =
    indent
      4
      (declare_pointers turn.lines ~writes:true "io" "S"
       @ three_times turn.lines "S"
       @ held_constants turn)
  in
  let two = groups_loop turn.lines 2 [ "io", line_bytes () ] in
  let body =
    if output = Plane
    then
      head
      ^ "    for (;;) {\n        const char *const t0 = tw;\n"
      ^ once
      ^ Printf.sprintf "        for (size_t i = S / %d; i; i--) {\n" (2 * line_bytes ())
      ^ two
      ^ indent 12 turn.lines
      ^ Printf.sprintf
          "        }\n        tw += %d;\n        }\n        if (!--G) return;\n"
          (record_bytes radix)
      ^ Printf.sprintf
          "        %s tw = t0;\n    }\n"
          (advance turn.lines [ "io", Printf.sprintf "%d * S" (radix - 1) ])
    else
      head
      ^ once
      ^ "    for (; n; n--) {\n"
      ^ two
      ^ indent 12 turn.lines
      ^ Printf.sprintf "        }\n        tw += %d;\n    }\n" (record_bytes radix)
  in
  { args =
      ("char *io, const char *tw, size_t S, int " ^ if output = Plane then "G" else "n")
  ; body
  ; turn
  }
;;

(* the last stage into an array whose elements stand any distance apart *)
let side_last_out ~radix ~direction ~order ~groups () : func =
  let turn =
    turn
      ~stride:strip_stride
      ~held:(held_in radix)
      ~order
      (twiddled radix two_buffers (Interleaved direction))
  in
  let width = line_bytes () * groups in
  let body =
    indent
      4
      (declare_pointers turn.lines ~writes:false "in" "S"
       @ declare_pointers turn.lines ~writes:true "out" "OS"
       @ three_times turn.lines "S"
       @ three_times turn.lines "OS"
       @ held_constants turn)
    ^ once
    ^ "    for (; n; n--) {\n"
    ^ groups_loop turn.lines groups [ "in", line_bytes (); "out", line_bytes () ]
    ^ indent 12 turn.lines
    ^ Printf.sprintf
        "        }\n        tw += %d; %s\n    }\n"
        (record_bytes radix)
        (advance turn.lines [ "out", Printf.sprintf "pitch - %d" width ])
  in
  { args =
      "const char *in, char *out, const char *tw, size_t S, size_t OS, size_t pitch, int \
       n"
  ; body
  ; turn
  }
;;

(* the first stage out of such an array: tab holds, for each butterfly, the element of
   the legs 1, 2, .. (it may be negative) and that of leg 0 *)
let side_first ~radix ~direction ~groups () : func =
  let width = line_bytes () * groups in
  let leg _ = "leg" in
  let turn =
    turn
      ~stride:leg
      ~held:(held_in radix)
      ~order:(Printf.sprintf "side%d" radix)
      (side_first_ops radix direction width)
  in
  let more = more_pointers turn.lines "in" in
  let body =
    indent 4 (three_times turn.lines "leg" @ held_constants turn)
    ^ once
    ^ "    for (; n; n--) {\n"
    ^ "        const char *in = zi + (ptrdiff_t)tab[0] * (ptrdiff_t)S;\n"
    ^ "        const char *in0 = zi + (ptrdiff_t)tab[1] * (ptrdiff_t)S;\n"
    ^ indent 8 (declare_pointers turn.lines ~writes:false "in" "leg")
    ^ (let by = line_bytes () in
       Printf.sprintf
         "#pragma GCC unroll %d\n\
         \        for (int g = 0; g < %d; g++, in += %d%s, in0 += %d, out += %d) {\n"
         groups
         groups
         by
         (String.concat "" (List.map (fun p -> Printf.sprintf ", %s += %d" p by) more))
         by
         by)
    ^ indent 12 turn.lines
    ^ Printf.sprintf
        "        }\n        tab += 2; out += %d;\n    }\n"
        ((radix - 1) * width)
  in
  { args = "const char *zi, char *out, const int *tab, int n, size_t S, size_t leg"
  ; body
  ; turn
  }
;;

(* --- kernel files --------------------------------------------------------------------- *)

let constants (ts : turn list) : string =
  let names = List.sort_uniq compare (List.concat_map (fun t -> t.consts) ts) in
  (if List.exists (fun t -> t.one) ts
   then
     Printf.sprintf
       "/* one, by reference: a multiply-add by it stays one */\n\
        extern const %s %s[%d];\n\
        #define %s (*(const %s *)%s)\n"
       (elem ())
       (one_symbol ())
       (lanes ())
       one_name
       !target.vec_type
       (one_symbol ())
   else "")
  ^ const_lines names
;;

(* what stands above the first function of a file *)
let preamble (ts : turn list) (code : string) : string =
  includes ^ keep_order ^ shuffle_macros code ^ constants ts ^ "\n"
;;

let columns_of_turn = "one turn of the loop: "

let kernel_file ~symbol ~title ~computes ~what (f : func) : Zcp_file.t =
  let code = Printf.sprintf "void %s(%s)\n{\n%s}\n" symbol f.args f.body in
  { symbol
  ; others = []
  ; args = f.args
  ; title
  ; computes
  ; loop = Some (columns_of_turn ^ what, counted (String.concat "\n" f.turn.lines))
  ; code = preamble [ f.turn ] code ^ code
  }
;;

(* --- the paragraphs of the headers --- *)

let plane_lines () =
  Printf.sprintf
    "The work plane holds complex values in lines of %d bytes: the real parts of %d \
     values, then their imaginary parts. All strides and distances are in bytes."
    (line_bytes ())
    (lanes ())
;;

(* the elements of a group in the sequence in which a line holds them *)
let sequence () =
  if single ()
  then "0, 1, 4, 5, 2, 3, 6, 7"
  else if zmm ()
  then "0, 4, 1, 5, 2, 6, 3, 7"
  else "0, 2, 1, 3"
;;

let lane_order () =
  Printf.sprintf
    "The %d values of a line are the elements %s of a group of %d, so the conversion \
     from and to interleaved values takes only shuffles within the 16-byte lanes."
    (lanes ())
    (sequence ())
    (lanes ())
;;

let record_text radix =
  Printf.sprintf "tw holds one record for every %d columns" (lanes ())
  ^ (if radix = 4
     then ": the vectors c1, t1/c1, c2, t2"
     else ": the vectors c1, t1/c1, c3/c1, t3/c3, sqrt(1/2) c1, c2, t2/c2, c4, t4")
  ^ ", where ck + i tk is the twiddle of leg k."
;;

let pairs_text radix =
  Printf.sprintf
    "The digits are signed: leg %d - k stands for the digit -k, and its twiddle is the \
     conjugate of leg k's. The two are added and subtracted first; the factor ck that \
     this leaves goes into the fused operations of the next butterfly."
    radix
;;

let backward_text = function
  | Forward -> []
  | Backward ->
    [ "The stages between the first and the last one serve both directions: the backward \
       transform is the forward one with the real and the imaginary parts exchanged at \
       both ends, and this kernel does the exchange at its end."
    ]
;;

let middle_text = "It serves both directions of the transform."
let both_ways f = [ f Forward; f Backward ]
let radices f = List.concat_map f [ 4; 8 ]

(* the radices of a first stage: where a line holds 8 values a run of 4 would fill half of it *)
let first_radices f = if wide () then f 8 else radices f
let columns_text n = Printf.sprintf "%d columns" n

(* the order of a first stage; that of floats has other operations *)
let first_order radix fours =
  Printf.sprintf (if single () then "float_first%d_%d" else "first%d_%d") radix fours
;;

let stage_kernels () : Zcp_file.t list =
  let name ?direction radix kind =
    Printf.sprintf
      "radix%d_%s%s%s"
      radix
      kind
      (match direction with
       | None -> ""
       | Some d -> "_" ^ word d)
      (isa_suffix ())
  in
  let last = Printf.sprintf "last%d" in
  let first radix last_radix direction =
    let columns =
      if last_radix = 4 then [| 0; 1; 2; -1 |] else [| 0; 1; 2; 3; 4; -3; -2; -1 |]
    in
    kernel_file
      ~symbol:(name ~direction radix (Printf.sprintf "zcp_first%d" last_radix))
      ~title:
        (Printf.sprintf
           "the first stage of ZCP, of radix %d, for a transform whose last stage has \
            radix %d"
           radix
           last_radix)
      ~computes:
        ([ Printf.sprintf
             "in is the caller's interleaved array, W the work plane. For each column of \
              the array the %s DFT of its %d elements, S apart, is taken; its results \
              are one short run of the plane."
             (if direction = Forward then "forward" else "backward")
             radix
         ; Printf.sprintf
             "One turn takes %d columns, the signed digits of the last stage: those at \
              in and up to %d before it. *tab is the place of their runs, Q apart, in \
              the plane. The first turn holds column 0, then come na turns of positive \
              numbers and nb turns of negative ones, whose legs stand one row earlier; \
              from turn to turn in moves by step."
             last_radix
             (if last_radix = 4 then 1 else 3)
         ; plane_lines ()
         ; lane_order ()
         ]
         @ backward_text direction)
      ~what:(Printf.sprintf "%d columns" last_radix)
      (first_stage
         ~radix
         ~direction
         ~columns
         ~order:(first_order radix (last_radix / 4))
         ~whole:true
         ())
  in
  let middle ?(turns = 1) radix kind order =
    kernel_file
      ~symbol:(name radix kind)
      ~title:(Printf.sprintf "a middle stage of ZCP, of radix %d, in place" radix)
      ~computes:
        [ Printf.sprintf
            "io is a block of the work plane: %d runs of S bytes side by side become one \
             run. G blocks follow one another, all under the same twiddles."
            radix
        ; plane_lines ()
        ; record_text radix
        ; pairs_text radix
        ; (middle_text
           ^
           if turns = 2
           then Printf.sprintf " S is a multiple of %d." (2 * line_bytes ())
           else "")
        ]
      ~what:(columns_text (lanes () * turns))
      (in_place_stage ~turns ~radix ~output:Plane ~order ())
  in
  let last_in_place radix direction =
    kernel_file
      ~symbol:(name ~direction radix "zcp_last")
      ~title:(Printf.sprintf "the last stage of ZCP, of radix %d, in place" radix)
      ~computes:
        ([ Printf.sprintf
             "io holds %d runs of the work plane, S bytes apart, and receives the \
              interleaved result. n butterflies of %d columns."
             radix
             (lanes ())
         ; plane_lines ()
         ; lane_order ()
         ; record_text radix
         ; pairs_text radix
         ]
         @ backward_text direction)
      ~what:(columns_text (lanes ()))
      (in_place_stage ~radix ~output:(Interleaved direction) ~order:(last radix) ())
  in
  let last_out radix direction (kind, note, stream, ahead) =
    kernel_file
      ~symbol:(name ~direction radix kind)
      ~title:
        (Printf.sprintf
           "the last stage of ZCP, of radix %d, from the work plane to the output"
           radix)
      ~computes:
        ([ Printf.sprintf
             "in holds %d runs of the work plane, S bytes apart; the interleaved result \
              goes to out. S / %d butterflies of %d columns."
             radix
             (line_bytes ())
             (lanes ())
         ]
         @ note
         @ [ plane_lines (); lane_order (); record_text radix; pairs_text radix ]
         @ backward_text direction)
      ~what:(columns_text (lanes ()))
      (stage_between
         ~stream
         ~ahead
         ~radix
         ~output:(Interleaved direction)
         ~order:(last radix)
         ())
  in
  let pull radix =
    kernel_file
      ~symbol:(name radix "zcp_pull")
      ~title:
        (Printf.sprintf
           "a middle stage of ZCP, of radix %d, on 8 rows of the work plane"
           radix)
      ~computes:
        [ Printf.sprintf
            "in is a strip of the work plane, 128 bytes wide, whose rows are S apart. \
             Each of the G butterflies takes %d rows; its results go to the buffer out, \
             OS apart, where a strip stands in lines side by side. All G have the same \
             twiddles, %s."
            radix
            (if strip_lines () = 2 then "two records" else "one record")
        ; plane_lines ()
        ; record_text radix
        ; pairs_text radix
        ; middle_text
        ]
      ~what:(columns_text (lanes ()))
      (strip ~radix ~output:Plane ~order:(if radix = 4 then "" else "mid8") ())
  in
  let push_out radix direction =
    kernel_file
      ~symbol:(name ~direction radix "zcp_push")
      ~title:
        (Printf.sprintf
           "the last stage of ZCP, of radix %d, on 8 rows out of a buffer to the output"
           radix)
      ~computes:
        ([ Printf.sprintf
             "in is the buffer that the pull stage fills: %d runs, S bytes apart. J \
              butterflies of %d columns; the interleaved results go to out, the legs OS \
              apart and the butterflies pitch apart."
             radix
             (strip_lines () * lanes ())
         ; plane_lines ()
         ; lane_order ()
         ; record_text radix
         ; pairs_text radix
         ]
         @ backward_text direction)
      ~what:(columns_text (lanes ()))
      (strip ~radix ~output:(Interleaved direction) ~order:(last radix) ())
  in
  let past =
    [ Printf.sprintf
        "The stores go past the caches (vmovnt%s), for an output that lies in the \
         memory: out must be %d-byte aligned, and the caller issues the fence."
        (sfx ())
        (vector ())
    ]
  in
  List.concat
    [ first_radices (fun r -> List.concat_map (fun l -> both_ways (first r l)) [ 4; 8 ])
    ; [ middle ~turns:2 4 "zcp_mid" "mid4"
      ; middle 4 "zcp_mid1" ""
      ; middle 8 "zcp_mid" "mid8"
      ]
    ; radices (fun r -> both_ways (last_in_place r))
    ; radices (fun r ->
        List.concat_map
          (fun kind -> both_ways (fun d -> last_out r d kind))
          [ "zcp_lasto", [], false, 0
          ; ( "zcp_lastp"
            , [ "Each run of the output is asked for 4 lines ahead: the runs are longer \
                 than what the core's own prefetcher follows from the start."
              ]
            , false
            , 4 )
          ; "zcp_lastn", past, true, 0
          ])
    ; [ pull 4; pull 8 ]
    ; radices (fun r -> both_ways (push_out r))
    ]
;;

let side_kernels () : Zcp_file.t list =
  let name ?direction radix kind groups =
    Printf.sprintf
      "radix%d_zcv_%s%d%s%s"
      radix
      kind
      (lanes () * groups)
      (match direction with
       | None -> ""
       | Some d -> "_" ^ word d)
      (isa_suffix ())
  in
  let line = lanes () in
  let lanes groups = line * groups in
  let what = Printf.sprintf "%d transforms" line in
  let side_plane groups =
    Printf.sprintf
      "%d transforms stand side by side: an element of the work plane is %s of %d bytes, \
       each with the real parts of %d transforms and then their imaginary parts, in the \
       order %s. All strides and distances are in bytes."
      (lanes groups)
      (if groups = 1 then "one line" else "two lines")
      (line_bytes ())
      line
      (sequence ())
  in
  let record radix =
    "tw holds one record for each column"
    ^ (if radix = 4
       then ": the vectors c1, t1/c1, c2, t2"
       else ": the vectors c1, t1/c1, c3/c1, t3/c3, sqrt(1/2) c1, c2, t2/c2, c4, t4")
    ^ Printf.sprintf
        ", each one number %d times, where ck + i tk is the twiddle of leg k."
        line
  in
  let first radix groups direction =
    kernel_file
      ~symbol:(name ~direction radix "first" groups)
      ~title:
        (Printf.sprintf
           "the first stage of ZCP for %d transforms side by side, of radix %d"
           (lanes groups)
           radix)
      ~computes:
        ([ Printf.sprintf
             "zi is the caller's interleaved array, with its elements S bytes apart. \
              Each of the n butterflies takes the %s DFT of %d elements, leg bytes \
              apart; tab gives, for each, the element of the legs 1, 2, .., which may be \
              a negative number, and that of leg 0. The results follow one another in \
              out, the work plane."
             (if direction = Forward then "forward" else "backward")
             radix
         ; side_plane groups
         ]
         @ backward_text direction)
      ~what
      (side_first ~radix ~direction ~groups ())
  in
  let middle radix =
    kernel_file
      ~symbol:(name radix "mid" 2)
      ~title:
        (Printf.sprintf
           "a middle stage of ZCP for %d transforms side by side, of radix %d, in place"
           (lanes 2)
           radix)
      ~computes:
        [ Printf.sprintf
            "io is a block of the work plane: %d runs of S bytes side by side become one \
             run. G blocks follow one another, all under the same twiddles."
            radix
        ; side_plane 2
        ; record radix
        ; pairs_text radix
        ; Printf.sprintf
            "%s For %d transforms side by side the kernels of one transform do this \
             stage."
            middle_text
            line
        ]
      ~what
      (side_in_place ~radix ~output:Plane ~order:(if radix = 4 then "" else "mid8") ())
  in
  let last radix direction =
    kernel_file
      ~symbol:(name ~direction radix "last" 2)
      ~title:
        (Printf.sprintf
           "the last stage of ZCP for %d transforms side by side, of radix %d, in place"
           (lanes 2)
           radix)
      ~computes:
        ([ Printf.sprintf
             "io holds %d runs of the work plane, S bytes apart, and receives the \
              interleaved result. n butterflies."
             radix
         ; side_plane 2
         ; record radix
         ; pairs_text radix
         ]
         @ backward_text direction)
      ~what
      (side_in_place
         ~radix
         ~output:(Interleaved direction)
         ~order:(Printf.sprintf "last%d" radix)
         ())
  in
  let last_out radix groups direction =
    kernel_file
      ~symbol:(name ~direction radix "lasto" groups)
      ~title:
        (Printf.sprintf
           "the last stage of ZCP for %d transforms side by side, of radix %d, to the \
            output"
           (lanes groups)
           radix)
      ~computes:
        ([ Printf.sprintf
             "in holds %d runs of the work plane, S bytes apart. The interleaved results \
              of the n butterflies go to out: the legs OS apart, the butterflies pitch \
              apart."
             radix
         ; side_plane groups
         ; record radix
         ; pairs_text radix
         ]
         @ backward_text direction)
      ~what
      (side_last_out ~radix ~direction ~order:(Printf.sprintf "last%d" radix) ~groups ())
  in
  List.concat
    [ radices (fun r -> List.concat_map (fun g -> both_ways (first r g)) [ 1; 2 ])
    ; [ middle 4; middle 8 ]
    ; radices (fun r -> both_ways (last r))
    ; radices (fun r -> List.concat_map (fun g -> both_ways (last_out r g)) [ 1; 2 ])
    ]
;;

(* --- kernels of a fixed size -------------------------------------------------------------
 * The stages above as inline functions, with every size a constant: the compiler knows
 * the trip counts and drops the tests for loops that do not run. *)

let inline_function (name : string) (f : func) : string =
  Printf.sprintf
    "static inline __attribute__((always_inline)) void %s(%s)\n{\n%s}\n"
    name
    f.args
    f.body
;;

let digits chain = String.concat "x" (List.map string_of_int chain)

(* The stages of a chain with the points before each and the place of its records. *)
type placed_stage =
  { radix : int
  ; points : int (* of the stages before *)
  ; records : int (* bytes in front of the stage's records *)
  }

let placed_stages (chain : int list) : placed_stage list =
  let _, _, stages =
    List.fold_left
      (fun (points, records, acc) radix ->
         let first = acc = [] in
         let size = if first then 0 else points / lanes () * record_bytes radix in
         let points' = if first then radix else points * radix in
         points', records + size, { radix; points; records } :: acc)
      (1, 0, [])
      chain
  in
  List.rev stages
;;

(* The first stages of a long transform on line blocks: the columns of one line of the
   plane, that is one cache line of every row or with AVX-512 two, go through all of them
   in a small buffer, and the last of them writes each column to its place in the plane. *)
let block_kernel (chain : int list) (direction : direction) : Zcp_file.t =
  let stages = placed_stages chain in
  let first = List.hd chain
  and line = List.fold_left ( * ) 1 chain in
  let last = List.nth stages (List.length stages - 1) in
  let middle = List.filter (fun s -> s != last && s.points > 1) stages in
  let columns = lanes () in
  let first_f =
    first_stage
      ~radix:first
      ~direction
      ~columns:(Array.init columns Fun.id)
      ~order:(first_order first (columns / 4))
      ~whole:false
      ()
  in
  let middle_f =
    List.map
      (fun s ->
         let turns, order =
           if s.radix = 8
           then 1, "mid8"
           else if s.points = columns
           then 1, ""
           else 2, "mid4"
         in
         ( Printf.sprintf "middle%d" s.radix
         , s
         , in_place_stage ~turns ~radix:s.radix ~output:Plane ~order () ))
      middle
  in
  let last_f =
    stage_between
      ~ahead:1
      ~radix:last.radix
      ~output:Plane
      ~order:(if last.radix = 4 then "" else "mid8")
      ()
  in
  let symbol =
    Printf.sprintf "zcp_block_%s_%s%s" (digits chain) (word direction) (isa_suffix ())
  in
  let args =
    "const char *in, char *B, const size_t *tab, size_t S, size_t step, int na, int \
     rows, const zcp_block_t *b, const zcp_block_t *end, char *W, const char *tw"
  in
  let rows = line / first in
  let functions =
    inline_function "first" first_f
    ^ String.concat "" (List.map (fun (n, _, f) -> inline_function n f) middle_f)
    ^ inline_function "last" last_f
  in
  let code =
    functions
    ^ Printf.sprintf "\nvoid %s(%s)\n{\n" symbol args
    ^ "    for (; b < end; b++) {\n        const int t = b->turned;\n"
    ^ Printf.sprintf
        "        first(in + b->line, B, tab + t * rows, S, %d, step, na - t, rows - na + \
         t);\n"
        (point () * line)
    ^ String.concat
        ""
        (List.map
           (fun (n, s, _) ->
              Printf.sprintf
                "        %s(B, tw%s, %d, %d);\n"
                n
                (if s.records = 0 then "" else Printf.sprintf " + %d" s.records)
                (point () * s.points)
                (columns * line / (s.points * s.radix)))
           middle_f)
    ^ Printf.sprintf
        "        for (int u = 0; u < b->n; u++) last(B + b->from[u], W + b->to[u], tw%s, \
         %d);\n"
        (if last.records = 0 then "" else Printf.sprintf " + %d" last.records)
        (point () * last.points)
    ^ "    }\n}\n"
  in
  let turns =
    (first_f.turn :: List.map (fun (_, _, f) -> f.turn) middle_f) @ [ last_f.turn ]
  in
  { symbol
  ; others = []
  ; args
  ; title =
      Printf.sprintf
        "the first %d stages of ZCP on line blocks of %d points, of radix %s"
        (List.length chain)
        line
        (String.concat ", " (List.map string_of_int chain))
  ; computes =
      [ Printf.sprintf
          "in is the caller's interleaved array: %d rows of N / %d elements, in the \
           order of the first radix (its legs S bytes apart) and the later ones (step \
           bytes apart). A block is %d neighbouring columns, %s of every row: they go \
           through the %d stages in the buffer B, %d bytes, and the last stage writes \
           each column to its place in the work plane W."
          line
          line
          columns
          (if zmm () then "two cache lines" else "one cache line")
          (List.length chain)
          (line_bytes () * line)
      ; Printf.sprintf
          "The blocks b .. end - 1 say which line of the input they take, whether their \
           columns stand for negative numbers (their legs then stand one row earlier), \
           and from where in the buffer to where in the plane each column goes. tab \
           holds the places of the %d runs of the first stage in the buffer, for the two \
           kinds of columns; na of them have positive numbers (one less for a turned \
           block)."
          rows
      ; plane_lines ()
      ; Printf.sprintf
          "tw holds the records of the stages after the first one, for every %d columns \
           one."
          columns
      ; "Every line of the plane is asked for one line ahead while it is written."
      ]
      @ backward_text direction
  ; loop = None
  ; code = preamble turns functions ^ Zcp_file.block_type () ^ "\n" ^ code
  }
;;

(* A whole transform. [tile]: the middle stages run on pieces of that many points. The
   output is the plane itself ([W] = [out]), or the last stage writes it from the plane. *)
let whole_kernel
      (chain : int list)
      ~(tile : int)
      ~(elsewhere : bool)
      (direction : direction)
  : Zcp_file.t
  =
  let stages = placed_stages chain in
  let n = List.fold_left ( * ) 1 chain in
  let first = List.hd chain in
  let last = List.nth stages (List.length stages - 1) in
  let middle = List.filter (fun s -> s != last && s.points > 1) stages in
  let columns =
    if last.radix = 4 then [| 0; 1; 2; -1 |] else [| 0; 1; 2; 3; 4; -3; -2; -1 |]
  in
  let first_f =
    first_stage
      ~radix:first
      ~direction
      ~columns
      ~order:(first_order first (last.radix / 4))
      ~whole:true
      ()
  in
  let radices = List.sort_uniq compare (List.map (fun s -> s.radix) middle) in
  let middle_f =
    List.map
      (fun radix ->
         ( radix
         , in_place_stage
             ~turns:(if radix = 4 then 2 else 1)
             ~radix
             ~output:Plane
             ~order:(Printf.sprintf "mid%d" radix)
             () ))
      radices
  in
  let point = point () in
  let output = Interleaved direction in
  let order = Printf.sprintf "last%d" last.radix in
  let last_here = in_place_stage ~radix:last.radix ~output ~order () in
  let last_there = stage_between ~radix:last.radix ~output ~order () in
  let functions =
    inline_function "first" first_f
    ^ String.concat
        ""
        (List.map
           (fun (r, f) -> inline_function (Printf.sprintf "middle%d" r) f)
           middle_f)
    ^ inline_function "last" last_here
    ^ if elsewhere then inline_function "last_out" last_there else ""
  in
  let symbol = Printf.sprintf "zcp_whole_%d_%s%s" n (word direction) (isa_suffix ()) in
  let args =
    "const char *in, char *W, char *out, const size_t *tab, int na, int nb, const char \
     *tw"
  in
  let at records = if records = 0 then "tw" else Printf.sprintf "tw + %d" records in
  let call plane s size =
    Printf.sprintf
      "middle%d(%s, %s, %d, %d);"
      s.radix
      plane
      (at s.records)
      (point * s.points)
      (size / (s.points * s.radix))
  in
  let middle_calls =
    if tile = 0
    then String.concat "" (List.map (fun s -> "    " ^ call "W" s n ^ "\n") middle)
    else
      Printf.sprintf
        "    for (char *P = W; P < W + %d; P += %d) {\n"
        (point * n)
        (point * tile)
      ^ String.concat "" (List.map (fun s -> "        " ^ call "P" s tile ^ "\n") middle)
      ^ "    }\n"
  in
  let span = point * last.points in
  let last_call =
    let here =
      Printf.sprintf "last(W, %s, %d, %d);" (at last.records) span (last.points / lanes ())
    in
    if elsewhere
    then
      Printf.sprintf
        "    if (W == out) %s\n    else last_out(W, out, %s, %d);\n"
        here
        (at last.records)
        span
    else Printf.sprintf "    %s\n    (void)out;\n" here
  in
  let code =
    functions
    ^ Printf.sprintf "\nvoid %s(%s)\n{\n" symbol args
    ^ Printf.sprintf
        "    first(in, W, tab, %d, %d, %d, na, nb);\n"
        (point * n / first)
        span
        (point * last.radix)
    ^ middle_calls
    ^ last_call
    ^ "}\n"
  in
  let turns =
    (first_f.turn :: List.map (fun (_, f) -> f.turn) middle_f)
    @ (last_here.turn :: (if elsewhere then [ last_there.turn ] else []))
  in
  { symbol
  ; others = []
  ; args
  ; title =
      Printf.sprintf
        "a transform of %d points by ZCP, its stages of radix %s in one function"
        n
        (String.concat ", " (List.map string_of_int chain))
  ; computes =
      [ Printf.sprintf
          "The %s DFT of the %d interleaved values at in, in natural order. W is the \
           work plane: %s"
          (if direction = Forward then "forward" else "backward")
          n
          (if elsewhere
           then
             "out itself, or, where out is also the input, a plane of its own from which \
              the last stage writes the output."
           else "out itself.")
      ; "tab holds the places of the runs of the first stage in the plane: one for the \
         columns around number 0, na for positive numbers and nb for negative ones. tw \
         holds the records of the later stages."
      ; plane_lines ()
      ]
  ; loop = None
  ; code = preamble turns functions ^ code
  }
;;

let fixed_kernels () : Zcp_file.t list =
  let blocks chains =
    List.concat_map (fun chain -> both_ways (block_kernel chain)) chains
  in
  if wide ()
  then
    blocks [ [ 8; 4 ]; [ 8; 8 ]; [ 8; 4; 4 ]; [ 8; 4; 8 ]; [ 8; 8; 4 ]; [ 8; 8; 8 ] ]
    @ (if single ()
       then []
       else both_ways (whole_kernel [ 8; 8; 4 ] ~tile:0 ~elsewhere:true))
    @ both_ways (whole_kernel [ 8; 8; 8 ] ~tile:0 ~elsewhere:true)
    @ both_ways (whole_kernel [ 8; 8; 4; 4 ] ~tile:0 ~elsewhere:true)
    @ both_ways (whole_kernel [ 8; 8; 8; 4 ] ~tile:0 ~elsewhere:true)
  else
    blocks [ [ 4; 8 ]; [ 8; 8 ]; [ 4; 4; 8 ]; [ 4; 8; 8 ]; [ 8; 8; 4 ]; [ 8; 8; 8 ] ]
    @ both_ways (whole_kernel [ 4; 8; 8 ] ~tile:0 ~elsewhere:true)
    @ both_ways (whole_kernel [ 4; 8; 8; 4 ] ~tile:0 ~elsewhere:true)
    @ both_ways (whole_kernel [ 8; 8; 8; 4 ] ~tile:512 ~elsewhere:false)
;;

let kernels () : Zcp_file.t list = stage_kernels () @ side_kernels () @ fixed_kernels ()
