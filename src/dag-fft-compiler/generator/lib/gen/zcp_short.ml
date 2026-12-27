(* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın *)
(* zcp_short.ml - whole transforms of 8, 16, 32, 64, 128 and 512 points, each in one
 * function. FP64, AVX2.
 *
 * TWO LANES. A vector holds two complex values. In the kernels zcp_n<N>_.. they are two
 * neighbouring outputs of one transform, k and k + 1 with an even k, and their twiddles
 * differ. In the kernels zcv_n<N>_k<K> they are the same element of two neighbouring
 * transforms, and their twiddles are equal. The butterflies take an angle for each lane,
 * so both families are made of the same ones.
 *
 * THE PAIRS. A butterfly of radix 8 has the legs 0, 4, 2, -2, 1, -1, 3 and -3. Leg -c
 * stands c places before leg 0, at the end of the array, and its twiddle is the conjugate
 * of leg c's. With w = cos a + J sin a, where J is -i forward and i backward, and with
 * p = x + x' and m = x - x':
 *
 *   w x + conj(w) x'     = cos a p + sin a J m
 *   J (w x - conj(w) x') = cos a J m - sin a p
 *
 * J m is m with its two parts exchanged and the sign of one of them changed. The exchange
 * is one shuffle for the two legs. The sign costs nothing: it stands in the constant of a
 * fused operation, or the instruction adds one part and subtracts the other (vaddsubpd,
 * vfmaddsubpd, vfmsubaddpd). The cosine is taken out of both results, and the fused
 * operations of the next butterfly multiply it in. Near a quarter turn, where the cosine
 * vanishes, a butterfly takes the sine out instead (part_of); this happens in the kernels
 * of 128 points. The last stage of 512 points has such angles too, but its loop does the
 * same operations at every angle, so there it is always the cosine.
 *
 * TWO PASSES. A transform of 32, 64 or 128 points has two passes: transforms of N / 8
 * points in 8 columns, whose results stand in a work area on the stack, and then the
 * butterflies of radix 8, whose legs are the columns. 512 points have 8 columns of 64
 * points, and each of them is such a transform in two passes. The results of the columns
 * stand in the output or in an array on the stack, and the last stage is a loop that reads
 * its factors from a table. 8 and 16 points need no work area.
 *
 * THE FIRST BUTTERFLIES OF ONE TRANSFORM. A load of 16 bytes puts an element into both
 * lanes, and one fused operation with the constant (1, 1, -1, -1) gives the sum of two
 * elements in the low lane and their difference in the high one. The kernels for 8 or 16
 * points alone get some of these values from a sign flip and an addition. No value ever
 * crosses from lane to lane.
 *
 * COLUMN 4 has no partner. Its twiddle W_N^(4 k) is W_2M^k for columns of M points, so
 * the twiddled column is what the odd elements add to a transform of 2 M points, and the
 * pairs compute that too. In zcp_n32_batch and zcp_n64_batch, and in the columns of 512
 * points, the first pass does so, and the last pass finds the twiddle in the values, up to
 * a real factor. In zcp_n128_batch, in the kernels zcv_.. and in the last stage of 512
 * points the last pass applies the twiddle.
 *
 * All offsets are in doubles. *)

open Zcp_ir
module Exact = Zcp_exact

type direction = Zcp_stage.direction =
  | Forward
  | Backward

(* --- two lanes ---------------------------------------------------------------------- *)

(* one thing for each of the two complex values of a vector *)
type 'a lanes =
  { low : 'a (* the first 16 bytes *)
  ; high : 'a (* the last 16 bytes *)
  }

let both (x : 'a) : 'a lanes = { low = x; high = x }
let map (f : 'a -> 'b) (x : 'a lanes) : 'b lanes = { low = f x.low; high = f x.high }

let map2 (f : 'a -> 'b -> 'c) (x : 'a lanes) (y : 'b lanes) : 'c lanes =
  { low = f x.low y.low; high = f x.high y.high }
;;

(* the angles low / den and high / den of a turn *)
let angles ~(low : int) ~(high : int) (den : int) : Exact.turn lanes =
  { low = { num = low; den }; high = { num = high; den } }
;;

let zero_angle = angles ~low:0 ~high:0 1
let is_zero (angle : Exact.turn lanes) : bool = angle.low.num = 0 && angle.high.num = 0

let times (n : int) (angle : Exact.turn lanes) : Exact.turn lanes =
  map (Exact.times n) angle
;;

(* --- constants ---------------------------------------------------------------------- *)

let same_bits (x : float) (y : float) : bool =
  Int64.equal (Int64.bits_of_float x) (Int64.bits_of_float y)
;;

(* a constant by its value; the names K0, K1, .. follow the order in which the list first
   takes them *)
let constant (d : t) (x : float array) : value =
  match List.find_opt (fun (_, y) -> Array.for_all2 same_bits x y) d.consts with
  | Some (name, _) -> Const name
  | None -> const d (Printf.sprintf "K%d" (List.length d.consts)) x
;;

(* the constant of some factors: a zero among them has no sign *)
let factors (d : t) (x : float array) : value =
  constant d (Array.map (fun y -> y +. 0.) x)
;;

(* a real factor for each lane *)
let uniform (x : float lanes) : float array = [| x.low; x.low; x.high; x.high |]

(* what J does to the two parts of a value after it has exchanged them *)
let signs : direction -> float * float = function
  | Forward -> 1., -1.
  | Backward -> -1., 1.
;;

(* a real factor for each lane times J, for a value whose parts are already exchanged *)
let turning (direction : direction) (x : float lanes) : float array =
  let first, second = signs direction in
  [| first *. x.low; second *. x.low; first *. x.high; second *. x.high |]
;;

(* a mask that gives the high lane the signs (first, second) *)
let high_sign_mask (first, second) : float array =
  let sign_bit x = if x < 0. then -0. else 0. in
  [| 0.; 0.; sign_bit first; sign_bit second |]
;;

(* x / y, where y is made of rounded numbers. The sine and the cosine of an eighth of a turn
   are equal, but the quotient by the rounded one is the double next to 1. It is set to 1.
   Then p + t q is the rounded p + q, which is exactly 0 where the two cancel each other, as
   they often do in a transform of whole numbers. *)
let ratio (x : Exact.t) (y : Exact.t) : float =
  let quotient = Exact.to_float (Exact.div x y) in
  if Float.abs (Float.abs quotient -. 1.) <= Float.epsilon
  then Float.copy_sign 1. quotient
  else quotient
;;

let rounded (x : Exact.t) : Exact.t = Exact.of_float (Exact.to_float x)

(* --- sums and differences --------------------------------------------------------------
 * Every step is a binding of its own: the order of the bindings is the order of the
 * list. *)

(* x + y and x - y *)
let plus_minus d x y =
  let plus = add d x y in
  let minus = sub d x y in
  plus, minus
;;

(* x + f y and x - f y *)
let fused_plus_minus d x y f =
  let plus = fma d y f x in
  let minus = fnma d y f x in
  plus, minus
;;

(* a value that still lacks a real factor in each lane *)
type scaled =
  { value : value (* what the kernel has computed *)
  ; factor : Exact.t lanes (* the result is factor times value *)
  }

(* x + y and x - y *)
let scaled_plus_minus d x (y : scaled) =
  let factor = map Exact.to_float y.factor in
  if factor = both 1.
  then plus_minus d x y.value
  else fused_plus_minus d x y.value (factors d (uniform factor))
;;

(* --- the factor J: x + J m from q, which is m with its two parts exchanged ---------- *)

let exchanged d m = shuffle d m m 5

(* vaddsubpd subtracts the first part and adds the second one, which is x + i m *)
let plus_i d x q = push d (Arith "addsub") [ x; q ]
let minus_i d x q = fma d q (constant d [| 1.; -1.; 1.; -1. |]) x
let plus_turned d direction x q = (if direction = Forward then minus_i else plus_i) d x q
let minus_turned d direction x q = (if direction = Forward then plus_i else minus_i) d x q

(* x + J m and x - J m *)
let plus_minus_turned d direction x q =
  let plus = plus_turned d direction x q in
  let minus = minus_turned d direction x q in
  plus, minus
;;

(* f x + J m *)
let fma_turned d direction x f q =
  push d (Arith (if direction = Forward then "fmsubadd" else "fmaddsub")) [ x; f; q ]
;;

(* --- twiddles ----------------------------------------------------------------------- *)

type part =
  | Cosine
  | Sine

(* A twiddle cos a + J sin a for each lane, as a real factor times the rest: it is
   factor (1 + J t) where the cosine is taken out, and factor (t + J) where the sine is.
   The factor is the number that the rounded constants of the kernel give, and t is the
   other part divided by that number, not by the exact one: the rounding error of the
   factor then stays out of the other part. *)
type twiddle =
  { part : part (* what is taken out *)
  ; factor : Exact.t lanes (* that part, as the rounded constants give it *)
  ; t : float lanes (* the other part divided by the factor *)
  }

let exact_part = function
  | Cosine -> Exact.cos
  | Sine -> Exact.sin
;;

let twiddle_without part (factor : Exact.t lanes) angle : twiddle =
  let other = exact_part (if part = Cosine then Sine else Cosine) in
  { part; factor; t = map2 (fun a f -> ratio (other a) f) angle factor }
;;

(* the sine where a lane is at a quarter turn or next to it, the cosine elsewhere *)
let part_of angle : part =
  let vanishes a = Float.abs (Exact.to_float (Exact.cos a)) <= 0.09 in
  if vanishes angle.low || vanishes angle.high then Sine else Cosine
;;

let twiddle angle : twiddle =
  let part = part_of angle in
  twiddle_without part (map (fun a -> rounded (exact_part part a)) angle) angle
;;

(* the legs c and -c: x + x', and x - x' with its parts exchanged *)
let folded d leg c =
  let x = leg c in
  let x' = leg (-c) in
  let sum, difference = plus_minus d x x' in
  sum, exchanged d difference
;;

(* p + t J m and J m - t p, from the constants of t *)
let rotated_by d direction (p, q) ~turning_t ~minus_t =
  let sum = fma d q turning_t p in
  let turned = fma_turned d direction p minus_t q in
  sum, turned
;;

(* w x + conj(w) x' and J (w x - conj(w) x') from two folded legs *)
let rotated d direction (p, q) (w : twiddle) : scaled * scaled =
  let turning_t = factors d (turning direction w.t) in
  let sum, turned =
    match w.part with
    | Cosine ->
      let minus_t = factors d (uniform (map Float.neg w.t)) in
      rotated_by d direction (p, q) ~turning_t ~minus_t
    | Sine ->
      let sum = fma_turned d direction p (factors d (uniform w.t)) q in
      let turned = fms d q turning_t p in
      sum, turned
  in
  { value = sum; factor = w.factor }, { value = turned; factor = w.factor }
;;

(* How a quarter turn in the high lane alone gets its sign: from the constant of two fused
   operations, or from a sign flip before two additions. The first way has the fewest
   operations. The second has one more, but the ports of the multipliers get two fewer. *)
type quarter_turn =
  | Fused
  | Flipped

(* x0 + w x and x0 - w x, for a leg without a partner *)
let single_leg ?(quarter_turn = Fused) d direction x0 x angle =
  match Exact.quarter_turns angle.low, Exact.quarter_turns angle.high with
  | Some 0, Some 0 -> plus_minus d x0 x
  | Some 1, Some 1 -> plus_minus_turned d direction x0 (exchanged d x)
  | Some 0, Some 1 ->
    let y = shuffle d x x 6 in
    let first, second = signs direction in
    (match quarter_turn with
     | Fused -> fused_plus_minus d x0 y (constant d [| 1.; 1.; first; second |])
     | Flipped ->
       let mask = constant d (high_sign_mask (first, second)) in
       plus_minus d x0 (push d (Arith "xor") [ y; mask ]))
  | _ ->
    let w = twiddle angle in
    let q = exchanged d x in
    let value =
      match w.part with
      | Cosine -> fma d q (factors d (turning direction w.t)) x
      | Sine -> fma_turned d direction x (factors d (uniform w.t)) q
    in
    scaled_plus_minus d x0 { value; factor = w.factor }
;;

(* --- butterflies -----------------------------------------------------------------------
 * [leg] gives a leg by its number, which may be negative, and [angle] is that of leg 1.
 * [middle] is the leg without a partner where it already has its twiddle, up to a
 * factor. *)

(* the legs 0, 2, 1 and -1 of radix 4 *)
let radix4 ?quarter_turn ?middle d direction leg angle : value array =
  let x0 = leg 0 in
  let e0, e1 =
    match middle with
    | Some x2 -> scaled_plus_minus d x0 x2
    | None -> single_leg ?quarter_turn d direction x0 (leg 2) (times 2 angle)
  in
  let p, q = folded d leg 1 in
  if is_zero angle
  then (
    let y0, y2 = plus_minus d e0 p in
    let y1, y3 = plus_minus_turned d direction e1 q in
    [| y0; y1; y2; y3 |])
  else (
    let sum, turned = rotated d direction (p, q) (twiddle angle) in
    let y0, y2 = scaled_plus_minus d e0 sum in
    let y1, y3 = scaled_plus_minus d e1 turned in
    [| y0; y1; y2; y3 |])
;;

(* The legs 1, -1, 3 and -3 of radix 8: what they add to the outputs 0 .. 3 and subtract
   from the outputs 4 .. 7. Leg 3 lacks a multiple of the factor that leg 1 lacks, and the
   fused addition of the two multiplies by it. *)
let odd_legs d direction leg angle : scaled array =
  let legs1 = folded d leg 1 in
  let legs3 = folded d leg 3 in
  let w1 = twiddle angle in
  let sum1, turned1 = rotated d direction legs1 w1 in
  let angle3 = times 3 angle in
  let part3 = part_of angle3 in
  let multiple a f = Exact.of_float (ratio (exact_part part3 a) f) in
  let multiple = map2 multiple angle3 w1.factor in
  let w3 = twiddle_without part3 (map2 Exact.mul multiple w1.factor) angle3 in
  let sum3, turned3 = rotated d direction legs3 w3 in
  let y0, difference = scaled_plus_minus d sum1.value { sum3 with factor = multiple } in
  let turned_sum, y2 =
    scaled_plus_minus d turned1.value { turned3 with factor = multiple }
  in
  let y1 = add d difference turned_sum in
  let y3 = sub d turned_sum difference in
  let eighth_turn = map (fun f -> rounded (Exact.mul Exact.sqrt_half f)) w1.factor in
  [| { value = y0; factor = w1.factor }
   ; { value = y1; factor = eighth_turn }
   ; { value = y2; factor = w1.factor }
   ; { value = y3; factor = eighth_turn }
  |]
;;

(* the outputs m and m + 4 of radix 8, from the outputs of the even legs *)
let finish d (even : value array) out m (y : scaled) : unit =
  let plus, minus = scaled_plus_minus d even.(m) y in
  out m plus;
  out (m + 4) minus
;;

(* all outputs of radix 8 where no leg has a twiddle *)
let finish_plain d direction even leg out : unit =
  let pair c =
    let x = leg c in
    let x' = leg (-c) in
    plus_minus d x x'
  in
  let sum1, difference1 = pair 1 in
  let sum3, difference3 = pair 3 in
  let p, difference = plus_minus d sum1 sum3 in
  let q2 = exchanged d (sub d difference1 difference3) in
  let q = exchanged d (add d difference1 difference3) in
  let y0 = add d even.(0) p in
  out 0 y0;
  let y4 = sub d even.(0) p in
  out 4 y4;
  let y2, y6 = plus_minus_turned d direction even.(2) q2 in
  out 2 y2;
  out 6 y6;
  let y1 = plus_turned d direction difference q in
  let y3 = fms d q (constant d (turning direction (both 1.))) difference in
  finish d even out 1 { value = y1; factor = both Exact.sqrt_half };
  finish d even out 3 { value = y3; factor = both Exact.sqrt_half }
;;

(* the legs of radix 8; [out m y] takes output m *)
let radix8 ?quarter_turn ?middle d direction leg angle out : unit =
  let even_leg c = leg (2 * c) in
  let even = radix4 ?quarter_turn ?middle d direction even_leg (times 2 angle) in
  if is_zero angle
  then finish_plain d direction even leg out
  else (
    let odd = odd_legs d direction leg angle in
    List.iter (fun m -> finish d even out m odd.(m)) [ 0; 2; 1; 3 ])
;;

(* --- where the values stand --------------------------------------------------------- *)

let at base offset : address = { base; leg = 0; offset }
let modulo a n = ((a mod n) + n) mod n

(* the columns of the first pass, which are the legs of the last one *)
let columns = [ 0; 4; 2; -2; 1; -1; 3; -3 ]

(* the work area: a row holds one vector of each column *)
let work row column = at "w" (4 * ((8 * row) + modulo column 8))

(* A block of a list is a column of the first pass, 0 .. 7, or a row of the last one. *)
let first_row = 8

(* --- one transform: two neighbouring outputs in a vector ---------------------------- *)

(* a + b in the low lane and a - b in the high one, for two elements that stand in both *)
let sum_and_difference d a b = fma d b (constant d [| 1.; 1.; -1.; -1. |]) a

(* A transform of 4, 8 or 16 points as 2 x 2, 2 x 4 or 2 x 8. [element j] is its element j
   in both lanes; [out i] takes the outputs 2 i and 2 i + 1. *)
let column ?quarter_turn d direction points element out : unit =
  let half = points / 2 in
  let leg c =
    sum_and_difference d (element (modulo c points)) (element (modulo (c + half) points))
  in
  let angle = angles ~low:0 ~high:1 points in
  match points with
  | 4 ->
    let x0 = leg 0 in
    let x1 = leg 1 in
    let y0, y1 = single_leg ?quarter_turn d direction x0 x1 angle in
    out 0 y0;
    out 1 y1
  | 8 -> Array.iteri out (radix4 ?quarter_turn d direction leg angle)
  | _ -> radix8 ?quarter_turn d direction leg angle out
;;

(* Column 4 with its twiddle, for 4 or 8 points: its elements stand at the odd places of a
   transform of twice the length. *)
let middle_column d direction points element : scaled array =
  let twice = 2 * points in
  let at_place j = element (modulo j twice / 2) in
  let leg c = sum_and_difference d (at_place c) (at_place (c + points)) in
  let angle = angles ~low:0 ~high:1 twice in
  if points = 4
  then (
    let sum, turned = rotated d direction (folded d leg 1) (twiddle angle) in
    [| sum; turned |])
  else odd_legs d direction leg angle
;;

(* The quarter turns of column number [index], for a transform of [n] points. The choice
   decides how the operations are divided between the ports of the multipliers and those of
   the additions and shuffles; it was made by timing. *)
let quarter_turn_of n index =
  match n with
  | 32 -> Fused
  | 64 -> if index mod 2 = 0 then Fused else Flipped
  | _ -> Flipped
;;

let one_transform n direction : t =
  let d = create () in
  let input j = load_both d (at "in" (2 * modulo j n)) in
  let output k y = store d (at "out" (2 * k)) y in
  let quarter_turn index = quarter_turn_of n index in
  if n <= 16
  then
    column ~quarter_turn:(quarter_turn 0) d direction n input (fun i y ->
      output (2 * i) y)
  else (
    let points = n / 8 in
    let middle = Array.make (points / 2) None in
    let first_pass index c =
      d.block <- index;
      let element j = input (c + (8 * j)) in
      let keep row y = store d (work row c) y in
      let keep_scaled row (y : scaled) =
        middle.(row) <- Some y.factor;
        keep row y.value
      in
      if c = 4 && points <= 8
      then Array.iteri keep_scaled (middle_column d direction points element)
      else column ~quarter_turn:(quarter_turn index) d direction points element keep
    in
    let last_pass row factor =
      d.block <- first_row + row;
      let leg c = load d (work row c) in
      let middle = Option.map (fun factor -> { value = leg 4; factor }) factor in
      let k = 2 * row in
      let angle = angles ~low:k ~high:(k + 1) n in
      radix8 ?middle d direction leg angle (fun m y -> output (k + (points * m)) y)
    in
    List.iteri first_pass columns;
    Array.iteri last_pass middle);
  d
;;

(* --- transforms side by side: one element of two transforms in a vector ------------- *)

let four_points d direction element out : unit =
  let pair j =
    let a = element j in
    let b = element (j + 2) in
    plus_minus d a b
  in
  let sum0, difference0 = pair 0 in
  let sum1, difference1 = pair 1 in
  let y0 = add d sum0 sum1 in
  out 0 y0;
  let y2 = sub d sum0 sum1 in
  out 2 y2;
  let y1, y3 = plus_minus_turned d direction difference0 (exchanged d difference1) in
  out 1 y1;
  out 3 y3
;;

let eight_points d direction element out : unit =
  radix8 d direction element zero_angle out
;;

(* 16 points as 2 x 8: the sums of two elements 8 apart have the even outputs, the
   differences the odd ones. *)
let sixteen_points d direction element out : unit =
  let pair c =
    let a = element c in
    let b = element (c + 8) in
    (* the element that stands first in the array is loaded first *)
    let sum = if c >= 0 then add d a b else add d b a in
    let difference = sub d a b in
    c, (sum, difference)
  in
  let pairs = List.map pair [ 0; 4; 1; -1; 2; -2; 3; -3 ] in
  let sum c = fst (List.assoc c pairs) in
  let difference c = snd (List.assoc c pairs) in
  radix8 d direction sum zero_angle (fun i y -> out (2 * i) y);
  radix8 d direction difference (angles ~low:1 ~high:1 16) (fun i y ->
    out ((2 * i) + 1) y)
;;

let side_by_side_points = function
  | 4 -> four_points
  | 8 -> eight_points
  | _ -> sixteen_points
;;

(* [lanes]: the transforms of the batch, so the distance from one element to the next *)
let side_by_side n lanes direction : t =
  let d = create () in
  let input j = load d (at "in" (2 * lanes * modulo j n)) in
  let output j y = store d (at "out" (2 * lanes * j)) y in
  if n <= 16
  then side_by_side_points n d direction input output
  else (
    let points = n / 8 in
    let first_pass index c =
      d.block <- index;
      let element j = input (c + (8 * j)) in
      side_by_side_points points d direction element (fun row y -> store d (work row c) y)
    in
    List.iteri first_pass columns;
    for row = 0 to points - 1 do
      d.block <- first_row + row;
      let leg c = load d (work row c) in
      let angle = angles ~low:row ~high:row n in
      radix8 d direction leg angle (fun m y -> output (row + (points * m)) y)
    done);
  d
;;

(* --- 8 and 16 points alone -------------------------------------------------------------
 * A call does one transform, so its longest chain of operations counts as well as their
 * number on each port, and the lists differ from those of the batches. One constant serves
 * both results of a pair: the signs of J go in together with the cosine. For 16 points
 * some additions are fused operations with a factor of one, which run on the ports of the
 * multipliers. *)

(* sum_and_difference by a sign flip and an addition *)
let flipped_sum_and_difference d a b =
  add d a (push d (Arith "xor") [ b; constant d (high_sign_mask (-1., -1.)) ])
;;

(* The last butterfly: the outputs k, k + n/4, k + n/2 and k + 3n/4 from the results [x0]
   and [x1] of the legs 0 and 2 and from the legs 1 and -1, folded. *)
let last_step d direction (x0, x1) (p, q) angle : value array =
  let w = twiddle angle in
  let cosine = map Exact.to_float w.factor in
  let turning_t = constant d (turning direction w.t) in
  let sum = fma d q turning_t p in
  let turned = fnma d p turning_t q in
  let y0, y2 = fused_plus_minus d x0 sum (constant d (uniform cosine)) in
  let y1, y3 = fused_plus_minus d x1 turned (constant d (turning direction cosine)) in
  [| y0; y1; y2; y3 |]
;;

let quarter_turn_above = angles ~low:0 ~high:1 4

let eight_alone direction : t =
  let d = create () in
  let element j = load_both d (at "in" (2 * j)) in
  let half j = sum_and_difference d (element j) (element (j + 4)) in
  let x0 = half 0 in
  let x2 = half 2 in
  let x1 = half 1 in
  let x7 = flipped_sum_and_difference d (element 7) (element 3) in
  let even = single_leg ~quarter_turn:Flipped d direction x0 x2 quarter_turn_above in
  let p, difference = plus_minus d x1 x7 in
  let q = exchanged d difference in
  let y = last_step d direction even (p, q) (angles ~low:0 ~high:1 8) in
  Array.iteri (fun i y -> store d (at "out" (4 * i)) y) y;
  d
;;

(* Split radix. The even elements are a transform of 8 points. The elements 4 j + 1 and
   4 j - 1 share a rotation: their sums and their differences, two of each, go through a
   butterfly of their own, and then the rotation adds them to the outputs of the 8
   points. *)
let sixteen_alone direction : t =
  let d = create () in
  let one = Const Zcp_stage.one_name in
  let element j = load_both d (at "in" (2 * modulo j 16)) in
  let half j = sum_and_difference d (element j) (element (j + 8)) in
  let flipped_half j = flipped_sum_and_difference d (element j) (element (j + 8)) in
  let x0 = half 0 in
  let x4 = half 4 in
  let x2 = half 2 in
  let x14 = flipped_half 14 in
  let even = single_leg d direction x0 x4 quarter_turn_above in
  let p = fma d x2 one x14 in
  let q = exchanged d (sub d x2 x14) in
  let eight = last_step d direction even (p, q) (angles ~low:0 ~high:1 8) in
  let x1 = half 1 in
  let x15 = half 15 in
  let x5 = half 5 in
  let x3 = flipped_half 3 in
  let sum1 = fma d x1 one x15 in
  let difference1 = fms d x1 one x15 in
  let sum5 = add d x5 x3 in
  let difference5 = fms d x5 one x3 in
  let p0, p1 = single_leg d direction sum1 sum5 quarter_turn_above in
  (* The differences are wanted with their parts exchanged. In the high lane the quarter
     turn exchanges them too, so there only the signs remain. *)
  let q0, q1 =
    let first, second = signs direction in
    let turned5 =
      let y = shuffle d difference5 difference5 9 in
      push d (Arith "xor") [ y; constant d (high_sign_mask (second, first)) ]
    in
    plus_minus d (exchanged d difference1) turned5
  in
  let store_from k = Array.iteri (fun i y -> store d (at "out" (2 * (k + (4 * i)))) y) in
  let angle k = angles ~low:k ~high:(k + 1) 16 in
  store_from 0 (last_step d direction (eight.(0), eight.(2)) (p0, q0) (angle 0));
  store_from 2 (last_step d direction (eight.(1), eight.(3)) (p1, q1) (angle 2));
  d
;;

(* --- the last stage of 512 points ------------------------------------------------------
 * The first pass is 8 columns of 64 points, each a whole transform. The last stage is 32
 * turns of a loop, one vector of each column, and its factors stand in a table. *)

(* The factors of one turn, by name and in the order of the table. [angle] is that of leg
   1. "tan" stands for t in p + t J m, "back" for -t in J m - t p. *)
let factors_of_turn direction angle : (string * float array) list =
  let values f = map (fun a -> Exact.to_float (f a)) angle in
  let sine n = values (fun a -> Exact.sin (Exact.times n a)) in
  let cosine n = values (fun a -> Exact.cos (Exact.times n a)) in
  let tangent n =
    values (fun a ->
      Exact.div (Exact.sin (Exact.times n a)) (Exact.cos (Exact.times n a)))
  in
  let ratio3 = values (fun a -> Exact.div (Exact.cos (Exact.times 3 a)) (Exact.cos a)) in
  let eighth_turn = values (fun a -> Exact.mul Exact.sqrt_half (Exact.cos a)) in
  let pair n =
    let t = tangent n in
    [ Printf.sprintf "tan%d" n, turning direction t
    ; Printf.sprintf "back%d" n, uniform (map Float.neg t)
    ]
  in
  let table =
    [ "sin4", turning direction (sine 4); "cos4", uniform (cosine 4) ]
    @ pair 2
    @ [ "cos2", uniform (cosine 2) ]
    @ pair 1
    @ pair 3
    @ [ "ratio3", uniform ratio3
      ; "cos1", uniform (cosine 1)
      ; "eighth_turn", uniform eighth_turn
      ]
  in
  List.map (fun (name, x) -> name, Array.map (fun y -> y +. 0.) x) table
;;

(* the factors of all turns, one after another *)
let factor_table direction : float array list =
  let turn i = factors_of_turn direction (angles ~low:(2 * i) ~high:((2 * i) + 1) 512) in
  List.concat_map (fun i -> List.map snd (turn i)) (List.init 32 Fun.id)
;;

let last_stage_of_512 direction : t =
  let d = create () in
  let leg c = load d (at "x" (128 * modulo c 8)) in
  let output m y = store d (at "out" (128 * m)) y in
  let factor name = Const name in
  let pair n legs =
    let turning_t = factor (Printf.sprintf "tan%d" n) in
    let minus_t = factor (Printf.sprintf "back%d" n) in
    rotated_by d direction legs ~turning_t ~minus_t
  in
  let x4 = leg 4 in
  let q4 = exchanged d x4 in
  let x4 = fma d q4 (factor "sin4") (mul d x4 (factor "cos4")) in
  let a0, a1 = plus_minus d (leg 0) x4 in
  let sum2, turned2 = pair 2 (folded d leg 2) in
  let e0, e2 = fused_plus_minus d a0 sum2 (factor "cos2") in
  let e1, e3 = fused_plus_minus d a1 turned2 (factor "cos2") in
  let sum1, turned1 = pair 1 (folded d leg 1) in
  let sum3, turned3 = pair 3 (folded d leg 3) in
  let y0, difference = fused_plus_minus d sum1 sum3 (factor "ratio3") in
  let turned_sum, y2 = fused_plus_minus d turned1 turned3 (factor "ratio3") in
  let y1 = add d difference turned_sum in
  let y3 = sub d turned_sum difference in
  let finish m e y name =
    let plus, minus = fused_plus_minus d e y (factor name) in
    output m plus;
    output (m + 4) minus
  in
  finish 0 e0 y0 "cos1";
  finish 1 e1 y1 "eighth_turn";
  finish 2 e2 y2 "cos1";
  finish 3 e3 y3 "eighth_turn";
  d
;;

(* --- orders ----------------------------------------------------------------------------
 * As in Zcp_orders: from a position in the text to the operation written there. The tables
 * of 8 and 16 points give the loads their places as well, so they count all operations of
 * the list; that of 512 points leaves the loads out, as Zcp_ir does.
 * In the files of 512 points GCC's scheduling after the register allocation is on. There the
 * order decides which values are alive at the same time, and GCC the last places. *)

let order_of_8 =
  [| 10; 9; 7; 11; 12; 1; 6; 8; 3; 4; 0; 5; 18; 2; 17; 13; 14; 19; 15; 20; 21; 16; 24;
     27; 25; 22; 23; 29; 28; 26 |]
[@@ocamlformat "disable"]

let order_of_16 =
  [| 32; 34; 7; 36; 10; 4; 3; 9; 11; 31; 25; 33; 29; 12; 35; 37; 40; 41; 6; 8; 16; 42;
     0; 1; 28; 17; 45; 26; 18; 27; 5; 2; 30; 13; 38; 39; 47; 20; 43; 44; 19; 46; 15; 14;
     22; 49; 60; 48; 51; 55; 54; 57; 21; 23; 50; 63; 62; 61; 24; 68; 64; 53; 66; 58; 65;
     69; 67; 52; 56; 59 |]
[@@ocamlformat "disable"]

let order_of_512 =
  [| 20; 1; 15; 6; 16; 7; 0; 2; 14; 21; 19; 23; 18; 26; 17; 5; 8; 22; 3; 25; 4; 27; 11;
     39; 9; 29; 13; 12; 24; 10; 28; 41; 30; 32; 31; 42; 38; 34; 36; 43; 35; 45; 37; 44;
     40; 33 |]
[@@ocamlformat "disable"]

(* --- C text: statements ------------------------------------------------------------- *)

(* a pointer to doubles, moved by [offset] *)
let moved pointer offset =
  if offset = 0
  then pointer
  else if offset > 0
  then Printf.sprintf "%s + %d" pointer offset
  else Printf.sprintf "%s - %d" pointer (-offset)
;;

(* [shift]: the transform begins that many doubles after the pointers in and out; [work]:
   the name of its work area *)
let place ?(shift = 0) ?(work = "w") (a : address) : string =
  if a.base = "w" then moved work a.offset else moved a.base (a.offset + shift)
;;

(* [aligned]: the bases that stand on lines of their own; the caller's arrays may stand
   anywhere *)
let style ?(temp = "v") ?(const = Fun.id) ?(aligned = [ "w" ]) at : style =
  let access name base = if List.mem base aligned then name else name ^ "u" in
  { at
  ; bytes = false
  ; load = access "load"
  ; store = access "store"
  ; const
  ; temp = Printf.sprintf "%s%d" temp
  }
;;

let block b (ops : op list) : op list = List.filter (fun (o : op) -> o.block = b) ops

let blocks ~first ~count (ops : op list) : op list =
  List.filter (fun (o : op) -> o.block >= first && o.block < first + count) ops
;;

(* the statements in an order that gives the loads their places too *)
let statements_with_loads_in_order (order : int array) (y : style) (ops : op list)
  : string list
  =
  let all = Array.of_list ops in
  let name = function
    | Const c -> y.const c
    | Temp i -> y.temp i
  in
  let line i = statement y all.(i) (List.map name all.(i).args) in
  if Array.length order <> Array.length all
  then invalid_arg "Zcp_short: an order of another length";
  List.map line (Array.to_list order)
;;

(* --- C text: functions -------------------------------------------------------------- *)

(* a function without its name *)
type func =
  { args : string (* the arguments with their types *)
  ; body : string (* the text between the braces *)
  ; main : string list (* the statements that the header's figures count *)
  ; consts : (string * float array) list (* the constants that it reads *)
  }

let aligned_doubles name count =
  Printf.sprintf "double %s[%d] __attribute__((aligned(64)));" name count
;;

(* a block in braces, [margin] spaces from the edge *)
let braces margin lines =
  let edge = String.make margin ' ' in
  edge ^ "{\n" ^ indent (margin + 4) lines ^ edge ^ "}\n"
;;

(* one transform, in a function that a plan holds as its executor *)
let alone (d : t) order : func =
  let main = statements_with_loads_in_order order (style place) (ops d) in
  { args = Zcp_file.executor_args
  ; body = indent 4 ([ "(void)plan;"; "(void)dir;" ] @ main @ [ "return 0;" ])
  ; main
  ; consts = d.consts
  }
;;

let batch_args = "const double *in, double *out, size_t K"

(* 8 points: two transforms in one turn of the loop, for fewer steps of the counters *)
let batch_of_two (d : t) : func =
  let transform shift = statements (style (place ~shift)) (ops d) in
  let main = transform 0 in
  { args = batch_args
  ; body =
      "    for (; K >= 2; K -= 2, in += 32, out += 32) {\n"
      ^ braces 8 main
      ^ braces 8 (transform 16)
      ^ "    }\n    if (K) {\n"
      ^ indent 8 main
      ^ "    }\n"
  ; main = main @ transform 16
  ; consts = d.consts
  }
;;

let batch n (d : t) : func =
  let main = statements (style place) (ops d) in
  let step = 2 * n in
  { args = batch_args
  ; body =
      (if n <= 16 then "" else indent 4 [ aligned_doubles "w" (2 * n) ])
      ^ Printf.sprintf "    for (; K; K--, in += %d, out += %d) {\n" step step
      ^ indent 8 main
      ^ "    }\n"
  ; main
  ; consts = d.consts
  }
;;

(* The last pass of a transform and the first pass of the next one in one turn of the loop,
   a row of the one after some columns of the other. The first pass does not wait for the
   last pass of the transform before, so it fills the time in which that one waits for its
   own results. Each transform has a work area. *)
let overlapped_batch n (d : t) : func =
  let ops = ops d in
  let step = 2 * n in
  let rows = n / 16 in
  let columns_per_row = 8 / rows in
  let now = style (place ~work:"now") in
  let next = style ~temp:"n" (place ~shift:step ~work:"next") in
  let first_pass y first count = statements y (blocks ~first ~count ops) in
  let last_pass first count =
    statements now (blocks ~first:(first_row + first) ~count ops)
  in
  let main =
    List.concat
      (List.init rows (fun row ->
         first_pass next (columns_per_row * row) columns_per_row @ last_pass row 1))
  in
  let hide = "__asm__ volatile(\"\" : \"+r\"(now), \"+r\"(next) : : \"memory\");" in
  { args = batch_args
  ; body =
      indent
        4
        [ aligned_doubles "w" (2 * step)
        ; Printf.sprintf "double *now = w, *next = w + %d;" step
        ; "if (!K) return;"
        ]
      ^ braces 4 (first_pass now 0 8)
      ^ Printf.sprintf "    for (; K > 1; K--, in += %d, out += %d) {\n" step step
      ^ indent
          8
          ([ "/* without this GCC carries the values of the work areas from turn to turn \
              in a"
           ; " * second set of places on the stack */"
           ; hide
           ]
           @ main
           @ [ "double *const done = now;"; "now = next;"; "next = done;" ])
      ^ "    }\n"
      ^ indent 4 [ hide ]
      ^ braces 4 (last_pass 0 rows)
  ; main
  ; consts = d.consts
  }
;;

(* How many pairs of transforms go through a column of the first pass, and through a row of
   the last one, together. A cache line holds two pairs where the array begins on a line. In
   a wide batch the elements of a transform lie so far apart that they share few sets of the
   L1, and a line would leave it before its other pair comes. The numbers were found by
   timing. *)
let pairs_together n lanes =
  match n, lanes with
  | 32, _ -> 2
  | 64, 32 -> 2
  | 64, 64 -> 4
  | 128, (16 | 32) -> 2
  | 128, 64 -> 4
  | _ -> 1
;;

(* the loop over the pairs of lanes *)
let side_by_side_batch n ~together (d : t) : func =
  let ops = ops d in
  let main = statements (style place) ops in
  let work_doubles = 4 * n in
  (* a column or a row as a loop over the pairs *)
  let part b =
    let is_column = b < first_row in
    let pointer = function
      | "in" -> "from"
      | "out" -> "to"
      | _ -> "work"
    in
    let y = style (fun a -> moved (pointer a.base) a.offset) in
    Zcp_stage.once
    ^ Printf.sprintf "        for (int pair = 0; pair < %d; pair++) {\n" together
    ^ indent
        12
        ([ (if is_column
            then "const double *from = in + 4 * pair;"
            else "double *to = out + 4 * pair;")
         ; Printf.sprintf
             "%sdouble *work = w + %d * pair;"
             (if is_column then "" else "const ")
             work_doubles
         ]
         @ statements y (block b ops))
    ^ "        }\n"
  in
  { args = "const double *in, double *out, int pairs"
  ; body =
      (if n <= 16 then "" else indent 4 [ aligned_doubles "w" (work_doubles * together) ])
      ^ Zcp_stage.once
      ^ (if together = 1
         then "    for (; pairs > 0; pairs--, in += 4, out += 4) {\n"
         else
           Printf.sprintf
             "    for (; pairs > 0; pairs -= %d, in += %d, out += %d) {\n"
             together
             (4 * together)
             (4 * together))
      ^ (if together = 1
         then indent 8 main
         else String.concat "" (List.init (first_row + (n / 8)) part))
      ^ "    }\n"
  ; main
  ; consts = d.consts
  }
;;

(* 512 points. [in_place]: the middle values stand in an array on the stack, so the output
   may be the input; else they stand in the output. *)
let two_passes_of_512 ~in_place direction : func =
  let column = one_transform 64 direction in
  let column_place (a : address) =
    match a.base with
    | "in" -> if a.offset = 0 then "first" else moved "from" (8 * a.offset)
    | "out" -> moved "to" a.offset
    | _ -> moved "w" a.offset
  in
  let column_lines = statements (style column_place) (ops column) in
  let names = List.map fst (factors_of_turn direction zero_angle) in
  let factor name =
    let rec index i = function
      | [] -> invalid_arg "Zcp_short: a factor that is not in the table"
      | n :: rest -> if n = name then i else index (i + 1) rest
    in
    Printf.sprintf "_mm256_load_pd(%s)" (moved "t" (4 * index 0 names))
  in
  let last_lines =
    statements
      ~order:order_of_512
      (style ~const:factor ~aligned:(if in_place then [ "x" ] else []) place)
      (ops (last_stage_of_512 direction))
  in
  let middle = if in_place then "middle" else "out" in
  let place_of c =
    Printf.sprintf "{ %d, %d, %d }" (2 * c) (2 * modulo c 512) (128 * modulo c 8)
  in
  { args = "const double *in, double *out"
  ; body =
      indent
        4
        ([ "/* element j of a column stands at from + 16 j, but element 0 at first: from \
            lies in"
         ; " * front of the array for the columns -1, -2 and -3 */"
         ; "static const struct { int from, first, to; } columns[8] = {"
         ]
         @ List.map (fun c -> "    " ^ place_of c ^ ",") columns
         @ [ "};" ]
         @ (if in_place then [ aligned_doubles "middle" 1024 ] else [])
         @ [ aligned_doubles "w" 128 ])
      ^ Zcp_stage.once
      ^ "    for (int c = 0; c < 8; c++) {\n"
      ^ indent
          8
          ([ "const double *from = in + columns[c].from, *first = in + columns[c].first;"
           ; Printf.sprintf "double *to = %s + columns[c].to;" middle
           ]
           @ column_lines)
      ^ "    }\n"
      ^ indent 4 [ Printf.sprintf "const double *x = %s, *t = factors;" middle ]
      ^ Zcp_stage.once
      ^ Printf.sprintf
          "    for (int i = 32; i; i--, x += 4, out += 4, t += %d) {\n"
          (4 * List.length names)
      ^ indent 8 last_lines
      ^ "    }\n"
  ; main = column_lines @ last_lines
  ; consts = column.consts
  }
;;

(* --- kernel files ------------------------------------------------------------------- *)

(* a setting of GCC for the whole file; [reason] says why the file needs it *)
let gcc_setting ~reason setting =
  Printf.sprintf
    "/* %s */\n\
     #if defined(__GNUC__) && !defined(__clang__)\n\
     #pragma GCC optimize(\"%s\")\n\
     #endif\n"
    reason
    setting
;;

(* the constant one by reference, as in the kernels of Zcp_stage *)
let one_by_reference =
  Zcp_stage.constants [ { lines = []; consts = []; one = true; held = false } ]
;;

let table_text name (vectors : float array list) =
  let line x = String.concat ", " (List.map literal (Array.to_list x)) ^ "," in
  Printf.sprintf
    "static const double %s[%d] __attribute__((aligned(64))) = {\n%s};\n"
    name
    (4 * List.length vectors)
    (indent 4 (List.map line vectors))
;;

(* [setting]: lines for GCC between the includes and the code; [table]: C text in front of
   the function. SWAP is the instruction by its name: with GCC 15 the kernels of this module,
   taken together, then have fewer operands on the stack than with the intrinsic, although
   some of them have more. *)
let kernel_file
      ?(setting = "")
      ?(table = "")
      ~name
      ~title
      ~computes
      ~what
      direction
      (f : func)
  : Zcp_file.t
  =
  let symbol =
    Printf.sprintf "%s_%s%s" name (Zcp_stage.word direction) (Zcp_stage.isa_suffix ())
  in
  let code =
    Printf.sprintf "%s %s(%s)\n{\n%s}\n" (Zcp_file.result f.args) symbol f.args f.body
  in
  let one = if Zcp_stage.reads f.main Zcp_stage.one_name then one_by_reference else "" in
  { symbol
  ; others = []
  ; args = f.args
  ; title
  ; computes
  ; loop = Some (what, counted (String.concat "\n" f.main))
  ; code =
      includes
      ^ setting
      ^ shuffle_macros ~by_name:[ "SWAP" ] code
      ^ one
      ^ const_lines f.consts
      ^ table
      ^ "\n"
      ^ code
  }
;;

(* --- the paragraphs of the headers --- *)

(* what one transform is *)
let transform_text n direction =
  let word, sign = if direction = Forward then "forward", "-" else "backward", "+" in
  Printf.sprintf
    "the sum over j of x[j] exp(%s2*pi*i*j*k/%d), k = 0 .. %d: the %s DFT in natural \
     order, without a factor"
    sign
    n
    (n - 1)
    word
;;

(* what goes in and what comes out, for one transform *)
let one_transform_text n direction =
  Printf.sprintf
    "in holds the %d values x[j] of one transform, and out receives %s."
    n
    (transform_text n direction)
;;

let values_text = "All values are complex numbers, the real part first."

let same_array_text =
  "out may be in, but must not overlap it in another way. No array has to be aligned."
;;

let two_outputs_text =
  "A vector holds two neighbouring outputs, k and k + 1. The first butterflies take the \
   sum of two elements into the low lane and their difference into the high one, so no \
   value has to cross from lane to lane."
;;

(* whether a pair of the last pass of [n] points takes the sine out of its twiddle *)
let takes_sine n =
  let part_at row c = part_of (times c (angles ~low:row ~high:row n)) in
  List.exists
    (fun row -> List.exists (fun c -> part_at row c = Sine) [ 1; 2; 3 ])
    (List.init (n / 8) Fun.id)
;;

let pairs_text ~sine =
  Printf.sprintf
    "The legs of the last butterflies are the columns 0, 4, 2, -2, 1, -1, 3 and -3. \
     Column -c starts c elements before the end of the transform, and its twiddle is the \
     conjugate of column c's: the two are added and subtracted first, and the cosine%s \
     that this leaves goes into the fused operations of the next butterfly."
    (if sine then ", or near a quarter turn the sine," else "")
;;

let passes_text n ~vector_of_lanes ~work_bytes =
  Printf.sprintf
    "Two passes: transforms of %d points in 8 columns, whose results stand in a work \
     area of %d bytes on the stack, and then %d rows of %s."
    (n / 8)
    work_bytes
    (if vector_of_lanes then n / 8 else n / 16)
    (if vector_of_lanes then "one butterfly of radix 8" else "two butterflies of radix 8")
;;

let alone_kernel n d order direction =
  kernel_file
    ~setting:keep_order
    ~name:(Printf.sprintf "zcp_n%d_one" n)
    ~title:(Printf.sprintf "one transform of %d points" n)
    ~computes:
      [ one_transform_text n direction
      ; values_text ^ " " ^ same_array_text
      ; two_outputs_text
      ; "The arguments are those of a plan's executor, so that vfft_execute can jump \
         straight to this function: plan and dir are not read, and the result is 0."
      ]
    ~what:"the whole transform"
    direction
    (alone (d direction) order)
;;

let whole_512 ~in_place direction =
  kernel_file
    ~setting:
      (gcc_setting
         ~reason:
           "The first pass stands in the order in which its butterflies were built, so \
            this file needs\n\
           \ * GCC's scheduling after the register allocation."
         "schedule-insns2")
    ~table:(table_text "factors" (factor_table direction))
    ~name:(if in_place then "zcp_n512_same" else "zcp_n512_one")
    ~title:
      ("a transform of 512 points"
       ^
       if in_place
       then ", in place or from one array to another"
       else " from one array to another")
    ~computes:
      [ one_transform_text 512 direction
      ; (values_text
         ^
         if in_place
         then
           " The middle values stand in 8192 bytes on the stack, so out may be in, but \
            it must not overlap it in another way. No array has to be aligned."
         else
           " The middle values stand in out, so out must not overlap in. No array has to \
            be aligned.")
      ; "The first pass takes 8 columns of 64 points, each a transform of its own in two \
         passes with a work area of 1024 bytes on the stack. The last stage is 32 turns \
         of a loop, each with two butterflies of radix 8."
      ; two_outputs_text
      ; pairs_text ~sine:false
      ; "The table holds 12 vectors for each turn i of that loop, and their two lanes \
         belong to the angles a = 2 i / 512 and (2 i + 1) / 512 of a full turn: sin(4a), \
         cos(4a), tan(2a), -tan(2a), cos(2a), tan(a), -tan(a), tan(3a), -tan(3a), \
         cos(3a) / cos(a), cos(a), sqrt(1/2) cos(a). The sine and the positive tangents \
         carry the signs of a multiplication by i or -i."
      ]
    ~what:"both loops, each statement once"
    direction
    (two_passes_of_512 ~in_place direction)
;;

let batch_kernel n direction =
  let d = one_transform n direction in
  let overlapped = n >= 64 in
  let func =
    if n = 8
    then batch_of_two d
    else if overlapped
    then overlapped_batch n d
    else batch n d
  in
  kernel_file
    ~setting:
      (if overlapped
       then
         gcc_setting
           ~reason:
             "Without this GCC copies the constants to the stack when the function \
              starts."
           "no-gcse"
       else "")
    ~name:(Printf.sprintf "zcp_n%d_batch" n)
    ~title:(Printf.sprintf "transforms of %d points, one after another in the memory" n)
    ~computes:
      ([ Printf.sprintf
           "in holds K transforms of %d values x[j], one transform after another, and \
            out receives in the same places %s. K may be 0."
           n
           (transform_text n direction)
       ; values_text ^ " " ^ same_array_text
       ; two_outputs_text
       ]
       @ (if n <= 16
          then []
          else
            [ passes_text n ~vector_of_lanes:false ~work_bytes:(16 * n)
            ; pairs_text ~sine:(takes_sine n)
            ])
       @
       if overlapped
       then
         [ "The last pass of a transform and the first pass of the next one stand in one \
            turn of the loop, a row of the one after some columns of the other. The \
            first pass does not wait for the transform before it. Each of the two \
            transforms has a work area of its own."
         ]
       else [])
    ~what:
      ("one turn of the loop: "
       ^
       if n = 8
       then "2 transforms"
       else if overlapped
       then "the first pass of a transform and the last pass of the one before"
       else "1 transform")
    direction
    func
;;

let side_kernel n lanes direction =
  let together = pairs_together n lanes in
  kernel_file
    ~setting:
      (gcc_setting
         ~reason:
           "The statements stand in an order that keeps few values alive, every load \
            just before its\n\
           \ * first use: GCC's scheduling after the register allocation would change it."
         "no-schedule-insns2")
    ~name:(Printf.sprintf "zcv_n%d_k%d" n lanes)
    ~title:(Printf.sprintf "transforms of %d points, %d of them side by side" n lanes)
    ~computes:
      ([ Printf.sprintf
           "%d transforms stand side by side: x[j] of transform v is the value %d j + v \
            of in. out receives in the same arrangement %s."
           lanes
           lanes
           (transform_text n direction)
       ; (Printf.sprintf
            "The call does the transforms 0 .. 2 pairs - 1 from the pointers on: pairs \
             is %d for all of them, and a part of the batch is done with in and out \
             moved to its first transform."
            (lanes / 2)
          ^
          if together = 1
          then ""
          else
            Printf.sprintf
              " pairs has to be a multiple of %d: so many pairs go through a column of \
               the first pass, and through a row of the last one, together. A cache line \
               holds two pairs: where in and out begin on a line of 64 bytes, no line is \
               read or written in more than one turn of the outer loop."
              together)
       ; values_text ^ " " ^ same_array_text
       ; "A vector holds one element of two neighbouring transforms, so its two lanes \
          have the same twiddle."
       ]
       @
       if n <= 16
       then []
       else
         [ passes_text n ~vector_of_lanes:true ~work_bytes:(32 * n * together)
         ; pairs_text ~sine:(takes_sine n)
         ])
    ~what:
      (if together = 1
       then "one turn of the loop: 2 transforms"
       else "2 transforms, one turn of every inner loop")
    direction
    (side_by_side_batch n ~together (side_by_side n lanes direction))
;;

let kernels () : Zcp_file.t list =
  let both_ways = Zcp_stage.both_ways in
  let batches = [ 8; 16; 32; 64; 128 ] in
  List.concat
    [ both_ways (alone_kernel 8 eight_alone order_of_8)
    ; both_ways (alone_kernel 16 sixteen_alone order_of_16)
    ; both_ways (whole_512 ~in_place:false)
    ; both_ways (whole_512 ~in_place:true)
    ; List.concat_map (fun n -> both_ways (batch_kernel n)) batches
    ; List.concat_map
        (fun n ->
           List.concat_map
             (fun lanes -> both_ways (side_kernel n lanes))
             [ 4; 8; 16; 32; 64 ])
        batches
    ]
;;
