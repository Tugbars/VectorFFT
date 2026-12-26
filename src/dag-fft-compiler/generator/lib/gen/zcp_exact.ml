(* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın *)
(* zcp_exact.ml - cosines and sines of rational turns, their products and quotients,
 * rounded once to a double.
 *
 * The kernels of Zcp_short take the cosine out of a rotation, so most of their constants
 * are not cosines and sines but quotients and products of them: a tangent, the ratio of
 * two cosines, sqrt(1/2) times a cosine. In double precision every step of such a
 * calculation rounds. Here a number is the sum of two doubles, about 106 bits, and only
 * the last step rounds to one double.
 *
 * An angle is a rational number of turns. It is reduced to the nearest quarter turn in
 * whole numbers, so the cosine and the sine of a quarter turn are exactly 0, 1 or -1. *)

(* the number hi + lo *)
type t =
  { hi : float (* the double nearest to the number *)
  ; lo : float (* what that double lacks *)
  }

let of_float (x : float) : t = { hi = x; lo = 0. }
let of_int (n : int) : t = of_float (float_of_int n)

(* the nearest double; a zero has no sign *)
let to_float (x : t) : float = x.hi +. 0.

(* --- sums and products of two doubles, without an error ----------------------------- *)

(* a + b, where a is the larger one or both are 0 *)
let ordered_sum (a : float) (b : float) : t =
  let hi = a +. b in
  { hi; lo = b -. (hi -. a) }
;;

let sum (a : float) (b : float) : t =
  let hi = a +. b in
  let of_b = hi -. a in
  let of_a = hi -. of_b in
  { hi; lo = a -. of_a +. (b -. of_b) }
;;

let product (a : float) (b : float) : t =
  let hi = a *. b in
  { hi; lo = Float.fma a b (-.hi) }
;;

(* --- arithmetic --------------------------------------------------------------------- *)

let negate (x : t) : t = { hi = -.x.hi; lo = -.x.lo }

let add (x : t) (y : t) : t =
  let high = sum x.hi y.hi in
  let low = sum x.lo y.lo in
  let joined = ordered_sum high.hi (high.lo +. low.hi) in
  ordered_sum joined.hi (joined.lo +. low.lo)
;;

let sub (x : t) (y : t) : t = add x (negate y)

let mul (x : t) (y : t) : t =
  let high = product x.hi y.hi in
  ordered_sum high.hi (high.lo +. ((x.hi *. y.lo) +. (x.lo *. y.hi)))
;;

(* long division: each step gives the next 53 bits of the quotient *)
let div (x : t) (y : t) : t =
  let first = x.hi /. y.hi in
  let rest = sub x (mul (of_float first) y) in
  let second = rest.hi /. y.hi in
  let rest = sub rest (mul (of_float second) y) in
  let third = rest.hi /. y.hi in
  add (ordered_sum first second) (of_float third)
;;

(* --- angles ------------------------------------------------------------------------- *)

(* the part num / den of a full turn *)
type turn =
  { num : int (* of any sign and size *)
  ; den : int (* positive *)
  }

let times (n : int) (angle : turn) : turn = { angle with num = n * angle.num }

(* the angle in quarter turns, if it is a whole number of them *)
let quarter_turns (angle : turn) : int option =
  if 4 * angle.num mod angle.den = 0 then Some (4 * angle.num / angle.den) else None
;;

let pi = { hi = 0x1.921fb54442d18p1; lo = 0x1.1a62633145c07p-53 }

(* The power series of the cosine or the sine, from the term x^power / power! on. Each
   term is the one before it times - x^2 / ((power + 1) (power + 2)). *)
let rec series ~(square : t) (term : t) (power : int) : t =
  if Float.abs term.hi < 1e-40
  then term
  else (
    let divisor = of_int ((power + 1) * (power + 2)) in
    let next = negate (div (mul term square) divisor) in
    add term (series ~square next (power + 2)))
;;

(* of an angle in radians, for at most an eighth of a turn *)
let small_cos (x : t) : t = series ~square:(mul x x) (of_int 1) 0
let small_sin (x : t) : t = series ~square:(mul x x) x 1

(* the cosine of [quarters] quarter turns and the angle [rest] *)
let cos_after (quarters : int) (rest : t) : t =
  match ((quarters mod 4) + 4) mod 4 with
  | 0 -> small_cos rest
  | 1 -> negate (small_sin rest)
  | 2 -> negate (small_cos rest)
  | _ -> small_sin rest
;;

(* the nearest number of quarter turns, and what the angle has beyond them, in radians *)
let reduced (angle : turn) : int * t =
  let quarters =
    Float.to_int (Float.round (float_of_int (4 * angle.num) /. float_of_int angle.den))
  in
  let rest = (4 * angle.num) - (quarters * angle.den) in
  quarters, div (mul pi (of_int rest)) (of_int (2 * angle.den))
;;

let cos (angle : turn) : t =
  let quarters, rest = reduced angle in
  cos_after quarters rest
;;

(* the cosine of the angle a quarter turn earlier *)
let sin (angle : turn) : t =
  let quarters, rest = reduced angle in
  cos_after (quarters - 1) rest
;;

let sqrt_half : t = cos { num = 1; den = 8 }
