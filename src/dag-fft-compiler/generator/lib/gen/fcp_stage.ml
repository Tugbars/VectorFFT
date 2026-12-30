(* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın *)
(* fcp_stage.ml - the stage kernels of FCP: the flat chain of floats, with conjugate pairs
 * of twiddles, for lengths whose prime factors are 19 or smaller. AVX2.
 *
 * THE CHAIN. N = R0 R1 .. Rk. The first stage takes the transforms over the R0 legs of each
 * column of the caller's array, without twiddles, and writes the results of a column side by
 * side, one run, to the place where the later stages want it. Each later stage joins R
 * neighbouring runs into one, in place, and the last one writes natural order. The values are
 * interleaved, 4 in a vector, and after the first stage the 4 values of a vector are always
 * neighbours in a run: outside the first stage there is one shuffle for each pair of legs and
 * one for a leg that has no partner, and no other. Radix 9 is 3 x 3 and has six pairs.
 *
 * THE PAIRS. The columns are taken in signed digits: a digit of radix R lies in
 * -((R - 1) / 2) .. R / 2 and not in 0 .. R - 1. The legs k and R - k of a stage then belong
 * to the digits k and -k, and their twiddles are conjugates. With W = c (1 + i r) and
 * J = (-1, 1), the factors of the real and of the imaginary parts,
 *
 *   p = a + b,  q = swap (a - b)
 *   a W + b conj W    =   c (p + J r q)
 *   a W - b conj W    = -i c J (q - J r p)
 *
 * so a pair takes 2 additions, 1 shuffle and 2 fused operations. The factor c goes into the
 * constants of the butterfly that follows, and so does i J: every multiplication by i ends as
 * the sign of a constant. A leg with a twiddle of its own (the digit R / 2 of radix 4 and 8)
 * takes 1 shuffle and 1 fused operation. The primes from 11 on have too many constants for
 * that, and there a pair takes 2 multiplications more: see their section.
 *
 * THE DIRECTIONS. The tables hold the forward twiddles. The backward kernels are the forward
 * ones with the signs of the imaginary parts turned, that is with fmadd and fnmadd exchanged
 * where a factor J stands. In the sums of the primes from 11 on the additions and subtractions
 * that end the results are exchanged instead. Both directions have the same operations in the
 * same order, on the same table.
 *
 * All distances are in bytes. *)

open Zcp_ir

type direction = Zcp_stage.direction =
  | Forward
  | Backward

(* the complex values of a vector, which are the columns of one turn of a loop *)
let columns = 4
let vectors n = (n + columns - 1) / columns
let vector_bytes = 32

let modulo x n =
  let r = x mod n in
  if r < 0 then r + n else r
;;

(* the digit of leg j, and the leg of a digit *)
let digit radix j = if 2 * j > radix then j - radix else j
let leg_of radix digit = modulo digit radix

(* [f] with its results kept: a value that is used twice is loaded once *)
let once_each (f : int -> value) : int -> value =
  let known = Hashtbl.create 16 in
  fun i ->
    match Hashtbl.find_opt known i with
    | Some v -> v
    | None ->
      let v = f i in
      Hashtbl.replace known i v;
      v
;;

(* --- the steps of a butterfly -----------------------------------------------------
 * Every step is a binding of its own: the order of the bindings is the order of the
 * list, to which Fcp_orders refers. *)

(* x in all lanes, and x times J *)
let constant d name x = const d name (all_lanes x)

let turned_lanes x = Array.init (lanes ()) (fun i -> if i land 1 = 0 then -.x else x)
let turned_constant d name x = const d name (turned_lanes x)

(* e + J k q and e - J k q, for the forward direction; the constant k holds the factor J *)
let plus_turned d direction k q e =
  if direction = Forward then fma d k q e else fnma d k q e
;;

let minus_turned d direction k q e =
  if direction = Forward then fnma d k q e else fma d k q e
;;

(* The two results e - k z and e + k z. [split]: by one multiplication and two additions,
   which run on other ports than two fused operations. *)
let both ?(split = false) d k z e =
  if split
  then (
    let w = mul d k z in
    let less = sub d e w in
    let more = add d e w in
    less, more)
  else (
    let less = fnma d k z e in
    let more = fma d k z e in
    less, more)
;;

(* The results m and R - m: [less] of the two for the forward direction is [more] for the
   backward one. The result m comes first in both directions, so their lists have one shape and an
   order of Fcp_orders serves both. *)
let two_results direction ~less ~more =
  let one, other = if direction = Forward then less, more else more, less in
  let y = one () in
  let y' = other () in
  y, y'
;;

(* the same from their common part e and the turned part w *)
let results_of d direction w e =
  two_results direction ~less:(fun () -> sub d e w) ~more:(fun () -> add d e w)
;;

(* the same from e and the turned part k z *)
let turned_results ?(split = false) d direction k z e =
  if split
  then results_of d direction (mul d k z) e
  else
    two_results
      direction
      ~less:(fun () -> fnma d k z e)
      ~more:(fun () -> fma d k z e)
;;

(* a W + b conj W over c, and the turned a W - b conj W over c *)
let pair d direction a b ratio =
  let p = add d a b in
  let difference = sub d a b in
  let q = named d "SWAP" [ difference ] in
  let s = plus_turned d direction ratio q p in
  let z = minus_turned d direction ratio p q in
  s, z
;;

(* the same without twiddles *)
let plain_pair d a b =
  let s = add d a b in
  let difference = sub d a b in
  let z = named d "SWAP" [ difference ] in
  s, z
;;

(* a leg with a twiddle of its own: x W over c *)
let single d direction x ratio =
  let q = named d "SWAP" [ x ] in
  plus_turned d direction ratio q x
;;

(* --- short transforms without twiddles ----------------------------------------------
 * [leg] gives the input of a digit, [put] takes a result and its number. *)

let sine num den = sin (2. *. Float.pi *. float num /. float den)
let cosine num den = cos (2. *. Float.pi *. float num /. float den)

let plain2 d _ ~leg ~put =
  let a = leg 0 in
  let b = leg 1 in
  let y0 = add d a b in
  let y1 = sub d a b in
  put 0 y0;
  put 1 y1
;;

let plain3 d direction ~leg ~put =
  let x0 = leg 0 in
  let a = leg 1 in
  let b = leg (-1) in
  let s, z = plain_pair d a b in
  let y0 = add d x0 s in
  put 0 y0;
  let e = fnma d (constant d "K_half" 0.5) s x0 in
  let y1, y2 = turned_results d direction (turned_constant d "K_sin_3" (sine 1 3)) z e in
  put 1 y1;
  put 2 y2
;;

let plain4 d direction ~leg ~put =
  let x0 = leg 0 in
  let x2 = leg 2 in
  let a0 = add d x0 x2 in
  let a1 = sub d x0 x2 in
  let a = leg 1 in
  let b = leg (-1) in
  let s, z = plain_pair d a b in
  let y0 = add d a0 s in
  put 0 y0;
  let y2 = sub d a0 s in
  put 2 y2;
  let y1, y3 = turned_results d direction (turned_constant d "K_turn" 1.) z a1 in
  put 1 y1;
  put 3 y3
;;

let plain5 d direction ~leg ~put =
  let x0 = leg 0 in
  let a = leg 1 in
  let b = leg (-1) in
  let s1, z1 = plain_pair d a b in
  let a = leg 2 in
  let b = leg (-2) in
  let s2, z2 = plain_pair d a b in
  let sum = add d s1 s2 in
  let difference = sub d s1 s2 in
  let y0 = add d x0 sum in
  put 0 y0;
  let e = fnma d (constant d "K_quarter" 0.25) sum x0 in
  let root = constant d "K_root_5" (sqrt 5. /. 4.) in
  let e1 = fma d root difference e in
  let e2 = fnma d root difference e in
  (* sin 1/5 z1 + sin 2/5 z2 and sin 2/5 z1 - sin 1/5 z2, both over sin 1/5 *)
  let ratio = constant d "K_ratio_5" (sine 2 5 /. sine 1 5) in
  let t1 = fma d ratio z2 z1 in
  let t2 = fms d ratio z1 z2 in
  let factor = turned_constant d "K_sin_5" (sine 1 5) in
  let y1, y4 = turned_results d direction factor t1 e1 in
  put 1 y1;
  put 4 y4;
  let y2, y3 = turned_results d direction factor t2 e2 in
  put 2 y2;
  put 3 y3
;;

let plain7 d direction ~leg ~put =
  let x0 = leg 0 in
  let pairs =
    List.map
      (fun j ->
         let a = leg j in
         let b = leg (-j) in
         plain_pair d a b)
      [ 1; 2; 3 ]
  in
  let s j = fst (List.nth pairs (j - 1)) in
  let z j = snd (List.nth pairs (j - 1)) in
  let s23 = add d (s 2) (s 3) in
  let sum = add d (s 1) s23 in
  let y0 = add d x0 sum in
  put 0 y0;
  List.iter
    (fun m ->
       let c j =
         let k = j * m mod 7 in
         let k = if k > 3 then 7 - k else k in
         constant d (Printf.sprintf "K_cos_7_%d" k) (cosine k 7)
       in
       let e = fma d (c 1) (s 1) x0 in
       let e = fma d (c 2) (s 2) e in
       let e = fma d (c 3) (s 3) e in
       (* the sum of sin (j m / 7) zj over sin (m / 7) *)
       let ratio j =
         constant d (Printf.sprintf "K_ratio_7_%d_%d" m j) (sine (j * m) 7 /. sine m 7)
       in
       let t = fma d (ratio 2) (z 2) (z 1) in
       let t = fma d (ratio 3) (z 3) t in
       let factor = turned_constant d (Printf.sprintf "K_sin_7_%d" m) (sine m 7) in
       let y, y' = turned_results d direction factor t e in
       put m y;
       put (7 - m) y')
    [ 1; 2; 3 ]
;;

let plain8 d direction ~leg ~put =
  let quarter = turned_constant d "K_turn" 1. in
  let half = constant d "K_sqrt_half" sqrt_half in
  let x0 = leg 0 in
  let x4 = leg 4 in
  let b0 = add d x0 x4 in
  let b1 = sub d x0 x4 in
  let a = leg 2 in
  let b = leg (-2) in
  let s2, z2 = plain_pair d a b in
  let e0 = add d b0 s2 in
  let e2 = sub d b0 s2 in
  let e1, e3 = turned_results d direction quarter z2 b1 in
  let a = leg 1 in
  let b = leg (-1) in
  let s1, z1 = plain_pair d a b in
  let a = leg 3 in
  let b = leg (-3) in
  let s3, z3 = plain_pair d a b in
  let t0 = add d s1 s3 in
  let t1 = sub d s1 s3 in
  let t2 = sub d z1 z3 in
  let t3 = add d z1 z3 in
  let y0 = add d e0 t0 in
  put 0 y0;
  let y4 = sub d e0 t0 in
  put 4 y4;
  let y2, y6 = turned_results d direction quarter t2 e2 in
  put 2 y2;
  put 6 y6;
  let g1, g3 = turned_results d direction quarter t3 t1 in
  let y5, y1 = both d half g1 e1 in
  put 1 y1;
  put 5 y5;
  let y3, y7 = both d half g3 e3 in
  put 3 y3;
  put 7 y7
;;

(* --- the primes 11, 13, 17 and 19 ----------------------------------------------------------
 * p = 2 h + 1 legs: leg 0 and h pairs, of the digits e and -e. From the sums s and the turned
 * differences z of the pairs the results m and -m are, with the angles in turns,
 *
 *   x0 + sum of cos (e m / p) s  -+  J sum of sin (e m / p) z
 *
 * THE NUMBERS. The pairs and the results are numbered by the powers of a step g: pair a has the
 * digits e and -e with e = g^a, and result b stands for m and -m with m = g^-b. The factors are
 * then C (a - b) and N (a - b), with C (k) = cos (g^k / p) and N (k) = sin (g^k / p): two
 * matrices of h x h factors that depend on a - b alone. C has the period h. For 11 and 19 the
 * powers of g are the squares, and N has the period h too. For 13 and 17 they are all the numbers
 * from 1 to p - 1, and N (k + h) = -N (k).
 *
 * THE SUMS. Written plainly the two matrices take 2 h^2 products, nearly all of them in fused
 * operations. Those run on two ports of the core, and the third one that does arithmetic waits:
 * it takes additions and shuffles, and there are few. A matrix whose factors depend on a - b
 * alone can be split into smaller ones that act on sums and differences of the values, and then
 * additions stand in the place of products. The later stages from radix 13 on do that. The first
 * stage has shuffles enough for the third port, and its sums stay plain.
 *
 * THE TWIDDLES. A cosine that is left as a factor would have to go into the constants of the
 * sums: 2 h^2 vectors for each record, and no matrix could be split any more. So the two values
 * of a pair are multiplied by it, and a record is the cosine and the sine for each pair. *)

let range n = List.init n Fun.id

let prime_step = function
  | 11 | 19 -> 4
  | 13 -> 2
  | 17 -> 3
  | p -> invalid_arg (Printf.sprintf "Fcp_stage.prime_step: %d" p)
;;

(* g^k, for a negative k too *)
let power p k =
  let rec go i x = if i = 0 then x else go (i - 1) (x * prime_step p mod p) in
  go (modulo k (p - 1)) 1
;;

(* The digit e of pair a. The records have the pairs in this sequence, in the engine's tables too
   (_fcp_record in il_flatcp.h). *)
let pair_digit p a = digit p (power p a)

(* The constant x, or x times J. A factor that comes out of two formulas may differ in its last
   bits, and is one constant all the same. *)
let number ?(turned = false) d x : value =
  let v = if turned then turned_lanes x else all_lanes x in
  let same (_, w) =
    Array.for_all2 (fun a b -> abs_float (a -. b) <= 1e-13 *. abs_float a) v w
  in
  match List.find_opt same d.consts with
  | Some (name, _) -> Const name
  | None ->
    const d (Printf.sprintf "%s%d" (if turned then "J_" else "K_") (List.length d.consts)) v
;;

(* e and one more term, a factor and a value *)
let plus ?turned d e (k, x) : value =
  if k >= 0. then fma d (number ?turned d k) x e else fnma d (number ?turned d (-.k)) x e
;;

(* the sum of the terms, on top of [on] or beginning with a product *)
let sum_of ?turned ?on d (terms : (float * value) list) : value =
  match on, terms with
  | Some e, _ -> List.fold_left (plus ?turned d) e terms
  | None, (k, x) :: rest ->
    let first = mul d (number ?turned d k) x in
    List.fold_left (plus ?turned d) first rest
  | None, [] -> invalid_arg "Fcp_stage.sum_of"
;;

(* The factor of the first term, and the sum over that factor: it begins with a value and saves
   the product. *)
let scaled_sum d = function
  | (k, x) :: rest -> k, sum_of ~on:x d (List.map (fun (c, y) -> c /. k, y) rest)
  | [] -> invalid_arg "Fcp_stage.scaled_sum"
;;

(* The plain sums of all results. Each grows by a term in turn, so no operation waits for the one
   that was written just before it. *)
let plain_sums d ~x0 ~(s : value array) ~(z : value array) c n =
  let h = Array.length s in
  let more ?turned k (x : value array) sums a =
    Array.mapi (fun b e -> plus ?turned d e (k (a - b), x.(a))) sums
  in
  let e = List.fold_left (more c s) (Array.make h x0) (range h) in
  let first = Array.init h (fun b -> mul d (number ~turned:true d (n (-b))) z.(0)) in
  let q = List.fold_left (more ~turned:true n z) first (List.tl (range h)) in
  e, q
;;

(* The sums of k (a - b) x (a) over a < 2 n on top of x0, for every b < 2 n, where k has the
 * period 2 n. The mean of k (i) and k (i + n) acts on the sums x (a) + x (a + n), and half their
 * difference on the differences: the results b and b + n are the sum and the difference of the two
 * parts. The first part is a problem of the same kind with the period n, and is split again while
 * n is even. [total] takes its last sums, which with x0 add up to the result 0. *)
let rec even_sums d n k (x : int -> value) ~x0 ~total : value array =
  let u = Array.init n (fun a -> add d (x a) (x (a + n))) in
  let v = Array.init n (fun a -> sub d (x a) (x (a + n))) in
  let mean i = (k i +. k (i + n)) /. 2. in
  let half i = (k i -. k (i + n)) /. 2. in
  let first_part =
    if n land 1 = 0
    then Array.get (even_sums d (n / 2) mean (Array.get u) ~x0 ~total)
    else (
      total u;
      fun b -> sum_of ~on:x0 d (List.map (fun a -> mean (a - b), u.(a)) (range n)))
  in
  let y = Array.make (2 * n) x0 in
  for b = 0 to n - 1 do
    let first = first_part b in
    let factor, second =
      scaled_sum d (List.map (fun a -> half (a - b), v.(a)) (range n))
    in
    let less, more = both d (number d factor) second first in
    y.(b) <- more;
    y.(b + n) <- less
  done;
  y
;;

(* The sums of k (a - b) x (a) over a < 2 n, times J, for every b < 2 n and any k: three matrices
 * of n x n factors in the place of four. The results b and b + n have the sum of
 * k (a - b) (x (a) + x (a + n)) over a < n in common, and each adds what is still missing.
 * [deep]: the common part is split the same way. *)
let rec odd_sums ?(deep = false) d n k (x : int -> value) : value array =
  let w = Array.init n (fun a -> add d (x a) (x (a + n))) in
  let common =
    if deep
    then odd_sums d (n / 2) k (Array.get w)
    else
      Array.init n (fun b ->
        sum_of ~turned:true d (List.map (fun a -> k (a - b), w.(a)) (range n)))
  in
  let missing b shift x =
    let term a = k (a + shift - b) -. k (a - b), x a in
    sum_of ~turned:true ~on:common.(b) d (List.map term (range n))
  in
  let y = Array.make (2 * n) (Temp (-1)) in
  for b = 0 to n - 1 do
    y.(b) <- missing b n (fun a -> x (a + n));
    y.(b + n) <- missing b (-n) x
  done;
  y
;;

(* The sums of k (a - b) x (a) over a < 9, for every b < 9, where k has the period 9; and the sums
 * of three values that they begin with. With a = i + 3 j and b = r + 3 l the factors of one i and
 * one r are a cycle of three. Its mean acts on the sum over j. What is left of the three factors
 * adds up to 0: it acts on two differences, d1 and d2, and the three results l add up to three
 * times the first part. So for each i two of them take three products together, and the last one
 * follows without any.
 *
 * The numbers a and b can be taken in another sequence, unit (a + 3 from) and unit (b + 3 to_).
 * The operations stay as many, but the constants change, and with them the size of what is
 * rounded: the caller names a sequence that loses little. *)
let nine_sums ?turned ?on d ~sequence:(unit, from, to_) k (x : int -> value)
  : value array * value array
  =
  let k i = k (unit * (i + (3 * (from - to_)))) in
  let x a = x (modulo (unit * (a + (3 * from))) 9) in
  let sums =
    Array.init 3 (fun i ->
      let two = add d (x i) (x (i + 3)) in
      add d two (x (i + 6)))
  in
  let over_i ?on (factor : int -> float) (v : value array) =
    sum_of ?turned ?on d (List.map (fun i -> factor i, v.(i)) (range 3))
  in
  let mean i = (k i +. k (i + 3) +. k (i + 6)) /. 3. in
  let first = Array.init 3 (fun r -> over_i ?on (fun i -> mean (i - r)) sums) in
  let d1 = Array.init 3 (fun i -> sub d (x i) (x (i + 6))) in
  let d2 = Array.init 3 (fun i -> sub d (x (i + 3)) (x (i + 6))) in
  let d12 = Array.init 3 (fun i -> add d d1.(i) d2.(i)) in
  let y = Array.make 9 (Temp (-1)) in
  for r = 0 to 2 do
    let left j i = k (i - r + (3 * j)) -. mean (i - r) in
    let common = over_i ~on:first.(r) (left 0) d12 in
    let y0 = over_i ~on:common (fun i -> left 1 i -. left 0 i) d2 in
    let y1 = over_i ~on:common (fun i -> left 2 i -. left 0 i) d1 in
    let both = add d y0 y1 in
    let y2 = fms d (number d 3.) first.(r) both in
    List.iteri (fun l v -> y.(modulo (unit * (r + (3 * (l + to_)))) 9) <- v) [ y0; y1; y2 ]
  done;
  y, sums
;;

(* the results from x0 and from the sums and the turned differences of the pairs *)
let prime_results ~split p d direction ~x0 ~(s : value array) ~(z : value array) ~put =
  let c k = cosine (power p k) p in
  let n k = sine (power p k) p in
  let total sums = put 0 (Array.fold_left (add d) x0 sums) in
  let e, q =
    if not split
    then (
      total s;
      plain_sums d ~x0 ~s ~z c n)
    else if p = 19
    then (
      let e, sums = nine_sums ~on:x0 d ~sequence:(5, 2, 0) c (Array.get s) in
      total sums;
      let q, _ = nine_sums ~turned:true d ~sequence:(2, 2, 2) n (Array.get z) in
      e, q)
    else (
      let quarter = (p - 1) / 4 in
      let e = even_sums d quarter c (Array.get s) ~x0 ~total in
      let q = odd_sums ~deep:(quarter = 4) d quarter n (Array.get z) in
      e, q)
  in
  List.iter
    (fun b ->
       let m = power p (-b) in
       let y, y' = results_of d direction q.(b) e.(b) in
       put m y;
       put (p - m) y')
    (range (p / 2))
;;

(* the pairs of the primes: [f] makes the sum and the turned difference of pair a from its two legs *)
let prime_pairs p ~leg f : value array * value array =
  let pairs =
    List.map
      (fun a ->
         let e = pair_digit p a in
         let one = leg e in
         let other = leg (-e) in
         f a one other)
      (range (p / 2))
  in
  Array.of_list (List.map fst pairs), Array.of_list (List.map snd pairs)
;;

let plain_prime p d direction ~leg ~put =
  let x0 = leg 0 in
  let s, z = prime_pairs p ~leg (fun _ one other -> plain_pair d one other) in
  prime_results ~split:false p d direction ~x0 ~s ~z ~put
;;

let short radix =
  match radix with
  | 2 -> plain2
  | 3 -> plain3
  | 4 -> plain4
  | 5 -> plain5
  | 7 -> plain7
  | 8 -> plain8
  | 11 | 13 | 17 | 19 -> plain_prime radix
  | _ -> invalid_arg "Fcp_stage.short"
;;

(* --- twiddle records -------------------------------------------------------------------
 * The constants of a butterfly with the twiddles W^j = cj (1 + i rj), W = exp (-2 pi i t).
 * The engine (il/rank1/il_flatcp.h) writes the same values into its tables. *)

type factor =
  { value : float
  ; turned : bool (* it holds the factor J *)
  }

(* cos and -tan of num / den turns. Where the cosine is 0 a tiny number stands for it: the
   product of the two is still the sine, and what is wrong with the cosine is far below
   the precision of a float. *)
let tiny = ldexp 1. (-30)

let cosine_and_ratio num den =
  let num = modulo num den in
  let c = if 4 * num = den || 4 * num = 3 * den then tiny else cosine num den in
  c, -.(sine num den) /. c
;;

(* the record of the radix, where the twiddle of digit 1 is num / den turns *)
let rec record radix num den : factor list =
  let c j = fst (cosine_and_ratio (j * num) den) in
  let r j = snd (cosine_and_ratio (j * num) den) in
  let plain value = { value; turned = false } in
  let turned value = { value; turned = true } in
  match radix with
  | 3 ->
    [ turned (r 1); plain (c 1); plain (c 1 /. 2.); turned (sine 1 3 *. c 1) ]
  | 4 -> [ turned (r 2); plain (c 2); turned (r 1); plain (c 1); turned (c 1) ]
  | 5 ->
    let s1 = sine 1 5
    and s2 = sine 2 5 in
    [ turned (r 1)
    ; turned (r 2)
    ; plain (c 2 /. c 1)
    ; plain (c 1)
    ; plain (c 1 /. 4.)
    ; plain (c 1 *. sqrt 5. /. 4.)
    ; plain (c 2 *. s2 /. (c 1 *. s1))
    ; turned (c 1 *. s1)
    ; plain (c 2 *. s1 /. (c 1 *. s2))
    ; turned (c 1 *. s2)
    ]
  | 7 ->
    let per_result m =
      let k1 = c 1 *. sine m 7 in
      List.map (fun j -> plain (c j *. cosine (j * m) 7)) [ 1; 2; 3 ]
      @ [ plain (c 2 *. sine (2 * m) 7 /. k1); plain (c 3 *. sine (3 * m) 7 /. k1); turned k1 ]
    in
    List.map (fun j -> turned (r j)) [ 1; 2; 3 ]
    @ List.map (fun j -> plain (c j)) [ 1; 2; 3 ]
    @ List.concat_map per_result [ 1; 2; 3 ]
  | 8 ->
    [ turned (r 4)
    ; plain (c 4)
    ; turned (r 2)
    ; plain (c 2)
    ; turned (c 2)
    ; turned (r 1)
    ; turned (r 3)
    ; plain (c 3 /. c 1)
    ; plain (c 1)
    ; turned (c 1)
    ; plain (sqrt_half *. c 1)
    ]
  | 9 ->
    (* 3 x 3: the record of W^3, which the first three butterflies share, and those of
       W, W w and W conj w, w a ninth of a turn *)
    record 3 (3 * num) den
    @ record 3 num den
    @ record 3 ((9 * num) + den) (9 * den)
    @ record 3 ((9 * num) - den) (9 * den)
  | 11 | 13 | 17 | 19 ->
    List.concat_map
      (fun a ->
         let e = pair_digit radix a in
         [ plain (cosine (e * num) den); turned (-.sine (e * num) den) ])
      (range (radix / 2))
  | _ -> invalid_arg "Fcp_stage.record"
;;

(* the vectors of a record *)
let record_vectors radix = List.length (record radix 1 1000)

(* --- short transforms with twiddles ------------------------------------------------------
 * [factor] gives a constant of the record by its number. *)

let twiddled3 ?(split = false) d direction ~leg ~factor ~put =
  let x0 = leg 0 in
  let a = leg 1 in
  let b = leg (-1) in
  let s, z = pair d direction a b (factor 0) in
  let y0 = fma d (factor 1) s x0 in
  put 0 y0;
  let e = fnma d (factor 2) s x0 in
  let y1, y2 = turned_results ~split d direction (factor 3) z e in
  put 1 y1;
  put 2 y2
;;

let twiddled4 d direction ~leg ~factor ~put =
  let x0 = leg 0 in
  let x2 = leg 2 in
  let u = single d direction x2 (factor 0) in
  let a1, a0 = both d (factor 1) u x0 in
  let a = leg 1 in
  let b = leg (-1) in
  let s, z = pair d direction a b (factor 2) in
  let y2, y0 = both d (factor 3) s a0 in
  put 0 y0;
  put 2 y2;
  let y1, y3 = turned_results d direction (factor 4) z a1 in
  put 1 y1;
  put 3 y3
;;

let twiddled5 d direction ~leg ~factor ~put =
  let x0 = leg 0 in
  let a = leg 1 in
  let b = leg (-1) in
  let s1, z1 = pair d direction a b (factor 0) in
  let a = leg 2 in
  let b = leg (-2) in
  let s2, z2 = pair d direction a b (factor 1) in
  let difference, sum = both d (factor 2) s2 s1 in
  let y0 = fma d (factor 3) sum x0 in
  put 0 y0;
  let e = fnma d (factor 4) sum x0 in
  let e2, e1 = both d (factor 5) difference e in
  let t1 = fma d (factor 6) z2 z1 in
  let t2 = fnma d (factor 8) z2 z1 in
  let y1, y4 = turned_results d direction (factor 7) t1 e1 in
  put 1 y1;
  put 4 y4;
  let y2, y3 = turned_results d direction (factor 9) t2 e2 in
  put 2 y2;
  put 3 y3
;;

let twiddled7 d direction ~leg ~factor ~put =
  let x0 = leg 0 in
  let pairs =
    List.map
      (fun j ->
         let a = leg j in
         let b = leg (-j) in
         pair d direction a b (factor (j - 1)))
      [ 1; 2; 3 ]
  in
  let s j = fst (List.nth pairs (j - 1)) in
  let z j = snd (List.nth pairs (j - 1)) in
  (* x0 and the three sums with the factors from number i on *)
  let weighted i =
    let e = fma d (factor i) (s 1) x0 in
    let e = fma d (factor (i + 1)) (s 2) e in
    fma d (factor (i + 2)) (s 3) e
  in
  let y0 = weighted 3 in
  put 0 y0;
  List.iter
    (fun m ->
       let i = 6 * m in
       let e = weighted i in
       let t = fma d (factor (i + 3)) (z 2) (z 1) in
       let t = fma d (factor (i + 4)) (z 3) t in
       let y, y' =
         turned_results ~split:(m < 3) d direction (factor (i + 5)) t e
       in
       put m y;
       put (7 - m) y')
    [ 1; 2; 3 ]
;;

let twiddled8 d direction ~leg ~factor ~put =
  let x0 = leg 0 in
  let x4 = leg 4 in
  let u = single d direction x4 (factor 0) in
  let b1, b0 = both d (factor 1) u x0 in
  let a = leg 2 in
  let b = leg (-2) in
  let s2, z2 = pair d direction a b (factor 2) in
  let e2, e0 = both d (factor 3) s2 b0 in
  let e1, e3 = turned_results d direction (factor 4) z2 b1 in
  let a = leg 1 in
  let b = leg (-1) in
  let s1, z1 = pair d direction a b (factor 5) in
  let a = leg 3 in
  let b = leg (-3) in
  let s3, z3 = pair d direction a b (factor 6) in
  let t1, t0 = both d (factor 7) s3 s1 in
  let t2, t3 = both d (factor 7) z3 z1 in
  let y4, y0 = both d (factor 8) t0 e0 in
  put 0 y0;
  put 4 y4;
  let y2, y6 = turned_results d direction (factor 9) t2 e2 in
  put 2 y2;
  put 6 y6;
  (* t1 - J t3 and t1 + J t3: the second one is an addition of its own kind, which the registers of 512
     bits do not have *)
  let turn = turned_constant d "K_turn" 1. in
  let less () = fnma d turn t3 t1 in
  let more () = if zmm () then fma d turn t3 t1 else push d (Arith "addsub") [ t1; t3 ] in
  let one, other = if direction = Forward then less, more else more, less in
  let g1 = one () in
  let g3 = other () in
  let y5, y1 = both ~split:true d (factor 10) g1 e1 in
  put 1 y1;
  put 5 y5;
  let y3, y7 = both d (factor 10) g3 e3 in
  put 3 y3;
  put 7 y7
;;

(* 3 x 3: the digit 3 i + j stands for leg i of the j-th first butterfly *)
let twiddled9 d direction ~leg ~factor ~put =
  let t = Array.make_matrix 3 3 (Temp (-1)) in
  List.iter
    (fun j ->
       twiddled3
         d
         direction
         ~leg:(fun i -> leg ((3 * i) + j))
         ~factor
         ~put:(fun k y -> t.(k).(leg_of 3 j) <- y))
    [ 0; 1; -1 ];
  List.iter
    (fun k ->
       twiddled3
         d
         direction
         ~leg:(fun j -> t.(k).(leg_of 3 j))
         ~factor:(fun i -> factor (4 + (4 * k) + i))
         ~put:(fun l y -> put (modulo (digit 3 k + (3 * l)) 9) y))
    [ 0; 1; 2 ]
;;

(* a W + b conj W and the turned a W - b conj W with the twiddle W = c + i n: the record has c, and n
   with the factor J *)
let twiddled_prime p d direction ~leg ~factor ~put =
  let x0 = leg 0 in
  let pair a one other =
    let c = factor (2 * a) in
    let n = factor ((2 * a) + 1) in
    let sum, difference = plain_pair d one other in
    let t = mul d c sum in
    let s = plus_turned d direction n difference t in
    let t = mul d c difference in
    let z = minus_turned d direction n sum t in
    s, z
  in
  let s, z = prime_pairs p ~leg pair in
  prime_results ~split:(p > 11) p d direction ~x0 ~s ~z ~put
;;

let twiddled radix =
  match radix with
  | 3 -> twiddled3 ~split:false
  | 4 -> twiddled4
  | 5 -> twiddled5
  | 7 -> twiddled7
  | 8 -> twiddled8
  | 9 -> twiddled9
  | 11 | 13 | 17 | 19 -> twiddled_prime radix
  | _ -> invalid_arg "Fcp_stage.twiddled"
;;

let later_radices = [ 3; 4; 5; 7; 8; 9; 11; 13; 17; 19 ]

(* --- the transforms of the first stage ------------------------------------------------------ *)

(* a radix as one short transform, or as two: without twiddles between them where the two
   lengths are coprime *)
type shape =
  | Short
  | Coprime of int * int
  | Twiddled of int * int

let shape = function
  | 2 | 3 | 4 | 5 | 7 | 8 | 11 | 13 | 17 | 19 -> Short
  | 6 -> Coprime (2, 3)
  | 9 -> Twiddled (3, 3)
  | 10 -> Coprime (2, 5)
  | 12 -> Coprime (4, 3)
  | 14 -> Coprime (2, 7)
  | 15 -> Coprime (3, 5)
  | 16 -> Twiddled (4, 4)
  | 20 -> Coprime (4, 5)
  | 21 -> Coprime (3, 7)
  | 24 -> Coprime (8, 3)
  | 25 -> Twiddled (5, 5)
  | 28 -> Coprime (4, 7)
  | radix -> invalid_arg (Printf.sprintf "Fcp_stage.shape: %d" radix)
;;

let first_radices =
  [ 2; 3; 4; 5; 6; 7; 8; 9; 10; 11; 12; 13; 14; 15; 16; 17; 19; 20; 21; 24; 25; 28 ]
;;

(* the k below a b with the remainders i of a and j of b *)
let with_remainders a i b j =
  let rec find k = if k mod a = i && k mod b = j then k else find (k + 1) in
  find 0
;;

(* The transform over [radix] legs without outer twiddles. [leg] takes the number of a leg. *)
let plain d direction radix ~(leg : int -> value) ~put =
  let two a b leg_of_two second =
    let t = Array.make_matrix a b (Temp (-1)) in
    for j = 0 to b - 1 do
      short a d direction ~leg:(fun i -> leg (leg_of_two i j)) ~put:(fun k y -> t.(k).(j) <- y)
    done;
    for k = 0 to a - 1 do
      second k (fun j -> t.(k).(leg_of b j))
    done
  in
  match shape radix with
  | Short -> short radix d direction ~leg:(fun i -> leg (leg_of radix i)) ~put
  | Coprime (a, b) ->
    two
      a
      b
      (fun i j -> modulo ((i * b) + (j * a)) radix)
      (fun k leg ->
         short b d direction ~leg ~put:(fun l y -> put (with_remainders a k b l) y))
  | Twiddled (a, b) ->
    two
      a
      b
      (fun i j -> modulo ((i * b) + digit b j) radix)
      (fun k leg ->
         let q = digit a k in
         let put l y = put (modulo (q + (l * a)) radix) y in
         if k = 0
         then short b d direction ~leg ~put
         else (
           let record = Array.of_list (record b q radix) in
           let factor i =
             let name = Printf.sprintf "K_w%d_%d_%d" radix k i in
             (if record.(i).turned then turned_constant else constant)
               d
               name
               record.(i).value
           in
           twiddled b d direction ~leg ~factor ~put))
;;

(* From rows of results, a vector of 4 columns each, to the runs of the columns. [put] takes
   a column, the number of a vector in its run, and the vector. Where the number of rows is
   no multiple of 4, the end of the last vector holds results of other columns. *)
let runs_of_rows d (y : value array) ~put =
  let rows = Array.length y in
  let low a b = named d "PAIRLO" [ a; b ] in
  let high a b = named d "PAIRHI" [ a; b ] in
  let lanes_low a b = named d "LANES_LOW" [ a; b ] in
  let lanes_high a b = named d "LANES_HIGH" [ a; b ] in
  let exchanged a = named d "LANES_SWAP" [ a ] in
  for v = 0 to (rows / columns) - 1 do
    let row i = y.((columns * v) + i) in
    let a = low (row 0) (row 1) in
    let b = high (row 0) (row 1) in
    let c = low (row 2) (row 3) in
    let e = high (row 2) (row 3) in
    let run0 = lanes_low a c in
    put 0 v run0;
    let run1 = lanes_low b e in
    put 1 v run1;
    let run2 = lanes_high a c in
    put 2 v run2;
    let run3 = lanes_high b e in
    put 3 v run3
  done;
  let v = rows / columns in
  let row i = y.((columns * v) + i) in
  match rows mod columns with
  | 0 -> ()
  | 1 ->
    put 0 v (row 0);
    let run1 = high (row 0) (row 0) in
    put 1 v run1;
    let run2 = exchanged (row 0) in
    put 2 v run2;
    let run3 = exchanged run1 in
    put 3 v run3
  | 2 ->
    let run0 = low (row 0) (row 1) in
    put 0 v run0;
    let run1 = high (row 0) (row 1) in
    put 1 v run1;
    let run2 = exchanged run0 in
    put 2 v run2;
    let run3 = exchanged run1 in
    put 3 v run3
  | _ ->
    let a = low (row 0) (row 1) in
    let b = high (row 0) (row 1) in
    let e = high (row 2) (row 2) in
    let run0 = lanes_low a (row 2) in
    put 0 v run0;
    let run1 = lanes_low b e in
    put 1 v run1;
    let run2 = lanes_high a (row 2) in
    put 2 v run2;
    let run3 = lanes_high b e in
    put 3 v run3
;;

(* --- C text: addresses, constants, one turn of a loop ------------------------------------- *)

(* the distance between two legs, by base *)
let stride = function
  | "z" -> "L"
  | _ -> "S"
;;

(* Every fourth leg has a pointer of its own, so an address needs one of the distances
   S, 2 S and 3 S and nothing has to be multiplied. *)
let pointer base leg = if leg < 4 then base else base ^ string_of_int (leg / 4 * 4)

let address_text (a : address) : string =
  let s = stride a.base in
  let legs = [| ""; " + " ^ s; " + 2 * " ^ s; " + " ^ s ^ "3" |].(a.leg mod 4) in
  let offset = if a.offset = 0 then "" else Printf.sprintf " + %d" a.offset in
  pointer a.base a.leg ^ legs ^ offset
;;

let isa_suffix () = "_" ^ !target.name

(* The constant one, in a file of its own: see Zcp_file.one_file. *)
let one_symbol () = "fcp_one" ^ isa_suffix ()
let one_name = "K_one"

type turn =
  { lines : string list
  ; legs : (string * int) list (* the bases and their highest legs *)
  ; consts : (string * float array) list
  ; one : bool
  ; ordered : bool (* the lines stand in an order that a search found *)
  ; strict : bool (* and GCC has to keep to it line by line (Fcp_orders.strict) *)
  }

let reads (lines : string list) (word : string) : bool =
  List.exists (fun l -> Kernel_header.find_from l 0 word >= 0) lines
;;

let turn ~(order : string) (d : t) : turn =
  let style =
    { at = address_text
    ; bytes = true
    ; load = (fun _ -> "loadu")
    ; store = (fun _ -> "storeu")
    ; const = Fun.id
    ; temp = Printf.sprintf "v%d"
    }
  in
  let list =
    Zcp_orders.with_fused_additions
      ~fused:Fcp_orders.fused_additions
      ~one:one_name
      ~order
      (ops d)
  in
  let found = Zcp_orders.find ~table:Fcp_orders.table order list in
  let lines = statements ?order:found style list in
  let legs =
    List.fold_left
      (fun legs (o : op) ->
         match o.kind with
         | Load a | Store a | Load_first (a, _) | Store_first (a, _) ->
           let known = Option.value ~default:0 (List.assoc_opt a.base legs) in
           (a.base, max known a.leg) :: List.remove_assoc a.base legs
         | _ -> legs)
      []
      list
  in
  let read name = reads lines (name ^ ")") || reads lines (name ^ ",") in
  { lines
  ; legs
  ; consts = List.sort compare (List.filter (fun (name, _) -> read name) d.consts)
  ; one = read one_name
  ; ordered = found <> None
  ; strict = found <> None && List.mem order Fcp_orders.strict
  }
;;

let highest_leg (t : turn) base = Option.value ~default:0 (List.assoc_opt base t.legs)

(* the pointers of [base] besides itself *)
let more_pointers (t : turn) (base : string) : (string * int) list =
  List.init (highest_leg t base / 4) (fun i -> pointer base (4 * (i + 1)), 4 * (i + 1))
;;

let declare_pointers (t : turn) ~writes base : string list =
  List.map
    (fun (p, leg) ->
       Printf.sprintf
         "%schar *%s = %s + %d * %s;"
         (if writes then "" else "const ")
         p
         base
         leg
         (stride base))
    (more_pointers t base)
;;

(* "z += by; z4 += by;" for every pointer of the bases *)
let advance (t : turn) (bases : string list) (by : string) : string =
  String.concat
    " "
    (List.concat_map
       (fun base ->
          List.map
            (fun p -> Printf.sprintf "%s += %s;" p by)
            (base :: List.map fst (more_pointers t base)))
       bases)
;;

let three_times lines s =
  if reads lines (" " ^ s ^ "3")
  then [ Printf.sprintf "const size_t %s3 = 3 * %s;" s s ]
  else []
;;

let once = "#pragma GCC unroll 1\n"

(* --- the first stage ------------------------------------------------------------------------ *)

let first_ops radix direction : t =
  let d = create () in
  let leg =
    once_each (fun l ->
      load
        d
        (if l = 0
         then { base = "in0"; leg = 0; offset = 0 }
         else { base = "in"; leg = l - 1; offset = 0 }))
  in
  let y = Array.make radix (Temp (-1)) in
  plain d direction radix ~leg ~put:(fun k v -> y.(k) <- v);
  runs_of_rows d y ~put:(fun column v x ->
    store
      d
      { base = Printf.sprintf "run%d" column; leg = 0; offset = vector_bytes * v }
      x);
  d
;;

type func =
  { args : string
  ; body : string (* the text between the braces *)
  ; turns : turn list (* the first one is a turn of the main loop *)
  }

let first_stage ~radix ~direction () : func =
  let t = turn ~order:(Printf.sprintf "first%d" radix) (first_ops radix direction) in
  let body =
    indent 4 (three_times t.lines "S" @ declare_pointers t ~writes:false "in")
    ^ once
    ^ "    for (; n; n--) {\n"
    ^ indent
        8
        (List.init columns (fun c ->
           Printf.sprintf "char *const run%d = W + place[%d];" c c)
         @ t.lines
         @ [ Printf.sprintf
               "in0 += %d; %s place += %d;"
               vector_bytes
               (advance t [ "in" ] (string_of_int vector_bytes))
               columns
           ])
    ^ "    }\n"
  in
  { args =
      "const char *in0, const char *in, size_t S, const unsigned *place, size_t n, char *W"
  ; body
  ; turns = [ t ]
  }
;;

(* --- the later stages ----------------------------------------------------------------------- *)

(* Where the constants of a record come from: read from the table by the operations that use
   them, or held in registers over a loop. *)
type source =
  | Table
  | Held

let held_name i = Printf.sprintf "c%d" i

(* [tail]: the results are less than a vector each, so many values as the C variable tail says *)
let later_ops ?(tail = false) radix direction ~source ~output : t =
  let d = create () in
  let leg =
    once_each (fun j -> load d { base = "z"; leg = leg_of radix j; offset = 0 })
  in
  let factor =
    once_each (fun i ->
      match source with
      | Table -> load d { base = "tw"; leg = 0; offset = vector_bytes * i }
      | Held -> Const (held_name i))
  in
  let put k y =
    let at = { base = output; leg = k; offset = 0 } in
    if tail then store_first d at "tail" y else store d at y
  in
  twiddled radix d direction ~leg ~factor ~put;
  d
;;

let record_bytes radix = vector_bytes * record_vectors radix

(* the constants that fit the registers beside the values of the butterfly *)
let held_in radix = radix <= 5

(* A middle stage. Where the runs are short, the loop over the blocks is the inner one: the
   constants of its turns are then the same. *)
let short_run_bytes = 4 * vector_bytes

let middle_stage ~radix ~direction () : func =
  let source = if held_in radix then Held else Table in
  let long =
    turn
      ~order:(Printf.sprintf "middle%d" radix)
      (later_ops radix direction ~source:Table ~output:"z")
  in
  let short =
    turn
      ~order:(Printf.sprintf "%s%d" (if source = Held then "held" else "middle") radix)
      (later_ops radix direction ~source ~output:"z")
  in
  let step = string_of_int vector_bytes in
  let body =
    indent 4 (three_times long.lines "L")
    ^ Printf.sprintf "    if (L <= %d) {\n" short_run_bytes
    ^ Printf.sprintf "        const size_t block = %d * L, back = G * block - %d;\n" radix vector_bytes
    ^ once
    ^ Printf.sprintf "        for (size_t i = L / %d; i; i--) {\n" vector_bytes
    ^ (if source = Held
       then
         indent
           12
           (List.init (record_vectors radix) (fun i ->
              Printf.sprintf
                "const %s %s = %s_loadu_%s((const %s *)(tw + %d));"
                !target.vec_type
                (held_name i)
                (mm ())
                (sfx ())
                (elem ())
                (vector_bytes * i)))
       else "")
    ^ once
    ^ "            for (size_t g = G; g; g--) {\n"
    ^ indent 16 (declare_pointers short ~writes:true "z" @ short.lines @ [ "z += block;" ])
    ^ "            }\n"
    ^ Printf.sprintf "            z -= back; tw += %d;\n" (record_bytes radix)
    ^ "        }\n        return;\n    }\n"
    ^ indent 4 (declare_pointers long ~writes:true "z")
    ^ "    for (;;) {\n        const char *const table = tw;\n"
    ^ once
    ^ Printf.sprintf "        for (size_t i = L / %d; i; i--) {\n" vector_bytes
    ^ indent
        12
        (long.lines
         @ [ Printf.sprintf "%s tw += %d;" (advance long [ "z" ] step) (record_bytes radix) ])
    ^ "        }\n        if (!--G) return;\n"
    ^ Printf.sprintf
        "        %s tw = table;\n    }\n"
        (advance long [ "z" ] (Printf.sprintf "%d * L" (radix - 1)))
  in
  { args = "char *z, const char *tw, size_t L, size_t G"; body; turns = [ long; short ] }
;;

(* the last stage of a prime radix has the operations of its middle stage, and their order *)
let last_order radix = Printf.sprintf (if radix > 9 then "middle%d" else "last%d") radix

let last_stage ~radix ~direction () : func =
  let make tail =
    turn
      ~order:(if tail then "" else last_order radix)
      (later_ops ~tail radix direction ~source:Table ~output:"out")
  in
  let full = make false in
  let part = make true in
  let step = string_of_int vector_bytes in
  let pointers =
    declare_pointers full ~writes:false "z" @ declare_pointers full ~writes:true "out"
  in
  let body =
    indent 4 (three_times full.lines "L" @ three_times full.lines "S" @ pointers)
    ^ "    for (;;) {\n"
    ^ once
    ^ "        for (size_t i = pieces == 1 && tail ? vectors - 1 : vectors; i; i--) {\n"
    ^ indent
        12
        (full.lines
         @ [ Printf.sprintf
               "%s tw += %d;"
               (advance full [ "z"; "out" ] step)
               (record_bytes radix)
           ])
    ^ "        }\n        if (!--pieces) break;\n"
    ^ Printf.sprintf "        %s\n    }\n" (advance full [ "out" ] "skip")
    ^ "    if (tail) {\n"
    ^ indent 8 part.lines
    ^ "    }\n"
  in
  { args =
      "const char *z, char *out, const char *tw, size_t L, size_t S, size_t pieces, size_t \
       vectors, ptrdiff_t skip, int tail"
  ; body
  ; turns = [ full; part ]
  }
;;

(* --- kernel files ----------------------------------------------------------------------------- *)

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
  includes
  ^ (if List.exists (fun t -> t.strict) ts
     then keep_order_strictly
     else if List.exists (fun t -> t.ordered) ts
     then keep_order
     else "")
  ^ shuffle_macros code
  ^ constants ts
  ^ "\n"
;;

(* What stands before a function in a library for AVX-512. The registers of the kernels of this
 * module have 256 bits there too (those of Fcp_columns have 512), and the compiler takes the second
 * 16 of the 32 only with AVX512VL. The flags of a portable build leave that out, so the function
 * asks for it, as the library's other kernels of 256 bits do. *)
let target_line () : string =
  if !target.name = Isa.avx512_f32.name
  then Printf.sprintf "__attribute__((target(\"%s\")))\n" !target.target_attr
  else ""
;;

let kernel_file ~symbol ~title ~computes ~what (f : func) : Zcp_file.t =
  let code =
    target_line () ^ Printf.sprintf "void %s(%s)\n{\n%s}\n" symbol f.args f.body
  in
  { symbol
  ; others = []
  ; args = f.args
  ; title
  ; computes
  ; loop =
      Some
        ("one turn of the loop: " ^ what, counted (String.concat "\n" (List.hd f.turns).lines))
  ; code = preamble f.turns code ^ code
  }
;;

let interleaved_text =
  "The values are interleaved, 4 in a vector. All distances are in bytes."
;;

(* what a record holds *)
let constants_text radix =
  if radix > 9
  then "the cosine and the sine of the twiddle of each pair of legs"
  else "the constants of the butterfly with its twiddles in them"
;;

let record_text radix =
  Printf.sprintf
    "tw holds a record of %d vectors for every 4 columns, %s: _fcp_record in \
     src/core/il/rank1/il_flatcp.h writes it."
    (record_vectors radix)
    (constants_text radix)
;;

(* how a radix of the first stage is cut *)
let steps_text radix =
  match shape radix with
  | Short -> []
  | Coprime (a, b) ->
    [ Printf.sprintf
        "The transform is one of %d x %d points. The two numbers are coprime, so there are no \
         twiddles between the two steps."
        a
        b
    ]
  | Twiddled (a, b) ->
    [ Printf.sprintf
        "The transform is one of %d x %d points, with the twiddles between the two steps inside \
         the constants of the second one."
        a
        b
    ]
;;

let pairs_text radix =
  if radix = 9
  then
    "The butterfly is one of 3 x 3 points: three of radix 3 over the legs 0 3 6, 1 4 7 and \
     8 2 5, all under the same twiddles, then three over their results. The digits are signed, \
     so the second and the third leg of each have conjugate twiddles. The two are added and \
     subtracted first, and the cosine that this leaves as a factor is in the constants of the \
     next operations."
  else if radix > 9
  then
    Printf.sprintf
      "The digits are signed: leg %d - k stands for the digit -k, and its twiddle is the \
       conjugate of leg k's. The two are added and subtracted first, and then the sum and the \
       difference are each multiplied by the cosine and by the sine of the twiddle.%s"
      radix
      (if radix > 11
       then
         " Every result is a sum over the pairs. The sums are split into smaller ones over sums \
          and differences of the pairs, so that additions stand in the place of products."
       else "")
  else
    Printf.sprintf
      "The digits are signed: leg %d - k stands for the digit -k, and its twiddle is the \
       conjugate of leg k's. The two are added and subtracted first, and the cosine that this \
       leaves as a factor is in the constants of the next operations."
      radix
;;

let direction_text = function
  | Forward -> []
  | Backward ->
    [ "The backward transform reads the same table as the forward one: the signs of the \
       imaginary parts are in the operations."
    ]
;;

let both_ways f = [ f Forward; f Backward ]

let name radix kind direction =
  Printf.sprintf "radix%d_fcp_%s_%s%s" radix kind (Zcp_stage.word direction) (isa_suffix ())
;;

let stage_kernels () : Zcp_file.t list =
  let first radix direction =
    let left = radix mod columns in
    kernel_file
      ~symbol:(name radix "first" direction)
      ~title:(Printf.sprintf "the first stage of FCP, of radix %d" radix)
      ~computes:
        ([ Printf.sprintf
             "The %s DFTs of columns of the caller's array, without twiddles: %d elements each, \
              S apart. A turn takes 4 neighbouring columns, and the next turn the 4 after them. \
              in points to element 1 of the first column and in0 to its element 0, which stands \
              apart where the number of the column is negative."
             (if direction = Forward then "forward" else "backward")
             radix
         ; Printf.sprintf
             "The results of a column are one run in the plane W, %s. place holds where the runs \
              begin, 4 for each turn."
             (if left = 0
              then Printf.sprintf "%d values" radix
              else
                Printf.sprintf
                  "%d values, of which the last %d are results of other columns and count for \
                   nothing"
                  (columns * vectors radix)
                  (columns - left))
         ; interleaved_text
         ]
         @ steps_text radix)
      ~what:"4 columns"
      (first_stage ~radix ~direction ())
  in
  let middle radix direction =
    kernel_file
      ~symbol:(name radix "middle" direction)
      ~title:(Printf.sprintf "a middle stage of FCP, of radix %d, in place" radix)
      ~computes:
        ([ Printf.sprintf
             "z is a block of the plane: %d runs of L bytes side by side become one run. G \
              blocks follow one another, all under the same twiddles."
             radix
         ; interleaved_text
         ; record_text radix
         ; pairs_text radix
         ; Printf.sprintf
             "Where a run has at most %d vectors, the blocks are the inner loop, and the \
              constants stay the same from turn to turn."
             (short_run_bytes / vector_bytes)
         ]
         @ direction_text direction)
      ~what:"4 columns"
      (middle_stage ~radix ~direction ())
  in
  let last radix direction =
    kernel_file
      ~symbol:(name radix "last" direction)
      ~title:(Printf.sprintf "the last stage of FCP, of radix %d" radix)
      ~computes:
        ([ Printf.sprintf
             "z holds %d runs, L bytes apart, and out receives the result in natural order, \
              its legs S bytes apart. The two may be one array where nothing is left out."
             radix
         ; "A run is a sequence of pieces, each of so many vectors. Where the first radix is no \
            multiple of 4, the last vector of a piece holds only tail values that count: the \
            next piece is then written over the others, skip bytes from the end of the vector, \
            and the last vector of the last piece writes no more than tail values. Else tail \
            is 0 and the pieces are whole vectors: one of them for the chain on one thread, and \
            one for each row, skip bytes apart, in the form for several (il_flatcp_mt.h)."
         ; interleaved_text
         ; record_text radix
         ; pairs_text radix
         ]
         @ direction_text direction)
      ~what:"4 columns"
      (last_stage ~radix ~direction ())
  in
  let each radices f = List.concat_map (fun radix -> both_ways (f radix)) radices in
  each first_radices first @ each later_radices middle @ each later_radices last
;;

let kernels () = stage_kernels ()
