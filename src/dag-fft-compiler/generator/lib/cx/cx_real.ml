(* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın *)
(* cx_real.ml — REAL-input / real-output DFTs on the cx IR, for the
   interleaved real pair's leaf (real_il.ml, kind r2z; 2026-09-29).

   A vector holds vec_width REAL lanes (four real columns at 256 bits), and
   every node built here is a real vector op — add, sub, negate, the
   real-constant fma and scale — so the packed-complex renderer emits them
   unchanged. A HALF SPECTRUM is an array of (re, im) node options over
   k = 0..n/2; None is an exact zero (the DC and Nyquist imaginary parts,
   the folded products), never emitted.

   rdft n x: the n-point real DFT of n real vectors, half-stored. Even n is
   the radix-2 DIT recursion on the even and odd samples (each half-stored,
   Hermitian): for k = 0..n/4, t = W^k O[k], X[k] = E[k] + t and X[n/2 - k] =
   conj(E[k] - t), which covers k = 0..n/2 exactly once. Odd n is the direct
   form on the pair sums s_j = x_j + x_{n-j} and differences d_j.
   irdft n X: the unnormalized inverse (n times x). Even n undoes the
   recursion: E'[k] = X[k] + conj X[n/2 - k] (= 2E[k]) and O'[k] = W^{-k}
   (X[k] - conj X[n/2 - k]) (= 2O[k]) feed the half-size inverses, whose
   n/2 * 2x outputs interleave to n x. Odd n: x_j = X_0 + A_j - B_j and
   x_{n-j} = X_0 + A_j + B_j with A_j = 2 sum Xr_k cos, B_j = 2 sum Xi_k sin.
   Angles are reduced mod n before cos/sin (the Cx_math.odd_angle law).

   IN TWO PASSES, n = m p (the rows kernels above 16 points, real_il.ml): the
   m sub-sequences y_r[j] = x[m j + r] have the half spectra S_r = rdft p y_r,
   and X[q + p t] = sum over r of (S_r[q] W_n^(r q)) W_m^(r t): for each bin q
   of the short transforms, a complex transform of m points across the m
   twiddled values. q = 0..p/2 gives every bin: a bin above n/2 is the
   conjugate of bin n - k. rcombine is that second pass, rsplit_inv its
   inverse (m times the S_r, from which irdft p gives n times the samples),
   and cdft the complex transform of m points on (re, im) pairs. *)

open Cx_ir

type hs = (t option * t option) array

let pi = 4.0 *. atan 1.0

let cs (n : int) (m : int) : float * float =
  let m = ((m mod n) + n) mod n in
  let a = 2.0 *. pi *. float_of_int m /. float_of_int n in
  cos a, sin a
;;

let eps = 1e-14
let near (x : float) (y : float) = abs_float (x -. y) < eps

(* c * x, folding 0 and +-1 *)
let scale (c : float) (x : t) : t option =
  if near c 0.0
  then None
  else if near c 1.0
  then Some x
  else if near c (-1.0)
  then Some (cneg x)
  else Some (ctw c 0.0 x)
;;

let omul (c : float) (x : t option) : t option =
  match x with
  | None -> None
  | Some x -> scale c x
;;

let oadd (a : t option) (b : t option) : t option =
  match a, b with
  | None, x | x, None -> x
  | Some a, Some b -> Some (cadd a b)
;;

let osub (a : t option) (b : t option) : t option =
  match a, b with
  | x, None -> x
  | None, Some b -> Some (cneg b)
  | Some a, Some b -> Some (csub a b)
;;

(* c * x + acc, folding: a 0 or None term vanishes, +-1 is an add/sub *)
let ofma (c : float) (x : t option) (acc : t option) : t option =
  match x with
  | None -> acc
  | Some x ->
    if near c 0.0
    then acc
    else (
      match acc with
      | None -> scale c x
      | Some e ->
        if near c 1.0
        then Some (cadd e x)
        else if near c (-1.0)
        then Some (csub e x)
        else Some (cfma c x e))
;;

let get (x : t option) (who : string) : t =
  match x with
  | Some v -> v
  | None -> failwith ("cx_real: an exact zero where a value was needed: " ^ who)
;;

let rec rdft (n : int) (x : t array) : hs =
  if Array.length x <> n then failwith "cx_real.rdft: sample count";
  if n = 1
  then [| Some x.(0), None |]
  else if n = 2
  then [| Some (cadd x.(0) x.(1)), None; Some (csub x.(0) x.(1)), None |]
  else if n mod 2 = 1
  then rdft_odd n x
  else (
    let m = n / 2 in
    let e = rdft m (Array.init m (fun j -> x.(2 * j))) in
    let o = rdft m (Array.init m (fun j -> x.((2 * j) + 1))) in
    let out = Array.make ((n / 2) + 1) (None, None) in
    for k = 0 to m / 2 do
      let er, ei = e.(k)
      and orr, oi = o.(k) in
      let c, s = cs n k in
      (* W^k = c - i s:  t = (c or + s oi, c oi - s or) *)
      let tr = ofma c orr (omul s oi) in
      let ti = ofma (-.s) orr (omul c oi) in
      out.(k) <- oadd er tr, oadd ei ti;
      if k <> m - k then out.(m - k) <- osub er tr, osub ti ei
    done;
    out)

and rdft_odd (n : int) (x : t array) : hs =
  let h = (n - 1) / 2 in
  let s = Array.init h (fun i -> cadd x.(i + 1) x.(n - 1 - i)) in
  let d = Array.init h (fun i -> csub x.(i + 1) x.(n - 1 - i)) in
  let out = Array.make (h + 1) (None, None) in
  out.(0) <- Array.fold_left (fun acc v -> oadd acc (Some v)) (Some x.(0)) s, None;
  for k = 1 to h do
    let re = ref (Some x.(0))
    and im = ref None in
    for j = 1 to h do
      let c, sn = cs n (j * k) in
      re := ofma c (Some s.(j - 1)) !re;
      im := ofma (-.sn) (Some d.(j - 1)) !im
    done;
    out.(k) <- !re, !im
  done;
  out
;;

let rec irdft (n : int) (xs : hs) : t array =
  if Array.length xs <> (n / 2) + 1 then failwith "cx_real.irdft: bin count";
  if n = 1
  then [| get (fst xs.(0)) "irdft n=1" |]
  else if n = 2
  then (
    let a = get (fst xs.(0)) "irdft X0"
    and b = get (fst xs.(1)) "irdft X1" in
    [| cadd a b; csub a b |])
  else if n mod 2 = 1
  then irdft_odd n xs
  else (
    let m = n / 2 in
    let e = Array.make ((m / 2) + 1) (None, None)
    and o = Array.make ((m / 2) + 1) (None, None) in
    for k = 0 to m / 2 do
      let c, s = cs n k in
      if k = m - k
      then (
        (* the self-paired bin: E' = 2 Xr, O' = W^{-k} (2 i Xi) with W^{-k} = +i *)
        let xr, xi = xs.(k) in
        let di = omul 2.0 xi in
        e.(k) <- omul 2.0 xr, None;
        o.(k) <- omul (-.s) di, omul c di)
      else (
        let xr, xi = xs.(k)
        and yr, yi = xs.(m - k) in
        let er = oadd xr yr
        and ei = osub xi yi
        and dr = osub xr yr
        and di = oadd xi yi in
        (* W^{-k} = c + i s:  (c + is)(dr + i di) = (c dr - s di, c di + s dr) *)
        e.(k) <- er, ei;
        o.(k) <- ofma (-.s) di (omul c dr), ofma s dr (omul c di))
    done;
    let ev = irdft m e
    and ov = irdft m o in
    Array.init n (fun j -> if j mod 2 = 0 then ev.(j / 2) else ov.(j / 2)))

and irdft_odd (n : int) (xs : hs) : t array =
  let h = (n - 1) / 2 in
  let x0 = get (fst xs.(0)) "irdft_odd X0" in
  let out = Array.make n x0 in
  out.(0) <- get (Array.fold_left (fun acc k -> ofma 2.0 (fst xs.(k)) acc) (Some x0)
                    (Array.init h (fun i -> i + 1))) "irdft_odd x0";
  for j = 1 to h do
    let a = ref (Some x0)
    and b = ref None in
    for k = 1 to h do
      let c, s = cs n (j * k) in
      a := ofma (2.0 *. c) (fst xs.(k)) !a;
      b := ofma (2.0 *. s) (snd xs.(k)) !b
    done;
    out.(j) <- get (osub !a !b) "irdft_odd x_j";
    out.(n - j) <- get (oadd !a !b) "irdft_odd x_{n-j}"
  done;
  out
;;

(* ---- the transform of n = m p real points in two passes ----
   A complex value is a pair of real vector options; None is an exact zero. *)
type cz = t option * t option

let cz_add (a : cz) (b : cz) : cz = oadd (fst a) (fst b), oadd (snd a) (snd b)
let cz_sub (a : cz) (b : cz) : cz = osub (fst a) (fst b), osub (snd a) (snd b)

(* z (c + i s) *)
let cz_mul (c : float) (s : float) ((a, b) : cz) : cz = ofma (-.s) b (omul c a), ofma s a (omul c b)

(* acc + c z, c real *)
let cz_fma (c : float) (z : cz) (acc : cz) : cz = ofma c (fst z) (fst acc), ofma c (snd z) (snd acc)

let cz_conj ((a, b) : cz) : cz =
  ( a
  , match b with
    | None -> None
    | Some v -> Some (cneg v) )
;;

(* X[t] = sum over r of z[r] e^(sg 2 pi i r t / m): sg = -1 forward, +1 inverse, not normalized. An even m
   by the radix-2 recursion, an odd m by the direct form on the pair sums and differences. *)
let rec cdft (sg : float) (m : int) (z : cz array) : cz array =
  if Array.length z <> m then failwith "cx_real.cdft: value count";
  if m = 1
  then [| z.(0) |]
  else if m mod 2 = 0
  then (
    let h = m / 2 in
    let e = cdft sg h (Array.init h (fun j -> z.(2 * j))) in
    let o = cdft sg h (Array.init h (fun j -> z.((2 * j) + 1))) in
    let out = Array.make m (None, None) in
    for k = 0 to h - 1 do
      let c, s = cs m k in
      let t = cz_mul c (sg *. s) o.(k) in
      out.(k) <- cz_add e.(k) t;
      out.(k + h) <- cz_sub e.(k) t
    done;
    out)
  else (
    let h = (m - 1) / 2 in
    let sj = Array.init h (fun i -> cz_add z.(i + 1) z.(m - 1 - i)) in
    let dj = Array.init h (fun i -> cz_sub z.(i + 1) z.(m - 1 - i)) in
    let out = Array.make m (None, None) in
    out.(0) <- Array.fold_left cz_add z.(0) sj;
    for t = 1 to h do
      let a = ref z.(0) in
      let b = ref (None, None) in
      for j = 1 to h do
        let c, s = cs m (j * t) in
        a := cz_fma c sj.(j - 1) !a;
        b := cz_fma s dj.(j - 1) !b
      done;
      (* X[t] = A + sg i B and X[m - t] = A - sg i B, with i B = (-Bi, Br) *)
      let br, bi = !b in
      let ib : cz =
        ( (match bi with
           | None -> None
           | Some v -> Some (cneg v))
        , br )
      in
      if sg < 0.0
      then (
        out.(t) <- cz_sub !a ib;
        out.(m - t) <- cz_add !a ib)
      else (
        out.(t) <- cz_add !a ib;
        out.(m - t) <- cz_sub !a ib)
    done;
    out)
;;

(* The half spectrum of n = m p real points from the half spectra of its m sub-sequences x[m j + r]. *)
let rcombine (m : int) (p : int) (sub : hs array) : hs =
  let n = m * p in
  if Array.length sub <> m then failwith "cx_real.rcombine: sub-sequence count";
  let out = Array.make ((n / 2) + 1) (None, None) in
  (* q = 0: the m means are real, and their transform is a real one *)
  let d = rdft m (Array.init m (fun r -> get (fst sub.(r).(0)) "rcombine: the mean of a sub-sequence")) in
  for t = 0 to m / 2 do
    out.(p * t) <- d.(t)
  done;
  for q = 1 to p / 2 do
    let z =
      Array.init m (fun r ->
        let c, s = cs n (r * q) in
        cz_mul c (-.s) sub.(r).(q))
    in
    let y = cdft (-1.0) m z in
    for t = 0 to m - 1 do
      let k = q + (p * t) in
      (* at q = p/2 the bins above n/2 repeat the ones below as conjugates *)
      if 2 * k <= n then out.(k) <- y.(t) else if 2 * q <> p then out.(n - k) <- cz_conj y.(t)
    done
  done;
  (* the Nyquist bin of an even n is real *)
  if n mod 2 = 0 then out.(n / 2) <- fst out.(n / 2), None;
  out
;;

(* Its inverse, not normalized: from the half spectrum of n = m p points, the m half spectra whose inverse
   transforms of p points give n times the sub-sequences x[m j + r]. *)
let rsplit_inv (m : int) (p : int) (xs : hs) : hs array =
  let n = m * p in
  if Array.length xs <> (n / 2) + 1 then failwith "cx_real.rsplit_inv: bin count";
  let bin (k : int) : cz = if 2 * k <= n then xs.(k) else cz_conj xs.(n - k) in
  let sub = Array.init m (fun _ -> Array.make ((p / 2) + 1) (None, None)) in
  let d = irdft m (Array.init ((m / 2) + 1) (fun t -> xs.(p * t))) in
  for r = 0 to m - 1 do
    sub.(r).(0) <- Some d.(r), None
  done;
  for q = 1 to p / 2 do
    let z = Array.init m (fun t -> bin (q + (p * t))) in
    let y = cdft 1.0 m z in
    for r = 0 to m - 1 do
      let c, s = cs n (r * q) in
      let re, im = cz_mul c s y.(r) in
      (* the bin p/2 of a sub-sequence is real *)
      sub.(r).(q) <- (if 2 * q = p then re, None else re, im)
    done
  done;
  sub
;;
