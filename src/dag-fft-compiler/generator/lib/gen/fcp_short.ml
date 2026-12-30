(* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın *)
(* fcp_short.ml - whole transforms of the shortest lengths of FCP, each in one function.
 * Floats, 4 complex values in a vector.
 *
 * TWO STEPS. N = A B: the transforms of A points over B columns, without twiddles, and then
 * one butterfly of radix B for every 4 rows, whose legs are the columns. The columns are taken
 * in signed digits, as in every stage of FCP, so the legs c and -c of the second step have
 * conjugate twiddles. All values stay in registers, or where the compiler keeps them when the
 * registers are too few, and a transform has no loop and reads no table but constants.
 *
 * THE COLUMNS come in groups of 4 neighbours. Column -c of the array is column B - c with its
 * elements one row higher up, so its element 0 stands at the end of the array: N - c. Where B is no
 * multiple of 4, a group takes along what stands beside its columns, and the results of those
 * lanes go nowhere.
 *
 * THE ODD PRIMES. Here a lane is a result: every element of the input stands in all lanes, and
 * the constants of a lane are the cosines and sines of its result. The elements j and N - j are
 * added and subtracted first, and a lane adds up two sums from them, one of cosines and one of
 * sines. The two make the result m of the lane, and with the other sign of the second they make the
 * result N - m: result 4 of 5 points and the results 4 to 6 of 7 points come out that way. From
 * 11 points on the results up to N / 2 take 2 or 3 vectors.
 *
 * ONE BUFFER OR TWO. Every result depends on all elements, so all of them are read before the
 * first one is written, and the output may be the input. *)

open Zcp_ir
open Fcp_stage

let place base n : address = { base; leg = 0; offset = point () * n }
let input = place "x"
let output = place "y"

(* --- two steps ------------------------------------------------------------------------------- *)

(* 4 neighbouring columns, the first of them, and the lanes whose columns the transform has *)
type group =
  { first : int
  ; lanes : int list
  }

let groups b : group list =
  let all = [ 0; 1; 2; 3 ] in
  match b with
  | 3 -> [ { first = -2; lanes = [ 1; 2; 3 ] } ]
  | 4 -> [ { first = -2; lanes = all } ]
  | 5 -> [ { first = -2; lanes = all }; { first = 2; lanes = [ 0 ] } ]
  | 7 -> [ { first = -4; lanes = [ 1; 2; 3 ] }; { first = 0; lanes = all } ]
  | 8 -> [ { first = -4; lanes = all }; { first = 0; lanes = all } ]
  | 9 ->
    [ { first = -4; lanes = all }; { first = 0; lanes = all }; { first = 4; lanes = [ 0 ] } ]
  | _ -> invalid_arg "Fcp_short.groups"
;;

(* the elements of a group in one row, whose first one is number [k] of the array: one in front of
   its beginning is one at its end *)
let row_of_group d n (g : group) k =
  if k < 0 && k + columns > 0
  then push d (Load_wrapped (input (n + k), -k)) []
  else (
    let k = modulo k n in
    match g.lanes with
    | [ 0 ] -> push d (Load_first (input k, "1")) []
    | _ -> load d (input k))
;;

(* the constant with these values, under the name that it has already or under [name] *)
let shared_constant (d : t) name (x : float array) : value =
  match List.find_opt (fun (_, y) -> y = x) d.consts with
  | Some (known, _) -> Const known
  | None -> const d name x
;;

(* The constants of the second step for the rows k: number i of the record, with a row in each
   lane. The one leg without a partner (radix 4 and 8) is the digit -B/2 here, so the sign of
   its sine, the first constant of the record, is turned. *)
let factor_of_rows d a b v =
  let row lane =
    let k = (columns * v) + lane in
    if k < a then k else columns * v
  in
  let records = Array.init columns (fun lane -> Array.of_list (record b (row lane) (a * b))) in
  once_each (fun i ->
    let sign = if i = 0 && b land 3 = 0 then -1. else 1. in
    let x =
      Array.init (lanes ()) (fun number ->
        let f = records.(number / 2).(i) in
        let value = sign *. f.value in
        (* no zero with a sign: it would be another constant *)
        (if f.turned && number land 1 = 0 then -.value else value) +. 0.)
    in
    shared_constant d (Printf.sprintf "W%d_%d" v i) x)
;;

(* Results of the second step from the row [k] on: [count] rows, and the results number m + 1 stand
   A places behind those number m. Three values take two stores, so there a whole vector is
   stored, in rising sequence: what is behind the three values is written after it. *)
let put_rows d a b k count (y : value array) =
  let n = a * b in
  Array.iteri
    (fun m x ->
       let at = output (k + (a * m)) in
       if count = columns || (count = 3 && k + (a * m) + columns <= n)
       then store d at x
       else store_first d at (string_of_int count) x)
    y
;;

let two_steps d direction a b =
  let n = a * b in
  let runs = Array.make_matrix b (vectors a) (Temp (-1)) in
  List.iter
    (fun g ->
       let leg = once_each (fun i -> row_of_group d n g ((b * i) + g.first)) in
       let rows = Array.make a (Temp (-1)) in
       plain d direction a ~leg ~put:(fun k y -> rows.(k) <- y);
       runs_of_rows d rows ~put:(fun lane v x ->
         if List.mem lane g.lanes then runs.(leg_of b (g.first + lane)).(v) <- x))
    (groups b);
  let step v =
    let k = columns * v in
    let y = Array.make b (Temp (-1)) in
    twiddled
      b
      d
      direction
      ~leg:(fun j -> runs.(leg_of b j).(v))
      ~factor:(factor_of_rows d a b v)
      ~put:(fun m x -> y.(m) <- x);
    put_rows d a b k (min columns (a - k)) y
  in
  (* the rows that do not fill a vector go first, for the sake of put_rows *)
  if a mod columns <> 0 then step (a / columns);
  for v = 0 to (a / columns) - 1 do
    step v
  done
;;

(* --- the odd primes ----------------------------------------------------------------------------- *)

(* the vectors that hold the results 0 to N / 2 *)
let result_vectors n = (n / 2 / columns) + 1

let lane_for_result d direction n =
  let half = n / 2 in
  let everywhere i = push d (Load_both (input i)) [] in
  let x0 = everywhere 0 in
  let pairs =
    List.init half (fun i ->
      let a = everywhere (i + 1) in
      let b = everywhere (n - i - 1) in
      plain_pair d a b)
  in
  (* a sum over the pairs has other constants in each vector of results: [first] is the first one *)
  let factors name j first f =
    let name = Printf.sprintf "%s%d" name j in
    let name = if first = 0 then name else Printf.sprintf "%s_%d" name first in
    const d name (Array.init (lanes ()) (fun i -> f (i land 1) (j * (first + (i / 2)))))
  in
  let cosines first j = factors "K_cos" j first (fun _ jm -> cosine jm n) in
  let sines first j =
    factors "K_sin" j first (fun part jm ->
      let s = sine (jm mod n) n in
      (if part = 0 then -.s else s) +. 0.)
  in
  let sum_of_cosines first =
    List.fold_left
      (fun (j, e) (s, _) -> j + 1, fma d (cosines first j) s e)
      (1, x0)
      pairs
    |> snd
  in
  if n = 3
  then (
    let e = sum_of_cosines 0 in
    let y, _ = turned_results d direction (sines 0 1) (snd (List.hd pairs)) e in
    store_first d (output 0) "3" y)
  else (
    (* the results from [first] on, and N - m in the lane of result m *)
    let results first =
      let e = sum_of_cosines first in
      let t =
        List.fold_left
          (fun (j, t) (_, z) ->
             ( j + 1
             , Some
                 (match t with
                  | None -> mul d (sines first j) z
                  | Some t -> fma d (sines first j) z t) ))
          (1, None)
          pairs
        |> snd
        |> Option.get
      in
      let less = sub d e t in
      let more = add d e t in
      if direction = Forward then less, more else more, less
    in
    let vectors = result_vectors n in
    let y = Array.init vectors (fun v -> results (columns * v)) in
    if n = 5
    then (
      store d (output 0) (fst y.(0));
      store_second d (output 4) (snd y.(0)))
    else (
      (* The results that are missing at the end come first. The first of these stores writes one
         value too many, in front of its three, and the others may write results that a vector
         has too: what comes after them is right in every place. *)
      Array.iteri
        (fun v (_, y') ->
           let first = columns * v in
           if v = 0
           then store d (output (n - columns)) (named d "THREE_BACK" [ y' ])
           else if n - first >= columns * vectors
           then store d (output (n - first - columns + 1)) (named d "FOUR_BACK" [ y' ]))
        y;
      Array.iteri (fun v (y, _) -> store d (output (columns * v)) y) y))
;;

(* --- the kernels -------------------------------------------------------------------------------- *)

(* the operations whose results are used *)
let used (ops : op list) : op list =
  let read = Hashtbl.create 64 in
  let keep (o : op) =
    let kept = o.dst < 0 || Hashtbl.mem read o.dst in
    if kept
    then
      List.iter
        (function
          | Temp i -> Hashtbl.replace read i ()
          | Const _ -> ())
        o.args;
    kept
  in
  List.rev (List.filter keep (List.rev ops))
;;

(* the accesses and shuffles that are functions and macros of these kernels alone, spelled as the
   intrinsics that the header's figures count *)
let spelled (text : string) : string =
  List.fold_left
    (fun text (name, intrinsic) -> Kernel_header.replace_all text name intrinsic)
    text
    [ "load_first(", "_mm256_loadu_ps("
    ; "wrapped_2(", "_mm256_loadu_ps("
    ; "every_lane(", "_mm256_broadcast_ss("
    ; "store_first(", "_mm256_storeu_ps("
    ; "_mm_storeh_pi(", "_mm256_storeu_ps("
    ; "THREE_BACK(", "_mm256_permute4x64_pd("
    ; "FOUR_BACK(", "_mm256_permute4x64_pd("
    ]
;;

type way =
  | One_step
  | Two_steps of int * int

let symbol n direction =
  Printf.sprintf "fcp_whole_%d_%s%s" n (Zcp_stage.word direction) (isa_suffix ())
;;

let whole n way direction : Zcp_file.t =
  let d = create () in
  (match way with
   | One_step -> lane_for_result d direction n
   | Two_steps (a, b) -> two_steps d direction a b);
  d.rev_ops <- List.rev (used (ops d));
  let t = turn ~order:(Printf.sprintf "whole%d" n) d in
  let args = Zcp_file.float_executor_args in
  let symbol = symbol n direction in
  let code =
    target_line ()
    ^ Printf.sprintf "int %s(%s)\n{\n" symbol args
    ^ indent
        4
        ([ "const char *const x = (const char *)in;"
         ; "char *const y = (char *)out;"
         ; "(void)plan;"
         ; "(void)dir;"
         ]
         @ t.lines
         @ [ "return 0;" ])
    ^ "}\n"
  in
  { symbol
  ; others = []
  ; args
  ; title = Printf.sprintf "the transform of %d points, whole" n
  ; computes =
      [ Printf.sprintf
          "One %s complex DFT of %d points, not normalized, from in to out, which may be one \
           array. The values are interleaved, and the buffers need no alignment beyond that of \
           a number."
          (if direction = Forward then "forward" else "backward")
          n
      ; (match way with
         | One_step ->
           "Every element of the input stands in all lanes of a vector. The elements j and N - j are \
            added and subtracted first, and each lane adds up one result from them"
           ^ (match n with
              | 5 -> ". Result 4 is made of the two sums of lane 1, with the other sign of the second."
              | 7 ->
                ". The results 4 to 6 are made of the two sums of the lanes 3 to 1, with the other sign \
                 of the second."
              | 3 -> "."
              | _ ->
                let direct = columns * result_vectors n in
                Printf.sprintf
                  ". The results 0 to %d take %d vectors, and the results %d to %d are made of the \
                   two sums of the results %d to 1, with the other sign of the second."
                  (direct - 1)
                  (result_vectors n)
                  direct
                  (n - 1)
                  (n - direct))
         | Two_steps (a, b) ->
           Printf.sprintf
             "The transform is one of %d x %d points: transforms of %d points over the %d columns, \
              then butterflies of radix %d under the twiddles of 4 rows, or of the rows that are \
              left. The columns are taken in signed digits, so the legs j and -j of these \
              butterflies have conjugate twiddles, and the constants hold the products of the \
              twiddles and the butterfly."
             a
             b
             a
             b
             b)
      ; "The kernel has the parameters of a plan's executor, so that a plan calls it without \
         anything in between. It does not read the first two."
      ]
  ; loop = Some ("the whole transform", counted (spelled (String.concat "\n" t.lines)))
  ; code = preamble [ t ] code ^ code
  }
;;

(* The lengths that have a kernel, and its steps. *)
let ways : (int * way) list =
  [ 3, One_step
  ; 5, One_step
  ; 6, Two_steps (2, 3)
  ; 7, One_step
  ; 9, Two_steps (3, 3)
  ; 10, Two_steps (2, 5)
  ; 11, One_step
  ; 12, Two_steps (4, 3)
  ; 13, One_step
  ; 14, Two_steps (2, 7)
  ; 15, Two_steps (3, 5)
  ; 17, One_step
  ; 18, Two_steps (6, 3)
  ; 19, One_step
  ; 20, Two_steps (4, 5)
  ; 21, Two_steps (3, 7)
  ; 24, Two_steps (6, 4)
  ; 25, Two_steps (5, 5)
  ; 27, Two_steps (9, 3)
  ; 28, Two_steps (4, 7)
  ; 30, Two_steps (10, 3)
  ; 35, Two_steps (7, 5)
  ; 36, Two_steps (12, 3)
  ; 40, Two_steps (10, 4)
  ; 42, Two_steps (14, 3)
  ; 45, Two_steps (15, 3)
  ; 48, Two_steps (12, 4)
  ; 49, Two_steps (7, 7)
  ; 50, Two_steps (10, 5)
  ; 54, Two_steps (6, 9)
  ; 56, Two_steps (14, 4)
  ; 60, Two_steps (20, 3)
  ; 63, Two_steps (21, 3)
  ; 70, Two_steps (10, 7)
  ; 72, Two_steps (24, 3)
  ; 75, Two_steps (15, 5)
  ; 80, Two_steps (20, 4)
  ; 81, Two_steps (9, 9)
  ; 84, Two_steps (21, 4)
  ; 90, Two_steps (10, 9)
  ; 96, Two_steps (12, 8)
  ; 98, Two_steps (14, 7)
  ; 100, Two_steps (25, 4)
  ; 105, Two_steps (15, 7)
  ; 108, Two_steps (12, 9)
  ; 112, Two_steps (28, 4)
  ; 120, Two_steps (15, 8)
  ; 125, Two_steps (25, 5)
  ; 126, Two_steps (14, 9)
  ; 135, Two_steps (15, 9)
  ; 140, Two_steps (20, 7)
  ; 147, Two_steps (21, 7)
  ; 160, Two_steps (20, 8)
  ; 168, Two_steps (21, 8)
  ; 175, Two_steps (25, 7)
  ; 180, Two_steps (20, 9)
  ; 189, Two_steps (21, 9)
  ; 192, Two_steps (24, 8)
  ; 196, Two_steps (28, 7)
  ; 200, Two_steps (25, 8)
  ; 216, Two_steps (24, 9)
  ; 224, Two_steps (28, 8)
  ]
;;

(* the same list for the engine, as a macro that takes what to write for each length *)
let list_of_lengths () : string =
  let rec lines = function
    | [] -> []
    | rest ->
      let line = List.filteri (fun i _ -> i < 12) rest in
      let more = List.filteri (fun i _ -> i >= 12) rest in
      String.concat " " (List.map (fun (n, _) -> Printf.sprintf "X(%d)" n) line) :: lines more
  in
  "/* the lengths that have a kernel for the whole transform */\n\
   #define VFFT_FCP_WHOLE_LENGTHS(X) \\\n    "
  ^ String.concat " \\\n    " (lines ways)
  ^ "\n\n"
;;

let kernels () : Zcp_file.t list =
  List.concat_map (fun (n, way) -> both_ways (whole n way)) ways
;;
