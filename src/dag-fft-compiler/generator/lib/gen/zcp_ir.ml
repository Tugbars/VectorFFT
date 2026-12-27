(* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın *)
(* zcp_ir.ml - the kernels of the ZCP family as lists of operations, and the C
 * text of such a list.
 *
 * A kernel is written by three separate choices, and each has a place of its own:
 *   the mix      which additions run inside a fused multiply-add: the butterflies of
 *                Zcp_stage and Zcp_short, which build the list
 *   the order    in which the operations are written: Zcp_orders, or the order in
 *                which the list was built
 *   the strides  run-time arguments of the stage kernels, so that one kernel serves
 *                every length
 *
 * A load has no place of its own in an order: it is written just before the first
 * operation that uses it, which keeps few values alive.
 *
 * SHUFFLES. On Intel's cores from Ice Lake on, vshufpd, vpunpcklqdq, vpunpckhqdq and
 * vpshufd run on ports 1 and 5, while vunpcklpd, vunpckhpd and vpermilpd run on port 5
 * alone. The kernels are written so that additions and shuffles fill those two ports,
 * so every shuffle within the 16-byte lanes is written in a form for both. GCC turns
 * _mm256_shuffle_pd(x, x, i) into vpermilpd, hence the instruction by name (SHUF). For
 * floats the same holds: vshufps, vpunpckldq, vpunpckhdq and the shuffles of 64 bits run
 * on both ports, vunpcklps, vunpckhps and vpermilps on port 5 alone. *)

(* The instruction set that the kernels are written for: Isa.avx2, 4 doubles in a vector
   of 32 bytes, or Isa.avx2_f32, 8 floats. bin/emit_zcp.ml sets it before it asks for a
   kernel. *)
let target : Isa.t ref = ref Isa.avx2
let single () : bool = Isa.is_f32 !target

(* the numbers of a vector, which are also the complex values of a line of 64 bytes *)
let lanes () : int = !target.vec_width

(* the bytes of a complex value *)
let point () : int = 64 / lanes ()

type value =
  | Temp of int
  | Const of string

(* base + leg * stride + offset. The stride belongs to the base and is a run-time
   argument; a kernel of a fixed length uses leg 0 only. *)
type address =
  { base : string
  ; leg : int
  ; offset : int
  }

type kind =
  | Load of address (* 32 bytes *)
  | Load_both of address (* 16 bytes, to both lanes *)
  | Load_wrapped of address * int
    (* 4 neighbouring values of a cyclic array of floats. The address is that of the first
       one, near the end of the array, and so many stand in front of its end *)
  | Store of address
  | Store_half of address * int (* 16 bytes: lane 0 or 1 *)
  | Arith of string (* the name of an intrinsic without prefix and suffix: "fmadd" *)
  | Shuffle of int (* vshufpd with this immediate *)
  | Named of string (* a shuffle of floats by the name of its macro (shuffle_macros) *)

type op =
  { dst : int (* -1 for a store *)
  ; kind : kind
  ; args : value list
  ; block : int (* the part of the kernel that it belongs to *)
  }

(* a list that is being built *)
type t =
  { mutable rev_ops : op list
  ; mutable temps : int
  ; mutable consts : (string * float array) list
  ; mutable block : int
  }

let create () = { rev_ops = []; temps = 0; consts = []; block = 0 }

let push (d : t) (kind : kind) (args : value list) : value =
  let dst = d.temps in
  d.temps <- dst + 1;
  d.rev_ops <- { dst; kind; args; block = d.block } :: d.rev_ops;
  Temp dst
;;

let load d a = push d (Load a) []
let load_both d a = push d (Load_both a) []

let store d a v =
  d.rev_ops <- { dst = -1; kind = Store a; args = [ v ]; block = d.block } :: d.rev_ops
;;

let store_half d a lane v =
  d.rev_ops
  <- { dst = -1; kind = Store_half (a, lane); args = [ v ]; block = d.block } :: d.rev_ops
;;

let add d a b = push d (Arith "add") [ a; b ]
let sub d a b = push d (Arith "sub") [ a; b ]
let mul d a b = push d (Arith "mul") [ a; b ]
let fma d a b c = push d (Arith "fmadd") [ a; b; c ] (* a b + c *)
let fnma d a b c = push d (Arith "fnmadd") [ a; b; c ] (* c - a b *)
let fms d a b c = push d (Arith "fmsub") [ a; b; c ] (* a b - c *)
let fnms d a b c = push d (Arith "fnmsub") [ a; b; c ] (* - a b - c *)
let shuffle d a b imm = push d (Shuffle imm) [ a; b ]
let named d name args = push d (Named name) args

(* From the real and the imaginary parts of a line its interleaved values: the first half
   of them and the second one. *)
let interleaved_low d re im =
  if single () then named d "UNLO" [ re; im ] else shuffle d re im 0
;;

let interleaved_high d re im =
  if single () then named d "UNHI" [ re; im ] else shuffle d re im 15
;;

(* and back: the first and the second numbers of the interleaved values in two vectors *)
let first_numbers d a b = if single () then named d "EVEN" [ a; b ] else shuffle d a b 0
let second_numbers d a b = if single () then named d "ODD" [ a; b ] else shuffle d a b 15

let const (d : t) (name : string) (x : float array) : value =
  if not (List.mem_assoc name d.consts) then d.consts <- d.consts @ [ name, x ];
  Const name
;;

let all_lanes (x : float) : float array = Array.make (lanes ()) x
let sqrt_half = 0.70710678118654752440
let ops (d : t) : op list = List.rev d.rev_ops

let is_load (o : op) : bool =
  match o.kind with
  | Load _ | Load_both _ | Load_wrapped _ -> true
  | Store _ | Store_half _ | Arith _ | Shuffle _ | Named _ -> false
;;

(* --- the C text ------------------------------------------------------------- *)

(* the shortest decimal that reads back as [x], or as the float nearest to it *)
let literal (x : float) : string =
  let bits = Int32.bits_of_float in
  let same y = if single () then bits y = bits x else y = x in
  let rec go p =
    let s = Printf.sprintf "%.*g" p x in
    if p = 17 || same (float_of_string s) then s else go (p + 1)
  in
  let s = go 1 in
  let s = if String.contains s '.' || String.contains s 'e' then s else s ^ ".0" in
  if single () then s ^ "f" else s
;;

(* What the statements of a list need besides the list. *)
type style =
  { at : address -> string (* the C text of an address *)
  ; bytes : bool (* the pointers are char *, so an access needs a cast *)
  ; load : string -> string (* the 32-byte load for a base: "loadu", "load" *)
  ; store :
      string -> string (* the 32-byte store for a base: "storeu", "store", "stream" *)
  ; const : string -> string (* the C name of a constant *)
  ; temp : int -> string (* the C name of a value *)
  }

let bracket (s : string) : string = if String.contains s ' ' then "(" ^ s ^ ")" else s

(* the type of a number in C, and the ending of the intrinsics *)
let elem () : string = Isa.elem !target
let sfx () : string = Isa.sfx !target

let source (y : style) (a : address) : string =
  if y.bytes then Printf.sprintf "(const %s *)%s" (elem ()) (bracket (y.at a)) else y.at a
;;

let destination (y : style) (a : address) : string =
  if y.bytes then Printf.sprintf "(%s *)%s" (elem ()) (bracket (y.at a)) else y.at a
;;

(* the expression of an operation whose arguments have the names [args] *)
let expression (y : style) (kind : kind) (args : string list) : string =
  match kind, args with
  | Load a, _ -> Printf.sprintf "_mm256_%s_%s(%s)" (y.load a.base) (sfx ()) (source y a)
  | Load_both a, _ ->
    Printf.sprintf "_mm256_broadcast_pd((const __m128d *)%s)" (bracket (y.at a))
  | Load_wrapped (a, before), _ ->
    Printf.sprintf
      "wrapped_%d(%s, %s)"
      before
      (y.at a)
      (y.at { a with leg = 0; offset = 0 })
  | Shuffle 0, [ a; b ] -> Printf.sprintf "UNLO(%s, %s)" a b
  | Shuffle 15, [ a; b ] -> Printf.sprintf "UNHI(%s, %s)" a b
  | Shuffle 5, [ a; b ] when a = b -> Printf.sprintf "SWAP(%s)" a
  | Shuffle imm, [ a; b ] -> Printf.sprintf "SHUF(%s, %s, %d)" a b imm
  | Arith name, _ ->
    Printf.sprintf "_mm256_%s_%s(%s)" name (sfx ()) (String.concat ", " args)
  | Named name, _ -> Printf.sprintf "%s(%s)" name (String.concat ", " args)
  | (Store _ | Store_half _ | Shuffle _), _ -> invalid_arg "Zcp_ir.expression"
;;

let statement (y : style) (o : op) (args : string list) : string =
  match o.kind, args with
  | Store a, [ v ] ->
    Printf.sprintf "_mm256_%s_%s(%s, %s);" (y.store a.base) (sfx ()) (destination y a) v
  | Store_half (a, 0), [ v ] ->
    Printf.sprintf "_mm_storeu_ps(%s, _mm256_castps256_ps128(%s));" (destination y a) v
  | Store_half (a, _), [ v ] ->
    Printf.sprintf "_mm_storeu_ps(%s, _mm256_extractf128_ps(%s, 1));" (destination y a) v
  | kind, _ ->
    Printf.sprintf
      "const %s %s = %s;"
      !target.vec_type
      (y.temp o.dst)
      (expression y kind args)
;;

(* The statements of [ops], a load just before the first statement that uses it.
   [order]: position -> the operation written there, loads not counted.
   [between]: lines that are spread evenly among the statements, for prefetches. *)
let statements
      ?(order : int array option)
      ?(between : string list = [])
      (y : style)
      (ops : op list)
  : string list
  =
  let loads = Hashtbl.create 64 in
  List.iter (fun o -> if is_load o then Hashtbl.replace loads o.dst o) ops;
  let body = Array.of_list (List.filter (fun o -> not (is_load o)) ops) in
  let n = Array.length body in
  let order =
    match order with
    | None -> Array.init n Fun.id
    | Some order when Array.length order = n -> order
    | Some _ -> invalid_arg "Zcp_ir.statements: an order of another length"
  in
  let lines = ref [] in
  let put l = lines := l :: !lines in
  let name = function
    | Const c -> y.const c
    | Temp i ->
      (match Hashtbl.find_opt loads i with
       | Some o ->
         Hashtbl.remove loads i;
         put (statement y o [])
       | None -> ());
      y.temp i
  in
  let every = max 1 (n / (List.length between + 1)) in
  let between = ref between in
  Array.iteri
    (fun position i ->
       (match !between with
        | l :: rest when position mod every = every - 1 ->
          put l;
          between := rest
        | _ -> ());
       let o = body.(i) in
       let args = List.map name o.args in
       put (statement y o args))
    order;
  List.rev_append !lines !between
;;

(* --- pieces of a kernel file -------------------------------------------------- *)

let includes = "#include <immintrin.h>\n#include <stddef.h>\n"

(* The shuffles that a text uses, as macros. SHUF is a macro and not a function: its
   immediate has to be a constant at every optimization level.
   UNLO, UNHI and SWAP are intrinsics for vectors of integers, or, for the names in
   [by_name], instructions by their names. Both forms run on the same two ports with GCC.
   But the intrinsics come with casts between the two kinds of vectors, and in a kernel that
   needs more registers than there are the form changes which values GCC keeps on the stack.
   Neither form is the better one for every kernel. ICX makes the instruction for port 5 of
   such an intrinsic. *)
let macros_of_doubles ~(by_name : string list) (text : string) : string =
  let uses name = Kernel_header.find_from text 0 (name ^ "(") >= 0 in
  let one name definition = if uses name then definition else "" in
  let unpack name intrinsic instruction =
    one
      name
      (if List.mem name by_name
       then
         Printf.sprintf
           {|#define %s(a, b)                                                                         \
    __extension__({                                                                        \
        __m256d r_;                                                                        \
        __asm__("%s %%2, %%1, %%0" : "=x"(r_) : "x"(a), "x"(b));                     \
        r_;                                                                                \
    })
|}
           name
           instruction
       else
         Printf.sprintf
           {|#define %s(a, b) \
    _mm256_castsi256_pd(%s(_mm256_castpd_si256(a), _mm256_castpd_si256(b)))
|}
           name
           intrinsic)
  in
  let block =
    unpack "UNLO" "_mm256_unpacklo_epi64" "vpunpcklqdq"
    ^ unpack "UNHI" "_mm256_unpackhi_epi64" "vpunpckhqdq"
    ^ one
        "SWAP"
        (if List.mem "SWAP" by_name
         then
           "#define \
            SWAP(a)                                                                            \
            \\\n\
           \    \
            __extension__({                                                                        \
            \\\n\
           \        __m256d \
            r_;                                                                        \\\n\
           \        __asm__(\"vshufpd $5, %1, %1, %0\" : \"=x\"(r_) : \
            \"x\"(a));                             \\\n\
           \        \
            r_;                                                                                \
            \\\n\
           \    })\n"
         else
           "#define SWAP(a) \
            _mm256_castsi256_pd(_mm256_shuffle_epi32(_mm256_castpd_si256(a), 0x4E))\n")
    ^ one
        "SHUF"
        "#define SHUF(a, b, \
         imm)                                                                    \\\n\
        \    \
         __extension__({                                                                        \
         \\\n\
        \        __m256d \
         r_;                                                                        \\\n\
        \        __asm__(\"vshufpd %3, %2, %1, %0\" : \"=x\"(r_) : \"x\"(a), \"x\"(b), \
         \"i\"(imm));         \\\n\
        \        \
         r_;                                                                                \
         \\\n\
        \    })\n"
  in
  if block = ""
  then ""
  else
    "/* shuffles within the 16-byte lanes, in the forms that run on two ports */\n"
    ^ block
;;

(* The shuffles of floats. An intrinsic for vectors of integers stands for one of floats
   where only that instruction runs on two ports. *)
let float_shuffles : (string * string * string) list =
  let integer intrinsic more =
    Printf.sprintf "_mm256_castsi256_ps(%s(%s))" intrinsic more
  in
  let two name intrinsic =
    name, "a, b", integer intrinsic "_mm256_castps_si256(a), _mm256_castps_si256(b)"
  in
  [ two "UNLO" "_mm256_unpacklo_epi32"
  ; two "UNHI" "_mm256_unpackhi_epi32"
  ; two "PAIRLO" "_mm256_unpacklo_epi64"
  ; two "PAIRHI" "_mm256_unpackhi_epi64"
  ; "EVEN", "a, b", "_mm256_shuffle_ps(a, b, 0x88)"
  ; "ODD", "a, b", "_mm256_shuffle_ps(a, b, 0xDD)"
  ; "SWAP", "a", integer "_mm256_shuffle_epi32" "_mm256_castps_si256(a), 0xB1"
  ]
;;

(* the loads around the end of a cyclic array: the last values in front of [end], then
   the first ones at [start] *)
let wrapped_loads : (string * string) list =
  [ ( "wrapped_3("
    , {|/* 4 values of a cyclic array: the 3 at last, which are its last ones, and its first one */
static inline __attribute__((always_inline)) __m256 wrapped_3(const char *last, const char *start)
{
    const __m128 low = _mm_loadu_ps((const float *)last);
    const __m128 high = _mm_castsi128_ps(_mm_loadl_epi64((const __m128i *)(last + 16)));
    return _mm256_insertf128_ps(_mm256_castps128_ps256(low),
                                _mm_loadh_pi(high, (const __m64 *)start), 1);
}
|}
    )
  ; ( "wrapped_1("
    , {|/* 4 values of a cyclic array: the one at last, which is its last one, and its first 3 */
static inline __attribute__((always_inline)) __m256 wrapped_1(const char *last, const char *start)
{
    const __m128 low = _mm_castsi128_ps(_mm_loadl_epi64((const __m128i *)last));
    return _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadh_pi(low, (const __m64 *)start)),
                                _mm_loadu_ps((const float *)(start + 8)), 1);
}
|}
    )
  ]
;;

let macros_of_floats (text : string) : string =
  let uses name = Kernel_header.find_from text 0 name >= 0 in
  let macro (name, args, body) =
    let line = Printf.sprintf "#define %s(%s) %s\n" name args body in
    if not (uses (name ^ "("))
    then ""
    else if String.length line <= 101
    then line
    else Printf.sprintf "#define %s(%s) \\\n    %s\n" name args body
  in
  let macros = String.concat "" (List.map macro float_shuffles) in
  let loads =
    String.concat
      ""
      (List.map (fun (name, code) -> if uses name then code else "") wrapped_loads)
  in
  (if macros = ""
   then ""
   else
     "/* shuffles, those within the 16-byte lanes in the forms that run on two ports */\n")
  ^ macros
  ^ loads
;;

let shuffle_macros ?(by_name = []) (text : string) : string =
  if single () then macros_of_floats text else macros_of_doubles ~by_name text
;;

(* the text with the shuffle macros spelled as the intrinsics that the header's figures count *)
let counted (text : string) : string =
  let spelled intrinsic names text =
    List.fold_left
      (fun t name -> Kernel_header.replace_all t (name ^ "(") (intrinsic ^ "("))
      text
      names
  in
  if single ()
  then
    text
    |> spelled
         "_mm256_shuffle_ps"
         [ "UNLO"; "UNHI"; "PAIRLO"; "PAIRHI"; "EVEN"; "ODD"; "SWAP" ]
  else spelled "_mm256_shuffle_pd" [ "UNLO"; "UNHI"; "SWAP"; "SHUF" ] text
;;

(* GCC's second scheduling pass runs after the registers are chosen and moves the
   statements out of their order. *)
let keep_order : string =
  "/* The order of the statements decides which operations the core finds ready at one \
   time. GCC's\n\
  \ * scheduling after the register allocation would change it. */\n\
   #if defined(__GNUC__) && !defined(__clang__)\n\
   #pragma GCC optimize(\"no-schedule-insns2\")\n\
   #endif\n"
;;

let const_lines (names : (string * float array) list) : string =
  String.concat
    ""
    (List.map
       (fun (n, x) ->
          Printf.sprintf
            "static const %s %s = { %s };\n"
            !target.vec_type
            n
            (String.concat ", " (List.map literal (Array.to_list x))))
       names)
;;

let indent (n : int) (lines : string list) : string =
  String.concat "" (List.map (fun l -> String.make n ' ' ^ l ^ "\n") lines)
;;
