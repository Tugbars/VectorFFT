(* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın *)
(* zcp_file.ml - one kernel file of the ZCP family, from its parts.
 *
 * The modules Zcp_stage (the stages), Zcp_short (whole short transforms) and
 * Zcp_long (the two passes of the longest transforms) each give a list of these
 * records; bin/emit_zcp.ml writes one file for each of them, and the header with
 * the prototypes. A file holds one function, or a few forms of one kernel that
 * take the same arguments. The files are not cells of the corpus (Corpus): the
 * engines that run them, src/core/il/rank1/zcp.h and zcp_long.h, name each
 * kernel themselves. *)

type t =
  { symbol : string
    (* the function: radix8_zcp_last_fwd_avx2. "_fwd" stays out of the file name,
       as everywhere in the tree: radix8_zcp_last_avx2.c, radix8_zcp_last_bwd_avx2.c *)
  ; others : string list
    (* the other functions of the file: forms of the same kernel, with the same parameters *)
  ; args : string (* its parameters, as C: "const double *in, double *out" *)
  ; title : string (* the end of the header's first line: "symbol - title" *)
  ; computes : string list (* the paragraphs of "What it computes" *)
  ; loop : (string * string) option
    (* what one pass over the main loop is, and the C text of that loop: the
       header's figures are then those of this text *)
  ; code : string (* the C text, from the first #include on *)
  }

(* [s] without the first "_fwd" in it *)
let without_fwd (s : string) : string =
  let k = Kernel_header.find_from s 0 "_fwd" in
  if k < 0 then s else String.sub s 0 k ^ String.sub s (k + 4) (String.length s - k - 4)
;;

let file_name (t : t) : string = without_fwd t.symbol ^ ".c"

(* The parameters of a plan's executor: vfft_execute jumps to such a function and returns what
   it returns (k1_go in src/core/common/plan/vfft_internal.h). A kernel that has them stands in
   the plan itself. It does not read the first two, and it returns 0. *)
let executor_args = "const void *plan, int dir, const double *in, double *out"
let float_executor_args = "const void *plan, int dir, const float *in, float *out"

(* the type of what a function with the parameters [args] returns *)
let result (args : string) : string =
  if args = executor_args || args = float_executor_args then "int" else "void"
;;

(* the functions of the file *)
let functions (t : t) : string list = t.symbol :: t.others

let prototypes (t : t) : string list =
  List.map
    (fun symbol -> Printf.sprintf "%s %s(%s);" (result t.args) symbol t.args)
    (functions t)
;;

(* the whole file: the header with its figures, then the code. [emitter]: the program that
   writes it *)
let text ?(emitter = "emit_zcp.exe") ~(isa : Isa.t) (t : t) : string =
  Emit_render.provenance_argv
  := Some [| emitter; "--isa"; isa.name; "--kernel"; t.symbol |];
  let header = Kernel_header.make ~isa ~symbol:t.symbol ~title:t.title t.computes in
  Option.iter (fun (what, body) -> Kernel_header.main_body ~what body) t.loop;
  Kernel_header.finalize (header ^ t.code)
;;

(* The argument of the kernels that run the first stages of a long transform on line
   blocks: the engine fills an array of these. *)
let block_type () =
  let columns = Zcp_ir.lanes () in
  Printf.sprintf
    "/* %d neighbouring columns of the input: where they stand and where they go, in \
     bytes */\n\
     typedef struct zcp_block\n\
     {\n\
    \    size_t line;    /* of the input */\n\
    \    int turned;     /* the columns stand for negative numbers */\n\
    \    int n;          /* columns of this kind, at most %d */\n\
    \    size_t from[%d]; /* in the buffer */\n\
    \    size_t to[%d];   /* in the work plane */\n\
     } zcp_block_t;\n"
    columns
    columns
    columns
    columns
;;

(* The file of the constant one (Zcp_stage.one_symbol), which the kernels read by
   reference. *)
let one_file ?(family = "ZCP") ~(symbol : string) () : string =
  Emit_render.license_header
  ^ Printf.sprintf
      "/* %s - the constant one of the %s kernels. A kernel that has more additions than\n\
      \ * the ports of the adders can take writes some of them as multiply-adds by one. \
       A compiler\n\
      \ * that knows the value would turn those back into additions, so it stands in a \
       file of its own.\n\
      \ * Generated file: change the generator, not this file. */\n\
       extern const %s %s[%d];\n\
       const %s %s[%d] __attribute__((aligned(%d))) = { %s };\n"
      symbol
      family
      (Zcp_ir.elem ())
      symbol
      (Zcp_ir.lanes ())
      (Zcp_ir.elem ())
      symbol
      (Zcp_ir.lanes ())
      (Zcp_ir.vector ())
      (String.concat ", " (List.map Zcp_ir.literal (Array.to_list (Zcp_ir.all_lanes 1.))))
;;

(* A header with the prototypes of all kernels of a family. [types]: the declarations that
   they need. *)
let header_of
      ~(family : string)
      ~(engine : string)
      ~(types : string)
      ~(isa : Isa.t)
      (kernels : t list)
  : string
  =
  let small = String.lowercase_ascii family in
  let guard =
    Printf.sprintf "VFFT_%s_REGISTRY_%s_H" family (String.uppercase_ascii isa.name)
  in
  Printf.sprintf
    "/* SPDX-License-Identifier: MIT\n\
    \ * Copyright (c) 2026 Tuğbars Heptaşkın */\n\
     /* %s_registry_%s.h - the kernels of %s (%s). Generated by\n\
    \ * emit_%s.exe --isa %s --header: change the generator, not this file. */\n\
     #ifndef %s\n\
     #define %s\n\
     #include <stddef.h>\n\n"
    small
    isa.name
    family
    engine
    small
    isa.name
    guard
    guard
  ^ types
  ^ String.concat "" (List.map (fun p -> p ^ "\n") (List.concat_map prototypes kernels))
  ^ "\n#endif\n"
;;

let header ~(isa : Isa.t) (kernels : t list) : string =
  header_of
    ~family:"ZCP"
    ~engine:"src/core/il/rank1/zcp.h"
    ~types:(block_type () ^ "\n")
    ~isa
    kernels
;;
