(* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın *)
(* kernel_header.ml - the comment that opens every generated kernel file.
 *
 * A kernel file is read by people who maintain the library, so its header says
 * what the kernel is for, in the same order for every kernel:
 *
 *   the licence lines
 *   the function name, and one line that says what the kernel is
 *   What it computes   the input, the output, the tables and the counts
 *   Figures            operation counts, values alive at once (where the text shows
 *                      them), the compiler's stack traffic
 *   Made by            the command line that regenerates the file
 *
 * A family builds the text with [make]. The figures are taken from the text of
 * the finished file, which does not exist yet when the header is written: [make]
 * leaves a marker line in their place, and [finalize] replaces it once the whole
 * file is in hand. A header changes no code: everything from the first #include
 * on is what it was.
 *
 * Why the figures come from the text. The families build their bodies in
 * different ways (a DAG scheduler, hand-written templates, several passes), and
 * the one thing they share is the C they emit. Counting the intrinsics of that C
 * gives the same figures for every family, and they describe exactly what the
 * compiler is given. *)

(* --- small text tools (the generator links no regular-expression library) ----- *)

let is_ident_char (c : char) : bool =
  match c with
  | 'a' .. 'z' | 'A' .. 'Z' | '0' .. '9' | '_' -> true
  | _ -> false
;;

let starts_with ~(prefix : string) (s : string) : bool =
  let n = String.length prefix in
  String.length s >= n && String.sub s 0 n = prefix
;;

(* the first position of [sub] in [s] at or after [from]; -1 when there is none *)
let find_from (s : string) (from : int) (sub : string) : int =
  let n = String.length s
  and m = String.length sub in
  let rec go i =
    if i + m > n then -1 else if String.sub s i m = sub then i else go (i + 1)
  in
  if m = 0 then from else go from
;;

(* the text without its C comments; a comment becomes one space *)
let strip_comments (s : string) : string =
  let n = String.length s in
  let b = Buffer.create n in
  let rec go i =
    if i < n
    then
      if i + 1 < n && s.[i] = '/' && s.[i + 1] = '*'
      then (
        let j = find_from s (i + 2) "*/" in
        Buffer.add_char b ' ';
        if j >= 0 then go (j + 2))
      else if i + 1 < n && s.[i] = '/' && s.[i + 1] = '/'
      then (
        let j = find_from s i "\n" in
        Buffer.add_char b ' ';
        if j >= 0 then go j)
      else (
        Buffer.add_char b s.[i];
        go (i + 1))
  in
  go 0;
  Buffer.contents b
;;

(* the identifiers of a text, in order, each with the position just after it *)
let identifiers_at (s : string) : (string * int) list =
  let n = String.length s in
  let acc = ref [] in
  let i = ref 0 in
  while !i < n do
    if is_ident_char s.[!i]
    then (
      let j = ref !i in
      while !j < n && is_ident_char s.[!j] do
        incr j
      done;
      (* a token that starts with a digit is a number, not a name *)
      (match s.[!i] with
       | '0' .. '9' -> ()
       | _ -> acc := (String.sub s !i (!j - !i), !j) :: !acc);
      i := !j)
    else incr i
  done;
  List.rev !acc
;;

let identifiers (s : string) : string list = List.map fst (identifiers_at s)

(* whether the call that ends its name at [j] has a number as its first argument *)
let literal_argument (s : string) (j : int) : bool =
  let n = String.length s in
  let rec skip i =
    if i < n && (s.[i] = ' ' || s.[i] = '\n' || s.[i] = '\r' || s.[i] = '\t') then skip (i + 1) else i
  in
  let i = skip j in
  if i < n && s.[i] = '('
  then (
    let k = skip (i + 1) in
    k < n
    &&
    match s.[k] with
    | '0' .. '9' | '-' | '+' | '.' -> true
    | _ -> false)
  else false
;;

(* The words of a text. An index expression, from "[" to its "]", is one word even
 * where it holds spaces, so that a line never breaks inside zin[2*(l*Ls + k)]. *)
let words_of (s : string) : string list =
  let depth_of w d =
    String.fold_left
      (fun d c ->
         match c with
         | '[' -> d + 1
         | ']' -> max 0 (d - 1)
         | _ -> d)
      d
      w
  in
  let acc, cur, _ =
    List.fold_left
      (fun (acc, cur, d) w ->
         let d' = depth_of w d in
         let cur = if cur = "" then w else cur ^ " " ^ w in
         if d' = 0 then cur :: acc, "", 0 else acc, cur, d')
      ([], "", 0)
      (List.filter (fun w -> w <> "") (String.split_on_char ' ' s))
  in
  List.rev (if cur = "" then acc else cur :: acc)
;;

(* greedy line filling: the words of [s] in lines of at most [width] characters *)
let wrap ~(width : int) (s : string) : string list =
  let words = words_of s in
  let lines = ref []
  and cur = Buffer.create width in
  List.iter
    (fun w ->
       if Buffer.length cur > 0 && Buffer.length cur + 1 + String.length w > width
       then (
         lines := Buffer.contents cur :: !lines;
         Buffer.clear cur);
       if Buffer.length cur > 0 then Buffer.add_char cur ' ';
       Buffer.add_string cur w)
    words;
  if Buffer.length cur > 0 then lines := Buffer.contents cur :: !lines;
  List.rev !lines
;;

(* --- the header ------------------------------------------------------------ *)

(* "a" or "an" before a number that is read aloud: an 8-point, an 11-point, an 18-point *)
let an (n : int) : string =
  let s = string_of_int n in
  if s.[0] = '8' || n = 11 || n = 18 then "an" else "a"
;;

let marker = " * @FIGURES@\n"

(* what [finalize] needs from the family that wrote the header *)
let cur_isa : Isa.t option ref = ref None
let cur_symbol : string ref = ref ""
let cur_main : (string * string) option ref = ref None

(* The text of the main loop of the kernel that is being emitted, and what one
 * pass over it is ("one iteration of the main loop: 2 columns"). The figures
 * are then those of this text. A family that does not call it gets the figures
 * of the widest vector code of the whole file. *)
let main_body ~(what : string) (text : string) : unit = cur_main := Some (what, text)

(* The same for a family whose main loop is the first loop of the file: the
 * text is then taken from the finished file, and [what] says what one pass
 * over it is. *)
let cur_first : string option ref = ref None
let first_loop ~(what : string) : unit = cur_first := Some what

(* A paragraph is filled to the line width. A line of a paragraph that starts
 * with two spaces is kept as it is: a formula, or a row of a table. *)
let text_width = 93

let paragraph_lines (p : string) : string list =
  List.concat_map
    (fun l -> if starts_with ~prefix:"  " l then [ l ] else wrap ~width:text_width l)
    (String.split_on_char '\n' p)
;;

let make
      ?(license = true)
      ~(isa : Isa.t)
      ~(symbol : string)
      ~(title : string)
      ?(made_by : string list = [])
      (computes : string list)
  : string
  =
  cur_isa := Some isa;
  cur_symbol := symbol;
  let b = Buffer.create 2048 in
  if license then Buffer.add_string b Emit_render.license_header;
  let title = if title <> "" && title.[String.length title - 1] = '.' then title else title ^ "." in
  let head = wrap ~width:(text_width + 2) (Printf.sprintf "%s - %s" symbol title) in
  List.iteri
    (fun i l -> Buffer.add_string b ((if i = 0 then "/* " else " * ") ^ l ^ "\n"))
    head;
  Buffer.add_string b " * Generated file: change the generator, not this file.\n";
  Buffer.add_string b " *\n * What it computes\n";
  List.iter
    (fun p -> List.iter (fun l -> Buffer.add_string b (" *   " ^ l ^ "\n")) (paragraph_lines p))
    computes;
  Buffer.add_string b " *\n";
  Buffer.add_string b marker;
  Buffer.add_string b " *\n * Made by\n";
  let argv =
    let a =
      match !Emit_render.provenance_argv with
      | Some a -> Array.copy a
      | None -> Array.copy Sys.argv
    in
    (* the program name without its path: the path belongs to one machine *)
    if Array.length a > 0 then a.(0) <- Filename.basename a.(0);
    String.concat " " (Array.to_list a)
  in
  Buffer.add_string b (" *   " ^ argv ^ "\n");
  (match Emit_render.provenance_env_overrides () with
   | "(none)" -> ()
   | env -> Buffer.add_string b (" *   with the environment: " ^ env ^ "\n"));
  List.iter
    (fun p -> List.iter (fun l -> Buffer.add_string b (" *   " ^ l ^ "\n")) (paragraph_lines p))
    made_by;
  Buffer.add_string b " */\n";
  Buffer.contents b
;;

(* --- the figures ----------------------------------------------------------- *)

type counts =
  { mutable addsub : int
  ; mutable mul : int
  ; mutable fma : int
  ; mutable sign : int
  ; mutable shuffle : int
  ; mutable load : int
  ; mutable bcast : int (* scalars to a register: broadcast_sd, set1, set, setr *)
  ; mutable bcast16 : int (* 16 bytes to both halves of one: broadcast_pd, broadcast_ps *)
  ; mutable store : int
  ; mutable prefetch : int
  ; mutable other : int
  }

let prefixes = [ 512, "_mm512_"; 256, "_mm256_"; 128, "_mm_" ]

(* the width of an intrinsic name, and the name without its prefix and mask word *)
let split_intrinsic (id : string) : (int * string) option =
  let rec go = function
    | [] -> None
    | (w, p) :: rest ->
      if starts_with ~prefix:p id
      then (
        let r = String.sub id (String.length p) (String.length id - String.length p) in
        let r =
          List.fold_left
            (fun r m ->
               if starts_with ~prefix:m r
               then String.sub r (String.length m) (String.length r - String.length m)
               else r)
            r
            [ "maskz_"; "mask3_"; "mask_" ]
        in
        Some (w, r))
      else go rest
  in
  go prefixes
;;

let classify (c : counts) (r : string) : unit =
  let is l = List.exists (fun p -> starts_with ~prefix:p r) l in
  if is [ "fmadd"; "fmsub"; "fnmadd"; "fnmsub" ]
  then c.fma <- c.fma + 1
  else if is [ "add"; "sub" ]
  then c.addsub <- c.addsub + 1
  else if is [ "mul" ]
  then c.mul <- c.mul + 1
  else if is [ "xor"; "andnot"; "and_"; "or_" ]
  then c.sign <- c.sign + 1
  else if is [ "cast"; "undefined"; "setzero" ]
  then () (* no instruction *)
  else if is [ "broadcast_s"; "set1"; "set_"; "setr" ]
  then c.bcast <- c.bcast + 1
  else if is [ "broadcast_p" ]
  then c.bcast16 <- c.bcast16 + 1
  else if is [ "loadu"; "load_"; "maskload"; "i32gather"; "i64gather" ]
  then c.load <- c.load + 1
  else if is [ "storeu"; "store_"; "stream"; "maskstore" ]
  then c.store <- c.store + 1
  else if is [ "prefetch" ]
  then c.prefetch <- c.prefetch + 1
  else if
    is
      [ "unpack"
      ; "permute"
      ; "shuffle"
      ; "blend"
      ; "insert"
      ; "extract"
      ; "movedup"
      ; "movehdup"
      ; "moveldup"
      ; "broadcast_f"
      ; "alignr"
      ]
  then c.shuffle <- c.shuffle + 1
  else c.other <- c.other + 1
;;

let vector_types = [ "__m512d"; "__m512"; "__m256d"; "__m256"; "__m128d"; "__m128" ]

(* The largest number of vector values that are alive at once when the
 * statements run in the order in which they are written. A value is alive from
 * the statement that defines it to the last statement that names it. A name
 * that is declared again in a later block is a new value. *)
let peak_alive (text : string) : int =
  let n = String.length text in
  let stmts = ref [] in
  (* a statement is (its text, the block depth at which it stands) *)
  let cur = Buffer.create 256
  and depth = ref 0
  and paren = ref 0 in
  let flush () =
    if Buffer.length cur > 0 then stmts := (Buffer.contents cur, !depth) :: !stmts;
    Buffer.clear cur
  in
  for i = 0 to n - 1 do
    match text.[i] with
    | '(' ->
      incr paren;
      Buffer.add_char cur '('
    | ')' ->
      decr paren;
      Buffer.add_char cur ')'
    | ';' when !paren = 0 -> flush ()
    | '{' ->
      flush ();
      incr depth
    | '}' ->
      flush ();
      decr depth;
      (* an empty statement at the depth of the closed block ends its values *)
      stmts := ("", !depth) :: !stmts
    | c -> Buffer.add_char cur c
  done;
  flush ();
  let stmts = Array.of_list (List.rev !stmts) in
  let ns = Array.length stmts in
  let delta = Array.make (ns + 1) 0 in
  (* for each name, its values that are still in scope: (defined at, last named at, depth) *)
  let live : (string, (int * int ref * int) list) Hashtbl.t = Hashtbl.create 256 in
  let close (d, l, _) =
    if !l > d
    then (
      delta.(d) <- delta.(d) + 1;
      delta.(!l) <- delta.(!l) - 1)
  in
  Array.iteri
    (fun i (s, dep) ->
       if s = ""
       then
         (* a block closed: the values declared deeper than [dep] end here *)
         Hashtbl.filter_map_inplace
           (fun _ insts ->
              let keep, gone = List.partition (fun (_, _, d) -> d <= dep) insts in
              List.iter close gone;
              if keep = [] then None else Some keep)
           live
       else (
         let ids = identifiers s in
         let def, uses =
           match ids with
           | "const" :: ty :: name :: rest when List.mem ty vector_types -> Some name, rest
           | ty :: name :: rest when List.mem ty vector_types -> Some name, rest
           | l -> None, l
         in
         List.iter
           (fun u ->
              match Hashtbl.find_opt live u with
              | Some ((_, l, _) :: _) -> l := i
              | _ -> ())
           uses;
         match def with
         | Some name ->
           let old = Option.value (Hashtbl.find_opt live name) ~default:[] in
           Hashtbl.replace live name ((i, ref i, dep) :: old)
         | None -> ()))
    stmts;
  Hashtbl.iter (fun _ insts -> List.iter close insts) live;
  let peak = ref 0
  and run = ref 0 in
  Array.iter
    (fun d ->
       run := !run + d;
       if !run > !peak then peak := !run)
    delta;
  !peak
;;

(* Whether a text keeps vectors in a structure: "typedef struct { __m256d re, im; } split_t".
 * [peak_alive] follows the names of vectors only. It does not see the values of such a type,
 * so its number would say nothing about the text. *)
let vectors_in_structures (text : string) : bool =
  let rec from i =
    let k = find_from text i "typedef struct" in
    k >= 0
    &&
    let stop = find_from text k "}" in
    stop > k
    && (List.exists
          (fun name -> List.mem name vector_types)
          (identifiers (String.sub text k (stop - k)))
        || from stop)
  in
  from 0
;;

let register_name (bits : int) : string =
  match bits with
  | 512 -> "zmm"
  | 256 -> "ymm"
  | _ -> "xmm"
;;

(* the figure lines for one text; [all_widths]: count the narrower intrinsics too *)
let figure_lines ~(isa : Isa.t) ~(what : string) ~(all_widths : bool) (text : string)
  : string list
  =
  let text = strip_comments text in
  let ids = identifiers_at text in
  let widest =
    List.fold_left
      (fun w (id, _) ->
         match split_intrinsic id with
         | Some (b, _) when b > w -> b
         | _ -> w)
      0
      ids
  in
  if widest = 0
  then []
  else (
    let c =
      { addsub = 0
      ; mul = 0
      ; fma = 0
      ; sign = 0
      ; shuffle = 0
      ; load = 0
      ; bcast = 0
      ; bcast16 = 0
      ; store = 0
      ; prefetch = 0
      ; other = 0
      }
    in
    List.iter
      (fun (id, j) ->
         match split_intrinsic id with
         | Some (b, r) when all_widths || b = widest ->
           (* a vector made of a number is a constant of the file, not an operation *)
           if starts_with ~prefix:"set" r && literal_argument text j then () else classify c r
         | _ -> ())
      ids;
    let per_reg = if Isa.is_f32 isa then widest / 32 else widest / 64 in
    let row k v = Printf.sprintf "  %-22s %s" k v in
    let plural n one many = if n = 1 then one else many in
    let broadcasts n what =
      if n = 0
      then ""
      else Printf.sprintf ", and %d %s of %s" n (plural n "broadcast" "broadcasts") what
    in
    let arith = c.addsub + c.mul + c.fma + c.sign in
    [ Printf.sprintf "Figures, %s" what
    ; row
        "register width"
        (Printf.sprintf
           "%d bits (%s): %d %s in a register, %d registers"
           widest
           (register_name widest)
           per_reg
           (if Isa.is_f32 isa then "floats" else "doubles")
           (* a build for AVX-512 has 32 registers at every width *)
           (if find_from isa.Isa.target_attr 0 "avx512" >= 0 then 32 else 16))
    ; row
        "arithmetic"
        (Printf.sprintf
           "%d: %d add/sub, %d mul, %d fused multiply-add, %d sign %s"
           arith
           c.addsub
           c.mul
           c.fma
           c.sign
           (plural c.sign "flip" "flips"))
    ; row "shuffles" (string_of_int c.shuffle)
    ; row
        "loads / stores"
        (Printf.sprintf
           "%d / %d%s%s"
           c.load
           c.store
           (broadcasts c.bcast "a scalar")
           (broadcasts c.bcast16 "16 bytes"))
    ]
    @ (if c.prefetch > 0 then [ row "prefetches" (string_of_int c.prefetch) ] else [])
    @ (if c.other > 0 then [ row "other operations" (string_of_int c.other) ] else [])
    @
    if vectors_in_structures text
    then []
    else
      [ row
          "values alive at once"
          (Printf.sprintf "%d at most, in the order written" (peak_alive text))
      ])
;;

(* [s] with every occurrence of [sub] replaced by [by] *)
let replace_all (s : string) (sub : string) (by : string) : string =
  if sub = ""
  then s
  else (
    let b = Buffer.create (String.length s) in
    let rec go i =
      let j = find_from s i sub in
      if j < 0
      then Buffer.add_substring b s i (String.length s - i)
      else (
        Buffer.add_substring b s i (j - i);
        Buffer.add_string b by;
        go (j + String.length sub))
    in
    go 0;
    Buffer.contents b)
;;

(* The key under which the stack figures of a kernel are recorded: the MD5 of
 * its code with the name of the function masked. A few kernels are renamed
 * after they are emitted; the mask makes the key the same before and after. *)
let census_key ~(symbol : string) (code : string) : string =
  Digest.to_hex (Digest.string (replace_all code symbol "@"))
;;

(* the code of a kernel file: everything from its first #include on *)
let code_of (file : string) : string =
  if starts_with ~prefix:"#include" file
  then file
  else (
    let k = find_from file 0 "\n#include" in
    if k < 0 then file else String.sub file (k + 1) (String.length file - k - 1))
;;

(* The body of the first loop of a text that works on vectors: the first "for"
 * loop, and, while that loop opens another loop before its first intrinsic,
 * the inner one. [None] when the text has no loop. *)
let rec first_loop_of (s : string) : string option =
  let n = String.length s in
  (* the position of the bracket that closes the one opened at or after [j] *)
  let closing (o : char) (c : char) (j : int) : int =
    let rec go k depth =
      if k >= n
      then -1
      else if s.[k] = o
      then go (k + 1) (depth + 1)
      else if s.[k] = c
      then if depth = 1 then k else go (k + 1) (depth - 1)
      else go (k + 1) depth
    in
    go j 0
  in
  let i = find_from s 0 "for (" in
  if i < 0
  then None
  else (
    let j = closing '(' ')' (i + 4) in
    let b = if j < 0 then -1 else find_from s j "{" in
    let e = if b < 0 then -1 else closing '{' '}' b in
    if e < 0
    then None
    else (
      let body = String.sub s (b + 1) (e - b - 1) in
      let inner = find_from body 0 "for ("
      and first_op = find_from body 0 "_mm" in
      if inner >= 0 && (first_op < 0 || inner < first_op)
      then (
        match first_loop_of body with
        | Some t -> Some t
        | None -> Some body)
      else Some body))
;;

(* Fills the figures into the header of a finished kernel file. A text without
 * the marker line is returned as it is. *)
let finalize (file : string) : string =
  let k = find_from file 0 marker in
  let isa = !cur_isa
  and main = !cur_main
  and first = !cur_first
  and symbol = !cur_symbol in
  cur_isa := None;
  cur_main := None;
  cur_first := None;
  cur_symbol := "";
  match isa with
  | Some isa when k >= 0 ->
    let code = code_of file in
    let main =
      match main, first with
      | Some m, _ -> Some m
      | None, Some what ->
        Option.map (fun text -> what, text) (first_loop_of (strip_comments code))
      | None, None -> None
    in
    let lines =
      match main with
      | Some (what, text) -> figure_lines ~isa ~what ~all_widths:true text
      | None ->
        figure_lines
          ~isa
          ~what:"the widest vector code of the file, each statement once"
          ~all_widths:false
          code
    in
    let stack =
      match Spill_census.find ~key:(census_key ~symbol code) with
      | Some (stores, reads) ->
        (* a kernel that parks values in an array of its own: that traffic is in the count *)
        let own_array = find_from code 0 "double S[" >= 0 || find_from code 0 "float S[" >= 0 in
        Printf.sprintf
          "  %-22s %d %s, %d %s (whole function, widest registers%s)"
          ("stack, " ^ Spill_census.compiler)
          stores
          (if stores = 1 then "store" else "stores")
          reads
          (if reads = 1 then "read" else "reads")
          (if own_array then ", S[] included" else "")
      | None -> Printf.sprintf "  %-22s not measured for this code" "stack, compiler"
    in
    let block =
      String.concat "" (List.map (fun l -> " * " ^ l ^ "\n") (lines @ [ stack ]))
    in
    String.sub file 0 k
    ^ block
    ^ String.sub file (k + String.length marker) (String.length file - k - String.length marker)
  | _ -> file
;;
