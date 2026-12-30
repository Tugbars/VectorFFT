(* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın *)
(* fcp_columns.ml - the butterflies of FCP over the columns of a plane, for the float
 * transforms of rank 2 and above and for the lane-major batches.
 *
 * The legs of a butterfly are rows here, and the values of a vector are neighbours in their row.
 * So no value moves from one place of a vector to another, and in a library for AVX-512 these
 * kernels work in registers of 512 bits, where those of Fcp_stage stay at 256.
 *
 * TWO KINDS. The stage of a chain that runs first has no twiddles, and takes every radix of the
 * first stage of FCP. A call transforms one group of rows. The later stages take their digits
 * signed, as FCP does, so the legs k and R - k have conjugate twiddles, and the operations are
 * those of Fcp_stage. All columns of a row have the same twiddles, so a record serves a whole group
 * of rows and has each constant once, in 8 bytes, and the load spreads it over the vector. A record of
 * whole vectors would be no faster, and on short rows the table would be as large as the plane. A
 * call transforms the groups of several digits, each with a record of its own.
 *
 * THE ARGUMENTS are those of the library's other column kernels (vfft_il2p_fn in
 * src/core/il/rank1/il2p.h), so a walk over a plane calls them all in the same way. The second one,
 * which those kernels do not use, is the address of the first leg of a kernel without twiddles. The
 * legs of its group stand at equal distances, but where the later stages have signed digits, that
 * leg can stand behind the others. *)

open Zcp_ir
open Fcp_stage

let args ~twiddles =
  Printf.sprintf
    "const float *from, const float *%s, float *to, float *no_to, const float *table, const \
     float *no_table, size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count"
    (if twiddles then "no_from" else "from0")
;;

(* the complex values of a vector *)
let values () = vector () / point ()

(* constant i of a record *)
let constant i = { base = "tw"; leg = 0; offset = point () * i }

(* One turn of the loop over the columns. [tail]: the last columns of a row, less than a vector
   of them, as many as the C variable tail says. *)
let ops ~twiddles ~tail radix direction ~source : t =
  let d = create () in
  let leg =
    once_each (fun j ->
      let leg = leg_of radix j in
      let at = { base = (if leg = 0 && not twiddles then "z0" else "z"); leg; offset = 0 } in
      if tail then push d (Load_first (at, "tail")) [] else load d at)
  in
  let put k y =
    let at = { base = "out"; leg = k; offset = 0 } in
    if tail then store_first d at "tail" y else store d at y
  in
  let factor =
    once_each (fun i ->
      match source with
      | Table -> push d (Load_both (constant i)) []
      | Held -> Const (held_name i))
  in
  if twiddles
  then twiddled radix d direction ~leg ~factor ~put
  else plain d direction radix ~leg ~put;
  d
;;

(* The orders of Fcp_orders were found for three ports of 256 bits. With 512 there are two. *)
let order ~twiddles ~tail radix =
  if tail || (not twiddles) || zmm () then "" else last_order radix
;;

(* the constants of a digit in registers *)
let held radix : string list =
  List.init (record_vectors radix) (fun i ->
    Printf.sprintf
      "const %s %s = every_lane(tw + %d);"
      !target.vec_type
      (held_name i)
      (constant i).offset)
;;

let stage ~twiddles ~radix ~direction () : func =
  let source = if twiddles && held_in radix then Held else Table in
  let make tail =
    turn
      ~order:(order ~twiddles ~tail radix)
      (ops ~twiddles ~tail radix direction ~source)
  in
  let full = make false in
  let part = make true in
  let deeper = List.map (( ^ ) "    ") in
  let step by = advance full ((if twiddles then [] else [ "z0" ]) @ [ "z"; "out" ]) by in
  let columns =
    [ Printf.sprintf "for (size_t i = count / %d; i; i--) {" (values ()) ]
    @ deeper (full.lines @ [ step (string_of_int (vector ())) ])
    @ [ "}"; "if (tail) {" ]
    @ deeper part.lines
    @ [ "}" ]
  in
  let groups () =
    [ "for (; OGs; OGs--) {" ]
    @ deeper
        ((if source = Held then held radix else [])
         @ columns
         @ [ Printf.sprintf "%s tw += %d;" (step "next") (point () * record_vectors radix) ])
    @ [ "}" ]
  in
  let lines = full.lines @ part.lines in
  let body =
    [ "const char *z = (const char *)from;"
    ; "char *out = (char *)to;"
    ; Printf.sprintf "const size_t L = %d * Ls, S = %d * OLs;" (point ()) (point ())
    ; Printf.sprintf "const int tail = (int)(count %% %d);" (values ())
    ; "(void)no_to; (void)no_table;"
    ]
    @ (if twiddles
       then
         [ "(void)no_from;"
         ; "const char *tw = (const char *)table;"
         ; Printf.sprintf
             "const size_t next = %d * Gs - %d * (count / %d);"
             (point ())
             (vector ())
             (values ())
         ]
       else
         [ "(void)table; (void)Gs; (void)OGs;"
         ; "const char *z0 = from0 ? (const char *)from0 : z;"
         ])
    @ three_times lines "L"
    @ three_times lines "S"
    @ declare_pointers full ~writes:false "z"
    @ declare_pointers full ~writes:true "out"
    @ if twiddles then groups () else columns
  in
  { args = args ~twiddles; body = indent 4 body; turns = [ full; part ] }
;;

(* --- kernel files ----------------------------------------------------------------------------- *)

let distances_text =
  "Ls and OLs are the distances of the legs in the input and in the output, in complex values. \
   The two may be one array where the distances are the same."
;;

let first radix direction =
  kernel_file
    ~symbol:(name radix "column_first" direction)
    ~title:
      (Printf.sprintf
         "the first stage of FCP over the columns of a plane, of radix %d"
         radix)
    ~computes:
      ([ Printf.sprintf
           "The %s DFTs of %d rows, without twiddles: count columns, which are neighbours in \
            the rows. "
           (if direction = Forward then "forward" else "backward")
           radix
         ^ distances_text
       ; "from0 is the address of the first row where that row does not stand at from, before the \
          others; else it is NULL."
       ]
       @ steps_text radix)
    ~what:(Printf.sprintf "%d columns" (values ()))
    (stage ~twiddles:false ~radix ~direction ())
;;

let later radix direction =
  kernel_file
    ~symbol:(name radix "column_later" direction)
    ~title:
      (Printf.sprintf "a later stage of FCP over the columns of a plane, of radix %d" radix)
    ~computes:
      ([ Printf.sprintf
           "The butterflies of OGs digits, Gs complex values apart: %d rows each, of count \
            columns, which are neighbours in the rows. "
           radix
         ^ distances_text
       ; Printf.sprintf
           "table holds a record of %d constants for every digit, 8 bytes each, %s: \
            vfft_fcp_column_table in src/core/il/rank1/il_flatcp.h writes it. All columns of a row \
            have the same twiddles."
           (record_vectors radix)
           (constants_text radix)
       ; pairs_text radix
       ]
       @ direction_text direction)
    ~what:(Printf.sprintf "%d columns" (values ()))
    (stage ~twiddles:true ~radix ~direction ())
;;

let kernels () : Zcp_file.t list =
  let each radices f = List.concat_map (fun radix -> both_ways (f radix)) radices in
  each first_radices first @ each later_radices later
;;

(* the radices of both kinds, for the lookups of the library *)
let lists_of_radices () : string =
  let list name what radices =
    Printf.sprintf
      "/* the radices of %s over the columns of a plane */\n#define %s(X) \\\n    %s\n"
      what
      name
      (String.concat " " (List.map (Printf.sprintf "X(%d)") radices))
  in
  list "VFFT_FCP_COLUMN_FIRST_RADICES" "the first stage" first_radices
  ^ list "VFFT_FCP_COLUMN_LATER_RADICES" "a later stage" later_radices
  ^ "\n"
;;
