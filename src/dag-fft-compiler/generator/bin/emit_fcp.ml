(* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın *)
(* emit_fcp.ml - writes the kernels of FCP, the flat chain of floats with conjugate pairs of
 * twiddles, for lengths whose prime factors are 19 or smaller: the stages (Fcp_stage), the
 * whole transforms of the shortest lengths (Fcp_short), and the stages over the columns of a
 * plane (Fcp_columns). One file for each kernel, and a header with their prototypes for the
 * engine, src/core/il/rank1/il_flatcp.h.
 *
 * Usage:
 *   dune exec bin/emit_fcp.exe -- --isa avx2_f32 --dir <codelets/zil/avx2_f32/fcp>
 *   dune exec bin/emit_fcp.exe -- --isa avx2_f32 --header             the header, on stdout
 *   dune exec bin/emit_fcp.exe -- --isa avx2_f32 --kernel <symbol>    one file, on stdout
 *
 * --isa avx512_f32 writes the same kernels under the name of the other instruction set: a
 * float library for AVX-512 uses them in registers of 256 bits. The kernels over columns are
 * written for registers of 512 bits there.
 *)

let usage () =
  prerr_endline "emit_fcp --isa (avx2_f32 | avx512_f32) (--dir DIR | --header | --kernel SYMBOL)";
  exit 2
;;

let write (path : string) (text : string) : unit =
  let c = open_out_bin path in
  output_string c text;
  close_out c
;;

(* a library for AVX-512 has 32 registers for the same kernels: the heads say so, and the functions
 * ask for the instructions that reach them (Fcp_stage.target_line) *)
let isa = function
  | "avx2_f32" -> Isa.avx2_f32
  | "avx512_f32" as name ->
    { Isa.avx2_f32 with name; target_attr = Isa.cx_target_attr Isa.avx512_f32 }
  | _ -> usage ()
;;

let text = Zcp_file.text ~emitter:"emit_fcp.exe"

(* all kernels of a library, each with the target that it is written for *)
let kernels (name : string) : (Isa.t * Zcp_file.t) list =
  let written_for isa make =
    Zcp_ir.target := isa;
    List.map (fun k -> isa, k) (make ())
  in
  let full = Isa.of_name name in
  let full = { full with target_attr = Isa.cx_target_attr full } in
  let columns = written_for full Fcp_columns.kernels in
  written_for (isa name) (fun () -> Fcp_stage.kernels () @ Fcp_short.kernels ()) @ columns
;;

let () =
  set_binary_mode_out stdout true;
  let name, task =
    match List.tl (Array.to_list Sys.argv) with
    | "--isa" :: name :: task -> name, task
    | _ -> usage ()
  in
  let isa = isa name in
  let kernels = kernels name in
  match task with
  | [ "--dir"; dir ] ->
    List.iter
      (fun (isa, k) ->
         write (Filename.concat dir (Zcp_file.file_name k)) (text ~isa k))
      kernels;
    (* the number 1, which only the orders of Fcp_orders make use of *)
    let symbol = Fcp_stage.one_symbol () in
    write (Filename.concat dir (symbol ^ ".c")) (Zcp_file.one_file ~family:"FCP" ~symbol ())
  | [ "--header" ] ->
    print_string
      (Zcp_file.header_of
         ~family:"FCP"
         ~engine:"src/core/il/rank1/il_flatcp.h"
         ~types:(Fcp_short.list_of_lengths () ^ Fcp_columns.lists_of_radices ())
         ~isa
         (List.map snd kernels))
  | [ "--kernel"; symbol ] ->
    (match
       List.find_opt (fun (_, k) -> List.mem symbol (Zcp_file.functions k)) kernels
     with
     | Some (isa, k) -> print_string (text ~isa k)
     | None ->
       prerr_endline ("emit_fcp: no kernel " ^ symbol);
       exit 1)
  | _ -> usage ()
;;
