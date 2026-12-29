(* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın *)
(* emit_fcp.ml - writes the kernels of FCP, the flat chain of floats with conjugate pairs of
 * twiddles, for lengths whose prime factors are 19 or smaller: the stages (Fcp_stage) and the
 * whole transforms of the shortest lengths (Fcp_short). One file for each kernel, and a header
 * with their prototypes for the engine, src/core/il/rank1/il_flatcp.h.
 *
 * Usage:
 *   dune exec bin/emit_fcp.exe -- --isa avx2_f32 --dir <codelets/zil/avx2_f32/fcp>
 *   dune exec bin/emit_fcp.exe -- --isa avx2_f32 --header             the header, on stdout
 *   dune exec bin/emit_fcp.exe -- --isa avx2_f32 --kernel <symbol>    one file, on stdout
 *
 * --isa avx512_f32 writes the same kernels under the name of the other instruction set: a
 * float library for AVX-512 uses them in registers of 256 bits.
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

let () =
  set_binary_mode_out stdout true;
  let arguments = List.tl (Array.to_list Sys.argv) in
  (match arguments with
   | "--isa" :: name :: _ -> Zcp_ir.target := isa name
   | _ -> usage ());
  let kernels = Fcp_stage.kernels () @ Fcp_short.kernels () in
  match arguments with
  | [ "--isa"; name; "--dir"; dir ] ->
    let isa = isa name in
    List.iter
      (fun k -> write (Filename.concat dir (Zcp_file.file_name k)) (text ~isa k))
      kernels;
    (* the number 1, which only the orders of Fcp_orders make use of *)
    let symbol = Fcp_stage.one_symbol () in
    write (Filename.concat dir (symbol ^ ".c")) (Zcp_file.one_file ~family:"FCP" ~symbol ())
  | [ "--isa"; name; "--header" ] ->
    print_string
      (Zcp_file.header_of
         ~family:"FCP"
         ~engine:"src/core/il/rank1/il_flatcp.h"
         ~types:(Fcp_short.list_of_lengths ())
         ~isa:(isa name)
         kernels)
  | [ "--isa"; name; "--kernel"; symbol ] ->
    let isa = isa name in
    (match List.find_opt (fun k -> List.mem symbol (Zcp_file.functions k)) kernels with
     | Some k -> print_string (text ~isa k)
     | None ->
       prerr_endline ("emit_fcp: no kernel " ^ symbol);
       exit 1)
  | _ -> usage ()
;;
