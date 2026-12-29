(* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın *)
(* emit_zcp.ml - writes the kernels of ZCP, ZTURN-T for powers of two with conjugate
 * pairs of twiddles: the stages (Zcp_stage), whole short transforms (Zcp_short), and the
 * two passes of the longest transforms (Zcp_long). One file for each kernel, and a header
 * with their prototypes for the engines, src/core/il/rank1/zcp.h and zcp_long.h.
 *
 * Usage:
 *   dune exec bin/emit_zcp.exe -- --isa avx2 --dir <codelets/zil/avx2/zcp>
 *   dune exec bin/emit_zcp.exe -- --isa avx2 --header             the header, on stdout
 *   dune exec bin/emit_zcp.exe -- --isa avx2 --kernel <symbol>    one file, on stdout
 *
 * --isa avx2_f32 writes the kernels for floats, and --isa avx512 those for doubles in
 * registers of 512 bits, which are the stages alone.
 *)

let usage () =
  prerr_endline
    "emit_zcp --isa (avx2 | avx2_f32 | avx512) (--dir DIR | --header | --kernel SYMBOL)";
  exit 2
;;

let write (path : string) (text : string) : unit =
  let c = open_out_bin path in
  output_string c text;
  close_out c
;;

let () =
  set_binary_mode_out stdout true;
  let isa name =
    if List.mem name [ "avx2"; "avx2_f32"; "avx512" ] then Isa.of_name name else usage ()
  in
  let arguments = List.tl (Array.to_list Sys.argv) in
  (match arguments with
   | "--isa" :: name :: _ -> Zcp_ir.target := isa name
   | _ -> usage ());
  let kernels =
    Zcp_stage.kernels ()
    @ (if Zcp_ir.single () || Zcp_ir.zmm () then [] else Zcp_short.kernels ())
    @ if Zcp_ir.zmm () then [] else Zcp_long.kernels ()
  in
  match arguments with
  | [ "--isa"; name; "--dir"; dir ] ->
    let isa = isa name in
    List.iter
      (fun k -> write (Filename.concat dir (Zcp_file.file_name k)) (Zcp_file.text ~isa k))
      kernels;
    (* the number 1, which only the orders of Zcp_orders make use of *)
    if not (Zcp_ir.zmm ())
    then (
      let symbol = Zcp_stage.one_symbol () in
      write (Filename.concat dir (symbol ^ ".c")) (Zcp_file.one_file ~symbol ()))
  | [ "--isa"; name; "--header" ] ->
    print_string (Zcp_file.header ~isa:(isa name) kernels)
  | [ "--isa"; name; "--kernel"; symbol ] ->
    let isa = isa name in
    (match List.find_opt (fun k -> List.mem symbol (Zcp_file.functions k)) kernels with
     | Some k -> print_string (Zcp_file.text ~isa k)
     | None ->
       prerr_endline ("emit_zcp: no kernel " ^ symbol);
       exit 1)
  | _ -> usage ()
;;
