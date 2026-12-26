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
 *)

let usage () =
  prerr_endline "emit_zcp --isa avx2 (--dir DIR | --header | --kernel SYMBOL)";
  exit 2
;;

let write (path : string) (text : string) : unit =
  let c = open_out_bin path in
  output_string c text;
  close_out c
;;

let () =
  set_binary_mode_out stdout true;
  let kernels = Zcp_stage.kernels () @ Zcp_short.kernels () @ Zcp_long.kernels () in
  let isa name = if name = "avx2" then Isa.of_name name else usage () in
  match List.tl (Array.to_list Sys.argv) with
  | [ "--isa"; name; "--dir"; dir ] ->
    let isa = isa name in
    List.iter
      (fun k -> write (Filename.concat dir (Zcp_file.file_name k)) (Zcp_file.text ~isa k))
      kernels;
    let symbol = Zcp_stage.one_symbol in
    write (Filename.concat dir (symbol ^ ".c")) (Zcp_file.one_file ~symbol)
  | [ "--isa"; name; "--header" ] ->
    ignore (isa name : Isa.t);
    print_string (Zcp_file.header kernels)
  | [ "--isa"; name; "--kernel"; symbol ] ->
    let isa = isa name in
    (match List.find_opt (fun k -> List.mem symbol (Zcp_file.functions k)) kernels with
     | Some k -> print_string (Zcp_file.text ~isa k)
     | None ->
       prerr_endline ("emit_zcp: no kernel " ^ symbol);
       exit 1)
  | _ -> usage ()
;;
