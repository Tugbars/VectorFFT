(* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın *)
(* spill_census.ml - the stack traffic of the compiler for every kernel.
 *
 * A kernel that needs more vector values at once than the CPU has registers
 * makes the compiler keep some of them in the stack frame. How many is a
 * property of the compiled code, so it is measured, not computed: the table
 * below is written by src/tools/build/kernel_spill_census.py, which compiles
 * every kernel file with the reference compiler and counts, in the assembly of
 * the kernel function, the moves of its widest registers to and from the stack.
 *
 * A row is (function, key, stores, reads). The key is the MD5 of the file from
 * its first #include on, with the name of the function masked
 * (Kernel_header.census_key): when the generator changes the code of a kernel,
 * the row no longer matches and the header says "not measured" until the table
 * is made again. The order is: regenerate the kernels, run the census, build
 * the generator, regenerate the kernels. The second regeneration changes
 * headers only. *)

let compiler = Spill_census_rows.compiler

let table : (string, int * int) Hashtbl.t Lazy.t =
  lazy
    (let h = Hashtbl.create 4096 in
     List.iter
       (fun ((_ : string), key, stores, reads) -> Hashtbl.replace h key (stores, reads))
       Spill_census_rows.rows;
     h)
;;

let find ~(key : string) : (int * int) option = Hashtbl.find_opt (Lazy.force table) key
