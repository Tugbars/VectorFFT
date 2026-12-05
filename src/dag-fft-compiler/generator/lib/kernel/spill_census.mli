(* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın *)
(** The stack traffic of the compiler for every kernel: how many vector values a
    kernel function stores to its stack frame and reads back, in the code that
    the reference compiler makes of it. The generator cannot know these figures;
    they are measured from the compiled kernels and recorded here, so that the
    header of a kernel can state them. See spill_census.ml for how the table is
    made. *)

(** The compiler and the options of the measurement, as the header prints them. *)
val compiler : string

(** The stores and the reads of the kernel with this key
    (Kernel_header.census_key), or [None] when the table has no row for it: the
    key is taken from the code, so a row never describes code that has since
    changed. *)
val find : key:string -> (int * int) option
