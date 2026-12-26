(* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın *)
(** The comment that opens every generated kernel file: what the kernel computes,
    its figures, and the command that made it. See kernel_header.ml. *)

(** The header of a kernel file, with a marker line where the figures go.

    [symbol] is the name of the function; [title] finishes the first line
    ("radix16_z_n1t_fwd_avx2 - <title>"). The last argument is the text of "What it
    computes", one string for each paragraph. A paragraph is filled to the line
    width; a line of it that starts with two spaces is kept as it is. [made_by]
    adds lines after the command line: decisions that the generator took and that
    the command line does not show. *)
val make
  :  ?license:bool
  -> isa:Isa.t
  -> symbol:string
  -> title:string
  -> ?made_by:string list
  -> string list
  -> string

(** "a" or "an" before a number that is read aloud: an 8-point, an 11-point. *)
val an : int -> string

(** The text of the main loop of the kernel that is being emitted, and what one
    pass over it is. The figures are then those of this text; without it they
    are those of the widest vector code of the whole file. *)
val main_body : what:string -> string -> unit

(** The same for a family whose main loop is the first loop of the file: the
    text is taken from the finished file, and [what] says what one pass over it
    is. *)
val first_loop : what:string -> unit

(** Fills the figures into the header of a finished kernel file. A text without
    the marker line is returned as it is. *)
val finalize : string -> string

(** The code of a kernel file: everything from its first #include on. *)
val code_of : string -> string

(** The key under which the stack figures of a kernel are recorded: the MD5 of
    its code with the name of the function masked, so that a kernel that is
    renamed after it is emitted keeps its key. *)
val census_key : symbol:string -> string -> string

(** The first position of a text in another at or after a position; -1 when there is
    none. The generator links no regular-expression library. *)
val find_from : string -> int -> string -> int

(** [replace_all s sub by]: [s] with every occurrence of [sub] replaced by [by]. *)
val replace_all : string -> string -> string -> string
