(* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın *)
(* real_il.ml — the interleaved REAL pair's kinds (2026-09-29; docs/roadmap/
   il_real_engine_research.md, method 1). Pipeline-hosted like c2c_il: the cx
   IR, the shared scheduler, the ISA-parametric renderer; only the loads, the
   untangle / the real DFT and the store edges are these kinds' own.

   THE PAIR. A real length N = R1 * R2 (both even, R2 >= 4). Two forms:

   FORM A (the packed leaf): x read as z[N/2] = x[2m] + i x[2m+1] is R1/2
   packed columns of R2 complex legs; the stock n1t(R2) leaf (count = R1/2,
   Ls = R1/2, OLs = R2) leaves packed column c's spectrum Z_c[p] at
   z[c*R2 + p], the two-for-one spectrum of the real columns 2c and 2c+1:
     Y_{2c}[p] = (Z_c[p] + conj Z_c[R2-p]) / 2,  Y_{2c+1}[p] = (Z_c[p] - conj
     Z_c[R2-p]) / (2i).
   t2h untangles in the top stage: for the column pair (p, p+1), p odd in
   1..R2/2-1, every packed leg is loaded directly and MIRRORED (columns
   R2-p-1, R2-p reversed and conjugated: one permute4x64 + one xor), the two
   real legs are formed (add, sub, the -i turn), pre-twiddled from the record
   set (the records carry the 1/2; leg 0 takes it as a real scale), the
   radix-R1 butterfly runs, and output leg q stores at X[q R2 + p] (q < R1/2,
   direct) or its mirror X[(R1-q) R2 - p] (reversed and conjugated).

   FORM B (the real leaf): r2z reads R1 real columns, four per vector, at
   the leg stride Ls = R1, computes the real R2-point DFT with real
   arithmetic (cx_real.ml) and stores column c's half spectrum packed —
   slot p = X_c[p] for p = 1..R2/2-1, slot 0 = (X_c[0], X_c[R2/2]), both
   real — at zout[2*(c*OLs + p)] with OLs = R2: half of every R2-wide row,
   the layout that makes the top stage in place. The store edge interleaves
   (re, im) per column: unpacklo/hi over the four columns, then the
   permute2f128 pairing of two slots (one shuffle per complex output); a
   two-column remainder runs at VEX-128. t2m is t2h without the untangle:
   the R1 legs are the half-stored real sub-spectra (direct loads at Ls =
   R2), twiddled unhalved, the same butterfly and mirror stores.

   Both forms: when R2/2 is even the last regular column runs at VEX-128,
   and the self-mirrored columns 0 and R2/2 run as ONE 2-lane pass with
   their own record set (lane 0 the plain leg, lane 1 the w_N^{j R2/2}
   twiddles) and per-lane 128-bit stores: lane 0 = X[q R2] for q <= R1/2
   (q = R1/2 IS the Nyquist bin), lane 1 = X[q R2 + R2/2] for q < R1/2.
   Form A gathers the pass's legs from the packed columns' bins 0 and
   R2/2 (self-mirrored: conj only); form B from the packed slot (a, b) as
   [a 0 | b 0]. X[0] and X[N/2] come out with exactly zero imaginary parts.

   IN PLACE (both tops): a column pair reads exactly the slots it writes
   (form A: its direct and mirror columns of every packed leg; form B: its
   columns of every row, the mirrors landing in the rows' unused halves), so
   the top runs on the leaf's plane itself; zin == zout is the shipped call.

   THE BACKWARDS (c2r) are the transposes. t2h bwd: the column pair's legs
   are the CCE bins X[q R2 + p] (q < R1/2 direct; q >= R1/2 from the mirror
   bin), the inverse butterfly, the conjugated records POST-butterfly, the
   re-tangle Z_c[p] = E + iO, Z_c[R2-p] = conj(E - iO), stored corner-turned
   (column p, packed leg c) -> zout[2*(p*OLs + c)], OLs = R1/2, for the stock
   n1 bwd(R2). t2m bwd: the same loads and butterfly, the R1 real legs
   stored corner-turned (column p, leg j) -> zout[2*(p*OLs + j)], OLs = R1,
   the special pass writing each leg's (Y[0], Y[R2/2]) packed slot; r2z bwd
   reads that plane four columns at a time (two loads, two permute2f128,
   two unpacks per slot), runs the unnormalized inverse real DFT and stores
   R2 real rows at zout[j*OLs + k], OLs = R1: the real output in natural
   order, N times x.

   ABI — the frozen 11-arg z signature; tw_re = the record sets, one per
   column pair (2s+1, 2s+2) in order, then the special set at index
   count/2; a set is (R1-1) records of [c c c' c'][-s +s -s' +s'], 2*VW
   doubles each. Ls / OLs = the leg pitch in / out, count = R2/2 (the tops)
   or R1 (the real leaf). Gs, OGs, tw_im unused.

   AT 512 BITS the pair's three kinds run the same DAGs four columns per vector
   in the tops and eight real columns in the leaf (the rows kind r2zr: eight
   rows per vector, its own section below). The tops: a record set serves the column QUAD (4s+1 .. 4s+4), its
   records 16 doubles, [c c] per column then [-s +s] per column; the columns a
   quad does not fill run as a pair at 256 bits and a last column at VEX-128,
   each at its lanes of the quad's record; the special pass stays 2 lanes, at
   256 bits, its set at index (count+2)/4. The mirror is one 128-bit-lane
   reversal (vshuff64x2) and one xor. The leaf: the store edge turns four slots
   at a time into one 512-bit store per column (a slot past the last quad
   leaves as 128-bit quarters); count's remainder runs four columns at 256
   bits, then two at VEX-128. *)

open Cx_ir
open Cx_render

type dir =
  | Fwd
  | Bwd

type kind =
  | T2h (* form A top: the untangling Hermitian mid over the packed leaf *)
  | T2m (* form B top: the Hermitian mid over the real leaf's half spectra *)
  | R2z (* form B leaf: real columns -> packed half spectra (bwd: the inverse) *)
  | R1c (* the real FLAT leaf: real legs over contiguous columns -> the digit runs *)
  | R2zr (* the real ROWS: the real leaf over row-major rows -> each row's CCE bins *)

let kind_name = function
  | T2h -> "t2h"
  | T2m -> "t2m"
  | R2z -> "r2z"
  | R1c -> "r1c"
  | R2zr -> "r2zr"
;;

let kind_of_string = function
  | "t2h" -> T2h
  | "t2m" -> T2m
  | "r2z" -> R2z
  | "r1c" -> R1c
  | "r2zr" -> R2zr
  | s -> failwith ("real_il: unknown kind " ^ s ^ " (t2h | t2m | r2z | r1c | r2zr)")
;;

(* ═══════════════════════════════════════════════════════════════
   THE TOPS: t2h (untangle) and t2m (real legs)
   ═══════════════════════════════════════════════════════════════ *)
let emit_top ~(untangle : bool) ~(dir : dir) ~(radix : int) ~(isa : Isa.t) ~(uarch : Uarch.t)
  : string
  =
  let vw = isa.Isa.vec_width in
  if radix < 4 || radix mod 2 <> 0
  then failwith "real_il: the top stage needs an even radix >= 4";
  let kname = if untangle then "t2h" else "t2m" in
  let h = radix / 2 in
  let rec_d = (radix - 1) * 2 * vw in
  let ctx =
    make_ctx
      ~tw_group:false
      ~tw_log3:false
      ~tw_pre:false
      ~tw_gen2:false
      ~colstride:false
      ~st_turn:false
      ~st_turn_gs:false
      ~tangent:false
      ~rotfma:(rotfma_default ~isa_name:isa.Isa.name ~radix ~factored:false)
  in
  let tbl : consts = Hashtbl.create 16 in
  let sign = if dir = Fwd then `Fwd else `Bwd in
  let dname = if dir = Fwd then "fwd" else "bwd" in
  let emit_group
        ~(body : Buffer.t)
        ~(nisa : Isa.t)
        ~(msuf : string)
        ~(tw_vw : int)
        ~(special : bool)
        ~(label : string)
    : unit
    =
    reset ();
    let per = nisa.Isa.vec_width / 2 in
    let loads = ref [] in
    let ld (a : caddr) : t =
      let e = cload a in
      loads := (a, e) :: !loads;
      e
    in
    let name (e : t) = Printf.sprintf "z%d" e.tag in
    let line (s : string) = Buffer.add_string body (Printf.sprintf "        %s\n" s) in
    let assigns, stores =
      match dir with
      | Fwd ->
        let legs =
          if untangle
          then (
            let eo =
              Array.init h (fun c ->
                let a = ld (if special then AZinSpec c else AZinLeg c) in
                let b = ld (if special then AZinSpecC c else AZinMir (c + 1)) in
                cadd a b, crot (csub a b))
            in
            Array.init radix (fun j ->
              let e, o = eo.(j / 2) in
              if j mod 2 = 0 then if j = 0 then ctw 0.5 0.0 e else ctwl j e else ctwl j o))
          else
            Array.init radix (fun j ->
              let x = ld (if special then AZinSpecP j else AZinLeg j) in
              if j = 0 then x else ctwl j x)
        in
        let outs = Cx_math.dft_small ~sign ~ctx radix legs in
        let assigns = Array.to_list (Array.mapi (fun i e -> Expr.Output (i, true), e) outs) in
        let stores () =
          if special
          then
            Array.iteri
              (fun q (e : t) ->
                 if q <= h
                 then
                   line
                     (render_store Isa.sse2 (AZoutSpec (q, 0)) (Isa.cx_part_pd nisa (name e) 0)
                      ^ ";");
                 if q < h
                 then
                   line
                     (render_store Isa.sse2 (AZoutSpec (q, 1)) (Isa.cx_part_pd nisa (name e) 1)
                      ^ ";"))
              outs
          else
            Array.iteri
              (fun q (e : t) ->
                 let a = if q < h then AZoutLeg q else AZoutMir (radix - q) in
                 line (render_store nisa a (name e) ^ ";"))
              outs
        in
        assigns, stores
      | Bwd ->
        let xs =
          Array.init radix (fun q ->
            if special
            then ld (AZinSpecB (radix, q))
            else if q < h
            then ld (AZinLeg q)
            else ld (AZinMir (radix - q)))
        in
        let outs = Cx_math.dft_small ~sign ~ctx radix xs in
        let ys = Array.mapi (fun j e -> if j > 0 then ctwl j e else e) outs in
        if special
        then (
          let assigns = Array.to_list (Array.mapi (fun i e -> Expr.Output (i, true), e) ys) in
          let stores () =
            if untangle
            then
              for c = 0 to h - 1 do
                (* Z_c[0] = (E, O) of lane 0, Z_c[R2/2] = (E, O) of lane 1 *)
                line
                  (Printf.sprintf
                     "{ const __m256d _u = _mm256_unpacklo_pd(%s, %s);"
                     (name ys.(2 * c))
                     (name ys.((2 * c) + 1)));
                line
                  ("  "
                   ^ render_store Isa.sse2 (AZoutSpecT (c, 0)) (Isa.cx_part_pd nisa "_u" 0)
                   ^ ";");
                line
                  ("  "
                   ^ render_store Isa.sse2 (AZoutSpecT (c, 1)) (Isa.cx_part_pd nisa "_u" 1)
                   ^ "; }")
              done
            else
              for j = 0 to radix - 1 do
                (* leg j's packed slot (Y[0], Y[R2/2]) = the real parts of its two lanes *)
                line
                  (render_store
                     Isa.sse2
                     (AZoutSpecT (j, 0))
                     (Printf.sprintf
                        "_mm256_castpd256_pd128(_mm256_permute4x64_pd(%s, 0x08))"
                        (name ys.(j)))
                   ^ ";")
              done
          in
          assigns, stores)
        else (
          (* the corner-turned store of the output legs: form A re-tangles
             each packed leg (V = E + iO, and W = E - iO whose conjugate is
             the mirror pair); form B stores the real legs as they are *)
          let legs_v, legs_w =
            if untangle
            then
              ( Array.init h (fun c -> crotadd ys.(2 * c) ys.((2 * c) + 1))
              , Some (Array.init h (fun c -> cadd ys.(2 * c) (crot ys.((2 * c) + 1))) ) )
            else ys, None
          in
          let nl = Array.length legs_v in
          let groups =
            (* whole groups of `per` legs turn as a block; a leg past the last whole group leaves
               alone, one 128-bit quarter per column (at 2 per vector that is the one odd leg) *)
            let rec go l0 acc =
              if l0 >= nl
              then List.rev acc
              else if nl - l0 >= per
              then go (l0 + per) ((l0, per) :: acc)
              else go (l0 + 1) ((l0, 1) :: acc)
            in
            go 0 []
          in
          let turned (legs : t array) (l0 : int) (r : int) =
            if r = per
            then (
              let cols, inter = Cx_math.turn_transpose ~per (Array.sub legs l0 r) in
              `Full (cols, inter))
            else `Quarter legs.(l0)
          in
          let tv = List.map (fun (l0, r) -> l0, r, turned legs_v l0 r) groups in
          let tw =
            match legs_w with
            | Some w -> List.map (fun (l0, r) -> l0, r, turned w l0 r) groups
            | None -> []
          in
          let roots =
            List.concat_map
              (fun (_, _, g) ->
                 match g with
                 | `Full (cols, _) -> Array.to_list cols
                 | `Quarter x -> [ x ])
              (tv @ tw)
          in
          let assigns = List.mapi (fun i e -> Expr.Output (i, true), e) roots in
          let stores () =
            let emit_g (mir : bool) (l0, _, g) =
              let addr c = if mir then AZoutTurnMir (l0, c) else AZoutTurn (l0, c) in
              match g with
              | `Full (cols, _) ->
                Array.iteri (fun c (col : t) -> line (render_store nisa (addr c) (name col) ^ ";")) cols
              | `Quarter x ->
                for c = 0 to per - 1 do
                  line (render_store Isa.sse2 (addr c) (Isa.cx_part_pd nisa (name x) c) ^ ";")
                done
            in
            List.iter (emit_g false) tv;
            List.iter (emit_g true) tw
          in
          assigns, stores)
    in
    let assigns =
      Cx_pipeline.prepare_codelet
        ~who:(Printf.sprintf "r%d_%s_%s%s" radix kname dname (if special then "_spec" else ""))
        ~uarch
        assigns
    in
    let sch = C2c_il.cx_schedule uarch assigns in
    let rot_dead = rotfma_dead ~ctx ~roots:(List.map snd assigns) (List.map snd sch) in
    Buffer.add_string body (Printf.sprintf "        { /* %s */\n" label);
    List.iter
      (fun ((a : caddr), (e : t)) -> line (Isa.const_decl nisa (name e) (render_load nisa a)))
      (List.rev !loads);
    let seen : (int, unit) Hashtbl.t = Hashtbl.create 256 in
    List.iter
      (fun ((_ : Expr.elem_ref option), (e : t)) ->
         match e.node with
         | CIn _ | CLoad _ -> ()
         | _ ->
           if not (Hashtbl.mem seen e.tag || Hashtbl.mem rot_dead e.tag)
           then (
             Hashtbl.replace seen e.tag ();
             line (Isa.const_decl nisa (name e) (render ~ctx ~tw_vw ~msuf nisa tbl e))))
      sch;
    stores ();
    Buffer.add_string body "        }\n"
  in
  (* THE ARMS. 256 bits: the column pair, the last regular column at VEX-128, the 2-lane
     special pass. 512 bits: the column quad (k .. k+3) at 512, then a column pair at 256 bits
     and a last column at VEX-128 (both read their lanes of the quad's 16-double record), and
     the special pass, 2 lanes, at 256 bits. The 256-bit arms of a 512-bit kernel name the
     ymm twins of the masks (_M_IM_y; Cx_render.mir_main_vw). *)
  let wide8 = vw = 8 in
  Cx_render.mir_main_vw := vw;
  let body_w = Buffer.create 8192 in
  let body_y = Buffer.create 4096 in
  let body_n = Buffer.create 4096 in
  let body_s = Buffer.create 4096 in
  emit_group
    ~body:body_w
    ~nisa:isa
    ~msuf:""
    ~tw_vw:0
    ~special:false
    ~label:(if wide8 then "the column quad (k .. k+3)" else "the column pair (k, k+1)");
  if wide8
  then
    emit_group
      ~body:body_y
      ~nisa:Isa.avx2
      ~msuf:"_y"
      ~tw_vw:vw
      ~special:false
      ~label:"a regular column pair at 256 bits";
  emit_group
    ~body:body_n
    ~nisa:Isa.sse2
    ~msuf:"_n"
    ~tw_vw:vw
    ~special:false
    ~label:"the last regular column at VEX-128";
  emit_group
    ~body:body_s
    ~nisa:(if wide8 then Isa.avx2 else isa)
    ~msuf:(if wide8 then "_y" else "")
    ~tw_vw:(if wide8 then vw else 0)
    ~special:true
    ~label:"the self-mirrored columns 0 and count";
  Cx_render.mir_main_vw := 4;
  let buf = Buffer.create 16384 in
  Kernel_header.main_body
    ~what:
      (if wide8
       then "one iteration of the main loop: 4 columns"
       else "one iteration of the main loop: 2 columns")
    (Buffer.contents body_w);
  Buffer.add_string
    buf
    (Kernel_header.make
       ~isa
       ~symbol:(Printf.sprintf "radix%d_z_%s_%s_%s" radix kname dname isa.Isa.name)
       ~title:
         (Printf.sprintf
            "the %s stage, of radix %d, of a real transform of N = R1 x R2 points: %s"
            (if dir = Fwd then "last forward" else "first backward")
            radix
            (match dir, untangle with
             | Fwd, true -> "from the transforms of the packed columns to the half spectrum"
             | Fwd, false -> "from the half spectra of the real columns to the half spectrum"
             | Bwd, true -> "from the half spectrum to the transforms of the packed columns"
             | Bwd, false -> "from the half spectrum to the half spectra of the real columns"))
       [ (match dir, untangle with
          | Fwd, true ->
            Printf.sprintf
              "R1 = %d is the radix of this stage. The real input, read two points at a time as \
               complex values, is R1/2 packed columns of R2 points, and the stage before left \
               the transform of each: a packed column holds the transforms of two real columns \
               together. For each column p this stage takes the packed values at p and at the \
               mirror R2 - p apart into the two real transforms, multiplies each leg by its \
               twiddle, and takes the forward DFT of the R1 legs. Output q goes to X[q*R2 + p] \
               for q below R1/2, and otherwise, conjugated, to the mirror X[(R1 - q)*R2 - p]. \
               The result is the half spectrum X[0..N/2], the bins that a real input does not \
               repeat. The stage works in place: zout may be zin."
              radix
          | Fwd, false ->
            Printf.sprintf
              "R1 = %d is the radix of this stage. Its input is the plane that the real first \
               stage (r2z) left: R1 rows, Ls apart, each the half spectrum of one real column \
               of R2 points, with R2/2 slots stored. For each column p this stage multiplies \
               each leg by its twiddle and takes the forward DFT of the R1 legs. Output q goes \
               to X[q*R2 + p] for q below R1/2, and otherwise, conjugated, to the mirror \
               X[(R1 - q)*R2 - p], which lies in the unused half of a row. The result is the \
               half spectrum X[0..N/2], the bins that a real input does not repeat. The stage \
               works in place: zout may be zin."
              radix
          | Bwd, true ->
            Printf.sprintf
              "R1 = %d is the radix of this stage. Its input is the half spectrum X[0..N/2]. For \
               each column p the legs are the bins X[q*R2 + p], read directly for q below R1/2 \
               and, conjugated, from the mirror bin above. The stage takes the backward DFT of \
               the R1 legs, multiplies each output by its twiddle, and joins the two real \
               results into the packed values at p and at the mirror R2 - p. They are stored \
               turned, column p and packed leg c at zout[2*(p*OLs + c)], for the backward \
               kernel n1 of the next stage. Not normalized."
              radix
          | Bwd, false ->
            Printf.sprintf
              "R1 = %d is the radix of this stage. Its input is the half spectrum X[0..N/2]. For \
               each column p the legs are the bins X[q*R2 + p], read directly for q below R1/2 \
               and, conjugated, from the mirror bin above. The stage takes the backward DFT of \
               the R1 legs and multiplies each output by its twiddle. The R1 results are stored \
               turned, column p and leg j at zout[2*(p*OLs + j)], for the backward real kernel \
               r2z of the next stage. Not normalized."
              radix)
       ; Printf.sprintf
           "tw_re holds the twiddle records: one set for each %s of columns, in sequence, and \
            then the set of the two columns that are their own mirrors, at index %s. A set is %d \
            records of %d values: the cosines of the columns, each twice, and then their sines \
            with alternating sign.%s Ls and OLs are the distances between the legs of the input \
            and of the output. tw_im, Gs and OGs are not used."
           (if wide8 then "group of 4" else "pair")
           (if wide8 then "(count + 2) / 4" else "count / 2")
           (radix - 1)
           (2 * vw)
           (match dir, untangle with
            | Fwd, true ->
              " The records are halved: they carry the factor 1/2 of taking a packed value \
               apart, and leg 0 takes it as a real scale."
            | Fwd, false -> ""
            | Bwd, _ -> " The caller passes them conjugated.")
       ; Printf.sprintf
           "`count` is R2/2, the number of stored columns. The columns 1 to count - 1 run %s. \
            The columns 0 and count are their own mirrors: they run together, as one pass of two \
            lanes%s."
           (if wide8
            then
              "four for each iteration of the main loop, then two at 256 bits and a last one in \
               128-bit vectors"
            else "two for each iteration of the main loop, and a last one in 128-bit vectors")
           (if wide8 then " at 256 bits" else "")
       ]);
  Buffer.add_string buf "#include <immintrin.h>\n#include <stddef.h>\n\n";
  Buffer.add_string buf (Isa.im_mask_decl isa "_M_IM");
  Buffer.add_string buf "  /* negate im lanes: conj, x*(-i) */\n";
  if wide8
  then (
    Buffer.add_string buf (Isa.im_mask_decl Isa.avx2 "_M_IM_y");
    Buffer.add_string buf "  /* the 256-bit arms' twin */\n");
  Buffer.add_string buf (Isa.im_mask_decl Isa.sse2 "_M_IM_n");
  Buffer.add_string buf "  /* tail twin */\n";
  if dir = Bwd
  then (
    Buffer.add_string buf (Isa.re_mask_decl isa "_M_RE");
    Buffer.add_string buf "  /* negate re lanes: x*(+i) */\n";
    if wide8
    then (
      Buffer.add_string buf (Isa.re_mask_decl Isa.avx2 "_M_RE_y");
      Buffer.add_string buf "  /* the 256-bit arms' twin */\n");
    Buffer.add_string buf (Isa.re_mask_decl Isa.sse2 "_M_RE_n");
    Buffer.add_string buf "  /* tail twin */\n";
    Buffer.add_string
      buf
      "static const __m256d _M_IMHI = { 0.0, 0.0, 0.0, -0.0 };  /* conj lane 1 only (the special gather) */\n");
  Buffer.add_string buf (emit_const_decls isa tbl);
  Buffer.add_string buf "\n";
  Buffer.add_string
    buf
    (Abi.z11_signature
       ~alias_tolerant:(dir = Fwd)
       ~symbol:(Printf.sprintf "radix%d_z_%s_%s_%s" radix kname dname isa.Isa.name)
       ~target_attr:(Isa.cx_target_attr isa)
       ());
  Buffer.add_string buf "    (void)zin_unused; (void)zout_unused; (void)tw_im; (void)Gs; (void)OGs;\n";
  Buffer.add_string buf "    size_t k = 1;\n";
  if wide8
  then (
    (* a record set serves the columns 4s+1 .. 4s+4 in its lanes 0..3: the pair after the quads
       sits at lanes 0, 1; a last column at lane 0 or 2, reached by shifting the cursor by its
       lane (2 doubles a lane: the [c c] half and the [-s +s] half move together) *)
    Buffer.add_string buf "    for (; k + 4 <= count; k += 4) {\n";
    Buffer.add_string
      buf
      (Printf.sprintf "        const double *twp = tw_re + ((k - 1) / 4) * (size_t)%d;\n" rec_d);
    Buffer.add_buffer buf body_w;
    Buffer.add_string buf "    }\n";
    Buffer.add_string buf "    if (k + 2 <= count) {  /* two regular columns: the same DAG at 256 bits, the record's lanes 0 and 1 */\n";
    Buffer.add_string
      buf
      (Printf.sprintf "        const double *twp = tw_re + ((k - 1) / 4) * (size_t)%d;\n" rec_d);
    Buffer.add_buffer buf body_y;
    Buffer.add_string buf "        k += 2;\n";
    Buffer.add_string buf "    }\n";
    Buffer.add_string buf "    if (k < count) {  /* the last regular column: the same DAG at VEX-128, at its lane of the record */\n";
    Buffer.add_string
      buf
      (Printf.sprintf
         "        const double *twp = tw_re + ((k - 1) / 4) * (size_t)%d + 2 * ((k - 1) %% 4);\n"
         rec_d);
    Buffer.add_buffer buf body_n;
    Buffer.add_string buf "    }\n";
    Buffer.add_string buf "    {  /* the self-mirrored columns 0 and count: one 2-lane pass at 256 bits */\n";
    Buffer.add_string
      buf
      (Printf.sprintf "        const double *twp = tw_re + ((count + 2) / 4) * (size_t)%d;\n" rec_d);
    Buffer.add_buffer buf body_s;
    Buffer.add_string buf "    }\n")
  else (
    Buffer.add_string buf "    for (; k + 2 <= count; k += 2) {\n";
    Buffer.add_string
      buf
      (Printf.sprintf "        const double *twp = tw_re + ((k - 1) / 2) * (size_t)%d;\n" rec_d);
    Buffer.add_buffer buf body_w;
    Buffer.add_string buf "    }\n";
    Buffer.add_string buf "    if (k < count) {  /* the last regular column: the same DAG at VEX-128 */\n";
    Buffer.add_string
      buf
      (Printf.sprintf "        const double *twp = tw_re + ((k - 1) / 2) * (size_t)%d;\n" rec_d);
    Buffer.add_buffer buf body_n;
    Buffer.add_string buf "    }\n";
    Buffer.add_string buf "    {  /* the self-mirrored columns 0 and count: one 2-lane pass */\n";
    Buffer.add_string
      buf
      (Printf.sprintf "        const double *twp = tw_re + (count / 2) * (size_t)%d;\n" rec_d);
    Buffer.add_buffer buf body_s;
    Buffer.add_string buf "    }\n");
  Buffer.add_string buf "}\n";
  Buffer.contents buf
;;

(* ═══════════════════════════════════════════════════════════════
   THE REAL LEAF: r2z (fwd: real columns -> packed half spectra;
   bwd: the corner-turned half spectra -> real columns, N times x)
   ═══════════════════════════════════════════════════════════════ *)
let emit_leaf ~(dir : dir) ~(radix : int) ~(isa : Isa.t) ~(uarch : Uarch.t) : string =
  let vw = isa.Isa.vec_width in
  if vw <> 4 && vw <> 8 then failwith "real_il: r2z is emitted for the 256- and 512-bit ISAs only";
  if radix < 4 || radix mod 2 <> 0 then failwith "real_il: r2z needs an even radix >= 4";
  let h = radix / 2 in
  (* h slots per column: slot 0 = (X[0], X[h]) packed, slots 1..h-1 = X[p] *)
  let ctx =
    make_ctx
      ~tw_group:false
      ~tw_log3:false
      ~tw_pre:false
      ~tw_gen2:false
      ~colstride:false
      ~st_turn:false
      ~st_turn_gs:false
      ~tangent:false
      ~rotfma:(rotfma_default ~isa_name:isa.Isa.name ~radix ~factored:false)
  in
  let tbl : consts = Hashtbl.create 16 in
  let dname = if dir = Fwd then "fwd" else "bwd" in
  (* one column group: `lanes` real columns (4 wide, 2 at VEX-128) *)
  let emit_group ~(body : Buffer.t) ~(nisa : Isa.t) ~(label : string) : unit =
    reset ();
    let lanes = nisa.Isa.vec_width in
    let loads = ref [] in
    let ld (a : caddr) : t =
      let e = cload a in
      loads := (a, e) :: !loads;
      e
    in
    let name (e : t) = Printf.sprintf "z%d" e.tag in
    let line (s : string) = Buffer.add_string body (Printf.sprintf "        %s\n" s) in
    let zero () = csub (cin 0) (cin 0) in
    let force (x : t option) : t =
      match x with
      | Some v -> v
      | None -> zero ()
    in
    let assigns, stores =
      match dir with
      | Fwd ->
        let x = Array.init radix (fun l -> ld (AXinLeg l)) in
        let xs = Cx_real.rdft radix x in
        (* slot p's (A, B) vectors: A = re, B = im (slot 0: B = X[h].re) *)
        let ab p =
          if p = 0
          then force (fst xs.(0)), force (fst xs.(h))
          else force (fst xs.(p)), force (snd xs.(p))
        in
        if lanes = 8
        then (
          (* quads of slots (p .. p+3): a slot's two unpacks hold its even and its odd columns
             as (re, im) pairs; the four slots' even unpacks turn into the four even columns'
             vectors (two rounds of the 128-bit-lane deinterleave), the odd ones likewise:
             eight unpacks, sixteen turns, eight 512-bit stores, a column a store. A slot past
             the last whole quad leaves as its eight quarters. *)
          let roots = ref []
          and st = ref [] in
          let p = ref 0 in
          while !p < h do
            if !p + 3 < h
            then (
              let abs = Array.init 4 (fun i -> ab (!p + i)) in
              let lo = Array.map (fun (a, b) -> cunpack a b false) abs
              and hi = Array.map (fun (a, b) -> cunpack a b true) abs in
              let ev, _ = Cx_math.turn_transpose ~per:4 lo
              and od, _ = Cx_math.turn_transpose ~per:4 hi in
              for j = 0 to 3 do
                roots := od.(j) :: ev.(j) :: !roots;
                st
                := (AZoutTurn (!p, (2 * j) + 1), od.(j), None)
                   :: (AZoutTurn (!p, 2 * j), ev.(j), None)
                   :: !st
              done;
              p := !p + 4)
            else (
              let a0, b0 = ab !p in
              let ulo = cunpack a0 b0 false
              and uhi = cunpack a0 b0 true in
              roots := uhi :: ulo :: !roots;
              for j = 0 to 3 do
                st
                := (AZoutTurn (!p, (2 * j) + 1), uhi, Some j)
                   :: (AZoutTurn (!p, 2 * j), ulo, Some j)
                   :: !st
              done;
              p := !p + 1)
          done;
          let roots = List.rev !roots
          and st = List.rev !st in
          ( List.mapi (fun i e -> Expr.Output (i, true), e) roots
          , fun () ->
              List.iter
                (fun (a, e, part) ->
                   match part with
                   | None -> line (render_store nisa a (name e) ^ ";")
                   | Some c ->
                     line (render_store Isa.sse2 a (Isa.cx_part_pd nisa (name e) c) ^ ";"))
                st ))
        else if lanes = 4
        then (
          (* pairs of slots (p, p+1): four unpacks, four turns, four stores *)
          let roots = ref []
          and st = ref [] in
          let p = ref 0 in
          while !p < h do
            if !p + 1 < h
            then (
              let a0, b0 = ab !p
              and a1, b1 = ab (!p + 1) in
              let ulo = cunpack a0 b0 false
              and uhi = cunpack a0 b0 true
              and vlo = cunpack a1 b1 false
              and vhi = cunpack a1 b1 true in
              let t0 = cturn ulo vlo false
              and t2 = cturn ulo vlo true
              and t1 = cturn uhi vhi false
              and t3 = cturn uhi vhi true in
              List.iter
                (fun (c, tnode) ->
                   roots := tnode :: !roots;
                   st := (AZoutTurn (!p, c), tnode, None) :: !st)
                [ 0, t0; 1, t1; 2, t2; 3, t3 ];
              p := !p + 2)
            else (
              (* the lone last slot (h odd): its two unpacks scatter as quarters *)
              let a0, b0 = ab !p in
              let ulo = cunpack a0 b0 false
              and uhi = cunpack a0 b0 true in
              roots := uhi :: ulo :: !roots;
              st := (AZoutTurn (!p, 0), ulo, Some 0) :: (AZoutTurn (!p, 2), ulo, Some 1)
                    :: (AZoutTurn (!p, 1), uhi, Some 0) :: (AZoutTurn (!p, 3), uhi, Some 1) :: !st;
              p := !p + 1)
          done;
          let roots = List.rev !roots
          and st = List.rev !st in
          ( List.mapi (fun i e -> Expr.Output (i, true), e) roots
          , fun () ->
              List.iter
                (fun (a, e, part) ->
                   match part with
                   | None -> line (render_store nisa a (name e) ^ ";")
                   | Some c ->
                     line (render_store Isa.sse2 a (Isa.cx_part_pd nisa (name e) c) ^ ";"))
                st ))
        else (
          (* VEX-128: two columns; unpacklo = column k's slot, unpackhi = column k+1's *)
          let roots = ref []
          and st = ref [] in
          for p = 0 to h - 1 do
            let a, b = ab p in
            let ulo = cunpack a b false
            and uhi = cunpack a b true in
            roots := uhi :: ulo :: !roots;
            st := (AZoutTurn (p, 1), uhi) :: (AZoutTurn (p, 0), ulo) :: !st
          done;
          let roots = List.rev !roots
          and st = List.rev !st in
          ( List.mapi (fun i e -> Expr.Output (i, true), e) roots
          , fun () -> List.iter (fun (a, e) -> line (render_store nisa a (name e) ^ ";")) st ))
      | Bwd ->
        (* slot p of the column group -> (re, im) vectors over the columns *)
        let re_im p =
          if lanes = 4 || lanes = 8
          then (
            (* the group's columns as two loads of lanes/2 complex; the deinterleave gathers the
               even and the odd columns, the unpacks then give (re, im) in column order *)
            let l0 = ld (AZinLeg p)
            and l1 = ld (AZinLegOff (p, lanes / 2)) in
            let z0 = cturn l0 l1 false
            and z1 = cturn l0 l1 true in
            cunpack z0 z1 false, cunpack z0 z1 true)
          else (
            let l0 = ld (AZinLeg p)
            and l1 = ld (AZinLegOff (p, 1)) in
            cunpack l0 l1 false, cunpack l0 l1 true)
        in
        let xs = Array.make (h + 1) (None, None) in
        for p = 0 to h - 1 do
          let a, b = re_im p in
          if p = 0
          then (
            xs.(0) <- Some a, None;
            xs.(h) <- Some b, None)
          else xs.(p) <- Some a, Some b
        done;
        let out = Cx_real.irdft radix xs in
        let assigns = Array.to_list (Array.mapi (fun i e -> Expr.Output (i, true), e) out) in
        ( assigns
        , fun () -> Array.iteri (fun j (e : t) -> line (render_store nisa (AXoutLeg j) (name e) ^ ";")) out )
    in
    let assigns =
      Cx_pipeline.prepare_codelet
        ~who:(Printf.sprintf "r%d_r2z_%s_%d" radix dname lanes)
        ~uarch
        assigns
    in
    let sch = C2c_il.cx_schedule uarch assigns in
    let rot_dead = rotfma_dead ~ctx ~roots:(List.map snd assigns) (List.map snd sch) in
    Buffer.add_string body (Printf.sprintf "        { /* %s */\n" label);
    List.iter
      (fun ((a : caddr), (e : t)) -> line (Isa.const_decl nisa (name e) (render_load nisa a)))
      (List.rev !loads);
    let seen : (int, unit) Hashtbl.t = Hashtbl.create 256 in
    List.iter
      (fun ((_ : Expr.elem_ref option), (e : t)) ->
         match e.node with
         | CIn _ | CLoad _ -> ()
         | _ ->
           if not (Hashtbl.mem seen e.tag || Hashtbl.mem rot_dead e.tag)
           then (
             Hashtbl.replace seen e.tag ();
             line (Isa.const_decl nisa (name e) (render ~ctx nisa tbl e))))
      sch;
    stores ();
    Buffer.add_string body "        }\n"
  in
  (* THE ARMS: the wide iteration (4 real columns at 256 bits, 8 at 512), at 512 bits four
     columns at 256 bits when count leaves them, then the two-column remainder at VEX-128 *)
  let wide8 = vw = 8 in
  let body_w = Buffer.create 8192 in
  let body_y = Buffer.create 4096 in
  let body_n = Buffer.create 4096 in
  emit_group ~body:body_w ~nisa:isa ~label:(if wide8 then "eight real columns" else "four real columns");
  if wide8 then emit_group ~body:body_y ~nisa:Isa.avx2 ~label:"four real columns at 256 bits";
  emit_group ~body:body_n ~nisa:Isa.sse2 ~label:"the two-column remainder at VEX-128";
  let buf = Buffer.create 16384 in
  Kernel_header.main_body
    ~what:(Printf.sprintf "one iteration of the main loop: %d real columns" vw)
    (Buffer.contents body_w);
  Buffer.add_string
    buf
    (Kernel_header.make
       ~isa
       ~symbol:(Printf.sprintf "radix%d_z_r2z_%s_%s" radix dname isa.Isa.name)
       ~title:
         (if dir = Fwd
          then
            Printf.sprintf
              "the forward DFT of %d real points down each column, stored as a packed half \
               spectrum"
              radix
          else
            Printf.sprintf
              "the backward DFT from a packed half spectrum to %d real points down each column"
              radix)
       [ (if dir = Fwd
          then
            Printf.sprintf
              "For each of `count` real columns k: the forward DFT of the %d real values \
               zin[l*Ls + k], l = 0..%d (real numbers, so no factor 2 in the address), in real \
               arithmetic throughout. Only the half of the spectrum that a real input does not \
               repeat is stored, at zout[2*(k*OLs + p)]: slot 0 holds the two real bins X[0] \
               and X[%d] as one pair, and slot p, for p = 1..%d, holds X[p]."
              radix
              (radix - 1)
              (radix / 2)
              ((radix / 2) - 1)
          else
            Printf.sprintf
              "For each of `count` columns k: the input is the half spectrum of the column, \
               stored turned: slot p is at zin[2*(p*Ls + k)], and slot 0 holds the two real \
               bins X[0] and X[%d] as one pair. The backward real DFT gives the %d real values \
               zout[l*OLs + k], l = 0..%d (real numbers, so no factor 2 in the address). Not \
               normalized: forward and then backward gives %d times the input."
              (radix / 2)
              radix
              (radix - 1)
              radix)
       ; "No twiddle table: tw_re, tw_im, Gs and OGs are not used."
       ; Printf.sprintf
           "`count` is a multiple of 2. The main loop takes %d columns for each iteration%s; two \
            columns that are left run in 128-bit vectors."
           vw
           (if wide8 then ", then four at 256 bits" else "")
       ]);
  Buffer.add_string buf "#include <immintrin.h>\n#include <stddef.h>\n\n";
  Buffer.add_string buf (emit_const_decls isa tbl);
  Buffer.add_string buf "\n";
  Buffer.add_string
    buf
    (Abi.z11_signature
       ~alias_tolerant:false
       ~symbol:(Printf.sprintf "radix%d_z_r2z_%s_%s" radix dname isa.Isa.name)
       ~target_attr:(Isa.cx_target_attr isa)
       ());
  Buffer.add_string buf "    (void)zin_unused; (void)zout_unused; (void)tw_re; (void)tw_im; (void)Gs; (void)OGs;\n";
  Buffer.add_string buf "    size_t k = 0;\n";
  Buffer.add_string buf (Printf.sprintf "    for (; k + %d <= count; k += %d) {\n" vw vw);
  Buffer.add_buffer buf body_w;
  Buffer.add_string buf "    }\n";
  if wide8
  then (
    Buffer.add_string buf "    if (k + 4 <= count) {  /* four columns at 256 bits */\n";
    Buffer.add_buffer buf body_y;
    Buffer.add_string buf "        k += 4;\n";
    Buffer.add_string buf "    }\n");
  Buffer.add_string buf "    if (k < count) {  /* two columns at VEX-128 */\n";
  Buffer.add_buffer buf body_n;
  Buffer.add_string buf "    }\n";
  Buffer.add_string buf "}\n";
  Buffer.contents buf
;;

(* The rows kernel in two passes: split = (m, p), radix = m p. Pass 1 runs the m transforms of p points on
   the sub-sequences x[m j + r] and parks their half spectra in the array S[] of the function; pass 2 loads
   them back and combines them (cx_real.ml). Each pass is a block of its own, so no value of pass 1 is alive
   in pass 2. The kernels above 16 points take this form, under the name r2zrb: a transform of that many
   points in one piece holds more values at once than the registers take. *)
let rows_split_check (radix : int) (split : (int * int) option) : unit =
  match split with
  | None -> ()
  | Some (m, p) ->
    if m < 2 || p < 2 || m * p <> radix
    then failwith (Printf.sprintf "real_il: r2zr split %d.%d is not two factors of the radix %d" m p radix)
;;

let rows_tag (split : (int * int) option) : string = if split = None then "" else "b"

(* THE ROWS THAT AN ITERATION STORES, ASKED FOR AT ITS TOP (--cil-own).

   A rows kernel computes a whole iteration and then stores its rows in one run, behind the
   stores of its own to the stack. A core asks for the line of a store only as the store nears
   the head of its store buffer, so where another core holds the lines of the output, the run
   waits for them one line after the other. That is the case on several threads: in R2C out of
   place the pass along the first axis leaves every plane with all the workers, and in C2R a
   caller that reads its result leaves it with the calling core. With the request the lines of
   an iteration travel while it computes.

   The request is PREFETCHW, and the function is compiled with it whatever the build's target
   is. A read prefetch does not serve: a line that this core still holds shared (it wrote the
   line, another core read it) is not fetched by a read, and the store waits for the ownership
   all the same; measured, C2R with a read prefetch runs slower than with none.

   The kernels of 36 and 40 points take the option (corpus.ml). Their iteration puts more
   stores of its own ahead of the run than the others do, they wait longest, and with the
   request they are faster or level on every real transform measured, on one thread too. The
   shorter kernels do not take it: with it, C2R out of place runs slower on volumes of many
   planes.

   [first] is the C expression of the first double of row k + r, [reals] the doubles of a row. *)
let own_rows ~(vw : int) ~(first : string) ~(reals : int) : string =
  String.concat
    ""
    [ Printf.sprintf "        { /* the lines of the %d rows that this iteration stores are asked for now, for writing */\n" vw
    ; "            size_t r, j;\n"
    ; Printf.sprintf "            for (r = 0; r < %d; r++) {\n" vw
    ; Printf.sprintf "                const double *y = %s;\n" first
    ; Printf.sprintf "                for (j = 0; j < %d; j += 8) __builtin_prefetch(y + j, 1, 3);\n" reals
    ; Printf.sprintf "                __builtin_prefetch(y + %d, 1, 3);\n" (reals - 1)
    ; "            }\n"
    ; "        }\n"
    ]
;;

(* What the header of a kernel says of the request. *)
let own_rows_doc (vw : int) : string =
  Printf.sprintf
    "At the top of each iteration of the main loop the lines of the %d rows that it stores are \
     asked for, for writing (PREFETCHW; the function is compiled with it). An iteration computes \
     all its rows and then stores them in one run, and a core asks for the line of a store only \
     as the store nears the head of its store buffer: a line that another core holds would be \
     waited for, one line after the other. Asked for first, the lines travel while the iteration \
     computes."
    vw
;;

(* ═══════════════════════════════════════════════════════════════
   THE REAL ROWS: r2zr (2026-10-01; the row pass of a real plane)

   The whole real R-point DFT of every ROW of a row-major plane, a lane a
   row: row k's samples at zin[k*Ls + j] (Ls = the row pitch in doubles),
   its CCE bins 0..R/2 at zout[2*(k*OLs + p)] (OLs = the row pitch in
   complex, >= R/2 + 1). The arithmetic is the real leaf's (cx_real.ml,
   real throughout, four rows per vector); the edges are the row-major ones:

   - the load edge takes four rows' samples 4b..4b+3 as four vectors and
     transposes the block (two unpacks per row pair, one turn per sample),
     so sample j across the four rows is one vector; a radix that is not a
     multiple of four takes its last one to three samples from an
     overlapping block at R - 4;
   - the store edge is r2z's per-row interleave over the slots 0..R/2, with
     the DC slot, and at an even radix the Nyquist slot, as (x, 0): slots
     pair up (p, p+1) into one 256-bit store per row, a lone last slot
     leaves as per-row halves.

   AN ODD RADIX has the bins 0..(R-1)/2 and no Nyquist bin: slot R/2 is
   its last bin, and is complex. Its body is cx_real.ml's direct form of an
   odd length. The radix is at least 4, odd or even: a block of four
   samples lies inside the row, so no load reads past it.

   count rows, at least one: four per wide iteration, then two at VEX-128;
   a lone last row runs in both lanes on its own row (the same values
   written twice). The backward twin follows it (emit_rows_bwd).

   IN PLACE (2026-12-03): a row's samples and its bins may share the row
   (zin == zout, Ls = 2 OLs: the padded in-place plane, a row's CCE bins
   over its own samples). Every iteration loads its rows whole before it
   stores any of them (each bin needs every sample), no iteration reads a
   row another wrote (the lone last row no longer re-runs the row before
   it, which in place holds that row's bins already), and the planes are
   not __restrict__ (alias_tolerant), so the compiler keeps those loads
   ahead of the stores. The VEX-128 tail addresses its two rows through
   the cursors x0, x1 (in) and y0, y1 (out) the driver sets per pass.

   AT 512 BITS a lane is still a row, eight rows per vector, then four rows at
   256 bits and two at VEX-128 as count leaves them:
   - the load edge takes a block of FOUR samples of eight rows as four
     vectors, two rows a vector (a 256-bit half each, the rows paired (0, 2),
     (1, 3), (4, 6), (5, 7)): one unpack round and one lane deinterleave per
     sample give the sample across the eight rows in order;
   - the store edge turns four slots at a time into one 512-bit store per row
     (a slot's two unpacks, then two rounds of the lane deinterleave over the
     four slots); a slot past the last whole quad leaves as per-row quarters;
   - the backward loads four slots of a row per vector and turns the even and
     the odd rows' vectors into the slots' (a slot past the last quad gathers
     four rows' 128-bit slots a vector), and stores eight samples of a row per
     vector, the sample pairs past the last whole block as per-row quarters.
   ═══════════════════════════════════════════════════════════════ *)
let emit_rows_fwd ~(radix : int) ~(split : (int * int) option) ~(own : bool) ~(isa : Isa.t) ~(uarch : Uarch.t) : string =
  let vw = isa.Isa.vec_width in
  if vw <> 4 && vw <> 8 then failwith "real_il: r2zr is emitted for the 256- and 512-bit ISAs only";
  if radix < 4 then failwith "real_il: r2zr needs a radix >= 4";
  rows_split_check radix split;
  let tag = rows_tag split in
  (* the vectors that pass 1 parks in S[] *)
  let slots = ref 0 in
  let h = radix / 2 in
  let ctx =
    make_ctx
      ~tw_group:false
      ~tw_log3:false
      ~tw_pre:false
      ~tw_gen2:false
      ~colstride:false
      ~st_turn:false
      ~st_turn_gs:false
      ~tangent:false
      ~rotfma:(rotfma_default ~isa_name:isa.Isa.name ~radix ~factored:false)
  in
  let tbl : consts = Hashtbl.create 16 in
  let emit_group ~(body : Buffer.t) ~(nisa : Isa.t) ~(label : string) : unit =
    reset ();
    let lanes = nisa.Isa.vec_width in
    let loads = ref [] in
    let ld (a : caddr) : t =
      let e = cload a in
      loads := (a, e) :: !loads;
      e
    in
    let name (e : t) = Printf.sprintf "z%d" e.tag in
    let line (s : string) = Buffer.add_string body (Printf.sprintf "        %s\n" s) in
    (* emits a block: the loads issued so far, the scheduled body of the roots, the stores *)
    let flush (lbl : string) roots st : unit =
    let assigns = List.mapi (fun i e -> Expr.Output (i, true), e) roots in
    let assigns =
      Cx_pipeline.prepare_codelet ~who:(Printf.sprintf "r%d_r2zr_fwd_%d" radix lanes) ~uarch assigns
    in
    (* the pipeline may hand back another node for a root (dedup_sub_pairs): a store names the root
       as it came back *)
    let back : (int, t) Hashtbl.t = Hashtbl.create 64 in
    List.iter2 (fun (o : t) ((_ : Expr.elem_ref), (nn : t)) -> Hashtbl.replace back o.tag nn) roots assigns;
    let root (e : t) : t =
      match Hashtbl.find_opt back e.tag with
      | Some nn -> nn
      | None -> e
    in
    let sch = C2c_il.cx_schedule uarch assigns in
    let rot_dead = rotfma_dead ~ctx ~roots:(List.map snd assigns) (List.map snd sch) in
    Buffer.add_string body (Printf.sprintf "        { /* %s */\n" lbl);
    List.iter
      (fun ((a : caddr), (e : t)) -> line (Isa.const_decl nisa (name e) (render_load nisa a)))
      (List.rev !loads);
    let seen : (int, unit) Hashtbl.t = Hashtbl.create 256 in
    List.iter
      (fun ((_ : Expr.elem_ref option), (e : t)) ->
         match e.node with
         | CIn _ | CLoad _ -> ()
         | _ ->
           if not (Hashtbl.mem seen e.tag || Hashtbl.mem rot_dead e.tag)
           then (
             Hashtbl.replace seen e.tag ();
             line (Isa.const_decl nisa (name e) (render ~ctx nisa tbl e))))
      sch;
    List.iter
      (fun (a, e, part) ->
         match part with
         | None -> line (render_store nisa a (name (root e)) ^ ";")
         | Some c -> line (render_store Isa.sse2 a (Isa.cx_part_pd nisa (name (root e)) c) ^ ";"))
      st;
    Buffer.add_string body "        }\n"
    in
    (* park the half spectra of pass 1 in S[], emit the pass, and load them back for pass 2 *)
    let park (lbl : string) (hss : Cx_real.hs array) : Cx_real.hs array =
      let slot = ref 0 in
      let pr = ref [] in
      let ps = ref [] in
      let shape =
        Array.map
          (fun (hh : Cx_real.hs) ->
             Array.map
               (fun ((re : t option), (im : t option)) ->
                  let one (v : t option) : int option =
                    match v with
                    | None -> None
                    | Some e ->
                      let i = !slot in
                      incr slot;
                      pr := e :: !pr;
                      ps := (ANamed ("S", lanes * i), e, None) :: !ps;
                      Some i
                  in
                  let a = one re in
                  let b = one im in
                  a, b)
               hh)
          hss
      in
      flush lbl (List.rev !pr) (List.rev !ps);
      if !slot > !slots then slots := !slot;
      reset ();
      loads := [];
      Array.map
        (fun sh ->
           Array.map
             (fun ((a : int option), (b : int option)) ->
                let one (v : int option) : t option =
                  match v with
                  | None -> None
                  | Some i -> Some (ld (ANamed ("S", lanes * i)))
                in
                let ra = one a in
                let rb = one b in
                ra, rb)
             sh)
        shape
    in
    (* the load edge: a block = `lanes` rows x `lanes` samples, transposed;
       `keep` = the samples of the block this call supplies *)
    let x : t option array = Array.make radix None in
    let block (off : int) (keep : int list) : unit =
      let s =
        if lanes = 8
        then (
          (* eight rows x four samples. The rows load two a vector, a 256-bit half each, paired
             (0, 2), (1, 3), (4, 6), (5, 7): one unpack round puts sample pairs of two adjacent
             rows in a 128-bit lane, and one lane deinterleave per sample gathers the eight rows
             in order *)
          let p = ld (AXinRow2 (0, 2, off))
          and q = ld (AXinRow2 (1, 3, off))
          and p' = ld (AXinRow2 (4, 6, off))
          and q' = ld (AXinRow2 (5, 7, off)) in
          let u = cunpack p q false
          and uh = cunpack p q true
          and v = cunpack p' q' false
          and vh = cunpack p' q' true in
          [| cturn u v false; cturn uh vh false; cturn u v true; cturn uh vh true |])
        else if lanes = 4
        then (
          let a = Array.init 4 (fun r -> ld (AXinRow (r, off))) in
          let u0 = cunpack a.(0) a.(1) false
          and u1 = cunpack a.(0) a.(1) true
          and u2 = cunpack a.(2) a.(3) false
          and u3 = cunpack a.(2) a.(3) true in
          [| cturn u0 u2 false; cturn u1 u3 false; cturn u0 u2 true; cturn u1 u3 true |])
        else (
          (* the tail's two rows through the driver's cursors (a lone last row: both on it) *)
          let a0 = ld (ANamed ("x0", off))
          and a1 = ld (ANamed ("x1", off)) in
          [| cunpack a0 a1 false; cunpack a0 a1 true |])
      in
      List.iter (fun j -> x.(off + j) <- Some s.(j)) keep
    in
    (* the samples a block holds: the lane count, four at eight lanes *)
    let bw = if lanes = 8 then 4 else lanes in
    for b = 0 to (radix / bw) - 1 do
      block (b * bw) (List.init bw Fun.id)
    done;
    (* the samples past the last whole block: the last ones of an overlapping block *)
    (let rem = radix mod bw in
     if rem <> 0 then block (radix - bw) (List.init rem (fun i -> bw - rem + i)));
    let x =
      Array.mapi
        (fun j v ->
           match v with
           | Some e -> e
           | None -> failwith (Printf.sprintf "real_il.r2zr: sample %d not loaded" j))
        x
    in
    let xs =
      match split with
      | None -> Cx_real.rdft radix x
      | Some (m, p) ->
        let subs = Array.init m (fun r -> Cx_real.rdft p (Array.init p (fun j -> x.((m * j) + r)))) in
        Cx_real.rcombine m p (park (label ^ ", pass 1") subs)
    in
    let zero = ld AZeroV in
    let force (v : t option) : t =
      match v with
      | Some e -> e
      | None -> zero
    in
    (* slot p's (A, B) vectors over the rows: A = re, B = im; the DC slot, and
       at an even radix the Nyquist slot, are real *)
    let ab p =
      if p = 0 || (p = h && radix mod 2 = 0)
      then force (fst xs.(p)), zero
      else force (fst xs.(p)), force (snd xs.(p))
    in
    let roots = ref []
    and st = ref [] in
    if lanes = 8
    then (
      (* quads of slots (p .. p+3): a slot's two unpacks hold its even and its odd rows as
         (re, im) pairs; the four slots' even unpacks turn into the four even rows' vectors,
         the odd ones likewise: one 512-bit store per row. A slot past the last whole quad
         leaves as its eight per-row quarters. *)
      let p = ref 0 in
      while !p <= h do
        if !p + 3 <= h
        then (
          let abs = Array.init 4 (fun i -> ab (!p + i)) in
          let lo = Array.map (fun (a, b) -> cunpack a b false) abs
          and hi = Array.map (fun (a, b) -> cunpack a b true) abs in
          let ev, _ = Cx_math.turn_transpose ~per:4 lo
          and od, _ = Cx_math.turn_transpose ~per:4 hi in
          for j = 0 to 3 do
            roots := od.(j) :: ev.(j) :: !roots;
            st
            := (AZoutTurn (!p, (2 * j) + 1), od.(j), None)
               :: (AZoutTurn (!p, 2 * j), ev.(j), None)
               :: !st
          done;
          p := !p + 4)
        else (
          let a0, b0 = ab !p in
          let ulo = cunpack a0 b0 false
          and uhi = cunpack a0 b0 true in
          roots := uhi :: ulo :: !roots;
          for j = 0 to 3 do
            st
            := (AZoutTurn (!p, (2 * j) + 1), uhi, Some j)
               :: (AZoutTurn (!p, 2 * j), ulo, Some j)
               :: !st
          done;
          p := !p + 1)
      done)
    else if lanes = 4
    then (
      let p = ref 0 in
      while !p <= h do
        if !p + 1 <= h
        then (
          let a0, b0 = ab !p
          and a1, b1 = ab (!p + 1) in
          let ulo = cunpack a0 b0 false
          and uhi = cunpack a0 b0 true
          and vlo = cunpack a1 b1 false
          and vhi = cunpack a1 b1 true in
          let t0 = cturn ulo vlo false
          and t2 = cturn ulo vlo true
          and t1 = cturn uhi vhi false
          and t3 = cturn uhi vhi true in
          List.iter
            (fun (c, tnode) ->
               roots := tnode :: !roots;
               st := (AZoutTurn (!p, c), tnode, None) :: !st)
            [ 0, t0; 1, t1; 2, t2; 3, t3 ];
          p := !p + 2)
        else (
          (* the lone last slot: its two unpacks leave as per-row halves *)
          let a0, b0 = ab !p in
          let ulo = cunpack a0 b0 false
          and uhi = cunpack a0 b0 true in
          roots := uhi :: ulo :: !roots;
          st := (AZoutTurn (!p, 0), ulo, Some 0) :: (AZoutTurn (!p, 2), ulo, Some 1)
                :: (AZoutTurn (!p, 1), uhi, Some 0) :: (AZoutTurn (!p, 3), uhi, Some 1) :: !st;
          p := !p + 1)
      done)
    else
      (* VEX-128: two rows; unpacklo = the cursor y0's slot, unpackhi = y1's (the driver's rows) *)
      for p = 0 to h do
        let a, b = ab p in
        let ulo = cunpack a b false
        and uhi = cunpack a b true in
        roots := uhi :: ulo :: !roots;
        st := (ANamed ("y1", 2 * p), uhi, None) :: (ANamed ("y0", 2 * p), ulo, None) :: !st
      done;
    flush (if split = None then label else label ^ ", pass 2") (List.rev !roots) (List.rev !st)
  in
  (* THE ARMS: the wide iteration (4 rows at 256 bits, 8 at 512), at 512 bits four rows at 256
     bits when count leaves them, then two rows at VEX-128 *)
  let wide8 = vw = 8 in
  let body_w = Buffer.create 8192 in
  let body_y = Buffer.create 4096 in
  let body_n = Buffer.create 4096 in
  emit_group ~body:body_w ~nisa:isa ~label:(if wide8 then "eight rows" else "four rows");
  if wide8 then emit_group ~body:body_y ~nisa:Isa.avx2 ~label:"four rows at 256 bits";
  emit_group ~body:body_n ~nisa:Isa.sse2 ~label:"two rows at VEX-128";
  let buf = Buffer.create 16384 in
  Kernel_header.main_body
    ~what:(Printf.sprintf "one iteration of the main loop: %d rows" vw)
    (Buffer.contents body_w);
  Buffer.add_string
    buf
    (Kernel_header.make
       ~isa
       ~symbol:(Printf.sprintf "radix%d_z_r2zr%s_fwd_%s" radix tag isa.Isa.name)
       ~title:
         (Printf.sprintf "the forward DFT of %d real points of each row of a batch" radix)
       ([ (if radix mod 2 = 0
          then
            Printf.sprintf
              "Each of `count` rows is one whole real transform. The %d real values of row k are \
               zin[k*Ls + j], j = 0..%d, and its bins 0..%d, the half of the spectrum that a real \
               input does not repeat, go to zout[2*(k*OLs + p)]. The arithmetic is real \
               throughout, and the bins 0 and %d are stored with an imaginary part of zero. A lane \
               is a row. In place is legal, with zout = zin and Ls = 2*OLs."
              radix
              (radix - 1)
              h
              h
          else
            Printf.sprintf
              "Each of `count` rows is one whole real transform. The %d real values of row k are \
               zin[k*Ls + j], j = 0..%d, and its bins 0..%d, the half of the spectrum that a real \
               input does not repeat, go to zout[2*(k*OLs + p)]. The arithmetic is real \
               throughout, and the bin 0 is stored with an imaginary part of zero. A lane is a \
               row. In place is legal, with zout = zin and Ls = 2*OLs."
              radix
              (radix - 1)
              h)
       ; "No twiddle table: tw_re, tw_im, Gs and OGs are not used."
       ; Printf.sprintf
           "Any count of at least 1. The main loop takes %d rows for each iteration%s; the rows \
            that are left run two at a time in 128-bit vectors, and a single last row runs in \
            both lanes."
           vw
           (if wide8 then ", then four at 256 bits" else "")
       ]
        @ (match split with
          | None -> []
          | Some (m, p) ->
            [ Printf.sprintf
                "In two passes, %d x %d: pass 1 runs %d transforms of %d points, each on the samples of \
                 one residue modulo %d, and parks their half spectra in the array S[] of the function; \
                 pass 2 combines them into the bins 0..%d of the row, and stores. The transform in one \
                 piece holds more values at once than the registers take."
                m
                p
                m
                p
                m
                h
            ])
        @ if own then [ own_rows_doc vw ] else []));
  Buffer.add_string buf "#include <immintrin.h>\n#include <stddef.h>\n\n";
  Buffer.add_string buf (emit_const_decls isa tbl);
  Buffer.add_string buf "\n";
  Buffer.add_string
    buf
    (Abi.z11_signature
       ~alias_tolerant:true   (* in place: zin == zout (see the header above) *)
       ~symbol:(Printf.sprintf "radix%d_z_r2zr%s_fwd_%s" radix tag isa.Isa.name)
       ~target_attr:(Isa.cx_target_attr isa ^ if own then ",prfchw" else "")
       ());
  Buffer.add_string buf "    (void)zin_unused; (void)zout_unused; (void)tw_re; (void)tw_im; (void)Gs; (void)OGs;\n";
  Buffer.add_string buf "    size_t k = 0;\n";
  if split <> None
  then
    Buffer.add_string
      buf
      (Printf.sprintf "    double S[%d];  /* the half spectra between the two passes */\n" (!slots * vw));
  Buffer.add_string buf (Printf.sprintf "    for (; k + %d <= count; k += %d) {\n" vw vw);
  if own then Buffer.add_string buf (own_rows ~vw ~first:"&zout[2*(((size_t)k + r)*OLs)]" ~reals:(2 * (radix / 2 + 1)));
  Buffer.add_buffer buf body_w;
  Buffer.add_string buf "    }\n";
  if wide8
  then (
    Buffer.add_string buf "    if (k + 4 <= count) {  /* four rows at 256 bits */\n";
    Buffer.add_buffer buf body_y;
    Buffer.add_string buf "        k += 4;\n";
    Buffer.add_string buf "    }\n");
  Buffer.add_string buf "    while (k < count) {  /* two rows at VEX-128 */\n";
  Buffer.add_string buf "        const size_t k1 = k + 1 < count ? k + 1 : k;  /* a lone last row: both lanes on it */\n";
  Buffer.add_string buf "        const double *x0 = &zin[(size_t)k*Ls], *x1 = &zin[(size_t)k1*Ls];\n";
  Buffer.add_string buf "        double *y0 = &zout[2*((size_t)k*OLs)], *y1 = &zout[2*((size_t)k1*OLs)];\n";
  Buffer.add_buffer buf body_n;
  Buffer.add_string buf "        k += 2;\n";
  Buffer.add_string buf "    }\n";
  Buffer.add_string buf "}\n";
  Buffer.contents buf
;;

(* ═══════════════════════════════════════════════════════════════
   THE REAL ROWS, BACKWARD: r2zr bwd (2026-10-05): the CCE bins 0..R/2 of
   every row of a row-major plane -> its R real samples, unnormalized (R
   times x). The arithmetic is cx_real.ml's inverse recursion; the edges
   are the forward's, swapped:
   - the load edge takes four rows' slot pairs (p, p+1) as four vectors
     (row k+r's bins at zin[2*((k+r)*Ls + p)]) and turns them into the
     per-slot (re, im) lane vectors: one 128-bit lane turn per row pair,
     one unpack per component. The imaginary part of the DC slot, and at
     an even radix that of the Nyquist slot, is never read. A lone last
     slot (an odd count of slots) loads as the half rows (0, 2) and (1, 3),
     one vector each;
   - the store edge transposes four sample vectors back into four row
     blocks through the forward's load network (its own inverse); R = 4m + 2
     leaves its last two samples as per-row halves. An odd radix stores its
     last samples again with the ones before them, as a whole unit that
     ends at the row's last sample: a block of four at 256 bits, and a pair
     in the two-row tail and past the last block of eight at 512 bits. The
     samples stored twice get the same values.
   count rows, at least one: four per wide iteration, then two at VEX-128;
   a lone last row runs in both lanes on its own row. In place or out of
   place, as the forward (zin == zout, OLs = 2 Ls: a row's samples over
   its own bins): every iteration loads its rows' bins before it stores,
   no iteration reads a row another wrote, the planes not __restrict__.
   ═══════════════════════════════════════════════════════════════ *)
let emit_rows_bwd ~(radix : int) ~(split : (int * int) option) ~(own : bool) ~(isa : Isa.t) ~(uarch : Uarch.t) : string =
  let vw = isa.Isa.vec_width in
  if vw <> 4 && vw <> 8 then failwith "real_il: r2zr is emitted for the 256- and 512-bit ISAs only";
  if radix < 4 then failwith "real_il: r2zr needs a radix >= 4";
  rows_split_check radix split;
  let tag = rows_tag split in
  (* the vectors that pass 1 parks in S[] *)
  let slots = ref 0 in
  let h = radix / 2 in
  let ctx =
    make_ctx
      ~tw_group:false
      ~tw_log3:false
      ~tw_pre:false
      ~tw_gen2:false
      ~colstride:false
      ~st_turn:false
      ~st_turn_gs:false
      ~tangent:false
      ~rotfma:(rotfma_default ~isa_name:isa.Isa.name ~radix ~factored:false)
  in
  let tbl : consts = Hashtbl.create 16 in
  let emit_group ~(body : Buffer.t) ~(nisa : Isa.t) ~(label : string) : unit =
    reset ();
    let lanes = nisa.Isa.vec_width in
    let loads = ref [] in
    let ld (a : caddr) : t =
      let e = cload a in
      loads := (a, e) :: !loads;
      e
    in
    let name (e : t) = Printf.sprintf "z%d" e.tag in
    let line (s : string) = Buffer.add_string body (Printf.sprintf "        %s\n" s) in
    (* emits a block: the loads issued so far, the scheduled body of the roots, the stores *)
    let flush (lbl : string) roots st : unit =
    let assigns = List.mapi (fun i e -> Expr.Output (i, true), e) roots in
    let assigns =
      Cx_pipeline.prepare_codelet ~who:(Printf.sprintf "r%d_r2zr_bwd_%d" radix lanes) ~uarch assigns
    in
    (* the pipeline may hand back another node for a root (dedup_sub_pairs): a store names the root
       as it came back *)
    let back : (int, t) Hashtbl.t = Hashtbl.create 64 in
    List.iter2 (fun (o : t) ((_ : Expr.elem_ref), (nn : t)) -> Hashtbl.replace back o.tag nn) roots assigns;
    let root (e : t) : t =
      match Hashtbl.find_opt back e.tag with
      | Some nn -> nn
      | None -> e
    in
    let sch = C2c_il.cx_schedule uarch assigns in
    let rot_dead = rotfma_dead ~ctx ~roots:(List.map snd assigns) (List.map snd sch) in
    Buffer.add_string body (Printf.sprintf "        { /* %s */\n" lbl);
    List.iter
      (fun ((a : caddr), (e : t)) -> line (Isa.const_decl nisa (name e) (render_load nisa a)))
      (List.rev !loads);
    let seen : (int, unit) Hashtbl.t = Hashtbl.create 256 in
    List.iter
      (fun ((_ : Expr.elem_ref option), (e : t)) ->
         match e.node with
         | CIn _ | CLoad _ -> ()
         | _ ->
           if not (Hashtbl.mem seen e.tag || Hashtbl.mem rot_dead e.tag)
           then (
             Hashtbl.replace seen e.tag ();
             line (Isa.const_decl nisa (name e) (render ~ctx nisa tbl e))))
      sch;
    List.iter
      (fun (a, e, part) ->
         match part with
         | None -> line (render_store nisa a (name (root e)) ^ ";")
         | Some c -> line (render_store Isa.sse2 a (Isa.cx_part_pd nisa (name (root e)) c) ^ ";"))
      st;
    Buffer.add_string body "        }\n"
    in
    (* park the half spectra of pass 1 in S[], emit the pass, and load them back for pass 2 *)
    let park (lbl : string) (hss : Cx_real.hs array) : Cx_real.hs array =
      let slot = ref 0 in
      let pr = ref [] in
      let ps = ref [] in
      let shape =
        Array.map
          (fun (hh : Cx_real.hs) ->
             Array.map
               (fun ((re : t option), (im : t option)) ->
                  let one (v : t option) : int option =
                    match v with
                    | None -> None
                    | Some e ->
                      let i = !slot in
                      incr slot;
                      pr := e :: !pr;
                      ps := (ANamed ("S", lanes * i), e, None) :: !ps;
                      Some i
                  in
                  let a = one re in
                  let b = one im in
                  a, b)
               hh)
          hss
      in
      flush lbl (List.rev !pr) (List.rev !ps);
      if !slot > !slots then slots := !slot;
      reset ();
      loads := [];
      Array.map
        (fun sh ->
           Array.map
             (fun ((a : int option), (b : int option)) ->
                let one (v : int option) : t option =
                  match v with
                  | None -> None
                  | Some i -> Some (ld (ANamed ("S", lanes * i)))
                in
                let ra = one a in
                let rb = one b in
                ra, rb)
             sh)
        shape
    in
    (* the load edge: slot p's (re, im) vectors over the rows; the DC slot, and
       at an even radix the Nyquist slot, real *)
    let xs = Array.make (h + 1) (None, None) in
    let slot (p : int) (lo : t) (hi : t) : unit =
      let re = cunpack lo hi false in
      if p = 0 || (p = h && radix mod 2 = 0)
      then xs.(p) <- (Some re, None)
      else xs.(p) <- (Some re, Some (cunpack lo hi true))
    in
    if lanes = 8
    then (
      let p = ref 0 in
      while !p <= h do
        if !p + 3 <= h
        then (
          (* rows 0..7, slots (p .. p+3), a 512-bit load per row: the even rows' four vectors
             turn into the four slots' even-row vectors (two rounds of the lane deinterleave),
             the odd rows' likewise; a slot's unpacks then order the rows *)
          let l = Array.init 8 (fun r -> ld (AZinTurn (!p, r))) in
          let ev, _ = Cx_math.turn_transpose ~per:4 [| l.(0); l.(2); l.(4); l.(6) |]
          and od, _ = Cx_math.turn_transpose ~per:4 [| l.(1); l.(3); l.(5); l.(7) |] in
          for i = 0 to 3 do
            slot (!p + i) ev.(i) od.(i)
          done;
          p := !p + 4)
        else (
          (* a slot past the last whole quad: the even rows' 128-bit slots in one vector, the
             odd rows' in another *)
          let ulo = ld (AZinTurnQ (!p, 0))
          and uhi = ld (AZinTurnQ (!p, 1)) in
          slot !p ulo uhi;
          p := !p + 1)
      done)
    else if lanes = 4
    then (
      let p = ref 0 in
      while !p <= h do
        if !p + 1 <= h
        then (
          (* rows 0..3, slots (p, p+1): a lane turn per row pair *)
          let l = Array.init 4 (fun r -> ld (AZinTurn (!p, r))) in
          let ulo = cturn l.(0) l.(2) false
          and uhi = cturn l.(1) l.(3) false
          and vlo = cturn l.(0) l.(2) true
          and vhi = cturn l.(1) l.(3) true in
          slot !p ulo uhi;
          slot (!p + 1) vlo vhi;
          p := !p + 2)
        else (
          (* the lone last slot: the half rows (0, 2) and (1, 3) *)
          let ulo = ld (AZinTurnH (!p, 0))
          and uhi = ld (AZinTurnH (!p, 1)) in
          slot !p ulo uhi;
          p := !p + 1)
      done)
    else
      (* VEX-128: two rows (the driver's cursors x0, x1); slot p of each row as one load *)
      for p = 0 to h do
        let l0 = ld (ANamed ("x0", 2 * p))
        and l1 = ld (ANamed ("x1", 2 * p)) in
        slot p l0 l1
      done;
    let x =
      match split with
      | None -> Cx_real.irdft radix xs
      | Some (m, p) ->
        let sub = park (label ^ ", pass 1") (Cx_real.rsplit_inv m p xs) in
        let xr = Array.map (fun hh -> Cx_real.irdft p hh) sub in
        Array.init radix (fun n -> xr.(n mod m).(n / m))
    in
    (* the store edge: the sample vectors back into row blocks *)
    let roots = ref []
    and st = ref [] in
    if lanes = 8
    then (
      (* blocks of eight samples: a sample pair's two unpacks hold the even and the odd rows'
         pairs; the four pairs' even unpacks turn into the four even rows' vectors, the odd
         ones likewise: one 512-bit store per row. The sample pairs past the last whole block
         leave as per-row quarters. *)
      let off = ref 0 in
      while !off + 8 <= radix do
        let lo = Array.init 4 (fun m -> cunpack x.(!off + (2 * m)) x.(!off + (2 * m) + 1) false)
        and hi = Array.init 4 (fun m -> cunpack x.(!off + (2 * m)) x.(!off + (2 * m) + 1) true) in
        let ev, _ = Cx_math.turn_transpose ~per:4 lo
        and od, _ = Cx_math.turn_transpose ~per:4 hi in
        for j = 0 to 3 do
          roots := od.(j) :: ev.(j) :: !roots;
          st := (AXoutRow ((2 * j) + 1, !off), od.(j), None) :: (AXoutRow (2 * j, !off), ev.(j), None) :: !st
        done;
        off := !off + 8
      done;
      let pair (o : int) : unit =
        let u0 = cunpack x.(o) x.(o + 1) false
        and u1 = cunpack x.(o) x.(o + 1) true in
        roots := u1 :: u0 :: !roots;
        for j = 0 to 3 do
          st := (AXoutRow ((2 * j) + 1, o), u1, Some j) :: (AXoutRow (2 * j, o), u0, Some j) :: !st
        done
      in
      while !off + 1 < radix do
        pair !off;
        off := !off + 2
      done;
      (* an odd radix: its last sample with the one before it, stored again *)
      if !off < radix then pair (radix - 2))
    else if lanes = 4
    then (
      let block (off : int) : unit =
        let u0 = cunpack x.(off) x.(off + 1) false
        and u1 = cunpack x.(off) x.(off + 1) true
        and u2 = cunpack x.(off + 2) x.(off + 3) false
        and u3 = cunpack x.(off + 2) x.(off + 3) true in
        List.iter
          (fun (r, e) ->
             roots := e :: !roots;
             st := (AXoutRow (r, off), e, None) :: !st)
          [ 0, cturn u0 u2 false; 1, cturn u1 u3 false; 2, cturn u0 u2 true; 3, cturn u1 u3 true ]
      in
      for b = 0 to (radix / 4) - 1 do
        block (4 * b)
      done;
      if radix mod 2 = 1
      then
        (* an odd radix: its last samples with the ones before them, a block stored again *)
        block (radix - 4)
      else if radix mod 4 <> 0
      then (
        (* the last two samples: two unpacks, four per-row halves *)
        let off = radix - 2 in
        let u0 = cunpack x.(off) x.(off + 1) false
        and u1 = cunpack x.(off) x.(off + 1) true in
        roots := u1 :: u0 :: !roots;
        st := (AXoutRow (0, off), u0, Some 0) :: (AXoutRow (2, off), u0, Some 1)
              :: (AXoutRow (1, off), u1, Some 0) :: (AXoutRow (3, off), u1, Some 1) :: !st))
    else (
      (* VEX-128: two rows, a sample pair per store; unpacklo = the cursor y0's, unpackhi = y1's *)
      let pair (off : int) : unit =
        let u0 = cunpack x.(off) x.(off + 1) false
        and u1 = cunpack x.(off) x.(off + 1) true in
        roots := u1 :: u0 :: !roots;
        st := (ANamed ("y1", off), u1, None) :: (ANamed ("y0", off), u0, None) :: !st
      in
      for b = 0 to h - 1 do
        pair (2 * b)
      done;
      (* an odd radix: its last sample with the one before it, stored again *)
      if radix mod 2 = 1 then pair (radix - 2));
    flush (if split = None then label else label ^ ", pass 2") (List.rev !roots) (List.rev !st)
  in
  (* THE ARMS: the wide iteration (4 rows at 256 bits, 8 at 512), at 512 bits four rows at 256
     bits when count leaves them, then two rows at VEX-128 *)
  let wide8 = vw = 8 in
  let body_w = Buffer.create 8192 in
  let body_y = Buffer.create 4096 in
  let body_n = Buffer.create 4096 in
  emit_group ~body:body_w ~nisa:isa ~label:(if wide8 then "eight rows" else "four rows");
  if wide8 then emit_group ~body:body_y ~nisa:Isa.avx2 ~label:"four rows at 256 bits";
  emit_group ~body:body_n ~nisa:Isa.sse2 ~label:"two rows at VEX-128";
  let buf = Buffer.create 16384 in
  Kernel_header.main_body
    ~what:(Printf.sprintf "one iteration of the main loop: %d rows" vw)
    (Buffer.contents body_w);
  Buffer.add_string
    buf
    (Kernel_header.make
       ~isa
       ~symbol:(Printf.sprintf "radix%d_z_r2zr%s_bwd_%s" radix tag isa.Isa.name)
       ~title:
         (Printf.sprintf
            "the backward DFT from a half spectrum to %d real points, of each row of a batch"
            radix)
       ([ (if radix mod 2 = 0
          then
            Printf.sprintf
              "Each of `count` rows is one whole real transform. The bins 0..%d of row k are \
               zin[2*(k*Ls + p)], and its %d real values go to zout[k*OLs + j], j = 0..%d. The \
               arithmetic is real throughout, and the imaginary parts of the bins 0 and %d are \
               never read. Not normalized: forward and then backward gives %d times the input. A \
               lane is a row. In place is legal, with zout = zin and OLs = 2*Ls."
              h
              radix
              (radix - 1)
              h
              radix
          else
            Printf.sprintf
              "Each of `count` rows is one whole real transform. The bins 0..%d of row k are \
               zin[2*(k*Ls + p)], and its %d real values go to zout[k*OLs + j], j = 0..%d. The \
               arithmetic is real throughout, and the imaginary part of the bin 0 is never read. \
               Not normalized: forward and then backward gives %d times the input. A lane is a \
               row. In place is legal, with zout = zin and OLs = 2*Ls."
              h
              radix
              (radix - 1)
              radix)
       ; "No twiddle table: tw_re, tw_im, Gs and OGs are not used."
       ; Printf.sprintf
           "Any count of at least 1. The main loop takes %d rows for each iteration%s; the rows \
            that are left run two at a time in 128-bit vectors, and a single last row runs in \
            both lanes."
           vw
           (if wide8 then ", then four at 256 bits" else "")
       ]
        @ (match split with
          | None -> []
          | Some (m, p) ->
            [ Printf.sprintf
                "In two passes, %d x %d: pass 1 turns the bins of the row into the half spectra of its %d \
                 sequences of %d samples, one for each residue modulo %d, and parks them in the array \
                 S[] of the function; pass 2 runs their %d backward transforms of %d points, and stores. \
                 The transform in one piece holds more values at once than the registers take."
                m
                p
                m
                p
                m
                m
                p
            ])
        @ if own then [ own_rows_doc vw ] else []));
  Buffer.add_string buf "#include <immintrin.h>\n#include <stddef.h>\n\n";
  Buffer.add_string buf (emit_const_decls isa tbl);
  Buffer.add_string buf "\n";
  Buffer.add_string
    buf
    (Abi.z11_signature
       ~alias_tolerant:true   (* in place: zin == zout (see the header above) *)
       ~symbol:(Printf.sprintf "radix%d_z_r2zr%s_bwd_%s" radix tag isa.Isa.name)
       ~target_attr:(Isa.cx_target_attr isa ^ if own then ",prfchw" else "")
       ());
  Buffer.add_string buf "    (void)zin_unused; (void)zout_unused; (void)tw_re; (void)tw_im; (void)Gs; (void)OGs;\n";
  Buffer.add_string buf "    size_t k = 0;\n";
  if split <> None
  then
    Buffer.add_string
      buf
      (Printf.sprintf "    double S[%d];  /* the half spectra between the two passes */\n" (!slots * vw));
  Buffer.add_string buf (Printf.sprintf "    for (; k + %d <= count; k += %d) {\n" vw vw);
  if own then Buffer.add_string buf (own_rows ~vw ~first:"&zout[((size_t)k + r)*OLs]" ~reals:radix);
  Buffer.add_buffer buf body_w;
  Buffer.add_string buf "    }\n";
  if wide8
  then (
    Buffer.add_string buf "    if (k + 4 <= count) {  /* four rows at 256 bits */\n";
    Buffer.add_buffer buf body_y;
    Buffer.add_string buf "        k += 4;\n";
    Buffer.add_string buf "    }\n");
  Buffer.add_string buf "    while (k < count) {  /* two rows at VEX-128 */\n";
  Buffer.add_string buf "        const size_t k1 = k + 1 < count ? k + 1 : k;  /* a lone last row: both lanes on it */\n";
  Buffer.add_string buf "        const double *x0 = &zin[2*((size_t)k*Ls)], *x1 = &zin[2*((size_t)k1*Ls)];\n";
  Buffer.add_string buf "        double *y0 = &zout[(size_t)k*OLs], *y1 = &zout[(size_t)k1*OLs];\n";
  Buffer.add_buffer buf body_n;
  Buffer.add_string buf "        k += 2;\n";
  Buffer.add_string buf "    }\n";
  Buffer.add_string buf "}\n";
  Buffer.contents buf
;;

let emit_rows ~(dir : dir) ~(radix : int) ~(split : (int * int) option) ~(own : bool) ~(isa : Isa.t) ~(uarch : Uarch.t) : string =
  match dir with
  | Fwd -> emit_rows_fwd ~radix ~split ~own ~isa ~uarch
  | Bwd -> emit_rows_bwd ~radix ~split ~own ~isa ~uarch
;;

(* ═══════════════════════════════════════════════════════════════
   THE REAL FLAT LEAF: r1c (2026-09-30; the real flat DIT's one kind)

   The flat DIT's first stage transforms across the most significant digit:
   R legs at stride D = N/R, count = D contiguous columns. On REAL input
   that stage is the real R-point DFT of each column (cx_real.ml) and its
   output is Hermitian in the digit p, so only p = 0..(R-1)/2 exist: digit 0
   is a REAL run of D (the same problem again, R times smaller) and every
   digit p >= 1 a COMPLEX run of D -- the state the c2c flat DIT is in after
   its own leaf, for that digit's block. R odd.

   fwd: legs zin[l*Ls + k] (real) -> digit 0 at zout[k] (real), digit p at
        zout[2p*OLs + 2k] (interleaved complex) = block p of the c2c flat
        plane at pitch OLs, so the c2c stages run on the digit blocks as
        they stand (the second half of block 0 is unused).
   bwd: the inverse, unnormalized (R times x).
   Four real columns per vector at 256 bits, eight at 512; the digit store
   interleaves (re, im) per column (two unpacks and two lane turns per
   digit; at 512 bits a second round of the turn). count is ANY: at 512
   bits a four-column step at 256 bits first, then a two-column step at
   VEX-128, then the last lone column (D is odd for an odd N). Out of
   place only (a digit's run interleaves into columns the walk has not
   read yet). tw_re, tw_im, Gs, OGs unused.
   ═══════════════════════════════════════════════════════════════ *)
let emit_rleaf ~(dir : dir) ~(radix : int) ~(isa : Isa.t) ~(uarch : Uarch.t) : string =
  let vw = isa.Isa.vec_width in
  if vw <> 4 && vw <> 8 then failwith "real_il: r1c is emitted for the 256- and 512-bit ISAs only";
  if radix < 3 || radix mod 2 <> 1 then failwith "real_il: r1c needs an odd radix >= 3";
  let h = radix / 2 in
  let ctx =
    make_ctx
      ~tw_group:false
      ~tw_log3:false
      ~tw_pre:false
      ~tw_gen2:false
      ~colstride:false
      ~st_turn:false
      ~st_turn_gs:false
      ~tangent:false
      ~rotfma:(rotfma_default ~isa_name:isa.Isa.name ~radix ~factored:false)
  in
  let tbl : consts = Hashtbl.create 16 in
  let dname = if dir = Fwd then "fwd" else "bwd" in
  (* one column group: `lanes` real columns (vw wide; 4 at 256 bits in a 512-bit
     kernel; 2 or 1 at VEX-128) *)
  let emit_group ~(body : Buffer.t) ~(nisa : Isa.t) ~(lanes : int) ~(label : string) : unit =
    reset ();
    let loads = ref [] in
    let ld (a : caddr) : t =
      let e = cload a in
      loads := (a, e) :: !loads;
      e
    in
    let name (e : t) = Printf.sprintf "z%d" e.tag in
    let line (s : string) = Buffer.add_string body (Printf.sprintf "        %s\n" s) in
    let assigns, stores =
      match dir with
      | Fwd ->
        let x = Array.init radix (fun l -> ld (if lanes = 1 then AZinReal l else AXinLeg l)) in
        let xs = Cx_real.rdft radix x in
        let d0 = Cx_real.get (fst xs.(0)) "r1c digit 0" in
        let roots = ref [ d0 ]
        and st = ref [ (if lanes = 1 then AZoutReal 0 else AXoutLeg 0), d0 ] in
        for d = 1 to h do
          let re = Cx_real.get (fst xs.(d)) "r1c re"
          and im = Cx_real.get (snd xs.(d)) "r1c im" in
          let ulo = cunpack re im false in
          if lanes = 8
          then (
            (* [c0 c2 c4 c6], [c1 c3 c5 c7] -> [c0 c4 c1 c5], [c2 c6 c3 c7] -> [c0..c3], [c4..c7] *)
            let uhi = cunpack re im true in
            let t0 = cturn ulo uhi false
            and t1 = cturn ulo uhi true in
            let u0 = cturn t0 t1 false
            and u1 = cturn t0 t1 true in
            roots := u1 :: u0 :: !roots;
            st := (ADigOut (d, 8), u1) :: (ADigOut (d, 0), u0) :: !st)
          else if lanes = 4
          then (
            let uhi = cunpack re im true in
            let t0 = cturn ulo uhi false
            and t1 = cturn ulo uhi true in
            roots := t1 :: t0 :: !roots;
            st := (ADigOut (d, 4), t1) :: (ADigOut (d, 0), t0) :: !st)
          else if lanes = 2
          then (
            let uhi = cunpack re im true in
            roots := uhi :: ulo :: !roots;
            st := (ADigOut (d, 2), uhi) :: (ADigOut (d, 0), ulo) :: !st)
          else (
            roots := ulo :: !roots;
            st := (ADigOut (d, 0), ulo) :: !st)
        done;
        let roots = List.rev !roots
        and st = List.rev !st in
        ( List.mapi (fun i e -> Expr.Output (i, true), e) roots
        , fun () -> List.iter (fun (a, e) -> line (render_store nisa a (name e) ^ ";")) st )
      | Bwd ->
        let xs = Array.make (h + 1) (None, None) in
        xs.(0) <- Some (ld (if lanes = 1 then AZinReal 0 else AXinLeg 0)), None;
        for d = 1 to h do
          let re, im =
            if lanes = 4 || lanes = 8
            then (
              let l0 = ld (ADigIn (d, 0))
              and l1 = ld (ADigIn (d, lanes)) in
              let z0 = cturn l0 l1 false
              and z1 = cturn l0 l1 true in
              cunpack z0 z1 false, cunpack z0 z1 true)
            else if lanes = 2
            then (
              let l0 = ld (ADigIn (d, 0))
              and l1 = ld (ADigIn (d, 2)) in
              cunpack l0 l1 false, cunpack l0 l1 true)
            else (
              let l0 = ld (ADigIn (d, 0)) in
              l0, cunpack l0 l0 true)
          in
          xs.(d) <- Some re, Some im
        done;
        let out = Cx_real.irdft radix xs in
        ( Array.to_list (Array.mapi (fun i e -> Expr.Output (i, true), e) out)
        , fun () ->
            Array.iteri
              (fun j (e : t) ->
                 line (render_store nisa (if lanes = 1 then AZoutReal j else AXoutLeg j) (name e) ^ ";"))
              out )
    in
    let assigns =
      Cx_pipeline.prepare_codelet
        ~who:(Printf.sprintf "r%d_r1c_%s_%d" radix dname lanes)
        ~uarch
        assigns
    in
    let sch = C2c_il.cx_schedule uarch assigns in
    let rot_dead = rotfma_dead ~ctx ~roots:(List.map snd assigns) (List.map snd sch) in
    Buffer.add_string body (Printf.sprintf "        { /* %s */\n" label);
    List.iter
      (fun ((a : caddr), (e : t)) -> line (Isa.const_decl nisa (name e) (render_load nisa a)))
      (List.rev !loads);
    let seen : (int, unit) Hashtbl.t = Hashtbl.create 256 in
    List.iter
      (fun ((_ : Expr.elem_ref option), (e : t)) ->
         match e.node with
         | CIn _ | CLoad _ -> ()
         | _ ->
           if not (Hashtbl.mem seen e.tag || Hashtbl.mem rot_dead e.tag)
           then (
             Hashtbl.replace seen e.tag ();
             line (Isa.const_decl nisa (name e) (render ~ctx nisa tbl e))))
      sch;
    stores ();
    Buffer.add_string body "        }\n"
  in
  let body_w = Buffer.create 8192 in
  let body_y = Buffer.create 8192 in
  let body_n = Buffer.create 4096 in
  let body_1 = Buffer.create 4096 in
  emit_group ~body:body_w ~nisa:isa ~lanes:vw ~label:(if vw = 8 then "eight real columns" else "four real columns");
  if vw = 8 then emit_group ~body:body_y ~nisa:Isa.avx2 ~lanes:4 ~label:"four columns at 256 bits";
  emit_group ~body:body_n ~nisa:Isa.sse2 ~lanes:2 ~label:"two columns at VEX-128";
  emit_group ~body:body_1 ~nisa:Isa.sse2 ~lanes:1 ~label:"the last lone column";
  let buf = Buffer.create 16384 in
  Kernel_header.main_body
    ~what:(Printf.sprintf "one iteration of the main loop: %d real columns" vw)
    (Buffer.contents body_w);
  Buffer.add_string
    buf
    (Kernel_header.make
       ~isa
       ~symbol:(Printf.sprintf "radix%d_z_r1c_%s_%s" radix dname isa.Isa.name)
       ~title:
         (if dir = Fwd
          then
            Printf.sprintf
              "the first stage, of radix %d, of a real flat chain: the forward DFT of %d real \
               points down each column"
              radix
              radix
          else
            Printf.sprintf
              "the last backward stage, of radix %d, of a real flat chain: back to %d real \
               points down each column"
              radix
              radix)
       [ (if dir = Fwd
          then
            Printf.sprintf
              "For each of `count` adjacent columns k: the forward DFT of the %d real values \
               zin[l*Ls + k], l = 0..%d, in real arithmetic. The output of a real input repeats \
               itself, so only the outputs 0..%d exist. Output 0 is real, and goes to zout[k]. \
               Output p, for p = 1..%d, is complex, and goes to zout[2*p*OLs + 2*k]: block p of \
               the plane of the complex flat chain, whose stages then run on these blocks as \
               they stand. The second half of block 0 is not used."
              radix
              (radix - 1)
              h
              h
          else
            Printf.sprintf
              "For each of `count` adjacent columns k: the input is output 0 of the forward \
               stage, real, at zin[k], and its outputs p = 1..%d, complex, at zin[2*p*Ls + 2*k]. \
               The backward real DFT gives the %d real values zout[l*OLs + k], l = 0..%d. Not \
               normalized: forward and then backward gives %d times the input."
              h
              radix
              (radix - 1)
              radix)
       ; "Out of place only: the outputs of a block land on columns that the loop has not read \
          yet. No twiddle table: tw_re, tw_im, Gs and OGs are not used."
       ; Printf.sprintf
           "Any count. The main loop takes %d columns for each iteration%s; then two in 128-bit \
            vectors, and then a single last column."
           vw
           (if vw = 8 then ", then four at 256 bits" else "")
       ]);
  Buffer.add_string buf "#include <immintrin.h>\n#include <stddef.h>\n\n";
  Buffer.add_string buf (emit_const_decls isa tbl);
  Buffer.add_string buf "\n";
  Buffer.add_string
    buf
    (Abi.z11_signature
       ~alias_tolerant:false
       ~symbol:(Printf.sprintf "radix%d_z_r1c_%s_%s" radix dname isa.Isa.name)
       ~target_attr:(Isa.cx_target_attr isa)
       ());
  Buffer.add_string buf "    (void)zin_unused; (void)zout_unused; (void)tw_re; (void)tw_im; (void)Gs; (void)OGs;\n";
  Buffer.add_string buf "    size_t k = 0;\n";
  Buffer.add_string buf (Printf.sprintf "    for (; k + %d <= count; k += %d) {\n" vw vw);
  Buffer.add_buffer buf body_w;
  Buffer.add_string buf "    }\n";
  if vw = 8
  then (
    Buffer.add_string buf "    if (k + 4 <= count) {  /* four columns at 256 bits */\n";
    Buffer.add_buffer buf body_y;
    Buffer.add_string buf "        k += 4;\n";
    Buffer.add_string buf "    }\n");
  Buffer.add_string buf "    if (k + 2 <= count) {  /* two columns at VEX-128 */\n";
  Buffer.add_buffer buf body_n;
  Buffer.add_string buf "        k += 2;\n";
  Buffer.add_string buf "    }\n";
  Buffer.add_string buf "    if (k < count) {  /* the last lone column */\n";
  Buffer.add_buffer buf body_1;
  Buffer.add_string buf "    }\n";
  Buffer.add_string buf "}\n";
  Buffer.contents buf
;;

let emit ?(split : (int * int) option) ?(own = false) ~(kind : kind) ~(dir : dir) ~(radix : int) ~(isa : Isa.t) ~(uarch : Uarch.t) () : string =
  if split <> None && kind <> R2zr then failwith "real_il: a split (--cil-split) is the rows kind's (r2zr) only";
  if own && kind <> R2zr then failwith "real_il: the request for the rows (--cil-own) is the rows kind's (r2zr) only";
  if Isa.is_f32 isa
  then
    failwith
      (Printf.sprintf "real_il: the real interleaved kinds have no FP32 form (target %s)" isa.Isa.name);
  if isa.Isa.vec_width <> 4 && isa.Isa.vec_width <> 8
  then failwith "real_il: the real kinds are emitted for the 256- and 512-bit ISAs only";
  match kind with
  | T2h -> emit_top ~untangle:true ~dir ~radix ~isa ~uarch
  | T2m -> emit_top ~untangle:false ~dir ~radix ~isa ~uarch
  | R2z -> emit_leaf ~dir ~radix ~isa ~uarch
  | R1c -> emit_rleaf ~dir ~radix ~isa ~uarch
  | R2zr -> emit_rows ~dir ~radix ~split ~own ~isa ~uarch
;;
