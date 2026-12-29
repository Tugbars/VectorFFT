(* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın *)
(* zcp_orders.ml - the order of the statements in the kernels of ZCP.
 *
 * An order is a table from a position in the text to the operation written there, an
 * index into the kernel's list of operations without its loads (Zcp_ir). GCC keeps the
 * order (Zcp_ir.keep_order), so it decides which operations stand ready in the core's
 * window at one time, and how many values are alive at once.
 *
 * The tables were found by a search: move and exchange operations at random, compile,
 * time the loop on an i9-14900KF, keep what is not slower, and lower the tolerance step
 * by step. When the operations of a list change, take its entries out of both tables
 * here by hand: the kernel is then written in the order in which the list was built, until
 * there is a new search. An entry of another length stops the generator, but one of the
 * same length is used unseen.
 *
 * The orders of the functions of 8, 16 and 512 points stand beside their lists, in
 * zcp_short.ml. *)

[@@@ocamlformat "disable"] (* it would write one number a line *)

(* in an order's name, 4 and 8 are the radix *)
let table : (string * int array) list =
  [ "mid4", [|
      10; 3; 0; 8; 42; 2; 43; 9; 40; 1; 41; 11; 14; 6; 5; 7; 22; 13; 15; 4; 23; 31; 20; 30; 12;
      18; 19; 16; 44; 29; 34; 17; 35; 28; 25; 21; 24; 46; 32; 39; 33; 38; 37; 45; 51; 47; 27; 26;
      36; 50; 61; 60; 48; 49; 56; 54; 52; 57; 55; 63; 62; 58; 53; 59; |]
  ; "mid8", [|
      8; 11; 0; 3; 38; 15; 10; 9; 14; 2; 7; 1; 13; 39; 36; 4; 12; 6; 5; 23; 29; 18; 16; 21; 31;
      17; 22; 30; 28; 20; 19; 37; 42; 33; 34; 40; 32; 35; 44; 46; 24; 41; 43; 27; 25; 26; 54; 52;
      70; 49; 45; 47; 51; 53; 55; 63; 71; 50; 68; 69; 65; 66; 79; 59; 67; 64; 48; 58; 62; 78; 56;
      80; 81; 61; 82; 83; 57; 74; 75; 73; 60; 72; 77; 76; |]
  ; "last4", [|
      8; 9; 2; 10; 11; 1; 3; 0; 4; 5; 16; 6; 17; 7; 31; 13; 12; 18; 15; 30; 19; 14; 22; 27; 32;
      33; 26; 23; 25; 20; 21; 35; 34; 24; 37; 36; 29; 28; |]
  ; "last8", [|
      2; 10; 11; 9; 38; 3; 14; 8; 1; 5; 0; 12; 7; 6; 36; 4; 13; 22; 15; 18; 21; 20; 23; 26; 29;
      19; 24; 30; 16; 28; 39; 31; 37; 33; 45; 34; 17; 35; 32; 44; 55; 56; 54; 41; 75; 77; 74; 40;
      57; 42; 43; 51; 50; 53; 52; 76; 66; 68; 47; 70; 49; 79; 46; 71; 67; 25; 27; 61; 69; 72; 58;
      73; 59; 83; 48; 60; 87; 82; 84; 85; 78; 80; 81; 62; 63; 86; 94; 96; 65; 64; 95; 97; 91; 88;
      89; 93; 90; 92; |]
  ; "first4_1", [|
      28; 18; 10; 1; 2; 19; 9; 20; 27; 11; 12; 13; 21; 29; 0; 30; 14; 3; 4; 15; 17; 16; 22; 6;
      23; 25; 31; 24; 26; 5; 33; 7; 32; 8; 34; 35; |]
  ; "first4_2", [|
      55; 18; 28; 29; 19; 46; 20; 21; 47; 1; 45; 27; 64; 0; 22; 49; 23; 24; 56; 48; 30; 25; 36;
      37; 50; 2; 26; 38; 40; 39; 9; 51; 42; 52; 10; 31; 4; 33; 53; 41; 44; 3; 54; 57; 65; 11; 12;
      13; 58; 63; 43; 6; 66; 5; 8; 67; 7; 60; 59; 69; 62; 14; 61; 35; 32; 34; 68; 71; 70; 15; 17;
      16; |]
  ; "first8_1", [|
      55; 3; 0; 2; 53; 1; 54; 59; 7; 8; 4; 28; 56; 60; 61; 62; 63; 10; 52; 58; 57; 11; 9; 64; 14;
      15; 66; 67; 65; 69; 27; 5; 74; 6; 12; 76; 13; 17; 75; 68; 29; 33; 35; 30; 34; 26; 24; 72;
      77; 22; 25; 81; 40; 41; 36; 70; 23; 16; 80; 73; 31; 18; 32; 37; 39; 85; 20; 86; 87; 43; 42;
      92; 38; 93; 71; 79; 82; 78; 88; 44; 50; 84; 89; 95; 83; 48; 51; 49; 21; 91; 102; 19; 100;
      101; 46; 94; 103; 47; 45; 90; 96; 98; 97; 99; |]
  ; "first8_2", [|
      107; 55; 159; 78; 104; 105; 2; 184; 157; 106; 111; 108; 112; 3; 7; 114; 109; 133; 137; 156;
      113; 27; 110; 118; 119; 121; 115; 132; 139; 120; 29; 117; 163; 1; 128; 126; 116; 33; 8; 79;
      138; 129; 127; 140; 10; 141; 158; 52; 28; 53; 9; 82; 11; 56; 14; 30; 26; 58; 15; 131; 35;
      80; 32; 0; 4; 6; 5; 57; 34; 81; 31; 85; 13; 134; 17; 12; 59; 24; 25; 22; 54; 60; 86; 23;
      16; 87; 61; 66; 62; 63; 18; 92; 20; 21; 83; 19; 84; 88; 89; 93; 67; 69; 91; 95; 102; 100;
      90; 101; 185; 64; 189; 68; 40; 41; 191; 196; 72; 70; 103; 190; 73; 36; 71; 42; 94; 37; 38;
      44; 46; 197; 192; 130; 96; 193; 183; 98; 160; 45; 162; 47; 182; 99; 186; 187; 194; 188;
      198; 65; 199; 161; 200; 164; 202; 135; 195; 97; 165; 74; 76; 166; 201; 136; 167; 203; 169;
      170; 144; 171; 75; 145; 146; 147; 168; 142; 173; 77; 180; 181; 150; 172; 143; 122; 178;
      179; 151; 124; 39; 176; 148; 43; 206; 174; 154; 149; 48; 152; 153; 155; 177; 175; 204; 205;
      50; 207; 123; 125; 51; 49; |]
  ; "side4", [|
      0; 6; 2; 14; 7; 1; 5; 4; 8; 3; 15; 12; 11; 16; 23; 31; 10; 22; 13; 30; 21; 9; 18; 28; 20;
      19; 29; 24; 17; 25; 26; 27; |]
  ; "side8", [|
      9; 1; 6; 14; 8; 15; 7; 2; 13; 5; 21; 23; 0; 12; 4; 22; 19; 29; 3; 20; 31; 16; 18; 40; 42;
      11; 28; 17; 34; 32; 10; 27; 26; 30; 25; 24; 37; 45; 36; 39; 47; 35; 38; 53; 54; 52; 55; 81;
      80; 48; 68; 44; 33; 49; 69; 56; 73; 46; 62; 58; 50; 41; 57; 43; 51; 72; 59; 63; 64; 71; 70;
      67; 74; 65; 75; 77; 76; 60; 83; 66; 82; 78; 61; 79; |]
  ; "float_first8_1", [|
      7; 3; 2; 6; 5; 4; 12; 1; 15; 17; 16; 23; 14; 27; 28; 30; 13; 11; 24; 10; 0; 9; 20; 22; 29;
      8; 25; 26; 19; 36; 21; 18; 35; 37; 38; 31; 46; 51; 42; 48; 32; 33; 39; 47; 34; 45; 52; 49;
      40; 44; 43; 41; 54; 60; 57; 55; 53; 58; 50; 61; 62; 56; 59; |]
  ; "float_first8_2", [|
      5; 70; 78; 7; 68; 15; 16; 80; 3; 17; 4; 12; 6; 90; 23; 2; 0; 24; 1; 14; 79; 13; 10; 8; 26;
      25; 11; 18; 20; 27; 31; 47; 19; 9; 21; 67; 22; 28; 29; 30; 35; 36; 48; 32; 51; 34; 52; 33;
      38; 49; 41; 46; 53; 43; 50; 39; 37; 69; 42; 45; 44; 65; 54; 40; 55; 66; 58; 74; 63; 59;
      57; 73; 56; 64; 75; 91; 71; 77; 83; 61; 72; 93; 84; 85; 92; 76; 115; 60; 99; 82; 86; 98;
      87; 100; 62; 88; 114; 117; 81; 94; 103; 101; 116; 89; 95; 107; 96; 109; 111; 97; 108; 102;
      104; 105; 110; 112; 106; 118; 121; 119; 120; 113; 125; 122; 124; 123; |]
  ]
;;

(* The additions that are written as fused operations with a factor of one: where a kernel
   has more additions and shuffles than multiplications, some of them move to the ports of
   the multipliers. The indices are those of the orders. *)
let fused_additions : (string * int array) list =
  [ "mid4", [| 33; 47 |]
  ; "side4", [| 9; 10; 12; 13; 18; 19; 20; 21; 23 |]
  ; "side8", [| 17; 18; 19; 20; 21; 23; 24; 27; 28; 29; 30; 31; 32; 37; 39; 40; 42; 43; 46; 50; 52; 53; 55; 57; 62 |]
  ; "float_first8_1", [| 0; 1; 2; 3; 6; 7; 9; 11; 19 |]
  ]
;;

(* the order [name] of the list [ops]; None for a list without one *)
let find ?(table = table) (name : string) (ops : Zcp_ir.op list) : int array option =
  match List.assoc_opt name table with
  | None -> None
  | Some order ->
    let n = List.length (List.filter (fun o -> not (Zcp_ir.is_load o)) ops) in
    if Array.length order <> n
    then invalid_arg (Printf.sprintf "Zcp_orders: the order %s has %d entries, its list %d operations"
                        name (Array.length order) n);
    Some order
;;

(* [ops] with those additions as multiply-adds by the constant [one] *)
let with_fused_additions ?(fused = fused_additions) ~(one : string) ~(order : string) (ops : Zcp_ir.op list)
  : Zcp_ir.op list
  =
  match List.assoc_opt order fused with
  | None -> ops
  | Some chosen ->
    let position = ref (-1) in
    List.map
      (fun (o : Zcp_ir.op) ->
         if Zcp_ir.is_load o
         then o
         else (
           incr position;
           if not (Array.mem !position chosen)
           then o
           else (
             match o.kind, o.args with
             | Arith "add", [ a; b ] -> { o with kind = Arith "fmadd"; args = [ a; Const one; b ] }
             | Arith "sub", [ a; b ] -> { o with kind = Arith "fmsub"; args = [ a; Const one; b ] }
             | _ -> invalid_arg "Zcp_orders.with_fused_additions: not an addition")))
      ops
