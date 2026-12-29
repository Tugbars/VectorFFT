# How comments are written in VectorFFT

A comment in this code is documentation. Its reader knows C and the FFT and has never seen this
library: someone who wants to learn how it works, to fix it, or to add to it. Every comment in
the source follows this page. The comments are in Doxygen's format, so the same text reads in
the source and in generated pages.

## 1. What a comment says

- **Why, as a fact.** This comes first. The reason for a function to exist, for an order of
  steps, for a choice a reader cannot see, stated as a fact about the machine, the mathematics
  or the C language: "the kernels read their input while they write their output, so the two
  buffers must not overlap".
- **What the next editor must keep.** An invariant, an include order that matters, a buffer that
  must stay aligned, a function that must not allocate.
- **What the thing is.** One line is enough where the name and the signature say the rest.

## 2. What a comment never says

| Never | Write instead |
| --- | --- |
| who decided something, or when | the reason itself |
| what the code used to do, or what was removed ("no longer", "was retired", "now") | what the code does |
| the label of the work that produced it: a step, an item, a trial, a phase | nothing |
| a timing from one run on one machine | the direction and its cause: "the checks cost more than the kernel of a short transform" |
| a file that is not in the repository, or a path on one machine | a file in the repository, by its path |
| a nickname that is not defined | the code's own name, or a term of section 4 |

A number stays where it is part of the design: a threshold, a buffer size, a table length.
Measured results belong in `docs/performance/`.

## 3. Form

**A file** opens with a `@file` block. Its brief says what the file is. Its body says why the
file is built as it is, lists what is in it in reading order, and says where it sits: who
includes it, and any order that matters.

```c
/*!
 * @file il_create.h
 * @brief Create for the interleaved layout: each request goes to the create of its kind.
 *
 * Why this file is only a switch. Each kind of plan has a create of its own, in its own
 * file, which knows nothing of the others. ...
 *
 * Where it sits: vfft.c includes this file after the creates it names.
 */
```

**A function** gets a block when its name and signature do not say everything. The brief says
what it does, in one line. The body says why: why the function exists, why it does its steps
in that order, what would go wrong otherwise. Then come the parameters and the return value.
Name every parameter or none.

```c
/*!
 * @brief Runs one transform of a contiguous batch.
 *
 * It calls the executor of the inner plan directly. The batch call was checked once, at the
 * public entry; sending every transform through those checks again would cost more than the
 * kernel of a short transform.
 *
 * @param in   the plan of one transform
 * @param dir  the direction
 * @param s    this transform's block of the source
 * @param d    this transform's block of the destination
 */
```

**Several functions of one kind** share a group, which says once what holds for all of them.
Each member then needs one line.

```c
/*!
 * @name The executors of 1D complex plans
 *
 * One function for each engine, so that the engine is chosen once, at create. ...
 * @{
 */
//! The pair.
static int _k1x_il2p(...)
...
//! @}
```

**A table or a diagram** inside a block stands between `@verbatim` and `@endverbatim`, so that
Doxygen keeps its columns.

**One line or several, and which marker.**

| Where the comment stands | Form |
| --- | --- |
| one line, alone, above what it describes | `//! text` |
| several lines above a function, a type or a file | `/*! ... */`, each further line starting with ` * ` |
| several lines inside a function | `/* ... */` |
| after code, inside a function | `//! text` |
| after a declaration: a struct field, a variable, a `#define` | `//!< text` (Doxygen reads it as describing what stands before it) |
| on an `#include`, `#if` or `#endif` line, or alone above one | `// text` (a directive is not documented) |

```c
    //! The plan's layout picks one side.
    if (h->layout == (int)VFI_LAYOUT_IL)

    /* An out-of-place real plan called with one buffer. Its kernels read their input while
     * they write their output, so they cannot run with out == in. */
    if (h->alias_scr && dre == sre)

    vfft_destroy(h->il2d_row);           //! its row plan
    vfft_aligned_free(h->il2d_orbuf);    //! the row pair buffer of an odd N2
```

**Where it stands.** A comment stands on lines of its own above what it describes, indented
like it: above the `if`, not after its brace. A short note on one line of code may follow the
code on that line. Notes that stand together start in the same column: the notes of one struct
or enum, and inside a function the notes at most four lines apart. A note too long for its line
moves above the line. A comment on its own line is a sentence with a full stop; a note after
code is a phrase without one.

**Never `//` in a macro that continues over lines:** the backslash at the end of the line would
pull the next line into the comment. Use `/* ... */` there.

**Language.** Plain words, present tense, active voice, whole sentences. Sentence case: no
capitals for emphasis, no symbols as markers. ASCII, apart from names of people. A comment on
lines of its own wraps at 100 columns; no line passes 120.

**Names.** Code is named by its own name, exactly spelled: `k1_go`, `_vfft_execute_full`,
`VFFT_INPLACE`. A file is named by its path from `src/core/`: `il/il_execute.h`.

## 4. Terms

The terms of the user guide keep their meaning in the source: plan, create, execute, wisdom,
store, refusal, natural order, half spectrum, lane-major, pitch. The source adds the terms of
this table. A term joins the table when the first file that needs it is written.

| Term | Meaning |
| --- | --- |
| kernel | a generated function that computes one small DFT, or one pass of a larger one, on vectors of the CPU's width |
| layout | how a complex array is stored: interleaved (`re, im` pairs in one array) or split (one array of `re`, one of `im`) |
| engine | one way of computing a whole 1D transform; each has its own file and its own plan type. The 1D complex engines: the one-kernel transform, the pair, the three-stage chain, the flat chain, ZTURN-T, ZCP, FCP, the four-step, the prime engine |
| row (of wisdom) | one record of the wisdom store: a configuration and the choices measured for it |
| race | a timed comparison of candidate plans, run by a create that finds no row |
| bank | to record the winner of a race in the wisdom store |
| replay | to build a plan from a stored row, with nothing timed |
| executor | a function that create stores in a plan and that runs the plan's whole transform |
| fast path | an execute call that reaches the executor after a few compares |
| general path | an execute call that is checked in full and then dispatched by the kind of plan |
| child plan | a plan that another plan owns and runs: the row plan of a 2D plan, the inner plan of a batch |
| clone | a copy of a child plan for one worker thread |
| threaded form | the way one plan uses several threads; a plan that has none runs serially |

## 5. What a comment pass may change

Comments only. A message that the library prints is behaviour: it changes in a commit of its
own, listed for review. After a comment pass the compiled library is the same as before it:
compile the translation unit before and after, and compare the two objects.

## 6. Generated files

The generator in `src/dag-fft-compiler/` writes every kernel file, its header comment included.
A kernel file is never edited by hand: change the generator and generate the file again. The
header of a kernel states what the kernel computes, how it addresses its buffers, the figures
of its code (operations, register width, values alive at once, spills under the reference
compiler) and the generator command that made it.
