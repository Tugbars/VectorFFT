# How comments are written in VectorFFT

A comment in this code is documentation. Its reader knows C and the FFT and has never seen this
library: someone who wants to learn how it works, to fix it, or to add to it. Every comment in
the source follows this page.

## 1. What a comment says

- **What the thing is.** A file says what it holds and where it sits in the library. A function
  says what it does, what it takes, what it returns and what it leaves behind.
- **What the next editor must keep.** An invariant, an include order that matters, a buffer that
  must stay aligned, a function that must not allocate.
- **Why, as a fact.** The reason for a choice a reader cannot see, stated as a fact about the
  machine, the mathematics or the C language: "the kernels read their input while they write
  their output, so the two buffers must not overlap".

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

**A file** opens with one comment:

```c
/* name.h - what the file is, in one line.
 *
 * What is here: the functions or tables, in the order a reader should take them.
 * Where it sits: who includes it, what it needs before it, any order that matters.
 * A file that wires parts together adds the path of a call through it.
 */
```

**A function** gets a comment when its name and signature do not say everything. The first
sentence says what it does. Then: what the caller must guarantee, what comes back, and what the
function never does (allocate, take a lock, write to the caller's input). The reason for its
shape comes last.

**Inside a function**, comment the lines whose reason a reader cannot see: the reason, in a
sentence.

**One line or several.** A comment of one line is written `//! text`. A comment of several
lines is a `/* ... */` block, each further line starting with ` * ` under the first.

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
code on that line; the notes of one function all start in the same column. A note too long for
its line moves above the line. A comment on its own line is a sentence with a full stop; a note
after code is a phrase without one.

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
| executor | a function that create stores in a plan and that runs the plan's whole transform |
| fast path | an execute call that reaches the executor after a few compares |
| general path | an execute call that is checked in full and then dispatched by the kind of plan |
| child plan | a plan that another plan owns and runs: the row plan of a 2D plan, the inner plan of a batch |
| clone | a copy of a child plan for one worker thread |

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
