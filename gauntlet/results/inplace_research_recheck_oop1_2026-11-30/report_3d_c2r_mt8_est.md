# gauntlet report (3D)

run: `inplace_research_recheck_oop1_2026-11-30`  contract: 3D c2r interleaved, natural, out of place, K=1_c2r_mt8_est  cells: 10 listed, 10 benched, comparator: MKL DFTI 3D (out of place)

control cell 64x64x64: 4 readings, 1.115..1.219

threaded plans that ran serial (engaged = 0 at both flips): 2: 9x10x10, 9x9x10


## every shape

```
       shape  N1 factors   route  served       ours ns     cmp ns       x   GFLOPS   rt err
      9x9x10  3^2          child  -                450       1784    3.85     43.5  9.6e-16
     9x10x10  3^2          child  -                464       1760    3.48     47.6  6.9e-16
   15x225x54  3.5          plane+child+strips -              47829      64038    1.13    166.5  1.8e-15
    21x18x18  3.7          plane+child+strips -               3983       6423    1.58     54.4  1.4e-15
   21x35x225  3.7          plane+child+strips -              45146      69396    1.46    158.8  1.6e-15
   21x225x35  3.7          plane+child+strips -              52146      73989    1.40    137.4  1.8e-15
    35x35x35  5.7          plane+child+strips -              15243      25973    1.53    108.2  1.2e-15
   75x10x210  3.5^2        plane+child+strips -              36892      58776    1.41    184.3  1.5e-15
   75x24x315  3.5^2        plane+child+strips -             144750     189025    1.27    187.2  1.7e-15
   75x210x10  3.5^2        plane+child+strips -              42860      70484    1.61    158.6  1.5e-15
```


## by route (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 plane+child+strips               8      0      0   1.13   1.44   1.61    1.42
 child                            2      0      0   3.48   3.66   3.85    3.66
 ALL                             10      0      0   1.27   1.50   3.85    1.71
```


## by column class (N1) (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 odd column                      10      0      0   1.27   1.50   3.85    1.71
 ALL                             10      0      0   1.27   1.50   3.85    1.71
```


## by size (points) (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 > 65536 points                   6      0      0   1.13   1.41   1.61    1.37
 257..1024                        2      0      0   3.48   3.66   3.85    3.66
 4097..65536                      2      0      0   1.53   1.55   1.58    1.55
 ALL                             10      0      0   1.27   1.50   3.85    1.71
```


worst 10: 15x225x54 (plane+child+strips 1.13), 75x24x315 (plane+child+strips 1.27), 21x225x35 (plane+child+strips 1.40), 75x10x210 (plane+child+strips 1.41), 21x35x225 (plane+child+strips 1.46), 35x35x35 (plane+child+strips 1.53), 21x18x18 (plane+child+strips 1.58), 75x210x10 (plane+child+strips 1.61), 9x10x10 (child 3.48), 9x9x10 (child 3.85)
best 5: 9x9x10 (child 3.85), 9x10x10 (child 3.48), 75x210x10 (plane+child+strips 1.61), 21x18x18 (plane+child+strips 1.58), 35x35x35 (plane+child+strips 1.53)
