# gauntlet report (3D)

run: `inplace_research_recheck_oop2_2026-11-30`  contract: 3D c2r interleaved, natural, out of place, K=1_c2r_mt8_est  cells: 10 listed, 10 benched, comparator: MKL DFTI 3D (out of place)

control cell 64x64x64: 4 readings, 1.216..2.028

threaded plans that ran serial (engaged = 0 at both flips): 2: 9x10x10, 9x9x10


## every shape

```
       shape  N1 factors   route  served       ours ns     cmp ns       x   GFLOPS   rt err
      9x9x10  3^2          child  -                448       1976    4.28     43.7  9.6e-16
     9x10x10  3^2          child  -                490       1866    3.73     45.0  6.9e-16
   15x225x54  3.5          plane+child+strips -              47043      62688    1.10    169.3  1.8e-15
    21x18x18  3.7          plane+child+strips -               4070       6878    1.63     53.2  1.4e-15
   21x35x225  3.7          plane+child+strips -              46163      68746    1.46    155.3  1.6e-15
   21x225x35  3.7          plane+child+strips -              56963      94260    1.29    125.8  1.8e-15
    35x35x35  5.7          plane+child+strips -              15501      27555    1.73    106.4  1.2e-15
   75x10x210  3.5^2        plane+child+strips -              37920      59240    1.39    179.3  1.5e-15
   75x24x315  3.5^2        plane+child+strips -             144950     192056    1.30    186.9  1.7e-15
   75x210x10  3.5^2        plane+child+strips -              42864      69900    1.62    158.6  1.5e-15
```


## by route (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 plane+child+strips               8      0      0   1.10   1.42   1.73    1.43
 child                            2      0      0   3.73   4.00   4.28    3.99
 ALL                             10      0      0   1.29   1.54   4.28    1.75
```


## by column class (N1) (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 odd column                      10      0      0   1.29   1.54   4.28    1.75
 ALL                             10      0      0   1.29   1.54   4.28    1.75
```


## by size (points) (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 > 65536 points                   6      0      0   1.10   1.34   1.62    1.35
 257..1024                        2      0      0   3.73   4.00   4.28    3.99
 4097..65536                      2      0      0   1.63   1.68   1.73    1.68
 ALL                             10      0      0   1.29   1.54   4.28    1.75
```


worst 10: 15x225x54 (plane+child+strips 1.10), 21x225x35 (plane+child+strips 1.29), 75x24x315 (plane+child+strips 1.30), 75x10x210 (plane+child+strips 1.39), 21x35x225 (plane+child+strips 1.46), 75x210x10 (plane+child+strips 1.62), 21x18x18 (plane+child+strips 1.63), 35x35x35 (plane+child+strips 1.73), 9x10x10 (child 3.73), 9x9x10 (child 4.28)
best 5: 9x9x10 (child 4.28), 9x10x10 (child 3.73), 35x35x35 (plane+child+strips 1.73), 21x18x18 (plane+child+strips 1.63), 75x210x10 (plane+child+strips 1.62)
