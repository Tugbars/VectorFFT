# gauntlet report (3D)

run: `inplace_research_recheck_ip2_2026-11-30`  contract: 3D c2r interleaved, natural, in place, K=1_c2r_ip_mt8_est  cells: 10 listed, 10 benched, comparator: MKL DFTI 3D (in place)

control cell 64x64x64: 4 readings, 0.906..1.460

threaded plans that ran serial (engaged = 0 at both flips): 2: 9x10x10, 9x9x10


## every shape

```
       shape  N1 factors   route  served       ours ns     cmp ns       x   GFLOPS   rt err
      9x9x10  3^2          child  -                704       1723    2.42     27.8  9.6e-16
     9x10x10  3^2          child  -                742       1700    2.16     29.8  6.9e-16
   15x225x54  3.5          plane+child+strips -              66895      75871    1.07    119.0  1.8e-15
    21x18x18  3.7          plane+child+strips -               6123       4551    0.71     35.4  1.4e-15
   21x35x225  3.7          plane+child+strips -              76167      65820    0.86     94.1  1.6e-15
   21x225x35  3.7          plane+child+strips -              85146      75360    0.81     84.2  1.8e-15
    35x35x35  5.7          plane+child+strips -              22725      26240    0.96     72.6  1.2e-15
   75x10x210  3.5^2        plane+child+strips -              62688      55894    0.82    108.4  1.5e-15
   75x24x315  3.5^2        plane+child+strips -             228425     213287    0.80    118.6  1.7e-15
   75x210x10  3.5^2        plane+child+strips -              76604      74154    0.94     88.7  1.5e-15
```


## by route (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 plane+child+strips               8      2      7   0.71   0.84   1.07    0.86
 child                            2      0      0   2.16   2.29   2.42    2.29
 ALL                             10      2      7   0.80   0.90   2.42    1.05
```


## by column class (N1) (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 odd column                      10      2      7   0.80   0.90   2.42    1.05
 ALL                             10      2      7   0.80   0.90   2.42    1.05
```


## by size (points) (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 > 65536 points                   6      1      5   0.80   0.84   1.07    0.88
 257..1024                        2      0      0   2.16   2.29   2.42    2.29
 4097..65536                      2      1      2   0.71   0.84   0.96    0.83
 ALL                             10      2      7   0.80   0.90   2.42    1.05
```


worst 10: 21x18x18 (plane+child+strips 0.71), 75x24x315 (plane+child+strips 0.80), 21x225x35 (plane+child+strips 0.81), 75x10x210 (plane+child+strips 0.82), 21x35x225 (plane+child+strips 0.86), 75x210x10 (plane+child+strips 0.94), 35x35x35 (plane+child+strips 0.96), 15x225x54 (plane+child+strips 1.07), 9x10x10 (child 2.16), 9x9x10 (child 2.42)
best 5: 9x9x10 (child 2.42), 9x10x10 (child 2.16), 15x225x54 (plane+child+strips 1.07), 35x35x35 (plane+child+strips 0.96), 75x210x10 (plane+child+strips 0.94)
