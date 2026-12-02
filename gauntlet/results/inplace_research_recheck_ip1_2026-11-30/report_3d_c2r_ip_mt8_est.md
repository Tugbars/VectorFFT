# gauntlet report (3D)

run: `inplace_research_recheck_ip1_2026-11-30`  contract: 3D c2r interleaved, natural, in place, K=1_c2r_ip_mt8_est  cells: 10 listed, 10 benched, comparator: MKL DFTI 3D (in place)

control cell 64x64x64: 4 readings, 0.925..1.507

threaded plans that ran serial (engaged = 0 at both flips): 2: 9x10x10, 9x9x10


## every shape

```
       shape  N1 factors   route  served       ours ns     cmp ns       x   GFLOPS   rt err
      9x9x10  3^2          child  -                700       1670    2.12     27.9  9.6e-16
     9x10x10  3^2          child  -                721       1579    2.12     30.6  6.9e-16
   15x225x54  3.5          plane+child+strips -              67738      49786    0.64    117.5  1.8e-15
    21x18x18  3.7          plane+child+strips -               6122       4390    0.70     35.4  1.4e-15
   21x35x225  3.7          plane+child+strips -              76462      71054    0.84     93.7  1.6e-15
   21x225x35  3.7          plane+child+strips -              84550      71410    0.83     84.8  1.8e-15
    35x35x35  5.7          plane+child+strips -              22433      21265    0.92     73.5  1.2e-15
   75x10x210  3.5^2        plane+child+strips -              62436      55038    0.78    108.9  1.5e-15
   75x24x315  3.5^2        plane+child+strips -             225637     181175    0.80    120.1  1.7e-15
   75x210x10  3.5^2        plane+child+strips -              76124      72320    0.94     89.3  1.5e-15
```


## by route (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 plane+child+strips               8      4      8   0.64   0.81   0.94    0.80
 child                            2      0      0   2.12   2.12   2.12    2.12
 ALL                             10      4      8   0.70   0.84   2.12    0.97
```


## by column class (N1) (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 odd column                      10      4      8   0.70   0.84   2.12    0.97
 ALL                             10      4      8   0.70   0.84   2.12    0.97
```


## by size (points) (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 > 65536 points                   6      3      6   0.64   0.81   0.94    0.80
 257..1024                        2      0      0   2.12   2.12   2.12    2.12
 4097..65536                      2      1      2   0.70   0.81   0.92    0.80
 ALL                             10      4      8   0.70   0.84   2.12    0.97
```


worst 10: 15x225x54 (plane+child+strips 0.64), 21x18x18 (plane+child+strips 0.70), 75x10x210 (plane+child+strips 0.78), 75x24x315 (plane+child+strips 0.80), 21x225x35 (plane+child+strips 0.83), 21x35x225 (plane+child+strips 0.84), 35x35x35 (plane+child+strips 0.92), 75x210x10 (plane+child+strips 0.94), 9x9x10 (child 2.12), 9x10x10 (child 2.12)
best 5: 9x10x10 (child 2.12), 9x9x10 (child 2.12), 75x210x10 (plane+child+strips 0.94), 35x35x35 (plane+child+strips 0.92), 21x35x225 (plane+child+strips 0.84)
