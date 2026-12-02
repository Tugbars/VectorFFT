# gauntlet report (3D)

run: `inplace_research_oop_3d_regions_a_2026-11-30`  contract: 3D r2c interleaved, natural, out of place, K=1_r2c_mt8_est  cells: 80 listed, 80 benched, comparator: MKL DFTI 3D (out of place)

control cell 64x64x64: 4 readings, 1.076..1.804

threaded plans that ran serial (engaged = 0 at both flips): 17: 10x10x10, 10x10x9, 10x9x10, 10x9x9, 6x10x70, 6x6x35, 6x6x42, 6x9x21, 6x9x24, 9x10x10, 9x10x9, 9x6x21, 9x6x24, 9x9x10, 9x9x15, 9x9x18, 9x9x9


## every shape

```
       shape  N1 factors   route  served       ours ns     cmp ns       x   GFLOPS   rt err
      6x6x35  2.3          child  -               1486       2507    1.62     21.8  5.2e-16
      6x6x42  2.3          child  -               1486       2591    1.69     26.9  5.7e-16
      6x9x21  2.3          child  -               1747       4943    2.78     16.5  4.2e-16
      6x9x24  2.3          child  -               1210       4564    3.73     27.7  4.4e-16
     6x10x70  2.3          child  -               3517       6289    1.70     35.9  4.1e-16
     6x15x70  2.3          plane+child+strips -               3676       7335    1.94     54.1  5.7e-16
     6x15x75  2.3          plane+child+strips -               5153       8006    1.44     41.7  7.0e-16
    6x42x135  2.3          plane+child+strips -              17215      24095    1.36     74.4  5.9e-16
    6x45x135  2.3          plane+child+strips -              17717      26321    1.39     77.9  6.4e-16
    6x54x150  2.3          plane+child+strips -              20907      28904    1.29     90.5  6.2e-16
    6x135x42  2.3          plane+child+strips -              17230      27974    1.46     74.3  5.9e-16
    6x135x45  2.3          plane+child+strips -              21600      30176    1.33     63.9  7.0e-16
    6x150x54  2.3          plane+child+strips -              21332      33190    1.53     88.7  6.2e-16
      9x6x21  3^2          child  -               1737       5224    3.00     16.6  5.4e-16
      9x6x24  3^2          child  -               1214       4942    3.99     27.6  5.0e-16
       9x9x9  3^2          child  -                896        561    0.61     19.4  4.7e-16
      9x9x10  3^2          child  -                504       1753    3.42     38.8  4.3e-16
      9x9x15  3^2          child  -               1681       1648    0.96     18.5  5.5e-16
      9x9x18  3^2          child  -               2052       2096    1.02     18.7  6.8e-16
      9x9x70  3^2          plane+child+strips -               3404       3793    1.07     51.9  5.8e-16
      9x9x75  3^2          plane+child+strips -               4311       4356    0.92     44.3  6.1e-16
      9x10x9  3^2          child  -                942       1749    1.78     20.8  5.1e-16
     9x10x10  3^2          child  -                507       1610    3.15     43.6  4.6e-16
     9x10x70  3^2          plane+child+strips -               3818       4317    1.10     52.1  4.6e-16
     9x10x75  3^2          plane+child+strips -               4909       4581    0.85     43.7  5.0e-16
    9x35x135  3^2          plane+child+strips -              22033      27166    1.19     74.2  5.4e-16
    9x35x150  3^2          plane+child+strips -              22356      25141    0.97     82.0  6.4e-16
    9x75x210  3^2          plane+child+strips -              53654      55850    0.98    113.0  6.2e-16
    9x135x35  3^2          plane+child+strips -              27110      30522    1.11     60.3  6.8e-16
    9x150x35  3^2          plane+child+strips -              30120      31753    1.04     60.9  5.0e-16
    9x210x75  3^2          plane+child+strips -              66464      61952    0.80     91.2  7.0e-16
      10x9x9  2.5          child  -                984       1854    1.83     19.9  4.9e-16
     10x9x10  2.5          child  -                535       1932    3.43     41.3  4.6e-16
     10x10x9  2.5          child  -               1043       1899    1.73     21.2  4.8e-16
    10x10x10  2.5          child  -                579        652    1.12     43.0  4.2e-16
    10x10x75  2.5          plane+child+strips -               4732       5030    0.97     51.0  4.3e-16
   10x35x150  2.5          plane+child+strips -              23653      26753    1.09     87.0  5.5e-16
   10x150x35  2.5          plane+child+strips -              31286      33391    1.00     65.8  6.4e-16
   15x18x135  3.5          plane+child+strips -              14869      15658    0.99     92.9  6.8e-16
   15x54x225  3.5          plane+child+strips -              60700      58752    0.80    131.2  6.6e-16
   15x135x18  3.5          plane+child+strips -              14060      16786    1.15     98.2  7.2e-16
   15x225x54  3.5          plane+child+strips -              59190      45783    0.76    134.5  6.5e-16
    18x18x18  2.3^2        plane+payonce+stages -               5244       4031    0.74     34.8  6.2e-16
    18x18x21  2.3^2        plane+payonce+stages -               6880       6131    0.88     31.5  5.4e-16
    18x21x18  2.3^2        plane+payonce+stages -               6257       5543    0.83     34.6  5.1e-16
    21x18x18  3.7          plane+payonce+stages -               5687       4644    0.79     38.1  5.0e-16
    21x21x21  3.7          plane+payonce+stages -               7831       9917    1.21     39.0  4.6e-16
    21x21x24  3.7          plane+payonce+stages -               6908       7795    1.03     51.2  4.3e-16
    21x24x21  3.7          plane+payonce+stages -               8272       8821    1.05     42.8  5.4e-16
   21x35x225  3.7          plane+payonce+stages -              44992      67458    1.27    159.3  6.1e-16
   21x225x35  3.7          plane+payonce+stages -              56317      66783    1.10    127.3  5.9e-16
    24x21x21  2^3.3        plane+payonce+stages -               7103       9541    1.28     49.8  5.1e-16
    24x42x42  2^3.3        plane+payonce+stages -              18597      17269    0.89     87.5  5.7e-16
   35x10x150  5.7          plane+payonce+stages -              16067      20080    1.12    128.1  5.9e-16
    35x35x35  5.7          plane+payonce+stages -              21995      23020    1.01     75.0  4.8e-16
    35x35x42  5.7          plane+payonce+stages -              26956      24476    0.89     74.7  5.9e-16
    35x42x35  5.7          plane+payonce+stages -              22488      26280    1.05     89.5  5.3e-16
    35x42x42  5.7          plane+payonce+stages -              22700      27870    1.16    108.2  5.8e-16
   35x150x10  5.7          plane+payonce+stages -              17699      24307    1.22    116.3  6.8e-16
    42x35x35  2.3.7        plane+payonce+stages -              21768      26787    1.16     92.5  5.1e-16
    42x35x42  2.3.7        plane+payonce+stages -              26131      29018    1.09     94.0  5.4e-16
    42x42x35  2.3.7        plane+payonce+stages -              23914      27213    0.88    102.7  6.1e-16
    45x45x54  3^2.5        plane+payonce+stages -              38292      48447    1.26    119.5  6.6e-16
    45x54x45  3^2.5        plane+payonce+stages -              32750      44211    0.97    139.7  6.0e-16
    45x54x54  3^2.5        plane+payonce+stages -              42257      42445    0.89    132.0  5.9e-16
    45x75x75  3^2.5        plane+payonce+stages -              82547      95650    0.86    137.6  7.0e-16
   75x10x210  3.5^2        plane+payonce+stages -              36328      56594    1.38    187.1  6.2e-16
   75x210x10  3.5^2        plane+payonce+stages -              40532      54184    1.09    167.7  7.2e-16
    135x6x42  3^3.5        plane+payonce+stages -              14513      30575    1.92     88.2  6.0e-16
    135x6x45  3^3.5        plane+payonce+stages -              14064      36108    2.38     98.2  7.6e-16
    135x9x35  3^3.5        plane+payonce+stages -              16017      27405    1.63    102.1  6.0e-16
   135x15x18  3^3.5        plane+payonce+stages -              17373      19765    1.10     79.5  7.2e-16
    150x6x54  2.3.5^2      plane+payonce+stages -              17657      36579    1.81    107.1  6.7e-16
    150x9x35  2.3.5^2      plane+payonce+stages -              16626      25462    1.33    110.3  6.4e-16
   150x10x35  2.3.5^2      plane+payonce+stages -              19767      30985    1.50    104.1  5.1e-16
   150x35x10  2.3.5^2      plane+payonce+stages -              17304      25517    1.36    118.9  5.6e-16
   225x6x135  3^2.5^2      plane+payonce+stages -              56271      98309    1.50    141.5  6.6e-16
   225x15x54  3^2.5^2      plane+payonce+stages -              46495      79562    1.65    171.2  6.3e-16
   225x18x42  3^2.5^2      plane+payonce+stages -              47574      52295    1.09    155.3  6.0e-16
   225x21x35  3^2.5^2      plane+payonce+stages -              54821      83817    1.52    130.7  5.8e-16
```


## by route (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 plane+payonce+stages            38      2     10   0.86   1.11   1.65    1.17
 plane+child+strips              25      2      9   0.80   1.09   1.46    1.11
 child                           17      1      2   0.96   1.78   3.73    1.94
 ALL                             80      5     21   0.86   1.15   2.38    1.28
```


## by column class (N1) (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 odd column                      48      4     15   0.80   1.10   2.38    1.21
 even column                     32      1      6   0.88   1.36   1.94    1.40
 ALL                             80      5     21   0.86   1.15   2.38    1.28
```


## by size (points) (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 4097..65536                     48      2     12   0.88   1.11   1.70    1.17
 > 65536 points                  16      2      7   0.80   1.09   1.52    1.09
 1025..4096                       8      0      1   0.96   2.24   3.99    2.07
 257..1024                        8      1      1   0.61   1.80   3.43    1.86
 ALL                             80      5     21   0.86   1.15   2.38    1.28
```


worst 10: 9x9x9 (child 0.61), 18x18x18 (plane+payonce+stages 0.74), 15x225x54 (plane+child+strips 0.76), 21x18x18 (plane+payonce+stages 0.79), 9x210x75 (plane+child+strips 0.80), 15x54x225 (plane+child+strips 0.80), 18x21x18 (plane+payonce+stages 0.83), 9x10x75 (plane+child+strips 0.85), 45x75x75 (plane+payonce+stages 0.86), 42x42x35 (plane+payonce+stages 0.88)
best 5: 9x6x24 (child 3.99), 6x9x24 (child 3.73), 10x9x10 (child 3.43), 9x9x10 (child 3.42), 9x10x10 (child 3.15)
