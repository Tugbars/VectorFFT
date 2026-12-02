# gauntlet report (3D)

run: `inplace_research_oop_3d_regions_a_2026-11-30`  contract: 3D c2r interleaved, natural, out of place, K=1_c2r_mt4_est  cells: 80 listed, 80 benched, comparator: MKL DFTI 3D (out of place)

control cell 64x64x64: 4 readings, 1.188..1.222

threaded plans that ran serial (engaged = 0 at both flips): 16: 10x10x10, 10x10x9, 10x9x10, 10x9x9, 6x6x35, 6x6x42, 6x9x21, 6x9x24, 9x10x10, 9x10x9, 9x6x21, 9x6x24, 9x9x10, 9x9x15, 9x9x18, 9x9x9


## every shape

```
       shape  N1 factors   route  served       ours ns     cmp ns       x   GFLOPS   rt err
      6x6x35  2.3          child  -               1390       2919    2.08     23.3  1.0e-15
      6x6x42  2.3          child  -               1443       3323    2.29     27.7  1.1e-15
      6x9x21  2.3          child  -               1608       3363    2.01     17.9  9.9e-16
      6x9x24  2.3          child  -               1016       3253    3.15     33.0  9.9e-16
     6x10x70  2.3          plane+child+strips -               2939       5346    1.76     43.0  1.0e-15
     6x15x70  2.3          plane+child+strips -               4239       6591    1.54     46.9  1.3e-15
     6x15x75  2.3          plane+child+strips -               5286       9340    1.67     40.6  1.3e-15
    6x42x135  2.3          plane+child+strips -              19414      33430    1.69     66.0  1.5e-15
    6x45x135  2.3          plane+child+strips -              21361      35493    1.66     64.6  1.7e-15
    6x54x150  2.3          plane+child+strips -              24045      41643    1.69     78.7  1.7e-15
    6x135x42  2.3          plane+child+strips -              20736      40777    1.94     61.7  1.5e-15
    6x135x45  2.3          plane+child+strips -              22687      50265    2.09     60.9  1.6e-15
    6x150x54  2.3          plane+child+strips -              27444      43864    1.58     68.9  1.5e-15
      9x6x21  3^2          child  -               1575       3137    1.91     18.3  1.1e-15
      9x6x24  3^2          child  -               1004       3400    3.24     33.4  8.6e-16
       9x9x9  3^2          child  -                924        539    0.58     18.7  9.9e-16
      9x9x10  3^2          child  -                449       1929    4.20     43.6  9.6e-16
      9x9x15  3^2          child  -               1712       2324    1.24     18.2  8.9e-16
      9x9x18  3^2          child  -               1908       2457    1.25     20.1  1.3e-15
      9x9x70  3^2          plane+child+strips -               3942       5882    1.40     44.8  1.1e-15
      9x9x75  3^2          plane+child+strips -               4645       8075    1.69     41.1  1.4e-15
      9x10x9  3^2          child  -                949       1945    2.02     20.6  9.9e-16
     9x10x10  3^2          child  -                463       1884    3.83     47.7  6.9e-16
     9x10x70  3^2          plane+child+strips -               4179       6274    1.48     47.6  1.1e-15
     9x10x75  3^2          plane+child+strips -               5019       8260    1.61     42.8  1.2e-15
    9x35x135  3^2          plane+child+strips -              24006      46498    1.88     68.1  1.3e-15
    9x35x150  3^2          plane+child+strips -              23339      41210    1.72     78.6  1.8e-15
    9x75x210  3^2          plane+child+strips -              61425      73289    1.10     98.7  1.7e-15
    9x135x35  3^2          plane+child+strips -              28440      47583    1.65     57.5  1.5e-15
    9x150x35  3^2          plane+child+strips -              31402      49672    1.55     58.4  1.6e-15
    9x210x75  3^2          plane+child+strips -              85686     114941    1.33     70.8  1.7e-15
      10x9x9  2.5          child  -                971       1952    1.91     20.2  9.4e-16
     10x9x10  2.5          child  -                490       2107    4.20     45.0  8.5e-16
     10x10x9  2.5          child  -               1039       2030    1.91     21.3  8.8e-16
    10x10x10  2.5          child  -                531        686    1.26     47.0  7.5e-16
    10x10x75  2.5          plane+child+strips -               5026       8454    1.64     48.0  1.3e-15
   10x35x150  2.5          plane+child+strips -              24311      42496    1.71     84.7  1.4e-15
   10x150x35  2.5          plane+child+strips -              32124      51490    1.55     64.1  1.5e-15
   15x18x135  3.5          plane+child+strips -              18411      34341    1.83     75.0  1.5e-15
   15x54x225  3.5          plane+child+strips -              89671     110355    1.14     88.8  1.8e-15
   15x135x18  3.5          plane+child+strips -              24038      33243    1.36     57.4  1.5e-15
   15x225x54  3.5          plane+child+strips -              80381      93057    1.11     99.1  1.8e-15
    18x18x18  2.3^2        plane+child+strips -               4899       6409    1.24     37.2  1.4e-15
    18x18x21  2.3^2        plane+child+strips -               5954       8229    1.37     36.4  1.3e-15
    18x21x18  2.3^2        plane+child+strips -               5635       9474    1.64     38.4  1.3e-15
    21x18x18  3.7          plane+child+strips -               5562       9464    1.69     38.9  1.4e-15
    21x21x21  3.7          plane+child+strips -               7482      15632    1.94     40.8  1.2e-15
    21x21x24  3.7          plane+child+strips -               6427      12193    1.87     55.0  9.7e-16
    21x24x21  3.7          plane+child+strips -               7973      16294    2.02     44.4  1.3e-15
   21x35x225  3.7          plane+child+strips -              80146     124923    1.53     89.4  1.6e-15
   21x225x35  3.7          plane+child+strips -              94575     139154    1.43     75.8  1.8e-15
    24x21x21  2^3.3        plane+child+strips -               7967      14522    1.80     44.4  1.2e-15
    24x42x42  2^3.3        plane+child+strips -              23502      34820    1.37     69.2  1.3e-15
   35x10x150  5.7          plane+child+strips -              20920      26332    1.25     98.4  1.4e-15
    35x35x35  5.7          plane+child+strips -              23782      29804    1.20     69.4  1.2e-15
    35x35x42  5.7          plane+child+strips -              27821      31113    1.08     72.4  1.4e-15
    35x42x35  5.7          plane+child+strips -              28277      34514    1.15     71.2  1.3e-15
    35x42x42  5.7          plane+child+strips -              32373      33186    1.02     75.9  1.3e-15
   35x150x10  5.7          plane+child+strips -              24324      40698    1.66     84.6  1.3e-15
    42x35x35  2.3.7        plane+child+strips -              28684      35634    1.18     70.2  1.5e-15
    42x35x42  2.3.7        plane+child+strips -              32598      35339    1.07     75.4  1.4e-15
    42x42x35  2.3.7        plane+child+strips -              33994      41944    1.23     72.3  1.5e-15
    45x45x54  3^2.5        plane+child+strips -              52758      60759    1.15     86.7  1.8e-15
    45x54x45  3^2.5        plane+child+strips -              55425      76080    1.36     82.6  1.7e-15
    45x54x54  3^2.5        plane+child+strips -              60897      71260    1.15     91.6  2.0e-15
    45x75x75  3^2.5        plane+child+strips -             137347     164746    1.05     82.7  1.7e-15
   75x10x210  3.5^2        plane+child+strips -              60672      73252    1.18    112.0  1.5e-15
   75x210x10  3.5^2        plane+child+strips -              72032     119038    1.61     94.4  1.5e-15
    135x6x42  3^3.5        plane+child+strips -              26320      32479    1.22     48.6  1.4e-15
    135x6x45  3^3.5        plane+child+strips -              22738      37138    1.53     60.7  1.5e-15
    135x9x35  3^3.5        plane+child+strips -              27402      38844    1.41     59.7  1.5e-15
   135x15x18  3^3.5        plane+child+strips -              25748      27912    0.97     53.6  1.7e-15
    150x6x54  2.3.5^2      plane+child+strips -              29156      38586    1.30     64.9  1.6e-15
    150x9x35  2.3.5^2      plane+child+strips -              30117      40753    1.35     60.9  1.3e-15
   150x10x35  2.3.5^2      plane+child+strips -              34226      40886    1.19     60.1  1.3e-15
   150x35x10  2.3.5^2      plane+child+strips -              32711      52104    1.57     62.9  1.1e-15
   225x6x135  3^2.5^2      plane+child+strips -              88400     148278    1.57     90.1  1.8e-15
   225x15x54  3^2.5^2      plane+child+strips -              91995     102785    1.10     86.6  1.9e-15
   225x18x42  3^2.5^2      plane+child+strips -             107209     107750    0.98     68.9  1.7e-15
   225x21x35  3^2.5^2      plane+child+strips -              94913     150335    1.33     75.5  1.6e-15
```


## by route (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 plane+child+strips              64      0      2   1.10   1.45   1.83    1.43
 child                           16      1      1   1.24   2.01   4.20    2.06
 ALL                             80      1      3   1.10   1.54   2.08    1.54
```


## by column class (N1) (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 odd column                      48      1      3   1.05   1.41   2.02    1.46
 even column                     32      0      0   1.23   1.65   2.09    1.67
 ALL                             80      1      3   1.10   1.54   2.08    1.54
```


## by size (points) (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 4097..65536                     48      0      1   1.15   1.56   1.88    1.49
 > 65536 points                  16      0      1   1.05   1.16   1.57    1.24
 1025..4096                       8      0      0   1.24   2.04   3.24    2.03
 257..1024                        8      1      1   0.58   1.97   4.20    2.09
 ALL                             80      1      3   1.10   1.54   2.08    1.54
```


worst 10: 9x9x9 (child 0.58), 135x15x18 (plane+child+strips 0.97), 225x18x42 (plane+child+strips 0.98), 35x42x42 (plane+child+strips 1.02), 45x75x75 (plane+child+strips 1.05), 42x35x42 (plane+child+strips 1.07), 35x35x42 (plane+child+strips 1.08), 9x75x210 (plane+child+strips 1.10), 225x15x54 (plane+child+strips 1.10), 15x225x54 (plane+child+strips 1.11)
best 5: 9x9x10 (child 4.20), 10x9x10 (child 4.20), 9x10x10 (child 3.83), 9x6x24 (child 3.24), 6x9x24 (child 3.15)
