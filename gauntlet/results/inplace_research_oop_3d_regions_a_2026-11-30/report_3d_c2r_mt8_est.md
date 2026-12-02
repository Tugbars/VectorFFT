# gauntlet report (3D)

run: `inplace_research_oop_3d_regions_a_2026-11-30`  contract: 3D c2r interleaved, natural, out of place, K=1_c2r_mt8_est  cells: 80 listed, 80 benched, comparator: MKL DFTI 3D (out of place)

control cell 64x64x64: 4 readings, 1.163..2.010

threaded plans that ran serial (engaged = 0 at both flips): 17: 10x10x10, 10x10x9, 10x9x10, 10x9x9, 6x10x70, 6x6x35, 6x6x42, 6x9x21, 6x9x24, 9x10x10, 9x10x9, 9x6x21, 9x6x24, 9x9x10, 9x9x15, 9x9x18, 9x9x9


## every shape

```
       shape  N1 factors   route  served       ours ns     cmp ns       x   GFLOPS   rt err
      6x6x35  2.3          child  -               1398       2414    1.72     23.2  1.0e-15
      6x6x42  2.3          child  -               1422       2649    1.79     28.1  1.1e-15
      6x9x21  2.3          child  -               1615       4868    2.94     17.8  9.9e-16
      6x9x24  2.3          child  -               1001       4359    4.25     33.5  9.9e-16
     6x10x70  2.3          child  -               3662       6637    1.75     34.5  1.0e-15
     6x15x70  2.3          plane+child+strips -               3031       7091    2.11     65.6  1.3e-15
     6x15x75  2.3          plane+child+strips -               3436       8160    2.28     62.5  1.3e-15
    6x42x135  2.3          plane+child+strips -              11654      21573    1.71    109.9  1.5e-15
    6x45x135  2.3          plane+child+strips -              13399      24309    1.59    103.1  1.7e-15
    6x54x150  2.3          plane+child+strips -              13938      25333    1.52    135.7  1.7e-15
    6x135x42  2.3          plane+child+strips -              13138      26734    1.97     97.5  1.5e-15
    6x135x45  2.3          plane+child+strips -              12916      32444    2.35    106.9  1.6e-15
    6x150x54  2.3          plane+child+strips -              16871      28481    1.47    112.1  1.5e-15
      9x6x21  3^2          child  -               1580       4635    2.92     18.2  1.1e-15
      9x6x24  3^2          child  -               1006       4485    4.38     33.3  8.6e-16
       9x9x9  3^2          child  -                923        542    0.58     18.8  9.9e-16
      9x9x10  3^2          child  -                448       1777    3.78     43.7  9.6e-16
      9x9x15  3^2          child  -               1667       2254    1.29     18.7  8.9e-16
      9x9x18  3^2          child  -               1918       2145    1.06     20.0  1.3e-15
      9x9x70  3^2          plane+child+strips -               3192       4842    1.50     55.4  1.1e-15
      9x9x75  3^2          plane+child+strips -               3483       6264    1.77     54.8  1.4e-15
      9x10x9  3^2          child  -                957       1811    1.89     20.4  9.9e-16
     9x10x10  3^2          child  -                463       1773    3.71     47.6  6.9e-16
     9x10x70  3^2          plane+child+strips -               3302       4973    1.49     60.2  1.1e-15
     9x10x75  3^2          plane+child+strips -               3716       6785    1.80     57.8  1.2e-15
    9x35x135  3^2          plane+child+strips -              16709      33113    1.96     97.8  1.3e-15
    9x35x150  3^2          plane+child+strips -              16305      29061    1.75    112.5  1.8e-15
    9x75x210  3^2          plane+child+strips -              42800      67160    1.42    141.7  1.7e-15
    9x135x35  3^2          plane+child+strips -              19683      31625    1.60     83.0  1.5e-15
    9x150x35  3^2          plane+child+strips -              21670      34731    1.58     84.6  1.6e-15
    9x210x75  3^2          plane+child+strips -              59821     100971    1.64    101.4  1.7e-15
      10x9x9  2.5          child  -                976       1989    1.94     20.0  9.4e-16
     10x9x10  2.5          child  -                494       1846    3.51     44.7  8.5e-16
     10x10x9  2.5          child  -               1047       1913    1.78     21.1  8.8e-16
    10x10x10  2.5          child  -                537        638    1.19     46.4  7.5e-16
    10x10x75  2.5          plane+child+strips -               4077       6925    1.69     59.2  1.3e-15
   10x35x150  2.5          plane+child+strips -              17036      29496    1.70    120.8  1.4e-15
   10x150x35  2.5          plane+child+strips -              22209      36024    1.48     92.7  1.5e-15
   15x18x135  3.5          plane+child+strips -              10829      22053    1.87    127.5  1.5e-15
   15x54x225  3.5          plane+child+strips -              50410      78581    1.12    158.0  1.8e-15
   15x135x18  3.5          plane+child+strips -              13298      21347    1.41    103.8  1.5e-15
   15x225x54  3.5          plane+child+strips -              46995      65233    1.21    169.4  1.8e-15
    18x18x18  2.3^2        plane+child+strips -               3720       5098    1.23     49.0  1.4e-15
    18x18x21  2.3^2        plane+child+strips -               4233       5721    1.34     51.2  1.3e-15
    18x21x18  2.3^2        plane+child+strips -               4003       5912    1.38     54.1  1.3e-15
    21x18x18  3.7          plane+child+strips -               4004       6828    1.60     54.1  1.4e-15
    21x21x21  3.7          plane+child+strips -               4859       9417    1.70     62.8  1.2e-15
    21x21x24  3.7          plane+child+strips -               4770       6931    1.44     74.2  9.7e-16
    21x24x21  3.7          plane+child+strips -               5726       9787    1.63     61.8  1.3e-15
   21x35x225  3.7          plane+child+strips -              45142      77422    1.52    158.8  1.6e-15
   21x225x35  3.7          plane+child+strips -              52804      74512    1.40    135.7  1.8e-15
    24x21x21  2^3.3        plane+child+strips -               5088      10536    1.58     69.5  1.2e-15
    24x42x42  2^3.3        plane+child+strips -              13748      24415    1.64    118.3  1.3e-15
   35x10x150  5.7          plane+child+strips -              14678      21106    1.30    140.2  1.4e-15
    35x35x35  5.7          plane+child+strips -              15185      30274    1.68    108.6  1.2e-15
    35x35x42  5.7          plane+child+strips -              18603      21102    1.01    108.2  1.4e-15
    35x42x35  5.7          plane+child+strips -              18890      22445    1.17    106.6  1.3e-15
    35x42x42  5.7          plane+child+strips -              20700      28947    1.11    118.7  1.3e-15
   35x150x10  5.7          plane+child+strips -              16358      27197    1.65    125.8  1.3e-15
    42x35x35  2.3.7        plane+child+strips -              18394      23312    1.22    109.4  1.5e-15
    42x35x42  2.3.7        plane+child+strips -              21914      25843    1.09    112.1  1.4e-15
    42x42x35  2.3.7        plane+child+strips -              21259      25403    1.19    115.5  1.5e-15
    45x45x54  3^2.5        plane+child+strips -              31183      45924    1.13    146.7  1.8e-15
    45x54x45  3^2.5        plane+child+strips -              31819      42469    1.17    143.8  1.7e-15
    45x54x54  3^2.5        plane+child+strips -              35727      53685    1.15    156.1  2.0e-15
    45x75x75  3^2.5        plane+child+strips -              74927      93346    1.19    151.6  1.7e-15
   75x10x210  3.5^2        plane+child+strips -              36660      51670    1.40    185.4  1.5e-15
   75x210x10  3.5^2        plane+child+strips -              42916      69760    1.62    158.4  1.5e-15
    135x6x42  3^3.5        plane+child+strips -              18246      22575    1.21     70.2  1.4e-15
    135x6x45  3^3.5        plane+child+strips -              17669      29728    1.35     78.2  1.5e-15
    135x9x35  3^3.5        plane+child+strips -              20062      26820    1.33     81.5  1.5e-15
   135x15x18  3^3.5        plane+child+strips -              18894      21480    1.07     73.1  1.7e-15
    150x6x54  2.3.5^2      plane+child+strips -              22013      29430    1.12     85.9  1.6e-15
    150x9x35  2.3.5^2      plane+child+strips -              21683      28397    1.28     84.6  1.3e-15
   150x10x35  2.3.5^2      plane+child+strips -              22930      37259    1.61     89.8  1.3e-15
   150x35x10  2.3.5^2      plane+child+strips -              24475      35389    1.42     84.1  1.1e-15
   225x6x135  3^2.5^2      plane+child+strips -              57729     121114    1.93    137.9  1.8e-15
   225x15x54  3^2.5^2      plane+child+strips -              56352      73586    1.10    141.3  1.9e-15
   225x18x42  3^2.5^2      plane+child+strips -              61474      79389    1.21    120.2  1.7e-15
   225x21x35  3^2.5^2      plane+child+strips -              54421      84973    1.50    131.7  1.6e-15
```


## by route (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 plane+child+strips              63      0      0   1.12   1.48   1.87    1.46
 child                           17      1      1   1.06   1.89   4.25    2.08
 ALL                             80      1      1   1.12   1.52   2.35    1.57
```


## by column class (N1) (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 odd column                      48      1      1   1.10   1.47   1.96    1.50
 even column                     32      0      0   1.19   1.63   2.35    1.68
 ALL                             80      1      1   1.12   1.52   2.35    1.57
```


## by size (points) (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 4097..65536                     48      0      0   1.12   1.55   1.96    1.51
 > 65536 points                  16      0      0   1.12   1.30   1.64    1.34
 1025..4096                       8      0      0   1.06   2.35   4.38    2.26
 257..1024                        8      1      1   0.58   1.91   3.78    1.96
 ALL                             80      1      1   1.12   1.52   2.35    1.57
```


worst 10: 9x9x9 (child 0.58), 35x35x42 (plane+child+strips 1.01), 9x9x18 (child 1.06), 135x15x18 (plane+child+strips 1.07), 42x35x42 (plane+child+strips 1.09), 225x15x54 (plane+child+strips 1.10), 35x42x42 (plane+child+strips 1.11), 15x54x225 (plane+child+strips 1.12), 150x6x54 (plane+child+strips 1.12), 45x45x54 (plane+child+strips 1.13)
best 5: 9x6x24 (child 4.38), 6x9x24 (child 4.25), 9x9x10 (child 3.78), 9x10x10 (child 3.71), 10x9x10 (child 3.51)
