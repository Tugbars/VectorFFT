# gauntlet report (3D)

run: `regression_3d_avx2_2026-12-24`  contract: 3D r2c interleaved, natural, out of place, K=1_r2c_mt2_est  cells: 85 listed, 85 benched, comparator: MKL DFTI 3D (out of place)

control cell 64x64x64: 4 readings, 0.808..1.105

threaded plans that ran serial (engaged = 0 at both flips): 20: 10x18x30, 10x8x8, 130x6x6, 135x5x7, 16x16x16, 17x16x16, 17x5x7, 18x16x16, 18x6x6, 2x16x16, 32x4x4, 34x10x14, 35x9x15, 4x32x32, 5x9x15, 64x8x8, 65x3x3, 6x10x14, 8x8x8, 9x8x8


## every shape

```
        shape  N1 factors   route  served       ours ns     cmp ns       x   GFLOPS   rt err
      2x16x16  2            child  -                240       2653   10.79     48.0  2.7e-16
      4x32x32  2^2          child  -               2460       7549    3.04     50.0  2.6e-16
       5x9x15  5            child  -                457       2517    5.40     34.7  5.0e-16
      6x10x14  2.3          child  -                491       2717    5.49     41.5  3.4e-16
        8x8x8  2^3          child  -                258        320    1.22     44.7  2.7e-16
      8x64x64  2^3          plane+child -              16404      27166    1.60     74.9  3.4e-16
        9x8x8  3^2          child  -                326       2892    8.81     40.5  2.6e-16
      9x17x31  3^2          plane+child -              10483      14093    1.21     13.8  6.9e-16
       10x8x8  2.5          child  -                353       3029    8.50     42.2  3.7e-16
     10x18x30  2.5          child  -               3828       5891    1.48     43.7  5.0e-16
     16x16x16  2^4          child  -               2209       5420    2.25     55.6  1.9e-16
   16x128x128  2^4          plane+child -             171507     186413    1.01     68.8  4.0e-16
       17x5x7  17           child  -                531       3483    6.30     25.8  4.5e-16
     17x16x16  17           child  -               2984       7977    2.61     44.1  5.4e-16
     17x35x63  17           plane+child -              30638      55349    1.79     46.5  5.9e-16
       18x6x6  2.3^2        child  -                513       3418    6.48     29.5  4.5e-16
     18x16x16  2.3^2        child  -               3435       5606    1.55     40.8  4.3e-16
     18x34x62  2.3^2        plane+payonce+stages -              37989      65433    1.71     38.0  7.9e-16
       32x4x4  2^5          child  -                451       4648   10.27     25.6  2.4e-16
     32x32x32  2^5          plane+child -              14561      23772    1.45     84.4  3.9e-16
   32x256x256  2^5          plane+child -            2078300    2171263    1.03     53.0  4.6e-16
     34x10x14  2.17         child  -               4839       8007    1.64     30.0  5.0e-16
     34x32x32  2.17         plane+payonce+stages -              21745      43897    2.01     60.4  5.7e-16
    34x70x126  2.17         plane+payonce+stages -             279715     426692    1.49     48.8  7.4e-16
      35x9x15  5.7          child  -               4507       6439    1.41     32.0  5.6e-16
     35x32x32  5.7          plane+payonce+stages -              18742      26895    1.41     72.3  4.3e-16
    35x65x125  5.7          plane+payonce+stages -             291829     360110    1.14     44.1  6.7e-16
     53x32x32  53           plane+child -              43911     153151    3.42     48.6  7.5e-16
    53x67x127  53           plane+child -            1029813    3474525    3.29     20.6  1.2e-15
       64x8x8  2^6          child  -               2717      11875    4.29     45.2  2.5e-16
     64x64x64  2^6          plane+child -             174987     189336    1.08     67.4  4.2e-16
       65x3x3  5.13         child  -               1400       8089    5.53      9.6  5.4e-16
     65x17x31  5.13         plane+payonce+stages -              50989      90092    1.74     25.3  8.6e-16
     65x64x64  5.13         plane+payonce+stages -             176280     223460    1.14     68.0  6.2e-16
   65x135x255  5.13         plane+child+strips -            3010425    4904419    1.57     39.2  9.8e-16
   65x259x507  5.13         plane+child+strips -           13181038   25979294    1.89     37.3  9.7e-16
     67x64x64  67           plane+child -             241114     962096    3.91     51.4  6.4e-16
   67x131x251  67           plane+child -            5667063   17256594    2.97     20.5  1.2e-15
   67x257x509  67           plane+child -           27454788   74870494    2.72     18.4  1.1e-15
     70x18x30  2.5.7        plane+payonce+stages -              23211      29427    1.08     61.9  6.6e-16
     70x64x64  2.5.7        plane+payonce+stages -             195623     226092    1.03     66.4  4.9e-16
   70x130x250  2.5.7        plane+child+strips -            2644863    2431156    0.86     45.4  7.8e-16
   70x270x510  2.5.7        plane+child+strips -           13366038   17431569    1.27     41.8  7.8e-16
    106x64x64  2.53         plane+child+strips -             518556    1025766    1.83     39.2  7.1e-16
  106x134x254  2.53         plane+child+strips -            8680000   20681406    2.36     22.6  9.6e-16
  106x262x511  2.53         plane+child+strips -           49942500  206590419    4.02     16.9  9.7e-16
    128x16x16  2^7          plane+payonce+stages -              17446      28435    1.56     70.4  3.4e-16
  128x128x128  2^7          plane+child+strips -            2097613    1761394    0.78     52.5  4.4e-16
  128x256x256  2^7          plane+child+strips -           10336975   11701913    1.06     46.7  4.5e-16
      130x6x6  2.5.13       child  -               5270      18132    3.39     27.1  6.1e-16
    130x34x62  2.5.13       plane+payonce+stages -             306879     512692    1.59     40.3  8.4e-16
  130x128x128  2.5.13       plane+child+strips -            2068238    2106244    0.93     54.1  6.8e-16
    131x53x61  131          plane+child -            1045378    3120717    2.88     18.9  1.5e-15
  131x128x128  131          plane+child -            2548975    5685150    2.16     44.3  7.4e-16
  134x128x128  2.67         plane+child+strips -            2892638    6649756    2.17     40.0  7.5e-16
      135x5x7  3^3.5        child  -               4782      18783    3.58     30.1  4.8e-16
    135x35x63  3^3.5        plane+payonce+stages -             251954     351558    1.33     53.7  6.7e-16
  135x128x128  3^3.5        plane+child+strips -            2150838    2126344    0.90     54.2  5.7e-16
    256x32x32  2^8          plane+payonce+stages -             169233     236940    1.25     69.7  3.8e-16
   257x67x127  257          plane+child -            5357475   17012312    2.99     21.5  1.1e-15
  257x131x251  257          plane+child -           24781313   62039331    2.49     19.6  1.1e-15
     259x9x15  7.37         plane+payonce+stages -              27700      86057    2.94     47.6  5.9e-16
   259x65x125  7.37         plane+child+strips -            3349550    5486525    1.56     33.0  8.3e-16
  259x135x255  7.37         plane+child+strips -           14672213   32392563    2.19     35.1  8.5e-16
  262x106x122  2.131        plane+child+strips -            7953488   32269519    3.99     23.1  9.7e-16
  262x134x254  2.131        plane+child+strips -           23284838   79027325    3.24     22.1  1.1e-15
    270x10x14  2.3^3.5      plane+payonce+stages -              25278      39780    1.51     56.8  5.8e-16
   270x70x126  2.3^3.5      plane+child+strips -            2459763    2888925    1.11     51.3  7.1e-16
  270x130x250  2.3^3.5      plane+child+strips -           12093538   12571250    0.97     41.8  7.6e-16
    512x64x64  2^9          plane+child+strips -            1900613    2393331    1.25     57.9  4.4e-16
  512x128x128  2^9          plane+child+strips -           10084575   12528663    1.23     47.8  5.3e-16
  514x128x128  2.257        plane+child+strips -           13542975   28798919    2.02     35.8  7.0e-16
    516x18x30  2^2.3.43     plane+payonce+stages -             240657     622653    2.43     52.4  6.3e-16
  516x128x128  2^2.3.43     plane+child+strips -           12003975   21167906    1.72     40.5  7.5e-16
  521x128x128  521          plane+child -           14148075   29367787    1.75     34.7  1.3e-15
    525x17x31  3.5^2.7      plane+payonce+stages -             439257     765150    1.70     28.5  7.5e-16
  525x128x128  3.5^2.7      plane+child+strips -           10886338   12116669    1.08     45.5  8.1e-16
 1027x106x122  13.79        plane+child+strips -           35406038  113668775    3.11     22.2  1.1e-15
   1029x35x63  3.7^3        plane+child+strips -            2861750    3397931    1.07     41.9  6.2e-16
  1029x65x125  3.7^3        plane+child+strips -           14366450   14898850    1.00     33.5  8.3e-16
   1031x53x61  1031         plane+child -           12760100   27637231    2.13     14.2  1.8e-15
  1031x67x127  1031         plane+child -           34106225   74017225    2.16     14.8  1.7e-15
   1200x34x62  2^4.3.5^2    plane+child+strips -            3986275    5365863    1.31     33.7  7.2e-16
  1200x70x126  2^4.3.5^2    plane+child+strips -           16486788   15860619    0.92     37.5  7.5e-16
   2048x64x64  2^11         plane+child+strips -           12579738   13068188    1.02     38.3  4.4e-16
```


## by route (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 plane+child+strips              29      1      7   0.90   1.27   3.24    1.49
 child                           20      0      0   1.48   3.94  10.27    3.77
 plane+child                     19      0      0   1.03   2.16   3.42    2.04
 plane+payonce+stages            17      0      0   1.08   1.51   2.43    1.53
 ALL                             85      1      7   1.02   1.72   5.40    2.00
```


## by column class (N1) (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 even column                     30      0      4   0.97   1.67   5.49    1.91
 odd column                      21      0      2   1.07   1.56   3.58    1.79
 pow2 column                     18      1      1   1.01   1.25  10.27    1.76
 prime column                    16      0      0   1.79   2.80   5.40    2.87
 ALL                             85      1      7   1.02   1.72   5.40    2.00
```


## by size (points) (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 > 65536 points                  52      1      7   0.97   1.57   3.11    1.63
 4097..65536                     20      0      0   1.41   1.62   3.42    1.83
 257..1024                       10      0      0   5.40   6.39  10.79    6.07
 1025..4096                       3      0      0   2.25   3.04   4.29    3.08
 ALL                             85      1      7   1.02   1.72   5.40    2.00
```


worst 10: 128x128x128 (plane+child+strips 0.78), 70x130x250 (plane+child+strips 0.86), 135x128x128 (plane+child+strips 0.90), 1200x70x126 (plane+child+strips 0.92), 130x128x128 (plane+child+strips 0.93), 270x130x250 (plane+child+strips 0.97), 1029x65x125 (plane+child+strips 1.00), 16x128x128 (plane+child 1.01), 2048x64x64 (plane+child+strips 1.02), 32x256x256 (plane+child 1.03)
best 5: 2x16x16 (child 10.79), 32x4x4 (child 10.27), 9x8x8 (child 8.81), 10x8x8 (child 8.50), 18x6x6 (child 6.48)
