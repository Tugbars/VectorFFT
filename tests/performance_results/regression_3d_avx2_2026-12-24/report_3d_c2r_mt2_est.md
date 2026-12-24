# gauntlet report (3D)

run: `regression_3d_avx2_2026-12-24`  contract: 3D c2r interleaved, natural, out of place, K=1_c2r_mt2_est  cells: 85 listed, 85 benched, comparator: MKL DFTI 3D (out of place)

control cell 64x64x64: 4 readings, 1.367..1.439

threaded plans that ran serial (engaged = 0 at both flips): 20: 10x18x30, 10x8x8, 130x6x6, 135x5x7, 16x16x16, 17x16x16, 17x5x7, 18x16x16, 18x6x6, 2x16x16, 32x4x4, 34x10x14, 35x9x15, 4x32x32, 5x9x15, 64x8x8, 65x3x3, 6x10x14, 8x8x8, 9x8x8


## every shape

```
        shape  N1 factors   route  served       ours ns     cmp ns       x   GFLOPS   rt err
      2x16x16  2            child  -                227       2553   10.45     50.7  4.5e-16
      4x32x32  2^2          child  -               2091       9342    4.45     58.8  6.1e-16
       5x9x15  5            child  -                428       2281    5.32     37.1  8.4e-16
      6x10x14  2.3          child  -                431       2681    6.19     47.4  7.5e-16
        8x8x8  2^3          child  -                242        546    2.25     47.7  4.5e-16
      8x64x64  2^3          plane+child -              20916      33917    1.59     58.8  8.9e-16
        9x8x8  3^2          child  -                287       2718    9.32     46.0  6.2e-16
      9x17x31  3^2          plane+child -              10272      18146    1.75     14.1  1.5e-15
       10x8x8  2.5          child  -                309       2784    8.17     48.3  5.3e-16
     10x18x30  2.5          child  -               3671       8050    2.08     45.6  1.4e-15
     16x16x16  2^4          child  -               2040       5018    2.42     60.2  6.7e-16
   16x128x128  2^4          plane+child -             143827     221546    1.50     82.0  1.2e-15
       17x5x7  17           child  -                496       2956    5.88     27.6  8.8e-16
     17x16x16  17           child  -               2781       8221    2.76     47.3  1.0e-15
     17x35x63  17           plane+child -              29769      64129    2.07     47.8  1.6e-15
       18x6x6  2.3^2        child  -                487       3225    6.57     31.1  7.0e-16
     18x16x16  2.3^2        child  -               2660       5944    2.09     52.7  8.9e-16
     18x34x62  2.3^2        plane+child+strips -              48096      74967    1.51     30.0  1.6e-15
       32x4x4  2^5          child  -                413       4188    9.72     27.9  4.4e-16
     32x32x32  2^5          plane+child -              16791      27955    1.60     73.2  7.8e-16
   32x256x256  2^5          plane+child -            2042950    2231019    1.06     53.9  1.2e-15
     34x10x14  2.17         child  -               3714       9907    2.47     39.1  1.2e-15
     34x32x32  2.17         plane+child+strips -              29393      43181    1.45     44.7  1.3e-15
    34x70x126  2.17         plane+child+strips -             295208     402681    1.32     46.2  1.7e-15
      35x9x15  5.7          child  -               3676       8884    2.33     39.2  1.1e-15
     35x32x32  5.7          plane+child+strips -              27010      31479    1.16     50.2  9.5e-16
    35x65x125  5.7          plane+child+strips -             360736     374207    1.01     35.7  1.8e-15
     53x32x32  53           plane+child -              44329     157533    3.34     48.1  1.6e-15
    53x67x127  53           plane+child -            1097750    3622744    3.26     19.3  2.7e-15
       64x8x8  2^6          child  -               2462      11984    4.74     49.9  6.7e-16
     64x64x64  2^6          plane+child -             168987     242733    1.41     69.8  1.1e-15
       65x3x3  5.13         child  -               1621       6017    3.70      8.3  1.0e-15
     65x17x31  5.13         plane+child+strips -              68202     110733    1.60     18.9  1.9e-15
     65x64x64  5.13         plane+child+strips -             203027     264976    1.29     59.1  1.5e-15
   65x135x255  5.13         plane+child+strips -            3021575    5550550    1.81     39.1  2.7e-15
   65x259x507  5.13         plane+child+strips -           12782838   30383031    2.37     38.4  2.8e-15
     67x64x64  67           plane+child -             260800    1000421    3.77     47.5  1.6e-15
   67x131x251  67           plane+child -            6181513   18237906    2.93     18.8  3.4e-15
   67x257x509  67           plane+child -           28579725   78611900    2.73     17.7  3.2e-15
     70x18x30  2.5.7        plane+child+strips -              33113      40341    1.02     43.4  1.5e-15
     70x64x64  2.5.7        plane+child+strips -             233869     281804    1.18     55.6  1.2e-15
   70x130x250  2.5.7        plane+child+strips -            2942088    2531162    0.84     40.8  2.0e-15
   70x270x510  2.5.7        plane+child+strips -           12530850   21164369    1.67     44.6  2.5e-15
    106x64x64  2.53         plane+child+strips -             560722    1096089    1.90     36.3  2.0e-15
  106x134x254  2.53         plane+child+strips -            8365350   21075138    2.43     23.5  3.2e-15
  106x262x511  2.53         plane+child+strips -           47754650  209942481    4.31     17.7  3.3e-15
    128x16x16  2^7          plane+child+strips -              26143      35673    1.24     47.0  1.0e-15
  128x128x128  2^7          plane+child+strips -            1972400    2753056    1.31     55.8  1.6e-15
  128x256x256  2^7          plane+child+strips -            9400950   15102294    1.51     51.3  1.4e-15
      130x6x6  2.5.13       child  -               4565      15843    3.40     31.2  1.4e-15
    130x34x62  2.5.13       plane+child+strips -             416121     655343    1.55     29.7  2.2e-15
  130x128x128  2.5.13       plane+child+strips -            2179125    2674594    1.20     51.4  2.1e-15
    131x53x61  131          plane+child -            1139878    3474411    2.75     17.4  4.2e-15
  131x128x128  131          plane+child -            2896450    7196400    2.46     39.0  2.3e-15
  134x128x128  2.67         plane+child+strips -            3019538    7634350    2.42     38.3  1.8e-15
      135x5x7  3^3.5        child  -               4745      14538    3.05     30.4  1.2e-15
    135x35x63  3^3.5        plane+child+strips -             294146     447100    1.49     46.0  1.7e-15
  135x128x128  3^3.5        plane+child+strips -            2245238    2916519    1.23     51.9  1.7e-15
    256x32x32  2^8          plane+child+strips -             188060     302277    1.50     62.7  1.1e-15
   257x67x127  257          plane+child -            6147013   18609931    2.98     18.7  2.9e-15
  257x131x251  257          plane+child -           25909563   63929281    2.42     18.8  3.7e-15
     259x9x15  7.37         plane+child+strips -              42871      92617    2.09     30.8  1.4e-15
   259x65x125  7.37         plane+child+strips -            3374913    5671650    1.65     32.7  2.2e-15
  259x135x255  7.37         plane+child+strips -           14055675   35223956    2.48     36.6  2.6e-15
  262x106x122  2.131        plane+child+strips -            7843663   32745350    4.11     23.4  2.9e-15
  262x134x254  2.131        plane+child+strips -           21989950   80621575    3.65     23.4  3.3e-15
    270x10x14  2.3^3.5      plane+child+strips -              36061      55897    1.49     39.8  1.3e-15
   270x70x126  2.3^3.5      plane+child+strips -            2514850    3169100    1.08     50.1  2.0e-15
  270x130x250  2.3^3.5      plane+child+strips -           10950438   12922962    1.12     46.2  2.5e-15
    512x64x64  2^9          plane+child+strips -            2126450    2831163    1.21     51.8  1.3e-15
  512x128x128  2^9          plane+child+strips -            9707275   15478063    1.51     49.7  1.4e-15
  514x128x128  2.257        plane+child+strips -           13067713   30387494    2.30     37.1  2.0e-15
    516x18x30  2^2.3.43     plane+child+strips -             297871     677428    2.21     42.3  1.9e-15
  516x128x128  2^2.3.43     plane+child+strips -           11625688   22785463    1.95     41.8  1.9e-15
  521x128x128  521          plane+child -           13187025   30991425    2.33     37.3  2.7e-15
    525x17x31  3.5^2.7      plane+child+strips -             539864     922039    1.66     23.2  2.1e-15
  525x128x128  3.5^2.7      plane+child+strips -           10599725   13446937    1.24     46.7  2.0e-15
 1027x106x122  13.79        plane+child+strips -           33969350  116129044    3.40     23.1  3.4e-15
   1029x35x63  3.7^3        plane+child+strips -            3111250    4253150    1.35     38.5  2.0e-15
  1029x65x125  3.7^3        plane+child+strips -           14079575   16150981    1.14     34.1  2.3e-15
   1031x53x61  1031         plane+child -           12621650   28606131    2.23     14.3  5.2e-15
  1031x67x127  1031         plane+child -           33458075   77861344    2.29     15.1  4.6e-15
   1200x34x62  2^4.3.5^2    plane+child+strips -            4411100    6145031    1.38     30.5  2.3e-15
  1200x70x126  2^4.3.5^2    plane+child+strips -           15799575   16578000    1.03     39.1  2.1e-15
   2048x64x64  2^11         plane+child+strips -           12172775   14988638    1.22     39.6  1.4e-15
```


## by route (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 plane+child+strips              46      0      1   1.08   1.50   2.48    1.60
 child                           20      0      0   2.25   4.08   9.72    4.21
 plane+child                     19      0      0   1.41   2.33   3.34    2.22
 ALL                             85      0      1   1.16   2.08   4.74    2.16
```


## by column class (N1) (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 even column                     30      0      1   1.08   1.93   6.19    2.04
 odd column                      21      0      0   1.16   1.66   3.40    1.90
 pow2 column                     18      0      0   1.21   1.51   9.72    2.08
 prime column                    16      0      0   2.23   2.76   5.32    2.96
 ALL                             85      0      1   1.16   2.08   4.74    2.16
```


## by size (points) (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 > 65536 points                  52      0      1   1.12   1.65   3.26    1.80
 4097..65536                     20      0      0   1.24   1.91   3.34    1.89
 257..1024                       10      0      0   3.70   6.38  10.45    6.19
 1025..4096                       3      0      0   2.42   4.45   4.74    3.71
 ALL                             85      0      1   1.16   2.08   4.74    2.16
```


worst 10: 70x130x250 (plane+child+strips 0.84), 35x65x125 (plane+child+strips 1.01), 70x18x30 (plane+child+strips 1.02), 1200x70x126 (plane+child+strips 1.03), 32x256x256 (plane+child 1.06), 270x70x126 (plane+child+strips 1.08), 270x130x250 (plane+child+strips 1.12), 1029x65x125 (plane+child+strips 1.14), 35x32x32 (plane+child+strips 1.16), 70x64x64 (plane+child+strips 1.18)
best 5: 2x16x16 (child 10.45), 32x4x4 (child 9.72), 9x8x8 (child 9.32), 10x8x8 (child 8.17), 18x6x6 (child 6.57)
