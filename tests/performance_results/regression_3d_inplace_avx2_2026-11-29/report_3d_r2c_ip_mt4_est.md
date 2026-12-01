# gauntlet report (3D)

run: `regression_3d_inplace_avx2_2026-11-29`  contract: 3D r2c interleaved, natural, in place, K=1_r2c_ip_mt4_est  cells: 85 listed, 85 benched, comparator: MKL DFTI 3D (in place)

control cell 64x64x64: 4 readings, 1.129..1.199

threaded plans that ran serial (engaged = 0 at both flips): 10: 10x8x8, 17x5x7, 18x6x6, 2x16x16, 32x4x4, 5x9x15, 65x3x3, 6x10x14, 8x8x8, 9x8x8


## every shape

```
        shape  N1 factors   route  served       ours ns     cmp ns       x   GFLOPS   rt err
      2x16x16  2            child  -                434       3507    6.04     26.5  2.7e-16
      4x32x32  2^2          plane+child+strips -               3135       4885    1.52     39.2  2.6e-16
       5x9x15  5            child  -                900       2309    2.44     17.6  5.0e-16
      6x10x14  2.3          child  -                906       2321    2.50     22.5  3.4e-16
        8x8x8  2^3          child  -                531        319    0.60     21.7  2.7e-16
      8x64x64  2^3          plane+child+strips -              12696      18707    1.47     96.8  3.4e-16
        9x8x8  3^2          child  -                609       2287    3.51     21.7  2.6e-16
      9x17x31  3^2          plane+child+strips -               6400      10022    1.54     22.6  6.9e-16
       10x8x8  2.5          child  -                658       2340    3.30     22.7  3.1e-16
     10x18x30  2.5          plane+child+strips -               4193       4250    0.92     39.9  5.0e-16
     16x16x16  2^4          plane+child+strips -               2684       2737    0.88     45.8  2.6e-16
   16x128x128  2^4          plane+child -              69553      81823    1.11    169.6  4.0e-16
       17x5x7  17           child  -                828       2782    3.30     16.6  4.5e-16
     17x16x16  17           plane+child+strips -               3220       4787    1.48     40.8  5.4e-16
     17x35x63  17           plane+child+strips -              23581      37285    1.56     60.4  5.9e-16
       18x6x6  2.3^2        child  -               1030       2637    2.52     14.7  4.0e-16
     18x16x16  2.3^2        plane+payonce+stages -               5875       3616    0.61     23.9  4.3e-16
     18x34x62  2.3^2        plane+payonce+stages -              26621      40335    1.51     54.2  7.9e-16
       32x4x4  2^5          child  -                922       3726    3.98     12.5  2.4e-16
     32x32x32  2^5          plane+child -              13502      18041    1.32     91.0  3.9e-16
   32x256x256  2^5          plane+child -             744550     818275    1.09    147.9  4.6e-16
     34x10x14  2.17         plane+payonce+stages -               6390       5283    0.80     22.8  5.0e-16
     34x32x32  2.17         plane+payonce+stages -              16486      25714    1.52     79.7  5.5e-16
    34x70x126  2.17         plane+payonce+stages -             151615     200069    1.31     90.0  7.4e-16
      35x9x15  5.7          plane+payonce+stages -               5707       4084    0.68     25.3  5.6e-16
     35x32x32  5.7          plane+payonce+stages -              15567      20913    1.31     87.1  3.7e-16
    35x65x125  5.7          plane+payonce+stages -             157486     166828    1.02     81.8  6.7e-16
     53x32x32  53           plane+child -              27744      83510    2.97     76.9  7.5e-16
    53x67x127  53           plane+child -             508962    1748643    3.23     41.6  1.2e-15
       64x8x8  2^6          plane+child -               3385       6817    1.98     36.3  2.5e-16
     64x64x64  2^6          plane+child -              77500      90753    1.12    152.2  4.2e-16
       65x3x3  5.13         child  -               1332       5776    4.30     10.1  5.4e-16
     65x17x31  5.13         plane+payonce+stages -              29458      48275    1.62     43.8  8.6e-16
     65x64x64  5.13         plane+payonce+stages -              97440     100676    0.97    123.1  6.2e-16
   65x135x255  5.13         plane+child+strips -            1256075    2253250    1.75     93.9  9.8e-16
   65x259x507  5.13         plane+child+strips -            6363463   12468506    1.95     77.2  9.7e-16
     67x64x64  67           plane+child -             117343     469932    3.95    105.6  6.4e-16
   67x131x251  67           plane+child -            2624950    8289656    3.15     44.2  1.2e-15
   67x257x509  67           plane+child -           12979063   36333619    2.79     38.9  1.1e-15
     70x18x30  2.5.7        plane+payonce+stages -              24282      18945    0.76     59.2  5.8e-16
     70x64x64  2.5.7        plane+payonce+stages -             110731     104396    0.94    117.4  4.9e-16
   70x130x250  2.5.7        plane+child+strips -            1060063     976081    0.85    113.3  7.8e-16
   70x270x510  2.5.7        plane+child+strips -            6513175    9393300    1.43     85.8  7.8e-16
    106x64x64  2.53         plane+child+strips -             268678     477872    1.75     75.7  7.1e-16
  106x134x254  2.53         plane+child+strips -            3666625    9741756    2.49     53.6  9.6e-16
  106x262x511  2.53         plane+child+strips -           23736225  100851793    4.17     35.5  9.7e-16
    128x16x16  2^7          plane+payonce+stages -              16040      18856    1.00     76.6  3.4e-16
  128x128x128  2^7          plane+child+strips -             727025     726574    1.00    151.4  4.4e-16
  128x256x256  2^7          plane+child+strips -            4879513    5354906    1.09     98.9  4.5e-16
      130x6x6  2.5.13       plane+payonce+stages -               6300      10771    1.64     22.6  6.1e-16
    130x34x62  2.5.13       plane+payonce+stages -             173714     251653    1.44     71.2  8.4e-16
  130x128x128  2.5.13       plane+child+strips -             814650     778275    0.95    137.4  6.8e-16
    131x53x61  131          plane+child -             513978    1548600    2.88     38.5  1.5e-15
  131x128x128  131          plane+child -            1033700    2606056    2.51    109.2  7.4e-16
  134x128x128  2.67         plane+child+strips -            1169700    2891581    2.47     98.8  7.5e-16
      135x5x7  3^3.5        plane+payonce+stages -               5925      11282    1.85     24.3  5.4e-16
    135x35x63  3^3.5        plane+payonce+stages -             142762     160281    1.00     94.8  6.7e-16
  135x128x128  3^3.5        plane+child+strips -             803675     800699    0.99    145.0  5.7e-16
    256x32x32  2^8          plane+payonce+stages -             106213     120653    1.13    111.1  3.9e-16
   257x67x127  257          plane+child -            2446650    8270037    3.36     47.1  1.1e-15
  257x131x251  257          plane+child -           11724975   29829474    2.53     41.5  1.1e-15
     259x9x15  7.37         plane+payonce+stages -              25080      52399    2.07     52.6  5.9e-16
   259x65x125  7.37         plane+child+strips -            1458925    2533344    1.64     75.7  8.3e-16
  259x135x255  7.37         plane+child+strips -            6981138   15818850    2.19     73.7  8.5e-16
  262x106x122  2.131        plane+child+strips -            3548438   15717387    4.21     51.8  9.7e-16
  262x134x254  2.131        plane+child+strips -           10659188   38959175    3.61     48.3  1.1e-15
    270x10x14  2.3^3.5      plane+payonce+stages -              23941      26140    1.08     60.0  7.5e-16
   270x70x126  2.3^3.5      plane+child+strips -            1022787    1198756    1.16    123.3  7.1e-16
  270x130x250  2.3^3.5      plane+child+strips -            5703050    6048643    1.04     88.7  7.6e-16
    512x64x64  2^9          plane+child+strips -             800625    1075156    1.33    137.5  4.4e-16
  512x128x128  2^9          plane+child+strips -            5017900    6215969    1.22     96.1  5.3e-16
  514x128x128  2.257        plane+child+strips -            6675600   13615819    2.04     72.6  7.0e-16
    516x18x30  2^2.3.43     plane+payonce+stages -             172921     304328    1.75     72.9  6.9e-16
  516x128x128  2^2.3.43     plane+child+strips -            5990150    9981081    1.62     81.2  7.5e-16
  521x128x128  521          plane+child -            6731425   13633081    1.95     73.0  1.3e-15
    525x17x31  3.5^2.7      plane+payonce+stages -             229614     385732    1.67     54.5  7.5e-16
  525x128x128  3.5^2.7      plane+child+strips -            5450850    5732775    1.05     90.9  8.1e-16
 1027x106x122  13.79        plane+child+strips -           17790725   55676631    3.07     44.2  1.1e-15
   1029x35x63  3.7^3        plane+child+strips -            1215475    1547212    1.22     98.5  6.2e-16
  1029x65x125  3.7^3        plane+child+strips -            6831788    7236794    0.98     70.4  8.3e-16
   1031x53x61  1031         plane+child -            5791463   13403394    2.31     31.2  1.8e-15
  1031x67x127  1031         plane+child -           15904850   35787219    2.22     31.8  1.7e-15
   1200x34x62  2^4.3.5^2    plane+child+strips -            1765225    2462650    1.39     76.2  7.2e-16
  1200x70x126  2^4.3.5^2    plane+child+strips -            7590713    8330162    1.07     81.3  7.5e-16
   2048x64x64  2^11         plane+child+strips -            5359350    6461544    1.16     90.0  4.4e-16
```


## by route (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 plane+child+strips              36      0      7   0.95   1.45   3.07    1.51
 plane+payonce+stages            22      3      7   0.76   1.22   1.75    1.19
 plane+child                     17      0      0   1.11   2.51   3.36    2.21
 child                           10      1      1   2.44   3.30   6.04    2.86
 ALL                             85      4     15   0.94   1.54   3.36    1.65
```


## by column class (N1) (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 even column                     30      2      7   0.85   1.47   3.61    1.54
 odd column                      21      1      4   0.98   1.62   3.07    1.55
 pow2 column                     18      1      4   0.88   1.15   3.98    1.35
 prime column                    16      0      0   1.56   2.66   3.36    2.58
 ALL                             85      4     15   0.94   1.54   3.36    1.65
```


## by size (points) (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 > 65536 points                  52      0      7   0.99   1.53   3.23    1.66
 4097..65536                     20      3      6   0.76   1.48   2.07    1.29
 257..1024                       10      1      1   2.44   3.30   6.04    2.86
 1025..4096                       3      0      1   0.88   1.52   1.98    1.38
 ALL                             85      4     15   0.94   1.54   3.36    1.65
```


worst 10: 8x8x8 (child 0.60), 18x16x16 (plane+payonce+stages 0.61), 35x9x15 (plane+payonce+stages 0.68), 70x18x30 (plane+payonce+stages 0.76), 34x10x14 (plane+payonce+stages 0.80), 70x130x250 (plane+child+strips 0.85), 16x16x16 (plane+child+strips 0.88), 10x18x30 (plane+child+strips 0.92), 70x64x64 (plane+payonce+stages 0.94), 130x128x128 (plane+child+strips 0.95)
best 5: 2x16x16 (child 6.04), 65x3x3 (child 4.30), 262x106x122 (plane+child+strips 4.21), 106x262x511 (plane+child+strips 4.17), 32x4x4 (child 3.98)
