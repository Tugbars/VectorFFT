# gauntlet report (3D)

run: `regression_3d_avx2_2026-12-24`  contract: 3D c2r interleaved, natural, out of place, K=1_c2r_mt8_est  cells: 85 listed, 85 benched, comparator: MKL DFTI 3D (out of place)

control cell 64x64x64: 4 readings, 1.307..1.330

threaded plans that ran serial (engaged = 0 at both flips): 20: 10x18x30, 10x8x8, 130x6x6, 135x5x7, 16x16x16, 17x16x16, 17x5x7, 18x16x16, 18x6x6, 2x16x16, 32x4x4, 34x10x14, 35x9x15, 4x32x32, 5x9x15, 64x8x8, 65x3x3, 6x10x14, 8x8x8, 9x8x8


## every shape

```
        shape  N1 factors   route  served       ours ns     cmp ns       x   GFLOPS   rt err
      2x16x16  2            child  -                227       5942   24.95     50.7  4.5e-16
      4x32x32  2^2          child  -               2053       8053    3.83     59.8  6.1e-16
       5x9x15  5            child  -                424       4486   10.49     37.4  8.4e-16
      6x10x14  2.3          child  -                431       4026    9.25     47.3  7.5e-16
        8x8x8  2^3          child  -                241        544    2.25     47.8  4.5e-16
      8x64x64  2^3          plane+child -              10120      20891    2.03    121.4  8.9e-16
        9x8x8  3^2          child  -                287       2274    7.82     46.0  6.2e-16
      9x17x31  3^2          plane+child -               5654       9005    1.54     25.6  1.5e-15
       10x8x8  2.5          child  -                311       2291    7.25     48.0  5.3e-16
     10x18x30  2.5          child  -               3671       4998    1.30     45.6  1.4e-15
     16x16x16  2^4          child  -               2072       3398    1.62     59.3  6.7e-16
   16x128x128  2^4          plane+child -              56347      72626    1.26    209.4  1.2e-15
       17x5x7  17           child  -                496       4632    9.22     27.6  8.8e-16
     17x16x16  17           child  -               2808       4582    1.57     46.8  1.0e-15
     17x35x63  17           plane+child -              15425      34796    2.10     92.3  1.6e-15
       18x6x6  2.3^2        child  -                482       4245    8.71     31.4  7.0e-16
     18x16x16  2.3^2        child  -               2591       3992    1.51     54.1  8.9e-16
     18x34x62  2.3^2        plane+child+strips -              20891      31615    1.48     69.1  1.6e-15
       32x4x4  2^5          child  -                415       5615   13.15     27.7  4.4e-16
     32x32x32  2^5          plane+child -               9733      13731    1.39    126.3  7.8e-16
   32x256x256  2^5          plane+child -             598750     670069    1.11    183.9  1.2e-15
     34x10x14  2.17         child  -               3705       6275    1.67     39.2  1.2e-15
     34x32x32  2.17         plane+child+strips -              12642      19963    1.41    103.9  1.3e-15
    34x70x126  2.17         plane+child+strips -              94600     122323    1.19    144.2  1.7e-15
      35x9x15  5.7          child  -               3633       5768    1.52     39.7  1.1e-15
     35x32x32  5.7          plane+child+strips -              12385      15874    1.24    109.5  9.5e-16
    35x65x125  5.7          plane+child+strips -             106186     127785    1.07    121.3  1.8e-15
     53x32x32  53           plane+child -              21912      47687    2.15     97.4  1.6e-15
    53x67x127  53           plane+child -             293913     981919    3.26     72.0  2.7e-15
       64x8x8  2^6          child  -               2525       5553    2.13     48.7  6.7e-16
     64x64x64  2^6          plane+child -              56647      83080    1.28    208.2  1.1e-15
       65x3x3  5.13         child  -               1550       6822    4.02      8.7  1.0e-15
     65x17x31  5.13         plane+child+strips -              25770      39836    1.53     50.1  1.9e-15
     65x64x64  5.13         plane+child+strips -              74573      82133    1.09    160.9  1.5e-15
   65x135x255  5.13         plane+child+strips -             890563    1675512    1.82    132.5  2.7e-15
   65x259x507  5.13         plane+child+strips -            5023938   10606156    2.07     97.8  2.8e-15
     67x64x64  67           plane+child -              83821     260828    3.10    147.9  1.6e-15
   67x131x251  67           plane+child -            1647938    5227244    3.06     70.4  3.4e-15
   67x257x509  67           plane+child -            8527063   22745825    2.60     59.3  3.2e-15
     70x18x30  2.5.7        plane+child+strips -              15984      20601    1.22     89.9  1.5e-15
     70x64x64  2.5.7        plane+child+strips -              78800     109361    1.10    164.9  1.2e-15
   70x130x250  2.5.7        plane+child+strips -             848238     836700    0.98    141.6  2.0e-15
   70x270x510  2.5.7        plane+child+strips -            5003238    7788738    1.48    111.7  2.5e-15
    106x64x64  2.53         plane+child+strips -             152989     343533    1.71    132.9  2.0e-15
  106x134x254  2.53         plane+child+strips -            2473700    6479319    2.54     79.4  3.2e-15
  106x262x511  2.53         plane+child+strips -           14723913   59866069    3.91     57.2  3.3e-15
    128x16x16  2^7          plane+child+strips -              15614      18547    1.14     78.7  1.0e-15
  128x128x128  2^7          plane+child+strips -             617838     702006    1.07    178.2  1.6e-15
  128x256x256  2^7          plane+child+strips -            4280813    4898325    1.08    112.7  1.4e-15
      130x6x6  2.5.13       child  -               4456       9086    1.95     32.0  1.4e-15
    130x34x62  2.5.13       plane+child+strips -             119243     198871    1.67    103.8  2.2e-15
  130x128x128  2.5.13       plane+child+strips -             663600     751456    1.09    168.7  2.1e-15
    131x53x61  131          plane+child -             310156     930244    2.95     63.8  4.2e-15
  131x128x128  131          plane+child -             750663    1630069    2.09    150.3  2.3e-15
  134x128x128  2.67         plane+child+strips -             847325    1854981    2.14    136.5  1.8e-15
      135x5x7  3^3.5        child  -               4466       8784    1.82     32.3  1.2e-15
    135x35x63  3^3.5        plane+child+strips -              95038     150200    1.57    142.4  1.7e-15
  135x128x128  3^3.5        plane+child+strips -             684550     858931    1.17    170.3  1.7e-15
    256x32x32  2^8          plane+child+strips -              71047      94856    1.31    166.0  1.1e-15
   257x67x127  257          plane+child -            1539863    5251619    3.35     74.8  2.9e-15
  257x131x251  257          plane+child -            7295163   19612750    2.55     66.6  3.7e-15
     259x9x15  7.37         plane+child+strips -              22896      53176    2.29     57.6  1.4e-15
   259x65x125  7.37         plane+child+strips -             959100    1825869    1.84    115.2  2.2e-15
  259x135x255  7.37         plane+child+strips -            5122863   10919119    2.06    100.5  2.6e-15
  262x106x122  2.131        plane+child+strips -            2265925    9065663    3.91     81.1  2.9e-15
  262x134x254  2.131        plane+child+strips -            6615925   21867425    3.22     77.8  3.3e-15
    270x10x14  2.3^3.5      plane+child+strips -              20463      34829    1.68     70.2  1.3e-15
   270x70x126  2.3^3.5      plane+child+strips -             869088     927356    0.96    145.1  2.0e-15
  270x130x250  2.3^3.5      plane+child+strips -            4604363    4827637    1.02    109.9  2.5e-15
    512x64x64  2^9          plane+child+strips -             646088     804987    1.23    170.4  1.3e-15
  512x128x128  2^9          plane+child+strips -            4682000    5024144    1.07    103.0  1.4e-15
  514x128x128  2.257        plane+child+strips -            5281775    9448238    1.64     91.7  2.0e-15
    516x18x30  2^2.3.43     plane+child+strips -             100850     260714    2.56    124.9  1.9e-15
  516x128x128  2^2.3.43     plane+child+strips -            5064163    7236431    1.37     96.0  1.9e-15
  521x128x128  521          plane+child -            5297275    9259200    1.66     92.8  2.7e-15
    525x17x31  3.5^2.7      plane+child+strips -             162171     294778    1.80     77.1  2.1e-15
  525x128x128  3.5^2.7      plane+child+strips -            4890425    4832812    0.98    101.3  2.0e-15
 1027x106x122  13.79        plane+child+strips -           10298450   33725625    3.24     76.3  3.4e-15
   1029x35x63  3.7^3        plane+child+strips -             914775    1271269    1.30    130.9  2.0e-15
  1029x65x125  3.7^3        plane+child+strips -            4630238    5967875    1.27    103.8  2.3e-15
   1031x53x61  1031         plane+child -            3409588    7900669    2.30     53.0  5.2e-15
  1031x67x127  1031         plane+child -            9031863   22984319    2.46     56.0  4.6e-15
   1200x34x62  2^4.3.5^2    plane+child+strips -            1215588    1735988    1.42    110.7  2.3e-15
  1200x70x126  2^4.3.5^2    plane+child+strips -            6617400    7221044    1.07     93.3  2.1e-15
   2048x64x64  2^11         plane+child+strips -            4416875    5954950    1.32    109.2  1.4e-15
```


## by route (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 plane+child+strips              46      0      3   1.07   1.39   2.56    1.52
 child                           20      0      0   1.52   3.04  13.15    3.84
 plane+child                     19      0      0   1.26   2.15   3.26    2.11
 ALL                             85      0      3   1.08   1.67   4.02    2.03
```


## by column class (N1) (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 even column                     30      0      2   1.07   1.58   7.25    1.90
 odd column                      21      0      1   1.09   1.57   3.24    1.77
 pow2 column                     18      0      0   1.07   1.32  13.15    1.94
 prime column                    16      0      0   1.66   2.58   9.22    2.92
 ALL                             85      0      3   1.08   1.67   4.02    2.03
```


## by size (points) (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 > 65536 points                  52      0      3   1.07   1.61   3.22    1.69
 4097..65536                     20      0      0   1.24   1.54   2.15    1.60
 257..1024                       10      0      0   4.02   8.96  24.95    8.16
 1025..4096                       3      0      0   1.62   2.13   3.83    2.36
 ALL                             85      0      3   1.08   1.67   4.02    2.03
```


worst 10: 270x70x126 (plane+child+strips 0.96), 70x130x250 (plane+child+strips 0.98), 525x128x128 (plane+child+strips 0.98), 270x130x250 (plane+child+strips 1.02), 512x128x128 (plane+child+strips 1.07), 35x65x125 (plane+child+strips 1.07), 128x128x128 (plane+child+strips 1.07), 1200x70x126 (plane+child+strips 1.07), 128x256x256 (plane+child+strips 1.08), 65x64x64 (plane+child+strips 1.09)
best 5: 2x16x16 (child 24.95), 32x4x4 (child 13.15), 5x9x15 (child 10.49), 6x10x14 (child 9.25), 17x5x7 (child 9.22)
