# gauntlet report (3D)

run: `regression_3d_avx2_2026-12-24`  contract: 3D r2c interleaved, natural, out of place, K=1_r2c_mt8_est  cells: 85 listed, 85 benched, comparator: MKL DFTI 3D (out of place)

control cell 64x64x64: 4 readings, 1.136..1.503

threaded plans that ran serial (engaged = 0 at both flips): 20: 10x18x30, 10x8x8, 130x6x6, 135x5x7, 16x16x16, 17x16x16, 17x5x7, 18x16x16, 18x6x6, 2x16x16, 32x4x4, 34x10x14, 35x9x15, 4x32x32, 5x9x15, 64x8x8, 65x3x3, 6x10x14, 8x8x8, 9x8x8


## every shape

```
        shape  N1 factors   route  served       ours ns     cmp ns       x   GFLOPS   rt err
      2x16x16  2            child  -                229       6003   25.82     50.4  2.7e-16
      4x32x32  2^2          child  -               2338       8351    3.38     52.6  2.6e-16
       5x9x15  5            child  -                432       4515   10.00     36.7  5.0e-16
      6x10x14  2.3          child  -                468       3957    8.43     43.6  3.4e-16
        8x8x8  2^3          child  -                257        319    1.24     44.8  2.7e-16
      8x64x64  2^3          plane+child -              11995      15733    1.30    102.4  3.4e-16
        9x8x8  3^2          child  -                322       2485    7.51     41.0  2.6e-16
      9x17x31  3^2          plane+child -               5348       7613    1.40     27.1  6.9e-16
       10x8x8  2.5          child  -                336       2594    7.25     44.4  3.7e-16
     10x18x30  2.5          child  -               3693       4224    1.10     45.3  5.0e-16
     16x16x16  2^4          child  -               2172       3227    1.41     56.6  1.9e-16
   16x128x128  2^4          plane+child -              57520      70630    1.22    205.1  4.0e-16
       17x5x7  17           child  -                503       4806    9.41     27.3  4.5e-16
     17x16x16  17           child  -               2842       4554    1.53     46.3  5.4e-16
     17x35x63  17           plane+child -              15773      25104    1.56     90.3  5.9e-16
       18x6x6  2.3^2        child  -                508       4698    8.85     29.8  4.5e-16
     18x16x16  2.3^2        child  -               3330       4027    1.18     42.1  4.3e-16
     18x34x62  2.3^2        plane+payonce+stages -              18881      27330    1.42     76.4  7.9e-16
       32x4x4  2^5          child  -                431       5770   12.73     26.7  2.4e-16
     32x32x32  2^5          plane+child -              11089      13078    1.07    110.8  3.9e-16
   32x256x256  2^5          plane+child -             553150     600738    1.08    199.0  4.6e-16
     34x10x14  2.17         child  -               4600       5053    1.07     31.6  5.0e-16
     34x32x32  2.17         plane+payonce+stages -              13955      22478    1.52     94.1  5.7e-16
    34x70x126  2.17         plane+payonce+stages -              92508     152465    1.43    147.4  7.4e-16
      35x9x15  5.7          child  -               4341       3602    0.79     33.2  5.6e-16
     35x32x32  5.7          plane+payonce+stages -              13269      15263    1.06    102.2  4.3e-16
    35x65x125  5.7          plane+payonce+stages -             102007     146635    1.28    126.3  6.7e-16
     53x32x32  53           plane+child -              22442      51267    2.16     95.1  7.5e-16
    53x67x127  53           plane+child -             290050     902856    2.92     73.0  1.2e-15
       64x8x8  2^6          child  -               2684       7155    2.61     45.8  2.5e-16
     64x64x64  2^6          plane+child -              56773      67433    1.18    207.8  4.2e-16
       65x3x3  5.13         child  -               1341       7526    5.44     10.0  5.4e-16
     65x17x31  5.13         plane+payonce+stages -              22377      30272    1.35     57.7  8.6e-16
     65x64x64  5.13         plane+payonce+stages -              65193      87476    1.16    184.0  6.2e-16
   65x135x255  5.13         plane+child+strips -             784813    1346581    1.62    150.4  9.8e-16
   65x259x507  5.13         plane+child+strips -            5099438    8698994    1.68     96.3  9.7e-16
     67x64x64  67           plane+child -              80821     265346    3.23    153.4  6.4e-16
   67x131x251  67           plane+child -            1486900    4739131    3.02     78.0  1.2e-15
   67x257x509  67           plane+child -            7582200   21535700    2.82     66.6  1.1e-15
     70x18x30  2.5.7        plane+payonce+stages -              15361      16794    1.03     93.5  6.6e-16
     70x64x64  2.5.7        plane+payonce+stages -              71723      76557    1.05    181.2  4.9e-16
   70x130x250  2.5.7        plane+child+strips -             714625     683225    0.94    168.1  7.8e-16
   70x270x510  2.5.7        plane+child+strips -            5799713    6487612    1.08     96.4  7.8e-16
    106x64x64  2.53         plane+child+strips -             177544     277183    1.49    114.5  7.1e-16
  106x134x254  2.53         plane+child+strips -            2147538    5513425    2.41     91.5  9.6e-16
  106x262x511  2.53         plane+child+strips -           14634350   57443675    3.90     57.6  9.7e-16
    128x16x16  2^7          plane+payonce+stages -              14426      16351    1.10     85.2  3.4e-16
  128x128x128  2^7          plane+child+strips -             522288     569444    1.02    210.8  4.4e-16
  128x256x256  2^7          plane+child+strips -            3997638    4269475    1.06    120.7  4.5e-16
      130x6x6  2.5.13       child  -               4828       9623    1.93     29.5  6.1e-16
    130x34x62  2.5.13       plane+payonce+stages -              90271     146146    1.59    137.1  8.4e-16
  130x128x128  2.5.13       plane+child+strips -             579300     606194    1.02    193.2  6.8e-16
    131x53x61  131          plane+child -             282744     815628    2.75     70.0  1.5e-15
  131x128x128  131          plane+child -             676150    1510338    2.22    166.9  7.4e-16
  134x128x128  2.67         plane+child+strips -             762375    1696556    2.22    151.7  7.5e-16
      135x5x7  3^3.5        child  -               4491      10585    2.24     32.1  4.8e-16
    135x35x63  3^3.5        plane+payonce+stages -              83954     127223    1.09    161.2  6.7e-16
  135x128x128  3^3.5        plane+child+strips -             573288     574225    0.93    203.3  5.7e-16
    256x32x32  2^8          plane+payonce+stages -              68213      86786    1.26    172.9  3.8e-16
   257x67x127  257          plane+child -            1326200    4574231    3.29     86.8  1.1e-15
  257x131x251  257          plane+child -            6445550   17387175    2.50     75.4  1.1e-15
     259x9x15  7.37         plane+payonce+stages -              15639      39272    2.38     84.4  5.9e-16
   259x65x125  7.37         plane+child+strips -             887238    1439675    1.45    124.5  8.3e-16
  259x135x255  7.37         plane+child+strips -            4734150    9106294    1.86    108.7  8.5e-16
  262x106x122  2.131        plane+child+strips -            1947075    8392525    4.21     94.4  9.7e-16
  262x134x254  2.131        plane+child+strips -            6360063   21150781    3.30     80.9  1.1e-15
    270x10x14  2.3^3.5      plane+payonce+stages -              17672      23706    1.31     81.3  5.8e-16
   270x70x126  2.3^3.5      plane+child+strips -             667950     768194    1.09    188.8  7.1e-16
  270x130x250  2.3^3.5      plane+child+strips -            4291575    4358256    1.01    117.9  7.6e-16
    512x64x64  2^9          plane+child+strips -             535588     713175    1.32    205.6  4.4e-16
  512x128x128  2^9          plane+child+strips -            3718450    4700319    1.24    129.7  5.3e-16
  514x128x128  2.257        plane+child+strips -            4522275    9334100    2.03    107.1  7.0e-16
    516x18x30  2^2.3.43     plane+payonce+stages -              89864     193475    2.13    140.2  6.3e-16
  516x128x128  2^2.3.43     plane+child+strips -            4206638    6806544    1.52    115.6  7.5e-16
  521x128x128  521          plane+child -            4520988    9132212    1.89    108.7  1.3e-15
    525x17x31  3.5^2.7      plane+payonce+stages -             126214     220414    1.72     99.1  7.5e-16
  525x128x128  3.5^2.7      plane+child+strips -            3991800    4653456    1.15    124.1  8.1e-16
 1027x106x122  13.79        plane+child+strips -            9909400   31197194    3.09     79.3  1.1e-15
   1029x35x63  3.7^3        plane+child+strips -             760138     920113    1.15    157.6  6.2e-16
  1029x65x125  3.7^3        plane+child+strips -            4728838    4791119    1.00    101.6  8.3e-16
   1031x53x61  1031         plane+child -            3054775    7324725    2.30     59.1  1.8e-15
  1031x67x127  1031         plane+child -            8858225   20103825    2.22     57.1  1.7e-15
   1200x34x62  2^4.3.5^2    plane+child+strips -             993738    1349669    1.35    135.4  7.2e-16
  1200x70x126  2^4.3.5^2    plane+child+strips -            6575650    6254237    0.93     93.9  7.5e-16
   2048x64x64  2^11         plane+child+strips -            4515050    5081625    1.07    106.8  4.4e-16
```


## by route (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 plane+child+strips              29      0      4   0.94   1.32   3.30    1.49
 child                           20      1      1   1.10   2.99  12.73    3.50
 plane+child                     19      0      0   1.08   2.22   3.23    1.97
 plane+payonce+stages            17      0      0   1.05   1.31   2.13    1.36
 ALL                             85      1      5   1.03   1.52   5.44    1.90
```


## by column class (N1) (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 even column                     30      0      2   1.02   1.46   7.25    1.79
 odd column                      21      1      3   1.00   1.40   3.09    1.62
 pow2 column                     18      0      0   1.06   1.24  12.73    1.77
 prime column                    16      0      0   1.56   2.63   9.41    2.85
 ALL                             85      1      5   1.03   1.52   5.44    1.90
```


## by size (points) (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 > 65536 points                  52      0      4   1.02   1.47   3.09    1.63
 4097..65536                     20      1      1   1.06   1.33   2.24    1.37
 257..1024                       10      0      0   5.44   8.64  25.82    7.82
 1025..4096                       3      0      0   1.41   2.61   3.38    2.32
 ALL                             85      1      5   1.03   1.52   5.44    1.90
```


worst 10: 35x9x15 (child 0.79), 135x128x128 (plane+child+strips 0.93), 1200x70x126 (plane+child+strips 0.93), 70x130x250 (plane+child+strips 0.94), 1029x65x125 (plane+child+strips 1.00), 270x130x250 (plane+child+strips 1.01), 130x128x128 (plane+child+strips 1.02), 128x128x128 (plane+child+strips 1.02), 70x18x30 (plane+payonce+stages 1.03), 70x64x64 (plane+payonce+stages 1.05)
best 5: 2x16x16 (child 25.82), 32x4x4 (child 12.73), 5x9x15 (child 10.00), 17x5x7 (child 9.41), 18x6x6 (child 8.85)
