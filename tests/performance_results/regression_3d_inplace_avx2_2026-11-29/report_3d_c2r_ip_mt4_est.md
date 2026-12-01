# gauntlet report (3D)

run: `regression_3d_inplace_avx2_2026-11-29`  contract: 3D c2r interleaved, natural, in place, K=1_c2r_ip_mt4_est  cells: 85 listed, 85 benched, comparator: MKL DFTI 3D (in place)

control cell 64x64x64: 4 readings, 0.943..0.953

threaded plans that ran serial (engaged = 0 at both flips): 10: 10x8x8, 17x5x7, 18x6x6, 2x16x16, 32x4x4, 5x9x15, 65x3x3, 6x10x14, 8x8x8, 9x8x8


## every shape

```
        shape  N1 factors   route  served       ours ns     cmp ns       x   GFLOPS   rt err
      2x16x16  2            child  -                309       3291   10.16     37.3  4.5e-16
      4x32x32  2^2          plane+child+strips -               3569       4519    1.22     34.4  5.6e-16
       5x9x15  5            child  -               1128       2237    1.78     14.1  8.4e-16
      6x10x14  2.3          child  -               1111       2309    2.03     18.4  6.7e-16
        8x8x8  2^3          child  -                428        558    1.30     26.9  4.5e-16
      8x64x64  2^3          plane+child+strips -              15654      17504    1.11     78.5  8.9e-16
        9x8x8  3^2          child  -                496       2139    4.12     26.6  6.2e-16
      9x17x31  3^2          plane+child+strips -               6507      10683    1.57     22.3  1.5e-15
       10x8x8  2.5          child  -                570       2192    3.76     26.2  5.3e-16
     10x18x30  2.5          plane+child+strips -               5330       4596    0.84     31.4  1.1e-15
     16x16x16  2^4          plane+child+strips -               2915       2973    1.00     42.2  6.7e-16
   16x128x128  2^4          plane+child -              84027      85243    1.00    140.4  1.2e-15
       17x5x7  17           child  -               1085       2654    2.41     12.6  8.9e-16
     17x16x16  17           plane+child+strips -               3203       4711    1.42     41.1  1.0e-15
     17x35x63  17           plane+child+strips -              24904      39524    1.57     57.2  1.6e-15
       18x6x6  2.3^2        child  -                814       2587    2.88     18.6  7.0e-16
     18x16x16  2.3^2        plane+child+strips -               3389       3665    1.06     41.4  8.9e-16
     18x34x62  2.3^2        plane+child+strips -              33319      44639    1.33     43.3  1.6e-15
       32x4x4  2^5          child  -                599       3342    5.48     19.2  4.4e-16
     32x32x32  2^5          plane+child -              15692      18215    1.03     78.3  7.8e-16
   32x256x256  2^5          plane+child -             915263     865062    0.93    120.3  1.2e-15
     34x10x14  2.17         plane+child+strips -               4762       5940    1.23     30.5  1.1e-15
     34x32x32  2.17         plane+child+strips -              20588      29624    1.37     63.8  1.3e-15
    34x70x126  2.17         plane+child+strips -             162438     198215    1.20     84.0  1.7e-15
      35x9x15  5.7          plane+child+strips -               5399       5555    1.02     26.7  1.1e-15
     35x32x32  5.7          plane+child+strips -              19754      20985    1.04     68.6  9.8e-16
    35x65x125  5.7          plane+child+strips -             185107     178814    0.95     69.6  1.8e-15
     53x32x32  53           plane+child -              32816      89022    2.54     65.0  1.6e-15
    53x67x127  53           plane+child -             557687    1856724    3.32     38.0  2.7e-15
       64x8x8  2^6          plane+child -               4176       6521    1.51     29.4  6.7e-16
     64x64x64  2^6          plane+child -             104593     102480    0.92    112.8  1.1e-15
       65x3x3  5.13         child  -               1765       5135    2.66      7.6  1.0e-15
     65x17x31  5.13         plane+child+strips -              39341      59929    1.47     32.8  1.9e-15
     65x64x64  5.13         plane+child+strips -             118080     110007    0.93    101.6  1.5e-15
   65x135x255  5.13         plane+child+strips -            1309537    2673206    2.04     90.1  2.7e-15
   65x259x507  5.13         plane+child+strips -            7566025   14019037    1.81     64.9  2.8e-15
     67x64x64  67           plane+child -             140536     486243    3.44     88.2  1.6e-15
   67x131x251  67           plane+child -            3054263    8668750    2.77     38.0  3.4e-15
   67x257x509  67           plane+child -           16542763   38282012    2.26     30.5  3.2e-15
     70x18x30  2.5.7        plane+child+strips -              41544      25558    0.60     34.6  1.3e-15
     70x64x64  2.5.7        plane+child+strips -             151769     114523    0.74     85.6  1.2e-15
   70x130x250  2.5.7        plane+child+strips -            1398500     983331    0.66     85.9  2.0e-15
   70x270x510  2.5.7        plane+child+strips -            8694675   10474087    1.16     64.3  2.5e-15
    106x64x64  2.53         plane+child+strips -             269089     497261    1.83     75.5  2.0e-15
  106x134x254  2.53         plane+child+strips -            4396825    9917731    2.22     44.7  3.2e-15
  106x262x511  2.53         plane+child+strips -           27728575  104250444    3.74     30.4  3.3e-15
    128x16x16  2^7          plane+child+strips -              23692      23460    0.96     51.9  1.0e-15
  128x128x128  2^7          plane+child+strips -             970300     792506    0.80    113.5  1.6e-15
  128x256x256  2^7          plane+child+strips -            5599463    5461193    0.96     86.1  1.4e-15
      130x6x6  2.5.13       plane+child+strips -               9725      10277    1.05     14.7  1.4e-15
    130x34x62  2.5.13       plane+child+strips -             217157     282614    1.30     57.0  2.2e-15
  130x128x128  2.5.13       plane+child+strips -             932700     845406    0.90    120.0  2.1e-15
    131x53x61  131          plane+child -             559589    1648433    2.93     35.4  4.2e-15
  131x128x128  131          plane+child -            1207587    2728562    2.25     93.5  2.3e-15
  134x128x128  2.67         plane+child+strips -            1295850    3029281    2.31     89.2  1.8e-15
      135x5x7  3^3.5        plane+child+strips -              11116       9496    0.82     13.0  1.2e-15
    135x35x63  3^3.5        plane+child+strips -             198946     193554    0.95     68.0  1.7e-15
  135x128x128  3^3.5        plane+child+strips -            1067950     874837    0.82    109.1  1.7e-15
    256x32x32  2^8          plane+child+strips -             130153     136293    1.03     90.6  1.0e-15
   257x67x127  257          plane+child -            2752450    8809918    3.17     41.8  2.9e-15
  257x131x251  257          plane+child -           13749688   31364106    2.27     35.4  3.7e-15
     259x9x15  7.37         plane+child+strips -              41690      69412    1.60     31.6  1.5e-15
   259x65x125  7.37         plane+child+strips -            1559863    2647950    1.67     70.8  2.2e-15
  259x135x255  7.37         plane+child+strips -            7474925   16746006    2.24     68.8  2.6e-15
  262x106x122  2.131        plane+child+strips -            3834262   15822175    4.10     47.9  2.9e-15
  262x134x254  2.131        plane+child+strips -           11457250   38872562    3.39     44.9  3.3e-15
    270x10x14  2.3^3.5      plane+child+strips -              42209      36965    0.87     34.0  1.3e-15
   270x70x126  2.3^3.5      plane+child+strips -            1281387    1207574    0.94     98.4  2.0e-15
  270x130x250  2.3^3.5      plane+child+strips -            6470412    5862919    0.90     78.2  2.5e-15
    512x64x64  2^9          plane+child+strips -             905487    1134512    1.25    121.6  1.3e-15
  512x128x128  2^9          plane+child+strips -            5159388    6106062    1.18     93.5  1.4e-15
  514x128x128  2.257        plane+child+strips -            6818200   14159668    2.05     71.0  2.0e-15
    516x18x30  2^2.3.43     plane+child+strips -             259650     361178    1.37     48.5  2.1e-15
  516x128x128  2^2.3.43     plane+child+strips -            6345900   10130594    1.59     76.6  1.9e-15
  521x128x128  521          plane+child -            8013600   14227931    1.76     61.3  2.7e-15
    525x17x31  3.5^2.7      plane+child+strips -             294243     470489    1.59     42.5  2.1e-15
  525x128x128  3.5^2.7      plane+child+strips -            5602613    5755762    1.01     88.4  2.0e-15
 1027x106x122  13.79        plane+child+strips -           17828637   56868963    3.13     44.1  3.4e-15
   1029x35x63  3.7^3        plane+child+strips -            1447050    1779662    1.23     82.8  2.0e-15
  1029x65x125  3.7^3        plane+child+strips -            7616875    7693200    0.98     63.1  2.3e-15
   1031x53x61  1031         plane+child -            6510025   14082731    1.87     27.7  5.2e-15
  1031x67x127  1031         plane+child -           18024875   37954600    2.10     28.1  4.6e-15
   1200x34x62  2^4.3.5^2    plane+child+strips -            2069612    2687744    1.27     65.0  2.3e-15
  1200x70x126  2^4.3.5^2    plane+child+strips -            8200875    8366137    1.02     75.3  2.1e-15
   2048x64x64  2^11         plane+child+strips -            5966562    7009087    1.10     80.8  1.4e-15
```


## by route (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 plane+child+strips              58      3     18   0.82   1.19   2.24    1.28
 plane+child                     17      0      3   0.93   2.25   3.32    1.94
 child                           10      0      0   1.78   2.77  10.16    3.07
 ALL                             85      3     21   0.90   1.37   3.32    1.54
```


## by column class (N1) (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 even column                     30      3      8   0.84   1.29   3.74    1.43
 odd column                      21      0      6   0.93   1.47   2.66    1.44
 pow2 column                     18      0      7   0.92   1.06   5.48    1.32
 prime column                    16      0      0   1.57   2.27   3.32    2.29
 ALL                             85      3     21   0.90   1.37   3.32    1.54
```


## by size (points) (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 > 65536 points                  52      2     15   0.90   1.34   3.17    1.52
 4097..65536                     20      1      5   0.84   1.09   1.60    1.17
 257..1024                       10      0      0   1.78   2.77  10.16    3.07
 1025..4096                       3      0      1   1.00   1.22   1.51    1.22
 ALL                             85      3     21   0.90   1.37   3.32    1.54
```


worst 10: 70x18x30 (plane+child+strips 0.60), 70x130x250 (plane+child+strips 0.66), 70x64x64 (plane+child+strips 0.74), 128x128x128 (plane+child+strips 0.80), 135x128x128 (plane+child+strips 0.82), 135x5x7 (plane+child+strips 0.82), 10x18x30 (plane+child+strips 0.84), 270x10x14 (plane+child+strips 0.87), 270x130x250 (plane+child+strips 0.90), 130x128x128 (plane+child+strips 0.90)
best 5: 2x16x16 (child 10.16), 32x4x4 (child 5.48), 9x8x8 (child 4.12), 262x106x122 (plane+child+strips 4.10), 10x8x8 (child 3.76)
