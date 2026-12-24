# gauntlet report (3D)

run: `regression_3d_avx2_2026-12-24`  contract: 3D r2c interleaved, natural, out of place, K=1_r2c_mt4_est  cells: 85 listed, 85 benched, comparator: MKL DFTI 3D (out of place)

control cell 64x64x64: 6 readings, 0.930..1.245

threaded plans that ran serial (engaged = 0 at both flips): 20: 10x18x30, 10x8x8, 130x6x6, 135x5x7, 16x16x16, 17x16x16, 17x5x7, 18x16x16, 18x6x6, 2x16x16, 32x4x4, 34x10x14, 35x9x15, 4x32x32, 5x9x15, 64x8x8, 65x3x3, 6x10x14, 8x8x8, 9x8x8


## every shape

```
        shape  N1 factors   route  served       ours ns     cmp ns       x   GFLOPS   rt err
      2x16x16  2            child  -                235       3491   14.48     49.0  2.7e-16
      4x32x32  2^2          child  -               2327       5410    2.22     52.8  2.6e-16
       5x9x15  5            child  -                432       2191    5.05     36.7  5.0e-16
      6x10x14  2.3          child  -                478       2446    4.99     42.7  3.4e-16
        8x8x8  2^3          child  -                257        321    1.24     44.8  2.7e-16
      8x64x64  2^3          plane+child -              14346      21929    1.52     85.7  3.4e-16
        9x8x8  3^2          child  -                316       2332    7.29     41.8  2.6e-16
      9x17x31  3^2          plane+child -               7026      10448    1.39     20.6  6.9e-16
       10x8x8  2.5          child  -                335       2304    6.62     44.5  3.7e-16
     10x18x30  2.5          child  -               3606       4826    1.18     46.4  5.0e-16
     16x16x16  2^4          child  -               2084       4262    2.01     59.0  1.9e-16
   16x128x128  2^4          plane+child -             101860     107840    0.96    115.8  4.0e-16
       17x5x7  17           child  -                502       2764    5.23     27.3  4.5e-16
     17x16x16  17           child  -               2823       5375    1.84     46.6  5.4e-16
     17x35x63  17           plane+child -              18052      34047    1.73     78.9  5.9e-16
       18x6x6  2.3^2        child  -                500       2611    5.02     30.3  4.5e-16
     18x16x16  2.3^2        child  -               3351       4064    1.20     41.8  4.3e-16
     18x34x62  2.3^2        plane+payonce+stages -              23914      38593    1.54     60.3  7.9e-16
       32x4x4  2^5          child  -                423       3717    8.50     27.2  2.4e-16
     32x32x32  2^5          plane+child -              10415      14348    1.34    118.0  3.9e-16
   32x256x256  2^5          plane+child -            1176525    1082819    0.89     93.6  4.6e-16
     34x10x14  2.17         child  -               4609       6581    1.40     31.5  5.0e-16
     34x32x32  2.17         plane+payonce+stages -              15302      23083    1.48     85.8  5.7e-16
    34x70x126  2.17         plane+payonce+stages -             166969     224558    1.33     81.7  7.4e-16
      35x9x15  5.7          child  -               4262       4704    1.02     33.8  5.6e-16
     35x32x32  5.7          plane+payonce+stages -              14286      16813    1.13     94.9  4.3e-16
    35x65x125  5.7          plane+payonce+stages -             187079     178582    0.91     68.8  6.7e-16
     53x32x32  53           plane+child -              26977      83029    3.03     79.1  7.5e-16
    53x67x127  53           plane+child -             540100    1781800    3.05     39.2  1.2e-15
       64x8x8  2^6          child  -               2540       7693    3.01     48.4  2.5e-16
     64x64x64  2^6          plane+child -              93313     105330    0.81    126.4  4.2e-16
       65x3x3  5.13         child  -               1352       5725    3.97      9.9  5.4e-16
     65x17x31  5.13         plane+payonce+stages -              30078      48447    1.51     42.9  8.6e-16
     65x64x64  5.13         plane+payonce+stages -             130593     125440    0.94     91.9  6.2e-16
   65x135x255  5.13         plane+child+strips -            1436038    2555831    1.78     82.2  9.8e-16
   65x259x507  5.13         plane+child+strips -            7496088   13921094    1.83     65.5  9.7e-16
     67x64x64  67           plane+child -             135071     487935    3.17     91.8  6.4e-16
   67x131x251  67           plane+child -            2832188    8575694    2.99     41.0  1.2e-15
   67x257x509  67           plane+child -           13882175   37642406    2.69     36.4  1.1e-15
     70x18x30  2.5.7        plane+payonce+stages -              15516      19165    1.08     92.6  6.6e-16
     70x64x64  2.5.7        plane+payonce+stages -             106123     130007    0.87    122.5  4.9e-16
   70x130x250  2.5.7        plane+child+strips -            1373988    1254525    0.86     87.4  7.8e-16
   70x270x510  2.5.7        plane+child+strips -            7480863    9355712    1.23     74.7  7.8e-16
    106x64x64  2.53         plane+child+strips -             267467     519161    1.58     76.0  7.1e-16
  106x134x254  2.53         plane+child+strips -            4255988   10297356    2.32     46.2  9.6e-16
  106x262x511  2.53         plane+child+strips -           25339013  103430325    3.94     33.3  9.7e-16
    128x16x16  2^7          plane+payonce+stages -              14607      19040    1.20     84.1  3.4e-16
  128x128x128  2^7          plane+child+strips -            1005013     986106    0.82    109.6  4.4e-16
  128x256x256  2^7          plane+child+strips -            5789325    6370544    1.08     83.3  4.5e-16
      130x6x6  2.5.13       child  -               5086      11283    2.18     28.1  6.1e-16
    130x34x62  2.5.13       plane+payonce+stages -             158007     264314    1.64     78.3  8.4e-16
  130x128x128  2.5.13       plane+child+strips -            1070325    1016931    0.91    104.6  6.8e-16
    131x53x61  131          plane+child -             546978    1582900    2.75     36.2  1.5e-15
  131x128x128  131          plane+child -            1293538    2974413    2.18     87.2  7.4e-16
  134x128x128  2.67         plane+child+strips -            1454613    3274412    2.13     79.5  7.5e-16
      135x5x7  3^3.5        child  -               4715      11771    2.38     30.6  4.8e-16
    135x35x63  3^3.5        plane+payonce+stages -             132592     177211    1.13    102.1  6.7e-16
  135x128x128  3^3.5        plane+child+strips -            1085363    1119106    0.97    107.4  5.7e-16
    256x32x32  2^8          plane+payonce+stages -             110673     130083    0.99    106.6  3.8e-16
   257x67x127  257          plane+child -            2676388    8564319    3.15     43.0  1.1e-15
  257x131x251  257          plane+child -           12374125   31967000    2.44     39.3  1.1e-15
     259x9x15  7.37         plane+payonce+stages -              17585      53292    2.87     75.0  5.9e-16
   259x65x125  7.37         plane+child+strips -            1592288    2721394    1.64     69.4  8.3e-16
  259x135x255  7.37         plane+child+strips -            7922625   16063869    1.93     65.0  8.5e-16
  262x106x122  2.131        plane+child+strips -            3873988   16557625    4.04     47.4  9.7e-16
  262x134x254  2.131        plane+child+strips -           11859563   41101344    3.21     43.4  1.1e-15
    270x10x14  2.3^3.5      plane+payonce+stages -              18370      29456    1.54     78.2  5.8e-16
   270x70x126  2.3^3.5      plane+child+strips -            1196413    1518669    1.06    105.4  7.1e-16
  270x130x250  2.3^3.5      plane+child+strips -            6906938    7008369    0.88     73.3  7.6e-16
    512x64x64  2^9          plane+child+strips -             966325    1321894    1.10    113.9  4.4e-16
  512x128x128  2^9          plane+child+strips -            5507950    7450256    1.29     87.6  5.3e-16
  514x128x128  2.257        plane+child+strips -            7225300   15599075    1.85     67.0  7.0e-16
    516x18x30  2^2.3.43     plane+payonce+stages -             132836     337096    2.47     94.9  6.3e-16
  516x128x128  2^2.3.43     plane+child+strips -            6775638   11711088    1.67     71.8  7.5e-16
  521x128x128  521          plane+child -            7483563   15648162    2.07     65.7  1.3e-15
    525x17x31  3.5^2.7      plane+payonce+stages -             244014     400796    1.57     51.2  7.5e-16
  525x128x128  3.5^2.7      plane+child+strips -            6605850    7763581    1.14     75.0  8.1e-16
 1027x106x122  13.79        plane+child+strips -           18184213   58647294    3.20     43.2  1.1e-15
   1029x35x63  3.7^3        plane+child+strips -            1461050    1770894    1.10     82.0  6.2e-16
  1029x65x125  3.7^3        plane+child+strips -            7862350    8258606    1.04     61.1  8.3e-16
   1031x53x61  1031         plane+child -            6589088   14357388    2.16     27.4  1.8e-15
  1031x67x127  1031         plane+child -           17085738   38697419    1.96     29.6  1.7e-15
   1200x34x62  2^4.3.5^2    plane+child+strips -            1995538    2709844    1.35     67.4  7.2e-16
  1200x70x126  2^4.3.5^2    plane+child+strips -            9781300    9769231    0.99     63.1  7.5e-16
   2048x64x64  2^11         plane+child+strips -            7394288    8151600    1.09     65.2  4.4e-16
```


## by route (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 plane+child+strips              29      0      6   0.88   1.29   3.21    1.48
 child                           20      0      0   1.20   2.69   8.50    3.06
 plane+child                     19      0      3   0.89   2.16   3.15    1.95
 plane+payonce+stages            17      0      4   0.91   1.33   2.47    1.35
 ALL                             85      0     13   0.94   1.64   4.04    1.83
```


## by column class (N1) (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 even column                     30      0      5   0.91   1.54   4.99    1.75
 odd column                      21      0      3   0.97   1.51   3.20    1.63
 pow2 column                     18      0      5   0.82   1.22   8.50    1.60
 prime column                    16      0      0   1.84   2.72   5.05    2.70
 ALL                             85      0     13   0.94   1.64   4.04    1.83
```


## by size (points) (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 > 65536 points                  52      0     13   0.89   1.57   3.15    1.56
 4097..65536                     20      0      0   1.13   1.50   2.87    1.55
 257..1024                       10      0      0   3.97   5.14  14.48    5.35
 1025..4096                       3      0      0   2.01   2.22   3.01    2.38
 ALL                             85      0     13   0.94   1.64   4.04    1.83
```


worst 10: 64x64x64 (plane+child 0.81), 128x128x128 (plane+child+strips 0.82), 70x130x250 (plane+child+strips 0.86), 70x64x64 (plane+payonce+stages 0.87), 270x130x250 (plane+child+strips 0.88), 32x256x256 (plane+child 0.89), 130x128x128 (plane+child+strips 0.91), 35x65x125 (plane+payonce+stages 0.91), 65x64x64 (plane+payonce+stages 0.94), 16x128x128 (plane+child 0.96)
best 5: 2x16x16 (child 14.48), 32x4x4 (child 8.50), 9x8x8 (child 7.29), 10x8x8 (child 6.62), 17x5x7 (child 5.23)
