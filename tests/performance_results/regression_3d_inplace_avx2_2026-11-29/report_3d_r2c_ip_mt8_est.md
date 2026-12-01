# gauntlet report (3D)

run: `regression_3d_inplace_avx2_2026-11-29`  contract: 3D r2c interleaved, natural, in place, K=1_r2c_ip_mt8_est  cells: 85 listed, 85 benched, comparator: MKL DFTI 3D (in place)

control cell 64x64x64: 4 readings, 1.000..1.189

threaded plans that ran serial (engaged = 0 at both flips): 11: 10x8x8, 17x5x7, 18x6x6, 2x16x16, 32x4x4, 4x32x32, 5x9x15, 65x3x3, 6x10x14, 8x8x8, 9x8x8


## every shape

```
        shape  N1 factors   route  served       ours ns     cmp ns       x   GFLOPS   rt err
      2x16x16  2            child  -                430       6145   13.49     26.8  2.7e-16
      4x32x32  2^2          child  -               3023       7435    2.28     40.7  2.6e-16
       5x9x15  5            child  -                895       4319    4.53     17.7  5.0e-16
      6x10x14  2.3          child  -                918       4069    4.34     22.2  3.4e-16
        8x8x8  2^3          child  -                531        323    0.59     21.7  2.7e-16
      8x64x64  2^3          plane+child+strips -              11856      15722    1.28    103.6  3.4e-16
        9x8x8  3^2          child  -                600       2511    4.07     22.0  2.6e-16
      9x17x31  3^2          plane+child+strips -               5010       7208    1.42     28.9  6.9e-16
       10x8x8  2.5          child  -                669       2555    3.79     22.3  3.1e-16
     10x18x30  2.5          plane+child+strips -               3629       3878    1.05     46.1  5.0e-16
     16x16x16  2^4          plane+child+strips -               2619       2463    0.90     46.9  2.6e-16
   16x128x128  2^4          plane+child -              45067      61296    1.10    261.8  4.0e-16
       17x5x7  17           child  -                840       4720    5.45     16.3  4.5e-16
     17x16x16  17           plane+child+strips -               2912       3632    1.18     45.2  5.4e-16
     17x35x63  17           plane+child+strips -              13798      23038    1.60    103.2  5.9e-16
       18x6x6  2.3^2        child  -               1034       4255    4.03     14.6  4.0e-16
     18x16x16  2.3^2        plane+payonce+stages -               4494       2890    0.62     31.2  4.3e-16
     18x34x62  2.3^2        plane+payonce+stages -              21641      26453    1.17     66.7  7.9e-16
       32x4x4  2^5          child  -                921       5845    6.24     12.5  2.4e-16
     32x32x32  2^5          plane+child -               8582      11822    1.36    143.2  3.9e-16
   32x256x256  2^5          plane+child -             397737     443250    1.11    276.8  4.6e-16
     34x10x14  2.17         plane+payonce+stages -               4116       4145    0.97     35.3  5.0e-16
     34x32x32  2.17         plane+payonce+stages -              17545      21186    1.18     74.8  5.5e-16
    34x70x126  2.17         plane+payonce+stages -              93492     110146    1.17    145.9  7.4e-16
      35x9x15  5.7          plane+payonce+stages -               4528       3137    0.68     31.8  5.6e-16
     35x32x32  5.7          plane+payonce+stages -              15273      14107    0.92     88.8  3.7e-16
    35x65x125  5.7          plane+payonce+stages -             101886      95871    0.90    126.4  6.7e-16
     53x32x32  53           plane+child -              19830      53479    2.31    107.6  7.5e-16
    53x67x127  53           plane+child -             263075     892150    3.22     80.5  1.2e-15
       64x8x8  2^6          plane+child -               4380       6406    1.41     28.1  2.5e-16
     64x64x64  2^6          plane+child -              41893      65526    1.23    281.6  4.2e-16
       65x3x3  5.13         child  -               1290       7681    5.78     10.4  5.4e-16
     65x17x31  5.13         plane+payonce+stages -              22118      30765    1.38     58.3  8.6e-16
     65x64x64  5.13         plane+payonce+stages -              66313      66113    0.85    180.9  6.2e-16
   65x135x255  5.13         plane+child+strips -             661325    1208631    1.75    178.4  9.8e-16
   65x259x507  5.13         plane+child+strips -            4124713    7472887    1.76    119.1  9.7e-16
     67x64x64  67           plane+child -              65514     243021    3.65    189.2  6.4e-16
   67x131x251  67           plane+child -            1412750    4303987    3.03     82.1  1.2e-15
   67x257x509  67           plane+child -            7313288   19693799    2.63     69.1  1.1e-15
     70x18x30  2.5.7        plane+payonce+stages -              21133      15102    0.68     68.0  5.8e-16
     70x64x64  2.5.7        plane+payonce+stages -              74515      73238    0.75    174.4  4.9e-16
   70x130x250  2.5.7        plane+child+strips -             568500     508356    0.89    211.3  7.8e-16
   70x270x510  2.5.7        plane+child+strips -            4617362    5406462    1.15    121.1  7.8e-16
    106x64x64  2.53         plane+child+strips -             173256     247872    1.39    117.3  7.1e-16
  106x134x254  2.53         plane+child+strips -            1874025    5006862    2.47    104.8  9.6e-16
  106x262x511  2.53         plane+child+strips -           13451562   54430006    3.94     62.7  9.7e-16
    128x16x16  2^7          plane+payonce+stages -              13686      15943    1.08     89.8  3.4e-16
  128x128x128  2^7          plane+child+strips -             411388     399650    0.97    267.6  4.4e-16
  128x256x256  2^7          plane+child+strips -            3183962    3194650    0.99    151.5  4.5e-16
      130x6x6  2.5.13       plane+payonce+stages -               4527       9320    1.97     31.5  6.1e-16
    130x34x62  2.5.13       plane+payonce+stages -             106207     136685    1.27    116.5  8.4e-16
  130x128x128  2.5.13       plane+child+strips -             458500     426937    0.93    244.1  6.8e-16
    131x53x61  131          plane+child -             275822     803794    2.81     71.8  1.5e-15
  131x128x128  131          plane+child -             546537    1327043    2.42    206.5  7.4e-16
  134x128x128  2.67         plane+child+strips -             629588    1481725    2.33    183.7  7.5e-16
      135x5x7  3^3.5        plane+payonce+stages -               4478       9808    2.06     32.2  5.4e-16
    135x35x63  3^3.5        plane+payonce+stages -             101815     127908    1.02    132.9  6.7e-16
  135x128x128  3^3.5        plane+child+strips -             446450     420868    0.91    261.1  5.7e-16
    256x32x32  2^8          plane+payonce+stages -              73707      87176    0.98    160.0  3.9e-16
   257x67x127  257          plane+child -            1273850    4239637    3.30     90.4  1.1e-15
  257x131x251  257          plane+child -            6486837   17113787    2.57     74.9  1.1e-15
     259x9x15  7.37         plane+payonce+stages -              18685      37124    1.95     70.6  5.9e-16
   259x65x125  7.37         plane+child+strips -             784187    1294300    1.57    140.9  8.3e-16
  259x135x255  7.37         plane+child+strips -            4199675    8524594    1.83    122.5  8.5e-16
  262x106x122  2.131        plane+child+strips -            1816775    8288512    4.38    101.1  9.7e-16
  262x134x254  2.131        plane+child+strips -            5977650   20695793    3.35     86.1  1.1e-15
    270x10x14  2.3^3.5      plane+payonce+stages -              18633      22017    1.14     77.1  7.5e-16
   270x70x126  2.3^3.5      plane+child+strips -             555738     647037    1.14    226.9  7.1e-16
  270x130x250  2.3^3.5      plane+child+strips -            3551475    3708606    0.98    142.5  7.6e-16
    512x64x64  2^9          plane+child+strips -             449875     573537    1.23    244.7  4.4e-16
  512x128x128  2^9          plane+child+strips -            3103438    3689900    1.14    155.4  5.3e-16
  514x128x128  2.257        plane+child+strips -            3920025    7820787    1.95    123.6  7.0e-16
    516x18x30  2^2.3.43     plane+payonce+stages -             104571     178746    1.65    120.5  6.9e-16
  516x128x128  2^2.3.43     plane+child+strips -            3581162    5431775    1.51    135.8  7.5e-16
  521x128x128  521          plane+child -            3929950    7928337    1.96    125.0  1.3e-15
    525x17x31  3.5^2.7      plane+payonce+stages -             134000     210035    1.55     93.3  7.5e-16
  525x128x128  3.5^2.7      plane+child+strips -            3406537    3548237    1.03    145.4  8.1e-16
 1027x106x122  13.79        plane+child+strips -            9942162   30890156    3.07     79.0  1.1e-15
   1029x35x63  3.7^3        plane+child+strips -             741500     835475    1.11    161.5  6.2e-16
  1029x65x125  3.7^3        plane+child+strips -            4041050    4156981    1.00    118.9  8.3e-16
   1031x53x61  1031         plane+child -            2996663    7080325    2.35     60.3  1.8e-15
  1031x67x127  1031         plane+child -            8881863   20233231    2.23     57.0  1.7e-15
   1200x34x62  2^4.3.5^2    plane+child+strips -             956438    1268425    1.31    140.6  7.2e-16
  1200x70x126  2^4.3.5^2    plane+child+strips -            5013350    5134906    0.98    123.2  7.5e-16
   2048x64x64  2^11         plane+child+strips -            3491325    4233887    1.04    138.2  4.4e-16
```


## by route (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 plane+child+strips              35      0      8   0.93   1.23   3.07    1.42
 plane+payonce+stages            22      4      9   0.68   1.11   1.95    1.11
 plane+child                     17      0      0   1.11   2.35   3.30    2.13
 child                           11      1      1   2.28   4.34   6.24    4.01
 ALL                             85      5     18   0.90   1.39   4.03    1.66
```


## by column class (N1) (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 even column                     30      3      8   0.89   1.23   4.03    1.52
 odd column                      21      1      5   0.90   1.42   3.07    1.48
 pow2 column                     18      1      5   0.90   1.13   6.24    1.42
 prime column                    16      0      0   1.60   2.60   4.53    2.65
 ALL                             85      5     18   0.90   1.39   4.03    1.66
```


## by size (points) (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 > 65536 points                  52      1     11   0.93   1.35   3.22    1.57
 4097..65536                     20      3      5   0.68   1.18   2.06    1.22
 257..1024                       10      1      1   3.79   4.44  13.49    4.25
 1025..4096                       3      0      1   0.90   1.41   2.28    1.42
 ALL                             85      5     18   0.90   1.39   4.03    1.66
```


worst 10: 8x8x8 (child 0.59), 18x16x16 (plane+payonce+stages 0.62), 35x9x15 (plane+payonce+stages 0.68), 70x18x30 (plane+payonce+stages 0.68), 70x64x64 (plane+payonce+stages 0.75), 65x64x64 (plane+payonce+stages 0.85), 70x130x250 (plane+child+strips 0.89), 16x16x16 (plane+child+strips 0.90), 35x65x125 (plane+payonce+stages 0.90), 135x128x128 (plane+child+strips 0.91)
best 5: 2x16x16 (child 13.49), 32x4x4 (child 6.24), 65x3x3 (child 5.78), 17x5x7 (child 5.45), 5x9x15 (child 4.53)
