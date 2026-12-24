# gauntlet report (3D)

run: `regression_3d_avx2_2026-12-24`  contract: 3D c2r interleaved, natural, out of place, K=1_c2r_mt4_est  cells: 85 listed, 85 benched, comparator: MKL DFTI 3D (out of place)

control cell 64x64x64: 4 readings, 1.270..1.406

threaded plans that ran serial (engaged = 0 at both flips): 20: 10x18x30, 10x8x8, 130x6x6, 135x5x7, 16x16x16, 17x16x16, 17x5x7, 18x16x16, 18x6x6, 2x16x16, 32x4x4, 34x10x14, 35x9x15, 4x32x32, 5x9x15, 64x8x8, 65x3x3, 6x10x14, 8x8x8, 9x8x8


## every shape

```
        shape  N1 factors   route  served       ours ns     cmp ns       x   GFLOPS   rt err
      2x16x16  2            child  -                227       3276   13.67     50.8  4.5e-16
      4x32x32  2^2          child  -               2054       6539    3.14     59.8  6.1e-16
       5x9x15  5            child  -                424       2283    5.30     37.4  8.4e-16
      6x10x14  2.3          child  -                430       2431    5.41     47.4  7.5e-16
        8x8x8  2^3          child  -                241        547    2.24     47.7  4.5e-16
      8x64x64  2^3          plane+child -              13193      24005    1.46     93.1  8.9e-16
        9x8x8  3^2          child  -                290       2308    7.86     45.5  6.2e-16
      9x17x31  3^2          plane+child -               7509      12383    1.64     19.3  1.5e-15
       10x8x8  2.5          child  -                310       2330    7.17     48.1  5.3e-16
     10x18x30  2.5          child  -               3676       5991    1.53     45.5  1.4e-15
     16x16x16  2^4          child  -               2042       3795    1.84     60.2  6.7e-16
   16x128x128  2^4          plane+child -              88493     121683    1.33    133.3  1.2e-15
       17x5x7  17           child  -                493       2681    5.10     27.8  8.8e-16
     17x16x16  17           child  -               2787       5673    1.85     47.2  1.0e-15
     17x35x63  17           plane+child -              23925      36640    1.50     59.5  1.6e-15
       18x6x6  2.3^2        child  -                482       2623    5.00     31.4  7.0e-16
     18x16x16  2.3^2        child  -               2605       4637    1.75     53.8  8.9e-16
     18x34x62  2.3^2        plane+child+strips -              30748      43035    1.34     46.9  1.6e-15
       32x4x4  2^5          child  -                414       2842    6.72     27.8  4.4e-16
     32x32x32  2^5          plane+child -              14145      17624    1.20     86.9  7.8e-16
   32x256x256  2^5          plane+child -             994613    1141238    0.99    110.7  1.2e-15
     34x10x14  2.17         child  -               3709       7598    2.00     39.2  1.2e-15
     34x32x32  2.17         plane+child+strips -              17589      26653    1.40     74.7  1.3e-15
    34x70x126  2.17         plane+child+strips -             159269     219361    1.35     85.6  1.7e-15
      35x9x15  5.7          child  -               3637       7605    2.01     39.6  1.1e-15
     35x32x32  5.7          plane+child+strips -              17622      20031    1.03     76.9  9.5e-16
    35x65x125  5.7          plane+child+strips -             191300     197203    1.00     67.3  1.8e-15
     53x32x32  53           plane+child -              28667      84307    2.67     74.4  1.6e-15
    53x67x127  53           plane+child -             556750    1883725    3.35     38.0  2.7e-15
       64x8x8  2^6          child  -               2473       8222    2.96     49.7  6.7e-16
     64x64x64  2^6          plane+child -              96473     128920    1.33    122.3  1.1e-15
       65x3x3  5.13         child  -               1536       4733    2.82      8.8  1.0e-15
     65x17x31  5.13         plane+child+strips -              40698      60968    1.45     31.7  1.9e-15
     65x64x64  5.13         plane+child+strips -             120267     138086    1.10     99.7  1.5e-15
   65x135x255  5.13         plane+child+strips -            1568413    2959788    1.79     75.2  2.7e-15
   65x259x507  5.13         plane+child+strips -            7134388   17292500    2.36     68.9  2.8e-15
     67x64x64  67           plane+child -             134650     506557    3.70     92.1  1.6e-15
   67x131x251  67           plane+child -            3029538    9233069    2.98     38.3  3.4e-15
   67x257x509  67           plane+child -           14664200   41356656    2.81     34.5  3.2e-15
     70x18x30  2.5.7        plane+child+strips -              25383      28483    1.11     56.6  1.5e-15
     70x64x64  2.5.7        plane+child+strips -             131254     147046    1.11     99.0  1.2e-15
   70x130x250  2.5.7        plane+child+strips -            1556163    1356575    0.85     77.2  2.0e-15
   70x270x510  2.5.7        plane+child+strips -            7049038   12310469    1.73     79.3  2.5e-15
    106x64x64  2.53         plane+child+strips -             271567     545750    1.98     74.9  2.0e-15
  106x134x254  2.53         plane+child+strips -            4364450   10788306    2.39     45.0  3.2e-15
  106x262x511  2.53         plane+child+strips -           24880213  110287575    4.27     33.9  3.3e-15
    128x16x16  2^7          plane+child+strips -              20607      22722    1.02     59.6  1.0e-15
  128x128x128  2^7          plane+child+strips -            1026675    1339644    1.19    107.2  1.6e-15
  128x256x256  2^7          plane+child+strips -            5426800    7865712    1.43     88.9  1.4e-15
      130x6x6  2.5.13       child  -               4526      10159    2.22     31.5  1.4e-15
    130x34x62  2.5.13       plane+child+strips -             201900     349771    1.72     61.3  2.2e-15
  130x128x128  2.5.13       plane+child+strips -            1192925    1360462    1.09     93.8  2.1e-15
    131x53x61  131          plane+child -             582900    1738788    2.88     34.0  4.2e-15
  131x128x128  131          plane+child -            1401238    3205138    2.25     80.5  2.3e-15
  134x128x128  2.67         plane+child+strips -            1540425    3475206    2.25     75.1  1.8e-15
      135x5x7  3^3.5        child  -               4425       9290    2.01     32.6  1.2e-15
    135x35x63  3^3.5        plane+child+strips -             161369     254654    1.51     83.9  1.7e-15
  135x128x128  3^3.5        plane+child+strips -            1139213    1372862    1.19    102.3  1.7e-15
    256x32x32  2^8          plane+child+strips -             116027     162603    1.26    101.7  1.1e-15
   257x67x127  257          plane+child -            3077988    9075625    2.92     37.4  2.9e-15
  257x131x251  257          plane+child -           13057313   33850588    2.57     37.2  3.7e-15
     259x9x15  7.37         plane+child+strips -              30319      69527    2.16     43.5  1.4e-15
   259x65x125  7.37         plane+child+strips -            1749000    3148387    1.76     63.2  2.2e-15
  259x135x255  7.37         plane+child+strips -            7711188   19038994    2.45     66.7  2.6e-15
  262x106x122  2.131        plane+child+strips -            4070813   16737706    4.07     45.1  2.9e-15
  262x134x254  2.131        plane+child+strips -           11197475   40752838    3.47     46.0  3.3e-15
    270x10x14  2.3^3.5      plane+child+strips -              33200      44041    1.28     43.3  1.3e-15
   270x70x126  2.3^3.5      plane+child+strips -            1481150    1595500    1.07     85.1  2.0e-15
  270x130x250  2.3^3.5      plane+child+strips -            6149463    6865819    1.11     82.3  2.5e-15
    512x64x64  2^9          plane+child+strips -            1100500    1438525    1.29    100.0  1.3e-15
  512x128x128  2^9          plane+child+strips -            5798763    7896819    1.33     83.2  1.4e-15
  514x128x128  2.257        plane+child+strips -            7331700   16160156    2.18     66.1  2.0e-15
    516x18x30  2^2.3.43     plane+child+strips -             204893     425264    2.07     61.5  1.9e-15
  516x128x128  2^2.3.43     plane+child+strips -            6745013   12066225    1.77     72.1  1.9e-15
  521x128x128  521          plane+child -            7423963   16610581    2.22     66.2  2.7e-15
    525x17x31  3.5^2.7      plane+child+strips -             321679     515975    1.57     38.9  2.1e-15
  525x128x128  3.5^2.7      plane+child+strips -            6247875    7415756    1.19     79.3  2.0e-15
 1027x106x122  13.79        plane+child+strips -           17867113   61746931    3.42     44.0  3.4e-15
   1029x35x63  3.7^3        plane+child+strips -            1613525    2224244    1.33     74.2  2.0e-15
  1029x65x125  3.7^3        plane+child+strips -            7197938    9561563    1.31     66.8  2.3e-15
   1031x53x61  1031         plane+child -            6439338   15482400    2.39     28.0  5.2e-15
  1031x67x127  1031         plane+child -           16844313   41099269    2.35     30.0  4.6e-15
   1200x34x62  2^4.3.5^2    plane+child+strips -            2286438    3172169    1.37     58.8  2.3e-15
  1200x70x126  2^4.3.5^2    plane+child+strips -            8898563   10303644    1.14     69.4  2.1e-15
   2048x64x64  2^11         plane+child+strips -            6833113    8403087    1.18     70.6  1.4e-15
```


## by route (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 plane+child+strips              46      0      1   1.07   1.36   2.45    1.55
 child                           20      0      0   1.84   2.89   7.86    3.37
 plane+child                     19      0      1   1.20   2.35   3.35    2.09
 ALL                             85      0      2   1.11   1.79   4.27    1.99
```


## by column class (N1) (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 even column                     30      0      1   1.11   1.74   5.00    1.90
 odd column                      21      0      0   1.10   1.64   2.82    1.78
 pow2 column                     18      0      1   1.02   1.33   6.72    1.82
 prime column                    16      0      0   1.85   2.74   5.10    2.78
 ALL                             85      0      2   1.11   1.79   4.27    1.99
```


## by size (points) (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 > 65536 points                  52      0      2   1.10   1.72   3.35    1.77
 4097..65536                     20      0      0   1.11   1.51   2.22    1.58
 257..1024                       10      0      0   2.82   5.35  13.67    5.47
 1025..4096                       3      0      0   1.84   2.96   3.14    2.58
 ALL                             85      0      2   1.11   1.79   4.27    1.99
```


worst 10: 70x130x250 (plane+child+strips 0.85), 32x256x256 (plane+child 0.99), 35x65x125 (plane+child+strips 1.00), 128x16x16 (plane+child+strips 1.02), 35x32x32 (plane+child+strips 1.03), 270x70x126 (plane+child+strips 1.07), 130x128x128 (plane+child+strips 1.09), 65x64x64 (plane+child+strips 1.10), 270x130x250 (plane+child+strips 1.11), 70x18x30 (plane+child+strips 1.11)
best 5: 2x16x16 (child 13.67), 9x8x8 (child 7.86), 10x8x8 (child 7.17), 32x4x4 (child 6.72), 6x10x14 (child 5.41)
