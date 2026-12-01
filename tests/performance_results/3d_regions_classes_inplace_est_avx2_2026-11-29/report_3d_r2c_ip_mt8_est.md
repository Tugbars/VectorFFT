# gauntlet report (3D)

run: `3d_regions_classes_inplace_est_avx2_2026-11-29`  contract: 3D r2c interleaved, natural, in place, K=1_r2c_ip_mt8_est  cells: 160 listed, 160 benched, comparator: MKL DFTI 3D (in place)

control cell 64x64x64: 6 readings, 1.135..1.208

threaded plans that ran serial (engaged = 0 at both flips): 17: 10x10x10, 10x10x9, 10x9x10, 10x9x9, 6x10x70, 6x6x35, 6x6x42, 6x9x21, 6x9x24, 9x10x10, 9x10x9, 9x6x21, 9x6x24, 9x9x10, 9x9x15, 9x9x18, 9x9x9


## every shape

```
       shape  N1 factors   route  served       ours ns     cmp ns       x   GFLOPS   rt err
      6x6x35  2.3          child  -               1445       2293    1.56     22.5  5.2e-16
      6x6x42  2.3          child  -               1476       2455    1.62     27.1  5.7e-16
      6x9x21  2.3          child  -               1704       4711    2.61     16.9  4.2e-16
      6x9x24  2.3          child  -               1193       4341    3.54     28.1  4.4e-16
     6x10x70  2.3          child  -               3354       6185    1.69     37.7  4.1e-16
     6x15x70  2.3          plane+child+strips -               3584       7264    1.88     55.5  5.7e-16
     6x15x75  2.3          plane+child+strips -               4150       8164    1.90     51.7  7.0e-16
    6x42x135  2.3          plane+child+strips -              15393      23527    1.45     83.2  5.9e-16
    6x45x135  2.3          plane+child+strips -              16043      23957    1.41     86.1  6.4e-16
    6x54x150  2.3          plane+child+strips -              18135      29644    1.45    104.3  6.2e-16
    6x135x42  2.3          plane+child+strips -              15351      24273    1.57     83.4  5.9e-16
    6x135x45  2.3          plane+child+strips -              16517      30392    1.72     83.6  7.0e-16
   6x135x225  2.3          plane+child+strips -              66905     100183    1.36    119.0  7.1e-16
    6x150x54  2.3          plane+child+strips -              19999      32394    1.52     94.6  6.2e-16
   6x225x135  2.3          plane+child+strips -              69905     100567    1.39    113.9  8.2e-16
      9x6x21  3^2          child  -               1701       4915    2.86     16.9  5.4e-16
      9x6x24  3^2          child  -               1209       4751    3.88     27.7  5.0e-16
       9x9x9  3^2          child  -                889        560    0.63     19.5  4.7e-16
      9x9x10  3^2          child  -                945       1571    1.66     20.7  3.7e-16
      9x9x15  3^2          child  -               1650       1639    0.99     18.9  5.5e-16
      9x9x18  3^2          child  -               1948       2004    0.99     19.7  6.8e-16
      9x9x70  3^2          plane+child+strips -               3248       3843    1.11     54.4  5.8e-16
      9x9x75  3^2          plane+child+strips -               4057       4469    1.04     47.0  6.1e-16
      9x10x9  3^2          child  -                921       1619    1.75     21.2  5.1e-16
     9x10x10  3^2          child  -               1031       1417    1.35     21.4  4.2e-16
     9x10x70  3^2          plane+child+strips -               3704       4038    1.08     53.7  4.6e-16
     9x10x75  3^2          plane+child+strips -               4551       4664    1.01     47.2  5.0e-16
    9x35x135  3^2          plane+child+strips -              20850      25649    1.14     78.4  5.4e-16
    9x35x150  3^2          plane+child+strips -              19939      22687    1.13     92.0  6.4e-16
    9x75x210  3^2          plane+child+strips -              54286      61309    1.07    111.7  6.2e-16
    9x135x35  3^2          plane+child+strips -              20739      27466    1.32     78.8  6.8e-16
    9x150x35  3^2          plane+child+strips -              23107      29108    1.24     79.4  5.0e-16
    9x210x75  3^2          plane+child+strips -              64221      65414    0.97     94.4  7.0e-16
   9x225x315  3^2          plane+child+strips -             258387     307962    1.19    119.0  8.2e-16
   9x300x420  3^2          plane+child+strips -             414800     489406    1.17    137.5  6.4e-16
   9x315x225  3^2          plane+child+strips -             285000     344387    1.19    107.9  6.6e-16
   9x420x300  3^2          plane+child+strips -             409713     498806    1.21    139.2  6.8e-16
      10x9x9  2.5          child  -                936       1766    1.86     20.9  4.9e-16
     10x9x10  2.5          child  -               1038       1671    1.59     21.3  4.1e-16
     10x10x9  2.5          child  -               1006       1761    1.69     21.9  4.8e-16
    10x10x10  2.5          child  -               1152        649    0.56     21.6  4.6e-16
    10x10x75  2.5          plane+child+strips -               4640       4825    1.02     52.0  4.3e-16
   10x35x150  2.5          plane+child+strips -              20595      22918    1.10     99.9  5.5e-16
   10x70x210  2.5          plane+child+strips -              52700      59498    1.10    119.7  5.3e-16
   10x75x210  2.5          plane+child+strips -              58444      58646    1.00    116.3  6.6e-16
   10x150x35  2.5          plane+child+strips -              27113      29653    1.05     75.9  6.4e-16
   10x210x70  2.5          plane+child+strips -              54452      54672    0.96    115.9  7.1e-16
   10x210x75  2.5          plane+child+strips -              67576      66624    0.97    100.6  6.7e-16
  10x420x525  2.5          plane+child+strips -             793688    1135169    1.26    146.4  6.7e-16
  10x525x420  2.5          plane+child+strips -             777650     882631    1.11    149.4  7.8e-16
   15x18x135  3.5          plane+child+strips -              14006      13378    0.94     98.6  6.8e-16
   15x54x225  3.5          plane+child+strips -              59348      84652    1.33    134.2  6.6e-16
   15x135x18  3.5          plane+child+strips -              13792      14977    1.03    100.1  7.2e-16
   15x225x54  3.5          plane+child+strips -              56176      45654    0.75    141.7  6.5e-16
  15x315x525  3.5          plane+child+strips -             683475     888662    1.24    192.7  7.7e-16
  15x420x630  3.5          plane+child+strips -            1212275    1040468    0.81    179.4  8.0e-16
  15x525x315  3.5          plane+child+strips -             649988     814313    1.23    202.7  8.8e-16
  15x630x420  3.5          plane+child+strips -            1288875    1063619    0.82    168.8  7.3e-16
    18x18x18  2.3^2        plane+payonce+stages -               5371       3692    0.68     34.0  6.2e-16
    18x18x21  2.3^2        plane+payonce+stages -               6955       5418    0.74     31.1  5.4e-16
    18x21x18  2.3^2        plane+payonce+stages -               6702       5165    0.75     32.3  5.1e-16
   18x42x225  2.3^2        plane+payonce+stages -              62357      65976    1.05    118.5  6.7e-16
  18x150x420  2.3^2        plane+payonce+stages -             323050     345081    1.01    176.5  6.6e-16
   18x225x42  2.3^2        plane+payonce+stages -              67552      53828    0.75    109.4  7.6e-16
  18x420x150  2.3^2        plane+payonce+stages -             334500     354363    1.04    170.5  7.3e-16
    21x18x18  3.7          plane+payonce+stages -               5580       3829    0.66     38.8  5.0e-16
    21x21x21  3.7          plane+payonce+stages -               7400       7547    1.01     41.2  4.6e-16
    21x21x24  3.7          plane+payonce+stages -               7491       7548    1.00     47.2  4.3e-16
    21x24x21  3.7          plane+payonce+stages -               7984       6945    0.82     44.3  5.4e-16
   21x35x225  3.7          plane+payonce+stages -              54446      62993    1.09    131.6  6.1e-16
  21x210x525  3.7          plane+child+strips -             612488     862269    1.27    199.8  7.1e-16
   21x225x35  3.7          plane+payonce+stages -              63950      60650    0.94    112.1  5.9e-16
  21x525x210  3.7          plane+child+strips -             569100     733069    1.28    215.0  7.1e-16
    24x21x21  2^3.3        plane+payonce+stages -               8175       7537    0.91     43.3  5.1e-16
    24x42x42  2^3.3        plane+payonce+stages -              17288      17523    0.90     94.1  5.7e-16
   24x70x315  2^3.3        plane+payonce+stages -             151638     160287    0.99    165.9  7.1e-16
   24x75x315  2^3.3        plane+payonce+stages -             173500     174031    0.97    156.2  6.6e-16
   24x315x70  2^3.3        plane+payonce+stages -             157937     137943    0.85    159.3  6.0e-16
   24x315x75  2^3.3        plane+payonce+stages -             188875     174200    0.89    143.4  6.5e-16
   35x10x150  5.7          plane+payonce+stages -              16563      17038    0.97    124.3  5.9e-16
    35x35x35  5.7          plane+payonce+stages -              23381      21680    0.84     70.5  4.8e-16
    35x35x42  5.7          plane+payonce+stages -              20304      21067    0.85     99.1  5.9e-16
    35x42x35  5.7          plane+payonce+stages -              20617      23336    1.12     97.6  5.3e-16
    35x42x42  5.7          plane+payonce+stages -              22336      24942    1.10    110.0  5.8e-16
   35x75x420  5.7          plane+payonce+stages -             271600     298925    1.09    203.7  6.6e-16
   35x150x10  5.7          plane+payonce+stages -              23838      23851    0.93     86.3  6.6e-16
   35x420x75  5.7          plane+payonce+stages -             352588     373525    1.05    156.9  8.1e-16
    42x35x35  2.3.7        plane+payonce+stages -              26769      25479    0.93     75.2  5.1e-16
    42x35x42  2.3.7        plane+payonce+stages -              23223      23545    0.88    105.8  5.4e-16
    42x42x35  2.3.7        plane+payonce+stages -              24212      23317    0.95    101.4  6.1e-16
  42x105x525  2.3.7        plane+child+strips -             612213     778137    1.23    199.9  7.4e-16
  42x150x630  2.3.7        plane+child+strips -             937875    1009912    1.07    231.9  7.8e-16
  42x525x105  2.3.7        plane+child+strips -             709588     794462    1.10    172.5  7.1e-16
  42x630x150  2.3.7        plane+child+strips -             915587    1075337    1.16    237.6  7.2e-16
    45x45x54  3^2.5        plane+payonce+stages -              35103      33411    0.94    130.4  6.6e-16
    45x54x45  3^2.5        plane+payonce+stages -              37000      39204    1.05    123.7  6.0e-16
    45x54x54  3^2.5        plane+payonce+stages -              39900      39020    0.97    139.8  5.9e-16
    45x75x75  3^2.5        plane+payonce+stages -              88187      96203    0.88    128.8  7.0e-16
  45x135x630  3^2.5        plane+child+strips -             859425     931274    1.08    243.5  8.9e-16
  45x630x135  3^2.5        plane+child+strips -             988537    1180200    1.19    211.7  8.4e-16
    54x45x45  2.3^3        plane+payonce+stages -              36958      46725    1.07    123.8  7.4e-16
    54x45x54  2.3^3        plane+payonce+stages -              39427      44805    0.94    141.5  8.3e-16
    54x54x45  2.3^3        plane+payonce+stages -              42163      43338    0.92    132.3  7.1e-16
    54x54x54  2.3^3        plane+payonce+stages -              45096      55816    1.05    150.7  6.0e-16
   75x10x210  3.5^2        plane+payonce+stages -              43296      42394    0.97    157.0  6.2e-16
   75x24x315  3.5^2        plane+payonce+stages -             185563     178868    0.95    146.0  6.5e-16
  75x105x105  3.5^2        plane+payonce+stages -             265225     239718    0.82    153.2  7.3e-16
   75x210x10  3.5^2        plane+payonce+stages -              61188      45776    0.74    111.1  8.2e-16
   75x315x24  3.5^2        plane+payonce+stages -             194325     268681    1.31    139.4  6.5e-16
 100x100x100  2^2.5^2      plane+payonce+stages -             250062     242475    0.97    199.3  5.3e-16
 100x100x105  2^2.5^2      plane+payonce+stages -             357800     292119    0.79    146.7  5.4e-16
 100x105x100  2^2.5^2      plane+payonce+stages -             265525     255463    0.94    197.7  6.6e-16
 100x105x105  2^2.5^2      plane+payonce+stages -             321200     315668    0.98    172.2  6.9e-16
 105x100x100  3.5.7        plane+payonce+stages -             268788     328731    0.98    195.3  6.0e-16
 105x100x105  3.5.7        plane+payonce+stages -             334388     321606    0.95    165.4  7.2e-16
 105x105x100  3.5.7        plane+payonce+stages -             279700     376119    0.97    197.8  7.5e-16
    135x6x42  3^3.5        plane+payonce+stages -              14986      29243    1.94     85.4  6.0e-16
    135x6x45  3^3.5        plane+payonce+stages -              17186      33362    1.88     80.3  7.6e-16
    135x9x35  3^3.5        plane+payonce+stages -              16568      23400    1.41     98.7  6.0e-16
   135x15x18  3^3.5        plane+payonce+stages -              15907      21654    1.08     86.8  7.2e-16
 135x135x135  3^3.5        plane+child+strips -             736088     697431    0.94    177.4  8.2e-16
 135x135x150  3^3.5        plane+child+strips -             588813     630731    0.99    248.2  8.6e-16
 135x150x135  3^3.5        plane+child+strips -             751550     748856    0.99    194.4  7.7e-16
 135x150x150  3^3.5        plane+child+strips -             664488     694994    1.03    246.1  8.7e-16
    150x6x54  2.3.5^2      plane+payonce+stages -              16373      33016    1.97    115.5  6.7e-16
    150x9x35  2.3.5^2      plane+payonce+stages -              17814      26922    1.23    103.0  6.4e-16
   150x10x35  2.3.5^2      plane+payonce+stages -              20284      27648    1.17    101.5  5.1e-16
   150x35x10  2.3.5^2      plane+payonce+stages -              22800      24743    0.99     90.3  6.3e-16
 150x135x135  2.3.5^2      plane+child+strips -             729850     746387    0.88    200.2  7.6e-16
 150x135x150  2.3.5^2      plane+child+strips -             663150     680413    1.01    246.6  8.5e-16
 150x150x135  2.3.5^2      plane+child+strips -             812300     810019    0.97    201.3  8.8e-16
 150x150x150  2.3.5^2      plane+child+strips -             719787     748806    1.04    254.2  8.9e-16
    210x9x75  2.3.5.7      plane+payonce+stages -              45400      51287    1.13    133.6  7.3e-16
   210x10x70  2.3.5.7      plane+payonce+stages -              41037      54000    1.10    153.7  6.7e-16
   210x10x75  2.3.5.7      plane+payonce+stages -              49544      52160    0.92    137.2  8.0e-16
   210x75x10  2.3.5.7      plane+payonce+stages -              59648      50852    0.80    114.0  9.7e-16
   225x6x135  3^2.5^2      plane+payonce+stages -              54490      94914    1.64    146.1  6.6e-16
   225x15x54  3^2.5^2      plane+payonce+stages -              51462      55609    0.98    154.7  6.3e-16
   225x18x42  3^2.5^2      plane+payonce+stages -              52713      66263    0.99    140.2  6.0e-16
   225x21x35  3^2.5^2      plane+payonce+stages -              55988      73473    1.20    128.0  5.8e-16
   300x9x420  2^2.3.5^2    plane+payonce+stages -             249812     319368    1.27    228.3  8.7e-16
  300x21x630  2^2.3.5^2    plane+child+strips -             906888    1340406    1.47    239.8  8.0e-16
   300x420x9  2^2.3.5^2    plane+payonce+stages -             374438     435550    1.15    152.3  9.0e-16
  300x630x21  2^2.3.5^2    plane+child+strips -            1372475    1445449    1.05    158.5  8.0e-16
   315x9x225  3^2.5.7      plane+payonce+stages -             178600     226237    1.15    172.2  7.6e-16
   315x24x70  3^2.5.7      plane+payonce+stages -             139600     158174    1.12    180.2  5.3e-16
   315x24x75  3^2.5.7      plane+payonce+stages -             169675     193068    1.05    159.7  6.1e-16
   315x75x24  3^2.5.7      plane+payonce+stages -             171562     207388    1.07    157.9  6.6e-16
   420x9x300  2^2.3.5.7    plane+payonce+stages -             247100     336243    1.36    230.8  6.6e-16
  420x18x150  2^2.3.5.7    plane+payonce+stages -             252863     398637    1.35    225.5  6.8e-16
   420x35x75  2^2.3.5.7    plane+payonce+stages -             337150     365212    1.08    164.1  8.2e-16
   420x300x9  2^2.3.5.7    plane+payonce+stages -             369225     421381    1.14    154.4  7.7e-16
  525x10x420  3.5^2.7      plane+child+strips -             622537     587668    0.93    186.6  7.0e-16
  525x15x315  3.5^2.7      plane+child+strips -             656725     793037    1.11    200.6  7.9e-16
  525x21x210  3.5^2.7      plane+child+strips -             649450     801512    1.23    188.4  6.6e-16
  525x42x105  3.5^2.7      plane+child+strips -             712925     728631    0.97    171.7  7.1e-16
  630x15x420  2.3^2.5.7    plane+child+strips -             955875    1033025    1.07    227.5  7.5e-16
  630x42x150  2.3^2.5.7    plane+child+strips -             999812    1036994    1.03    217.5  8.9e-16
  630x45x135  2.3^2.5.7    plane+child+strips -            1152512    1181737    0.90    181.5  9.2e-16
  630x300x21  2.3^2.5.7    plane+child+strips -            1499687    1481200    0.98    145.0  8.5e-16
```


## by route (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 plane+payonce+stages            76      8     41   0.80   0.99   1.31    1.02
 plane+child+strips              67      1     16   0.94   1.10   1.45    1.13
 child                           17      2      4   0.63   1.66   3.54    1.60
 ALL                            160     11     61   0.85   1.05   1.64    1.12
```


## by column class (N1) (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 even column                     80      7     29   0.88   1.06   1.69    1.14
 odd column                      80      4     32   0.84   1.05   1.41    1.10
 ALL                            160     11     61   0.85   1.05   1.64    1.12
```


## by size (points) (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 > 65536 points                  96      5     41   0.88   1.04   1.27    1.05
 4097..65536                     48      4     16   0.82   1.08   1.88    1.13
 1025..4096                       8      0      2   0.99   2.11   3.88    2.00
 257..1024                        8      2      2   0.56   1.62   1.86    1.27
 ALL                            160     11     61   0.85   1.05   1.64    1.12
```


worst 10: 10x10x10 (child 0.56), 9x9x9 (child 0.63), 21x18x18 (plane+payonce+stages 0.66), 18x18x18 (plane+payonce+stages 0.68), 18x18x21 (plane+payonce+stages 0.74), 75x210x10 (plane+payonce+stages 0.74), 15x225x54 (plane+child+strips 0.75), 18x21x18 (plane+payonce+stages 0.75), 18x225x42 (plane+payonce+stages 0.75), 100x100x105 (plane+payonce+stages 0.79)
best 5: 9x6x24 (child 3.88), 6x9x24 (child 3.54), 9x6x21 (child 2.86), 6x9x21 (child 2.61), 150x6x54 (plane+payonce+stages 1.97)
