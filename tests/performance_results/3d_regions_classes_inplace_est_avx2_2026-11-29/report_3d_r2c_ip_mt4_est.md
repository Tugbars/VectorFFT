# gauntlet report (3D)

run: `3d_regions_classes_inplace_est_avx2_2026-11-29`  contract: 3D r2c interleaved, natural, in place, K=1_r2c_ip_mt4_est  cells: 160 listed, 160 benched, comparator: MKL DFTI 3D (in place)

control cell 64x64x64: 6 readings, 1.104..1.191

threaded plans that ran serial (engaged = 0 at both flips): 16: 10x10x10, 10x10x9, 10x9x10, 10x9x9, 6x6x35, 6x6x42, 6x9x21, 6x9x24, 9x10x10, 9x10x9, 9x6x21, 9x6x24, 9x9x10, 9x9x15, 9x9x18, 9x9x9


## every shape

```
       shape  N1 factors   route  served       ours ns     cmp ns       x   GFLOPS   rt err
      6x6x35  2.3          child  -               1457       2874    1.97     22.3  5.2e-16
      6x6x42  2.3          child  -               1496       2998    1.96     26.7  5.7e-16
      6x9x21  2.3          child  -               1696       3116    1.73     17.0  4.2e-16
      6x9x24  2.3          child  -               1203       3129    2.58     27.8  4.4e-16
     6x10x70  2.3          plane+child+strips -               3075       5103    1.58     41.1  4.1e-16
     6x15x70  2.3          plane+child+strips -               4632       6666    1.40     42.9  5.7e-16
     6x15x75  2.3          plane+child+strips -               5840       7950    1.24     36.8  7.0e-16
    6x42x135  2.3          plane+child+strips -              21907      32332    1.43     58.4  5.9e-16
    6x45x135  2.3          plane+child+strips -              23627      34970    1.45     58.4  6.4e-16
    6x54x150  2.3          plane+child+strips -              26365      39882    1.49     71.7  6.2e-16
    6x135x42  2.3          plane+child+strips -              20690      36137    1.70     61.9  5.9e-16
    6x135x45  2.3          plane+child+strips -              23352      43280    1.83     59.1  7.0e-16
   6x135x225  2.3          plane+child+strips -             109438     164269    1.46     72.8  7.1e-16
    6x150x54  2.3          plane+child+strips -              28043      46288    1.64     67.5  6.2e-16
   6x225x135  2.3          plane+child+strips -             102886     174671    1.41     77.4  8.2e-16
      9x6x21  3^2          child  -               1682       3032    1.76     17.1  5.4e-16
      9x6x24  3^2          child  -               1203       3022    2.47     27.9  5.0e-16
       9x9x9  3^2          child  -                905        570    0.62     19.2  4.7e-16
      9x9x10  3^2          child  -                942       1410    1.47     20.8  3.7e-16
      9x9x15  3^2          child  -               1647       1685    1.01     18.9  5.5e-16
      9x9x18  3^2          child  -               1939       1897    0.96     19.8  6.8e-16
      9x9x70  3^2          plane+child+strips -               3994       4842    1.17     44.2  5.8e-16
      9x9x75  3^2          plane+child+strips -               5045       5808    1.10     37.8  6.1e-16
      9x10x9  3^2          child  -                930       1479    1.57     21.0  5.1e-16
     9x10x10  3^2          child  -               1010       1365    1.34     21.9  4.2e-16
     9x10x70  3^2          plane+child+strips -               4333       5094    1.12     45.9  4.6e-16
     9x10x75  3^2          plane+child+strips -               5796       6227    1.01     37.0  5.0e-16
    9x35x135  3^2          plane+child+strips -              28060      32884    1.15     58.3  5.4e-16
    9x35x150  3^2          plane+child+strips -              25011      30967    1.22     73.3  6.4e-16
    9x75x210  3^2          plane+child+strips -              71025      76432    1.03     85.4  6.2e-16
    9x135x35  3^2          plane+child+strips -              27383      37418    1.12     59.7  6.8e-16
    9x150x35  3^2          plane+child+strips -              31015      41436    1.31     59.1  5.0e-16
    9x210x75  3^2          plane+child+strips -              86475      91923    1.04     70.1  7.0e-16
   9x225x315  3^2          plane+child+strips -             351313     457499    1.23     87.5  8.2e-16
   9x300x420  3^2          plane+child+strips -             568262     710568    1.24    100.3  6.4e-16
   9x315x225  3^2          plane+child+strips -             394225     515775    1.17     78.0  6.6e-16
   9x420x300  3^2          plane+child+strips -             563950     725537    1.27    101.1  6.8e-16
      10x9x9  2.5          child  -                931       1660    1.71     21.0  4.9e-16
     10x9x10  2.5          child  -               1036       1543    1.47     21.3  4.1e-16
     10x10x9  2.5          child  -               1014       1550    1.49     21.8  4.8e-16
    10x10x10  2.5          child  -               1155        649    0.55     21.6  4.6e-16
    10x10x75  2.5          plane+child+strips -               5886       6314    1.07     41.0  4.3e-16
   10x35x150  2.5          plane+child+strips -              26572      30823    1.15     77.4  5.5e-16
   10x70x210  2.5          plane+child+strips -              66267      71740    1.04     95.2  5.3e-16
   10x75x210  2.5          plane+child+strips -              75084      78848    1.04     90.5  6.6e-16
   10x150x35  2.5          plane+child+strips -              31803      41258    1.28     64.7  6.4e-16
   10x210x70  2.5          plane+child+strips -              66170      68459    0.98     95.3  7.1e-16
   10x210x75  2.5          plane+child+strips -              89612      88768    0.88     75.9  6.7e-16
  10x420x525  2.5          plane+child+strips -            1204800    1645781    1.20     96.4  6.7e-16
  10x525x420  2.5          plane+child+strips -            1163725    1291212    1.10     99.8  7.8e-16
   15x18x135  3.5          plane+child+strips -              20326      21644    0.99     67.9  6.8e-16
   15x54x225  3.5          plane+child+strips -              96190     102635    1.03     82.8  6.6e-16
   15x135x18  3.5          plane+child+strips -              22549      20299    0.84     61.2  7.2e-16
   15x225x54  3.5          plane+child+strips -              84733      81676    0.89     94.0  6.5e-16
  15x315x525  3.5          plane+child+strips -            1221063    1697725    1.24    107.9  7.7e-16
  15x420x630  3.5          plane+child+strips -            2001300    2079444    1.03    108.7  8.0e-16
  15x525x315  3.5          plane+child+strips -            1386550    1575668    1.13     95.0  8.8e-16
  15x630x420  3.5          plane+child+strips -            2282338    2156412    0.93     95.3  7.3e-16
    18x18x18  2.3^2        plane+payonce+stages -               7066       4729    0.64     25.8  6.2e-16
    18x18x21  2.3^2        plane+payonce+stages -               9707       6874    0.68     22.3  5.4e-16
    18x21x18  2.3^2        plane+payonce+stages -               9623       7155    0.71     22.5  5.1e-16
   18x42x225  2.3^2        plane+payonce+stages -              85804      98647    1.14     86.1  6.7e-16
  18x150x420  2.3^2        plane+payonce+stages -             506788     491769    0.88    112.5  6.6e-16
   18x225x42  2.3^2        plane+payonce+stages -              94730      82539    0.84     78.0  7.6e-16
  18x420x150  2.3^2        plane+payonce+stages -             525275     558987    1.06    108.6  7.3e-16
    21x18x18  3.7          plane+payonce+stages -               7757       5895    0.73     27.9  5.0e-16
    21x21x21  3.7          plane+payonce+stages -              10829      12272    1.11     28.2  4.6e-16
    21x21x24  3.7          plane+payonce+stages -              10606      10994    0.96     33.4  4.3e-16
    21x24x21  3.7          plane+payonce+stages -              11473      11481    0.99     30.8  5.4e-16
   21x35x225  3.7          plane+payonce+stages -              82408     111616    1.32     87.0  6.1e-16
  21x210x525  3.7          plane+child+strips -            1168787    1642468    1.40    104.7  7.1e-16
   21x225x35  3.7          plane+payonce+stages -             101433     108293    1.06     70.7  5.9e-16
  21x525x210  3.7          plane+child+strips -            1097938    1388318    1.26    111.5  7.1e-16
    24x21x21  2^3.3        plane+payonce+stages -              11482      12263    1.06     30.8  5.1e-16
    24x42x42  2^3.3        plane+payonce+stages -              19768      25818    1.30     82.3  5.7e-16
   24x70x315  2^3.3        plane+payonce+stages -             223950     298612    1.19    112.3  7.1e-16
   24x75x315  2^3.3        plane+payonce+stages -             245462     323531    1.24    110.4  6.6e-16
   24x315x70  2^3.3        plane+payonce+stages -             226788     251412    1.10    110.9  6.0e-16
   24x315x75  2^3.3        plane+payonce+stages -             285400     341418    1.05     94.9  6.5e-16
   35x10x150  5.7          plane+payonce+stages -              20042      28647    1.42    102.7  5.9e-16
    35x35x35  5.7          plane+payonce+stages -              23843      25488    1.04     69.2  4.8e-16
    35x35x42  5.7          plane+payonce+stages -              25819      26755    1.01     78.0  5.9e-16
    35x42x35  5.7          plane+payonce+stages -              27509      31044    1.10     73.2  5.3e-16
    35x42x42  5.7          plane+payonce+stages -              30192      31939    1.03     81.4  5.8e-16
   35x75x420  5.7          plane+payonce+stages -             450825     486912    1.08    122.7  6.6e-16
   35x150x10  5.7          plane+payonce+stages -              30429      28948    0.95     67.6  6.6e-16
   35x420x75  5.7          plane+payonce+stages -             585062     644919    0.98     94.6  8.1e-16
    42x35x35  2.3.7        plane+payonce+stages -              28661      31062    1.06     70.2  5.1e-16
    42x35x42  2.3.7        plane+payonce+stages -              30211      32686    1.02     81.3  5.4e-16
    42x42x35  2.3.7        plane+payonce+stages -              33827      38166    1.09     72.6  6.1e-16
  42x105x525  2.3.7        plane+child+strips -            1094462    1389844    1.25    111.8  7.4e-16
  42x150x630  2.3.7        plane+child+strips -            1771913    1893612    1.06    122.8  7.8e-16
  42x525x105  2.3.7        plane+child+strips -            1222800    1430075    1.11    100.1  7.1e-16
  42x630x150  2.3.7        plane+child+strips -            1757037    2102406    1.17    123.8  7.2e-16
    45x45x54  3^2.5        plane+payonce+stages -              49111      58296    1.15     93.2  6.6e-16
    45x54x45  3^2.5        plane+payonce+stages -              57697      63652    1.03     79.3  6.0e-16
    45x54x54  3^2.5        plane+payonce+stages -              57310      66703    1.15     97.3  5.9e-16
    45x75x75  3^2.5        plane+payonce+stages -             134620     143603    1.04     84.4  7.0e-16
  45x135x630  3^2.5        plane+child+strips -            1710562    1874019    1.08    122.3  8.9e-16
  45x630x135  3^2.5        plane+child+strips -            1866838    2377193    1.06    112.1  8.4e-16
    54x45x45  2.3^3        plane+payonce+stages -              55267      64507    1.10     82.8  7.4e-16
    54x45x54  2.3^3        plane+payonce+stages -              58810      66908    1.11     94.8  8.3e-16
    54x54x45  2.3^3        plane+payonce+stages -              67697      78890    1.13     82.4  7.1e-16
    54x54x54  2.3^3        plane+payonce+stages -              70156      77642    1.09     96.9  6.0e-16
   75x10x210  3.5^2        plane+payonce+stages -              59892      71878    1.19    113.5  6.2e-16
   75x24x315  3.5^2        plane+payonce+stages -             275300     321056    1.13     98.4  6.5e-16
  75x105x105  3.5^2        plane+payonce+stages -             479025     429975    0.83     84.8  7.3e-16
   75x210x10  3.5^2        plane+payonce+stages -              91404      78642    0.85     74.4  8.2e-16
   75x315x24  3.5^2        plane+payonce+stages -             307850     353056    1.13     88.0  6.5e-16
 100x100x100  2^2.5^2      plane+payonce+stages -             434975     425587    0.98    114.6  5.3e-16
 100x100x105  2^2.5^2      plane+payonce+stages -             550763     521219    0.93     95.3  5.4e-16
 100x105x100  2^2.5^2      plane+payonce+stages -             450288     472037    0.98    116.6  6.6e-16
 100x105x105  2^2.5^2      plane+payonce+stages -             571813     573406    1.00     96.8  6.9e-16
 105x100x100  3.5.7        plane+payonce+stages -             466462     466538    1.00    112.6  6.0e-16
 105x100x105  3.5.7        plane+payonce+stages -             593600     579869    0.86     93.2  7.2e-16
 105x105x100  3.5.7        plane+payonce+stages -             487675     513200    1.00    113.4  7.5e-16
    135x6x42  3^3.5        plane+payonce+stages -              17813      38096    2.12     71.9  6.0e-16
    135x6x45  3^3.5        plane+payonce+stages -              19377      45713    2.11     71.3  7.6e-16
    135x9x35  3^3.5        plane+payonce+stages -              23667      29909    1.15     69.1  6.0e-16
   135x15x18  3^3.5        plane+payonce+stages -              22596      25738    1.09     61.1  7.2e-16
 135x135x135  3^3.5        plane+child+strips -            1431675    1305731    0.91     91.2  8.2e-16
 135x135x150  3^3.5        plane+child+strips -            1125525    1198750    0.98    129.8  8.6e-16
 135x150x135  3^3.5        plane+child+strips -            1301463    1444037    1.02    112.3  7.7e-16
 135x150x150  3^3.5        plane+child+strips -            1264025    1321444    1.02    129.4  8.7e-16
    150x6x54  2.3.5^2      plane+payonce+stages -              23490      46682    1.86     80.5  6.7e-16
    150x9x35  2.3.5^2      plane+payonce+stages -              26249      31970    1.09     69.9  6.4e-16
   150x10x35  2.3.5^2      plane+payonce+stages -              28537      32325    1.11     72.1  5.1e-16
   150x35x10  2.3.5^2      plane+payonce+stages -              32864      31451    0.95     62.6  6.3e-16
 150x135x135  2.3.5^2      plane+child+strips -            1388737    1442393    1.02    105.2  7.6e-16
 150x135x150  2.3.5^2      plane+child+strips -            1234400    1319156    1.05    132.5  8.5e-16
 150x150x135  2.3.5^2      plane+child+strips -            1460562    1589900    1.08    112.0  8.8e-16
 150x150x150  2.3.5^2      plane+child+strips -            1392787    1460549    1.00    131.4  8.9e-16
    210x9x75  2.3.5.7      plane+payonce+stages -              68825      85261    1.10     88.1  7.3e-16
   210x10x70  2.3.5.7      plane+payonce+stages -              57889      71118    1.20    109.0  6.7e-16
   210x10x75  2.3.5.7      plane+payonce+stages -              72860      89270    1.21     93.3  8.0e-16
   210x75x10  2.3.5.7      plane+payonce+stages -              88816      85620    0.96     76.5  9.7e-16
   225x6x135  3^2.5^2      plane+payonce+stages -              76967     161271    2.06    103.5  6.6e-16
   225x15x54  3^2.5^2      plane+payonce+stages -              75995      88978    1.16    104.8  6.3e-16
   225x18x42  3^2.5^2      plane+payonce+stages -              82474      84898    1.03     89.6  6.0e-16
   225x21x35  3^2.5^2      plane+payonce+stages -              85004     127846    1.48     84.3  5.8e-16
   300x9x420  2^2.3.5^2    plane+payonce+stages -             445625     557318    1.24    128.0  8.7e-16
  300x21x630  2^2.3.5^2    plane+child+strips -            1822725    2731781    1.45    119.3  8.0e-16
   300x420x9  2^2.3.5^2    plane+payonce+stages -             694137     802962    1.15     82.1  9.0e-16
  300x630x21  2^2.3.5^2    plane+child+strips -            2724550    2892593    1.04     79.8  8.0e-16
   315x9x225  3^2.5.7      plane+payonce+stages -             287513     415887    1.44    107.0  7.6e-16
   315x24x70  3^2.5.7      plane+payonce+stages -             208137     280144    1.34    120.9  5.3e-16
   315x24x75  3^2.5.7      plane+payonce+stages -             263613     351713    1.32    102.8  6.1e-16
   315x75x24  3^2.5.7      plane+payonce+stages -             273900     329025    1.20     98.9  6.6e-16
   420x9x300  2^2.3.5.7    plane+payonce+stages -             434563     583387    1.33    131.2  6.6e-16
  420x18x150  2^2.3.5.7    plane+payonce+stages -             458300     561494    1.20    124.4  6.8e-16
   420x35x75  2^2.3.5.7    plane+payonce+stages -             552687     659156    1.04    100.1  8.2e-16
   420x300x9  2^2.3.5.7    plane+payonce+stages -             681325     765537    1.12     83.7  7.7e-16
  525x10x420  3.5^2.7      plane+child+strips -             979488    1097944    1.12    118.6  7.0e-16
  525x15x315  3.5^2.7      plane+child+strips -            1227162    1513919    1.22    107.3  7.9e-16
  525x21x210  3.5^2.7      plane+child+strips -            1182600    1543463    1.17    103.5  6.6e-16
  525x42x105  3.5^2.7      plane+child+strips -            1302812    1380187    1.05     93.9  7.1e-16
  630x15x420  2.3^2.5.7    plane+child+strips -            1914913    2102887    1.08    113.6  7.5e-16
  630x42x150  2.3^2.5.7    plane+child+strips -            1885362    2134912    1.11    115.4  8.9e-16
  630x45x135  2.3^2.5.7    plane+child+strips -            2104700    2380431    1.02     99.4  9.2e-16
  630x300x21  2.3^2.5.7    plane+child+strips -            2927662    2951775    0.86     74.3  8.5e-16
```


## by route (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 plane+payonce+stages            76      4     19   0.86   1.09   1.34    1.10
 plane+child+strips              68      0      9   0.98   1.11   1.45    1.15
 child                           16      2      3   0.62   1.53   2.47    1.43
 ALL                            160      6     31   0.93   1.11   1.57    1.15
```


## by column class (N1) (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 even column                     80      4     14   0.93   1.11   1.70    1.16
 odd column                      80      2     17   0.93   1.10   1.47    1.14
 ALL                            160      6     31   0.93   1.11   1.57    1.15
```


## by size (points) (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 > 65536 points                  96      0     18   0.93   1.09   1.32    1.10
 4097..65536                     48      4     10   0.84   1.11   1.70    1.16
 1025..4096                       8      0      1   0.96   1.86   2.58    1.71
 257..1024                        8      2      2   0.55   1.47   1.71    1.19
 ALL                            160      6     31   0.93   1.11   1.57    1.15
```


worst 10: 10x10x10 (child 0.55), 9x9x9 (child 0.62), 18x18x18 (plane+payonce+stages 0.64), 18x18x21 (plane+payonce+stages 0.68), 18x21x18 (plane+payonce+stages 0.71), 21x18x18 (plane+payonce+stages 0.73), 75x105x105 (plane+payonce+stages 0.83), 18x225x42 (plane+payonce+stages 0.84), 15x135x18 (plane+child+strips 0.84), 75x210x10 (plane+payonce+stages 0.85)
best 5: 6x9x24 (child 2.58), 9x6x24 (child 2.47), 135x6x42 (plane+payonce+stages 2.12), 135x6x45 (plane+payonce+stages 2.11), 225x6x135 (plane+payonce+stages 2.06)
