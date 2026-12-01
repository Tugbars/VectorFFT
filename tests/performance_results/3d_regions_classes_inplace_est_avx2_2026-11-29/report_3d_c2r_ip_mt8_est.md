# gauntlet report (3D)

run: `3d_regions_classes_inplace_est_avx2_2026-11-29`  contract: 3D c2r interleaved, natural, in place, K=1_c2r_ip_mt8_est  cells: 160 listed, 160 benched, comparator: MKL DFTI 3D (in place)

control cell 64x64x64: 6 readings, 0.925..1.516

threaded plans that ran serial (engaged = 0 at both flips): 17: 10x10x10, 10x10x9, 10x9x10, 10x9x9, 6x10x70, 6x6x35, 6x6x42, 6x9x21, 6x9x24, 9x10x10, 9x10x9, 9x6x21, 9x6x24, 9x9x10, 9x9x15, 9x9x18, 9x9x9


## every shape

```
       shape  N1 factors   route  served       ours ns     cmp ns       x   GFLOPS   rt err
      6x6x35  2.3          child  -               1915       2029    1.06     16.9  1.0e-15
      6x6x42  2.3          child  -               1629       2200    1.32     24.5  1.1e-15
      6x9x21  2.3          child  -               1773       4556    2.37     16.2  9.9e-16
      6x9x24  2.3          child  -               1181       4293    3.46     28.4  9.9e-16
     6x10x70  2.3          child  -               3840       5738    1.39     32.9  1.0e-15
     6x15x70  2.3          plane+child+strips -               4530       6339    1.23     43.9  1.3e-15
     6x15x75  2.3          plane+child+strips -               4918       7658    1.34     43.6  1.3e-15
    6x42x135  2.3          plane+child+strips -              18527      20291    1.07     69.1  1.5e-15
    6x45x135  2.3          plane+child+strips -              19497      22057    1.09     70.8  1.7e-15
    6x54x150  2.3          plane+child+strips -              22126      28401    1.01     85.5  1.7e-15
    6x135x42  2.3          plane+child+strips -              20268      23148    1.13     63.2  1.5e-15
    6x135x45  2.3          plane+child+strips -              20934      25307    1.19     66.0  1.6e-15
   6x135x225  2.3          plane+child+strips -              83148      90138    1.06     95.8  1.9e-15
    6x150x54  2.3          plane+child+strips -              24994      27057    1.00     75.7  1.5e-15
   6x225x135  2.3          plane+child+strips -              87629     100807    1.07     90.9  1.9e-15
      9x6x21  3^2          child  -               2223       4378    1.89     12.9  1.1e-15
      9x6x24  3^2          child  -               1329       4552    3.34     25.2  8.6e-16
       9x9x9  3^2          child  -               1166        537    0.46     14.9  9.9e-16
      9x9x10  3^2          child  -                664       1624    2.31     29.5  9.6e-16
      9x9x15  3^2          child  -               1871       1901    1.01     16.6  8.9e-16
      9x9x18  3^2          child  -               2127       1937    0.90     18.0  1.3e-15
      9x9x70  3^2          plane+child+strips -               4093       3847    0.94     43.2  1.1e-15
      9x9x75  3^2          plane+child+strips -               4379       4723    1.06     43.6  1.4e-15
      9x10x9  3^2          child  -               1190       1661    1.39     16.4  9.9e-16
     9x10x10  3^2          child  -                712       1561    2.04     31.0  6.9e-16
     9x10x70  3^2          plane+child+strips -               4226       3826    0.89     47.0  1.1e-15
     9x10x75  3^2          plane+child+strips -               4990       4839    0.96     43.0  1.2e-15
    9x35x135  3^2          plane+child+strips -              21631      26589    1.00     75.6  1.3e-15
    9x35x150  3^2          plane+child+strips -              21310      21281    0.98     86.1  1.8e-15
    9x75x210  3^2          plane+child+strips -              57479      66439    0.87    105.5  1.7e-15
    9x135x35  3^2          plane+child+strips -              24674      26205    1.04     66.2  1.5e-15
    9x150x35  3^2          plane+child+strips -              27442      30790    1.08     66.8  1.6e-15
    9x210x75  3^2          plane+child+strips -              74304      77903    1.03     81.6  1.7e-15
   9x225x315  3^2          plane+child+strips -             292713     312250    1.06    105.1  2.1e-15
   9x300x420  3^2          plane+child+strips -             507650     475963    0.92    112.3  2.0e-15
   9x315x225  3^2          plane+child+strips -             313763     346968    1.03     98.0  2.1e-15
   9x420x300  3^2          plane+child+strips -             470838     483137    0.94    121.1  2.0e-15
      10x9x9  2.5          child  -               1236       1843    1.46     15.8  9.4e-16
     10x9x10  2.5          child  -                738       1729    2.20     29.9  8.5e-16
     10x10x9  2.5          child  -               1327       1724    1.25     16.6  8.8e-16
    10x10x10  2.5          child  -                803        638    0.79     31.0  7.5e-16
    10x10x75  2.5          plane+child+strips -               4918       4853    0.98     49.1  1.3e-15
   10x35x150  2.5          plane+child+strips -              22128      21713    0.96     93.0  1.4e-15
   10x70x210  2.5          plane+child+strips -              57000      48437    0.84    110.7  1.5e-15
   10x75x210  2.5          plane+child+strips -              61356      53376    0.85    110.8  1.6e-15
   10x150x35  2.5          plane+child+strips -              28095      34055    1.18     73.3  1.5e-15
   10x210x70  2.5          plane+child+strips -              60567      52656    0.86    104.2  1.6e-15
   10x210x75  2.5          plane+child+strips -              77632      77718    0.96     87.6  1.7e-15
  10x420x525  2.5          plane+child+strips -            1256562    1222325    0.96     92.4  2.2e-15
  10x525x420  2.5          plane+child+strips -            1153488     906512    0.77    100.7  2.0e-15
   15x18x135  3.5          plane+child+strips -              13232      16202    1.02    104.4  1.5e-15
   15x54x225  3.5          plane+child+strips -              67133      56169    0.79    118.6  1.8e-15
   15x135x18  3.5          plane+child+strips -              16934      16536    0.81     81.5  1.5e-15
   15x225x54  3.5          plane+child+strips -              70529      50478    0.68    112.9  1.8e-15
  15x315x525  3.5          plane+child+strips -            1189300     894869    0.74    110.8  2.2e-15
  15x420x630  3.5          plane+child+strips -            2980613    1112006    0.37     73.0  2.3e-15
  15x525x315  3.5          plane+child+strips -            1163988     907731    0.76    113.2  2.0e-15
  15x630x420  3.5          plane+child+strips -            2985100    1111563    0.37     72.9  2.2e-15
    18x18x18  2.3^2        plane+child+strips -               5418       3918    0.71     33.7  1.4e-15
    18x18x21  2.3^2        plane+child+strips -               5839       4798    0.78     37.1  1.3e-15
    18x21x18  2.3^2        plane+child+strips -               5911       5342    0.90     36.6  1.3e-15
   18x42x225  2.3^2        plane+child+strips -              70126      63304    0.86    105.4  1.7e-15
  18x150x420  2.3^2        plane+child+strips -             378987     300044    0.79    150.5  2.1e-15
   18x225x42  2.3^2        plane+child+strips -              77783      69422    0.83     95.0  2.1e-15
  18x420x150  2.3^2        plane+child+strips -             371600     348337    0.91    153.4  2.3e-15
    21x18x18  3.7          plane+child+strips -               6171       4473    0.71     35.1  1.4e-15
    21x21x21  3.7          plane+child+strips -               7630       7504    0.97     40.0  1.2e-15
    21x21x24  3.7          plane+child+strips -               7182       6423    0.88     49.3  9.7e-16
    21x24x21  3.7          plane+child+strips -               8268       6899    0.79     42.8  1.3e-15
   21x35x225  3.7          plane+child+strips -              75692      65106    0.84     94.7  1.6e-15
  21x210x525  3.7          plane+child+strips -            1101012     965187    0.75    111.1  2.3e-15
   21x225x35  3.7          plane+child+strips -              86296      76441    0.81     83.1  1.8e-15
  21x525x210  3.7          plane+child+strips -             928288     722162    0.71    131.8  2.2e-15
    24x21x21  2^3.3        plane+child+strips -               7089       7439    1.04     49.9  1.2e-15
    24x42x42  2^3.3        plane+child+strips -              18943      14901    0.75     85.9  1.3e-15
   24x70x315  2^3.3        plane+child+strips -             166588     156062    0.90    151.0  1.8e-15
   24x75x315  2^3.3        plane+child+strips -             175013     183887    0.96    154.8  1.8e-15
   24x315x70  2^3.3        plane+child+strips -             176150     147419    0.81    142.8  1.8e-15
   24x315x75  2^3.3        plane+child+strips -             217775     236331    0.94    124.4  2.1e-15
   35x10x150  5.7          plane+child+strips -              20620      23867    1.02     99.8  1.4e-15
    35x35x35  5.7          plane+child+strips -              22773      21065    0.90     72.4  1.2e-15
    35x35x42  5.7          plane+child+strips -              24392      24418    0.95     82.5  1.4e-15
    35x42x35  5.7          plane+child+strips -              26516      24651    0.92     75.9  1.3e-15
    35x42x42  5.7          plane+child+strips -              29598      25461    0.84     83.0  1.3e-15
   35x75x420  5.7          plane+child+strips -             361000     273662    0.75    153.3  1.7e-15
   35x150x10  5.7          plane+child+strips -              24628      32655    1.32     83.6  1.3e-15
   35x420x75  5.7          plane+child+strips -             439525     458312    1.03    125.9  1.9e-15
    42x35x35  2.3.7        plane+child+strips -              25756      30859    0.95     78.2  1.5e-15
    42x35x42  2.3.7        plane+child+strips -              30894      27227    0.85     79.5  1.4e-15
    42x42x35  2.3.7        plane+child+strips -              30250      30708    0.95     81.2  1.5e-15
  42x105x525  2.3.7        plane+child+strips -             744475     823706    1.10    164.4  1.9e-15
  42x150x630  2.3.7        plane+child+strips -            1499425    1020375    0.67    145.1  2.4e-15
  42x525x105  2.3.7        plane+child+strips -             774987     929150    1.09    157.9  2.1e-15
  42x630x150  2.3.7        plane+child+strips -            1537175    1128331    0.73    141.5  2.2e-15
    45x45x54  3^2.5        plane+child+strips -              44050      45127    0.93    103.9  1.8e-15
    45x54x45  3^2.5        plane+child+strips -              45678      45454    0.98    100.2  1.7e-15
    45x54x54  3^2.5        plane+child+strips -              49600      42583    0.81    112.4  2.0e-15
    45x75x75  3^2.5        plane+child+strips -             102200      91823    0.88    111.1  1.7e-15
  45x135x630  3^2.5        plane+child+strips -            1489500     929443    0.62    140.5  2.7e-15
  45x630x135  3^2.5        plane+child+strips -            1613587    1459643    0.90    129.7  2.2e-15
    54x45x45  2.3^3        plane+child+strips -              42314      47906    1.08    108.1  1.9e-15
    54x45x54  2.3^3        plane+child+strips -              52433      67272    1.26    106.4  2.1e-15
    54x54x45  2.3^3        plane+child+strips -              49443      53948    1.09    112.8  2.0e-15
    54x54x54  2.3^3        plane+child+strips -              56420      48028    0.73    120.5  2.1e-15
   75x10x210  3.5^2        plane+child+strips -              63376      50230    0.77    107.3  1.5e-15
   75x24x315  3.5^2        plane+child+strips -             228575     237463    0.78    118.5  1.7e-15
  75x105x105  3.5^2        plane+child+strips -             372325     277912    0.74    109.1  2.2e-15
   75x210x10  3.5^2        plane+child+strips -              76468      72390    0.94     88.9  1.5e-15
   75x315x24  3.5^2        plane+child+strips -             259850     194287    0.74    104.3  1.6e-15
 100x100x100  2^2.5^2      plane+child+strips -             299275     248087    0.81    166.5  1.9e-15
 100x100x105  2^2.5^2      plane+child+strips -             361038     332819    0.88    145.4  1.6e-15
 100x105x100  2^2.5^2      plane+child+strips -             299100     266412    0.87    175.5  1.8e-15
 100x105x105  2^2.5^2      plane+child+strips -             370350     361937    0.95    149.4  1.9e-15
 105x100x100  3.5.7        plane+child+strips -             368250     272981    0.69    142.6  1.8e-15
 105x100x105  3.5.7        plane+child+strips -             447662     368087    0.80    123.6  1.9e-15
 105x105x100  3.5.7        plane+child+strips -             363513     294568    0.80    152.2  2.0e-15
    135x6x42  3^3.5        plane+child+strips -              24435      28518    1.11     52.4  1.4e-15
    135x6x45  3^3.5        plane+child+strips -              24370      30388    1.13     56.7  1.5e-15
    135x9x35  3^3.5        plane+child+strips -              27503      29107    1.03     59.4  1.5e-15
   135x15x18  3^3.5        plane+child+strips -              27992      24182    0.86     49.3  1.7e-15
 135x135x135  3^3.5        plane+child+strips -             712450     779437    1.05    183.3  2.3e-15
 135x135x150  3^3.5        plane+child+strips -             682300     617556    0.90    214.2  2.3e-15
 135x150x135  3^3.5        plane+child+strips -             824475     879868    1.01    177.2  2.3e-15
 135x150x150  3^3.5        plane+child+strips -             764187     687550    0.87    214.0  2.3e-15
    150x6x54  2.3.5^2      plane+child+strips -              29767      31822    1.04     63.5  1.6e-15
    150x9x35  2.3.5^2      plane+child+strips -              26739      30427    1.10     68.6  1.3e-15
   150x10x35  2.3.5^2      plane+child+strips -              26999      35877    1.17     76.2  1.3e-15
   150x35x10  2.3.5^2      plane+child+strips -              34992      38733    0.92     58.8  1.1e-15
 150x135x135  2.3.5^2      plane+child+strips -             986125     867087    0.73    148.2  2.2e-15
 150x135x150  2.3.5^2      plane+child+strips -             950137     679331    0.71    172.1  2.3e-15
 150x150x135  2.3.5^2      plane+child+strips -            1108362     972619    0.85    147.5  2.3e-15
 150x150x150  2.3.5^2      plane+child+strips -            1066925     751631    0.70    171.5  2.2e-15
    210x9x75  2.3.5.7      plane+child+strips -              62607      71302    1.14     96.9  1.9e-15
   210x10x70  2.3.5.7      plane+child+strips -              61819      59748    0.86    102.0  1.5e-15
   210x10x75  2.3.5.7      plane+child+strips -              68628      71700    1.02     99.1  1.8e-15
   210x75x10  2.3.5.7      plane+child+strips -              80080      91824    1.09     84.9  1.5e-15
   225x6x135  3^2.5^2      plane+child+strips -              69371      88330    1.27    114.8  1.8e-15
   225x15x54  3^2.5^2      plane+child+strips -              77286      64895    0.81    103.0  1.9e-15
   225x18x42  3^2.5^2      plane+child+strips -              80574      74800    0.82     91.7  1.7e-15
   225x21x35  3^2.5^2      plane+child+strips -              73721      84379    1.07     97.2  1.6e-15
   300x9x420  2^2.3.5^2    plane+child+strips -             276225     437225    1.35    206.4  1.9e-15
  300x21x630  2^2.3.5^2    plane+child+strips -            1011100    1369394    1.35    215.1  2.1e-15
   300x420x9  2^2.3.5^2    plane+child+strips -             497825     625062    1.12    114.5  2.2e-15
  300x630x21  2^2.3.5^2    plane+child+strips -            1612412    1941625    1.20    134.9  2.0e-15
   315x9x225  3^2.5.7      plane+child+strips -             201375     285188    1.40    152.7  2.0e-15
   315x24x70  3^2.5.7      plane+child+strips -             170950     162981    0.95    147.1  1.7e-15
   315x24x75  3^2.5.7      plane+child+strips -             219725     212306    0.94    123.3  1.8e-15
   315x75x24  3^2.5.7      plane+child+strips -             198925     240062    1.04    136.2  1.6e-15
   420x9x300  2^2.3.5.7    plane+child+strips -             340575     417831    1.22    167.4  2.3e-15
  420x18x150  2^2.3.5.7    plane+child+strips -             376350     344738    0.88    151.5  2.0e-15
   420x35x75  2^2.3.5.7    plane+child+strips -             511762     418462    0.81    108.1  1.9e-15
   420x300x9  2^2.3.5.7    plane+child+strips -             635450     585912    0.92     89.7  2.1e-15
  525x10x420  3.5^2.7      plane+child+strips -             572675     726175    1.26    202.8  1.8e-15
  525x15x315  3.5^2.7      plane+child+strips -             725937     834625    1.15    181.5  2.1e-15
  525x21x210  3.5^2.7      plane+child+strips -             662000     831393    1.25    184.9  2.2e-15
  525x42x105  3.5^2.7      plane+child+strips -             780637     820487    1.04    156.8  2.1e-15
  630x15x420  2.3^2.5.7    plane+child+strips -            1099438    1036475    0.93    197.8  2.1e-15
  630x42x150  2.3^2.5.7    plane+child+strips -            1190175    1092337    0.87    182.8  2.1e-15
  630x45x135  2.3^2.5.7    plane+child+strips -            1235375    1316831    1.01    169.4  2.1e-15
  630x300x21  2.3^2.5.7    plane+child+strips -            1822187    1804543    0.98    119.4  2.3e-15
```


## by route (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 plane+child+strips             143     29     90   0.74   0.94   1.17    0.92
 child                           17      2      3   0.79   1.39   3.34    1.49
 ALL                            160     31     93   0.74   0.95   1.32    0.97
```


## by column class (N1) (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 even column                     80     12     43   0.77   0.96   1.34    1.01
 odd column                      80     19     50   0.74   0.93   1.27    0.94
 ALL                            160     31     93   0.74   0.95   1.32    0.97
```


## by size (points) (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 > 65536 points                  96     24     66   0.73   0.90   1.15    0.90
 4097..65536                     48      5     24   0.79   0.99   1.19    0.99
 1025..4096                       8      0      1   0.90   1.61   3.46    1.69
 257..1024                        8      2      2   0.46   1.42   2.31    1.33
 ALL                            160     31     93   0.74   0.95   1.32    0.97
```


worst 10: 15x630x420 (plane+child+strips 0.37), 15x420x630 (plane+child+strips 0.37), 9x9x9 (child 0.46), 45x135x630 (plane+child+strips 0.62), 42x150x630 (plane+child+strips 0.67), 15x225x54 (plane+child+strips 0.68), 105x100x100 (plane+child+strips 0.69), 150x150x150 (plane+child+strips 0.70), 21x18x18 (plane+child+strips 0.71), 150x135x150 (plane+child+strips 0.71)
best 5: 6x9x24 (child 3.46), 9x6x24 (child 3.34), 6x9x21 (child 2.37), 9x9x10 (child 2.31), 10x9x10 (child 2.20)
