# gauntlet report (3D)

run: `3d_regions_classes_inplace_est_avx2_2026-11-29`  contract: 3D c2r interleaved, natural, in place, K=1_c2r_ip_mt4_est  cells: 160 listed, 160 benched, comparator: MKL DFTI 3D (in place)

control cell 64x64x64: 6 readings, 0.928..0.968

threaded plans that ran serial (engaged = 0 at both flips): 16: 10x10x10, 10x10x9, 10x9x10, 10x9x9, 6x6x35, 6x6x42, 6x9x21, 6x9x24, 9x10x10, 9x10x9, 9x6x21, 9x6x24, 9x9x10, 9x9x15, 9x9x18, 9x9x9


## every shape

```
       shape  N1 factors   route  served       ours ns     cmp ns       x   GFLOPS   rt err
      6x6x35  2.3          child  -               1929       2705    1.27     16.8  1.0e-15
      6x6x42  2.3          child  -               1633       2827    1.64     24.5  1.1e-15
      6x9x21  2.3          child  -               1786       2797    1.55     16.1  9.9e-16
      6x9x24  2.3          child  -               1171       2752    2.27     28.6  9.9e-16
     6x10x70  2.3          plane+child+strips -               3457       4615    1.25     36.6  1.0e-15
     6x15x70  2.3          plane+child+strips -               5060       6056    1.18     39.3  1.3e-15
     6x15x75  2.3          plane+child+strips -               5881       7597    1.28     36.5  1.3e-15
    6x42x135  2.3          plane+child+strips -              23174      31612    1.26     55.2  1.5e-15
    6x45x135  2.3          plane+child+strips -              24079      34322    1.42     57.3  1.7e-15
    6x54x150  2.3          plane+child+strips -              28291      37209    1.31     66.9  1.7e-15
    6x135x42  2.3          plane+child+strips -              25076      32500    1.21     51.1  1.5e-15
    6x135x45  2.3          plane+child+strips -              26689      39571    1.45     51.7  1.6e-15
   6x135x225  2.3          plane+child+strips -             118590     160495    1.32     67.1  1.9e-15
    6x150x54  2.3          plane+child+strips -              32363      43508    1.32     58.4  1.5e-15
   6x225x135  2.3          plane+child+strips -             115343     168571    1.36     69.0  1.9e-15
      9x6x21  3^2          child  -               2250       2796    1.23     12.8  1.1e-15
      9x6x24  3^2          child  -               1251       2712    2.04     26.8  8.6e-16
       9x9x9  3^2          child  -               1165        544    0.46     14.9  9.9e-16
      9x9x10  3^2          child  -                700       1669    2.38     28.0  9.6e-16
      9x9x15  3^2          child  -               1840       2064    1.01     16.9  8.9e-16
      9x9x18  3^2          child  -               2130       2088    0.96     18.0  1.3e-15
      9x9x70  3^2          plane+child+strips -               4411       4815    1.08     40.1  1.1e-15
      9x9x75  3^2          plane+child+strips -               5272       6070    1.14     36.2  1.4e-15
      9x10x9  3^2          child  -               1194       1783    1.49     16.4  9.9e-16
     9x10x10  3^2          child  -                711       1634    2.26     31.1  6.9e-16
     9x10x70  3^2          plane+child+strips -               4661       4988    1.06     42.6  1.1e-15
     9x10x75  3^2          plane+child+strips -               5657       6398    1.12     37.9  1.2e-15
    9x35x135  3^2          plane+child+strips -              27874      33325    1.19     58.6  1.3e-15
    9x35x150  3^2          plane+child+strips -              27445      29602    1.05     66.8  1.8e-15
    9x75x210  3^2          plane+child+strips -              77904      71343    0.90     77.8  1.7e-15
    9x135x35  3^2          plane+child+strips -              33071      41605    1.22     49.4  1.5e-15
    9x150x35  3^2          plane+child+strips -              36717      43139    1.16     50.0  1.6e-15
    9x210x75  3^2          plane+child+strips -             101196     109630    1.08     59.9  1.7e-15
   9x225x315  3^2          plane+child+strips -             426875     474456    1.11     72.0  2.1e-15
   9x300x420  3^2          plane+child+strips -             723175     712506    0.98     78.8  2.0e-15
   9x315x225  3^2          plane+child+strips -             451850     518750    1.14     68.1  2.1e-15
   9x420x300  3^2          plane+child+strips -             702862     722487    1.01     81.1  2.0e-15
      10x9x9  2.5          child  -               1228       1773    1.39     15.9  9.4e-16
     10x9x10  2.5          child  -                753       1706    2.17     29.3  8.5e-16
     10x10x9  2.5          child  -               1326       1811    1.34     16.7  8.8e-16
    10x10x10  2.5          child  -                803        639    0.79     31.0  7.5e-16
    10x10x75  2.5          plane+child+strips -               6098       6547    1.05     39.6  1.3e-15
   10x35x150  2.5          plane+child+strips -              28929      30174    1.03     71.1  1.4e-15
   10x70x210  2.5          plane+child+strips -              76567      66233    0.85     82.4  1.5e-15
   10x75x210  2.5          plane+child+strips -              82572      71786    0.87     82.3  1.6e-15
   10x150x35  2.5          plane+child+strips -              37978      42180    1.09     54.2  1.5e-15
   10x210x70  2.5          plane+child+strips -              80878      72800    0.89     78.0  1.6e-15
   10x210x75  2.5          plane+child+strips -             107172     110016    1.00     63.4  1.7e-15
  10x420x525  2.5          plane+child+strips -            1742537    1862225    1.06     66.7  2.2e-15
  10x525x420  2.5          plane+child+strips -            1591800    1325494    0.82     73.0  2.0e-15
   15x18x135  3.5          plane+child+strips -              22286      22743    1.01     62.0  1.5e-15
   15x54x225  3.5          plane+child+strips -             103324     103266    0.97     77.1  1.8e-15
   15x135x18  3.5          plane+child+strips -              29335      25478    0.86     47.1  1.5e-15
   15x225x54  3.5          plane+child+strips -             107262      89300    0.83     74.2  1.8e-15
  15x315x525  3.5          plane+child+strips -            1781725    1737718    0.95     73.9  2.2e-15
  15x420x630  3.5          plane+child+strips -            3251200    2285162    0.68     66.9  2.3e-15
  15x525x315  3.5          plane+child+strips -            1800475    1776438    0.97     73.2  2.0e-15
  15x630x420  3.5          plane+child+strips -            3224225    2343756    0.72     67.5  2.2e-15
    18x18x18  2.3^2        plane+child+strips -               6083       5372    0.87     30.0  1.4e-15
    18x18x21  2.3^2        plane+child+strips -               7110       6736    0.90     30.5  1.3e-15
    18x21x18  2.3^2        plane+child+strips -               7017       7885    1.07     30.9  1.3e-15
   18x42x225  2.3^2        plane+child+strips -              97965     101100    1.02     75.4  1.7e-15
  18x150x420  2.3^2        plane+child+strips -             598988     490450    0.81     95.2  2.1e-15
   18x225x42  2.3^2        plane+child+strips -             102657     109095    1.01     72.0  2.1e-15
  18x420x150  2.3^2        plane+child+strips -             582125     566256    0.93     98.0  2.3e-15
    21x18x18  3.7          plane+child+strips -               7522       6672    0.88     28.8  1.4e-15
    21x21x21  3.7          plane+child+strips -              10110      12567    1.18     30.2  1.2e-15
    21x21x24  3.7          plane+child+strips -               8697      10660    1.14     40.7  9.7e-16
    21x24x21  3.7          plane+child+strips -              11029      11226    1.01     32.1  1.3e-15
   21x35x225  3.7          plane+child+strips -             115117     118694    0.95     62.3  1.6e-15
  21x210x525  3.7          plane+child+strips -            2126462    1861150    0.86     57.5  2.3e-15
   21x225x35  3.7          plane+child+strips -             135417     130602    0.96     52.9  1.8e-15
  21x525x210  3.7          plane+child+strips -            1593925    1397281    0.80     76.8  2.2e-15
    24x21x21  2^3.3        plane+child+strips -              10394      12615    1.19     34.0  1.2e-15
    24x42x42  2^3.3        plane+child+strips -              30263      28006    0.86     53.8  1.3e-15
   24x70x315  2^3.3        plane+child+strips -             258250     296462    0.99     97.4  1.8e-15
   24x75x315  2^3.3        plane+child+strips -             273200     319668    1.17     99.2  1.8e-15
   24x315x70  2^3.3        plane+child+strips -             260975     268612    0.99     96.4  1.8e-15
   24x315x75  2^3.3        plane+child+strips -             340125     385413    1.06     79.7  2.1e-15
   35x10x150  5.7          plane+child+strips -              27611      27184    0.97     74.5  1.4e-15
    35x35x35  5.7          plane+child+strips -              32267      31180    0.96     51.1  1.2e-15
    35x35x42  5.7          plane+child+strips -              36290      30602    0.83     55.5  1.4e-15
    35x42x35  5.7          plane+child+strips -              37762      36058    0.93     53.3  1.3e-15
    35x42x42  5.7          plane+child+strips -              42647      37744    0.88     57.6  1.3e-15
   35x75x420  5.7          plane+child+strips -             556812     472250    0.84     99.4  1.7e-15
   35x150x10  5.7          plane+child+strips -              35039      47364    1.33     58.7  1.3e-15
   35x420x75  5.7          plane+child+strips -             691550     798544    1.14     80.0  1.9e-15
    42x35x35  2.3.7        plane+child+strips -              37343      36431    0.92     53.9  1.5e-15
    42x35x42  2.3.7        plane+child+strips -              44078      36375    0.81     55.7  1.4e-15
    42x42x35  2.3.7        plane+child+strips -              43377      42932    0.96     56.6  1.5e-15
  42x105x525  2.3.7        plane+child+strips -            1363875    1485687    1.05     89.7  1.9e-15
  42x150x630  2.3.7        plane+child+strips -            2292300    1964000    0.84     94.9  2.4e-15
  42x525x105  2.3.7        plane+child+strips -            1361613    1704450    1.19     89.9  2.1e-15
  42x630x150  2.3.7        plane+child+strips -            2308412    2194731    0.87     94.2  2.2e-15
    45x45x54  3^2.5        plane+child+strips -              66225      63400    0.92     69.1  1.8e-15
    45x54x45  3^2.5        plane+child+strips -              68836      79089    1.13     66.5  1.7e-15
    45x54x54  3^2.5        plane+child+strips -              76010      71905    0.92     73.4  2.0e-15
    45x75x75  3^2.5        plane+child+strips -             160260     162637    0.99     70.9  1.7e-15
  45x135x630  3^2.5        plane+child+strips -            2134150    1924650    0.85     98.0  2.7e-15
  45x630x135  3^2.5        plane+child+strips -            2409363    2893437    1.13     86.8  2.2e-15
    54x45x45  2.3^3        plane+child+strips -              68556      81132    1.17     66.7  1.9e-15
    54x45x54  2.3^3        plane+child+strips -              79213      75022    0.94     70.4  2.1e-15
    54x54x45  2.3^3        plane+child+strips -              82273      93778    1.11     67.8  2.0e-15
    54x54x54  2.3^3        plane+child+strips -              91236      82944    0.74     74.5  2.1e-15
   75x10x210  3.5^2        plane+child+strips -              81640      74338    0.89     83.3  1.5e-15
   75x24x315  3.5^2        plane+child+strips -             316412     331037    1.03     85.6  1.7e-15
  75x105x105  3.5^2        plane+child+strips -             525325     499125    0.94     77.4  2.2e-15
   75x210x10  3.5^2        plane+child+strips -             105460     122404    1.14     64.5  1.5e-15
   75x315x24  3.5^2        plane+child+strips -             377025     359612    0.90     71.9  1.6e-15
 100x100x100  2^2.5^2      plane+child+strips -             481275     445400    0.90    103.5  1.9e-15
 100x100x105  2^2.5^2      plane+child+strips -             599312     605531    0.93     87.6  1.6e-15
 100x105x100  2^2.5^2      plane+child+strips -             489675     479581    0.96    107.2  1.8e-15
 100x105x105  2^2.5^2      plane+child+strips -             616625     661738    1.07     89.7  1.9e-15
 105x100x100  3.5.7        plane+child+strips -             520487     483662    0.91    100.9  1.8e-15
 105x100x105  3.5.7        plane+child+strips -             647488     669644    1.03     85.4  1.9e-15
 105x105x100  3.5.7        plane+child+strips -             528800     524844    0.99    104.6  2.0e-15
    135x6x42  3^3.5        plane+child+strips -              31834      37139    1.09     40.2  1.4e-15
    135x6x45  3^3.5        plane+child+strips -              34221      44336    1.29     40.4  1.5e-15
    135x9x35  3^3.5        plane+child+strips -              36784      38242    1.02     44.4  1.5e-15
   135x15x18  3^3.5        plane+child+strips -              37139      31189    0.83     37.2  1.7e-15
 135x135x135  3^3.5        plane+child+strips -            1546175    1533687    0.98     84.5  2.3e-15
 135x135x150  3^3.5        plane+child+strips -            1501512    1216774    0.79     97.3  2.3e-15
 135x150x135  3^3.5        plane+child+strips -            1777737    1715712    0.86     82.2  2.3e-15
 135x150x150  3^3.5        plane+child+strips -            1679562    1361119    0.79     97.4  2.3e-15
    150x6x54  2.3.5^2      plane+child+strips -              40339      44220    1.08     46.9  1.6e-15
    150x9x35  2.3.5^2      plane+child+strips -              36119      41050    1.12     50.8  1.3e-15
   150x10x35  2.3.5^2      plane+child+strips -              41191      42867    1.03     50.0  1.3e-15
   150x35x10  2.3.5^2      plane+child+strips -              43839      51292    1.10     46.9  1.1e-15
 150x135x135  2.3.5^2      plane+child+strips -            1442862    1694325    1.17    101.3  2.2e-15
 150x135x150  2.3.5^2      plane+child+strips -            1474225    1356181    0.87    110.9  2.3e-15
 150x150x135  2.3.5^2      plane+child+strips -            1793262    1929250    1.05     91.2  2.3e-15
 150x150x150  2.3.5^2      plane+child+strips -            1606638    1511731    0.94    113.9  2.2e-15
    210x9x75  2.3.5.7      plane+child+strips -              90086     104689    1.16     67.3  1.9e-15
   210x10x70  2.3.5.7      plane+child+strips -              83215      81183    0.94     75.8  1.5e-15
   210x10x75  2.3.5.7      plane+child+strips -              98200     109306    1.07     69.2  1.8e-15
   210x75x10  2.3.5.7      plane+child+strips -             101604     138474    1.32     66.9  1.5e-15
   225x6x135  3^2.5^2      plane+child+strips -             102162     155986    1.42     77.9  1.8e-15
   225x15x54  3^2.5^2      plane+child+strips -             119090     103776    0.83     66.9  1.9e-15
   225x18x42  3^2.5^2      plane+child+strips -             130961     102796    0.76     56.4  1.7e-15
   225x21x35  3^2.5^2      plane+child+strips -             126000     146191    1.16     56.9  1.6e-15
   300x9x420  2^2.3.5^2    plane+child+strips -             465163     621531    1.33    122.6  1.9e-15
  300x21x630  2^2.3.5^2    plane+child+strips -            1888300    2790162    1.46    115.2  2.1e-15
   300x420x9  2^2.3.5^2    plane+child+strips -             842012    1173969    1.39     67.7  2.2e-15
  300x630x21  2^2.3.5^2    plane+child+strips -            2972800    3904550    1.27     73.2  2.0e-15
   315x9x225  3^2.5.7      plane+child+strips -             322625     468337    1.45     95.3  2.0e-15
   315x24x70  3^2.5.7      plane+child+strips -             285138     293768    1.02     88.2  1.7e-15
   315x24x75  3^2.5.7      plane+child+strips -             356875     393231    1.01     75.9  1.8e-15
   315x75x24  3^2.5.7      plane+child+strips -             328412     361394    1.09     82.5  1.6e-15
   420x9x300  2^2.3.5.7    plane+child+strips -             475513     656762    1.35    119.9  2.3e-15
  420x18x150  2^2.3.5.7    plane+child+strips -             551013     576800    1.03    103.5  2.0e-15
   420x35x75  2^2.3.5.7    plane+child+strips -             706637     729231    0.94     78.3  1.9e-15
   420x300x9  2^2.3.5.7    plane+child+strips -             849650    1082519    1.27     67.1  2.1e-15
  525x10x420  3.5^2.7      plane+child+strips -            1040825    1198875    1.15    111.6  1.8e-15
  525x15x315  3.5^2.7      plane+child+strips -            1310712    1594250    1.08    100.5  2.1e-15
  525x21x210  3.5^2.7      plane+child+strips -            1186262    1613956    1.16    103.2  2.2e-15
  525x42x105  3.5^2.7      plane+child+strips -            1447662    1527625    1.04     84.5  2.1e-15
  630x15x420  2.3^2.5.7    plane+child+strips -            1979837    2110675    0.98    109.9  2.1e-15
  630x42x150  2.3^2.5.7    plane+child+strips -            2095388    2147675    1.02    103.8  2.1e-15
  630x45x135  2.3^2.5.7    plane+child+strips -            2245212    2652900    1.09     93.2  2.1e-15
  630x300x21  2.3^2.5.7    plane+child+strips -            3237863    3638812    1.12     67.2  2.3e-15
```


## by route (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 plane+child+strips             144      6     62   0.84   1.02   1.29    1.03
 child                           16      2      3   0.79   1.44   2.27    1.40
 ALL                            160      8     65   0.84   1.03   1.36    1.06
```


## by column class (N1) (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 even column                     80      2     27   0.87   1.07   1.39    1.10
 odd column                      80      6     38   0.83   1.01   1.29    1.02
 ALL                            160      8     65   0.84   1.03   1.36    1.06
```


## by size (points) (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 > 65536 points                  96      6     48   0.83   1.00   1.27    1.01
 4097..65536                     48      0     14   0.86   1.08   1.31    1.07
 1025..4096                       8      0      1   0.96   1.41   2.27    1.43
 257..1024                        8      2      2   0.46   1.44   2.38    1.36
 ALL                            160      8     65   0.84   1.03   1.36    1.06
```


worst 10: 9x9x9 (child 0.46), 15x420x630 (plane+child+strips 0.68), 15x630x420 (plane+child+strips 0.72), 54x54x54 (plane+child+strips 0.74), 225x18x42 (plane+child+strips 0.76), 10x10x10 (child 0.79), 135x150x150 (plane+child+strips 0.79), 135x135x150 (plane+child+strips 0.79), 21x525x210 (plane+child+strips 0.80), 42x35x42 (plane+child+strips 0.81)
best 5: 9x9x10 (child 2.38), 6x9x24 (child 2.27), 9x10x10 (child 2.26), 10x9x10 (child 2.17), 9x6x24 (child 2.04)
