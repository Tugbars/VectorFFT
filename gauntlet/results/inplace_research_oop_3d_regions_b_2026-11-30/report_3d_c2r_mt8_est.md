# gauntlet report (3D)

run: `inplace_research_oop_3d_regions_b_2026-11-30`  contract: 3D c2r interleaved, natural, out of place, K=1_c2r_mt8_est  cells: 80 listed, 80 benched, comparator: MKL DFTI 3D (out of place)

control cell 64x64x64: 4 readings, 1.180..2.006

threaded plans that ran serial (engaged = 0 at both flips): 0


## every shape

```
       shape  N1 factors   route  served       ours ns     cmp ns       x   GFLOPS   rt err
   6x135x225  2.3          plane+child+strips -              55057     118728    1.78    144.6  1.9e-15
   6x225x135  2.3          plane+child+strips -              61900      94826    1.47    128.6  1.9e-15
   9x225x315  3^2          plane+child+strips -             228113     339312    1.46    134.8  2.1e-15
   9x300x420  3^2          plane+child+strips -             371013     463306    1.24    153.7  2.0e-15
   9x315x225  3^2          plane+child+strips -             247025     356244    1.38    124.5  2.1e-15
   9x420x300  3^2          plane+child+strips -             369963     462931    1.18    154.1  2.0e-15
   10x70x210  2.5          plane+child+strips -              41515      59568    1.27    152.0  1.5e-15
   10x75x210  2.5          plane+child+strips -              43468      64028    1.46    156.4  1.6e-15
   10x210x70  2.5          plane+child+strips -              45433      72103    1.50    138.8  1.6e-15
   10x210x75  2.5          plane+child+strips -              59912      83680    1.27    113.5  1.7e-15
  10x420x525  2.5          plane+child+strips -            1248775    1315825    1.02     93.0  2.2e-15
  10x525x420  2.5          plane+child+strips -            1179450    1036787    0.74     98.5  2.0e-15
  15x315x525  3.5          plane+child+strips -            1163138     990712    0.84    113.3  2.2e-15
  15x420x630  3.5          plane+child+strips -            2104275    1614581    0.74    103.4  2.3e-15
  15x525x315  3.5          plane+child+strips -            1074475     992650    0.90    122.6  2.0e-15
  15x630x420  3.5          plane+child+strips -            2199850    1635056    0.72     98.9  2.2e-15
   18x42x225  2.3^2        plane+child+strips -              52487      73885    1.17    140.8  1.7e-15
  18x150x420  2.3^2        plane+child+strips -             307300     302881    0.97    185.6  2.1e-15
   18x225x42  2.3^2        plane+child+strips -              53943      57028    1.01    137.0  2.1e-15
  18x420x150  2.3^2        plane+child+strips -             297687     380069    1.27    191.5  2.3e-15
  21x210x525  3.7          plane+child+strips -            1016450    1066562    1.01    120.4  2.3e-15
  21x525x210  3.7          plane+child+strips -             899775     846131    0.94    136.0  2.2e-15
   24x70x315  2^3.3        plane+child+strips -             124125     163444    1.31    202.7  1.8e-15
   24x75x315  2^3.3        plane+child+strips -             131625     254312    1.35    205.8  1.8e-15
   24x315x70  2^3.3        plane+child+strips -             131438     155912    1.16    191.4  1.8e-15
   24x315x75  2^3.3        plane+child+strips -             175737     215649    1.20    154.2  2.1e-15
   35x75x420  5.7          plane+child+strips -             274487     289181    0.96    201.6  1.7e-15
   35x420x75  5.7          plane+child+strips -             345137     476937    1.33    160.3  1.9e-15
  42x105x525  2.3.7        plane+child+strips -             942325     917612    0.95    129.9  1.9e-15
  42x150x630  2.3.7        plane+child+strips -            1989350    1448050    0.72    109.3  2.4e-15
  42x525x105  2.3.7        plane+child+strips -             912562    1004881    1.07    134.1  2.1e-15
  42x630x150  2.3.7        plane+child+strips -            1993688    1615131    0.80    109.1  2.2e-15
  45x135x630  3^2.5        plane+child+strips -            1854338    1289212    0.69    112.8  2.7e-15
  45x630x135  3^2.5        plane+child+strips -            1917887    1828056    0.93    109.1  2.2e-15
    54x45x45  2.3^3        plane+child+strips -              31683      58310    1.36    144.4  1.9e-15
    54x45x54  2.3^3        plane+child+strips -              39333      41532    1.04    141.8  2.1e-15
    54x54x45  2.3^3        plane+child+strips -              37620      71143    1.66    148.3  2.0e-15
    54x54x54  2.3^3        plane+child+strips -              42660      46298    0.85    159.3  2.1e-15
   75x24x315  3.5^2        plane+child+strips -             142500     188444    1.30    190.1  1.7e-15
  75x105x105  3.5^2        plane+child+strips -             237625     308562    1.24    171.0  2.2e-15
   75x315x24  3.5^2        plane+child+strips -             171412     197618    1.13    158.1  1.6e-15
 100x100x100  2^2.5^2      plane+child+strips -             242887     269169    1.08    205.2  1.9e-15
 100x100x105  2^2.5^2      plane+child+strips -             300913     371762    1.23    174.5  1.6e-15
 100x105x100  2^2.5^2      plane+child+strips -             239225     299993    1.20    219.5  1.8e-15
 100x105x105  2^2.5^2      plane+child+strips -             318313     417012    1.17    173.8  1.9e-15
 105x100x100  3.5.7        plane+child+strips -             256775     290825    1.12    204.5  1.8e-15
 105x100x105  3.5.7        plane+child+strips -             321987     412712    1.21    171.8  1.9e-15
 105x105x100  3.5.7        plane+child+strips -             253312     324244    1.27    218.4  2.0e-15
 135x135x135  3^3.5        plane+child+strips -             977463     884525    0.87    133.6  2.3e-15
 135x135x150  3^3.5        plane+child+strips -            1069000     762819    0.70    136.7  2.3e-15
 135x150x135  3^3.5        plane+child+strips -            1139563    1015043    0.85    128.2  2.3e-15
 135x150x150  3^3.5        plane+child+strips -            1288900     871894    0.67    126.9  2.3e-15
 150x135x135  2.3.5^2      plane+child+strips -            1080912    1009100    0.88    135.2  2.2e-15
 150x135x150  2.3.5^2      plane+child+strips -            1282150     880938    0.65    127.5  2.3e-15
 150x150x135  2.3.5^2      plane+child+strips -            1358700    1172869    0.83    120.4  2.3e-15
 150x150x150  2.3.5^2      plane+child+strips -            1536837    1012893    0.65    119.1  2.2e-15
    210x9x75  2.3.5.7      plane+child+strips -              47054      80191    1.62    128.9  1.9e-15
   210x10x70  2.3.5.7      plane+child+strips -              45944      57222    1.19    137.3  1.5e-15
   210x10x75  2.3.5.7      plane+child+strips -              50064      96036    1.56    135.8  1.8e-15
   210x75x10  2.3.5.7      plane+child+strips -              51744      97332    1.69    131.4  1.5e-15
   300x9x420  2^2.3.5^2    plane+child+strips -             243112     410693    1.68    234.5  1.9e-15
  300x21x630  2^2.3.5^2    plane+child+strips -            1911775    1758031    0.91    113.8  2.1e-15
   300x420x9  2^2.3.5^2    plane+child+strips -             407937     752338    1.81    139.8  2.2e-15
  300x630x21  2^2.3.5^2    plane+child+strips -            2216800    2368319    1.06     98.1  2.0e-15
   315x9x225  3^2.5.7      plane+child+strips -             166963     306031    1.74    184.2  2.0e-15
   315x24x70  3^2.5.7      plane+child+strips -             141362     191700    1.20    177.9  1.7e-15
   315x24x75  3^2.5.7      plane+child+strips -             170200     227606    1.31    159.2  1.8e-15
   315x75x24  3^2.5.7      plane+child+strips -             153850     207568    1.34    176.1  1.6e-15
   420x9x300  2^2.3.5.7    plane+child+strips -             243937     436875    1.77    233.8  2.3e-15
  420x18x150  2^2.3.5.7    plane+child+strips -             274563     373800    1.25    207.7  2.0e-15
   420x35x75  2^2.3.5.7    plane+child+strips -             355612     447619    1.23    155.6  1.9e-15
   420x300x9  2^2.3.5.7    plane+child+strips -             414787     647294    1.45    137.5  2.1e-15
  525x10x420  3.5^2.7      plane+child+strips -             672362     815581    1.07    172.8  1.8e-15
  525x15x315  3.5^2.7      plane+child+strips -             917250     935587    1.00    143.6  2.1e-15
  525x21x210  3.5^2.7      plane+child+strips -             799762     946587    1.14    153.0  2.2e-15
  525x42x105  3.5^2.7      plane+child+strips -             838600     919225    1.08    145.9  2.1e-15
  630x15x420  2.3^2.5.7    plane+child+strips -            2125587    1464506    0.68    102.3  2.1e-15
  630x42x150  2.3^2.5.7    plane+child+strips -            2237700    1566693    0.69     97.2  2.1e-15
  630x45x135  2.3^2.5.7    plane+child+strips -            2021387    1693231    0.83    103.5  2.1e-15
  630x300x21  2.3^2.5.7    plane+child+strips -            2313125    2345312    0.95     94.0  2.3e-15
```


## by route (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 plane+child+strips              80     12     27   0.72   1.15   1.62    1.10
 ALL                             80     12     27   0.72   1.15   1.62    1.10
```


## by column class (N1) (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 even column                     48      7     15   0.72   1.18   1.68    1.13
 odd column                      32      5     12   0.72   1.10   1.34    1.05
 ALL                             80     12     27   0.72   1.15   1.62    1.10
```


## by size (points) (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 > 65536 points                  80     12     27   0.72   1.15   1.62    1.10
 ALL                             80     12     27   0.72   1.15   1.62    1.10
```


worst 10: 150x150x150 (plane+child+strips 0.65), 150x135x150 (plane+child+strips 0.65), 135x150x150 (plane+child+strips 0.67), 630x15x420 (plane+child+strips 0.68), 45x135x630 (plane+child+strips 0.69), 630x42x150 (plane+child+strips 0.69), 135x135x150 (plane+child+strips 0.70), 42x150x630 (plane+child+strips 0.72), 15x630x420 (plane+child+strips 0.72), 10x525x420 (plane+child+strips 0.74)
best 5: 300x420x9 (plane+child+strips 1.81), 6x135x225 (plane+child+strips 1.78), 420x9x300 (plane+child+strips 1.77), 315x9x225 (plane+child+strips 1.74), 210x75x10 (plane+child+strips 1.69)
