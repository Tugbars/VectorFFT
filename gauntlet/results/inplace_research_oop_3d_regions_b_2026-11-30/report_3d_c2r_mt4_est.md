# gauntlet report (3D)

run: `inplace_research_oop_3d_regions_b_2026-11-30`  contract: 3D c2r interleaved, natural, out of place, K=1_c2r_mt4_est  cells: 80 listed, 80 benched, comparator: MKL DFTI 3D (out of place)

control cell 64x64x64: 4 readings, 1.189..1.204

threaded plans that ran serial (engaged = 0 at both flips): 0


## every shape

```
       shape  N1 factors   route  served       ours ns     cmp ns       x   GFLOPS   rt err
   6x135x225  2.3          plane+child+strips -             100310     157631    1.42     79.4  1.9e-15
   6x225x135  2.3          plane+child+strips -             102667     159571    1.42     77.6  1.9e-15
   9x225x315  3^2          plane+child+strips -             358975     528725    1.41     85.7  2.1e-15
   9x300x420  3^2          plane+child+strips -             593562     694468    1.15     96.1  2.0e-15
   9x315x225  3^2          plane+child+strips -             382263     549443    1.43     80.4  2.1e-15
   9x420x300  3^2          plane+child+strips -             569938     708725    1.23    100.0  2.0e-15
   10x70x210  2.5          plane+child+strips -              58904      68103    1.15    107.1  1.5e-15
   10x75x210  2.5          plane+child+strips -              63672      73272    1.15    106.8  1.6e-15
   10x210x70  2.5          plane+child+strips -              63074      77574    1.14    100.0  1.6e-15
   10x210x75  2.5          plane+child+strips -              90364     115366    1.25     75.2  1.7e-15
  10x420x525  2.5          plane+child+strips -            1586725    2014475    1.26     73.2  2.2e-15
  10x525x420  2.5          plane+child+strips -            1502688    1484775    0.92     77.3  2.0e-15
  15x315x525  3.5          plane+child+strips -            1793775    2114544    1.17     73.4  2.2e-15
  15x420x630  3.5          plane+child+strips -            2840800    3031731    1.05     76.6  2.3e-15
  15x525x315  3.5          plane+child+strips -            1666387    1983875    1.17     79.1  2.0e-15
  15x630x420  3.5          plane+child+strips -            2960763    2886350    0.95     73.5  2.2e-15
   18x42x225  2.3^2        plane+child+strips -              82057     106008    1.20     90.0  1.7e-15
  18x150x420  2.3^2        plane+child+strips -             528087     509875    0.95    108.0  2.1e-15
   18x225x42  2.3^2        plane+child+strips -              87604      93658    1.06     84.3  2.1e-15
  18x420x150  2.3^2        plane+child+strips -             505362     640931    1.26    112.8  2.3e-15
  21x210x525  3.7          plane+child+strips -            1646412    2026012    1.20     74.3  2.3e-15
  21x525x210  3.7          plane+child+strips -            1432512    1704843    1.13     85.4  2.2e-15
   24x70x315  2^3.3        plane+child+strips -             239413     320656    1.33    105.1  1.8e-15
   24x75x315  2^3.3        plane+child+strips -             253063     344425    1.34    107.1  1.8e-15
   24x315x70  2^3.3        plane+child+strips -             233188     297756    1.20    107.9  1.8e-15
   24x315x75  2^3.3        plane+child+strips -             313312     407062    1.27     86.5  2.1e-15
   35x75x420  5.7          plane+child+strips -             488487     484200    0.97    113.3  1.7e-15
   35x420x75  5.7          plane+child+strips -             609950     853037    1.39     90.7  1.9e-15
  42x105x525  2.3.7        plane+child+strips -            1534700    1653200    1.07     79.7  1.9e-15
  42x150x630  2.3.7        plane+child+strips -            2832250    2705675    0.91     76.8  2.4e-15
  42x525x105  2.3.7        plane+child+strips -            1496262    1873068    1.24     81.8  2.1e-15
  42x630x150  2.3.7        plane+child+strips -            2817388    2860681    0.99     77.2  2.2e-15
  45x135x630  3^2.5        plane+child+strips -            2715650    2474850    0.89     77.0  2.7e-15
  45x630x135  3^2.5        plane+child+strips -            2880988    3434519    1.14     72.6  2.2e-15
    54x45x45  2.3^3        plane+child+strips -              53836      78021    1.40     85.0  1.9e-15
    54x45x54  2.3^3        plane+child+strips -              61977      72736    1.17     90.0  2.1e-15
    54x54x45  2.3^3        plane+child+strips -              66400      91577    1.31     84.0  2.0e-15
    54x54x54  2.3^3        plane+child+strips -              74032      83900    1.13     91.8  2.1e-15
   75x24x315  3.5^2        plane+child+strips -             270037     372981    1.35    100.3  1.7e-15
  75x105x105  3.5^2        plane+child+strips -             437050     570300    1.25     93.0  2.2e-15
   75x315x24  3.5^2        plane+child+strips -             299112     340456    1.08     90.6  1.6e-15
 100x100x100  2^2.5^2      plane+child+strips -             450425     471262    1.02    110.6  1.9e-15
 100x100x105  2^2.5^2      plane+child+strips -             569475     661081    1.14     92.2  1.6e-15
 100x105x100  2^2.5^2      plane+child+strips -             446375     517862    1.13    117.6  1.8e-15
 100x105x105  2^2.5^2      plane+child+strips -             601350     720994    1.17     92.0  1.9e-15
 105x100x100  3.5.7        plane+child+strips -             477813     510706    1.06    109.9  1.8e-15
 105x100x105  3.5.7        plane+child+strips -             592900     721606    1.08     93.3  1.9e-15
 105x105x100  3.5.7        plane+child+strips -             475988     572975    1.20    116.2  2.0e-15
 135x135x135  3^3.5        plane+child+strips -            1520925    1806937    1.10     85.9  2.3e-15
 135x135x150  3^3.5        plane+child+strips -            1630037    1526893    0.81     89.7  2.3e-15
 135x150x135  3^3.5        plane+child+strips -            1875800    1999031    1.01     77.9  2.3e-15
 135x150x150  3^3.5        plane+child+strips -            1997325    1752599    0.86     81.9  2.3e-15
 150x135x135  2.3.5^2      plane+child+strips -            1907700    2005662    1.04     76.6  2.2e-15
 150x135x150  2.3.5^2      plane+child+strips -            2094437    1741112    0.81     78.1  2.3e-15
 150x150x135  2.3.5^2      plane+child+strips -            2135825    2305618    0.98     76.6  2.3e-15
 150x150x150  2.3.5^2      plane+child+strips -            2310575    1972112    0.85     79.2  2.2e-15
    210x9x75  2.3.5.7      plane+child+strips -              78039     112489    1.37     77.7  1.9e-15
   210x10x70  2.3.5.7      plane+child+strips -              69715      82411    1.06     90.5  1.5e-15
   210x10x75  2.3.5.7      plane+child+strips -              87220     116372    1.31     77.9  1.8e-15
   210x75x10  2.3.5.7      plane+child+strips -              84212     152510    1.76     80.7  1.5e-15
   300x9x420  2^2.3.5^2    plane+child+strips -             452200     644262    1.42    126.1  1.9e-15
  300x21x630  2^2.3.5^2    plane+child+strips -            2820850    3353794    1.13     77.1  2.1e-15
   300x420x9  2^2.3.5^2    plane+child+strips -             778675    1291406    1.57     73.2  2.2e-15
  300x630x21  2^2.3.5^2    plane+child+strips -            3542287    4490512    1.21     61.4  2.0e-15
   315x9x225  3^2.5.7      plane+child+strips -             312487     494106    1.55     98.4  2.0e-15
   315x24x70  3^2.5.7      plane+child+strips -             242162     309393    1.26    103.9  1.7e-15
   315x24x75  3^2.5.7      plane+child+strips -             325437     416500    1.25     83.2  1.8e-15
   315x75x24  3^2.5.7      plane+child+strips -             277563     362394    1.29     97.6  1.6e-15
   420x9x300  2^2.3.5.7    plane+child+strips -             456950     700031    1.52    124.8  2.3e-15
  420x18x150  2^2.3.5.7    plane+child+strips -             512613     617781    1.20    111.2  2.0e-15
   420x35x75  2^2.3.5.7    plane+child+strips -             694300     802425    1.10     79.7  1.9e-15
   420x300x9  2^2.3.5.7    plane+child+strips -             790562    1193306    1.46     72.1  2.1e-15
  525x10x420  3.5^2.7      plane+child+strips -            1233225    1352112    0.93     94.2  1.8e-15
  525x15x315  3.5^2.7      plane+child+strips -            1678787    1847568    1.09     78.5  2.1e-15
  525x21x210  3.5^2.7      plane+child+strips -            1459863    1805437    1.22     83.8  2.2e-15
  525x42x105  3.5^2.7      plane+child+strips -            1558412    1738643    0.99     78.5  2.1e-15
  630x15x420  2.3^2.5.7    plane+child+strips -            3096200    2687593    0.82     70.2  2.1e-15
  630x42x150  2.3^2.5.7    plane+child+strips -            3155325    2847749    0.86     68.9  2.1e-15
  630x45x135  2.3^2.5.7    plane+child+strips -            3071488    3297575    1.04     68.1  2.1e-15
  630x300x21  2.3^2.5.7    plane+child+strips -            3658363    4216050    1.13     59.5  2.3e-15
```


## by route (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 plane+child+strips              80      0     16   0.92   1.15   1.42    1.15
 ALL                             80      0     16   0.92   1.15   1.42    1.15
```


## by column class (N1) (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 even column                     48      0      9   0.91   1.16   1.42    1.16
 odd column                      32      0      7   0.93   1.15   1.39    1.13
 ALL                             80      0     16   0.92   1.15   1.42    1.15
```


## by size (points) (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 > 65536 points                  80      0     16   0.92   1.15   1.42    1.15
 ALL                             80      0     16   0.92   1.15   1.42    1.15
```


worst 10: 150x135x150 (plane+child+strips 0.81), 135x135x150 (plane+child+strips 0.81), 630x15x420 (plane+child+strips 0.82), 150x150x150 (plane+child+strips 0.85), 135x150x150 (plane+child+strips 0.86), 630x42x150 (plane+child+strips 0.86), 45x135x630 (plane+child+strips 0.89), 42x150x630 (plane+child+strips 0.91), 10x525x420 (plane+child+strips 0.92), 525x10x420 (plane+child+strips 0.93)
best 5: 210x75x10 (plane+child+strips 1.76), 300x420x9 (plane+child+strips 1.57), 315x9x225 (plane+child+strips 1.55), 420x9x300 (plane+child+strips 1.52), 420x300x9 (plane+child+strips 1.46)
