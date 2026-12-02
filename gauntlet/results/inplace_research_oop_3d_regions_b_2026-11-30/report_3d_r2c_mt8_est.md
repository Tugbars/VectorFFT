# gauntlet report (3D)

run: `inplace_research_oop_3d_regions_b_2026-11-30`  contract: 3D r2c interleaved, natural, out of place, K=1_r2c_mt8_est  cells: 80 listed, 80 benched, comparator: MKL DFTI 3D (out of place)

control cell 64x64x64: 4 readings, 0.897..1.722

threaded plans that ran serial (engaged = 0 at both flips): 0


## every shape

```
       shape  N1 factors   route  served       ours ns     cmp ns       x   GFLOPS   rt err
   6x135x225  2.3          plane+child+strips -              69362     105752    1.44    114.8  7.1e-16
   6x225x135  2.3          plane+child+strips -              70767     102861    1.19    112.5  8.2e-16
   9x225x315  3^2          plane+child+strips -             274050     307906    1.06    112.2  8.2e-16
   9x300x420  3^2          plane+child+strips -             425425     524168    1.22    134.0  6.4e-16
   9x315x225  3^2          plane+child+strips -             298463     338543    1.10    103.0  6.6e-16
   9x420x300  3^2          plane+child+strips -             413450     502362    1.16    137.9  6.8e-16
   10x70x210  2.5          plane+child+strips -              50789      54898    1.05    124.2  5.3e-16
   10x75x210  2.5          plane+child+strips -              57656      60764    1.03    117.9  6.6e-16
   10x210x70  2.5          plane+child+strips -              55619      53709    0.89    113.4  7.1e-16
   10x210x75  2.5          plane+child+strips -              69608      66132    0.80     97.7  6.7e-16
  10x420x525  2.5          plane+child+strips -            1022850    1423806    1.26    113.6  6.7e-16
  10x525x420  2.5          plane+child+strips -             941438    1084037    1.13    123.4  7.8e-16
  15x315x525  3.5          plane+child+strips -             854050    1097969    1.25    154.2  7.7e-16
  15x420x630  3.5          plane+child+strips -            1709613    1519262    0.86    127.2  8.0e-16
  15x525x315  3.5          plane+child+strips -             855113     925650    0.99    154.1  8.8e-16
  15x630x420  3.5          plane+child+strips -            1767263    1551050    0.87    123.1  7.3e-16
   18x42x225  2.3^2        plane+payonce+stages -              49587      79411    1.24    149.0  6.7e-16
  18x150x420  2.3^2        plane+payonce+stages -             274512     317606    1.13    207.7  6.6e-16
   18x225x42  2.3^2        plane+payonce+stages -              68004      56789    0.74    108.7  7.6e-16
  18x420x150  2.3^2        plane+payonce+stages -             296725     361393    1.16    192.2  7.3e-16
  21x210x525  3.7          plane+child+strips -             821925    1189475    1.26    148.9  7.1e-16
  21x525x210  3.7          plane+child+strips -             713912     814062    1.06    171.4  7.1e-16
   24x70x315  2^3.3        plane+payonce+stages -             137050     203618    1.03    183.5  7.1e-16
   24x75x315  2^3.3        plane+payonce+stages -             136650     282431    1.86    198.3  6.6e-16
   24x315x70  2^3.3        plane+payonce+stages -             139988     134800    0.95    179.7  6.0e-16
   24x315x75  2^3.3        plane+payonce+stages -             175150     215812    0.98    154.7  6.5e-16
   35x75x420  5.7          plane+payonce+stages -             236863     304881    1.21    233.6  6.6e-16
   35x420x75  5.7          plane+payonce+stages -             306000     356075    1.15    180.8  8.1e-16
  42x105x525  2.3.7        plane+child+strips -             689075     924644    1.32    177.6  7.4e-16
  42x150x630  2.3.7        plane+child+strips -            1299650    1248050    0.94    167.4  7.8e-16
  42x525x105  2.3.7        plane+child+strips -             687075     818275    1.17    178.1  7.1e-16
  42x630x150  2.3.7        plane+child+strips -            1346963    1464987    1.06    161.5  7.2e-16
  45x135x630  3^2.5        plane+child+strips -            1161400    1138987    0.98    180.2  8.9e-16
  45x630x135  3^2.5        plane+child+strips -            1218113    1423613    1.11    171.8  8.4e-16
    54x45x45  2.3^3        plane+payonce+stages -              34967      41439    0.90    130.9  7.4e-16
    54x45x54  2.3^3        plane+payonce+stages -              38227      36898    0.96    145.9  8.3e-16
    54x54x45  2.3^3        plane+payonce+stages -              37237      51921    1.04    149.8  7.1e-16
    54x54x54  2.3^3        plane+payonce+stages -              42964      56078    1.08    158.2  6.0e-16
   75x24x315  3.5^2        plane+payonce+stages -             138662     217569    1.12    195.4  6.5e-16
  75x105x105  3.5^2        plane+payonce+stages -             228013     228243    0.99    178.2  7.3e-16
   75x315x24  3.5^2        plane+payonce+stages -             163550     225650    1.18    165.7  6.5e-16
 100x100x100  2^2.5^2      plane+payonce+stages -             222687     238243    1.06    223.8  5.3e-16
 100x100x105  2^2.5^2      plane+payonce+stages -             281750     281512    0.99    186.4  5.4e-16
 100x105x100  2^2.5^2      plane+payonce+stages -             228525     258481    1.13    229.8  6.6e-16
 100x105x105  2^2.5^2      plane+payonce+stages -             308825     307162    0.87    179.1  6.9e-16
 105x100x100  3.5.7        plane+payonce+stages -             232687     262868    1.07    225.6  6.0e-16
 105x100x105  3.5.7        plane+payonce+stages -             298700     302531    1.00    185.2  7.2e-16
 105x105x100  3.5.7        plane+payonce+stages -             253462     287100    1.12    218.3  7.5e-16
 135x135x135  3^3.5        plane+child+strips -             706413     794106    0.95    184.9  8.2e-16
 135x135x150  3^3.5        plane+child+strips -             692475     713268    0.98    211.0  8.6e-16
 135x150x135  3^3.5        plane+child+strips -             781550     859912    1.06    187.0  7.7e-16
 135x150x150  3^3.5        plane+child+strips -             770662     879581    1.13    212.2  8.7e-16
 150x135x135  2.3.5^2      plane+child+strips -             896825     838087    0.89    162.9  7.6e-16
 150x135x150  2.3.5^2      plane+child+strips -             783012     870843    1.00    208.8  8.5e-16
 150x150x135  2.3.5^2      plane+child+strips -             966725     951481    0.91    169.2  8.8e-16
 150x150x150  2.3.5^2      plane+child+strips -             874100     957662    1.03    209.3  8.9e-16
    210x9x75  2.3.5.7      plane+payonce+stages -              42157      47671    1.12    143.9  7.3e-16
   210x10x70  2.3.5.7      plane+payonce+stages -              34404      42431    1.22    183.4  6.7e-16
   210x10x75  2.3.5.7      plane+payonce+stages -              47152      47664    0.97    144.2  8.0e-16
   210x75x10  2.3.5.7      plane+payonce+stages -              37436      51216    1.30    181.6  8.9e-16
   300x9x420  2^2.3.5^2    plane+payonce+stages -             226262     320000    1.40    252.0  8.7e-16
  300x21x630  2^2.3.5^2    plane+child+strips -            1196750    1565781    1.27    181.7  8.0e-16
   300x420x9  2^2.3.5^2    plane+payonce+stages -             370175     424918    1.15    154.0  9.0e-16
  300x630x21  2^2.3.5^2    plane+child+strips -            1421488    1657444    1.12    153.0  8.0e-16
   315x9x225  3^2.5.7      plane+payonce+stages -             149225     217256    1.33    206.1  7.6e-16
   315x24x70  3^2.5.7      plane+payonce+stages -             114600     159137    1.37    219.5  5.3e-16
   315x24x75  3^2.5.7      plane+payonce+stages -             156237     184412    1.14    173.4  6.1e-16
   315x75x24  3^2.5.7      plane+payonce+stages -             143387     188762    1.30    188.9  6.6e-16
   420x9x300  2^2.3.5.7    plane+payonce+stages -             222138     326081    1.43    256.7  6.6e-16
  420x18x150  2^2.3.5.7    plane+payonce+stages -             229987     303893    1.30    247.9  6.8e-16
   420x35x75  2^2.3.5.7    plane+payonce+stages -             277150     428312    1.27    199.6  8.2e-16
   420x300x9  2^2.3.5.7    plane+payonce+stages -             371188     408356    1.03    153.6  7.7e-16
  525x10x420  3.5^2.7      plane+child+strips -             641825     622319    0.96    181.0  7.0e-16
  525x15x315  3.5^2.7      plane+child+strips -             709425     868843    1.14    185.7  7.9e-16
  525x21x210  3.5^2.7      plane+child+strips -             701200     845318    1.20    174.5  6.6e-16
  525x42x105  3.5^2.7      plane+child+strips -             715050     757937    0.96    171.1  7.1e-16
  630x15x420  2.3^2.5.7    plane+child+strips -            1252388    1337543    1.03    173.7  7.5e-16
  630x42x150  2.3^2.5.7    plane+child+strips -            1281425    1493093    1.09    169.7  8.9e-16
  630x45x135  2.3^2.5.7    plane+child+strips -            1248225    1465543    1.07    167.6  9.2e-16
  630x300x21  2.3^2.5.7    plane+child+strips -            1536975    1697206    1.10    141.5  8.5e-16
```


## by route (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 plane+child+strips              42      0     14   0.89   1.06   1.26    1.07
 plane+payonce+stages            38      1      9   0.95   1.13   1.37    1.12
 ALL                             80      1     23   0.91   1.09   1.30    1.09
```


## by column class (N1) (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 even column                     48      1     14   0.89   1.07   1.32    1.09
 odd column                      32      0      9   0.96   1.12   1.26    1.10
 ALL                             80      1     23   0.91   1.09   1.30    1.09
```


## by size (points) (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 > 65536 points                  80      1     23   0.91   1.09   1.30    1.09
 ALL                             80      1     23   0.91   1.09   1.30    1.09
```


worst 10: 18x225x42 (plane+payonce+stages 0.74), 10x210x75 (plane+child+strips 0.80), 15x420x630 (plane+child+strips 0.86), 15x630x420 (plane+child+strips 0.87), 100x105x105 (plane+payonce+stages 0.87), 10x210x70 (plane+child+strips 0.89), 150x135x135 (plane+child+strips 0.89), 54x45x45 (plane+payonce+stages 0.90), 150x150x135 (plane+child+strips 0.91), 42x150x630 (plane+child+strips 0.94)
best 5: 24x75x315 (plane+payonce+stages 1.86), 6x135x225 (plane+child+strips 1.44), 420x9x300 (plane+payonce+stages 1.43), 300x9x420 (plane+payonce+stages 1.40), 315x24x70 (plane+payonce+stages 1.37)
