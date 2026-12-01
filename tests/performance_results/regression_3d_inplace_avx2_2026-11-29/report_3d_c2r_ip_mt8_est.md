# gauntlet report (3D)

run: `regression_3d_inplace_avx2_2026-11-29`  contract: 3D c2r interleaved, natural, in place, K=1_c2r_ip_mt8_est  cells: 85 listed, 85 benched, comparator: MKL DFTI 3D (in place)

control cell 64x64x64: 4 readings, 0.913..1.519

threaded plans that ran serial (engaged = 0 at both flips): 11: 10x8x8, 17x5x7, 18x6x6, 2x16x16, 32x4x4, 4x32x32, 5x9x15, 65x3x3, 6x10x14, 8x8x8, 9x8x8


## every shape

```
        shape  N1 factors   route  served       ours ns     cmp ns       x   GFLOPS   rt err
      2x16x16  2            child  -                306       5789   18.24     37.7  4.5e-16
      4x32x32  2^2          child  -               2964       6836    2.27     41.5  5.6e-16
       5x9x15  5            child  -               1014       4333    3.97     15.6  8.4e-16
      6x10x14  2.3          child  -               1114       3959    3.47     18.3  6.7e-16
        8x8x8  2^3          child  -                425        555    1.30     27.1  4.5e-16
      8x64x64  2^3          plane+child+strips -              13955      13614    0.82     88.1  8.9e-16
        9x8x8  3^2          child  -                520       2433    4.60     25.4  6.2e-16
      9x17x31  3^2          plane+child+strips -               5444       7613    1.38     26.6  1.5e-15
       10x8x8  2.5          child  -                545       2462    4.37     27.4  5.3e-16
     10x18x30  2.5          plane+child+strips -               4773       3576    0.71     35.1  1.1e-15
     16x16x16  2^4          plane+child+strips -               2925       2536    0.85     42.0  6.7e-16
   16x128x128  2^4          plane+child -              57553      62213    0.82    205.0  1.2e-15
       17x5x7  17           child  -               1078       4631    4.25     12.7  8.9e-16
     17x16x16  17           plane+child+strips -               3152       3571    1.11     41.7  1.0e-15
     17x35x63  17           plane+child+strips -              15422      25519    1.62     92.3  1.6e-15
       18x6x6  2.3^2        child  -                891       4443    4.69     17.0  7.0e-16
     18x16x16  2.3^2        plane+child+strips -               3594       3080    0.85     39.0  8.9e-16
     18x34x62  2.3^2        plane+child+strips -              21299      28726    1.33     67.7  1.6e-15
       32x4x4  2^5          child  -                610       5714    9.33     18.9  4.4e-16
     32x32x32  2^5          plane+child -              10424      10066    0.96    117.9  7.8e-16
   32x256x256  2^5          plane+child -             502112     445618    0.88    219.3  1.2e-15
     34x10x14  2.17         plane+child+strips -               4430       4952    1.11     32.8  1.1e-15
     34x32x32  2.17         plane+child+strips -              14861      18756    1.26     88.4  1.3e-15
    34x70x126  2.17         plane+child+strips -             107438     110788    1.01    127.0  1.7e-15
      35x9x15  5.7          plane+child+strips -               5474       4799    0.83     26.3  1.1e-15
     35x32x32  5.7          plane+child+strips -              14081      13243    0.93     96.3  9.8e-16
    35x65x125  5.7          plane+child+strips -             124114     132232    0.84    103.8  1.8e-15
     53x32x32  53           plane+child -              23764      51566    2.10     89.8  1.6e-15
    53x67x127  53           plane+child -             320900     954944    2.93     66.0  2.7e-15
       64x8x8  2^6          plane+child -               5266       6199    1.16     23.3  6.7e-16
     64x64x64  2^6          plane+child -              57913      70636    0.93    203.7  1.1e-15
       65x3x3  5.13         child  -               1773       6879    3.83      7.6  1.0e-15
     65x17x31  5.13         plane+child+strips -              24750      37840    1.40     52.1  1.9e-15
     65x64x64  5.13         plane+child+strips -              80160      62036    0.77    149.6  1.5e-15
   65x135x255  5.13         plane+child+strips -             750762    1408106    1.77    157.2  2.7e-15
   65x259x507  5.13         plane+child+strips -            5512550    7979631    1.43     89.1  2.8e-15
     67x64x64  67           plane+child -              82621     307432    3.03    150.0  1.6e-15
   67x131x251  67           plane+child -            1660888    4661225    2.78     69.9  3.4e-15
   67x257x509  67           plane+child -           10920713   21168537    1.88     46.3  3.2e-15
     70x18x30  2.5.7        plane+child+strips -              23010      21369    0.89     62.4  1.3e-15
     70x64x64  2.5.7        plane+child+strips -              95038      82827    0.66    136.7  1.2e-15
   70x130x250  2.5.7        plane+child+strips -             770225     511206    0.66    155.9  2.0e-15
   70x270x510  2.5.7        plane+child+strips -            6481113    6143843    0.89     86.3  2.5e-15
    106x64x64  2.53         plane+child+strips -             168378     257861    1.51    120.7  2.0e-15
  106x134x254  2.53         plane+child+strips -            2390575    5163287    2.08     82.2  3.2e-15
  106x262x511  2.53         plane+child+strips -           18215900   55914700    3.00     46.3  3.3e-15
    128x16x16  2^7          plane+child+strips -              20346      18802    0.91     60.4  1.0e-15
  128x128x128  2^7          plane+child+strips -             552800     406594    0.71    199.2  1.6e-15
  128x256x256  2^7          plane+child+strips -            4099637    3289069    0.80    117.7  1.4e-15
      130x6x6  2.5.13       plane+child+strips -               9377       8779    0.87     15.2  1.4e-15
    130x34x62  2.5.13       plane+child+strips -             140836     154739    1.09     87.9  2.2e-15
  130x128x128  2.5.13       plane+child+strips -             539525     439956    0.81    207.5  2.1e-15
    131x53x61  131          plane+child -             302822     857455    2.45     65.4  4.2e-15
  131x128x128  131          plane+child -             635875    1384881    2.16    177.5  2.3e-15
  134x128x128  2.67         plane+child+strips -             692162    1518975    2.12    167.0  1.8e-15
      135x5x7  3^3.5        plane+child+strips -               8178       8770    0.97     17.6  1.2e-15
    135x35x63  3^3.5        plane+child+strips -             106746     109453    1.01    126.8  1.7e-15
  135x128x128  3^3.5        plane+child+strips -             496137     447919    0.90    234.9  1.7e-15
    256x32x32  2^8          plane+child+strips -              89373      80276    0.87    132.0  1.0e-15
   257x67x127  257          plane+child -            1386825    4653138    3.28     83.0  2.9e-15
  257x131x251  257          plane+child -            8243750   17098918    2.06     59.0  3.7e-15
     259x9x15  7.37         plane+child+strips -              30245      48132    1.58     43.6  1.5e-15
   259x65x125  7.37         plane+child+strips -             847263    1447244    1.67    130.4  2.2e-15
  259x135x255  7.37         plane+child+strips -            4911325    8951162    1.76    104.8  2.6e-15
  262x106x122  2.131        plane+child+strips -            2058275    8115325    3.86     89.3  2.9e-15
  262x134x254  2.131        plane+child+strips -            7034500   20405438    2.86     73.2  3.3e-15
    270x10x14  2.3^3.5      plane+child+strips -              31753      28106    0.86     45.3  1.3e-15
   270x70x126  2.3^3.5      plane+child+strips -             716800     630368    0.88    175.9  2.0e-15
  270x130x250  2.3^3.5      plane+child+strips -            4158750    3632306    0.84    121.7  2.5e-15
    512x64x64  2^9          plane+child+strips -             472850     594625    1.24    232.8  1.3e-15
  512x128x128  2^9          plane+child+strips -            3601075    3654456    1.00    133.9  1.4e-15
  514x128x128  2.257        plane+child+strips -            4403113    7849131    1.73    110.0  2.0e-15
    516x18x30  2^2.3.43     plane+child+strips -             153093     218339    1.34     82.3  2.1e-15
  516x128x128  2^2.3.43     plane+child+strips -            4080638    5593812    1.34    119.2  1.9e-15
  521x128x128  521          plane+child -            5439888    8097325    1.45     90.3  2.7e-15
    525x17x31  3.5^2.7      plane+child+strips -             188057     260985    1.38     66.5  2.1e-15
  525x128x128  3.5^2.7      plane+child+strips -            3775737    3597294    0.94    131.2  2.0e-15
 1027x106x122  13.79        plane+child+strips -            9983900   30774112    2.96     78.7  3.4e-15
   1029x35x63  3.7^3        plane+child+strips -             708537     975306    1.37    169.0  2.0e-15
  1029x65x125  3.7^3        plane+child+strips -            4132437    4414031    1.01    116.3  2.3e-15
   1031x53x61  1031         plane+child -            3311488    7446856    2.16     54.5  5.2e-15
  1031x67x127  1031         plane+child -            9953400   20794287    2.02     50.8  4.6e-15
   1200x34x62  2^4.3.5^2    plane+child+strips -            1136888    1418350    1.17    118.3  2.3e-15
  1200x70x126  2^4.3.5^2    plane+child+strips -            5336263    5159912    0.92    115.7  2.1e-15
   2048x64x64  2^11         plane+child+strips -            3718838    4387125    1.08    129.7  1.4e-15
```


## by route (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 plane+child+strips              57      6     25   0.80   1.01   2.08    1.16
 plane+child                     17      0      4   0.88   2.06   3.03    1.77
 child                           11      0      0   2.27   4.25   9.33    4.35
 ALL                             85      6     29   0.82   1.33   3.83    1.50
```


## by column class (N1) (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 even column                     30      3     12   0.81   1.14   3.86    1.36
 odd column                      21      1      7   0.84   1.38   2.96    1.39
 pow2 column                     18      2     10   0.80   0.95   9.33    1.32
 prime column                    16      0      0   1.45   2.16   3.97    2.31
 ALL                             85      6     29   0.82   1.33   3.83    1.50
```


## by size (points) (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 > 65536 points                  52      5     17   0.81   1.34   2.93    1.38
 4097..65536                     20      1     11   0.83   0.97   1.62    1.08
 257..1024                       10      0      0   3.47   4.31  18.24    4.64
 1025..4096                       3      0      1   0.85   1.16   2.27    1.31
 ALL                             85      6     29   0.82   1.33   3.83    1.50
```


worst 10: 70x64x64 (plane+child+strips 0.66), 70x130x250 (plane+child+strips 0.66), 128x128x128 (plane+child+strips 0.71), 10x18x30 (plane+child+strips 0.71), 65x64x64 (plane+child+strips 0.77), 128x256x256 (plane+child+strips 0.80), 130x128x128 (plane+child+strips 0.81), 8x64x64 (plane+child+strips 0.82), 16x128x128 (plane+child 0.82), 35x9x15 (plane+child+strips 0.83)
best 5: 2x16x16 (child 18.24), 32x4x4 (child 9.33), 18x6x6 (child 4.69), 9x8x8 (child 4.60), 10x8x8 (child 4.37)
