# Formal v1 Experiment Report

## 1. RR reference knee

`lambda_ref_rr = 180 tasks/s` was obtained from the static Round Robin rate scan at the point where queue wait and P95 latency rise markedly. It is a **Round Robin reference knee**, not the physical saturation capacity of the heterogeneous cluster. RR assigns work approximately uniformly, so T4 nodes can approach congestion while A100 nodes retain capacity.

## 2. Scenarios

| scenario | network | compute | window |
| --- | --- | --- | --- |
| static | False | False | None |
| network | True | False | {'start': 42.82251475256551, 'end': 72.82251475256551} |
| compute | False | True | {'start': 46.79461326616024, 'end': 76.79461326616024} |
| combined | True | True | {'start': 42.82251475256551, 'end': 76.79461326616024} |

The system model remains one-stage global node selection with only center network delay, node slowdown factor, natural queues, and the unchanged holding-cost plus deadline-miss reward.

## 3. DDQN training

- Episodes: 16
- Training workload seeds: independent, starting at `1001`
- Load ratios: `[0.6, 0.8, 0.95, 1.0]`
- Scenarios: `['static', 'network', 'compute', 'combined']`
- Gamma: `0.99` (ordinary one-step discount)
- Estimated/actual final steps: `338571`
- Final epsilon: `0.0500`
- Validation seed: `900001`; validation summary: `{"arrival_rate": 144.0, "actual_arrival_rate": 144.0, "lambda_ref_rr": 180.0, "load_ratio": 0.8, "scenario": "combined", "policy": "ddqn", "slo_goodput": 0.0, "violation_rate": 1.0, "mean_e2e": 94.1825367192484, "p95_e2e": 176.93127138667, "p99_e2e": 186.7734624478203, "mean_queue_wait": 94.14280571074433, "p95_queue_wait": 176.9052403708385, "throughput": 146.00833333333333, "mean_utilization": 0.2222740948999995, "max_queue_depth": 7985, "mean_queue_depth": 662.163772147588, "drain_time": 189.42190676805131, "drained": true}`
- `delta_t` is stored in replay, but time-aware gamma is disabled.

## 4. Policy results at every load

| scenario | load_ratio | actual_arrival_rate | policy | slo_goodput | violation_rate | mean_e2e | p95_e2e | p99_e2e | mean_queue_wait | p95_queue_wait | throughput |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| static | 0.6000 | 108.0000 | round_robin | 107.0917 | 0.0004 | 0.0527 | 0.0900 | 0.0919 | 0.0007 | 0.0016 | 107.1333 |
| static | 0.6000 | 108.0000 | least_queue | 102.6833 | 0.0415 | 0.0524 | 0.1098 | 0.1748 | 0.0146 | 0.0607 | 107.1333 |
| static | 0.6000 | 108.0000 | greedy | 105.6667 | 0.0137 | 0.0467 | 0.0874 | 0.1206 | 0.0138 | 0.0506 | 107.1333 |
| static | 0.6000 | 108.0000 | ddqn | 0.0000 | 1.0000 | 45.8455 | 88.4296 | 93.1483 | 45.8072 | 88.3926 | 107.1333 |
| static | 0.8000 | 144.0000 | round_robin | 142.0833 | 0.0059 | 0.0550 | 0.0914 | 0.1148 | 0.0030 | 0.0219 | 142.9250 |
| static | 0.8000 | 144.0000 | least_queue | 130.9667 | 0.0837 | 0.0628 | 0.1430 | 0.2223 | 0.0219 | 0.0910 | 142.9250 |
| static | 0.8000 | 144.0000 | greedy | 136.8833 | 0.0423 | 0.0568 | 0.1105 | 0.1547 | 0.0210 | 0.0691 | 142.9250 |
| static | 0.8000 | 144.0000 | ddqn | 0.0000 | 1.0000 | 88.7505 | 166.5437 | 175.8953 | 88.7125 | 166.5207 | 142.9250 |
| static | 0.9500 | 171.0000 | round_robin | 162.4667 | 0.0507 | 0.0626 | 0.1256 | 0.1656 | 0.0105 | 0.0581 | 171.1500 |
| static | 0.9500 | 171.0000 | least_queue | 149.5167 | 0.1264 | 0.0725 | 0.1727 | 0.2650 | 0.0291 | 0.1162 | 171.1500 |
| static | 0.9500 | 171.0000 | greedy | 157.5833 | 0.0793 | 0.0665 | 0.1348 | 0.1916 | 0.0281 | 0.0891 | 171.1500 |
| static | 0.9500 | 171.0000 | ddqn | 0.0000 | 1.0000 | 124.2526 | 231.4915 | 244.1633 | 124.2147 | 231.4685 | 171.1500 |
| static | 1.0000 | 180.0000 | round_robin | 160.9833 | 0.1077 | 0.0704 | 0.1588 | 0.2180 | 0.0183 | 0.0928 | 180.4083 |
| static | 1.0000 | 180.0000 | least_queue | 154.4917 | 0.1437 | 0.0761 | 0.1864 | 0.2756 | 0.0320 | 0.1232 | 180.4083 |
| static | 1.0000 | 180.0000 | greedy | 163.0333 | 0.0963 | 0.0703 | 0.1427 | 0.2023 | 0.0312 | 0.0943 | 180.4083 |
| static | 1.0000 | 180.0000 | ddqn | 0.0000 | 1.0000 | 135.2429 | 251.7779 | 265.3364 | 135.2051 | 251.7493 | 180.4083 |
| static | 1.1000 | 198.0000 | round_robin | 113.9167 | 0.4267 | 0.2383 | 0.9919 | 1.2007 | 0.1863 | 0.9314 | 198.6917 |
| static | 1.1000 | 198.0000 | least_queue | 164.1667 | 0.1738 | 0.0829 | 0.2049 | 0.3061 | 0.0374 | 0.1447 | 198.6917 |
| static | 1.1000 | 198.0000 | greedy | 171.4500 | 0.1371 | 0.0782 | 0.1655 | 0.2343 | 0.0373 | 0.1147 | 198.6917 |
| static | 1.1000 | 198.0000 | ddqn | 0.0000 | 1.0000 | 160.7821 | 295.8868 | 311.5220 | 160.7444 | 295.8638 | 198.6917 |
| network | 0.6000 | 108.0000 | round_robin | 107.0833 | 0.0005 | 0.0544 | 0.0900 | 0.0928 | 0.0007 | 0.0016 | 107.1333 |
| network | 0.6000 | 108.0000 | least_queue | 99.4000 | 0.0722 | 0.0603 | 0.1349 | 0.2009 | 0.0192 | 0.0839 | 107.1333 |
| network | 0.6000 | 108.0000 | greedy | 103.6083 | 0.0329 | 0.0531 | 0.1069 | 0.1491 | 0.0169 | 0.0627 | 107.1333 |
| network | 0.6000 | 108.0000 | ddqn | 0.0000 | 1.0000 | 45.8272 | 88.0413 | 92.9114 | 45.7854 | 88.0183 | 107.1333 |
| network | 0.8000 | 144.0000 | round_robin | 142.0083 | 0.0064 | 0.0567 | 0.0922 | 0.1161 | 0.0030 | 0.0219 | 142.9250 |
| network | 0.8000 | 144.0000 | least_queue | 125.4083 | 0.1226 | 0.0713 | 0.1657 | 0.2470 | 0.0276 | 0.1092 | 142.9250 |
| network | 0.8000 | 144.0000 | greedy | 132.0917 | 0.0758 | 0.0639 | 0.1321 | 0.1866 | 0.0250 | 0.0872 | 142.9250 |
| network | 0.8000 | 144.0000 | ddqn | 0.0000 | 1.0000 | 88.7701 | 167.0833 | 176.4880 | 88.7286 | 167.0603 | 142.9250 |
| network | 0.9500 | 171.0000 | round_robin | 162.2083 | 0.0522 | 0.0643 | 0.1267 | 0.1656 | 0.0105 | 0.0581 | 171.1500 |
| network | 0.9500 | 171.0000 | least_queue | 142.4833 | 0.1675 | 0.0811 | 0.1936 | 0.2896 | 0.0352 | 0.1290 | 171.1500 |
| network | 0.9500 | 171.0000 | greedy | 151.0167 | 0.1176 | 0.0738 | 0.1549 | 0.2206 | 0.0327 | 0.1043 | 171.1500 |
| network | 0.9500 | 171.0000 | ddqn | 0.0000 | 1.0000 | 124.3030 | 232.2542 | 244.8338 | 124.2616 | 232.2312 | 171.1500 |
| network | 1.0000 | 180.0000 | round_robin | 160.5250 | 0.1102 | 0.0720 | 0.1595 | 0.2180 | 0.0183 | 0.0928 | 180.4083 |
| network | 1.0000 | 180.0000 | least_queue | 147.2417 | 0.1838 | 0.0844 | 0.2000 | 0.2905 | 0.0378 | 0.1409 | 180.4083 |
| network | 1.0000 | 180.0000 | greedy | 155.4500 | 0.1383 | 0.0777 | 0.1642 | 0.2290 | 0.0358 | 0.1142 | 180.4083 |
| network | 1.0000 | 180.0000 | ddqn | 0.0000 | 1.0000 | 135.2632 | 252.2532 | 266.0451 | 135.2220 | 252.2302 | 180.4083 |
| network | 1.1000 | 198.0000 | round_robin | 113.6833 | 0.4278 | 0.2399 | 0.9919 | 1.2007 | 0.1862 | 0.9314 | 198.6917 |
| network | 1.1000 | 198.0000 | least_queue | 155.4417 | 0.2177 | 0.0918 | 0.2255 | 0.3251 | 0.0441 | 0.1586 | 198.6917 |
| network | 1.1000 | 198.0000 | greedy | 162.9667 | 0.1798 | 0.0855 | 0.1819 | 0.2564 | 0.0422 | 0.1270 | 198.6917 |
| network | 1.1000 | 198.0000 | ddqn | 0.0000 | 1.0000 | 160.7643 | 296.0688 | 311.6048 | 160.7231 | 296.0458 | 198.6917 |
| compute | 0.6000 | 108.0000 | round_robin | 106.3833 | 0.0070 | 0.0544 | 0.0900 | 0.1200 | 0.0011 | 0.0052 | 107.1333 |
| compute | 0.6000 | 108.0000 | least_queue | 102.0667 | 0.0473 | 0.0536 | 0.1194 | 0.1819 | 0.0152 | 0.0636 | 107.1333 |
| compute | 0.6000 | 108.0000 | greedy | 105.2833 | 0.0173 | 0.0482 | 0.0908 | 0.1307 | 0.0147 | 0.0538 | 107.1333 |
| compute | 0.6000 | 108.0000 | ddqn | 0.0000 | 1.0000 | 45.8431 | 88.3545 | 92.9951 | 45.8048 | 88.3210 | 107.1333 |
| compute | 0.8000 | 144.0000 | round_robin | 137.8667 | 0.0354 | 0.0812 | 0.1054 | 1.1724 | 0.0280 | 0.0335 | 142.9250 |
| compute | 0.8000 | 144.0000 | least_queue | 129.5333 | 0.0937 | 0.0649 | 0.1552 | 0.2292 | 0.0230 | 0.0925 | 142.9250 |
| compute | 0.8000 | 144.0000 | greedy | 135.1500 | 0.0544 | 0.0595 | 0.1193 | 0.1716 | 0.0228 | 0.0738 | 142.9250 |
| compute | 0.8000 | 144.0000 | ddqn | 0.0000 | 1.0000 | 88.7578 | 166.9803 | 176.2128 | 88.7198 | 166.9479 | 142.9250 |
| compute | 0.9500 | 171.0000 | round_robin | 153.9917 | 0.1003 | 0.2164 | 0.6579 | 4.7337 | 0.1632 | 0.5753 | 171.1500 |
| compute | 0.9500 | 171.0000 | least_queue | 146.6167 | 0.1433 | 0.0758 | 0.1866 | 0.2874 | 0.0312 | 0.1224 | 171.1500 |
| compute | 0.9500 | 171.0000 | greedy | 154.9250 | 0.0948 | 0.0698 | 0.1422 | 0.2065 | 0.0303 | 0.0936 | 171.1500 |
| compute | 0.9500 | 171.0000 | ddqn | 0.0000 | 1.0000 | 124.2561 | 231.3821 | 243.9528 | 124.2182 | 231.3591 | 171.1500 |
| compute | 1.0000 | 180.0000 | round_robin | 149.0333 | 0.1739 | 0.3174 | 2.1534 | 5.8750 | 0.2642 | 2.0719 | 180.4083 |
| compute | 1.0000 | 180.0000 | least_queue | 151.6417 | 0.1595 | 0.0795 | 0.1956 | 0.2952 | 0.0341 | 0.1308 | 180.4083 |
| compute | 1.0000 | 180.0000 | greedy | 159.4333 | 0.1163 | 0.0738 | 0.1547 | 0.2252 | 0.0335 | 0.1030 | 180.4083 |
| compute | 1.0000 | 180.0000 | ddqn | 0.0000 | 1.0000 | 135.2425 | 252.1549 | 266.0595 | 135.2047 | 252.1235 | 180.4083 |
| compute | 1.1000 | 198.0000 | round_robin | 109.0250 | 0.4513 | 0.8681 | 8.3272 | 8.6645 | 0.8150 | 8.2549 | 198.6917 |
| compute | 1.1000 | 198.0000 | least_queue | 160.6333 | 0.1915 | 0.0867 | 0.2194 | 0.3228 | 0.0400 | 0.1519 | 198.6917 |
| compute | 1.1000 | 198.0000 | greedy | 167.5417 | 0.1568 | 0.0823 | 0.1743 | 0.2552 | 0.0402 | 0.1213 | 198.6917 |
| compute | 1.1000 | 198.0000 | ddqn | 0.0000 | 1.0000 | 160.7672 | 296.1389 | 311.7407 | 160.7295 | 296.1159 | 198.6917 |
| combined | 0.6000 | 108.0000 | round_robin | 106.3750 | 0.0071 | 0.0561 | 0.0900 | 0.1200 | 0.0011 | 0.0052 | 107.1333 |
| combined | 0.6000 | 108.0000 | least_queue | 98.6750 | 0.0790 | 0.0618 | 0.1401 | 0.2078 | 0.0200 | 0.0881 | 107.1333 |
| combined | 0.6000 | 108.0000 | greedy | 102.2500 | 0.0456 | 0.0554 | 0.1149 | 0.1632 | 0.0179 | 0.0677 | 107.1333 |
| combined | 0.6000 | 108.0000 | ddqn | 0.0000 | 1.0000 | 45.8490 | 88.0896 | 92.7445 | 45.8072 | 88.0560 | 107.1333 |
| combined | 0.8000 | 144.0000 | round_robin | 137.7917 | 0.0359 | 0.0829 | 0.1065 | 1.1724 | 0.0280 | 0.0335 | 142.9250 |
| combined | 0.8000 | 144.0000 | least_queue | 123.5417 | 0.1356 | 0.0737 | 0.1723 | 0.2553 | 0.0289 | 0.1155 | 142.9250 |
| combined | 0.8000 | 144.0000 | greedy | 129.5750 | 0.0934 | 0.0669 | 0.1423 | 0.2063 | 0.0268 | 0.0927 | 142.9250 |
| combined | 0.8000 | 144.0000 | ddqn | 0.0000 | 1.0000 | 88.7721 | 167.0529 | 176.1293 | 88.7306 | 167.0299 | 142.9250 |
| combined | 0.9500 | 171.0000 | round_robin | 153.7333 | 0.1018 | 0.2180 | 0.6579 | 4.7337 | 0.1632 | 0.5753 | 171.1500 |
| combined | 0.9500 | 171.0000 | least_queue | 140.0750 | 0.1816 | 0.0846 | 0.2024 | 0.3104 | 0.0375 | 0.1414 | 171.1500 |
| combined | 0.9500 | 171.0000 | greedy | 147.8833 | 0.1359 | 0.0771 | 0.1660 | 0.2395 | 0.0346 | 0.1126 | 171.1500 |
| combined | 0.9500 | 171.0000 | ddqn | 0.0000 | 1.0000 | 124.2975 | 232.0983 | 244.7815 | 124.2562 | 232.0613 | 171.1500 |
| combined | 1.0000 | 180.0000 | round_robin | 148.5750 | 0.1765 | 0.3190 | 2.1534 | 5.8750 | 0.2642 | 2.0719 | 180.4083 |
| combined | 1.0000 | 180.0000 | least_queue | 143.8667 | 0.2025 | 0.0887 | 0.2137 | 0.3273 | 0.0408 | 0.1492 | 180.4083 |
| combined | 1.0000 | 180.0000 | greedy | 151.7583 | 0.1588 | 0.0814 | 0.1767 | 0.2544 | 0.0382 | 0.1222 | 180.4083 |
| combined | 1.0000 | 180.0000 | ddqn | 0.0000 | 1.0000 | 135.2534 | 251.8749 | 265.9345 | 135.2122 | 251.8435 | 180.4083 |
| combined | 1.1000 | 198.0000 | round_robin | 108.7917 | 0.4525 | 0.8697 | 8.3272 | 8.6645 | 0.8150 | 8.2549 | 198.6917 |
| combined | 1.1000 | 198.0000 | least_queue | 151.1083 | 0.2395 | 0.0964 | 0.2388 | 0.3531 | 0.0475 | 0.1759 | 198.6917 |
| combined | 1.1000 | 198.0000 | greedy | 158.1333 | 0.2041 | 0.0900 | 0.1986 | 0.2838 | 0.0453 | 0.1425 | 198.6917 |
| combined | 1.1000 | 198.0000 | ddqn | 0.0000 | 1.0000 | 160.7587 | 295.8923 | 311.4907 | 160.7175 | 295.8679 | 198.6917 |

## 5. GPU assignment

| scenario | load_ratio | policy | target | assigned_tasks | assignment_ratio |
| --- | --- | --- | --- | --- | --- |
| static | 0.6000 | round_robin | T4 | 7143.0000 | 0.5556 |
| static | 0.6000 | round_robin | A100 | 5713.0000 | 0.4444 |
| static | 0.6000 | least_queue | A100 | 9371.0000 | 0.7289 |
| static | 0.6000 | least_queue | T4 | 3485.0000 | 0.2711 |
| static | 0.6000 | greedy | A100 | 11990.0000 | 0.9326 |
| static | 0.6000 | greedy | T4 | 866.0000 | 0.0674 |
| static | 0.6000 | ddqn | A100 | 8829.0000 | 0.6868 |
| static | 0.6000 | ddqn | T4 | 4027.0000 | 0.3132 |
| static | 0.8000 | round_robin | T4 | 9528.0000 | 0.5555 |
| static | 0.8000 | round_robin | A100 | 7623.0000 | 0.4445 |
| static | 0.8000 | least_queue | A100 | 11708.0000 | 0.6826 |
| static | 0.8000 | least_queue | T4 | 5443.0000 | 0.3174 |
| static | 0.8000 | greedy | A100 | 14922.0000 | 0.8700 |
| static | 0.8000 | greedy | T4 | 2229.0000 | 0.1300 |
| static | 0.8000 | ddqn | A100 | 11968.0000 | 0.6978 |
| static | 0.8000 | ddqn | T4 | 5183.0000 | 0.3022 |
| static | 0.9500 | round_robin | T4 | 11410.0000 | 0.5556 |
| static | 0.9500 | round_robin | A100 | 9128.0000 | 0.4444 |
| static | 0.9500 | least_queue | A100 | 13413.0000 | 0.6531 |
| static | 0.9500 | least_queue | T4 | 7125.0000 | 0.3469 |
| static | 0.9500 | greedy | A100 | 16560.0000 | 0.8063 |
| static | 0.9500 | greedy | T4 | 3978.0000 | 0.1937 |
| static | 0.9500 | ddqn | A100 | 14442.0000 | 0.7032 |
| static | 0.9500 | ddqn | T4 | 6096.0000 | 0.2968 |
| static | 1.0000 | round_robin | T4 | 12028.0000 | 0.5556 |
| static | 1.0000 | round_robin | A100 | 9621.0000 | 0.4444 |
| static | 1.0000 | least_queue | A100 | 13932.0000 | 0.6435 |
| static | 1.0000 | least_queue | T4 | 7717.0000 | 0.3565 |
| static | 1.0000 | greedy | A100 | 17055.0000 | 0.7878 |
| static | 1.0000 | greedy | T4 | 4594.0000 | 0.2122 |
| static | 1.0000 | ddqn | A100 | 15286.0000 | 0.7061 |
| static | 1.0000 | ddqn | T4 | 6363.0000 | 0.2939 |
| static | 1.1000 | round_robin | T4 | 13246.0000 | 0.5556 |
| static | 1.1000 | round_robin | A100 | 10597.0000 | 0.4444 |
| static | 1.1000 | least_queue | A100 | 14908.0000 | 0.6253 |
| static | 1.1000 | least_queue | T4 | 8935.0000 | 0.3747 |
| static | 1.1000 | greedy | A100 | 17728.0000 | 0.7435 |
| static | 1.1000 | greedy | T4 | 6115.0000 | 0.2565 |
| static | 1.1000 | ddqn | A100 | 16857.0000 | 0.7070 |
| static | 1.1000 | ddqn | T4 | 6986.0000 | 0.2930 |
| network | 0.6000 | round_robin | T4 | 7143.0000 | 0.5556 |
| network | 0.6000 | round_robin | A100 | 5713.0000 | 0.4444 |
| network | 0.6000 | least_queue | A100 | 9379.0000 | 0.7295 |
| network | 0.6000 | least_queue | T4 | 3477.0000 | 0.2705 |
| network | 0.6000 | greedy | A100 | 12091.0000 | 0.9405 |
| network | 0.6000 | greedy | T4 | 765.0000 | 0.0595 |
| network | 0.6000 | ddqn | A100 | 8814.0000 | 0.6856 |
| network | 0.6000 | ddqn | T4 | 4042.0000 | 0.3144 |
| network | 0.8000 | round_robin | T4 | 9528.0000 | 0.5555 |
| network | 0.8000 | round_robin | A100 | 7623.0000 | 0.4445 |
| network | 0.8000 | least_queue | A100 | 11696.0000 | 0.6819 |
| network | 0.8000 | least_queue | T4 | 5455.0000 | 0.3181 |
| network | 0.8000 | greedy | A100 | 14940.0000 | 0.8711 |
| network | 0.8000 | greedy | T4 | 2211.0000 | 0.1289 |
| network | 0.8000 | ddqn | A100 | 11957.0000 | 0.6972 |
| network | 0.8000 | ddqn | T4 | 5194.0000 | 0.3028 |
| network | 0.9500 | round_robin | T4 | 11410.0000 | 0.5556 |
| network | 0.9500 | round_robin | A100 | 9128.0000 | 0.4444 |
| network | 0.9500 | least_queue | A100 | 13409.0000 | 0.6529 |
| network | 0.9500 | least_queue | T4 | 7129.0000 | 0.3471 |
| network | 0.9500 | greedy | A100 | 16551.0000 | 0.8059 |
| network | 0.9500 | greedy | T4 | 3987.0000 | 0.1941 |
| network | 0.9500 | ddqn | A100 | 14443.0000 | 0.7032 |
| network | 0.9500 | ddqn | T4 | 6095.0000 | 0.2968 |
| network | 1.0000 | round_robin | T4 | 12028.0000 | 0.5556 |
| network | 1.0000 | round_robin | A100 | 9621.0000 | 0.4444 |
| network | 1.0000 | least_queue | A100 | 13929.0000 | 0.6434 |
| network | 1.0000 | least_queue | T4 | 7720.0000 | 0.3566 |
| network | 1.0000 | greedy | A100 | 16964.0000 | 0.7836 |
| network | 1.0000 | greedy | T4 | 4685.0000 | 0.2164 |
| network | 1.0000 | ddqn | A100 | 15294.0000 | 0.7065 |
| network | 1.0000 | ddqn | T4 | 6355.0000 | 0.2935 |
| network | 1.1000 | round_robin | T4 | 13246.0000 | 0.5556 |
| network | 1.1000 | round_robin | A100 | 10597.0000 | 0.4444 |
| network | 1.1000 | least_queue | A100 | 14901.0000 | 0.6250 |
| network | 1.1000 | least_queue | T4 | 8942.0000 | 0.3750 |
| network | 1.1000 | greedy | A100 | 17677.0000 | 0.7414 |
| network | 1.1000 | greedy | T4 | 6166.0000 | 0.2586 |
| network | 1.1000 | ddqn | A100 | 16864.0000 | 0.7073 |
| network | 1.1000 | ddqn | T4 | 6979.0000 | 0.2927 |
| compute | 0.6000 | round_robin | T4 | 7143.0000 | 0.5556 |
| compute | 0.6000 | round_robin | A100 | 5713.0000 | 0.4444 |
| compute | 0.6000 | least_queue | A100 | 9309.0000 | 0.7241 |
| compute | 0.6000 | least_queue | T4 | 3547.0000 | 0.2759 |
| compute | 0.6000 | greedy | A100 | 11600.0000 | 0.9023 |
| compute | 0.6000 | greedy | T4 | 1256.0000 | 0.0977 |
| compute | 0.6000 | ddqn | A100 | 8823.0000 | 0.6863 |
| compute | 0.6000 | ddqn | T4 | 4033.0000 | 0.3137 |
| compute | 0.8000 | round_robin | T4 | 9528.0000 | 0.5555 |
| compute | 0.8000 | round_robin | A100 | 7623.0000 | 0.4445 |
| compute | 0.8000 | least_queue | A100 | 11583.0000 | 0.6754 |
| compute | 0.8000 | least_queue | T4 | 5568.0000 | 0.3246 |
| compute | 0.8000 | greedy | A100 | 14295.0000 | 0.8335 |
| compute | 0.8000 | greedy | T4 | 2856.0000 | 0.1665 |
| compute | 0.8000 | ddqn | A100 | 11953.0000 | 0.6969 |
| compute | 0.8000 | ddqn | T4 | 5198.0000 | 0.3031 |
| compute | 0.9500 | round_robin | T4 | 11410.0000 | 0.5556 |
| compute | 0.9500 | round_robin | A100 | 9128.0000 | 0.4444 |
| compute | 0.9500 | least_queue | A100 | 13213.0000 | 0.6433 |
| compute | 0.9500 | least_queue | T4 | 7325.0000 | 0.3567 |
| compute | 0.9500 | greedy | A100 | 15875.0000 | 0.7730 |
| compute | 0.9500 | greedy | T4 | 4663.0000 | 0.2270 |
| compute | 0.9500 | ddqn | A100 | 14450.0000 | 0.7036 |
| compute | 0.9500 | ddqn | T4 | 6088.0000 | 0.2964 |
| compute | 1.0000 | round_robin | T4 | 12028.0000 | 0.5556 |
| compute | 1.0000 | round_robin | A100 | 9621.0000 | 0.4444 |
| compute | 1.0000 | least_queue | A100 | 13724.0000 | 0.6339 |
| compute | 1.0000 | least_queue | T4 | 7925.0000 | 0.3661 |
| compute | 1.0000 | greedy | A100 | 16314.0000 | 0.7536 |
| compute | 1.0000 | greedy | T4 | 5335.0000 | 0.2464 |
| compute | 1.0000 | ddqn | A100 | 15278.0000 | 0.7057 |
| compute | 1.0000 | ddqn | T4 | 6371.0000 | 0.2943 |
| compute | 1.1000 | round_robin | T4 | 13246.0000 | 0.5556 |
| compute | 1.1000 | round_robin | A100 | 10597.0000 | 0.4444 |
| compute | 1.1000 | least_queue | A100 | 14679.0000 | 0.6157 |
| compute | 1.1000 | least_queue | T4 | 9164.0000 | 0.3843 |
| compute | 1.1000 | greedy | A100 | 17018.0000 | 0.7138 |
| compute | 1.1000 | greedy | T4 | 6825.0000 | 0.2862 |
| compute | 1.1000 | ddqn | A100 | 16848.0000 | 0.7066 |
| compute | 1.1000 | ddqn | T4 | 6995.0000 | 0.2934 |
| combined | 0.6000 | round_robin | T4 | 7143.0000 | 0.5556 |
| combined | 0.6000 | round_robin | A100 | 5713.0000 | 0.4444 |
| combined | 0.6000 | least_queue | A100 | 9294.0000 | 0.7229 |
| combined | 0.6000 | least_queue | T4 | 3562.0000 | 0.2771 |
| combined | 0.6000 | greedy | A100 | 11593.0000 | 0.9018 |
| combined | 0.6000 | greedy | T4 | 1263.0000 | 0.0982 |
| combined | 0.6000 | ddqn | A100 | 8839.0000 | 0.6875 |
| combined | 0.6000 | ddqn | T4 | 4017.0000 | 0.3125 |
| combined | 0.8000 | round_robin | T4 | 9528.0000 | 0.5555 |
| combined | 0.8000 | round_robin | A100 | 7623.0000 | 0.4445 |
| combined | 0.8000 | least_queue | A100 | 11557.0000 | 0.6738 |
| combined | 0.8000 | least_queue | T4 | 5594.0000 | 0.3262 |
| combined | 0.8000 | greedy | A100 | 14313.0000 | 0.8345 |
| combined | 0.8000 | greedy | T4 | 2838.0000 | 0.1655 |
| combined | 0.8000 | ddqn | A100 | 11960.0000 | 0.6973 |
| combined | 0.8000 | ddqn | T4 | 5191.0000 | 0.3027 |
| combined | 0.9500 | round_robin | T4 | 11410.0000 | 0.5556 |
| combined | 0.9500 | round_robin | A100 | 9128.0000 | 0.4444 |
| combined | 0.9500 | least_queue | A100 | 13200.0000 | 0.6427 |
| combined | 0.9500 | least_queue | T4 | 7338.0000 | 0.3573 |
| combined | 0.9500 | greedy | A100 | 15899.0000 | 0.7741 |
| combined | 0.9500 | greedy | T4 | 4639.0000 | 0.2259 |
| combined | 0.9500 | ddqn | A100 | 14432.0000 | 0.7027 |
| combined | 0.9500 | ddqn | T4 | 6106.0000 | 0.2973 |
| combined | 1.0000 | round_robin | T4 | 12028.0000 | 0.5556 |
| combined | 1.0000 | round_robin | A100 | 9621.0000 | 0.4444 |
| combined | 1.0000 | least_queue | A100 | 13698.0000 | 0.6327 |
| combined | 1.0000 | least_queue | T4 | 7951.0000 | 0.3673 |
| combined | 1.0000 | greedy | A100 | 16329.0000 | 0.7543 |
| combined | 1.0000 | greedy | T4 | 5320.0000 | 0.2457 |
| combined | 1.0000 | ddqn | A100 | 15292.0000 | 0.7064 |
| combined | 1.0000 | ddqn | T4 | 6357.0000 | 0.2936 |
| combined | 1.1000 | round_robin | T4 | 13246.0000 | 0.5556 |
| combined | 1.1000 | round_robin | A100 | 10597.0000 | 0.4444 |
| combined | 1.1000 | least_queue | A100 | 14660.0000 | 0.6149 |
| combined | 1.1000 | least_queue | T4 | 9183.0000 | 0.3851 |
| combined | 1.1000 | greedy | A100 | 17066.0000 | 0.7158 |
| combined | 1.1000 | greedy | T4 | 6777.0000 | 0.2842 |
| combined | 1.1000 | ddqn | A100 | 16852.0000 | 0.7068 |
| combined | 1.1000 | ddqn | T4 | 6991.0000 | 0.2932 |

## 6. Nodes that queued

| scenario | load_ratio | policy | node_id | gpu_type | assigned_tasks | utilization | mean_queue_depth | max_queue_depth |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| combined | 0.6000 | ddqn | N2 | A100 | 8839.0000 | 1.0000 | 2191.2763 | 3996.0000 |
| combined | 0.6000 | ddqn | N5 | T4 | 4017.0000 | 1.0000 | 772.9120 | 1432.0000 |
| combined | 0.6000 | ddqn | N3 | T4 | 0.0000 | 0.0222 | 0.6508 | 338.0000 |
| combined | 0.6000 | ddqn | N1 | A100 | 0.0000 | 0.0000 | 0.0000 | 22.0000 |
| combined | 0.6000 | ddqn | N6 | T4 | 0.0000 | 0.0000 | 0.0000 | 66.0000 |
| combined | 0.6000 | greedy | N1 | A100 | 4193.0000 | 0.8354 | 0.5927 | 6.0000 |
| combined | 0.6000 | greedy | N2 | A100 | 4022.0000 | 0.8002 | 0.5541 | 8.0000 |
| combined | 0.6000 | greedy | N4 | A100 | 2883.0000 | 0.6200 | 0.4600 | 6.0000 |
| combined | 0.6000 | greedy | N5 | T4 | 393.0000 | 0.1350 | 0.1010 | 5.0000 |
| combined | 0.6000 | greedy | N7 | A100 | 495.0000 | 0.1184 | 0.0979 | 9.0000 |
| combined | 0.6000 | greedy | N6 | T4 | 238.0000 | 0.0823 | 0.0643 | 5.0000 |
| combined | 0.6000 | greedy | N3 | T4 | 631.0000 | 0.1897 | 0.0508 | 3.0000 |
| combined | 0.6000 | least_queue | N1 | A100 | 3664.0000 | 0.7137 | 0.4448 | 9.0000 |
| combined | 0.6000 | least_queue | N3 | T4 | 1841.0000 | 0.6872 | 0.4167 | 7.0000 |
| combined | 0.6000 | least_queue | N2 | A100 | 3274.0000 | 0.6400 | 0.3853 | 6.0000 |
| combined | 0.6000 | least_queue | N4 | A100 | 2113.0000 | 0.4631 | 0.3573 | 7.0000 |
| combined | 0.6000 | least_queue | N5 | T4 | 1085.0000 | 0.4021 | 0.3260 | 7.0000 |
| combined | 0.6000 | least_queue | N6 | T4 | 598.0000 | 0.2208 | 0.1439 | 5.0000 |
| combined | 0.6000 | least_queue | N7 | A100 | 243.0000 | 0.0567 | 0.0561 | 7.0000 |
| combined | 0.6000 | least_queue | N8 | T4 | 33.0000 | 0.0153 | 0.0071 | 2.0000 |
| combined | 0.6000 | least_queue | N9 | T4 | 5.0000 | 0.0017 | 0.0030 | 4.0000 |
| combined | 0.6000 | round_robin | N8 | T4 | 1429.0000 | 0.5959 | 0.0572 | 2.0000 |
| combined | 0.6000 | round_robin | N5 | T4 | 1428.0000 | 0.5403 | 0.0176 | 2.0000 |
| combined | 0.6000 | round_robin | N6 | T4 | 1429.0000 | 0.5368 | 0.0139 | 2.0000 |
| combined | 0.6000 | round_robin | N3 | T4 | 1428.0000 | 0.5347 | 0.0136 | 1.0000 |
| combined | 0.6000 | round_robin | N9 | T4 | 1429.0000 | 0.5309 | 0.0122 | 1.0000 |
| combined | 0.6000 | round_robin | N4 | A100 | 1428.0000 | 0.3138 | 0.0015 | 1.0000 |
| combined | 0.6000 | round_robin | N7 | A100 | 1429.0000 | 0.3109 | 0.0010 | 1.0000 |
| combined | 0.6000 | round_robin | N2 | A100 | 1428.0000 | 0.2815 | 0.0006 | 1.0000 |
| combined | 0.6000 | round_robin | N1 | A100 | 1428.0000 | 0.2794 | 0.0004 | 1.0000 |
| combined | 0.8000 | ddqn | N2 | A100 | 11960.0000 | 1.0000 | 4191.1384 | 7578.0000 |
| combined | 0.8000 | ddqn | N5 | T4 | 5191.0000 | 1.0000 | 1504.1966 | 2740.0000 |
| combined | 0.8000 | ddqn | N3 | T4 | 0.0000 | 0.0083 | 0.0883 | 336.0000 |
| combined | 0.8000 | ddqn | N1 | A100 | 0.0000 | 0.0000 | 0.0000 | 24.0000 |
| combined | 0.8000 | ddqn | N6 | T4 | 0.0000 | 0.0000 | 0.0000 | 81.0000 |
| combined | 0.8000 | ddqn | N7 | A100 | 0.0000 | 0.0000 | 0.0000 | 6.0000 |
| combined | 0.8000 | greedy | N1 | A100 | 4558.0000 | 0.9172 | 0.9474 | 9.0000 |
| combined | 0.8000 | greedy | N4 | A100 | 3718.0000 | 0.7986 | 0.9033 | 8.0000 |
| combined | 0.8000 | greedy | N2 | A100 | 4473.0000 | 0.9033 | 0.8670 | 7.0000 |
| combined | 0.8000 | greedy | N7 | A100 | 1564.0000 | 0.3570 | 0.4143 | 10.0000 |
| combined | 0.8000 | greedy | N5 | T4 | 807.0000 | 0.2775 | 0.2717 | 7.0000 |
| combined | 0.8000 | greedy | N3 | T4 | 1413.0000 | 0.4388 | 0.2008 | 7.0000 |
| combined | 0.8000 | greedy | N6 | T4 | 575.0000 | 0.1973 | 0.1989 | 5.0000 |
| combined | 0.8000 | greedy | N8 | T4 | 15.0000 | 0.0054 | 0.0118 | 6.0000 |
| combined | 0.8000 | greedy | N9 | T4 | 28.0000 | 0.0098 | 0.0093 | 5.0000 |
| combined | 0.8000 | least_queue | N5 | T4 | 1687.0000 | 0.6310 | 0.6467 | 6.0000 |
| combined | 0.8000 | least_queue | N3 | T4 | 2106.0000 | 0.7788 | 0.6458 | 8.0000 |
| combined | 0.8000 | least_queue | N1 | A100 | 3913.0000 | 0.7697 | 0.6322 | 9.0000 |
| combined | 0.8000 | least_queue | N4 | A100 | 2829.0000 | 0.6098 | 0.6079 | 10.0000 |
| combined | 0.8000 | least_queue | N2 | A100 | 3685.0000 | 0.7196 | 0.5901 | 10.0000 |
| combined | 0.8000 | least_queue | N6 | T4 | 1307.0000 | 0.4872 | 0.4682 | 7.0000 |
| combined | 0.8000 | least_queue | N7 | A100 | 1130.0000 | 0.2527 | 0.2858 | 8.0000 |
| combined | 0.8000 | least_queue | N8 | T4 | 389.0000 | 0.1717 | 0.2099 | 8.0000 |
| combined | 0.8000 | least_queue | N9 | T4 | 105.0000 | 0.0390 | 0.0440 | 7.0000 |
| combined | 0.8000 | round_robin | N8 | T4 | 1906.0000 | 0.7896 | 3.6354 | 23.0000 |
| combined | 0.8000 | round_robin | N5 | T4 | 1905.0000 | 0.7202 | 0.0968 | 3.0000 |
| combined | 0.8000 | round_robin | N6 | T4 | 1905.0000 | 0.7142 | 0.0849 | 3.0000 |
| combined | 0.8000 | round_robin | N3 | T4 | 1906.0000 | 0.7092 | 0.0836 | 3.0000 |
| combined | 0.8000 | round_robin | N9 | T4 | 1906.0000 | 0.7113 | 0.0810 | 3.0000 |
| combined | 0.8000 | round_robin | N4 | A100 | 1906.0000 | 0.4190 | 0.0066 | 1.0000 |
| combined | 0.8000 | round_robin | N7 | A100 | 1905.0000 | 0.4164 | 0.0054 | 1.0000 |
| combined | 0.8000 | round_robin | N1 | A100 | 1906.0000 | 0.3733 | 0.0022 | 1.0000 |
| combined | 0.8000 | round_robin | N2 | A100 | 1906.0000 | 0.3746 | 0.0019 | 1.0000 |
| combined | 0.9500 | ddqn | N2 | A100 | 14432.0000 | 1.0000 | 5803.3465 | 10500.0000 |
| combined | 0.9500 | ddqn | N5 | T4 | 6106.0000 | 1.0000 | 2093.3650 | 3804.0000 |
| combined | 0.9500 | ddqn | N1 | A100 | 0.0000 | 0.0000 | 0.0000 | 22.0000 |
| combined | 0.9500 | ddqn | N3 | T4 | 0.0000 | 0.0000 | 0.0000 | 247.0000 |
| combined | 0.9500 | ddqn | N6 | T4 | 0.0000 | 0.0000 | 0.0000 | 71.0000 |
| combined | 0.9500 | greedy | N1 | A100 | 4690.0000 | 0.9501 | 1.1976 | 10.0000 |
| combined | 0.9500 | greedy | N4 | A100 | 4087.0000 | 0.8850 | 1.1948 | 9.0000 |
| combined | 0.9500 | greedy | N2 | A100 | 4631.0000 | 0.9438 | 1.1530 | 11.0000 |
| combined | 0.9500 | greedy | N7 | A100 | 2491.0000 | 0.5602 | 0.8833 | 11.0000 |
| combined | 0.9500 | greedy | N5 | T4 | 1355.0000 | 0.4728 | 0.5397 | 7.0000 |
| combined | 0.9500 | greedy | N3 | T4 | 2012.0000 | 0.6564 | 0.4704 | 11.0000 |
| combined | 0.9500 | greedy | N6 | T4 | 1046.0000 | 0.3572 | 0.3875 | 7.0000 |
| combined | 0.9500 | greedy | N9 | T4 | 144.0000 | 0.0514 | 0.0620 | 7.0000 |
| combined | 0.9500 | greedy | N8 | T4 | 82.0000 | 0.0295 | 0.0406 | 8.0000 |
| combined | 0.9500 | least_queue | N5 | T4 | 1960.0000 | 0.7381 | 0.9270 | 9.0000 |
| combined | 0.9500 | least_queue | N4 | A100 | 3260.0000 | 0.7024 | 0.8873 | 10.0000 |
| combined | 0.9500 | least_queue | N3 | T4 | 2215.0000 | 0.8273 | 0.8135 | 10.0000 |
| combined | 0.9500 | least_queue | N1 | A100 | 4089.0000 | 0.8031 | 0.7778 | 11.0000 |
| combined | 0.9500 | least_queue | N2 | A100 | 3907.0000 | 0.7651 | 0.7312 | 10.0000 |
| combined | 0.9500 | least_queue | N6 | T4 | 1723.0000 | 0.6460 | 0.7169 | 8.0000 |
| combined | 0.9500 | least_queue | N8 | T4 | 934.0000 | 0.3976 | 0.6954 | 10.0000 |
| combined | 0.9500 | least_queue | N7 | A100 | 1944.0000 | 0.4266 | 0.6242 | 10.0000 |
| combined | 0.9500 | least_queue | N9 | T4 | 506.0000 | 0.1897 | 0.2424 | 7.0000 |
| combined | 0.9500 | round_robin | N8 | T4 | 2282.0000 | 0.9296 | 26.3838 | 108.0000 |
| combined | 0.9500 | round_robin | N5 | T4 | 2282.0000 | 0.8645 | 0.4256 | 4.0000 |
| combined | 0.9500 | round_robin | N6 | T4 | 2282.0000 | 0.8590 | 0.3748 | 4.0000 |
| combined | 0.9500 | round_robin | N3 | T4 | 2282.0000 | 0.8523 | 0.3497 | 4.0000 |
| combined | 0.9500 | round_robin | N9 | T4 | 2282.0000 | 0.8531 | 0.3430 | 4.0000 |
| combined | 0.9500 | round_robin | N4 | A100 | 2282.0000 | 0.5049 | 0.0218 | 2.0000 |
| combined | 0.9500 | round_robin | N7 | A100 | 2282.0000 | 0.4977 | 0.0144 | 2.0000 |
| combined | 0.9500 | round_robin | N1 | A100 | 2282.0000 | 0.4475 | 0.0058 | 1.0000 |
| combined | 0.9500 | round_robin | N2 | A100 | 2282.0000 | 0.4492 | 0.0057 | 1.0000 |
| combined | 1.0000 | ddqn | N2 | A100 | 15292.0000 | 1.0000 | 6310.2873 | 11422.0000 |
| combined | 1.0000 | ddqn | N5 | T4 | 6357.0000 | 1.0000 | 2275.4148 | 4141.0000 |
| combined | 1.0000 | ddqn | N1 | A100 | 0.0000 | 0.0000 | 0.0000 | 22.0000 |
| combined | 1.0000 | ddqn | N3 | T4 | 0.0000 | 0.0000 | 0.0000 | 244.0000 |
| combined | 1.0000 | ddqn | N4 | A100 | 0.0000 | 0.0000 | 0.0000 | 20.0000 |
| combined | 1.0000 | ddqn | N6 | T4 | 0.0000 | 0.0000 | 0.0000 | 72.0000 |
| combined | 1.0000 | ddqn | N7 | A100 | 0.0000 | 0.0000 | 0.0000 | 4.0000 |
| combined | 1.0000 | greedy | N4 | A100 | 4172.0000 | 0.9074 | 1.3661 | 10.0000 |
| combined | 1.0000 | greedy | N1 | A100 | 4729.0000 | 0.9591 | 1.3418 | 11.0000 |
| combined | 1.0000 | greedy | N2 | A100 | 4666.0000 | 0.9560 | 1.2821 | 10.0000 |
| combined | 1.0000 | greedy | N7 | A100 | 2762.0000 | 0.6196 | 1.0447 | 11.0000 |
| combined | 1.0000 | greedy | N5 | T4 | 1610.0000 | 0.5480 | 0.6500 | 7.0000 |
| combined | 1.0000 | greedy | N3 | T4 | 2123.0000 | 0.7004 | 0.5112 | 9.0000 |
| combined | 1.0000 | greedy | N6 | T4 | 1238.0000 | 0.4303 | 0.5077 | 8.0000 |
| combined | 1.0000 | greedy | N9 | T4 | 226.0000 | 0.0797 | 0.1143 | 8.0000 |
| combined | 1.0000 | greedy | N8 | T4 | 123.0000 | 0.0445 | 0.0749 | 13.0000 |
| combined | 1.0000 | least_queue | N5 | T4 | 2006.0000 | 0.7574 | 1.0012 | 9.0000 |
| combined | 1.0000 | least_queue | N4 | A100 | 3335.0000 | 0.7196 | 0.9526 | 11.0000 |
| combined | 1.0000 | least_queue | N3 | T4 | 2223.0000 | 0.8361 | 0.8940 | 11.0000 |
| combined | 1.0000 | least_queue | N6 | T4 | 1857.0000 | 0.6961 | 0.8924 | 8.0000 |
| combined | 1.0000 | least_queue | N1 | A100 | 4126.0000 | 0.8119 | 0.8361 | 11.0000 |
| combined | 1.0000 | least_queue | N8 | T4 | 1123.0000 | 0.4732 | 0.8350 | 12.0000 |
| combined | 1.0000 | least_queue | N7 | A100 | 2253.0000 | 0.4908 | 0.7845 | 9.0000 |
| combined | 1.0000 | least_queue | N2 | A100 | 3984.0000 | 0.7756 | 0.7750 | 10.0000 |
| combined | 1.0000 | least_queue | N9 | T4 | 742.0000 | 0.2749 | 0.4016 | 9.0000 |

## 7. Disturbance-period behavior

The full before/during/after table is stored in `assignment_behavior.csv`. A compact extract follows.

| scenario | load_ratio | policy | phase | dimension | target | assignment_ratio |
| --- | --- | --- | --- | --- | --- | --- |
| network | 0.6000 | round_robin | before | node | N6 | 0.1113 |
| network | 0.6000 | round_robin | before | node | N7 | 0.1113 |
| network | 0.6000 | round_robin | before | node | N8 | 0.1113 |
| network | 0.6000 | round_robin | before | node | N9 | 0.1113 |
| network | 0.6000 | round_robin | before | node | N1 | 0.1109 |
| network | 0.6000 | round_robin | before | node | N2 | 0.1109 |
| network | 0.6000 | round_robin | before | node | N3 | 0.1109 |
| network | 0.6000 | round_robin | before | node | N4 | 0.1109 |
| network | 0.6000 | round_robin | before | node | N5 | 0.1109 |
| network | 0.6000 | round_robin | before | center | C3 | 0.3340 |
| network | 0.6000 | round_robin | before | center | C2 | 0.3332 |
| network | 0.6000 | round_robin | before | center | C1 | 0.3328 |
| network | 0.6000 | round_robin | during | node | N1 | 0.1112 |
| network | 0.6000 | round_robin | during | node | N2 | 0.1112 |
| network | 0.6000 | round_robin | during | node | N3 | 0.1112 |
| network | 0.6000 | round_robin | during | node | N4 | 0.1112 |
| network | 0.6000 | round_robin | during | node | N5 | 0.1112 |
| network | 0.6000 | round_robin | during | node | N6 | 0.1109 |
| network | 0.6000 | round_robin | during | node | N7 | 0.1109 |
| network | 0.6000 | round_robin | during | node | N8 | 0.1109 |
| network | 0.6000 | round_robin | during | node | N9 | 0.1109 |
| network | 0.6000 | round_robin | during | center | C1 | 0.3337 |
| network | 0.6000 | round_robin | during | center | C2 | 0.3334 |
| network | 0.6000 | round_robin | during | center | C3 | 0.3328 |
| network | 0.6000 | round_robin | after | node | N6 | 0.1112 |
| network | 0.6000 | round_robin | after | node | N7 | 0.1112 |
| network | 0.6000 | round_robin | after | node | N8 | 0.1112 |
| network | 0.6000 | round_robin | after | node | N9 | 0.1112 |
| network | 0.6000 | round_robin | after | node | N1 | 0.1110 |
| network | 0.6000 | round_robin | after | node | N2 | 0.1110 |
| network | 0.6000 | round_robin | after | node | N3 | 0.1110 |
| network | 0.6000 | round_robin | after | node | N4 | 0.1110 |
| network | 0.6000 | round_robin | after | node | N5 | 0.1110 |
| network | 0.6000 | round_robin | after | center | C3 | 0.3336 |
| network | 0.6000 | round_robin | after | center | C2 | 0.3333 |
| network | 0.6000 | round_robin | after | center | C1 | 0.3331 |
| network | 0.6000 | least_queue | before | node | N1 | 0.2884 |
| network | 0.6000 | least_queue | before | node | N2 | 0.2533 |
| network | 0.6000 | least_queue | before | node | N4 | 0.1670 |
| network | 0.6000 | least_queue | before | node | N3 | 0.1388 |
| network | 0.6000 | least_queue | before | node | N5 | 0.0827 |
| network | 0.6000 | least_queue | before | node | N6 | 0.0456 |
| network | 0.6000 | least_queue | before | node | N7 | 0.0202 |
| network | 0.6000 | least_queue | before | node | N8 | 0.0040 |
| network | 0.6000 | least_queue | before | center | C1 | 0.6805 |
| network | 0.6000 | least_queue | before | center | C2 | 0.2953 |
| network | 0.6000 | least_queue | before | center | C3 | 0.0242 |
| network | 0.6000 | least_queue | during | node | N1 | 0.2789 |
| network | 0.6000 | least_queue | during | node | N2 | 0.2590 |
| network | 0.6000 | least_queue | during | node | N4 | 0.1695 |
| network | 0.6000 | least_queue | during | node | N3 | 0.1465 |
| network | 0.6000 | least_queue | during | node | N5 | 0.0800 |
| network | 0.6000 | least_queue | during | node | N6 | 0.0481 |
| network | 0.6000 | least_queue | during | node | N7 | 0.0165 |
| network | 0.6000 | least_queue | during | node | N8 | 0.0012 |
| network | 0.6000 | least_queue | during | node | N9 | 0.0003 |
| network | 0.6000 | least_queue | during | center | C1 | 0.6843 |
| network | 0.6000 | least_queue | during | center | C2 | 0.2976 |
| network | 0.6000 | least_queue | during | center | C3 | 0.0181 |
| network | 0.6000 | least_queue | after | node | N1 | 0.2866 |
| network | 0.6000 | least_queue | after | node | N2 | 0.2532 |
| network | 0.6000 | least_queue | after | node | N4 | 0.1766 |
| network | 0.6000 | least_queue | after | node | N3 | 0.1432 |
| network | 0.6000 | least_queue | after | node | N5 | 0.0825 |
| network | 0.6000 | least_queue | after | node | N6 | 0.0405 |
| network | 0.6000 | least_queue | after | node | N7 | 0.0160 |
| network | 0.6000 | least_queue | after | node | N8 | 0.0014 |
| network | 0.6000 | least_queue | after | center | C1 | 0.6830 |
| network | 0.6000 | least_queue | after | center | C2 | 0.2996 |
| network | 0.6000 | least_queue | after | center | C3 | 0.0174 |
| network | 0.6000 | greedy | before | node | N1 | 0.3401 |
| network | 0.6000 | greedy | before | node | N2 | 0.3296 |
| network | 0.6000 | greedy | before | node | N4 | 0.2259 |
| network | 0.6000 | greedy | before | node | N3 | 0.0613 |
| network | 0.6000 | greedy | before | node | N7 | 0.0367 |
| network | 0.6000 | greedy | before | node | N5 | 0.0048 |
| network | 0.6000 | greedy | before | node | N6 | 0.0016 |
| network | 0.6000 | greedy | before | center | C1 | 0.7309 |
| network | 0.6000 | greedy | before | center | C2 | 0.2324 |
| network | 0.6000 | greedy | before | center | C3 | 0.0367 |
| network | 0.6000 | greedy | during | node | N4 | 0.3288 |
| network | 0.6000 | greedy | during | node | N1 | 0.2608 |
| network | 0.6000 | greedy | during | node | N2 | 0.2298 |
| network | 0.6000 | greedy | during | node | N7 | 0.1367 |
| network | 0.6000 | greedy | during | node | N5 | 0.0331 |
| network | 0.6000 | greedy | during | node | N6 | 0.0107 |
| network | 0.6000 | greedy | during | center | C1 | 0.4907 |
| network | 0.6000 | greedy | during | center | C2 | 0.3727 |
| network | 0.6000 | greedy | during | center | C3 | 0.1367 |
| network | 0.6000 | greedy | after | node | N1 | 0.3435 |
| network | 0.6000 | greedy | after | node | N2 | 0.3286 |
| network | 0.6000 | greedy | after | node | N4 | 0.2263 |
| network | 0.6000 | greedy | after | node | N3 | 0.0607 |
| network | 0.6000 | greedy | after | node | N7 | 0.0377 |
| network | 0.6000 | greedy | after | node | N5 | 0.0030 |
| network | 0.6000 | greedy | after | node | N6 | 0.0001 |
| network | 0.6000 | greedy | after | center | C1 | 0.7329 |
| network | 0.6000 | greedy | after | center | C2 | 0.2294 |
| network | 0.6000 | greedy | after | center | C3 | 0.0377 |
| network | 0.6000 | ddqn | before | node | N2 | 0.6841 |
| network | 0.6000 | ddqn | before | node | N5 | 0.3159 |
| network | 0.6000 | ddqn | before | center | C1 | 0.6841 |
| network | 0.6000 | ddqn | before | center | C2 | 0.3159 |
| network | 0.6000 | ddqn | during | node | N2 | 0.6877 |
| network | 0.6000 | ddqn | during | node | N5 | 0.3123 |
| network | 0.6000 | ddqn | during | center | C1 | 0.6877 |
| network | 0.6000 | ddqn | during | center | C2 | 0.3123 |
| network | 0.6000 | ddqn | after | node | N2 | 0.6851 |
| network | 0.6000 | ddqn | after | node | N5 | 0.3149 |
| network | 0.6000 | ddqn | after | center | C1 | 0.6851 |
| network | 0.6000 | ddqn | after | center | C2 | 0.3149 |
| network | 0.8000 | round_robin | before | node | N8 | 0.1114 |
| network | 0.8000 | round_robin | before | node | N9 | 0.1111 |
| network | 0.8000 | round_robin | before | node | N1 | 0.1111 |
| network | 0.8000 | round_robin | before | node | N2 | 0.1111 |
| network | 0.8000 | round_robin | before | node | N3 | 0.1111 |
| network | 0.8000 | round_robin | before | node | N4 | 0.1111 |
| network | 0.8000 | round_robin | before | node | N5 | 0.1111 |
| network | 0.8000 | round_robin | before | node | N6 | 0.1111 |
| network | 0.8000 | round_robin | before | node | N7 | 0.1111 |
| network | 0.8000 | round_robin | before | center | C3 | 0.3335 |
| network | 0.8000 | round_robin | before | center | C1 | 0.3332 |
| network | 0.8000 | round_robin | before | center | C2 | 0.3332 |
| network | 0.8000 | round_robin | during | node | N9 | 0.1112 |
| network | 0.8000 | round_robin | during | node | N1 | 0.1112 |
| network | 0.8000 | round_robin | during | node | N2 | 0.1112 |
| network | 0.8000 | round_robin | during | node | N3 | 0.1112 |
| network | 0.8000 | round_robin | during | node | N4 | 0.1112 |
| network | 0.8000 | round_robin | during | node | N5 | 0.1110 |
| network | 0.8000 | round_robin | during | node | N6 | 0.1110 |
| network | 0.8000 | round_robin | during | node | N7 | 0.1110 |
| network | 0.8000 | round_robin | during | node | N8 | 0.1110 |
| network | 0.8000 | round_robin | during | center | C1 | 0.3336 |
| network | 0.8000 | round_robin | during | center | C3 | 0.3332 |
| network | 0.8000 | round_robin | during | center | C2 | 0.3332 |
| network | 0.8000 | round_robin | after | node | N5 | 0.1111 |
| network | 0.8000 | round_robin | after | node | N6 | 0.1111 |
| network | 0.8000 | round_robin | after | node | N7 | 0.1111 |
| network | 0.8000 | round_robin | after | node | N8 | 0.1111 |
| network | 0.8000 | round_robin | after | node | N9 | 0.1111 |
| network | 0.8000 | round_robin | after | node | N1 | 0.1111 |
| network | 0.8000 | round_robin | after | node | N2 | 0.1111 |
| network | 0.8000 | round_robin | after | node | N3 | 0.1111 |
| network | 0.8000 | round_robin | after | node | N4 | 0.1111 |
| network | 0.8000 | round_robin | after | center | C2 | 0.3333 |
| network | 0.8000 | round_robin | after | center | C3 | 0.3333 |
| network | 0.8000 | round_robin | after | center | C1 | 0.3333 |
| network | 0.8000 | least_queue | before | node | N1 | 0.2307 |
| network | 0.8000 | least_queue | before | node | N2 | 0.2142 |
| network | 0.8000 | least_queue | before | node | N4 | 0.1807 |
| network | 0.8000 | least_queue | before | node | N3 | 0.1221 |
| network | 0.8000 | least_queue | before | node | N5 | 0.0967 |
| network | 0.8000 | least_queue | before | node | N6 | 0.0729 |
| network | 0.8000 | least_queue | before | node | N7 | 0.0577 |
| network | 0.8000 | least_queue | before | node | N8 | 0.0214 |
| network | 0.8000 | least_queue | before | node | N9 | 0.0037 |
| network | 0.8000 | least_queue | before | center | C1 | 0.5670 |
| network | 0.8000 | least_queue | before | center | C2 | 0.3503 |
| network | 0.8000 | least_queue | before | center | C3 | 0.0827 |
| network | 0.8000 | least_queue | during | node | N1 | 0.2254 |

## 8. Maximum Sustainable Load

Criterion: SLO satisfaction ≥ `0.95` and drain time ≤ `120.0` seconds, in the `combined` scenario.

| scenario | policy | maximum_sustainable_load | slo_satisfaction_threshold | max_drain_s | below_scan_min | censored_at_max_rate |
| --- | --- | --- | --- | --- | --- | --- |
| combined | ddqn | 18.0000 | 0.9500 | 120.0000 | False | False |
| combined | greedy | 108.0000 | 0.9500 | 120.0000 | False | False |
| combined | least_queue | 72.0000 | 0.9500 | 120.0000 | False | False |
| combined | round_robin | 144.0000 | 0.9500 | 120.0000 | False | False |

## 9. Observed trends

- At static 1.0 load, RR mean queue depth by GPU is {'A100': 0.0068217787598946495, 'T4': 0.6546118666432749}; this shows whether T4 nodes congest before A100 nodes.
- Greedy MSL is not higher than RR MSL.
- DDQN MSL is not higher than Greedy MSL.
- DDQN has a lower violation rate than Greedy in 0/20 scenario-load cells.

The tables above should be used to answer whether RR congests slower GPUs first, whether Greedy extends sustainable load, and whether DDQN reacts to network, slowdown, backlog, and GPU type. No outcome was forced to favor DDQN.

## 10. Anomalies and cautions

- DDQN collapsed in every formal cell (100% violation) and concentrated assignments on ['N2', 'N5'], leaving most nodes unused.
- Plausible causes to investigate next, without changing formal_v1 results: unnormalized state feature scales; one-step credit propagation with large terminal drain cost; replay dominated by poor exploratory transitions; and block-ordered scenario curriculum/catastrophic forgetting.
