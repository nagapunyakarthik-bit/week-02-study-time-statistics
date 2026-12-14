# Test report

| Case | Input | Expected behavior | Actual behavior | Result |
|---|---|---|---|---|
| T01 | study_hours independent 8-value list | mean = 2.96875000 | NumPy mean = 2.96875000 | PASS |

Note for T01: Hand check: sum is 23.75; divide by 8.

| T02 | same study_hours list | population variance = 2.38183594 | NumPy population variance = 2.38183594 | PASS |

Note for T02: Hand check uses sum of squared deviations divided by n=8.

| T03 | A=[2,-1,3], B=[4,5,2] | dot product = 9 | dot product = 9 | PASS |
| T04 | constant study vector [5,5,5,5,5,5,5,5] | standard deviation 0; correlation undefined; no divide-by-zero crash | standard deviation 0; correlation returned as None; run completed | PASS |
| T05 | replace final study-hours value 5.5 with 25.0 | mean and population variance increase; median changes less | mean 2.9688->5.4062; median 3.0000->3.0000; variance 2.3818->56.3115 | PASS |
| T06 | gradient descent rate=0.001; same w=0,b=0 | loss is finite and final loss is lower than initial loss | initial=0.50000000, after first update=0.49901113, final=0.18720891 | PASS |
| T07 | gradient descent rate=0.01; same w=0,b=0 | loss is finite and final loss is lower than initial loss | initial=0.50000000, after first update=0.49015578, final=0.00533714 | PASS |
| T08 | gradient descent rate=0.1; same w=0,b=0 | loss is finite and final loss is lower than initial loss | initial=0.50000000, after first update=0.40601000, final=0.00531578 | PASS |
| T09 | gradient descent rate 0.01, initial w=0,b=0 | first update w=0.0099467001, b=-0.0000000000 | w_after_first_update=0.0099467001; b_after_first_update=-0.0000000000 | PASS |

Note for T09: First-step values independently recomputed from the stated derivatives; floating-point round-off is compared with 1e-12 tolerance.
