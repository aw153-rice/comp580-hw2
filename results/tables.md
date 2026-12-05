## live-totals

Sums of `results/<mode>/<dataset>.jsonl`. Accuracy is passed/n. Reuse passed counts reused rows the verifier accepted.

| Mode | Passed | Accuracy | Input tokens | Tool calls | Model requests | Wall (s) | Reuses | Reuse passed | Lookup (s) | Content (s) | Errors |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 395/420 | 0.940 | 51,489,169 | 4,796 | 5,178 | 4,357.3 | 0 | 0 | 0.00 | 0.00 | 0 |
| task | 386/420 | 0.919 | 46,925,366 | 3,748 | 4,023 | 3,560.8 | 121 | 121 | 1.52 | 0.00 | 0 |
| content | 385/420 | 0.917 | 66,486,037 | 5,218 | 5,568 | 4,989.2 | 0 | 0 | 0.00 | 17.96 | 0 |
| both | 388/420 | 0.924 | 49,886,678 | 3,944 | 4,221 | 3,722.3 | 121 | 121 | 1.54 | 12.36 | 0 |

## live-ratios

Mode total divided by the baseline total.

| Mode | Token ratio | Tool ratio | Request ratio | Wall ratio |
|---|---:|---:|---:|---:|
| baseline | 1.000 | 1.000 | 1.000 | 1.000 |
| task | 0.911 | 0.781 | 0.777 | 0.817 |
| content | 1.291 | 1.088 | 1.075 | 1.145 |
| both | 0.969 | 0.822 | 0.815 | 0.854 |

## live-dataset

Passed (accuracy) by dataset. The reuse columns are verifier-accepted reuses over reuses.

| Dataset | n | Baseline | Task | Content | Both | Task reuses | Both reuses |
|---|---:|---:|---:|---:|---:|---:|---:|
| tickets | 70 | 64 (0.914) | 66 (0.943) | 63 (0.900) | 63 (0.900) | 21/21 | 20/20 |
| bugs | 60 | 55 (0.917) | 49 (0.817) | 50 (0.833) | 54 (0.900) | 14/14 | 15/15 |
| docs | 60 | 56 (0.933) | 56 (0.933) | 55 (0.917) | 57 (0.950) | 17/17 | 18/18 |
| citations | 70 | 60 (0.857) | 57 (0.814) | 60 (0.857) | 63 (0.900) | 20/20 | 20/20 |
| hosts | 40 | 40 (1.000) | 40 (1.000) | 40 (1.000) | 40 (1.000) | 12/12 | 12/12 |
| configs | 40 | 40 (1.000) | 40 (1.000) | 39 (0.975) | 39 (0.975) | 12/12 | 12/12 |
| revisions | 40 | 40 (1.000) | 38 (0.950) | 38 (0.950) | 32 (0.800) | 13/13 | 12/12 |
| logs | 40 | 40 (1.000) | 40 (1.000) | 40 (1.000) | 40 (1.000) | 12/12 | 12/12 |

## token-ratio

Input tokens divided by that dataset's baseline.

| Dataset | Task | Content | Both |
|---|---:|---:|---:|
| tickets | 0.664 | 0.859 | 0.986 |
| bugs | 1.382 | 1.530 | 1.424 |
| docs | 0.586 | 1.244 | 0.885 |
| citations | 0.861 | 1.484 | 0.787 |
| hosts | 0.579 | 1.015 | 0.477 |
| configs | 0.628 | 0.977 | 0.748 |
| revisions | 0.695 | 0.862 | 0.643 |
| logs | 0.677 | 1.133 | 0.717 |

## offline-policy

Offline walk: history is indexed up front, and a task is indexed only after its reused answer verifies. `hidden/labels.json` is read after lookup. A true positive is a labelled duplicate whose reused answer passed.

| Dataset | Threshold | Reuses | Precision | Recall | TP | FP | FN | HN reused |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| tickets | 0.65 | 13/70 | 1.000 | 0.464 | 13 | 0 | 15 | 0 |
| bugs | 0.65 | 13/60 | 1.000 | 0.542 | 13 | 0 | 11 | 0 |
| docs | 0.40 | 14/60 | 1.000 | 0.583 | 14 | 0 | 10 | 0 |
| citations | 0.40 | 18/70 | 1.000 | 0.643 | 18 | 0 | 10 | 0 |
| hosts | 0.40 | 10/40 | 1.000 | 0.625 | 10 | 0 | 6 | 0 |
| configs | 0.40 | 9/40 | 1.000 | 0.562 | 9 | 0 | 7 | 0 |
| revisions | 0.40 | 9/40 | 1.000 | 0.562 | 9 | 0 | 7 | 0 |
| logs | 0.40 | 9/40 | 1.000 | 0.562 | 9 | 0 | 7 | 0 |

## threshold-sweep

The same walk at each threshold.

| Dataset | Threshold | Reuses | Precision | Recall | FP | HN reused |
|---|---:|---:|---:|---:|---:|---:|
| docs | 0.40 | 14/60 | 1.000 | 0.583 | 0 | 0 |
| docs | 0.55 | 14/60 | 1.000 | 0.583 | 0 | 0 |
| docs | 0.65 | 14/60 | 1.000 | 0.583 | 0 | 0 |
| docs | 0.80 | 10/60 | 1.000 | 0.417 | 0 | 0 |
| docs | 0.90 | 9/60 | 1.000 | 0.375 | 0 | 0 |
| tickets | 0.40 | 19/70 | 0.632 | 0.444 | 7 | 6 |
| tickets | 0.55 | 13/70 | 1.000 | 0.464 | 0 | 0 |
| tickets | 0.65 | 13/70 | 1.000 | 0.464 | 0 | 0 |
| tickets | 0.80 | 8/70 | 1.000 | 0.286 | 0 | 0 |
| tickets | 0.90 | 7/70 | 1.000 | 0.250 | 0 | 0 |

## content-stats

Character reduction from folding every scenario file in sorted order. This is the file body, not the live prompt.

| Dataset | Files | Folds | Whole | Chunk | Chained | Char reduction |
|---|---:|---:|---:|---:|---:|---:|
| hosts | 175 | 151 | 151 | 0 | 0 | 0.3596 |
| configs | 212 | 164 | 161 | 3 | 0 | 0.4586 |
| code | 283 | 139 | 139 | 0 | 0 | 0.5917 |
| threads | 710 | 357 | 0 | 357 | 0 | 0.1641 |
| revisions | 198 | 153 | 151 | 2 | 0 | 0.4415 |
| logs | 181 | 0 | 0 | 0 | 0 | 0.0000 |

## pair-stats

Estimate is the fraction of equal signature slots between a task and its labelled twin. The initial index holds history only, so a twin that is an earlier task is not in a band yet. `Dups below threshold` counts labelled duplicates whose estimate is strictly under the operating threshold.

| Dataset | Threshold | Dups | Dup indexed | Dup in band | Dup min | Dup median | Dups below threshold | HN | HN same tuple | Same tuple ≥0.40 | Same tuple ≥ threshold |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tickets | 0.65 | 28 | 20 | 13 | 0.172 | 0.766 | 7 | 14 | 8 | 8 | 0 |
| bugs | 0.65 | 24 | 17 | 13 | 0.234 | 0.855 | 8 | 12 | 0 | 0 | 0 |
| docs | 0.40 | 24 | 17 | 14 | 0.250 | 0.930 | 6 | 11 | 0 | 0 | 0 |
| citations | 0.40 | 28 | 20 | 16 | 0.125 | 1.000 | 7 | 14 | 0 | 0 | 0 |
| hosts | 0.40 | 16 | 11 | 9 | 0.055 | 0.895 | 4 | 8 | 0 | 0 | 0 |
| configs | 0.40 | 16 | 11 | 9 | 0.195 | 0.855 | 4 | 8 | 0 | 0 | 0 |
| revisions | 0.40 | 16 | 11 | 9 | 0.094 | 0.840 | 4 | 8 | 0 | 0 | 0 |
| logs | 0.40 | 16 | 11 | 10 | 0.109 | 0.855 | 4 | 8 | 0 | 0 | 0 |

## pair-examples

Highest-estimate labelled hard negative with the same validation tuple, and with a different tuple.

| Dataset | Role | Task | Twin | Estimate | Tuple equal | Twin in history index | Shares a band |
|---|---|---|---|---:|---|---|---|
| tickets | different-tuple | T-aeb269 | T-1fa375 | 0.852 | no | no | no |
| tickets | same-tuple | T-27a7f4 | H-f01546 | 0.547 | yes | yes | yes |
| bugs | different-tuple | T-fe5340 | T-90de5f | 0.953 | no | no | no |
| docs | different-tuple | T-2a0569 | H-89e51b | 0.922 | no | yes | yes |
| citations | different-tuple | T-25850c | H-cf84aa | 0.945 | no | yes | yes |
| hosts | different-tuple | T-45d76f | H-219cd0 | 0.953 | no | yes | yes |
| configs | different-tuple | T-807878 | H-20e479 | 0.852 | no | yes | yes |
| revisions | different-tuple | T-189ba2 | H-aa20ce | 0.867 | no | yes | yes |
| logs | different-tuple | T-21e398 | H-a7bde5 | 0.945 | no | yes | yes |
