# Numerical acceptance for explicit Tensor Core attention

The provisional contract was frozen at Golden c9bc11fe82a4c79399ff9bcf159f8f59522512b8 before fresh evaluation. It applies to identical-input gated attention outputs on all ten full layers, with 45,280 genuine heads over 2,830 query rows from four new prompts. It applies separately to each synthetic seed 55173, 90571 and 129403. It supplements the older exact diagnostic. Upstream quality and strict-reference gates remain intact.

| Statistic | Gate | Genuine result |
|---|---:|---:|
| Median cosine, head and query | ≥ .999999 | 1 |
| Head cosine, 0.1st percentile | ≥ .999995 | .999999741 |
| Minimum head cosine | ≥ .9999 | .999903889 |
| Minimum query cosine | ≥ .99999 | .999994566 |
| Maximum head relative L2 | ≤ .02 | .013988 |
| Maximum query relative L2 | ≤ .005 | .003302 |
| Invalid selection, mask, zero or nonfinite observations | 0 | 0 |

All three independent synthetic seeds passed. A reference norm at or below 1e-12 requires absolute L2 error at or below 1e-12. Preserve exact zero. Omit these cases from relative and angular statistics and count them separately. Each seed included 16 zero heads and 16 near-zero heads. The protocol pools genuine heads. The secondary arithmetic layer 15 diagnostic has P0.1 of .999993904, below the threshold if independently applied to that cell. The worst real head was retrieval layer 35, position 82, head 5. Maximum absolute error was .0078125, and maximum norm drift was .009945 per head and .002449 per query.

The FP64 oracle used 1,920 sampled heads. Mean absolute errors were .000461581 for SIMT and .000461719 for MMA. Minimum cosine to that oracle was .999801493 for both. The contract is relative to ordered SIMT. Real prompts were short enough to include all causal groups. Supplied synthetic sparse IDs and historical high-position tests add coverage but cannot establish full long-context quality. The strict comparison recorded 3,376 changed values on fresh data. The separate historical comparison still has 42,173 changes in 34,603,008 values.

## Connected effects

Both backends scored 2/4 on the frozen exact-answer tasks. Arithmetic and retrieval passed. The Spanish answer was correct apart from capitalization. Both missed the Python result 14. Reference answered 48 and tensor formatted 23 in bold. The first Python logit cosine was .720466 and first-step KL divergence was 3.12653. The correct first digit moved from rank three to rank two while its probability decreased. Conditioned on the correct first digit, both picked the correct next digit. On all 13 teacher tokens, including EOS, mean NLL was 1.229433 versus 1.175372 and mean forward KL was .267901. Of 11,320 routing rows, 4,519 expert sets changed. Rankings on diverging trajectories can differ even with a shared exact selector.

**GO for explicit development use. NO-GO for automatic selection and public release.** Four short tasks cannot establish general quality parity. Further review is needed for code formatting, route sensitivity and upstream BF16 fidelity. The paired Golden report includes every task, seed, layer, diagnostic, input digest and replay command under docs/workspace and evidence/wave55/tensor. No threshold was relaxed after evaluation.
