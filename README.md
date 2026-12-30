# Genesis BioContext — evaluation source snapshot

**Status: bounded research/evaluation release, not a finished scientific benchmark.** This standalone repository provides a source snapshot of the verified numerical evaluation contract and exact generic missing-label mathematics audit. It is separate from the private Genesis and Aether systems. No private data, protein sequences, biological targets, trained weights, individual logits, credentials, model downloads, or production deployment are included.

## What is reproducible

- The runtime contract uses synthetic parameter fixtures generated locally. Missing context equals the sequence-only fallback exactly; experimental modes are explicitly opt-in. Malformed shapes, values, schema and digest fail closed.
- The exact generic partial-label verifier checks the closed-form lower/upper bounds for paired log loss and Brier changes against exhaustive completions (optional known positive count is an assumption, never inferred).
- The historical private development and diagnostic aggregate metrics below are reported for transparency. The public tests do **not** reproduce those empirical scores because source data and trained parameters are not distributed.

Run with Python 3.11+ and NumPy 2.x:

```bash
python -m pip install -r requirements.txt
python run_checks.py
```

Expected result: 256 synthetic fixtures, 2,758 exact intervals, 18,336 exhaustive completions; maximum absolute numerical discrepancy below 1e-11. The verifier abstains when hidden labels reverse the conclusion and baseline equality holds. Separate synthetic runtime contract tests run afterward.

## Project evidence (aggregate, historical, independently checked)

| Comparison | Baseline | Experimental measured context | Decision |
|---|---:|---:|---|
| Corrected group-disjoint development macro-AP | 0.495745 | 0.531882 | Development gate passed |
| Retrospective external HPA macro-AP | 0.410819 | 0.401265 | Failed transfer gate |
| Retrospective external OpenCell macro-AP | 0.473030 | 0.484713 | Failed uncertainty gate |

The private implementation independently replayed 15,604 logits, max numerical difference 3.55e-15; 8 malformed inputs rejected. These are engineering verification and limited diagnostic results, not demonstrated biological generalization. The sequence-only default remains because both external gates did not pass. The CellGemma GPU fit-only test was queued when this snapshot was prepared; no GPU result or training outcome is claimed.

## Method and limitations

For a paired loss difference that has the form c - dy with unknown binary label y, the sharp possible interval is [c-max(d,0), c-min(d,0)]. Sum these bounds with known observations, normalize by total weight; if an independent positive count k is actually known, the lower/upper extrema subtract the k largest/smallest weighted differences. A strict win needs a negative upper bound. This is an exact finite label-completion bound for the specified metrics, not a population inference, AP guarantee, or empirical biology claim.

The next scientific gate requires independent source-level provenance and complete/stated label semantics. Missing data are not negatives. This snapshot does not implement a new biological predictor or contain any biological data. No clinical or intervention use.

## Source provenance

- `partial_label_audit.py` is exact source from the validated generic synthetic mathematical audit; SHA-256 eaf521bb92487a103dd70f81ed015a9d34908170ce04ea559b70375bebd00f8b.
- `runtime.py` is a standalone adaptation of the verified numeric contract (original SHA-256 da5cd281711a9d5a11190b62f78dc3b715b35d1a15a8a69ceab93f9ab31721d1). Only the docstring and digest-loading interface are changed, so synthetic callers provide their own expected file digest instead of referencing a private parameter file. No trained parameters included.
- `test_runtime.py` and `run_checks.py` are release-specific synthetic tests and a temporary-directory runner.

See LICENSE for the owner's evaluation-only terms. Third-party assets are not included; NumPy retains its own license.