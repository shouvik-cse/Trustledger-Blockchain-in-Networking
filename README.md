# TrustLedger

Receipt-anchored permissioned blockchain for Sybil-resistant trust management and
authentication in software-defined IoT networks.

## Key results (150 nodes, 10 seeds)
| Scenario | TrustLedger PDR | Shared-average PDR | Honest nodes falsely isolated (TrustLedger) |
|---|---|---|---|
| Grey-hole + bad-mouthing | 0.998 | 0.072 | 0.000 |
| On-off attack | 0.991 | 0.079 | 0.000 |
| Smart liars (30% insiders) | 0.926 | 0.007 | 0.024 |
| 40 Sybil identities | 0.997 | 0.000 | 0.000 |

See `paper/main.pdf` for the full evaluation.

## Layout
```
trustledger/      core library
  crypto.py       ECDSA P-256, SHA-256, Merkle trees + proofs
  ledger.py       transactions, blocks, 2f+1 certificates, validation, receipts, auth
  consensus.py    discrete-event PBFT simulator (Byzantine leaders/backups, view change)
  trust.py        CBR reputation + baselines (shared average, local watchdog)
  netsim.py       150-node packet-level attack simulation (optionally fully on-chain)
tests/            unit tests (pytest)
experiments/      tune.py, run_all.py, make_figures.py, make_tables.py
results/          raw JSON results used in the paper
figures/          PDF/PNG figures
paper/            main.tex, refs.bib, tables.tex (auto-generated), main.pdf
```

## Reproduce
```bash
pip install -r requirements.txt
export PYTHONPATH=.
pytest -q tests
python3 experiments/tune.py            # optional: CBR hyper-parameters (seeds 100-103)
python3 experiments/run_all.py         # all experiments, evaluation seeds 0-9 (~6 min, 2 cores)
python3 experiments/make_figures.py
python3 experiments/make_tables.py
cd paper && latexmk -pdf main.tex
```
`main.tex` uses `IEEEtran` automatically when the class is installed (e.g. Overleaf),
otherwise an IEEE-like two-column fallback.
