import copy

import numpy as np
import pytest

from trustledger.crypto import KeyPair, merkle_proof, merkle_root, merkle_verify
from trustledger.ledger import Ledger, Transaction, ValidationError
from trustledger.consensus import NetParams, pbft_round


def _setup(nv=7, nd=5):
    vals = [KeyPair() for _ in range(nv)]
    L = Ledger([v.public_hex for v in vals], require_receipts=False)
    devs = [KeyPair() for _ in range(nd)]
    txs = []
    for i, d in enumerate(devs):
        tx = Transaction.make("REGISTER", {"device_id": f"d{i}", "device_pub": d.public_hex, "hw": "x"}, vals[0])
        for v in vals[: L.f + 1]:
            tx.endorse(v)
        txs.append(tx)
    b = L.build_block(txs, vals[0])
    Ledger.certify(b, vals[: 2 * L.f + 1])
    L.append(b)
    return vals, L, devs


def test_merkle():
    leaves = [bytes([i]) * 10 for i in range(13)]
    r = merkle_root(leaves)
    for i in range(13):
        assert merkle_verify(leaves[i], merkle_proof(leaves, i), r)
    assert not merkle_verify(b"evil", merkle_proof(leaves, 3), r)


def test_registration_and_auth():
    vals, L, devs = _setup()
    ch = b"nonce-123"
    assert L.authenticate("d2", ch, devs[2].sign(ch))
    assert not L.authenticate("d2", ch, devs[3].sign(ch))
    assert not L.authenticate("ghost", ch, devs[2].sign(ch))


def test_sybil_registration_rejected():
    vals, L, devs = _setup()
    rogue = KeyPair()
    tx = Transaction.make("REGISTER", {"device_id": "sybil", "device_pub": rogue.public_hex, "hw": "f"}, vals[-1])
    tx.endorse(vals[-1])                      # only the compromised validator
    with pytest.raises(ValidationError):
        L.validate_tx(tx)


def test_certificate_quorum():
    vals, L, devs = _setup()
    tx = Transaction.make("THREAT", {"indicator": "10.0.0.66", "action": "drop"}, vals[1])
    b = L.build_block([tx], vals[1])
    Ledger.certify(b, vals[: 2 * L.f])         # one short
    with pytest.raises(ValidationError):
        L.append(b)
    Ledger.certify(b, vals[: 2 * L.f + 1])
    L.append(b)
    assert L.threats["10.0.0.66"] == "drop"


def test_tamper_detected():
    vals, L, devs = _setup()
    for e in range(3):
        tx = Transaction.make("REPORT", {"reporter": "d0", "epoch": e, "obs": {"1": [3, 0]}}, devs[0])
        b = L.build_block([tx], vals[0])
        Ledger.certify(b, vals[:5])
        L.append(b)
    assert L.verify_chain() == (True, None)
    L.chain[2].txs[0].payload["obs"]["1"] = [0, 3]   # rewrite history
    ok, idx = L.verify_chain()
    assert not ok and idx == 2


def test_unregistered_report_rejected():
    vals, L, devs = _setup()
    out = KeyPair()
    tx = Transaction.make("REPORT", {"reporter": "d0", "epoch": 0, "obs": {}}, out)
    with pytest.raises(ValidationError):
        L.validate_tx(tx)


def test_pbft_safety_threshold():
    rng = np.random.default_rng(1)
    p = NetParams()
    n = 7  # f = 2
    ok = pbft_round(n, 10, 300, p, rng, {5: "silent", 6: "silent"})
    assert ok.committed
    bad = pbft_round(n, 10, 300, p, rng, {4: "silent", 5: "silent", 6: "silent"})
    assert not bad.committed
    vc = pbft_round(n, 10, 300, p, rng, {0: "equivocate"})
    assert vc.committed and vc.view_changes == 1


def test_receipt_anchored_reports():
    from trustledger.ledger import receipt_msg
    vals = [KeyPair() for _ in range(4)]
    L = Ledger([v.public_hex for v in vals], require_receipts=True)
    devs = [KeyPair() for _ in range(3)]
    txs = []
    for i, d in enumerate(devs):
        tx = Transaction.make("REGISTER", {"device_id": f"d{i}", "device_pub": d.public_hex, "hw": "x"}, vals[0])
        for v in vals[: L.f + 1]:
            tx.endorse(v)
        txs.append(tx)
    b = L.build_block(txs, vals[0]); Ledger.certify(b, vals[:3]); L.append(b)
    sig = devs[1].sign(receipt_msg("d0", "d1", 0, 4)).hex()
    good = Transaction.make("REPORT", {"reporter": "d0", "epoch": 0, "obs": {"1": [3, 1]}, "rcpt": {"1": [4, sig]}}, devs[0])
    L.validate_tx(good)
    inflated = Transaction.make("REPORT", {"reporter": "d0", "epoch": 0, "obs": {"1": [0, 9]}, "rcpt": {"1": [4, sig]}}, devs[0])
    with pytest.raises(ValidationError):
        L.validate_tx(inflated)
    forged = devs[0].sign(receipt_msg("d0", "d2", 0, 9)).hex()   # reporter signs for victim
    fake = Transaction.make("REPORT", {"reporter": "d0", "epoch": 0, "obs": {"2": [0, 9]}, "rcpt": {"2": [9, forged]}}, devs[0])
    with pytest.raises(ValidationError):
        L.validate_tx(fake)
    norcpt = Transaction.make("REPORT", {"reporter": "d0", "epoch": 0, "obs": {"2": [0, 1]}}, devs[0])
    with pytest.raises(ValidationError):
        L.validate_tx(norcpt)
