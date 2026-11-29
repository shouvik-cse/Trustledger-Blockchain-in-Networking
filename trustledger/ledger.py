"""Permissioned ledger: transactions, blocks, commit certificates and state.

Transaction types
-----------------
REGISTER  bind a device identity to an ECDSA public key. Must carry endorsements
          from at least f+1 distinct validators (so a single compromised gateway
          cannot mint Sybil identities).
REVOKE    revoke a device identity; f+1 validator endorsements.
REPORT    signed behavioural observations ({target: [success, fail]}) issued by a
          registered, non-revoked device for one epoch.
THREAT    threat-intelligence indicator (e.g. blacklist an address / flow rule),
          signed by a validator.

A block is committed only with a certificate of >= 2f+1 validator signatures
over its header hash (the PBFT commit quorum).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .crypto import KeyPair, canonical, merkle_root, sha256_hex, verify

TX_TYPES = {"REGISTER", "REVOKE", "REPORT", "THREAT"}


@dataclass
class Transaction:
    type: str
    payload: dict
    sender: str                      # public key hex of signer (device or validator)
    timestamp: float
    signature: bytes = b""
    endorsements: List[Tuple[str, bytes]] = field(default_factory=list)

    def body(self) -> bytes:
        return canonical({"type": self.type, "payload": self.payload,
                          "sender": self.sender, "ts": self.timestamp})

    @property
    def tx_id(self) -> str:
        return sha256_hex(self.body())

    def leaf(self) -> bytes:
        return self.body() + self.signature

    def size_bytes(self) -> int:
        return len(self.body()) + len(self.signature) + sum(
            len(p) // 2 + len(s) for p, s in self.endorsements)

    @staticmethod
    def make(kind: str, payload: dict, signer: KeyPair, ts: Optional[float] = None):
        tx = Transaction(kind, payload, signer.public_hex, ts if ts is not None else time.time())
        tx.signature = signer.sign(tx.body())
        return tx

    def endorse(self, validator: KeyPair):
        self.endorsements.append((validator.public_hex, validator.sign(canonical(self.payload))))


@dataclass
class Block:
    index: int
    prev_hash: str
    merkle: str
    timestamp: float
    proposer: str
    txs: List[Transaction]
    certificate: List[Tuple[str, bytes]] = field(default_factory=list)

    def header(self) -> bytes:
        return canonical({"i": self.index, "prev": self.prev_hash, "mr": self.merkle,
                          "ts": self.timestamp, "prop": self.proposer, "n": len(self.txs)})

    @property
    def hash(self) -> str:
        return sha256_hex(self.header())

    def size_bytes(self) -> int:
        return len(self.header()) + sum(t.size_bytes() for t in self.txs) + sum(
            len(p) // 2 + len(s) for p, s in self.certificate)


class ValidationError(Exception):
    pass


def receipt_msg(sender_id: str, receiver_id: str, epoch: int, count: int) -> bytes:
    """Message a receiver signs to acknowledge `count` packets handed over in `epoch`."""
    return canonical({"from": sender_id, "to": receiver_id, "ep": epoch, "n": count})


class Ledger:
    def __init__(self, validator_pubs: List[str], require_receipts: bool = True):
        self.require_receipts = require_receipts
        self.validators = list(validator_pubs)
        self.n = len(self.validators)
        self.f = (self.n - 1) // 3
        self.chain: List[Block] = []
        # world state
        self.devices: Dict[str, dict] = {}         # device_id -> {pub, active}
        self.pub_to_id: Dict[str, str] = {}
        self.reports: List[Tuple[str, int, dict]] = []  # (reporter_id, epoch, obs)
        self.threats: Dict[str, str] = {}
        self._genesis()

    # ------------------------------------------------------------- building
    def _genesis(self):
        g = Block(0, "0" * 64, merkle_root([]).hex(), 0.0, "genesis", [])
        self.chain.append(g)

    @property
    def head(self) -> Block:
        return self.chain[-1]

    def build_block(self, txs: List[Transaction], proposer: KeyPair, ts=None) -> Block:
        mr = merkle_root([t.leaf() for t in txs]).hex()
        return Block(len(self.chain), self.head.hash, mr,
                     ts if ts is not None else time.time(), proposer.public_hex, txs)

    @staticmethod
    def certify(block: Block, signers: List[KeyPair]):
        h = block.hash.encode()
        block.certificate = [(v.public_hex, v.sign(h)) for v in signers]

    # ----------------------------------------------------------- validation
    def _quorum(self, sigs: List[Tuple[str, bytes]], msg: bytes, need: int) -> bool:
        ok = set()
        for pub, sig in sigs:
            if pub in self.validators and pub not in ok and verify(pub, msg, sig):
                ok.add(pub)
        return len(ok) >= need

    def validate_tx(self, tx: Transaction, pending_state: Optional[dict] = None) -> None:
        if tx.type not in TX_TYPES:
            raise ValidationError("unknown type")
        if not verify(tx.sender, tx.body(), tx.signature):
            raise ValidationError("bad signature")
        devices = pending_state if pending_state is not None else self.devices
        p = tx.payload
        if tx.type == "REGISTER":
            if tx.sender not in self.validators:
                raise ValidationError("REGISTER must be submitted by a validator")
            if not self._quorum(tx.endorsements, canonical(p), self.f + 1):
                raise ValidationError("insufficient endorsements (Sybil guard)")
            if p["device_id"] in devices:
                raise ValidationError("duplicate identity")
        elif tx.type == "REVOKE":
            if not self._quorum(tx.endorsements, canonical(p), self.f + 1):
                raise ValidationError("insufficient endorsements for revoke")
            if p["device_id"] not in devices:
                raise ValidationError("unknown device")
        elif tx.type == "REPORT":
            rid = self.pub_to_id.get(tx.sender)
            if rid is None or rid != p.get("reporter"):
                raise ValidationError("reporter not registered")
            if not devices[rid]["active"]:
                raise ValidationError("reporter revoked")
            if self.require_receipts:
                rc = p.get("rcpt", {})
                for t, (s, fl) in p["obs"].items():
                    if t not in rc:
                        raise ValidationError("observation without handoff receipt")
                    cnt, sig_hex = rc[t]
                    tdev = devices.get(f"d{t}")
                    if tdev is None or s + fl > cnt + 1e-9:
                        raise ValidationError("report exceeds receipted interactions")
                    msg = receipt_msg(rid, f"d{t}", p["epoch"], cnt)
                    if not verify(tdev["pub"], msg, bytes.fromhex(sig_hex)):
                        raise ValidationError("forged receipt")
        elif tx.type == "THREAT":
            if tx.sender not in self.validators:
                raise ValidationError("THREAT must be issued by a validator")

    def validate_block(self, b: Block) -> None:
        if b.index != len(self.chain):
            raise ValidationError("bad index")
        if b.prev_hash != self.head.hash:
            raise ValidationError("bad prev hash")
        if merkle_root([t.leaf() for t in b.txs]).hex() != b.merkle:
            raise ValidationError("bad merkle root")
        if b.proposer not in self.validators:
            raise ValidationError("proposer not a validator")
        if not self._quorum(b.certificate, b.hash.encode(), 2 * self.f + 1):
            raise ValidationError("commit certificate below 2f+1")
        seen = set()
        for t in b.txs:
            if t.tx_id in seen:
                raise ValidationError("duplicate tx")
            seen.add(t.tx_id)
            self.validate_tx(t)

    def append(self, b: Block) -> None:
        self.validate_block(b)
        for t in b.txs:
            self._apply(t)
        self.chain.append(b)

    def _apply(self, t: Transaction):
        p = t.payload
        if t.type == "REGISTER":
            self.devices[p["device_id"]] = {"pub": p["device_pub"], "active": True}
            self.pub_to_id[p["device_pub"]] = p["device_id"]
        elif t.type == "REVOKE":
            self.devices[p["device_id"]]["active"] = False
        elif t.type == "REPORT":
            self.reports.append((p["reporter"], p["epoch"], p["obs"]))
        elif t.type == "THREAT":
            self.threats[p["indicator"]] = p["action"]

    # --------------------------------------------------------------- audit
    def verify_chain(self) -> Tuple[bool, Optional[int]]:
        """Re-verify every link, Merkle root and certificate. Returns (ok, first_bad_index)."""
        for i in range(1, len(self.chain)):
            b, prev = self.chain[i], self.chain[i - 1]
            if b.prev_hash != prev.hash:
                return False, i
            if merkle_root([t.leaf() for t in b.txs]).hex() != b.merkle:
                return False, i
            if not self._quorum(b.certificate, b.hash.encode(), 2 * self.f + 1):
                return False, i
            for t in b.txs:
                if not verify(t.sender, t.body(), t.signature):
                    return False, i
        return True, None

    # -------------------------------------------------------- authentication
    def authenticate(self, device_id: str, challenge: bytes, response: bytes) -> bool:
        """Challenge-response device authentication against the local replica."""
        d = self.devices.get(device_id)
        if d is None or not d["active"]:
            return False
        return verify(d["pub"], challenge, response)
