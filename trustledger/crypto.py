"""Cryptographic primitives for TrustLedger.

Real ECDSA (NIST P-256 / secp256r1) signatures via the `cryptography` library,
SHA-256 hashing, and binary Merkle trees with inclusion proofs.
"""
from __future__ import annotations

import hashlib
import json
from typing import List, Tuple

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec


def sha256(data: bytes) -> bytes:
    return hashlib.sha256(data).digest()


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical(obj) -> bytes:
    """Deterministic JSON encoding used for hashing and signing."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


class KeyPair:
    """ECDSA P-256 key pair."""

    def __init__(self, private_key: ec.EllipticCurvePrivateKey | None = None):
        self._sk = private_key or ec.generate_private_key(ec.SECP256R1())
        self.public_bytes = self._sk.public_key().public_bytes(
            serialization.Encoding.X962, serialization.PublicFormat.CompressedPoint
        )
        self.public_hex = self.public_bytes.hex()

    def sign(self, message: bytes) -> bytes:
        return self._sk.sign(message, ec.ECDSA(hashes.SHA256()))


_PK_CACHE: dict = {}


def load_public(public_hex: str) -> ec.EllipticCurvePublicKey:
    pk = _PK_CACHE.get(public_hex)
    if pk is None:
        pk = ec.EllipticCurvePublicKey.from_encoded_point(
            ec.SECP256R1(), bytes.fromhex(public_hex)
        )
        _PK_CACHE[public_hex] = pk
    return pk


def verify(public_hex: str, message: bytes, signature: bytes) -> bool:
    try:
        load_public(public_hex).verify(signature, message, ec.ECDSA(hashes.SHA256()))
        return True
    except (InvalidSignature, ValueError):
        return False


# ---------------------------------------------------------------- Merkle tree
def merkle_root(leaves: List[bytes]) -> bytes:
    if not leaves:
        return sha256(b"")
    level = [sha256(b"\x00" + l) for l in leaves]  # domain-separated leaves
    while len(level) > 1:
        if len(level) % 2:
            level.append(level[-1])
        level = [sha256(b"\x01" + level[i] + level[i + 1]) for i in range(0, len(level), 2)]
    return level[0]


def merkle_proof(leaves: List[bytes], index: int) -> List[Tuple[bytes, bool]]:
    """Return a list of (sibling_hash, sibling_is_right) pairs."""
    level = [sha256(b"\x00" + l) for l in leaves]
    proof = []
    while len(level) > 1:
        if len(level) % 2:
            level.append(level[-1])
        sib = index ^ 1
        proof.append((level[sib], sib > index))
        level = [sha256(b"\x01" + level[i] + level[i + 1]) for i in range(0, len(level), 2)]
        index //= 2
    return proof


def merkle_verify(leaf: bytes, proof: List[Tuple[bytes, bool]], root: bytes) -> bool:
    h = sha256(b"\x00" + leaf)
    for sib, is_right in proof:
        h = sha256(b"\x01" + (h + sib if is_right else sib + h))
    return h == root
