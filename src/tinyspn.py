"""TinySPN-32: an educational reduced-round substitution-permutation network.

This module is deliberately designed for reproducible academic experiments on
neural differential distinguishers. It is NOT intended for deployment and is NOT
a secure cipher. It is useful because the number of rounds can be controlled and
its round function is transparent.
"""
from __future__ import annotations

import numpy as np

SBOX = np.array([0xC, 0x5, 0x6, 0xB, 0x9, 0x0, 0xA, 0xD,
                 0x3, 0xE, 0xF, 0x8, 0x4, 0x7, 0x1, 0x2], dtype=np.uint32)
PBOX = np.array([(i * 5) % 31 if i < 31 else 31 for i in range(32)], dtype=np.uint32)


def _rotl32(x: np.ndarray, r: int) -> np.ndarray:
    return ((x << r) & np.uint32(0xFFFFFFFF)) | (x >> np.uint32(32 - r))


def apply_sbox(x: np.ndarray) -> np.ndarray:
    y = np.zeros_like(x, dtype=np.uint32)
    for i in range(8):
        y |= SBOX[(x >> np.uint32(4 * i)) & np.uint32(0xF)] << np.uint32(4 * i)
    return y


def permute_bits(x: np.ndarray) -> np.ndarray:
    y = np.zeros_like(x, dtype=np.uint32)
    for i in range(32):
        y |= ((x >> np.uint32(i)) & np.uint32(1)).astype(np.uint32) << PBOX[i]
    return y


def round_keys(k: np.ndarray, rounds: int) -> list[np.ndarray]:
    keys = []
    x = k.astype(np.uint32)
    for r in range(rounds + 1):
        const = np.uint32((0x9E3779B9 * r) & 0xFFFFFFFF)
        keys.append(x ^ const)
        x = _rotl32(x, 7) ^ np.uint32(0xA5A5A5A5) ^ (x >> np.uint32(3))
    return keys


def encrypt(plaintext: np.ndarray, key: np.ndarray, rounds: int) -> np.ndarray:
    x = plaintext.astype(np.uint32)
    keys = round_keys(key, rounds)
    for r in range(rounds):
        x = x ^ keys[r]
        x = apply_sbox(x)
        x = permute_bits(x)
    return x ^ keys[rounds]


def u32_to_bits(values: np.ndarray) -> np.ndarray:
    values = values.astype(np.uint32)
    shifts = np.arange(31, -1, -1, dtype=np.uint32)
    return ((values[:, None] >> shifts) & np.uint32(1)).astype(np.float32)


def generate_pairs(n_samples: int, rounds: int, delta: int = 0x0000000F, seed: int = 0,
                   include_xor: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate a binary classification dataset for a differential distinguisher.

    Label 1: C1=E_K(P), C2=E_K(P xor delta) for independent random P and K.
    Label 0: C1 and C2 are independent random 32-bit strings.

    Returns X, y, C1, C2. X is a bit matrix containing C1, C2, and optionally C1 xor C2.
    """
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, size=n_samples, dtype=np.uint8)
    c1 = np.empty(n_samples, dtype=np.uint32)
    c2 = np.empty(n_samples, dtype=np.uint32)

    positive = y == 1
    n_pos = int(positive.sum())
    n_neg = n_samples - n_pos

    p = rng.integers(0, 2**32, size=n_pos, dtype=np.uint32)
    k = rng.integers(0, 2**32, size=n_pos, dtype=np.uint32)
    c1[positive] = encrypt(p, k, rounds)
    c2[positive] = encrypt(p ^ np.uint32(delta), k, rounds)

    c1[~positive] = rng.integers(0, 2**32, size=n_neg, dtype=np.uint32)
    c2[~positive] = rng.integers(0, 2**32, size=n_neg, dtype=np.uint32)

    features = [u32_to_bits(c1), u32_to_bits(c2)]
    if include_xor:
        features.append(u32_to_bits(c1 ^ c2))
    X = np.concatenate(features, axis=1).astype(np.float32)
    return X, y.astype(np.int64), c1, c2
