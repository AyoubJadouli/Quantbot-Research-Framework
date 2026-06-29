from __future__ import annotations

import base64
from pathlib import Path
from typing import Mapping
from urllib.parse import urlencode

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import load_pem_private_key, load_ssh_private_key


def canonical_query(params: Mapping[str, object]) -> str:
    return urlencode([(key, str(value)) for key, value in params.items()], encoding="UTF-8")


def load_ed25519_private_key(path: str | Path, passphrase: bytes | None = None) -> Ed25519PrivateKey:
    raw = Path(path).expanduser().read_bytes()
    loader = load_ssh_private_key if raw.startswith(b"-----BEGIN OPENSSH") else load_pem_private_key
    private_key = loader(raw, **{"password": passphrase})
    if not isinstance(private_key, Ed25519PrivateKey):
        raise ValueError("Binance Ed25519 authentication requires an Ed25519 private key")
    return private_key


def sign_payload(payload: str, private_key: Ed25519PrivateKey) -> str:
    signature = private_key.sign(payload.encode("ASCII"))
    return base64.b64encode(signature).decode("ASCII")


def sign_params(params: Mapping[str, object], private_key_path: str | Path) -> str:
    return sign_payload(canonical_query(params), load_ed25519_private_key(private_key_path))
