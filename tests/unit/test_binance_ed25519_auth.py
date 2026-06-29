from __future__ import annotations

import base64

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import (
    Encoding,
    NoEncryption,
    PrivateFormat,
    PublicFormat,
)

from quantbot.adapters.binance_public.ed25519_auth import (
    canonical_query,
    load_ed25519_private_key,
    sign_params,
    sign_payload,
)


def test_ed25519_signature_matches_public_key_verification() -> None:
    private_key = Ed25519PrivateKey.generate()
    payload = "symbol=BTCUSDT&timestamp=1668481559918&recvWindow=5000"

    signature = sign_payload(payload, private_key)

    private_key.public_key().verify(base64.b64decode(signature), payload.encode("ASCII"))


def test_loads_openssh_private_key_and_signs_params(tmp_path) -> None:
    private_key = Ed25519PrivateKey.generate()
    key_path = tmp_path / "binance_ed25519"
    key_path.write_bytes(
        private_key.private_bytes(
            encoding=Encoding.PEM,
            format=PrivateFormat.OpenSSH,
            encryption_algorithm=NoEncryption(),
        )
    )
    public_key = private_key.public_key()
    params = {
        "symbol": "BTCUSDT",
        "timestamp": 1668481559918,
        "recvWindow": 5000,
    }

    loaded = load_ed25519_private_key(key_path)
    signature = sign_params(params, key_path)

    public_key.verify(base64.b64decode(signature), canonical_query(params).encode("ASCII"))
    assert loaded.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw) == public_key.public_bytes(
        Encoding.Raw,
        PublicFormat.Raw,
    )
