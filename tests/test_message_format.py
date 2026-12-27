"""Serialised SignedMessage and wrapped key length."""

import base64
import json
from dataclasses import replace

import pytest

from annotary import crypto, errors


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


def round_trip(message):
    return crypto.SignedMessage.from_dict(json.loads(json.dumps(message.to_dict())))


def check(message, user, authority, clock):
    return crypto.verify(message, user.certs.signing, authority.certificate,
                         authority.crl, clock)


def test_signed_round_trip_verifies(authority, alice, clock):
    """Proves a signed message survives JSON and still verifies."""
    message = crypto.sign({"note": "caf\u00e9", "n": 1}, alice.identity.signing_key)
    parsed = round_trip(message)
    assert parsed == message
    assert check(parsed, alice, authority, clock)[0] == {"note": "caf\u00e9", "n": 1}


def test_payload_bytes_are_not_reserialised():
    """Proves the exact bytes are kept, even when they are not canonical."""
    message = crypto.SignedMessage(b'{"b": 1, "a": 2}', b"s" * 64)
    assert round_trip(message).payload == message.payload


def test_modified_payload_after_round_trip_fails(authority, alice, clock):
    """Proves a payload edited in the serialised form fails verification."""
    data = crypto.sign({"amount": 1}, alice.identity.signing_key).to_dict()
    data["payload"] = b64(b'{"amount":9}')
    parsed = crypto.SignedMessage.from_dict(data)
    with pytest.raises(errors.InvalidSignatureError):
        check(parsed, alice, authority, clock)


GOOD = crypto.SignedMessage(b'{"a":1}', b"s" * 64).to_dict()
BAD = {
    "not a dict": [GOOD],
    "missing field": {k: v for k, v in GOOD.items() if k != "signature"},
    "extra field": {**GOOD, "x": 1},
    "version": {**GOOD, "version": 2},
    "version type": {**GOOD, "version": True},
    "not text": {**GOOD, "payload": 5},
    "bad base64": {**GOOD, "payload": GOOD["payload"] + "!"},
    "cut base64": {**GOOD, "signature": GOOD["signature"][:-1]},
    "empty payload": {**GOOD, "payload": ""},
    "short signature": {**GOOD, "signature": b64(b"s" * 63)},
    "long signature": {**GOOD, "signature": b64(b"s" * 65)},
}


@pytest.mark.parametrize("case", BAD)
def test_signed_from_dict_rejects_malformed(case):
    """Proves malformed input raises MalformedMessageError."""
    with pytest.raises(errors.MalformedMessageError):
        crypto.SignedMessage.from_dict(BAD[case])


@pytest.mark.parametrize("length", [383, 385, 512])
def test_wrapped_key_must_be_384_bytes(authority, alice, clock, length):
    """Proves any wrapped key that is not RSA-3072 sized is refused."""
    message = crypto.encrypt(b"x", [alice.certs.encryption], authority.certificate,
                             authority.crl, clock)
    bad = replace(message, wrapped_keys={k: b"k" * length for k in message.wrapped_keys})
    with pytest.raises(errors.MalformedMessageError):
        crypto.EncryptedMessage.from_dict(bad.to_dict())
