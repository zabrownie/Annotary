"""Canonical JSON, Ed25519 signatures and hybrid encryption."""

import base64
import json
import os
import re
from dataclasses import dataclass

from cryptography import x509
from cryptography.exceptions import InvalidSignature, InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ed25519, padding, rsa
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from .ca import Clock, Purpose, utc_now, verify_certificate
from .errors import (DecryptionError, InvalidSignatureError,
                     MalformedMessageError, NonCanonicalPayloadError,
                     NotARecipientError)


@dataclass(frozen=True)
class SignedMessage:
    payload: bytes  # the exact canonical bytes that were signed
    signature: bytes

    def to_dict(self) -> dict:
        """JSON-ready form. The payload is carried as is, never re-encoded."""
        return {"version": 1, "payload": _b64(self.payload),
                "signature": _b64(self.signature)}

    @classmethod
    def from_dict(cls, data) -> "SignedMessage":
        """Strictly parse untrusted input. Authenticity is checked by verify."""
        fields = {"version", "payload", "signature"}
        if not isinstance(data, dict) or set(data) != fields:
            raise MalformedMessageError("wrong or missing fields")
        if type(data["version"]) is not int or data["version"] != 1:
            raise MalformedMessageError("unsupported version")
        payload = _unb64(data["payload"])
        signature = _unb64(data["signature"])
        if not payload:
            raise MalformedMessageError("payload is empty")
        if len(signature) != 64:  # Ed25519 signature size
            raise MalformedMessageError("signature must be 64 bytes")
        return cls(payload, signature)


@dataclass(frozen=True)
class EncryptedMessage:
    nonce: bytes
    ciphertext: bytes  # includes the 16-byte GCM tag
    wrapped_keys: dict[str, bytes]  # recipient certificate serial (hex) -> key

    def to_dict(self) -> dict:
        """JSON-ready form: byte fields become base64 text."""
        return {"version": 1, "nonce": _b64(self.nonce),
                "ciphertext": _b64(self.ciphertext),
                "wrapped_keys": {k: _b64(v) for k, v in self.wrapped_keys.items()}}

    @classmethod
    def from_dict(cls, data) -> "EncryptedMessage":
        """Strictly parse untrusted input. Authenticity is checked by decrypt."""
        fields = {"version", "nonce", "ciphertext", "wrapped_keys"}
        if not isinstance(data, dict) or set(data) != fields:
            raise MalformedMessageError("wrong or missing fields")
        if type(data["version"]) is not int or data["version"] != 1:
            raise MalformedMessageError("unsupported version")
        nonce = _unb64(data["nonce"])
        ciphertext = _unb64(data["ciphertext"])
        if len(nonce) != 12:
            raise MalformedMessageError("nonce must be 12 bytes")
        if len(ciphertext) < 16:
            raise MalformedMessageError("ciphertext is shorter than a GCM tag")
        wrapped = data["wrapped_keys"]
        if not isinstance(wrapped, dict) or not wrapped:
            raise MalformedMessageError("no wrapped keys")
        if not all(isinstance(k, str) and re.fullmatch("[0-9a-f]{1,40}", k)
                   for k in wrapped):
            raise MalformedMessageError("bad recipient identifier")
        keys = {k: _unb64(v) for k, v in wrapped.items()}
        if any(len(v) != 384 for v in keys.values()):  # RSA-3072 output size
            raise MalformedMessageError("wrapped key must be 384 bytes")
        return cls(nonce, ciphertext, keys)


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _unb64(text) -> bytes:
    if not isinstance(text, str):
        raise MalformedMessageError("expected base64 text")
    try:
        return base64.b64decode(text, validate=True)
    except ValueError:
        raise MalformedMessageError("invalid base64") from None


def canonical_json(value) -> bytes:
    """Sorted keys, no whitespace, UTF-8. Floats are not allowed.

    Float formatting differs between languages, so send decimals as integers
    in a smaller unit or as strings. This is not full RFC 8785 (JCS).
    """
    try:
        _check_types(value)
        return json.dumps(value, sort_keys=True, separators=(",", ":"),
                          ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError, RecursionError) as exc:
        raise NonCanonicalPayloadError("value has no canonical form") from exc


def _check_types(value) -> None:
    """Refuse floats, and keys that json.dumps would silently turn into text."""
    if isinstance(value, float):
        raise NonCanonicalPayloadError("floats are not allowed")
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise TypeError("object keys must be strings")
        value = list(value.values())
    if isinstance(value, (list, tuple)):
        for item in value:
            _check_types(item)


def sign(value, key: ed25519.Ed25519PrivateKey) -> SignedMessage:
    payload = canonical_json(value)
    return SignedMessage(payload, key.sign(payload))


def verify(message: SignedMessage, signer: x509.Certificate,
           ca_cert: x509.Certificate, crl: x509.CertificateRevocationList,
           clock: Clock = utc_now):
    """Return (value, common name, role), or raise a VerificationError.

    The certificate must be valid at verification time. A valid signature does
    not mean the role is authorised: the caller must check the returned role.
    """
    common_name, role = verify_certificate(signer, ca_cert, crl,
                                           Purpose.SIGNING, clock)
    try:
        signer.public_key().verify(message.signature, message.payload)
    except (InvalidSignature, TypeError):
        raise InvalidSignatureError("signature verification failed") from None
    # Parse only after authentication. Re-encoding also rejects duplicate keys.
    try:
        value = json.loads(message.payload.decode("utf-8"))
    except (ValueError, RecursionError):
        raise NonCanonicalPayloadError("payload is not JSON") from None
    if canonical_json(value) != message.payload:
        raise NonCanonicalPayloadError("payload is not canonical JSON")
    return value, common_name, role


def _oaep() -> padding.OAEP:
    return padding.OAEP(mgf=padding.MGF1(hashes.SHA256()),
                        algorithm=hashes.SHA256(), label=None)


def _recipient_id(cert: x509.Certificate) -> str:
    return format(cert.serial_number, "x")


def _associated_data(recipient_ids) -> bytes:
    """Bind format version and recipient list to the ciphertext."""
    return canonical_json({"v": 1, "recipients": sorted(recipient_ids)})


def encrypt(plaintext: bytes, recipients: list[x509.Certificate],
            ca_cert: x509.Certificate, crl: x509.CertificateRevocationList,
            clock: Clock = utc_now) -> EncryptedMessage:
    """Encrypt once and wrap the key for each verified recipient.

    This gives confidentiality and integrity, NOT proof of who sent it:
    anyone with the public certificates can encrypt. Sign for authorship.
    """
    if not recipients:
        raise ValueError("at least one recipient is required")
    for cert in recipients:  # one bad recipient aborts the whole operation
        verify_certificate(cert, ca_cert, crl, Purpose.ENCRYPTION, clock)
    # A fresh key and nonce per message rules out GCM nonce reuse.
    key, nonce = AESGCM.generate_key(bit_length=256), os.urandom(12)
    wrapped = {_recipient_id(c): c.public_key().encrypt(key, _oaep())
               for c in recipients}
    ciphertext = AESGCM(key).encrypt(nonce, plaintext, _associated_data(wrapped))
    return EncryptedMessage(nonce, ciphertext, wrapped)


def decrypt(message: EncryptedMessage, recipient: x509.Certificate,
            key: rsa.RSAPrivateKey) -> bytes:
    """Return the whole authenticated plaintext or raise; never part of it.

    Revocation is deliberately not checked, so owners can still read old data.
    """
    wrapped = message.wrapped_keys.get(_recipient_id(recipient))
    if wrapped is None:
        raise NotARecipientError("not a recipient of this message")
    try:
        content_key = key.decrypt(wrapped, _oaep())
        if len(content_key) != 32 or len(message.nonce) != 12:
            raise DecryptionError("decryption failed")
        return AESGCM(content_key).decrypt(
            message.nonce, message.ciphertext,
            _associated_data(message.wrapped_keys))
    except (ValueError, TypeError, InvalidTag, NonCanonicalPayloadError):
        raise DecryptionError("decryption failed") from None