"""Private key storage, configuration and renewal."""

import base64
import json
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import serialization

from annotary import crypto, errors, keys
from annotary.config import load_config
from conftest import FAST_SCRYPT, PASSPHRASE


def private_der(key):
    return key.private_bytes(serialization.Encoding.DER,
                             serialization.PrivateFormat.PKCS8,
                             serialization.NoEncryption())


def test_identity_round_trip_without_plaintext(tmp_path):
    """Proves key files reload correctly and hold no plaintext key material."""
    identity = keys.generate_identity()
    keys.save_identity(identity, tmp_path, PASSPHRASE, FAST_SCRYPT)
    loaded = keys.load_identity(tmp_path, PASSPHRASE)
    for name, key in (("signing.key", identity.signing_key),
                      ("encryption.key", identity.encryption_key)):
        text = (tmp_path / name).read_bytes()
        decoded = base64.b64decode(json.loads(text)["ciphertext"])
        der = private_der(key)
        assert b"PRIVATE KEY" not in text and PASSPHRASE.encode() not in text
        assert der not in text and der not in decoded
        assert base64.b64encode(der) not in text
        # Also look for the secret values inside the DER wrapper.
        if name == "signing.key":
            secret = key.private_bytes_raw()
        else:
            p = key.private_numbers().p
            secret = p.to_bytes((p.bit_length() + 7) // 8, "big")
        assert secret not in text and secret not in decoded
    assert private_der(loaded.signing_key) == private_der(identity.signing_key)
    assert private_der(loaded.encryption_key) == private_der(identity.encryption_key)


def test_wrong_passphrase_and_tampering_fail(tmp_path):
    """Proves a wrong passphrase or an edited file never yields a key."""
    path = tmp_path / "signing.key"
    keys.save_private_key(keys.generate_identity().signing_key, path,
                          PASSPHRASE, FAST_SCRYPT)
    with pytest.raises(errors.KeyDecryptionError):
        keys.load_private_key(path, "wrong")
    document = json.loads(path.read_text())
    path.write_text(json.dumps({**document, "version": 2}))
    with pytest.raises(errors.KeyDecryptionError):
        keys.load_private_key(path, PASSPHRASE)
    path.write_text(json.dumps({**document, "n": 2**30}))
    with pytest.raises(errors.KeyStoreError):
        keys.load_private_key(path, PASSPHRASE)


def test_existing_key_is_not_overwritten(tmp_path):
    """Proves saving cannot silently destroy an existing private key."""
    key = keys.generate_identity().signing_key
    keys.save_private_key(key, tmp_path / "k", PASSPHRASE, FAST_SCRYPT)
    with pytest.raises(FileExistsError):
        keys.save_private_key(key, tmp_path / "k", PASSPHRASE, FAST_SCRYPT)


def test_shipped_config_is_valid():
    """Proves the real config.toml loads with the documented scrypt cost."""
    config = load_config(Path(__file__).parent.parent / "config.toml")
    assert (config.scrypt.n, config.scrypt.r, config.scrypt.p) == (2**17, 8, 1)


def test_renewal(tmp_path, authority, alice, clock):
    """Proves renewal yields valid new keys and revokes both old certificates."""
    old_signed = crypto.sign({"v": 1}, alice.identity.signing_key)
    identity, new = authority.renew(alice.certs, tmp_path / "new", PASSPHRASE)
    signed = crypto.sign({"v": 2}, identity.signing_key)
    assert crypto.verify(signed, new.signing, authority.certificate,
                         authority.crl, clock)[0] == {"v": 2}
    crypto.encrypt(b"x", [new.encryption], authority.certificate, authority.crl, clock)
    with pytest.raises(errors.CertificateRevokedError):
        crypto.verify(old_signed, alice.certs.signing, authority.certificate,
                      authority.crl, clock)
    for cert in (alice.certs.signing, alice.certs.encryption):
        assert authority.crl.get_revoked_certificate_by_serial_number(cert.serial_number)
    with pytest.raises(errors.CertificateRevokedError):
        authority.renew(alice.certs, tmp_path / "again", PASSPHRASE)
    assert keys.load_identity(tmp_path / "new", PASSPHRASE)
