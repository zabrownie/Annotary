"""Stage 1.5: one or more tests for every fix."""

import base64
import json
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from annotary import ca, crypto, errors, keys
from annotary.config import load_config
from conftest import FAST_SCRYPT, PASSPHRASE, make_config, make_user


def make_cert(subject, issuer, public_key, signer, clock, is_ca=True,
              cert_sign=True, days=30):
    """Hand-build certificates that the CA class would never issue."""
    usage = dict.fromkeys(
        ("digital_signature", "content_commitment", "key_encipherment",
         "data_encipherment", "key_agreement", "key_cert_sign", "crl_sign",
         "encipher_only", "decipher_only"), False)
    usage.update(key_cert_sign=cert_sign, digital_signature=not cert_sign)
    return (x509.CertificateBuilder().subject_name(subject).issuer_name(issuer)
            .public_key(public_key).serial_number(x509.random_serial_number())
            .not_valid_before(clock()).not_valid_after(clock() + timedelta(days=days))
            .add_extension(x509.BasicConstraints(is_ca, None), critical=True)
            .add_extension(x509.KeyUsage(**usage), critical=True)
            .sign(signer, None))


def anchor_for(authority, clock, signer=None, **options):
    """A variant anchor with the real CA name and key, so leaves still match."""
    real = authority.certificate
    return make_cert(real.subject, real.subject, real.public_key(),
                     signer or authority._key, clock, **options)


def verify_with(anchor, user, authority, clock):
    return ca.verify_certificate(user.certs.signing, anchor, authority.crl,
                                 ca.Purpose.SIGNING, clock)


def forge_crl(authority):
    """Corrupt the signature of the CRL on disk."""
    der = authority.crl.public_bytes(serialization.Encoding.DER)
    bad = x509.load_der_x509_crl(der[:-1] + bytes([der[-1] ^ 1]))
    (authority.config.ca_dir / "ca.crl").write_bytes(
        bad.public_bytes(serialization.Encoding.PEM))


def fail_on(monkeypatch, filename):
    """Simulate a disk failure when the named file is replaced."""
    real = keys.replace_file

    def broken(path, data):
        if path.name == filename:
            raise OSError("disk full")
        real(path, data)

    monkeypatch.setattr(keys, "replace_file", broken)


def assert_still_usable(authority, user, clock):
    signed = crypto.sign({"ok": True}, user.identity.signing_key)
    crypto.verify(signed, user.certs.signing, authority.certificate,
                  authority.crl, clock)
    crypto.encrypt(b"x", [user.certs.encryption], authority.certificate,
                   authority.crl, clock)


# 1. renew
def test_renew_saves_new_identity(tmp_path, authority, alice, clock):
    """Proves renewal writes the new keys and matching certificates to disk."""
    identity, new = authority.renew(alice.certs, tmp_path / "new", PASSPHRASE)
    for name, cert in (("signing.crt", new.signing), ("encryption.crt", new.encryption)):
        saved = x509.load_pem_x509_certificate((tmp_path / "new" / name).read_bytes())
        assert saved == cert
    loaded = keys.load_identity(tmp_path / "new", PASSPHRASE)
    assert loaded.signing_key.public_key() == new.signing.public_key()


@pytest.mark.parametrize("filename", ["issued.json", "ca.crl"])
def test_failed_renew_keeps_old_identity(tmp_path, authority, alice, clock,
                                         monkeypatch, filename):
    """Proves a write failure leaves the old identity valid and no new files."""
    fail_on(monkeypatch, filename)
    with pytest.raises(OSError):
        authority.renew(alice.certs, tmp_path / "new", PASSPHRASE)
    monkeypatch.undo()
    assert not (tmp_path / "new").exists() and not list(tmp_path.glob(".tmp-*"))
    reloaded = ca.CertificateAuthority.load(authority.config, PASSPHRASE, clock)
    assert list(reloaded.crl) == [] and list(authority.crl) == []
    assert_still_usable(reloaded, alice, clock)


@pytest.mark.parametrize("days", [0, -1, 826, 1.5, True])
def test_renew_validates_days_before_writing(tmp_path, authority, alice, days,
                                             monkeypatch):
    """Proves bad validity is refused before any key is generated or written."""
    def forbidden():
        raise AssertionError("reached key generation")

    monkeypatch.setattr(keys, "generate_identity", forbidden)
    with pytest.raises(ValueError):
        authority.renew(alice.certs, tmp_path / "new", PASSPHRASE, days)
    assert not (tmp_path / "new").exists()


@pytest.mark.parametrize("case", ["issuer", "profile", "subject"])
def test_renew_rejects_bad_old_certificates(tmp_path, authority, alice, bob,
                                            clock, case):
    """Proves renewal refuses a foreign, wrong-profile or mixed-subject pair."""
    if case == "issuer":
        rogue = ca.CertificateAuthority.create(make_config(tmp_path / "rogue"),
                                               PASSPHRASE, clock=clock)
        pair = make_user(rogue, "alice", ca.Role.ANNOTATOR).certs
        expected = errors.UntrustedCertificateError
    elif case == "profile":
        pair = ca.CertificatePair(alice.certs.encryption, alice.certs.signing)
        expected = errors.CertificateProfileError
    else:
        pair = ca.CertificatePair(alice.certs.signing, bob.certs.encryption)
        expected = errors.CertificateProfileError
    with pytest.raises(expected):
        authority.renew(pair, tmp_path / "new", PASSPHRASE)
    assert not (tmp_path / "new").exists() and list(authority.crl) == []


def test_failed_revoke_leaves_memory_unchanged(authority, alice, monkeypatch):
    """Proves a CRL that was never written is not treated as current."""
    fail_on(monkeypatch, "ca.crl")
    with pytest.raises(OSError):
        authority.revoke(alice.certs.signing.serial_number)
    assert list(authority.crl) == []


# 2. issued log
def test_issued_log_records_certificates(authority, alice):
    """Proves every issued certificate is logged with all four fields."""
    log = json.loads((authority.config.ca_dir / "issued.json").read_text())
    assert log == [
        {"serial": format(cert.serial_number, "x"), "common_name": "alice",
         "role": "annotator", "purpose": purpose}
        for cert, purpose in ((alice.certs.signing, "SIGNING"),
                              (alice.certs.encryption, "ENCRYPTION"))]


def test_unknown_serial_cannot_be_revoked(authority, alice):
    """Proves the CA only revokes serials that it issued."""
    with pytest.raises(errors.UnknownSerialError):
        authority.revoke(12345)
    assert list(authority.crl) == []


@pytest.mark.parametrize("name", ["alice", "ALICE", " alice "])
def test_one_name_one_role(authority, alice, name):
    """Proves a name cannot gain a second role by changing case or padding."""
    key = ed25519.Ed25519PrivateKey.generate().public_key()
    with pytest.raises(errors.RoleConflictError):
        authority.issue(name, ca.Role.QA, key)


# 3. atomic writes
@pytest.mark.parametrize("operation", ["create", "save_identity"])
def test_failure_leaves_nothing_partial(tmp_path, clock, monkeypatch, operation):
    """Proves a mid-way failure leaves no target directory or temporary files."""
    identity = keys.generate_identity()
    real = keys.save_private_key
    target = tmp_path / "ca"
    if operation == "create":
        fail_on(monkeypatch, "ca.crl")  # the last of the four files
        action = lambda: ca.CertificateAuthority.create(
            make_config(tmp_path), PASSPHRASE, clock=clock)
    else:
        def second_fails(key, path, *args):
            if path.name == "encryption.key":
                raise OSError("disk full")
            real(key, path, *args)

        monkeypatch.setattr(keys, "save_private_key", second_fails)
        action = lambda: keys.save_identity(identity, target, PASSPHRASE, FAST_SCRYPT)
    with pytest.raises(OSError):
        action()
    assert list(tmp_path.iterdir()) == []


# 4. floats
def test_float_rejected(authority, alice, clock):
    """Proves floats are refused when signing and when verifying."""
    with pytest.raises(errors.NonCanonicalPayloadError):
        crypto.sign({"box": [1, {"x": 1.5}]}, alice.identity.signing_key)
    payload = b'{"x":1.5}'
    signed = crypto.SignedMessage(payload, alice.identity.signing_key.sign(payload))
    with pytest.raises(errors.NonCanonicalPayloadError):
        crypto.verify(signed, alice.certs.signing, authority.certificate,
                      authority.crl, clock)


# 5. passphrases
@pytest.mark.parametrize("operation", ["save", "load"])
def test_bad_unicode_passphrase_not_chained(tmp_path, operation):
    """Proves the error keeps no exception object holding the passphrase."""
    key = ed25519.Ed25519PrivateKey.generate()
    keys.save_private_key(key, tmp_path / "k", PASSPHRASE, FAST_SCRYPT)
    with pytest.raises(errors.KeyStoreError) as caught:
        if operation == "save":
            keys.save_private_key(key, tmp_path / "z", "secret\udcff", FAST_SCRYPT)
        else:
            keys.load_private_key(tmp_path / "k", "secret\udcff")
    assert caught.value.__cause__ is None and caught.value.__context__ is None
    assert "secret" not in str(caught.value)


def test_passphrase_is_nfkc_normalised(tmp_path):
    """Proves composed and decomposed forms of a passphrase open the same key."""
    key = ed25519.Ed25519PrivateKey.generate()
    keys.save_private_key(key, tmp_path / "k", "caf\u00e9", FAST_SCRYPT)
    loaded = keys.load_private_key(tmp_path / "k", "cafe\u0301")
    assert loaded.public_key() == key.public_key()


# 6. trust anchor
def test_ca_self_signature_checked(authority, alice, clock):
    """Proves an anchor with the right name and key but a bad signature fails."""
    anchor = anchor_for(authority, clock, ed25519.Ed25519PrivateKey.generate())
    with pytest.raises(errors.UntrustedCertificateError):
        verify_with(anchor, alice, authority, clock)


def test_ca_validity_checked(authority, alice, clock):
    """Proves an expired anchor fails while the leaf and CRL are still valid."""
    anchor = anchor_for(authority, clock, days=1)
    clock.advance(days=2)
    with pytest.raises(errors.CertificateExpiredError):
        verify_with(anchor, alice, authority, clock)


@pytest.mark.parametrize("options", [{"is_ca": False}, {"cert_sign": False}])
def test_anchor_needs_ca_rights(authority, alice, clock, options):
    """Proves an anchor without ca=True or keyCertSign is refused."""
    anchor = anchor_for(authority, clock, **options)
    with pytest.raises(errors.CertificateProfileError):
        verify_with(anchor, alice, authority, clock)


def test_intermediate_rejected_as_anchor(authority, alice, clock):
    """Proves a CA certificate issued by someone else is not a trust anchor."""
    parent = ed25519.Ed25519PrivateKey.generate()
    other = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "Parent")])
    anchor = make_cert(authority.certificate.subject, other,
                       authority.certificate.public_key(), parent, clock)
    with pytest.raises(errors.UntrustedCertificateError):
        verify_with(anchor, alice, authority, clock)


def test_leaf_with_ca_flag_rejected(authority, clock):
    """Proves a CA-flagged certificate is not accepted as an identity."""
    subject = x509.Name([
        x509.NameAttribute(x509.NameOID.COMMON_NAME, "eve"),
        x509.NameAttribute(x509.NameOID.ORGANIZATIONAL_UNIT_NAME, "qa")])
    leaf = make_cert(subject, authority.certificate.subject,
                     ed25519.Ed25519PrivateKey.generate().public_key(),
                     authority._key, clock, is_ca=True, cert_sign=False)
    with pytest.raises(errors.CertificateProfileError):
        ca.verify_certificate(leaf, authority.certificate, authority.crl,
                              ca.Purpose.SIGNING, clock)


# Existing CA state checks
def test_forged_crl_rejected_on_load(authority, clock):
    """Proves a CA cannot be loaded with a CRL whose signature is wrong."""
    forge_crl(authority)
    with pytest.raises(errors.InvalidCRLError):
        ca.CertificateAuthority.load(authority.config, PASSPHRASE, clock)


def test_forged_crl_rejected_on_reload(authority, alice):
    """Proves a running CA will not re-sign a CRL forged after it was loaded."""
    forge_crl(authority)
    with pytest.raises(errors.InvalidCRLError):
        authority.revoke(alice.certs.signing.serial_number)
    with pytest.raises(errors.InvalidCRLError):
        authority.refresh_crl()


def test_ca_key_mismatch_rejected(authority, clock):
    """Proves loading fails if the CA key does not belong to the certificate."""
    path = authority.config.ca_dir / "ca.key"
    path.unlink()
    keys.save_private_key(ed25519.Ed25519PrivateKey.generate(), path,
                          PASSPHRASE, FAST_SCRYPT)
    with pytest.raises(errors.KeyStoreError):
        ca.CertificateAuthority.load(authority.config, PASSPHRASE, clock)


def test_empty_passphrase_rejected(tmp_path):
    """Proves a key cannot be stored under an empty passphrase."""
    with pytest.raises(errors.KeyStoreError):
        keys.save_private_key(ed25519.Ed25519PrivateKey.generate(),
                              tmp_path / "k", "", FAST_SCRYPT)
    assert not (tmp_path / "k").exists()


@pytest.mark.parametrize("key_len,nonce_len", [(16, 12), (32, 16)])
def test_bad_key_or_nonce_length_rejected(alice, key_len, nonce_len):
    """Proves otherwise valid AES-GCM data with wrong lengths is refused."""
    name = format(alice.certs.encryption.serial_number, "x")
    key, nonce = b"k" * key_len, b"n" * nonce_len
    wrapped = alice.certs.encryption.public_key().encrypt(key, crypto._oaep())
    ciphertext = AESGCM(key).encrypt(nonce, b"x", crypto._associated_data([name]))
    message = crypto.EncryptedMessage(nonce, ciphertext, {name: wrapped})
    with pytest.raises(errors.DecryptionError):
        crypto.decrypt(message, alice.certs.encryption, alice.identity.encryption_key)


# 7. config
@pytest.mark.parametrize("old,new", [("ca_days = 1825", "ca_days = 3651"),
                                     ("cert_days = 365", "cert_days = 826")])
def test_lifetime_upper_bound(tmp_path, old, new):
    """Proves over-long certificate lifetimes are refused at load time."""
    text = (Path(__file__).parent.parent / "config.toml").read_text()
    assert old in text
    (tmp_path / "c.toml").write_text(text.replace(old, new))
    with pytest.raises(errors.ConfigError):
        load_config(tmp_path / "c.toml")


# 8. serialisation
def sealed_dict(authority, alice, clock):
    message = crypto.encrypt(b"secret", [alice.certs.encryption],
                             authority.certificate, authority.crl, clock)
    return message, message.to_dict()


def test_dict_round_trip(authority, alice, clock):
    """Proves a message survives JSON and still decrypts."""
    message, data = sealed_dict(authority, alice, clock)
    parsed = crypto.EncryptedMessage.from_dict(json.loads(json.dumps(data)))
    assert parsed == message
    assert crypto.decrypt(parsed, alice.certs.encryption,
                          alice.identity.encryption_key) == b"secret"


def b64(length):
    return base64.b64encode(b"a" * length).decode()


BAD = {
    "not a dict": lambda d: [d],
    "missing field": lambda d: {k: v for k, v in d.items() if k != "nonce"},
    "extra field": lambda d: {**d, "x": 1},
    "version": lambda d: {**d, "version": 2},
    "version type": lambda d: {**d, "version": True},
    "not text": lambda d: {**d, "nonce": 5},
    "bad base64": lambda d: {**d, "ciphertext": d["ciphertext"] + "!"},
    "cut base64": lambda d: {**d, "ciphertext": d["ciphertext"][:-1]},
    "short nonce": lambda d: {**d, "nonce": b64(11)},
    "short ciphertext": lambda d: {**d, "ciphertext": b64(15)},
    "keys not a dict": lambda d: {**d, "wrapped_keys": []},
    "no keys": lambda d: {**d, "wrapped_keys": {}},
    "bad id": lambda d: {**d, "wrapped_keys": {"ZZ": b64(384)}},
    "short wrapped key": lambda d: {**d, "wrapped_keys": {"ab": b64(383)}},
}


@pytest.mark.parametrize("case", BAD)
def test_from_dict_rejects_malformed(authority, alice, clock, case):
    """Proves malformed or truncated input raises MalformedMessageError."""
    _, data = sealed_dict(authority, alice, clock)
    with pytest.raises(errors.MalformedMessageError):
        crypto.EncryptedMessage.from_dict(BAD[case](data))


# 9. recursion
def test_recursion_error_becomes_keystore_error(tmp_path, monkeypatch):
    """Proves RecursionError on load or save is reported as KeyStoreError."""
    (tmp_path / "deep").write_text("[" * 100_000)
    with pytest.raises(errors.KeyStoreError):
        keys.load_private_key(tmp_path / "deep", PASSPHRASE)

    def too_deep(header):
        raise RecursionError

    monkeypatch.setattr(keys, "_header_bytes", too_deep)
    with pytest.raises(errors.KeyStoreError):
        keys.save_private_key(ed25519.Ed25519PrivateKey.generate(),
                              tmp_path / "k", PASSPHRASE, FAST_SCRYPT)
