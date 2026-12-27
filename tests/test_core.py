"""Signing, encryption and certificate verification."""

from dataclasses import replace

import pytest
from cryptography import x509

from annotary import ca, crypto, errors
from conftest import PASSPHRASE, make_config, make_user

DATA = {"task": 7, "labels": ["cat", "dog"], "note": "café"}


def check(message, user, authority, clock):
    return crypto.verify(message, user.certs.signing, authority.certificate,
                         authority.crl, clock)


def seal(plaintext, users, authority, clock):
    return crypto.encrypt(plaintext, [u.certs.encryption for u in users],
                          authority.certificate, authority.crl, clock)


def flip(data: bytes) -> bytes:
    return data[:-1] + bytes([data[-1] ^ 1])


def test_success_path(authority, alice, bob, clock):
    """Proves issue, sign, verify, encrypt and decrypt work end to end."""
    signed = crypto.sign(DATA, alice.identity.signing_key)
    assert check(signed, alice, authority, clock) == (DATA, "alice", ca.Role.ANNOTATOR)
    sealed = seal(signed.payload, [alice, bob], authority, clock)
    for user in (alice, bob):
        assert crypto.decrypt(sealed, user.certs.encryption,
                              user.identity.encryption_key) == signed.payload


def test_certificate_key_usage(alice):
    """Proves each certificate carries only the usage matching its key."""
    def usage(cert):
        return cert.extensions.get_extension_for_class(x509.KeyUsage).value

    signing, encryption = usage(alice.certs.signing), usage(alice.certs.encryption)
    assert signing.digital_signature and not signing.key_encipherment
    assert encryption.key_encipherment and not encryption.digital_signature


def test_canonical_json():
    """Proves key order does not change bytes and ambiguous input is refused."""
    assert crypto.canonical_json({"b": 1, "a": "é"}) == '{"a":"é","b":1}'.encode()
    for bad in ({1: "x"}, {"x": float("nan")}, {"x": "\ud800"}):
        with pytest.raises(errors.NonCanonicalPayloadError):
            crypto.canonical_json(bad)


def test_non_canonical_payload_rejected(authority, alice, clock):
    """Proves even a genuinely signed payload must be in canonical form."""
    payload = b'{"a": 1}'
    signed = crypto.SignedMessage(payload, alice.identity.signing_key.sign(payload))
    with pytest.raises(errors.NonCanonicalPayloadError):
        check(signed, alice, authority, clock)


@pytest.mark.parametrize("field", ["payload", "signature"])
def test_modification_rejected(authority, alice, clock, field):
    """Proves modified content or a modified signature fails verification."""
    signed = crypto.sign(DATA, alice.identity.signing_key)
    tampered = replace(signed, **{field: flip(getattr(signed, field))})
    with pytest.raises(errors.InvalidSignatureError):
        check(tampered, alice, authority, clock)


def test_expired_certificate_rejected(authority, alice, clock):
    """Proves a certificate is refused once its lifetime has passed."""
    signed = crypto.sign(DATA, alice.identity.signing_key)
    clock.advance(days=authority.config.cert_days, seconds=1)
    with pytest.raises(errors.CertificateExpiredError):
        check(signed, alice, authority, clock)


def test_not_yet_valid_certificate_rejected(authority, alice, clock):
    """Proves a certificate is refused before its start time."""
    signed = crypto.sign(DATA, alice.identity.signing_key)
    clock.advance(days=-1)
    with pytest.raises(errors.CertificateNotYetValidError):
        check(signed, alice, authority, clock)


def test_revoked_certificate_rejected(authority, alice, clock):
    """Proves the CRL blocks a revoked signer and a revoked recipient."""
    signed = crypto.sign(DATA, alice.identity.signing_key)
    authority.revoke(alice.certs.signing.serial_number)
    authority.revoke(alice.certs.encryption.serial_number)
    with pytest.raises(errors.CertificateRevokedError):
        check(signed, alice, authority, clock)
    with pytest.raises(errors.CertificateRevokedError):
        seal(b"x", [alice], authority, clock)


def test_revocation_survives_reload(authority, alice, bob, clock):
    """Proves revocations persist and a second CA object cannot erase them."""
    other = ca.CertificateAuthority.load(authority.config, PASSPHRASE, clock)
    authority.revoke(alice.certs.signing.serial_number)
    other.revoke(bob.certs.signing.serial_number)
    reloaded = ca.CertificateAuthority.load(authority.config, PASSPHRASE, clock)
    serials = {entry.serial_number for entry in reloaded.crl}
    assert serials == {alice.certs.signing.serial_number,
                       bob.certs.signing.serial_number}


def test_stale_crl_rejected_then_refreshed(authority, alice, clock):
    """Proves an outdated CRL fails closed until the CA re-signs it."""
    signed = crypto.sign(DATA, alice.identity.signing_key)
    clock.advance(days=authority.config.crl_days, seconds=1)
    with pytest.raises(errors.StaleCRLError):
        check(signed, alice, authority, clock)
    authority.refresh_crl()
    assert check(signed, alice, authority, clock)[0] == DATA


def test_other_ca_rejected(tmp_path, authority, clock):
    """Proves a certificate from another CA with the same name is untrusted."""
    rogue = ca.CertificateAuthority.create(make_config(tmp_path / "rogue"),
                                           PASSPHRASE, clock=clock)
    mallory = make_user(rogue, "alice", ca.Role.ANNOTATOR)
    signed = crypto.sign(DATA, mallory.identity.signing_key)
    with pytest.raises(errors.UntrustedCertificateError):
        check(signed, mallory, authority, clock)
    with pytest.raises(errors.InvalidCRLError):
        ca.check_crl_signature(rogue.crl, authority.certificate)


def test_wrong_certificate_purpose_rejected(authority, alice, clock):
    """Proves an encryption certificate cannot be used to verify signatures."""
    signed = crypto.sign(DATA, alice.identity.signing_key)
    with pytest.raises(errors.CertificateProfileError):
        crypto.verify(signed, alice.certs.encryption, authority.certificate,
                      authority.crl, clock)


def test_non_recipient_cannot_decrypt(authority, alice, bob, clock):
    """Proves outsiders fail, even if a wrapped key is relabelled for them."""
    sealed = seal(b"secret", [alice], authority, clock)
    with pytest.raises(errors.NotARecipientError):
        crypto.decrypt(sealed, bob.certs.encryption, bob.identity.encryption_key)
    stolen = next(iter(sealed.wrapped_keys.values()))
    relabelled = replace(sealed, wrapped_keys={
        format(bob.certs.encryption.serial_number, "x"): stolen})
    with pytest.raises(errors.DecryptionError):
        crypto.decrypt(relabelled, bob.certs.encryption, bob.identity.encryption_key)


@pytest.mark.parametrize("target", ["ciphertext", "nonce", "wrapped", "recipients"])
def test_tampered_message_rejected(authority, alice, clock, target):
    """Proves any change to the data the recipient relies on is detected."""
    sealed = seal(b"secret", [alice], authority, clock)
    wrapped = dict(sealed.wrapped_keys)
    if target == "wrapped":
        wrapped = {k: flip(v) for k, v in wrapped.items()}
    elif target == "recipients":
        wrapped["deadbeef"] = b"added"
    else:
        sealed = replace(sealed, **{target: flip(getattr(sealed, target))})
    with pytest.raises(errors.DecryptionError):
        crypto.decrypt(replace(sealed, wrapped_keys=wrapped),
                       alice.certs.encryption, alice.identity.encryption_key)
