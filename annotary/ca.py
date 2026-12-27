"""Root CA, certificate issuance, revocation, renewal and verification."""

import json
import shutil
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import Enum
from pathlib import Path

from cryptography import x509
from cryptography.exceptions import InvalidSignature, UnsupportedAlgorithm
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519, rsa
from cryptography.x509.oid import NameOID

from . import keys
from .config import MAX_CERT_DAYS, Config
from .errors import (CertificateExpiredError, CertificateNotYetValidError,
                     CertificateProfileError, CertificateRevokedError,
                     InvalidCRLError, IssuedLogError, KeyStoreError,
                     RoleConflictError, StaleCRLError, UnknownSerialError,
                     UntrustedCertificateError)

Clock = Callable[[], datetime]
ISSUED_LOG = "issued.json"


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Role(str, Enum):
    CLIENT = "client"
    PM = "pm"
    QA = "qa"
    ANNOTATOR = "annotator"
    TSA = "tsa"


class Purpose(Enum):
    SIGNING = "digital_signature"
    ENCRYPTION = "key_encipherment"


@dataclass(frozen=True)
class CertificatePair:
    signing: x509.Certificate
    encryption: x509.Certificate


def _key_usage(*enabled: str) -> x509.KeyUsage:
    names = ("digital_signature", "content_commitment", "key_encipherment",
             "data_encipherment", "key_agreement", "key_cert_sign", "crl_sign",
             "encipher_only", "decipher_only")
    return x509.KeyUsage(**{name: name in enabled for name in names})


def _purpose_of(public_key) -> Purpose:
    """The key type decides the usage, so a key cannot be given both jobs."""
    if isinstance(public_key, ed25519.Ed25519PublicKey):
        return Purpose.SIGNING
    if (isinstance(public_key, rsa.RSAPublicKey)
            and public_key.key_size >= keys.RSA_BITS):
        return Purpose.ENCRYPTION
    raise CertificateProfileError("need an Ed25519 or RSA-3072+ public key")


def subject_of(cert: x509.Certificate) -> tuple[str, Role]:
    """Return (common name, role). Exactly one of each is required."""
    names = cert.subject.get_attributes_for_oid(NameOID.COMMON_NAME)
    units = cert.subject.get_attributes_for_oid(NameOID.ORGANIZATIONAL_UNIT_NAME)
    if len(names) != 1 or len(units) != 1:
        raise CertificateProfileError("subject needs one CN and one OU")
    try:
        return names[0].value, Role(units[0].value)
    except ValueError:
        raise CertificateProfileError("unknown role in subject OU") from None


def _check_validity(cert: x509.Certificate, now: datetime) -> None:
    if now < cert.not_valid_before_utc:
        raise CertificateNotYetValidError("certificate is not yet valid")
    if now > cert.not_valid_after_utc:
        raise CertificateExpiredError("certificate has expired")


def _check_issuer(cert: x509.Certificate, ca_cert: x509.Certificate) -> None:
    """Check the signature, not just the issuer name, which anyone can copy."""
    try:
        cert.verify_directly_issued_by(ca_cert)
    except (ValueError, TypeError, InvalidSignature, UnsupportedAlgorithm):
        raise UntrustedCertificateError("not issued by the trusted CA") from None


def _check_profile(cert: x509.Certificate, purpose: Purpose) -> None:
    try:
        constraints = cert.extensions.get_extension_for_class(x509.BasicConstraints)
        usage = cert.extensions.get_extension_for_class(x509.KeyUsage)
    except (x509.ExtensionNotFound, ValueError):
        raise CertificateProfileError("required extension missing") from None
    if constraints.value.ca:
        raise CertificateProfileError("a CA certificate is not an identity")
    if usage.value != _key_usage(purpose.value) or _purpose_of(cert.public_key()) != purpose:
        raise CertificateProfileError(f"certificate is not for {purpose.name.lower()}")
    subject_of(cert)


def _check_anchor(ca_cert: x509.Certificate) -> None:
    """The trust anchor must be a self-signed certificate allowed to sign."""
    _check_issuer(ca_cert, ca_cert)
    try:
        constraints = ca_cert.extensions.get_extension_for_class(x509.BasicConstraints)
        usage = ca_cert.extensions.get_extension_for_class(x509.KeyUsage)
    except (x509.ExtensionNotFound, ValueError):
        raise CertificateProfileError("CA extension missing") from None
    if not constraints.value.ca:
        raise CertificateProfileError("trust anchor is not a CA")
    if not usage.value.key_cert_sign:
        raise CertificateProfileError("trust anchor may not sign certificates")


def _name_key(common_name: str) -> str:
    """Compare names so that case, width or padding cannot dodge the role rule."""
    return unicodedata.normalize("NFKC", common_name).strip().casefold()


def _check_days(days) -> None:
    if type(days) is not int or not 1 <= days <= MAX_CERT_DAYS:
        raise ValueError(f"validity must be 1 to {MAX_CERT_DAYS} whole days")


def check_crl_signature(crl, ca_cert: x509.Certificate) -> None:
    if (crl is None or crl.issuer != ca_cert.subject
            or not crl.is_signature_valid(ca_cert.public_key())):
        raise InvalidCRLError("CRL is missing or not signed by the trusted CA")


def _check_revocation(cert, ca_cert, crl, now: datetime) -> None:
    check_crl_signature(crl, ca_cert)
    # An old CRL may lack recent revocations, so it is refused, not trusted.
    if (crl.next_update_utc is None
            or not crl.last_update_utc <= now <= crl.next_update_utc):
        raise StaleCRLError("CRL is not current")
    if crl.get_revoked_certificate_by_serial_number(cert.serial_number) is not None:
        raise CertificateRevokedError("certificate has been revoked")


def verify_certificate(cert: x509.Certificate, ca_cert: x509.Certificate,
                       crl: x509.CertificateRevocationList, purpose: Purpose,
                       clock: Clock = utc_now) -> tuple[str, Role]:
    """Fail closed: return (common name, role) only if every check passes.

    ca_cert is the trust anchor and must come from a trusted location, never
    from the message being verified.
    """
    now = clock()
    _check_anchor(ca_cert)
    _check_validity(ca_cert, now)
    _check_issuer(cert, ca_cert)
    _check_validity(cert, now)
    _check_profile(cert, purpose)
    _check_revocation(cert, ca_cert, crl, now)
    return subject_of(cert)


def certificate_pem(cert: x509.Certificate) -> bytes:
    return cert.public_bytes(serialization.Encoding.PEM)


class CertificateAuthority:
    """A root CA stored in config.ca_dir. Assumes a single writer process."""

    def __init__(self, key, certificate, crl, config: Config, clock: Clock):
        self._key = key
        self.certificate = certificate
        self.crl = crl
        self.config = config
        self.clock = clock

    @classmethod
    def create(cls, config: Config, passphrase: str, common_name: str = "Annotary Root CA",
               clock: Clock = utc_now) -> "CertificateAuthority":
        key = ed25519.Ed25519PrivateKey.generate()
        name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, common_name)])
        now = clock().replace(microsecond=0)
        ski = x509.SubjectKeyIdentifier.from_public_key(key.public_key())
        cert = (x509.CertificateBuilder()
                .subject_name(name).issuer_name(name)
                .public_key(key.public_key())
                .serial_number(x509.random_serial_number())
                .not_valid_before(now)
                .not_valid_after(now + timedelta(days=config.ca_days))
                # path_length=0: this CA cannot create subordinate CAs.
                .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
                .add_extension(_key_usage("key_cert_sign", "crl_sign"), critical=True)
                .add_extension(ski, critical=False)
                .sign(key, algorithm=None))  # Ed25519 takes no separate hash
        authority = cls(key, cert, None, config, clock)
        # All four files appear together, or none of them do.
        with keys._staged_directory(config.ca_dir) as staging:
            keys.save_private_key(key, staging / "ca.key", passphrase, config.scrypt)
            keys.write_new_file(staging / "ca.crt", certificate_pem(cert))
            keys.write_new_file(staging / ISSUED_LOG, b"[]")
            authority._publish_crl([], 1, staging)
        return authority

    @classmethod
    def load(cls, config: Config, passphrase: str,
             clock: Clock = utc_now) -> "CertificateAuthority":
        key = keys.load_private_key(config.ca_dir / "ca.key", passphrase)
        cert = x509.load_pem_x509_certificate((config.ca_dir / "ca.crt").read_bytes())
        if key.public_key() != cert.public_key():
            raise KeyStoreError("CA key does not match CA certificate")
        authority = cls(key, cert, None, config, clock)
        authority._reload_crl()
        authority._read_log()
        return authority

    def issue(self, common_name: str, role: Role, public_key,
              days: int | None = None) -> x509.Certificate:
        """Certify a public key. The caller must have authenticated its owner."""
        role = Role(role)
        if not common_name.strip():
            raise ValueError("common name must not be empty")
        days = self.config.cert_days if days is None else days
        _check_days(days)
        now = self.clock().replace(microsecond=0)
        _check_validity(self.certificate, now)
        purpose = _purpose_of(public_key)
        subject = x509.Name([
            x509.NameAttribute(NameOID.COMMON_NAME, common_name),
            x509.NameAttribute(NameOID.ORGANIZATIONAL_UNIT_NAME, role.value),
        ])
        end = min(now + timedelta(days=days), self.certificate.not_valid_after_utc)
        self._check_role(common_name, role)
        cert = (x509.CertificateBuilder()
                .subject_name(subject).issuer_name(self.certificate.subject)
                .public_key(public_key)
                .serial_number(x509.random_serial_number())
                .not_valid_before(now).not_valid_after(end)
                .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
                .add_extension(_key_usage(purpose.value), critical=True)
                .add_extension(x509.SubjectKeyIdentifier.from_public_key(public_key),
                               critical=False)
                .add_extension(self._authority_key_id(), critical=False)
                .sign(self._key, algorithm=None))
        # Logged before it is returned: no certificate leaves without a record.
        self._log_issued(cert.serial_number, common_name, role, purpose)
        return cert

    def issue_pair(self, common_name: str, role: Role, identity: keys.Identity,
                   days: int | None = None) -> CertificatePair:
        return CertificatePair(
            self.issue(common_name, role, identity.signing_key.public_key(), days),
            self.issue(common_name, role, identity.encryption_key.public_key(), days),
        )

    def revoke(self, serial_number: int,
               reason: x509.ReasonFlags = x509.ReasonFlags.unspecified) -> None:
        """Revoke a serial this CA issued. Repeating is harmless."""
        if serial_number not in self._issued_serials():
            raise UnknownSerialError("serial number was not issued by this CA")
        self._revoke_serials([serial_number], reason)

    def refresh_crl(self) -> None:
        """Re-sign the current entries before nextUpdate passes."""
        self._reload_crl()
        self._publish_crl(list(self.crl), self._next_crl_number())

    def renew(self, old: CertificatePair, key_dir: Path, passphrase: str,
              days: int | None = None) -> tuple[keys.Identity, CertificatePair]:
        """New keys and certificates, then revoke both old certificates.

        key_dir (absent or empty) receives both keys and both certificates
        before anything is revoked. The two revocations are one atomic CRL
        write. If renewal raises before that write, the old identity is still
        valid and key_dir is removed. A killed process can leave key_dir or a
        .tmp- directory behind, but cannot revoke without the new files.
        Expired certificates may be renewed; revoked ones may not.
        """
        days = self.config.cert_days if days is None else days
        _check_days(days)
        self._reload_crl()
        for cert, purpose in ((old.signing, Purpose.SIGNING),
                              (old.encryption, Purpose.ENCRYPTION)):
            _check_issuer(cert, self.certificate)
            _check_profile(cert, purpose)
            if self.crl.get_revoked_certificate_by_serial_number(cert.serial_number):
                raise CertificateRevokedError("cannot renew a revoked certificate")
        if subject_of(old.signing) != subject_of(old.encryption):
            raise CertificateProfileError("certificates belong to different subjects")
        serials = [old.signing.serial_number, old.encryption.serial_number]
        if not set(serials) <= self._issued_serials():
            raise UnknownSerialError("old certificate is not in the issued log")
        common_name, role = subject_of(old.signing)
        identity = keys.generate_identity()
        with keys._staged_directory(key_dir) as staging:
            keys._write_identity(identity, staging, passphrase, self.config.scrypt)
            new = self.issue_pair(common_name, role, identity, days)
            keys.write_new_file(staging / "signing.crt", certificate_pem(new.signing))
            keys.write_new_file(staging / "encryption.crt",
                                certificate_pem(new.encryption))
        try:
            self._revoke_serials(serials, x509.ReasonFlags.superseded)
        except BaseException:
            # Delete the new files only if the CRL on disk shows no revocation.
            self._reload_crl()
            if not self.crl.get_revoked_certificate_by_serial_number(serials[0]):
                shutil.rmtree(key_dir)
            raise
        return identity, new

    def _revoke_serials(self, serials: list[int], reason: x509.ReasonFlags) -> None:
        """Add all the serials in a single CRL write."""
        self._reload_crl()
        now = self.clock().replace(microsecond=0)
        entries = [(x509.RevokedCertificateBuilder()
                    .serial_number(serial)
                    .revocation_date(now)
                    .add_extension(x509.CRLReason(reason), critical=False)
                    .build())
                   for serial in serials
                   if not self.crl.get_revoked_certificate_by_serial_number(serial)]
        if entries:
            self._publish_crl([*self.crl, *entries], self._next_crl_number())

    def _read_log(self) -> list[dict]:
        try:
            entries = json.loads((self.config.ca_dir / ISSUED_LOG).read_bytes())
            if not isinstance(entries, list):
                raise TypeError("log is not a list")
            for entry in entries:
                int(entry["serial"], 16)
                Role(entry["role"])
                Purpose[entry["purpose"]]
                if not isinstance(entry["common_name"], str):
                    raise TypeError("common name is not text")
        except (OSError, ValueError, KeyError, TypeError, RecursionError) as exc:
            raise IssuedLogError("issued log is missing or malformed") from exc
        return entries

    def _issued_serials(self) -> set[int]:
        return {int(entry["serial"], 16) for entry in self._read_log()}

    def _check_role(self, common_name: str, role: Role) -> None:
        for entry in self._read_log():
            if (_name_key(entry["common_name"]) == _name_key(common_name)
                    and entry["role"] != role.value):
                raise RoleConflictError("common name already has a different role")

    def _log_issued(self, serial: int, common_name: str, role: Role,
                    purpose: Purpose) -> None:
        entry = {"serial": format(serial, "x"), "common_name": common_name,
                 "role": role.value, "purpose": purpose.name}
        document = json.dumps([*self._read_log(), entry], indent=2)
        keys.replace_file(self.config.ca_dir / ISSUED_LOG, document.encode())

    def _authority_key_id(self) -> x509.AuthorityKeyIdentifier:
        return x509.AuthorityKeyIdentifier.from_issuer_public_key(self._key.public_key())

    def _reload_crl(self) -> None:
        """Start from the file, so an earlier revocation is not overwritten."""
        try:
            crl = x509.load_pem_x509_crl((self.config.ca_dir / "ca.crl").read_bytes())
        except (OSError, ValueError):
            raise InvalidCRLError("CRL is missing or unreadable") from None
        # Never re-sign entries taken from a CRL that has been tampered with.
        check_crl_signature(crl, self.certificate)
        self.crl = crl

    def _next_crl_number(self) -> int:
        current = self.crl.extensions.get_extension_for_class(x509.CRLNumber)
        return current.value.crl_number + 1

    def _publish_crl(self, entries: list, number: int,
                     directory: Path | None = None) -> None:
        now = self.clock().replace(microsecond=0)
        builder = (x509.CertificateRevocationListBuilder()
                   .issuer_name(self.certificate.subject)
                   .last_update(now)
                   .next_update(now + timedelta(days=self.config.crl_days))
                   .add_extension(x509.CRLNumber(number), critical=False)
                   .add_extension(self._authority_key_id(), critical=False))
        for entry in entries:
            builder = builder.add_revoked_certificate(entry)
        crl = builder.sign(self._key, algorithm=None)
        keys.replace_file((directory or self.config.ca_dir) / "ca.crl",
                          crl.public_bytes(serialization.Encoding.PEM))
        self.crl = crl  # only after the file write has succeeded
