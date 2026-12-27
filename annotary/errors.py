"""One exception class per failure, so callers never have to parse messages."""


class AnnotaryError(Exception):
    """Base class for all Annotary errors."""


class ConfigError(AnnotaryError):
    """The configuration is missing or unsafe."""


class KeyStoreError(AnnotaryError):
    """A private key file is malformed or cannot be used."""


class KeyDecryptionError(KeyStoreError):
    """Wrong passphrase or modified file (AES-GCM cannot tell which)."""


class IssuedLogError(AnnotaryError):
    """The issued-certificates log is missing or malformed."""


class UnknownSerialError(AnnotaryError):
    """This CA has no record of issuing the serial number."""


class RoleConflictError(AnnotaryError):
    """The common name already belongs to another role."""


class VerificationError(AnnotaryError):
    """Base class: something could not be verified."""


class UntrustedCertificateError(VerificationError):
    """The certificate was not issued by the trusted CA."""


class CertificateExpiredError(VerificationError):
    """The certificate is past its notAfter time."""


class CertificateNotYetValidError(VerificationError):
    """The certificate is before its notBefore time."""


class CertificateRevokedError(VerificationError):
    """The certificate serial number is on the CRL."""


class CertificateProfileError(VerificationError):
    """Wrong key type, key usage, constraints, subject or role."""


class InvalidCRLError(VerificationError):
    """The CRL is missing or not signed by the trusted CA."""


class StaleCRLError(InvalidCRLError):
    """The CRL is outside its validity window."""


class InvalidSignatureError(VerificationError):
    """The signature does not match the content."""


class NonCanonicalPayloadError(VerificationError):
    """The data is not, or cannot be written as, canonical JSON."""


class DecryptionError(AnnotaryError):
    """Decryption failed; no plaintext is released."""


class MalformedMessageError(DecryptionError):
    """A serialised encrypted message is malformed or truncated."""


class NotARecipientError(DecryptionError):
    """The message holds no wrapped key for this certificate."""
