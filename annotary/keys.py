"""Key generation and passphrase-encrypted private key files.

Plaintext private keys exist only in memory and are never logged or written.
Python cannot reliably wipe memory, so a compromised host is out of scope.

scrypt defaults (config.toml): n=2^17, r=8, p=1, one of the settings in the
OWASP password storage guidance. Each guess costs 128 MiB of RAM, which makes
GPU/ASIC brute force expensive, while one unlock stays well within a second or
so on a laptop. The 16-byte random salt is unique per file, preventing
precomputation; the output is 32 bytes, an AES-256 key. This slows guessing
but cannot rescue a weak passphrase.
"""

import base64
import json
import os
import shutil
import tempfile
import unicodedata
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519, rsa
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

from .config import ScryptParams
from .errors import ConfigError, KeyDecryptionError, KeyStoreError

RSA_BITS = 3072
SIGNING_KEY_FILE = "signing.key"
ENCRYPTION_KEY_FILE = "encryption.key"
PrivateKey = ed25519.Ed25519PrivateKey | rsa.RSAPrivateKey


@dataclass(frozen=True)
class Identity:
    """Two independent key pairs: one only signs, the other only decrypts."""

    signing_key: ed25519.Ed25519PrivateKey = field(repr=False)
    encryption_key: rsa.RSAPrivateKey = field(repr=False)


def generate_identity() -> Identity:
    return Identity(
        signing_key=ed25519.Ed25519PrivateKey.generate(),
        encryption_key=rsa.generate_private_key(public_exponent=65537,
                                                key_size=RSA_BITS),
    )


def write_new_file(path: Path, data: bytes) -> None:
    """Create an owner-only file; never overwrite (protects existing keys)."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    with os.fdopen(os.open(path, flags, 0o600), "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


@contextmanager
def _staged_directory(target: Path) -> Iterator[Path]:
    """Build a new directory aside, then rename it into place in one step.

    The target must be absent or empty, so existing keys are never replaced.
    """
    target = Path(target)
    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        raise FileExistsError(f"{target} already exists and is not empty")
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".tmp-", dir=target.parent))
    try:
        yield staging
        if target.exists():
            target.rmdir()  # Windows cannot rename over even an empty directory
        os.rename(staging, target)
    finally:
        shutil.rmtree(staging, ignore_errors=True)  # already gone on success


def replace_file(path: Path, data: bytes) -> None:
    """Atomically replace a file, so a crash never leaves half a CRL."""
    fd, temp = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)


def _derive_key(passphrase: str, salt: bytes, params: ScryptParams) -> bytes:
    if not passphrase:
        raise KeyStoreError("passphrase must not be empty")
    secret = None
    try:
        # NFKC: the same text typed on different systems gives the same bytes.
        secret = unicodedata.normalize("NFKC", passphrase).encode("utf-8")
    except UnicodeEncodeError:
        pass
    if secret is None:
        # Raised outside the except block: the original exception holds the
        # passphrase and must not survive as __cause__ or __context__.
        raise KeyStoreError("passphrase is not valid Unicode") from None
    kdf = Scrypt(salt=salt, length=32, n=params.n, r=params.r, p=params.p)
    return kdf.derive(secret)


def _header_bytes(header: dict) -> bytes:
    """Authenticated data: any edit to the header makes decryption fail."""
    return json.dumps(header, sort_keys=True, separators=(",", ":")).encode()


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def save_private_key(key: PrivateKey, path: Path, passphrase: str,
                     params: ScryptParams) -> None:
    try:
        params.validate()
        salt, nonce = os.urandom(16), os.urandom(12)
        header = {"version": 1, "kdf": "scrypt", "cipher": "AES-256-GCM",
                  "n": params.n, "r": params.r, "p": params.p,
                  "salt": _b64(salt), "nonce": _b64(nonce)}
        # DER bytes stay in memory; only their AES-GCM encryption reaches disk.
        plaintext = key.private_bytes(serialization.Encoding.DER,
                                      serialization.PrivateFormat.PKCS8,
                                      serialization.NoEncryption())
        cipher = AESGCM(_derive_key(passphrase, salt, params))
        ciphertext = cipher.encrypt(nonce, plaintext, _header_bytes(header))
        document = {**header, "ciphertext": _b64(ciphertext)}
        write_new_file(Path(path), json.dumps(document, indent=2).encode())
    except RecursionError:
        raise KeyStoreError("could not encode the key file") from None


def load_private_key(path: Path, passphrase: str) -> PrivateKey:
    try:
        header = json.loads(Path(path).read_bytes())
        ciphertext = base64.b64decode(header.pop("ciphertext"), validate=True)
        salt = base64.b64decode(header["salt"], validate=True)
        nonce = base64.b64decode(header["nonce"], validate=True)
        params = ScryptParams(header["n"], header["r"], header["p"])
        params.validate()  # before deriving: the file is untrusted input
        cipher = AESGCM(_derive_key(passphrase, salt, params))
        plaintext = cipher.decrypt(nonce, ciphertext, _header_bytes(header))
    except InvalidTag:
        raise KeyDecryptionError("wrong passphrase or modified key file") from None
    except (OSError, ValueError, KeyError, TypeError, AttributeError,
            RecursionError, ConfigError) as exc:
        raise KeyStoreError("unreadable or malformed key file") from exc
    return serialization.load_der_private_key(plaintext, password=None)


def _write_identity(identity: Identity, directory: Path, passphrase: str,
                    params: ScryptParams) -> None:
    save_private_key(identity.signing_key, directory / SIGNING_KEY_FILE,
                     passphrase, params)
    save_private_key(identity.encryption_key, directory / ENCRYPTION_KEY_FILE,
                     passphrase, params)


def save_identity(identity: Identity, directory: Path, passphrase: str,
                  params: ScryptParams) -> None:
    """Write both key files or neither. directory must be absent or empty."""
    with _staged_directory(directory) as staging:
        _write_identity(identity, staging, passphrase, params)


def load_identity(directory: Path, passphrase: str) -> Identity:
    directory = Path(directory)
    signing = load_private_key(directory / SIGNING_KEY_FILE, passphrase)
    encryption = load_private_key(directory / ENCRYPTION_KEY_FILE, passphrase)
    if not (isinstance(signing, ed25519.Ed25519PrivateKey)
            and isinstance(encryption, rsa.RSAPrivateKey)):
        raise KeyStoreError("key files hold the wrong key types")
    return Identity(signing, encryption)
