"""Shared fixtures. All files go to pytest temporary directories."""

from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from annotary import ca, keys
from annotary.config import ScryptParams, load_config

PASSPHRASE = "correct horse battery staple"
# Lowest permitted cost, to keep tests fast. Not for real use.
FAST_SCRYPT = ScryptParams(n=2**14, r=8, p=1)


class FakeClock:
    def __init__(self):
        self.now = datetime(2030, 1, 1, tzinfo=timezone.utc)

    def __call__(self):
        return self.now

    def advance(self, **delta):
        self.now += timedelta(**delta)


@dataclass
class User:
    identity: keys.Identity
    certs: ca.CertificatePair


def make_config(directory: Path):
    base = load_config(Path(__file__).parent.parent / "config.toml")
    return replace(base, ca_dir=directory / "ca", scrypt=FAST_SCRYPT)


def make_user(authority, name, role) -> User:
    identity = keys.generate_identity()
    return User(identity, authority.issue_pair(name, role, identity))


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def authority(tmp_path, clock):
    return ca.CertificateAuthority.create(make_config(tmp_path), PASSPHRASE, clock=clock)


@pytest.fixture
def alice(authority):
    return make_user(authority, "alice", ca.Role.ANNOTATOR)


@pytest.fixture
def bob(authority):
    return make_user(authority, "bob", ca.Role.QA)
