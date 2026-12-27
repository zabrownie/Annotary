"""Load and validate config.toml."""

import tomllib
from dataclasses import dataclass
from pathlib import Path

from .errors import ConfigError

# Upper bounds limit how long a stolen or mistaken certificate stays usable.
MAX_CA_DAYS = 3650
MAX_CERT_DAYS = 825


@dataclass(frozen=True)
class ScryptParams:
    n: int
    r: int
    p: int

    def validate(self) -> None:
        """Reject parameters that are too weak or could exhaust memory.

        The same check covers values read from key files, which an attacker
        may have edited.
        """
        if not all(type(v) is int for v in (self.n, self.r, self.p)):
            raise ConfigError("scrypt parameters must be integers")
        if not 2**14 <= self.n <= 2**20 or self.n & (self.n - 1):
            raise ConfigError("scrypt n must be a power of two, 2^14 to 2^20")
        if not (8 <= self.r <= 32 and 1 <= self.p <= 4):
            raise ConfigError("scrypt r must be 8-32 and p must be 1-4")
        if 128 * self.n * self.r > 2**30:
            raise ConfigError("scrypt would need more than 1 GiB of memory")


@dataclass(frozen=True)
class Config:
    ca_dir: Path
    ca_days: int
    cert_days: int
    crl_days: int
    scrypt: ScryptParams


def load_config(path: str | Path = "config.toml") -> Config:
    path = Path(path).resolve()
    try:
        with path.open("rb") as handle:
            raw = tomllib.load(handle)
        config = Config(
            ca_dir=path.parent / raw["paths"]["ca_dir"],
            ca_days=raw["lifetimes"]["ca_days"],
            cert_days=raw["lifetimes"]["cert_days"],
            crl_days=raw["lifetimes"]["crl_days"],
            scrypt=ScryptParams(**raw["scrypt"]),
        )
    except (OSError, KeyError, TypeError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"cannot load {path.name}: {exc!r}") from exc
    lifetimes = (config.ca_days, config.cert_days, config.crl_days)
    if not all(type(d) is int and d > 0 for d in lifetimes):
        raise ConfigError("lifetimes must be positive whole days")
    if config.ca_days > MAX_CA_DAYS or config.cert_days > MAX_CERT_DAYS:
        raise ConfigError("certificate lifetime exceeds the upper bound")
    config.scrypt.validate()
    return config
