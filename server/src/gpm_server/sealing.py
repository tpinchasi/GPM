"""A job's result sealed to the app key that started it, though no request is in flight (D258).

D245 seals what it keeps under a key derived from the app key of the request in flight. A video
job (S25) finishes hours after its request, when no request is in flight: the runner has no app key
to seal with, and keeping one — in memory, lost on a restart; or written down, which defeats sealing
— is not an answer. So the key is split in two:

- **when the job is started**, an X25519 key pair is derived from the app key the request presents
  and the job's id (HKDF-SHA256); only its **public half** is kept, in the job's row;
- **the runner seals** the result to that public key — an ephemeral X25519 key agreement, the shared
  secret through HKDF-SHA256 into an AES-256-GCM key — so it can write, and never read;
- **the app fetching it** presents its key again, the private half is derived again, and the result
  opens. The pool keeps app keys only as hashes, so what is on its disk opens for no one but the
  holder of that app key, the operator included.

An app key rotated finds nothing the old key started: its jobs are the old key's, and go when their
time does. **A workload's** jobs belong to the workload (D394), so its clip is sealed to the key that
started it *and* to each key the pool has minted for the workload by then, by the public half kept
with that key (`standing_public_key`): one random key over the result, itself sealed to each of
them. Everything here is pure and quick: one HKDF and one scalar multiplication to derive, and one
pass of AES-GCM over the result to seal or open.
"""

from __future__ import annotations

import os
from typing import Sequence

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

#: What a sealed result starts with: the format, so another one is never mistaken for it.
MAGIC = b"GPMS1"
#: ... and one sealed to several keys (D394).
MAGIC_SEVERAL = b"GPMS2"
#: What a key's standing pair is derived for, in place of a job's id — which it can never be.
_STANDING = "every job of the key's workload"
#: The salt of the job's key pair and the context of the sealing key: a key derived here is good
#: for nothing else the pool derives from the same app key (D245's cache keys among them).
_PAIR_SALT = b"gpm job key pair v1"
_SEAL_INFO = b"gpm sealed result v1"
_PUBLIC_BYTES, _NONCE_BYTES = 32, 12
#: How much longer a sealed result is than what it seals: its format, the ephemeral public key, the
#: nonce and AES-GCM's tag.
OVERHEAD = len(MAGIC) + _PUBLIC_BYTES + _NONCE_BYTES + 16


class Unsealable(ValueError):
    """The sealed bytes do not open with this key: another key's, damaged, or not the pool's."""


class Damaged(Unsealable):
    """The sealed bytes are not whole: no key opens them, this one among them."""


def _private(token: str, job_id: str) -> X25519PrivateKey:
    derived = HKDF(algorithm=hashes.SHA256(), length=32, salt=_PAIR_SALT,
                   info=job_id.encode("utf-8")).derive(token.encode("utf-8", "surrogateescape"))
    return X25519PrivateKey.from_private_bytes(derived)


def _raw(public: X25519PublicKey) -> bytes:
    return public.public_bytes(Encoding.Raw, PublicFormat.Raw)


def public_key(token: str, job_id: str) -> bytes:
    """The public half of the job's key pair, as kept in its row: 32 bytes."""
    return _raw(_private(token, job_id).public_key())


def _sealing_key(shared: bytes, ephemeral: bytes, recipient: bytes) -> bytes:
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=ephemeral + recipient, info=_SEAL_INFO).derive(shared)


def _bound(job_id: str, recipient: bytes) -> bytes:
    """What the seal binds in beside the bytes: its format, the job and the key it was sealed to —
    a sealed result moved to another job's name does not open there."""
    return MAGIC + len(job_id).to_bytes(2, "big") + job_id.encode("utf-8") + recipient


def seal(recipient: bytes, plain: bytes, job_id: str) -> bytes:
    """`plain` sealed to the job's public key: only the holder of the app key it came from opens it."""
    if len(recipient) != _PUBLIC_BYTES:
        raise ValueError("a job's public key is 32 bytes")
    ephemeral = X25519PrivateKey.generate()
    ephemeral_public = _raw(ephemeral.public_key())
    shared = ephemeral.exchange(X25519PublicKey.from_public_bytes(recipient))
    nonce = os.urandom(_NONCE_BYTES)
    sealed = AESGCM(_sealing_key(shared, ephemeral_public, recipient)).encrypt(nonce, plain, _bound(job_id, recipient))
    return MAGIC + ephemeral_public + nonce + sealed


def open_sealed(token: str, job_id: str, sealed: bytes) -> bytes:
    """The bytes sealed for this job, opened with the app key presented — or `Unsealable`."""
    return _open(_private(token, job_id), job_id, sealed)


def _open(private: X25519PrivateKey, job_id: str, sealed: bytes) -> bytes:
    head = len(MAGIC) + _PUBLIC_BYTES + _NONCE_BYTES
    if len(sealed) < head + 16 or not sealed.startswith(MAGIC):
        raise Unsealable("not a sealed result")
    recipient = _raw(private.public_key())
    ephemeral_public = sealed[len(MAGIC):len(MAGIC) + _PUBLIC_BYTES]
    nonce = sealed[len(MAGIC) + _PUBLIC_BYTES:head]
    try:
        shared = private.exchange(X25519PublicKey.from_public_bytes(ephemeral_public))
        return AESGCM(_sealing_key(shared, ephemeral_public, recipient)).decrypt(
            nonce, sealed[head:], _bound(job_id, recipient))
    except (InvalidTag, ValueError) as exc:
        raise Unsealable("the sealed result does not open with this key") from exc


def standing_public_key(token: str) -> bytes:
    """The public half of a workload key's standing pair (D394), kept with the key's hash when the
    pool mints it: what a clip of the workload's is sealed to besides the key that started its job."""
    return public_key(token, _STANDING)


def seal_to_each(recipients: Sequence[bytes], plain: bytes, job_id: str) -> bytes:
    """`plain` sealed so that the holder of any one of these keys opens it, and no one else: to one,
    as `seal`; to several, under a random key of its own, that key sealed to each."""
    if len(recipients) == 1:
        return seal(recipients[0], plain, job_id)
    if not 1 < len(recipients) < 256:
        raise ValueError("a result is sealed to 1 to 255 keys")
    key, nonce = AESGCM.generate_key(bit_length=256), os.urandom(_NONCE_BYTES)
    head = MAGIC_SEVERAL + bytes([len(recipients)]) + b"".join(seal(each, key, job_id) for each in recipients)
    return head + nonce + AESGCM(key).encrypt(nonce, plain, head + job_id.encode("utf-8"))


def open_any(token: str, job_id: str, sealed: bytes) -> bytes:
    """A result opened with the key presented, whether it was sealed to that key's pair for this job
    or to its standing pair, alone or among several — or `Unsealable`."""
    if not sealed.startswith(MAGIC_SEVERAL):
        return open_sealed(token, job_id, sealed)
    each, at = 32 + OVERHEAD, len(MAGIC_SEVERAL) + 1
    end = at + (sealed[at - 1] if len(sealed) >= at else 0) * each
    if len(sealed) < end + _NONCE_BYTES + 16:
        raise Damaged("not a whole sealed result")
    for start in range(at, end, each):
        for pair in (job_id, _STANDING):
            try:
                key = _open(_private(token, pair), job_id, sealed[start:start + each])
            except Unsealable:
                continue
            try:
                return AESGCM(key).decrypt(sealed[end:end + _NONCE_BYTES], sealed[end + _NONCE_BYTES:],
                                           sealed[:end] + job_id.encode("utf-8"))
            except (InvalidTag, ValueError) as exc:
                raise Damaged("the result was sealed to this key, and is not whole") from exc
    raise Unsealable("the sealed result does not open with this key")


def overhead_of(head: bytes) -> int:
    """How much longer a sealed result is than what it seals, by its first bytes: `OVERHEAD`, or,
    sealed to several keys, theirs."""
    if head.startswith(MAGIC_SEVERAL) and len(head) > len(MAGIC_SEVERAL):
        return len(MAGIC_SEVERAL) + 1 + head[len(MAGIC_SEVERAL)] * (32 + OVERHEAD) + _NONCE_BYTES + 16
    return OVERHEAD
