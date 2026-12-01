"""Pictures a provider answers with a link, fetched by the pool and returned inside the answer (S21).

Some hosted APIs answer a picture request with a link to their own storage rather than the
picture (xAI and Together by default; OpenRouter, DeepInfra when asked). The pool fetches each link
and puts the picture in its place as `b64_json`, so an app always receives its pictures inside the
answer and never reaches into a provider's storage.

The link comes from the provider's answer, and no provider documents the host its links are on, so
what is fetched is held to rules rather than to a list of hosts:

- `https` only, on the default port, with no user name or password in it;
- the host's every address public (`is_global`) — never loopback, a private network, link-local or
  the like, nor an IPv6 address that carries one inside it (IPv4-mapped, -compatible or -translated,
  NAT64, 6to4, Teredo) or a site-local one — and the connection made to the address that was
  checked, with the host's name used only for TLS, so a name that resolves differently a moment
  later reaches nothing new; a connection is never kept for another link, whose name its
  certificate was not checked for;
- no redirect followed; an answer that is not a picture, is compressed, or is larger than
  `MOST_PICTURE_BYTES`, refused; the whole fetch within `FETCH_TIMEOUT_S`.

A link that cannot be fetched is left as the provider gave it, and the answer says so in
`X-GPM-Picture-Links`: the pictures are paid for, and an app that can still use the link loses
nothing.
"""

from __future__ import annotations

import asyncio
import base64
import ipaddress
import json
import socket
from typing import Any, Optional
from urllib.parse import urlsplit, urlunsplit

import httpx

#: The largest picture fetched, in bytes: well above the largest any provider documents.
MOST_PICTURE_BYTES = 40_000_000
FETCH_TIMEOUT_S = 60.0
#: An answer larger than this is parsed and written in a worker thread, never on the event loop.
_OFF_LOOP_BYTES = 1_000_000
#: Some providers' storage refuses a request with no User-Agent.
_USER_AGENT = "gpm-router"


class LinkRefused(Exception):
    """A link the pool will not fetch, or could not; `why` is a short fixed reason."""

    def __init__(self, why: str):
        super().__init__(why)
        self.why = why


def _checked_url(link: str) -> tuple[str, str]:
    """(the host's name, the path and query to ask), or `LinkRefused`."""
    try:
        parts = urlsplit(link)
        port = parts.port
    except ValueError:
        raise LinkRefused("the link is not a URL") from None
    if parts.scheme != "https":
        raise LinkRefused("the link is not https")
    if parts.username is not None or parts.password is not None:
        raise LinkRefused("the link carries a user name or password")
    if port not in (None, 443):
        raise LinkRefused("the link names a port other than https's own")
    if not parts.hostname:
        raise LinkRefused("the link names no host")
    return parts.hostname, urlunsplit(("", "", parts.path or "/", parts.query, ""))


_SITE_LOCAL = ipaddress.ip_network("fec0::/10")
_NAT64 = (ipaddress.ip_network("64:ff9b::/96"), ipaddress.ip_network("64:ff9b:1::/48"))
_SIIT = ipaddress.ip_network("::ffff:0:0:0/96")
_COMPATIBLE = ipaddress.ip_network("::/96")


def _public(address: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Whether an address is public, and so is any IPv4 address an IPv6 one carries inside it."""
    if not address.is_global:
        return False
    if isinstance(address, ipaddress.IPv4Address):
        return True
    if address in _SITE_LOCAL:
        return False
    inside: list[ipaddress.IPv4Address] = []
    if address.ipv4_mapped is not None:
        inside.append(address.ipv4_mapped)
    if address.sixtofour is not None:
        inside.append(address.sixtofour)
    if address.teredo is not None:
        inside.extend(address.teredo)
    if any(address in net for net in (*_NAT64, _SIIT, _COMPATIBLE)):
        inside.append(ipaddress.IPv4Address(int(address) & 0xFFFFFFFF))
    return all(v4.is_global for v4 in inside)


async def _public_address(host: str) -> str:
    """One address of `host`, after checking that every address it has is public."""
    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        literal = None
    if literal is not None:
        addresses = [literal]
    else:
        try:
            found = await asyncio.get_running_loop().getaddrinfo(host, 443, type=socket.SOCK_STREAM)
        except OSError:
            raise LinkRefused("the link's host does not resolve") from None
        addresses = [ipaddress.ip_address(entry[4][0].split("%", 1)[0]) for entry in found]
    if not addresses:
        raise LinkRefused("the link's host does not resolve")
    for address in addresses:
        if not _public(address):
            raise LinkRefused("the link's host has an address that is not public")
    return str(addresses[0])


async def fetch(client: httpx.AsyncClient, link: str) -> bytes:
    """The picture behind one link, under the module's rules, or `LinkRefused`."""
    host, target = _checked_url(link)
    address = await _public_address(host)
    netloc = f"[{address}]" if ":" in address else address
    request = client.build_request(
        "GET", f"https://{netloc}{target}",
        headers={"Host": host, "User-Agent": _USER_AGENT, "Accept": "image/*", "Accept-Encoding": "identity"},
        extensions={"sni_hostname": host, "timeout": {"connect": 10.0, "read": 30.0, "write": 10.0, "pool": 10.0}},
    )
    try:
        async with asyncio.timeout(FETCH_TIMEOUT_S):
            response = await client.send(request, stream=True, follow_redirects=False)
            try:
                if response.status_code != 200:
                    raise LinkRefused(f"the link answered {response.status_code}")
                kind = (response.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
                if not kind.startswith("image/"):
                    raise LinkRefused("the link's answer is not a picture")
                if (response.headers.get("content-encoding") or "identity").strip().lower() != "identity":
                    raise LinkRefused("the link's answer is compressed")
                held = bytearray()
                async for chunk in response.aiter_raw():
                    held.extend(chunk)
                    if len(held) > MOST_PICTURE_BYTES:
                        raise LinkRefused("the picture is larger than the pool fetches")
                return bytes(held)
            finally:
                await response.aclose()
    except TimeoutError:
        raise LinkRefused("the link took too long to answer") from None
    except httpx.HTTPError:
        raise LinkRefused("the link could not be reached") from None


async def inline_pictures(client: httpx.AsyncClient, answer: bytes) -> tuple[bytes, Optional[str]]:
    """The answer with every picture given by link put inside it as `b64_json`, and — where any
    link was left as it came — why, for `X-GPM-Picture-Links`. An answer with no links is
    returned byte for byte as it came."""
    try:
        parsed: Any = await asyncio.to_thread(json.loads, answer) if len(answer) > _OFF_LOOP_BYTES else json.loads(answer)
    except ValueError:
        return answer, None
    data = parsed.get("data") if isinstance(parsed, dict) else None
    if not isinstance(data, list):
        return answer, None
    linked = [item for item in data if isinstance(item, dict) and isinstance(item.get("url"), str)
              and "b64_json" not in item]
    if not linked:
        return answer, None
    results = await asyncio.gather(*(fetch(client, item["url"]) for item in linked), return_exceptions=True)
    left: list[str] = []
    for item, result in zip(linked, results, strict=True):
        if isinstance(result, LinkRefused):
            left.append(result.why)
            continue
        if isinstance(result, BaseException):
            left.append("the link could not be fetched")
            continue
        item["b64_json"] = await asyncio.to_thread(lambda data=result: base64.b64encode(data).decode("ascii"))
        del item["url"]
    said = None
    if left:
        said = f"{len(left)} of {len(linked)} left as links: " + "; ".join(dict.fromkeys(left))
    return await asyncio.to_thread(_dumps, parsed), said


def _dumps(value: Any) -> bytes:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
