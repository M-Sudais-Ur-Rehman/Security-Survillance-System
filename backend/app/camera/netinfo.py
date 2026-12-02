"""Which address should phones use to reach this server? (The dashboard is often opened as
https://localhost, which is useless on a phone.)"""
import ipaddress
import socket

from ..config import settings


def lan_ips() -> list[str]:
    ips: list[str] = []
    try:  # the interface that routes to the internet / LAN (no packet is actually sent)
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            ips.append(s.getsockname()[0])
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.append(info[4][0])
    except OSError:
        pass
    out = []
    for ip in ips:
        try:
            a = ipaddress.ip_address(ip)
        except ValueError:
            continue
        if a.is_loopback or a.is_link_local or ip in out:
            continue
        out.append(ip)
    # private LAN ranges first (192.168.x / 10.x / 172.16-31.x)
    return sorted(out, key=lambda ip: (not ipaddress.ip_address(ip).is_private, ip))


def phone_base_url(request_host: str | None = None) -> str:
    """https://<lan-ip>:<port> unless PUBLIC_HOST is set, or the request already came in on a LAN address."""
    if settings.public_host:
        host = settings.public_host
    elif request_host and request_host.split(":")[0] not in ("localhost", "127.0.0.1", "::1", "[::1]"):
        host = request_host
        if ":" not in host and settings.server_port not in (80, 443):
            host = f"{host}:{settings.server_port}"
    else:
        ips = lan_ips()
        host = f"{ips[0] if ips else 'localhost'}:{settings.server_port}"
    return f"{settings.server_scheme}://{host}"


def server_info(request_host: str | None = None) -> dict:
    base = phone_base_url(request_host)
    return {"lan_ips": lan_ips(), "port": settings.server_port, "scheme": settings.server_scheme,
            "phone_base_url": base, "sensor_page": f"{base}/sensor/"}
