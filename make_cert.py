"""Generate a self-signed TLS certificate for Spelling Bee Studio.

Why: browsers only allow microphone access on a *secure* origin (HTTPS or
localhost). This makes remote HTTPS origins secure, so the mic works on every
device on your network. First visit shows one "your connection isn't private"
warning per browser — click **Advanced -> Proceed** once and it's remembered.

The certificate cannot be valid for *any* name the browser could show (the
name you type must appear in the cert's SAN list, and a wildcard like
`*.foo` only covers one label). So this builds the broadest useful list:

    localhost, 127.0.0.1, <this machine's hostname>, <FQDN>,
    *.local, *.localdomain, *.lan, <current LAN IP>

That covers `localhost`, `shoryuken-linux`, `shoryuken-linux.local`, and the
LAN IP of the machine it is generated on. Add more names with arguments:

    python make_cert.py                 # create if missing (idempotent)
    python make_cert.py myhost mybox    # also include these names
    python make_cert.py --force         # regenerate now

Valid for 10 years. If the machine's LAN IP changes, re-run with `--force`.
"""

from __future__ import annotations

import datetime as dt
import ipaddress
import os
import socket
import sys

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "certs")
CRT = os.path.join(OUT_DIR, "server.crt")
KEY = os.path.join(OUT_DIR, "server.key")
EXTRA_HOSTS_FILE = os.path.join(OUT_DIR, "extra_hosts.txt")
DAYS = 10 * 365


def read_extra_hosts() -> list[str]:
    """Hostnames that must be covered no matter which machine regenerates the
    cert (one per line, # comments allowed). E.g. both machines of a pair."""
    hosts: list[str] = []
    if os.path.exists(EXTRA_HOSTS_FILE):
        for line in open(EXTRA_HOSTS_FILE):
            line = line.split("#", 1)[0].strip()
            if line and line not in hosts:
                hosts.append(line)
    return hosts


def lan_ip() -> str | None:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip if ipaddress.ip_address(ip).is_private else None
    except Exception:
        return None


def default_hosts() -> list[str]:
    """Every plausible name for this machine, in one list (deduplicated)."""
    hosts = ["localhost", "127.0.0.1"]
    try:
        hosts.append(socket.gethostname())
        hosts.append(socket.getfqdn())
    except Exception:
        pass
    hosts += ["*.local", "*.localdomain", "*.lan"]
    ip = lan_ip()
    if ip:
        hosts.append(ip)
    seen: list[str] = []
    for h in hosts:
        if h and h not in seen:
            seen.append(h)
    return seen


def build_cert(hosts: list[str]) -> tuple[ec.EllipticCurvePrivateKey, x509.Certificate]:
    key = ec.generate_private_key(ec.SECP256R1())
    real = [h for h in hosts
            if not h.startswith("*.") and h != "localhost" and not h.replace(".", "").isdigit()]
    cn = real[0] if real else hosts[0]
    subject = x509.Name([
        x509.NameAttribute(NameOID.COMMON_NAME, cn),
        x509.NameAttribute(NameOID.ORGANIZATION_NAME, "Spelling Bee Studio"),
    ])
    now = dt.datetime.now(dt.timezone.utc)
    san = []
    for h in hosts:
        if h.startswith("*."):
            san.append(x509.DNSName(h))
            continue
        try:
            san.append(x509.IPAddress(ipaddress.ip_address(h)))
        except ValueError:
            san.append(x509.DNSName(h))
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - dt.timedelta(hours=1))
        .not_valid_after(now + dt.timedelta(days=DAYS))
        .add_extension(x509.SubjectAlternativeName(san), critical=False)
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .add_extension(
            x509.ExtendedKeyUsage([x509.oid.ExtendedKeyUsageOID.SERVER_AUTH]),
            critical=False,
        )
        .sign(key, hashes.SHA256())
    )
    return key, cert


def write(key: ec.EllipticCurvePrivateKey, cert: x509.Certificate) -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(KEY, "wb") as f:
        f.write(key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.TraditionalOpenSSL,
            serialization.NoEncryption(),
        ))
    with open(CRT, "wb") as f:
        f.write(cert.public_bytes(serialization.Encoding.PEM))


def ensure(force: bool = False, extra: list[str] | None = None) -> bool:
    """Create the cert if it is missing or expired. Returns True if (re)generated."""
    if not force and os.path.exists(CRT) and os.path.exists(KEY):
        try:
            cert = x509.load_pem_x509_certificate(open(CRT, "rb").read())
            if cert.not_valid_after_utc > dt.datetime.now(dt.timezone.utc):
                return False
        except Exception:
            pass  # unreadable -> regenerate
    hosts = default_hosts()
    for h in read_extra_hosts() + list(extra or []):
        if h not in hosts:
            hosts.append(h)
    key, cert = build_cert(hosts)
    write(key, cert)
    san = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    names = ", ".join(str(h.value) for h in san)
    print(f"[cert] {'regenerated' if force else 'generated'} {CRT}")
    print(f"[cert]   covers: {names}")
    print(f"[cert]   valid until {cert.not_valid_after_utc:%Y-%m-%d}  (CN={cert.subject.rfc4514_string()})")
    return True


if __name__ == "__main__":
    args = [a for a in sys.argv[1:]]
    ensure(force="--force" in args, extra=[a for a in args if not a.startswith("-")])
