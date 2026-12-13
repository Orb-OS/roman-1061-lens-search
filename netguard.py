"""In-process network guard for the scoring and grading stages (Security disposition N4, 11 Dec 2026).

install() replaces the socket entry points that reach the network so that any attempt raises NetworkBlocked,
with exactly one exception: an address of exactly ('::1', 0). It is installed as the ProcessPoolExecutor
initializer, so every scoring worker runs guarded; only the fetch stage (parent process threads) uses the network.
"""
import socket

ALLOWED = ("::1", 0)
_installed = [False]


class NetworkBlocked(OSError):
    pass


def _allowed(address):
    return isinstance(address, tuple) and len(address) >= 2 and tuple(address[:2]) == ALLOWED


def install():
    if _installed[0]:
        return
    S = socket.socket

    def guard(name, orig):
        def f(self, address, *a, **k):
            if not _allowed(address):
                raise NetworkBlocked("network blocked in scoring stage: %s %r" % (name, address))
            return orig(self, address, *a, **k)
        return f

    S.connect = guard("connect", S.connect)
    S.connect_ex = guard("connect_ex", S.connect_ex)
    S.bind = guard("bind", S.bind)
    _sendto = S.sendto

    def sendto(self, data, *a):
        if not _allowed(a[-1] if a else None):
            raise NetworkBlocked("network blocked in scoring stage: sendto")
        return _sendto(self, data, *a)
    S.sendto = sendto

    def create_connection(address, *a, **k):
        if not _allowed(address):
            raise NetworkBlocked("network blocked in scoring stage: create_connection %r" % (address,))
        return _cc(address, *a, **k)
    _cc = socket.create_connection
    socket.create_connection = create_connection

    def getaddrinfo(host, port, *a, **k):
        if (host, port) != ALLOWED:
            raise NetworkBlocked("network blocked in scoring stage: getaddrinfo %r" % (host,))
        return _gai(host, port, *a, **k)
    _gai = socket.getaddrinfo
    socket.getaddrinfo = getaddrinfo
    _installed[0] = True
