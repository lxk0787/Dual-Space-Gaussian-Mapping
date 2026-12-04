#!/usr/bin/env python3
"""OpenSSH ProxyCommand via the current terminal's local HTTP proxy.

No credentials are persisted or printed. Invoke only in a network terminal
after loading the project's proxy environment. Reject authenticated proxies.
"""
import os
import select
import socket
import sys
from urllib.parse import urlparse


def main():
    if len(sys.argv)!=3:raise ValueError('expected destination host and port')
    host=sys.argv[1];port=int(sys.argv[2])
    if not host or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-' for c in host) or not 1<=port<=65535:
        raise ValueError('invalid SSH destination')
    proxy=urlparse(os.environ.get('HTTPS_PROXY',os.environ.get('https_proxy','')))
    if proxy.scheme!='http' or proxy.hostname not in ('127.0.0.1','localhost') or proxy.username or proxy.password:
        raise ValueError('unauthenticated local HTTP proxy environment required')
    with socket.create_connection((proxy.hostname,proxy.port or 80),timeout=20) as stream:
        stream.sendall(f'CONNECT {host}:{port} HTTP/1.1\r\nHost: {host}:{port}\r\n\r\n'.encode('ascii'))
        header=b''
        while not header.endswith(b'\r\n\r\n'):
            value=stream.recv(1)
            if not value or len(header)>16384:raise RuntimeError('proxy CONNECT failed')
            header+=value
        if header.split(b'\r\n')[0].split()[1]!=b'200':raise RuntimeError('proxy CONNECT rejected')
        stream.settimeout(None)
        while True:
            ready,_,_=select.select([stream,0],[],[])
            if stream in ready:
                data=stream.recv(65536)
                if not data:return
                offset=0
                while offset<len(data):offset+=os.write(1,data[offset:])
            if 0 in ready:
                data=os.read(0,65536)
                if not data:return
                stream.sendall(data)


if __name__=='__main__':main()
