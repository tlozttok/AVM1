import argparse
from pathlib import Path

from .server import HostInfoServer


def main():
    parser = argparse.ArgumentParser(description="Read-only host information on 127.0.0.1 (HTTPS)")
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--cert", required=True, type=Path)
    parser.add_argument("--key", required=True, type=Path)
    parser.add_argument("--policy", required=True, type=Path)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("port must be between 1 and 65535")
    try:
        server = HostInfoServer(args.port, args.cert, args.key, args.policy)
    except (OSError, ValueError):
        parser.error("check policy, certificate, private key and loopback port")
    with server:
        print(f"Listening on https://127.0.0.1:{args.port}/rpc", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
