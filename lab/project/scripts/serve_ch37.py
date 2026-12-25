"""Strictly local CLI/HTTP for the CH37 smoke model (not a chat assistant or a production service)."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from arabic_llm.serving_http import LocalServingHTTPServer, LOOPBACK
from arabic_llm.serving_protocol import (
    MAX_BODY_BYTES, ProtocolError, encode_response, error_response, parse_request,
    validate_worker_response,
)
from arabic_llm.serving_worker import ServingSupervisor

ROOT = Path(__file__).resolve().parents[1]


def write_response(response: dict) -> int:
    sys.stdout.buffer.write(encode_response(response) + b"\n")
    sys.stdout.buffer.flush()
    return 0 if response.get("status") == "ok" else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path, default=ROOT/"artifacts/ch37")
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("generate", help="read JSON request from stdin")
    serve = modes.add_parser("serve", help="listen on loopback only")
    serve.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)
    request = None
    if args.mode == "generate":
        try:
            request = parse_request(sys.stdin.buffer.read(MAX_BODY_BYTES+1))
        except ProtocolError as err:
            return write_response(error_response(err.code))
    from arabic_llm.capstone_inference import make_capstone_backend
    try:
        with ServingSupervisor(make_capstone_backend,
                               factory_args=(args.artifact_dir.resolve(), ROOT),
                               max_pending=4, startup_timeout_s=45.0,
                               generation_timeout_s=5.0) as supervisor:
            if request is not None:
                result = supervisor.submit(request)
                try:
                    validate_worker_response(result, request.request_id)
                    return write_response(result)
                except ProtocolError as exc:
                    return write_response(error_response(exc.code, request.request_id))
            with LocalServingHTTPServer(supervisor.submit, port=args.port) as server:
                print(f"Listening on http://{LOOPBACK}:{server.server_address[1]}",
                      file=sys.stderr, flush=True)
                server.serve_forever()
    except KeyboardInterrupt:
        return 130
    except (ValueError, OSError):
        print("Invalid local configuration or unavailable loopback listener.",
              file=sys.stderr, flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
