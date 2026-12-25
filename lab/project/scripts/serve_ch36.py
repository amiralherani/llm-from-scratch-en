"""CLI CH36: input from stdin or an HTTP service on loopback only.

Run from the project root with PYTHONPATH=src; do not give secrets in the model's inputs.
"""
from __future__ import annotations

import argparse
import sys

from arabic_llm.serving_http import LOOPBACK, LocalServingHTTPServer
from arabic_llm.serving_protocol import (
    MAX_BODY_BYTES, ProtocolError, encode_response, error_response, parse_request,
    validate_worker_response,
)


def _write(response: dict) -> int:
    sys.stdout.buffer.write(encode_response(response) + b"\n")
    sys.stdout.buffer.flush()
    return 0 if response.get("status") == "ok" else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-pending", type=int, default=4)
    parser.add_argument("--startup-timeout-s", type=float, default=45.0)
    parser.add_argument("--generation-timeout-s", type=float, default=5.0)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("generate", help="read one versioned JSON request from stdin")
    serve = modes.add_parser("serve", help="listen only on 127.0.0.1")
    serve.add_argument("--port", type=int, default=8765)
    serve.add_argument("--max-handlers", type=int, default=8)
    serve.add_argument("--read-timeout-s", type=float, default=3.0)
    args = parser.parse_args(argv)

    # we reject the input before importing/loading the model or starting the worker.
    request = None
    if args.mode == "generate":
        try:
            request = parse_request(sys.stdin.buffer.read(MAX_BODY_BYTES+1))
        except ProtocolError as ex:
            return _write(error_response(ex.code))

    from arabic_llm.serving_model import make_model_backend
    from arabic_llm.serving_worker import ServingSupervisor
    try:
        with ServingSupervisor(
            make_model_backend, max_pending=args.max_pending,
            startup_timeout_s=args.startup_timeout_s,
            generation_timeout_s=args.generation_timeout_s,
        ) as supervisor:
            if args.mode == "generate":
                response = supervisor.submit(request)
                try:
                    validate_worker_response(response, request.request_id)
                    return _write(response)
                except ProtocolError as ex:
                    return _write(error_response(ex.code, request.request_id))
            with LocalServingHTTPServer(
                supervisor.submit, port=args.port, max_handlers=args.max_handlers,
                read_timeout_s=args.read_timeout_s,
            ) as server:
                # stderr for the announcement; it does not print the client's or the model's text.
                print(f"Listening on http://{LOOPBACK}:{server.server_address[1]}",
                      file=sys.stderr, flush=True)
                server.serve_forever()
    except KeyboardInterrupt:
        return 130
    except (ValueError, OSError):
        print("Invalid local configuration or unavailable loopback listener.",
              file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
