"""Start the web app:  python -m alpr.ui  [--host 127.0.0.1] [--port 8000] [--device cpu]"""

import argparse
import os

import uvicorn


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--device", default=None, help="cpu, or a GPU index such as 0 (default: GPU if available)")
    args = ap.parse_args()
    if args.device is not None:
        os.environ["ALPR_DEVICE"] = args.device
    print(f"Open http://{args.host}:{args.port} (models load on the first request)")
    uvicorn.run("alpr.ui.server:app", host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
