"""python -m server [--host 127.0.0.1] [--port 8765]  -- starts the local web app."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main():
    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")  # local only: nothing is exposed to the network
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    from server.app import app

    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
