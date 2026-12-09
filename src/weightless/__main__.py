"""Allow running the CLI as ``python -m weightless``."""

from weightless.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
