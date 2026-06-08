"""Enable `python -m claudemnesia`."""

from .adapters.cli.app import main

if __name__ == "__main__":
    raise SystemExit(main())
