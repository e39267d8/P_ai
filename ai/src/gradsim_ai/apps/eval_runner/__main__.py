"""Module execution hook for ``python -m gradsim_ai.apps.eval_runner``."""

from gradsim_ai.apps.eval_runner.main import main

if __name__ == "__main__":
    raise SystemExit(main())
