"""Which default of the engine keeps the performer in the sound?   python -m tests.e33_settings <models> name="settings" ...   (inside ML/)"""
import sys
from pathlib import Path

from zvista import hear


def main(models, *trials):
    for t in trials:
        name, settings = t.split("=", 1)
        rows = hear.judge(Path(models).resolve(), 2, 30.0, settings, keep=hear.OUT / f"settings_{name}")
        hear.show(name, rows)


if __name__ == "__main__":
    main(*sys.argv[1:])
