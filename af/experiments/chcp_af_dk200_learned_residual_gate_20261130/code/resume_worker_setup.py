"""Resume the learned gate with one PyTorch initialization per worker."""

from functools import lru_cache
from pathlib import Path
import sys

import run_learned_gate


bilateral = run_learned_gate.parent.source.language.bilateral
bilateral.torch_modules = lru_cache(maxsize=1)(bilateral.torch_modules)

if __name__ == "__main__":
    run_learned_gate.main(Path(sys.argv[1]).resolve())
