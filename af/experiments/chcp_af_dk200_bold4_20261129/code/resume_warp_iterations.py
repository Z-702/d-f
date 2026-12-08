"""Resume BOLD extraction with a higher iteration ceiling on inverse-warp retry."""
from pathlib import Path
import sys

import run_dk200
import dk_bold

Warp = dk_bold.AF.BatchFslWarp


class RetryWarp(Warp):
    def transform(self, points):
        try:
            return super().transform(points)
        except ValueError as error:
            if not str(error).startswith("Pull-map inversion did not converge:"):
                raise
            maximum = self.max_iterations
            self.max_iterations = max(maximum * 4, 96)
            try:
                mapped = super().transform(points)
                print(f"Warp retry passed: {self.path}; residual={self.stats['max_pull_residual_mm']:.9g} mm",
                      flush=True)
                return mapped
            finally:
                self.max_iterations = maximum


dk_bold.AF.BatchFslWarp = RetryWarp

if __name__ == "__main__":
    run_dk200.main(Path(sys.argv[1]).resolve())
