"""Discover both test_*.py and check_*.py modules in this source checkout."""

import sys
from pathlib import Path


def load_tests(loader, tests, pattern):
    checks = Path(__file__).resolve().parent
    source = str(checks.parent / "src")
    if source not in sys.path:
        sys.path.insert(0, source)
    patterns = ("test*.py", "check_*.py") if pattern in (None, "test*.py") else (pattern,)
    for name_pattern in patterns:
        tests.addTests(loader.discover(checks, pattern=name_pattern, top_level_dir=checks.parent))
    return tests
