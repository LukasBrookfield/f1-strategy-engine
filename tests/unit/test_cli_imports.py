import subprocess
import sys


def test_cli_import_skips_heavy_dependencies():
    """`f1se --help` must not pay for fastf1 or scikit-learn."""
    code = (
        "import sys, f1_strategy_engine.cli; "
        "print('fastf1' in sys.modules, 'sklearn' in sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.split() == ["False", "False"]
