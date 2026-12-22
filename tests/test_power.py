"""power.py is a script, so run it and check the numbers the README quotes."""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_power():
    return subprocess.run([sys.executable, str(ROOT / "power.py")], capture_output=True, text=True, check=True,
                          cwd=ROOT).stdout


def test_users_needed_for_80_percent_power_at_the_typical_lift():
    out = run_power()
    n = int(re.search(r"lift 0\.377: ([\d,]+)", out).group(1).replace(",", ""))
    assert 8200 <= n <= 8400                          # README: about 8,300 users per headline


def test_larger_lifts_need_fewer_users():
    out = run_power()
    n = [int(re.search(rf"lift {d}: ([\d,]+)", out).group(1).replace(",", "")) for d in ("0.200", "0.377", "0.600")]
    assert n[0] > n[1] > n[2]
