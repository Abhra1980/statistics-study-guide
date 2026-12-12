"""
Run every chapter script (chNN_*.py) in order and report PASS / FAIL for each.

Usage:
    python3 run_all.py        # just PASS / FAIL per script and a summary
    python3 run_all.py -v     # also print each script's full output

A script PASSES if it finishes without an error (exit code 0) within the time limit.
"""
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TIME_LIMIT = 300  # seconds per script
verbose = "-v" in sys.argv or "--verbose" in sys.argv

scripts = sorted(HERE.glob("ch[0-9][0-9]*.py"))
if not scripts:
    sys.exit("No chNN_*.py scripts found next to run_all.py")

print(f"Running {len(scripts)} scripts with {sys.executable}\n")
failed = []
start_all = time.time()

for script in scripts:
    start = time.time()
    try:
        result = subprocess.run([sys.executable, str(script)], cwd=HERE, capture_output=True,
                                text=True, timeout=TIME_LIMIT)
        ok = result.returncode == 0
        output, errors = result.stdout, result.stderr
    except subprocess.TimeoutExpired:
        ok, output, errors = False, "", f"Timed out after {TIME_LIMIT} seconds"
    seconds = time.time() - start

    print(f"{'PASS' if ok else 'FAIL'}  {script.name:<52} {seconds:5.1f}s")
    if verbose:
        print(output)
    if not ok:
        failed.append(script.name)
        # Show the last few lines of the error so you can see what went wrong.
        tail = "\n".join(errors.strip().splitlines()[-8:])
        print("      " + tail.replace("\n", "\n      "))

figures = list((HERE / "figures").glob("*.png"))
print("\n" + "=" * 65)
print(f"Summary: {len(scripts) - len(failed)} passed, {len(failed)} failed "
      f"({time.time() - start_all:.1f}s total)")
print(f"Figures in {HERE / 'figures'}: {len(figures)} PNG files")
if failed:
    print("Failed scripts:", ", ".join(failed))
    sys.exit(1)
