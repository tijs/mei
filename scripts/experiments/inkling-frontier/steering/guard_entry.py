"""Allow the existing guard to reap its owned server on cancellation."""
import runpy
import signal
import sys


def terminate(signum, frame):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    raise SystemExit(128 + signum)


signal.signal(signal.SIGTERM, terminate)
sys.argv.pop(0)
runpy.run_path(sys.argv[0], run_name="__main__")
