"""Bound the process tree while preserving the inherited host-lock descriptor."""
import os
import signal
import subprocess
import sys


def main():
    seconds, *command = sys.argv[1:]
    with subprocess.Popen(command, start_new_session=True, close_fds=False) as process:
        try:
            return process.wait(timeout=int(seconds))
        except (KeyboardInterrupt, subprocess.TimeoutExpired):
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            return 124


if __name__ == "__main__":
    sys.exit(main())
