"""Serialize research builds and model runs on the one shared qualification host."""
import fcntl
import os
import subprocess
import sys
from pathlib import Path

LOCK = Path('/private/tmp') / f'mei-frontier-host-{os.getuid()}.lock'

def main(argv):
    if not argv:
        raise SystemExit('usage: exclusive_host.py PROGRAM [ARG ...]')
    fd = os.open(LOCK, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'r+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        busy = {Path(p.strip()).name for p in subprocess.check_output(['ps','-Ao','comm='],text=True).splitlines()}
        if busy.intersection({'mei','CoCore','inkling','xctest','swift-frontend'}):
            raise SystemExit('Unmanaged build or model process already owns host')
        if subprocess.check_output(['sysctl','-n','kern.memorystatus_vm_pressure_level']).strip()!=b'1':
            raise SystemExit('Host not admitted: memory pressure')
        # Inherit the descriptor across exec so a launcher interruption cannot
        # drop the reservation while its command is running.
        os.set_inheritable(lock.fileno(), True)
        os.execvp(argv[0], argv)

if __name__ == '__main__': main(sys.argv[1:])
