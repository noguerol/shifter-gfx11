#!/usr/bin/env python3
"""Run one benchmark or server, guarding only its own process group on the APU."""
import fcntl, os, signal, subprocess, sys, time
from pathlib import Path

lock = open(Path.home() / '.shifter-gfx11.lock', 'a')
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

def check():
    ram = int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:'))) // 1024
    temp = max((int(f.read_text()) for f in Path('/sys/class/drm').glob('card*/device/hwmon/*/temp1_input')), default=0) / 1000
    if ram < int(os.getenv('HX_MIN_MIB', '1536')) or temp >= 93:
        raise SystemExit(f'Guard: {ram} MiB available, GPU {temp} C')
    ac = Path('/sys/class/power_supply/ACAD/online')
    if ac.exists() and ac.read_text().strip() != '1':
        raise SystemExit('Guard: unplugged')
    if Path('/run/inference-profile').exists() and Path('/run/inference-profile').read_text().strip() != 'on':
        raise SystemExit('Guard: missing AC/terminal profile')
    return ram, temp

low, high = check()
signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
p = subprocess.Popen(sys.argv[1:], start_new_session=True)
try:
    while p.poll() is None:
        ram, temp = check()
        low, high = min(low, ram), max(high, temp)
        time.sleep(.25)
    sys.exit(p.returncode)
finally:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try: os.killpg(p.pid, sig)
        except ProcessLookupError: break
        time.sleep(.4)
    p.wait()
    print(f'Guard: min available {low} MiB, max GPU {high} C', file=sys.stderr)
