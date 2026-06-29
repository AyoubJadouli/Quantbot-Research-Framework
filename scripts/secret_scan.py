from __future__ import annotations
import re
import sys
from pathlib import Path

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else '.')
PATTERNS = [re.compile(r'AKIA[0-9A-Z]{16}'), re.compile(r'(?i)binance[_-]?(api|secret)["\']?\s*[:=]\s*["\'][A-Za-z0-9]{20,}'), re.compile(r'(?i)password\s*=\s*[^\s]+')]
violations = []
for path in ROOT.rglob('*'):
    if any(part in {'.git','.venv','__pycache__','.pytest_cache','dist','build'} for part in path.parts):
        continue
    if path.is_file() and path.suffix not in {'.png','.jpg','.jpeg','.gif','.sqlite3','.gz','.joblib'}:
        try:
            text = path.read_text(encoding='utf-8')
        except Exception:
            continue
        for pat in PATTERNS:
            if pat.search(text):
                violations.append(str(path))
                break
if violations:
    print('secret_scan=FAIL ' + ','.join(violations))
    sys.exit(1)
print('secret_scan=PASS')
