from __future__ import annotations
import ast
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src/quantbot'
BANNED_DOMAIN = {'pandas','numpy','sklearn','fastapi','typer','quantbot.adapters','quantbot.ui','quantbot.cli','quantbot.execution'}
violations = []
for path in SRC.rglob('*.py'):
    rel = path.relative_to(SRC)
    tree = ast.parse(path.read_text(encoding='utf-8'))
    for node in ast.walk(tree):
        mod = None
        if isinstance(node, ast.Import):
            for alias in node.names:
                mod = alias.name
                if rel.parts[0] == 'domain' and any(mod == b or mod.startswith(b + '.') for b in BANNED_DOMAIN):
                    violations.append(f'{rel}: domain imports {mod}')
        elif isinstance(node, ast.ImportFrom) and node.module:
            mod = node.module
            if rel.parts[0] == 'domain' and any(mod == b or mod.startswith(b + '.') for b in BANNED_DOMAIN):
                violations.append(f'{rel}: domain imports {mod}')
            if rel.parts[0] == 'supervisor' and ('broker' in mod or 'execution.paper_broker' in mod):
                violations.append(f'{rel}: supervisor imports broker primitive {mod}')
# mainnet order endpoint scan
for path in SRC.rglob('*.py'):
    text = path.read_text(encoding='utf-8')
    if '/api/v3/order' in text or 'sapi' in text.lower():
        violations.append(f'{path.relative_to(ROOT)}: forbidden order endpoint text')
if violations:
    print('\n'.join(violations))
    sys.exit(1)
print('architecture_check=PASS')
