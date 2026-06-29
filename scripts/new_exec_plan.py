from pathlib import Path
import sys
name=sys.argv[1] if len(sys.argv)>1 else 'new-plan'
Path('docs/exec-plans/active').mkdir(parents=True, exist_ok=True)
Path(f'docs/exec-plans/active/{name}.md').write_text('# ExecPlan\n', encoding='utf-8')
