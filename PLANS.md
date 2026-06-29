# ExecPlan protocol

Every substantial Codex task must create or update an active ExecPlan with:

- Objective
- Scope
- Non-goals
- Context
- Safety impact
- Design
- Files expected to change
- Implementation milestones
- Test plan
- Observability impact
- Migration impact
- Rollback
- Acceptance criteria
- Decision log
- Progress checklist
- Discovered issues
- Final evidence

Workflow: keep one small objective per plan, implement incrementally, run checks, update documentation and changelog, record command output, and move from `active/` to `completed/` only when acceptance criteria pass.
