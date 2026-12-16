# Security Policy

## Reporting a vulnerability

Do not open a public issue for a security problem. Use GitHub's private
vulnerability reporting: go to the repository's **Security** tab and click
**Report a vulnerability**. That opens a private advisory only the maintainers
can see.

Include what you can:

- the affected commit or release, and the backend (Vulkan generic, BC-250, CPU)
- the component: engine, shader, HTTP server, agent, or CLI
- a minimal reproduction: command line, model or input file, and request body
- what an attacker gets out of it (crash, out-of-bounds read/write, file read,
  code execution, leaked prompt or key)
- logs or a sanitizer trace, if you have one

## What is in scope

- `p36`, `p36-server`, `p36-agent`, `p36-stage` and the Vulkan shaders
- memory-safety bugs in model, GGUF or BCQ loading
- the HTTP API: request parsing, authentication, path handling, SSE and disk KV
  cache files
- the agent's tool execution and workspace jail
- secrets leaking into logs, traces, or disk cache files

Model quality, prompt-injection through model output, and denial of service
from intentionally huge inputs are interesting but lower priority; say what you
found and let us judge.

## What to expect

This is a small project with no bug bounty. Reports are handled on a
best-effort basis. We will confirm the report, work on a fix, and coordinate
disclosure with you. Credit in the release notes if you want it.

## Supported versions

Fixes land on `main`. Older tags and packaging snapshots do not get separate
backports unless a maintainer says otherwise.
