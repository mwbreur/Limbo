# Security Policy

Limbo is a native inference engine that loads model files, executes CPU/GPU
kernels, and can expose an OpenAI-compatible server. Model files, server
configuration, plugins or helper integrations, and network exposure should
be treated as security-sensitive.

## Supported versions

Please report issues against the latest published release or the latest
commit on the default branch. Older snapshots and experimental builds may
not receive fixes.

## Reporting a vulnerability

Report suspected vulnerabilities privately through
[GitHub Private Vulnerability Reporting](https://github.com/mwbreur/Limbo/security/advisories/new).

Do not publish exploit details, model files containing private data, API keys,
tokens, hostnames, or server logs in public issues. If private reporting is
unavailable, open an issue asking for a private channel without technical
details.

Include the affected version/commit, operating system, GPU/CUDA details when
relevant, build options, server exposure/configuration, minimal reproduction,
expected and actual behaviour, and security impact.

## Safe testing

- Test only on systems and networks you own or are authorised to assess.
- Do not expose an inference server to untrusted networks without appropriate
  authentication and network controls.
- Treat model files and downloaded artifacts as untrusted until verified.
- Never include real credentials, private prompts, or customer data in a
  reproduction.
- Do not interpret performance or hardware compatibility reports as security
  vulnerabilities unless they demonstrate a security impact.

## Response

This is an independently maintained project with best-effort response. There
is no bug-bounty programme or guaranteed response time. Valid reports will be
acknowledged when practical and disclosure coordinated after a fix or
mitigation is available.