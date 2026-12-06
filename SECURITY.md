# Security policy

## Reporting a vulnerability

Please do **not** open a public issue for security problems. Report them
privately through GitHub's
[private vulnerability reporting](https://github.com/InferGround/inferground/security/advisories/new).

Include the affected version or commit, the build features, a description of
the impact and, if possible, a minimal reproduction. We aim to acknowledge a
report within 3 working days and to agree on a disclosure date with you.

## Supported versions

Only the latest release receives security fixes.

## Deployment notes

- `inferground serve` binds to `127.0.0.1` by default. Exposing it with
  `--host 0.0.0.0` makes it reachable by anyone on the network; set
  `--api-key` and put it behind a reverse proxy with TLS.
- The server loads weights and cached artifacts from local directories with
  the permissions of the user that runs it. Do not point `--model-path` or
  `--cache-dir` at directories that untrusted users can write.
