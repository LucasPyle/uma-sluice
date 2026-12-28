# Security Policy

## Scope & Threat Model

Before filing a report, please review [THREAT_MODEL.md](THREAT_MODEL.md), which documents:

- The single-UID local daemon trust boundary (`0700` directory, `0600` Unix socket, `LOCAL_PEERTOKEN` peer verification).
- The `sluice gate` HTTP surface (loopback binding, DNS-rebinding `Host` checks, request smuggling defenses, bearer principal authentication).
- The explicit boundaries and non-guarantees of experimental PrefixWall v2 (`sluice.privacy`).

## Supported Versions

| Version | Supported |
| :--- | :--- |
| `0.2.x` | Yes |
| `< 0.2` | No |

## Reporting a Vulnerability

Please do **not** open a public GitHub issue for security vulnerabilities (such as cross-UID socket access, `sluice gate` HTTP smuggling/auth bypasses, or PrefixWall cross-principal cache leaks).

Instead, use **GitHub Private Vulnerability Reporting** under the **Security** tab of this repository (`Report a vulnerability`). Please include:

- A concise description of the issue and affected component (`daemon`, `gate`, `privacy`, `telemetry`, `subprocess`).
- Minimal reproduction steps or a failing test case.
- Your macOS version, chip architecture, and Python version (if platform-specific).

We aim to acknowledge reports within 72 hours and ship a verified fix with a regression test.
