# Contributing to `uma-sluice`

Thanks for your interest in improving `uma-sluice`. This project aims to stay small, zero-dependency, empirically verified, and easy to read end-to-end.

## Design Principles

1. **Zero required dependencies:** Core daemon, telemetry, protocol, gate, KV pricing, and CLI must remain pure Python 3.11+ stdlib. Runtime integrations (`mlx`, `torch`) are always optional and lazy-imported.
2. **Kernel-as-Witness:** Never trust client-reported freed bytes to unlock memory ceilings — verify capacity via OS telemetry.
3. **Fail closed:** Unavailable telemetry, Rosetta translation, malformed wire frames, or unsupported privacy backends must deny or reject rather than guessing healthy state.
4. **Honest scope:** Every claim in `README.md`, `PROTOCOL.md`, and `THREAT_MODEL.md` must match tested behavior.

## Local Setup & Verification

```bash
git clone https://github.com/LucasPyle/uma-sluice.git
cd uma-sluice
pip install -e .
```

Run the full test suite (includes the 50,000-transition independent accounting oracle and red-team regressions):

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

Run the deterministic 3-process simulation benchmark:

```bash
PYTHONPATH=src python3 benchmarks/three_processes.py --mode sim
```

On Apple Silicon with `mlx` installed, you can also run the real 3-process Metal GPU benchmark (uses a safe controlled headroom ceiling above current usage):

```bash
PYTHONPATH=src python3 benchmarks/three_processes.py --mode metal
```

Inspect live macOS telemetry on your machine:

```bash
sluice doctor --json
```

## Pull Request Checklist

- Keep changes focused and well-scoped.
- Add regression tests in `tests/` for any bug fix or protocol/accounting change.
- If modifying the NDJSON wire protocol, update [PROTOCOL.md](PROTOCOL.md) and [protocol/fixtures/v1_conformance.jsonl](protocol/fixtures/v1_conformance.jsonl).
- If modifying trust boundaries or privacy modes, update [THREAT_MODEL.md](THREAT_MODEL.md).
- Ensure CI passes on both `macos-15` (Python 3.11–3.13) and `ubuntu-latest`.
