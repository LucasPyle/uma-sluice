name: Bug report
description: Report an accounting bug, daemon crash, gate issue, or macOS telemetry mismatch
title: "[Bug]: "
labels: ["bug"]
body:
  - type: textarea
    id: summary
    attributes:
      label: What happened?
      description: Clear, concise description of the unexpected behavior.
    validations:
      required: true
  - type: textarea
    id: repro
    attributes:
      label: Reproduction steps
      description: Commands, Python snippet, or curl call to reproduce.
    validations:
      required: true
  - type: textarea
    id: doctor
    attributes:
      label: "`sluice doctor --json` output"
      description: Paste output from `sluice doctor --json` (feel free to omit process names if preferred).
      render: json
  - type: input
    id: env
    attributes:
      label: Environment
      placeholder: "e.g., M4 Max 128 GiB, macOS 15.4, Python 3.12, mlx 0.25"
    validations:
      required: true
