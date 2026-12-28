name: Feature request
description: Propose an adapter, protocol addition, or scheduling improvement
title: "[Feature]: "
labels: ["enhancement"]
body:
  - type: textarea
    id: problem
    attributes:
      label: Problem or workload
      description: What multi-process Apple Silicon workload or runtime are you coordinating?
    validations:
      required: true
  - type: textarea
    id: proposal
    attributes:
      label: Proposed design
      description: How should Sluice handle this while keeping the core zero-dependency and fail-closed?
    validations:
      required: true
