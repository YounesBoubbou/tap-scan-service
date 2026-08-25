# 0003 Validation split and promotion gate

## Context

A fine-tuned model is only worth shipping if we can show it is better. One failed scan
attempt produces several near identical frames from the same phone seconds apart.

## Decision

Split by device and capture time, never randomly. The holdout is made of the most
recently seen devices, falling back to a time split when there is only one device.
Score CER and exact match, overall and on the hard cases where qr_decode_success was
false. Promote only if hard case exact match improves and overall CER does not regress.

## Alternatives considered

A random split puts near duplicate frames on both sides and inflates every number. Cross
validation costs several fine tuning runs for a take home. Gating on overall accuracy alone
would promote a model that only improved on scans the QR decoder already handles for free.

## Consequences

The holdout is small, so metrics are noisy early on. The gate is strict and refuses ties, so a model
that is merely equal never ships. The first model always promotes, having no baseline to beat.
