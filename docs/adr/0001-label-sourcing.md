# 0001 Label sourcing

## Context

The OCR model needs labelled images and nobody will transcribe sticker photos by
hand. Two moments in the product already produce ground truth for free.

## Decision

A scan whose QR decoded is labelled immediately from qr_payload. A scan that failed
is stored unlabelled until POST /scans/{id}/resolution attaches the sticker ID of the
charger the driver actually used. The label_source enum records which path was taken.

## Alternatives considered

Manual annotation is too slow for a signal we already collect. Training only on
decoded scans would teach the model exactly the images it never has to handle.
Pseudo labelling from the model's own output reinforces its existing mistakes.

## Consequences

Labels cost nothing and arrive continuously, but resolution labels are weaker evidence since a
driver can walk to a different charger, which is why lat, lon and gps_accuracy_m are stored to
filter them later. Scans never resolved stay unlabelled, so the set leans towards successes.
