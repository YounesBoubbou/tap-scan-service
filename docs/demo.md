# Recorded demo run

Real output from one full run on 2026-08-25, kept here so the numbers can be talked through on
a machine that cannot spare the 1.3 GB model download. Reproduce it with the commands in the
README, at seed 5.

## 1. The tests, offline

```
$ pytest -q
31 passed, 1 warning in 2.89s
```

No network, no model download. The route test monkeypatches `model.load`, `model.predict`,
`model.save`, `train.freeze_for_finetune` and `train.train_one_epoch`, so the suite never touches
a checkpoint. Storage is in memory, so it never touches a database.

## 2. Seeding a running service

```
$ python -m scripts.make_synthetic --count 40
seeded 40 scans at http://127.0.0.1:8000, 20 of them hard cases
```

Twenty easy scans arrive with `qr_decode_success: true` and label themselves on ingest from the
QR payload. Twenty hard scans arrive with the decode failed, then get labelled a second later
through `POST /scans/{id}/resolution`, which is the charger reporting which sticker the driver
actually plugged into. Both label sources are free. Nobody hand labels anything.

## 3. Training

```
$ curl -X POST localhost:8000/train -H "content-type: application/json" \
    -d '{"epochs": 3, "learning_rate": 1e-5}'

{
  "version": "v20260825-091721",
  "created_at": "2026-08-25T09:17:21.271731Z",
  "base_version": null,
  "cer": 0.328125,
  "exact_match": 0.0625,
  "hard_case_exact_match": 0.0,
  "promoted": true,
  "n_train": 24,
  "n_holdout": 16
}
```

Twenty four scans to train on, sixteen held out. The holdout is two whole devices the model never
saw, not a random 40 percent, because one failed scan attempt produces several near identical
frames from the same phone seconds apart and a random split puts them on both sides.

## 4. The comparison that matters

Base `microsoft/trocr-base-printed`, scored on the identical sixteen scan holdout:

| | base | fine-tuned |
| --- | --- | --- |
| CER | 0.120 | 0.328 |
| exact match | 0.563 | 0.063 |
| hard case exact match | 0.222 | 0.000 |

Fine-tuning lost on every metric. Two learning rates were tried and neither avoided it: 5e-5 for
one epoch scored 0.000 exact match, 1e-5 for three epochs scored 0.063.

`promoted: true` above is not the gate approving this model. It is the gate having no baseline,
because this was the first version ever recorded. Given the base numbers as the incumbent,
`should_promote` refuses it twice over: hard case exact match fell from 0.222 to 0.000, and CER
regressed from 0.120 to 0.328. It needs both to go the right way.

The honest reading is that twenty four labelled samples cannot move an 84M parameter tail without
damaging the decoder's language prior. The fix is more labels, not more epochs.

## 5. What the hard cases look like

Base TrOCR on freshly rendered crops, before any training:

```
easy  truth=TAP-RTM-SYB7   pred='TAP-RTM-SYB7'   OK
easy  truth=TAP-EIN-DLHZ   pred='TAP-EIN-DLHZ'   OK
easy  truth=TAP-AMS-R2GR   pred='TAP-AMS-R2GR'   OK
easy  truth=TAP-EIN-P4TM   pred='TAP-EIN-P4TM'   OK
hard  truth=TAP-RTM-LEJ6   pred='TAP-RTN-LE36'   MISS
hard  truth=TAP-RTM-JAAP   pred='TAP-RTN-JAMP'   MISS
hard  truth=TAP-RTM-LLUW   pred='TAP-RTN-LIJAN'  MISS
hard  truth=TAP-UTR-PMN2   pred='TAP-UTR-PNNL'   MISS
hard  truth=TAP-RTM-BZ4L   pred='TAP-RTN-BIAL'   MISS
hard  truth=TAP-GRN-SEXV   pred='TAP-GRN-SEAN'   MISS

base model: easy 4/4 exact, hard 0/6 exact
```

Easy crops are read perfectly, which is why the promotion gate scores hard cases separately: a
model can look excellent overall while being useless on the scans that actually block a driver.

Hard cases miss by recoverable character confusions, M read as N, J as 3, Z as I. That is the
target. An earlier version of the generator warped the crop so hard that it clipped the first
character clean off, and base TrOCR returned `AP-RTM-LE36` for `TAP-RTM-LEJ6`. That is not a hard
case, it is an impossible one, and training on it teaches the model to invent a character it
cannot see. Fixed by widening the canvas to 448px and starting the text at a 72px margin.
