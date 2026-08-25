# tap-scan-service

Drivers at a charge point scan a QR sticker to start a session. When the QR block is scratched,
faded or photographed badly, the decode fails and the driver is stuck in a car park. This service
ingests those failed scans, learns to read the printed sticker ID next to the QR block, and only
ships a new model when it can prove it reads the failures better than the one in production.

## Quickstart

```bash
python -m venv .venv && .venv/Scripts/activate    # source .venv/bin/activate on macOS or Linux
pip install -r requirements.txt
pytest -q                                          # 31 tests, no network, no model download
uvicorn app.main:app --reload                      # http://127.0.0.1:8000/docs
```

Then, in a second terminal, seed it and train. The first run downloads
`microsoft/trocr-base-printed` once, roughly 1.3 GB.

```bash
python -m scripts.make_synthetic --count 40        # 40 scans, half of them hard cases
curl -X POST localhost:8000/train -H "content-type: application/json" -d '{"epochs": 1}'
curl localhost:8000/models
```

## Demo on a machine that has nothing installed

`requirements-demo.txt` is the API without the model. It installs in seconds, no torch and no
model download, and `POST /scans`, `POST /scans/{id}/resolution` and `GET /models` all work.
Only `POST /train` needs the full requirements.

```bash
pip install -r requirements-demo.txt
uvicorn app.main:app                               # then open /docs
python -m scripts.make_synthetic --count 40        # in a second terminal
```

A devcontainer is included, so the green **Code** button opens this in a GitHub Codespace with that
install done. [docs/demo.md](docs/demo.md) records a real run, for talking through the numbers.

## The API

| Route | What it does |
| --- | --- |
| `POST /scans` | Ingest one photo plus its metadata. Scores blur, and self labels the scan when the QR decoded. |
| `POST /scans/{id}/resolution` | Label a failed scan after the fact, once the charger says which sticker it was. |
| `POST /train` | Fine-tune on the labelled scans, score the holdout, and record the promotion decision. |
| `GET /models` | Every version trained, with its metrics and whether it shipped. |

## How the labels arrive

Nobody hand labels this data. Two sources, both free:

- **QR decode.** When the phone reads the QR block, its payload is the ground truth for the photo
  sitting next to it. These are the easy scans, and they are most of the training set.
- **Resolution.** When the decode fails, the driver usually plugs in anyway, and the charger then
  reports which sticker they were standing at. That arrives seconds to minutes later and labels
  exactly the photos the model exists to read.

The second source is the interesting one, because it labels the hard cases for free.
See [ADR 0001](docs/adr/0001-label-sourcing.md).

## How a model gets promoted

A fine-tuned model ships only if it is measurably better on the scans that matter.

- **The split is by device and capture time, never random.** One failed scan attempt produces
  several near identical frames from the same phone seconds apart. A random split puts them on
  both sides and inflates every number. The holdout is made of devices the model has never seen.
- **Two metrics.** Character error rate says how close the read was. Exact match says whether the
  driver actually got plugged in, and a sticker ID one character wrong is as useless as one that
  is entirely wrong.
- **The gate.** Promote only if hard case exact match improves and overall CER does not regress.
  Gating on overall accuracy alone would promote a model that only got better at scans the QR
  decoder already handles for free.

See [ADR 0003](docs/adr/0003-validation-and-promotion.md).

## Measured result

One run on 40 synthetic scans at seed 5, split into 24 training and 16 holdout, scored against
base `microsoft/trocr-base-printed` on the identical holdout.

| | base | fine-tuned, 3 epochs at lr 1e-5 |
| --- | --- | --- |
| CER | 0.120 | 0.328 |
| exact match | 0.563 | 0.063 |
| hard case exact match | 0.222 | 0.000 |

Fine-tuning made the model worse on every metric. Twenty four labelled samples is not enough to
move an 84M parameter tail without damaging the decoder's language prior, and neither learning
rate tried rescued it: 5e-5 for one epoch scored 0.000 exact match, 1e-5 for three epochs scored
0.063.

That is the promotion gate working. This version promoted only because it was the first recorded
and had no baseline to beat. Measured against the base numbers it fails both criteria, hard case
exact match falling and CER regressing, so the gate would have refused it. A gate that says no is
the point, and this is it saying no rather than a claim that it would.

The next thing to try is more labels, not more epochs.

## Storage

`ScanRepository`, `ImageStore` and `JobQueue` are `typing.Protocol` definitions, so the app never
imports a database driver. In memory implementations back both the tests and the demo, which is
why the whole suite runs offline in under a second with no Docker.

`app/storage/postgres.py` holds the production shape: the DDL, the indexes, the constraints and
the parameterized SQL. Postgres because labels arrive late and update rows in place, because
`list_labelled` is a filtered scan a partial index serves, because scans join to stickers and
chargers, and because lat, lon and evolving client metadata want PostGIS and JSONB. `psycopg` is
imported inside `connect()`, so the module imports with no database at all. See
[ADR 0004](docs/adr/0004-storage-behind-protocols.md).

## Model choice

The sticker ID is printed text on a small crop, so this is a recognition problem and not a
detection one. What was on the table:

| Option | Verdict |
| --- | --- |
| Tesseract | Needs no training, but cannot be improved from our labels. The entire premise here is that the model gets better as resolutions arrive, and Tesseract has no way to consume them. |
| Train from scratch | Hopeless at this data volume. A few dozen labelled scans cannot teach character recognition from nothing. |
| Text detector plus OCR | A second model, and bounding box labels we do not have. Outside a take home. |
| `trocr-large-printed` | Triples inference cost where the base model is not the limit. The failure mode is a language prior, not capacity. |
| **`trocr-base-printed`** | **Chosen.** Already pretrained on printed text, improvable from our free labels, and small enough to fine-tune on a CPU laptop. |

Then a second question, what the OCR stage actually receives:

| | Approach | Cost |
| --- | --- | --- |
| A | Feed it the whole sticker photo | Will read badly. Not what the model is for. |
| B | Detect the text region server side, then OCR the crop | Needs a detector, which is a second model, well outside a take home |
| C | **Declare that the stage receives a text line crop from an upstream detector, and generate synthetic data as crops** | Honest, scoped, one sentence in ADR-0002 |

C, because the phone has already computed the QR finder pattern geometry and therefore already
knows where the printed ID sits. Pushing the crop to the client costs nothing and removes a model.

Fine-tuning touches the last two decoder layers and the output head, 84M of 334M. Three reasons
point the same way: on a few dozen scans, updating all 334M is overfitting; the failure it has is
a receipt language prior from SROIE, which lives in the decoder; and full AdamW state for 334M
does not fit in 16 GB. See [ADR 0002](docs/adr/0002-model-choice.md).

## What this is not

- **Nothing connects to a database.** `postgres.py` is reviewed code and never executed, and no
  test covers it. It shows the shape, it does not prove it.
- **The job queue is a list.** `POST /train` enqueues the run so the production seam is real, then
  trains inline so the demo stays one command. A deployment would have a worker pop it.
- **The data is synthetic.** `scripts/make_synthetic.py` renders sticker IDs and degrades the hard
  cases with a perspective warp and a mild blur, using only the augmentations in `app/ml/augment.py`.
  Real scans fail in ways this does not imitate: glare, partial occlusion, motion.
- **The holdout is small,** so the metrics are noisy and the first model always promotes, having
  no baseline to beat.

## Layout

```
app/
  main.py            app factory, the only place that picks storage implementations
  schemas.py         Pydantic contract shared by the API, the ML code and storage
  api/routes.py      the four routes
  ml/                quality scoring, augmentation, splitting, training, evaluation
  storage/           Protocols, in memory implementations, Postgres SQL
docs/                four ADRs and a recorded demo run
scripts/             synthetic data generator
tests/               31 tests, offline
```
