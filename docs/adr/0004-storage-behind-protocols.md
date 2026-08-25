# 0004 Storage behind protocols

## Context

Production needs Postgres for metadata, S3 for images and a queue for training jobs. Postgres
because late labels update rows in place, scans join to stickers and chargers, and lat, lon and
evolving client metadata want PostGIS and JSONB. None of it should be needed to run the tests.

## Decision

ScanRepository, ImageStore and JobQueue are typing.Protocol definitions. In memory versions back
the tests and demo. postgres.py holds the DDL and SQL, with psycopg imported inside connect().

## Alternatives considered

Abstract base classes would force the fakes to import and subclass the interface. Sqlite has one
writer per file and dies on a second API replica. A document store fits the phone payload but
gives up the joins. SQLAlchemy adds a dependency that never runs. Testcontainers needs Docker.

## Consequences

The suite runs offline in under a second and the demo needs no infrastructure. Conformance is
structural, so drift is a type checker error. postgres.py is reviewed and never executed, and
ScanRepository also stores model versions, which stretches its name.
