# Blob and Artifact Layout

## Immutable blobs

```text
blobs/sha256/ab/cd/<full-sha256>.blob
```

Metadata staat in PostgreSQL: digest, size, MIME, oorspronkelijke naam, acquisition en security status. Identieke bytes worden fysiek gededupliceerd.

## Parsed artifacts

```text
parsed/<workspace>/<document-version>/
  canonical.json.zst
  canonical.md
  structure.json
  extraction-report.json
  assets/<digest>.<ext>
```

Canonical content is immutable en versieert parsernaam, parserversie, normalizerprofiel en source fingerprint.

## Temp

`tmp/<job-id>/` is alleen voor begrensde verwerking en wordt na jobfinalisatie of expiry opgeruimd. Tempfiles mogen nooit de enige kopie van evidence zijn.

## Atomicity

Schrijf naar uniek tijdelijk pad, fsync waar vereist, verifieer hash, rename atomair naar content-addressed doel en registreer pas daarna metadata.
