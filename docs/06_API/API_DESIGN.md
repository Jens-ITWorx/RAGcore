# API Design

## Principes

- Prefix `/v1` voor productresources; health blijft onversioned.
- JSON en RFC 9457-style problem details voor fouten.
- Opaque UUID identifiers.
- Idempotency-Key vereist voor create/upload/sync requests die clients kunnen herhalen.
- Cursorpagination, stabiele sortering en begrensde page sizes.
- Timestamps in RFC 3339 UTC.
- Geen raw SQL, Qdrantfilter, providerprompt of onbeperkte modelparameters in publieke requests.

## Kernresources

- workspaces/applications/service accounts;
- knowledge spaces en grants;
- sources/sync runs;
- documents/versions;
- jobs;
- search/context/answers;
- citations/feedback;
- profiles/evaluation runs;
- audit events.

De server-rendered answer workspace (`/admin/answers`, M10-04) is geen nieuwe API: het is een HTML-oppervlak voor mensen dat dezelfde `AnswerService` als `POST /v1/answers` gebruikt. Het contract van `/v1/answers` (statuscodes, foutcodes, streaming) is ongewijzigd; intern draagt een generatie- of validatiefout na contextassemblage nu het al geautoriseerde contextpakket mee, zodat de workspace het zoekbewijs kan tonen zonder opnieuw te zoeken.

## Async operations

Upload, sync, reindex en evaluatie leveren `202 Accepted` met job ID en status URL. Jobstatus bevat typed state, progress en sanitized failure.

## Streaming

Answers kunnen Server-Sent Events gebruiken met events `metadata`, `delta`, `citation`, `complete`, `error`. Citations en answerabilitymetadata worden vóór of uiterlijk met complete geleverd.
