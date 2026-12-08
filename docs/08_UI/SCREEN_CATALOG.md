# Screen Catalog

## V1 schermen

1. Sign-in/OIDC callback/failure.
2. Dashboard — **vernieuwd in M10-01**: een source-to-answer capability map
   (Sources, durable ingest, dense+sparse/RRF retrieval, grounded answers met
   citations), plus geautoriseerde application/space/policy-tellingen, echte
   health- en jobstatus, profile-activationstatus en links naar de bestaande
   operationele schermen. Niet-geïmplementeerde backup- of indexacties worden
   niet als dashboardstatus verzonnen.
3. Workspaces/applications/service accounts.
4. Knowledge spaces met policies en grants.
5. Sources list/create/detail/sync history — **geïmplementeerd (1.2.0), operationele flow vernieuwd in M10-02**: `/admin/sources`, detail met Overview/Configuration/Documents/Sync history, acties Sync now/Pause/Resume/Edit/Delete (confirm + audit); folder/Git aanmaken, website nog niet. Documenttellingen linken naar het echte bronfilter en synchistorie onderscheidt wachtende child-ingests van complete en gedeeltelijk mislukte runs.
6. Documents list/detail/versions/chunks/artifacts — **geïmplementeerd (1.2.0), operationele flow vernieuwd in M10-02**: `/admin/documents` workspace-breed met search/filter/paginering; detail met Overview/Chunks/Metadata/Versions/Jobs en failure-uitleg. Het bronfilter toont alleen een workspace-eigen bronnaam en paginering behoudt alle actieve filters.
7. Jobs list/detail/events/retry — **geïmplementeerd (1.2.0)**: `/admin/jobs` en `/admin/jobs/{id}` met attempts/timing; retry alleen voor terminale jobs met retryable laatste fout. **1.2.1**: status- en typefilter en paginering draaien server-side in dezelfde workspace-gescopete query (niet meer als filter over een opgehaalde pagina), pagineringlinks behouden het actieve filter, en de vijf tellers boven de tabel blijven expliciet een scope-brede samenvatting van de wachtrij. **M10-02**: source/document/job-details linken onderling via de persistente, workspace-gescopete identiteit; vreemde, ontbrekende of voor de huidige rol onbereikbare relaties worden fail-closed niet als link gerenderd. Een retry-race eindigt als conflict en nooit als verzonnen succes.
8. Query Lab: selector-first formulier (spaces, sources, documents, talen, content types, trust, profiel) + Advanced raw-ID's; zonder geselecteerde space wordt niets doorzocht (gevraagd ∩ toegekend). Inspector (M10-03) in pipelinevolgorde: uitkomst met vervolgstap, samenvatting, stappenkaart, effectieve autorisatie, RRF-ranking met dense/sparse rank+score en RRF-bijdragen, backend-kandidaten, context met versioned citations, answerability en trace; een rerank-sectie verschijnt alleen wanneer die stap actief is (nu niet). Zie `DESIGN_SYSTEM.md` § Query Lab.
8a. Answers (`/admin/answers`, M10-04): geauthenticeerde grounded-answer workspace voor mensen met `ANSWER`-permissie. Formulier met vraag, een echte applicatie (actief, scope `answer`) en de spaces waaruit de gebruiker zelf mag antwoorden; CSRF-token als formulierveld, gebonden aan de eigen sessie. De applicatie kan de scope alleen vernauwen (selectie ∩ applicatie-grants ∩ eigen grants ∩ actief ∩ beleid, server-side). Uitkomsten: grounded antwoord met claims die naar versioned citations linken, abstentie, achtergehouden antwoord (generatie onbeschikbaar of claim niet onderbouwd — het zoekbewijs blijft zichtbaar), niets doorzocht, en onbeschikbaar (503, vraag behouden).
9. Profiles: embedding-profielactivatie/rollback (`/admin/profiles`); reranker- en retrievalprofielen hebben geen registry.
10. Evaluations: suites, cases, runs en comparison — **niet als scherm geëxposeerd** (offline `EvaluationRunner`/JSON-stores; geen navigatie-entry).
11. Auditlog met veilige filters — **niet als scherm geëxposeerd**; gedocumenteerde beperking.
12. Operations: `/admin/system` (readiness, queue, versie, actief embeddingprofiel, Docling/OIDC/telemetry) — backup/restore/reindex blijven runbooks/scripts, geen lege navigatie.

Navigatie (1.2.0, M10-04): Overview · Knowledge (Spaces, Sources, Documents, Ingestion Jobs) · Access (Applications, Policies) · Quality (Answers, Query Lab, Profile Activation) · Operations (System Health).

Iedere screen krijgt empty/loading/error/forbidden/degraded states en auditbare beheeracties. De operationele lijsten (Sources, Documents, Jobs) en sinds M10-05 ook Spaces, Applications, Grants en Policies schakelen onder 768 px naar gelabelde recordkaarten, zodat geen betekenis alleen in een verborgen tabelkop of horizontale scroll blijft zitten. Breder dan 768 px scrollt een te brede tabel binnen zijn eigen container, nooit de pagina.
