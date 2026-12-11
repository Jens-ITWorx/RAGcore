# Retrieval Pipeline

## Stappen

1. Authenticeer caller en resolveer application/user.
2. Bereken effective spaces en toegestane trust/data policies.
3. Normaliseer vraag; bewaar originele query.
4. Detecteer identifiers, paden, versies, foutcodes en taal.
5. Maak dense queryembedding en sparse queryrepresentatie.
6. Voer parallel dense en sparse retrieval uit met verplichte payloadfilters.
6a. Laat alleen kandidaten toe waarvan PostgreSQL zegt dat de documentversie nu
    doorzoekbaar is (zie hieronder).
7. Fuseer rankings via Reciprocal Rank Fusion.
8. Verwijder duplicate/near-duplicate chunks en beperk per document.
9. Selecteer de hoogste gefuseerde kandidaten.
10. Expandeer geselecteerde children naar toegestane parentcontext.
11. Stel context samen binnen token- en diversiteitsbudget.
12. Bepaal answerability/conflictstatus.
13. Materialiseer immutable citations en emit timings/metrics.

## Standaardbudgetten V1

- dense candidates: 50;
- sparse candidates: 50;
- fused candidates: 40;
- geselecteerde fused results: 10;
- maximaal 3 children per document;
- minimaal 2 documenten waar beschikbaar;
- contextbudget configureerbaar per generationprofiel.

Dit zijn beginwaarden, geen harde kwaliteitswaarheid. Evaluation bepaalt wijzigingen.

## Alleen actuele versies (M11-07)

Qdrant is afgeleid. Na een nieuwe versie, een retire of een verdwenen bronitem
blijven de oude punten in de collectie staan, met payload `status=published`,
tot de index wordt opgeschoond (M11-08). Elke retrievalroute vraagt daarom
PostgreSQL welke van de gevonden versies nu doorzoekbaar zijn: `published` en
het document niet `source_deleted`. Dat geldt voor search, context, answers,
MCP en Query Lab, allemaal via `CandidateSearchService`.

- Eén geïndexeerde lookup per zoekopdracht, voor de unie van de dense- en
  sparse-kandidaten (`PostgresDocumentRepository.searchable_version_ids`).
- Andere kandidaten bereiken nooit fusion, citaties, context of antwoorden.
  De ranks worden opnieuw doorgenummerd.
- Antwoordt PostgreSQL niet binnen 2 s, dan faalt het fail-closed: geen
  kandidaten en degradatiecode `searchable_versions_unavailable`. Verouderde
  inhoud citeren is erger dan niets teruggeven.
- Evaluatietooling (`ragcore.ops.*`) die een vaste collectie meet, draait
  zonder deze check.

## Degradatie

- Sparse unavailable: dense-only met expliciete degraded metadata.
- Versie-autoriteit (PostgreSQL) unavailable: geen kandidaten,
  `searchable_versions_unavailable`.
- Generator unavailable: search/context blijven werken.
- Geen voldoende evidence: antwoordstatus `not_answerable`; geen geforceerde generatie.

V1 heeft geen actieve reranker: de fused ranking is de normale productieroute,
niet een degradatiefallback. Een toekomstige reranker krijgt pas een profiel en
provider nadat die end-to-end is gevalideerd.
