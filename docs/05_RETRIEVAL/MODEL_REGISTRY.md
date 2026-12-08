# Model Registry

## Profieltypes

- Embedding profile
- Sparse encoder profile
- Reranker profile (toekomstige optionele capability; niet actief in V1)
- Generation profile

## Verplichte metadata

Provider, model identifier, immutable digest/revision, dimensie, contextlimiet, inputprefixes, normalisatie, tokenizer, databeleid, timeout, concurrency en activation status.

## Local-first policy

Knowledge spaces kiezen `local_only`, `local_preferred`, `cloud_allowed`, `retrieval_only` of `no_generation`. De providerrouter kiest nooit een ruimere route dan het strengste effectieve spacebeleid.

## Modelwijziging

1. Registreer immutable nieuw profiel.
2. Bouw shadow index waar embeddings veranderen.
3. Draai retrieval-, security- en latencyevaluaties.
4. Vergelijk tegen actieve baseline.
5. Activeer via alias/configversie.
6. Bewaar vorige versie voor rollback.

Geen `latest` tags of automatische upgrades in productie.
