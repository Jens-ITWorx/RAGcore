# Retrieval Profiles

## `exact-v1`

Voor foutcodes, bestandsnamen, hashes en configuratiewaarden. Hoge sparseweging, geen queryrewrite, sterke identifierboost.

## `semantic-v1`

Voor conceptuele vragen. Dense dominant, queryexpansie alleen deterministisch/geconfigureerd, sterke documentdiversiteit.

## `hybrid-v1`

Standaard voor technische kennis. Dense + sparse, RRF, optionele local reranker en parentexpansie.

## `code-v1`

Code-embedding/index, filters op repository/commit/path/language/symbol en groepering per module/symbol.

## `strict-evidence-v1`

Voor antwoorden met hogere onderbouwingseisen. Minimum evidence coverage, minstens twee onafhankelijke bronnen wanneer relevant, verplichte citations en weigering bij conflict of onvoldoende dekking.

## Profielimmutability

Een gepubliceerd profiel is immutable. Wijziging maakt een nieuwe versie. RetrievalRun registreert exacte profile ID, modeldigests, indexalias en parameters.
