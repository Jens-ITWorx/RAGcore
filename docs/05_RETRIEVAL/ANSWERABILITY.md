# Answerability

## Statussen

- `answerable`: voldoende consistente evidence dekt de vraag.
- `partially_answerable`: slechts een aantoonbaar deel is gedekt.
- `not_answerable`: onvoldoende of te zwakke evidence.
- `conflicting_evidence`: relevante bronnen spreken elkaar materieel tegen.

## Signalen

Fusievolgorde, documentdiversiteit, dekking van queryfacetten, trust level, freshness, exacte identifier match, source independence en conflictregels. Een retrievalscore wordt nooit als kans of menselijk confidencepercentage gepresenteerd.

## Gedrag

- `answerable`: grounded generatie toegestaan volgens databeleid.
- `partially_answerable`: beantwoorde deel duidelijk scheiden van ontbrekend deel.
- `not_answerable`: geen inhoudelijke invulling; toon wat wel en niet gevonden is.
- `conflicting_evidence`: bronnen en verschillen presenteren; geen willekeurige keuze.

## Kalibratie

Drempels worden uitsluitend aangepast op versioned evaluation datasets. Iedere wijziging rapporteert false-answerable en false-not-answerable regressies.
