# Versioning and Retention

## Version detection

Connectorfingerprint + cryptografische contenthash bepalen `unchanged`, `new`, `changed` of `deleted_at_source`.

## Publication

De vorige actieve version blijft serving totdat de nieuwe `validated` is. Publication is een expliciete state transition. Bij mislukking blijft de vorige version actief.

## Retention

Per space instelbaar:

- actieve versions onbeperkt zolang document bestaat;
- superseded versions standaard 90 dagen;
- source-deleted versions standaard 30 dagen;
- audit/citationmetadata langer volgens policy;
- quarantined bytes apart en beperkt.

Citations kunnen een retentiehold op gebruikte documentversions plaatsen. Fysieke purge vereist dat geen geldige citation, legal hold of active index ernaar verwijst.
