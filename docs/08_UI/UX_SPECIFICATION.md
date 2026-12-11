# UX Specification

## Technologie

V1 gebruikt server-rendered Jinja2 + HTMX voor beheer en Query Lab. Dit houdt één deployment, gedeelde auth en weinig frontendbuildcomplexiteit. Een rijkere SPA is pas gerechtvaardigd door gemeten UX-beperkingen.

## Principes

- Desktop-first beheer maar volledig bruikbaar op tablet/mobiel.
- Status en gevaar worden niet alleen door kleur gecommuniceerd.
- Tabellen hebben zoek/filter/paginatie en behouden URL-state.
- Destructieve acties tonen impact en vereisen bevestiging.
- Langlopende acties tonen jobstatus en blijven na refresh volgen.
- Query Lab verklaart retrieval in begrijpelijke lagen.
- Query Lab-selectors (spaces, sources, documenttitels) tonen alleen spaces die de gebruiker kan doorzoeken: dezelfde effectieve scope als een run (gevraagd ∩ toegekend ∩ actief ∩ policy-compatibel), zonder uitzondering voor PLATFORM_ADMIN.
- Geen gevoelige documenttekst in algemene dashboards.

## Accessibility

WCAG 2.2 AA-doel: keyboard navigation, zichtbare focus, labels, landmarks, contrast, reduced motion en semantische statusupdates.

De mobiele navigatie verplaatst focus bij openen naar de eerste link, houdt Tab
binnen de drawer en herstelt focus naar de menuknop bij Escape. Het hoofdgebied
is een expliciet skip-linkdoel. Controls hebben op compacte viewports minimaal
44 px bedieningshoogte; status blijft steeds als tekst beschikbaar. Losstaande
doelen (links buiten lopende tekst, kopieerknoppen, breadcrumbs) zijn op elk
formaat minimaal 24 × 24 px (WCAG 2.2, 2.5.8). De toegankelijke naam van een
control bevat altijd zijn zichtbare label (2.5.3).

## Prestatie- en assetbudgetten (M10-05)

Gemeten per bezochte route bij een koude lading (geen cache), ongecomprimeerde
bytes, in de echte browser:

| Budget | Grens |
|---|---|
| Externe (niet-lokale) requests | 0 — fonts, iconen, CSS en JS komen uit `/static` |
| Totale first-load per route | ≤ 700 KB, waarvan fonts ≤ 400 KB |
| HTML-document per route | ≤ 150 KB |
| CSS totaal | ≤ 100 KB |
| JavaScript totaal | ≤ 25 KB, geen framework-runtime |
| Server-responstijd (TTFB) op de loopback-fixture | ≤ 250 ms |
| Interactielatency (drawer, sectie openen, linkfocus) | ≤ 100 ms tot zichtbaar resultaat |
| Console en resources | geen console-errors, geen 4xx/5xx voor assets |

Overschrijding is een defect van de wijziging die het veroorzaakt, niet een
reden om de grens bij te stellen.

TTFB geldt voor een warme route. De eerste aanvraag van een route na een
procesherstart bouwt eenmalig de FastAPI-routestate op (gemeten 110–265 ms);
een uitgevallen dependency begrenst het dashboard op de readiness-time-out van
1 s per probe. Beide zijn begrensd en geen regressie van een scherm.

## Toegang en sessie (M10-05)

Een browsernavigatie (`GET`, `Accept: text/html`) naar een beheerscherm zonder
geldige sessie krijgt een 303 naar `/login` in plaats van een JSON-probleem;
API-calls, formulier-posts en niet-HTML-clients houden de stabiele 401. Het doel
is altijd het vaste `/login`, nooit een door de aanroeper opgegeven URL.

## Dashboard als capability map

De eerste inhoud na de page header is de echte keten
`Sources → Ingest → Retrieve → Answer`. De kaart gebruikt alleen vaste,
geïmplementeerde capabilitytekst en geautoriseerde jobstatus. Het aantal
zichtbare applications staat op de bijbehorende configuratiekaart. De stap
Answer opent de vraagwerkruimte voor gebruikers met antwoordrechten. Op een
telefoon staan de vier stappen als compacte rijen onder elkaar. Retrieval heet expliciet dense+sparse met
deterministische RRF-fusion; reranking wordt nergens als actieve stap voorgesteld.
Iedere stap linkt naar het bestaande beheerscherm dat de operator nodig heeft.

Onbereikbare stores en ontbrekende rechten worden als unavailable/restricted
getoond. Een ontbrekende waarde wordt nooit als nul, healthy of success
gepresenteerd. Algemene dashboards tonen geen documentinhoud.

## Operationele bron-naar-zoekflow

De schermen Sources, Documents en Ingestion Jobs vormen één navigeerbare keten
`Source → Document → Processing`. Een compacte journey-balk blijft op lijst- en
detailschermen zichtbaar. Details gebruiken de meest specifieke geautoriseerde
relatie: bron naar zijn gefilterde documenten, document naar het producerende
job en ingest-job terug naar het werkelijk geproduceerde document. Ontbrekende
of workspace-vreemde relaties worden niet geraden en krijgen geen link. Ook
generieke journey-stappen en lijstvelden linken alleen wanneer de huidige rol
de doelroute werkelijk kan openen; opgeslagen failure-job-ID's worden opnieuw
op bestaan en workspace-eigendom gecontroleerd voordat ze klikbaar worden.

Filters en paginering blijven URL-state en behouden elkaar. Een bronfilter toont
de geautoriseerde bronnaam; een onbekende of vreemde bron wordt alleen als
onbeschikbaar omschreven. Syncuitkomsten onderscheiden discovery, wachtende
child-ingests, volledige convergentie, gedeeltelijke mislukking en terminale
mislukking. Hersteltekst verwijst naar de bestaande retry-actie wanneer die
voor de gekoppelde job werkelijk beschikbaar kan zijn.
