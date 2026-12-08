# Design System

## Visuele richting

Professionele donkere beheerinterface met hoge informatiedichtheid zonder rommel. Neutrale oppervlakken, één primaire accentkleur, duidelijke typografische hiërarchie en consistente spacingtokens.

## Componenten

App shell, breadcrumb, page header, status badge, operation journey, metric card, data table, filter bar, form field, tabs, timeline, code block, citation card, confirmation dialog, toast en inline problem panel.

## Tokens

Gebruik CSS custom properties voor color, spacing, radius, shadow, typography en focus ring. Geen willekeurige inlinewaarden. Statuskleuren hebben tekst/iconen en geteste contrastverhoudingen.

De producttokens staan in `static/admin.css` onder `:root`. De primaire
accentkleur is warm amber op een diepe blauwzwarte basis; groen, rood en blauw
blijven uitsluitend semantische statuskleuren. Panelen gebruiken een zichtbare
rand en oppervlaktetint in plaats van overvloedige drop shadows. Gewone tekst
blijft minimaal 13–14 px; 10–12 px is alleen voor korte labels en metadata.
Iedere statusbadge combineert zijn tekst met een onderscheidend symbool
(check, waarschuwing, fout, info of pending); kleur is nooit de enige drager.
De operation journey gebruikt iconen en pijlen als compacte oriëntatie, maar
blijft een semantisch gelabelde `nav` met echte links.

## Productidentiteit en shell

Het RAGCore-beeldmerk is een lokale inline SVG: begrenzende haken rond vier
verbonden evidencepunten. Daardoor blijft het scherp zonder extern asset en
herkenbaar in login en navigatie. De login koppelt de merkbelofte aan drie echte
capabilities: governed sources, dense+sparse retrieval en cited answers.

De desktop-shell houdt de gegroepeerde navigatie zichtbaar vanaf 1024 px.
Tablet en mobiel gebruiken een focus-begrensde drawer met Escape-herstel; zo
blijft op 768 px voldoende ruimte over voor inhoud. De topbar toont paginacontext,
deployment environment en de vaste local-first architectuurrichting, geen
verzonnen live status.

## Responsive gedrag

- 1024 px en breder: vaste zijbalk; dashboardflow vier of twee kolommen.
- 768–1023 px: navigatiedrawer; inhoud over de volledige viewport.
- 375–767 px: acties stapelen, metriekkaarten worden één kolom en de
  source-to-answerflow wordt een verticale route.
- Dichte Sources-, Documents- en Jobs-tabellen worden onder 768 px semantische
  recordkaarten. Iedere cel herhaalt haar kolomlabel; filters worden één kolom
  en gebruiken de volledige breedte. Op desktop blijft de tabelweergave intact.
- De publieke login toont op tablet/mobiel eerst de SSO-actie en daarna de
  productuitleg; de DOM- en focusvolgorde blijft logisch omdat de uitleg geen
  interactieve elementen bevat.
- `prefers-reduced-motion` reduceert alle animaties en transities tot één frame.

## Query Lab

Split view: links query/config; rechts de retrieval-inspector. Sinds M10-03 is de inspector een progressieve hiërarchie in pipelinevolgorde, geen tabset:

1. **Uitkomst** (`#lab-outcome`): één staat — `evidence`, `no_results`, `restricted`, `degraded` of `error` — met een waarheidsgetrouwe vervolgstap (link naar Documents/Jobs, Spaces & grants, Profile activation of System Health). `restricted`, `degraded` en `error` zijn `role="alert"`, de rest `role="status"`. Een degraded run toont zijn codes en houdt het bewijs dat er wél is zichtbaar.
2. **Samenvatting** en een **stappenkaart** (`#lab-stages`): genummerde `<ol>` van scope → query-embedding → dense → sparse → RRF-fusie → parent context → answerability, met aantallen en timing; elke stap linkt naar zijn sectie. Een inactieve reranker verschijnt nergens.
3. **Secties** (`<details>`): effectieve autorisatie (gevraagd versus doorzocht, alleen effectieve spaces krijgen een naam), RRF-ranking (dense/sparse rang en score, bijdrage 1/(k+rang), k = 60), backend-kandidaten, context en versioned citations (citation-id, `document_version_id`, excerpt-sha256, locatie, index-alias en profielversie), answerability (categorie, redenen, thresholdversie) en trace (timings in pipelinevolgorde, als tekst plus decoratieve `<meter>`, en revisies).

Opgehaalde tekst is onbetrouwbaar bewijs: hij staat uitsluitend in een `.retrieved-text`-blok met zichtbaar label "Retrieved text · untrusted evidence", als `<blockquote data-untrusted-content lang="…">` in een eigen (serif) letter met gestippelde rand, nooit in een link, knop of summary. Elk resultaat linkt naar zijn citation in de context of zegt "Not in final context".

Onder 768 px worden alle lab-tabellen gelabelde recordkaarten waarin het label boven de cel staat. Links naar een dichtgeklapte sectie openen die en zetten de focus op de kop (`admin.js`, progressive enhancement; zonder JS scrollt de link nog steeds). Een pipelinefout houdt de operator in de workbench met behouden query (HTTP 503), zonder verzonnen bewijs.

## Answers

De answer workspace hergebruikt de Query Lab-primitieven (`.lab-outcome`, `.lab-section`, `.lab-table`, `.retrieved-text`). Volgorde: uitkomst met vervolgstap (`#answer-outcome`, `role="alert"` bij achtergehouden, beperkt, verboden of onbeschikbaar), samenvatting (`<dl>`: applicatie, antwoordbaarheid als categorie, doorzochte spaces, aantal citations), het gegenereerde antwoord in een eigen `.answer-generated`-blok met label "Generated answer · grounded in the citations below", de grounded claims (`<ol>`, elke claim linkt naar zijn citation-rij), de scope (gekozen versus doorzocht; alleen spaces die de gebruiker zelf mag gebruiken krijgen een naam) en de citations: bron, bronsoort, locator, locatie, documentversie, revisie, excerpt-sha256 en het excerpt als onbetrouwbaar bewijs. Een achtergehouden antwoord toont geen tekst van het model, wel het zoekbewijs. Model-uitvoer en opgehaalde tekst staan nooit in een control.

## Doelgrootte en scrollcontainers (M10-05)

- Losstaande links (`main a[href]` buiten `p`), breadcrumbs, kopieerknoppen en kaartlinks zijn minimaal 24 × 24 px; onder 768 px zijn tabs, actieknoppen, kaartlinks, links in recordkaarten en `details > summary` minimaal 44 px hoog.
- Horizontale scrollcontainers (`.overflow-x-auto`, `.lab-section__body`, `.answer-evidence`) zijn `position: relative`, zodat absoluut gepositioneerde `.sr-only`-koppen in de laatste kolom de pagina niet verbreden.
- Detailtabs gebruiken de hook `.detail-tabs`; tabellen die recordkaarten worden krijgen `data-mobile-records` en per cel `data-label` in kolomvolgorde.
