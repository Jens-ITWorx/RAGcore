# Screenshot provenance

The README uses two browser captures of RAGCore's server-rendered interface
from source revision `83d759e01da12318e2b3dfc75b976910b15ceda3`. Both captures
use a 1440 × 940 Chromium viewport in dark mode.

| Image | UI surface | Fixture |
| --- | --- | --- |
| `dashboard.png` | Knowledge operations dashboard | Fictional applications, knowledge spaces, job counts and component health |
| `query-lab.png` | Query Lab after submitting a query | Synthetic equipment-inspection trace with a fictitious source reference |

Only the UI is real runtime output. The seeded workspace, displayed health
and retrieval trace are test data. Follow the dependency-override patterns in
the dashboard and Query Lab browser-route tests to refresh the captures in a
local fixture server. The fixture uses no production database, index,
document collection or model provider.
