# spatial-knowledge-layer

A retrieval system that answers questions about a physical place: its structure, the
assets installed in it, and the documents anchored to both. The demo venue is KIT Campus
Süd, from OpenStreetMap.

Ingestion runs here: `ingest build` turns a pinned OpenStreetMap pull and a document
corpus into a snapshot bundle holding the venue's structure, its equipment and its
prose, `ingest load` writes a bundle into Postgres and a search index and checks both,
and `ingest promote` makes a loaded snapshot current. The service answers where a place
is, what is installed in one, which floor or building has the most of something, and
what a manual or a place's page says, with the passage cited. It also takes follow-ups.

The spec and the glossary live in the site's repository
([spec](https://github.com/JoranBergfeld/personal-website/issues/73), `CONTEXT.md`).
Terms here are used as written there.

## Layout

```
packages/core     record models, the stores' DDL and the clearance rules, shared with the service
packages/ingest   the ingestion CLI, its own package and its own image
packages/service  the turn service: FastAPI on Microsoft Agent Framework, reading the stores,
                  and its own image (Dockerfile.service)
packages/bench    the evaluation harness: question sets, a scripted model, the leak checks,
                  evaluation runs
gold/             gold answers from a handover, by scripts that import none of the above
questions/        the hand-written questions and their expected answers
```

The service holds no pipeline code and imports nothing from `packages/ingest`.

## Build a snapshot

```
uv sync
uv run ingest build --date 2026-09-15
```

That pulls a dated Overpass query over the Campus Süd bounding box and writes
`bundles/2026-09-15/`:

```
pull/overpass.json      the response, as received
pull/query.overpassql   the query text
pull/source.json        where the pull came from
osm/spaces.jsonl        the containment tree, one space per line
osm/spans.jsonl         spaces covering more floors than the one they hang from
osm/edges.jsonl         the circulation edges: one way through a door, with its clearance,
                        where the door is and its level. Plus the snaps of doorless rooms
osm/visible_spaces.jsonl  what exists for each persona: visitor, staff, maintenance
osm/asset_types.jsonl   the fire equipment types OSM maps (fire-assets-from-emergency@1)
osm/assets.jsonl        the fire equipment itself, sourced
osm/visible_assets.jsonl, osm/visible_asset_types.jsonl   which of those exist per persona
seed/asset_types.jsonl  the generated asset types
seed/assets.jsonl       the generated assets
seed/maintenance_tasks.jsonl  planned jobs per type, after COBie 2.4 Job
seed/service_events.jsonl     the latest service per asset, after COBie v3 Event
seed/visible_assets.jsonl, seed/visible_asset_types.jsonl
documents/originals/    the pages and manuals as fetched. Private, like the pull
documents/fetched.json  where each original came from, its sha256 and its link check
documents/documents.jsonl     one line per document: anchors, clearance class, date, link
documents/chunks.jsonl        the English passages the index will hold
documents/translations.jsonl  each translated passage beside its original, and what made it
documents/summaries.jsonl     one summary per document, what it was made from and what made it
documents/vectors.jsonl       each chunk's and each summary's embedding
manifest.json           input hashes, what produced each part, counts, the sourced-clearance
                        share, the inventory's seed, fill rates and attribute catalogue,
                        and for the documents: links, translations, summaries and
                        ingestion spend. And the default origin, if the venue
                        definition names one
```

Run it again and it reuses the stored pull, originals, translations, summaries and
vectors, calls nobody and writes the same bytes. `--refetch` replaces the pull,
`--refetch-documents` fetches the originals again. If the stored pull or an original no
longer matches the hash it was pinned with, the build stops.

Overpass rate limits after a few heavy queries. The fallback is a dated regional extract
(Geofabrik has them), which the build cuts down to the same box and pins the same way:

```
uv run ingest build --date 2026-09-15 --extract karlsruhe-regbez-260915.osm.pbf
```

`bundles/` is gitignored. The pull is private and never committed.

## The seed inventory

The demo venue gets equipment from a published, deterministic generator,
`packages/ingest/src/spatial_ingest/seed/generate.py`. Its one input besides the
structure is `seed/inventory.json`, which holds the fixed seed and is otherwise adapted
from the test bench's COBie handover: the type library, the bench's space categories
with their equipment mixes, its measured fill rates and install-date spread, and which
room types map to which category. The manifest records the file's sha256 and the seed,
and the same inputs give the same inventory, byte for byte. `--inventory <file>` builds
from another one.

Equipment mixes and type library adapted from the buildingSMART Medical-Dental Clinic
sample (CC BY 4.0). The file names the handover and its sha256.

Only the domain-neutral families are generated: lights, AC units, air terminals, doors,
valves, sanitary fittings and electrical panels. Each generated type is the Clinic's
most installed type with its Table 23 code, and stands for every Clinic type with that
code. The generator refuses a type outside those families, and a camera by name. What
the Clinic leaves blank stays blank, so most types have no expected life.

Every generated record is `seed`, every value on it is `inferred` with its basis, and it
is written only to the bundle's `seed/` half. The fire equipment OSM maps
(`emergency=fire_extinguisher`, `fire_hydrant`, ...) is read by a rule instead, stays
`sourced`, and goes to the `osm/` half.

| Rule | What it does |
| -- | -- |
| `room-category@1` | A room-tier space takes the Clinic space category of the first mapping whose tags it carries (`room=office` is an Office, `room=auditorium` a Classroom, `indoor=corridor` a Corridor). An unmapped room gets nothing. |
| `count-by-area@2` | Per item of the category's mix, the room's area over the item's square metres on the Clinic, rounded, at least its min. The min is 1 where the median Clinic space of the category holds one. A room without an outline counts with the category's typical area. |
| `layout-in-outline@1` | Floor-standing things on a grid inside the real outline, wall-mounted things along it, both 0.5 m in from the walls. A room without an outline gets its count and no placement. |
| `door-asset@1` | A door for each sourced door an edge goes through, in the mapped space it opens into. It is bound to the door; the edge stays the door's, and no asset is ever an edge. |
| `manufacturer-from-email@1` | The Clinic names a manufacturer by a contact address. The name is the label before the top-level domain (`sales@lithonia.com` is Lithonia). A placeholder address reads not recorded. |
| `fill-by-rate@1` | Serial number on 43% of a type's assets, installation date and warranty start on all of them: the shares measured on the Clinic's 5,071 components. The rest are gaps. |
| `install-date@2` | As long before the snapshot as a draw from the Clinic's spread of installation dates before its handover, and never before the building's sourced `start_date` where OSM has one. |
| `warranty-start@1` | The installation date. On the Clinic the two agree on every component. |
| `serial@1` | The type's model and eight hex digits. |
| `latest-service@2` | One event on 70% of assets: a start and a performer, no end and nothing about the outcome. It falls within one interval of the type's most frequent task before the snapshot, or within a year for a type with no task. The share and the performer are chosen here, not measured, since the Clinic has no service events. |
| `fire-assets-from-emergency@1` | A node tagged with a fire `emergency` value is a sourced asset of a type derived from that value, under Table 23 `23-65 70 17 11` (fire fighting terminal components, where the Clinic files its extinguisher cabinets), or `23-65 70` for a call point. |
| `asset-in-space-by-point@1` | A sourced asset sits in the smallest room-tier space covering it on its level, else the smallest building, else the site. Outside the site it is dropped. |
| `clearance-from-omniclass@1` | A type's clearance from its OmniClass Table 23 code, by the longest prefix in the published three-tier table. Only the numeric code is matched, never the title. It is always an authored default. An unlisted or missing code fails closed to maintenance, flagged as an unrecognised category. |
| `visible-assets@1` | An asset is visible when its type is cleared and its space is visible. A type is visible only through a visible asset. |

Every asset carries its ancestor path: its space's path and then its space.

The Clinic has no maintenance job for any of the generated types. Every job in the file
is authored, one or two per type, and the file says so. They're plausible, not anybody's
maintenance plan.

The manifest counts the types whose code fell back
(`inventory.unrecognised_categories`), the way `clearance.unrecognised_access` does for
spaces. It never blocks a load. The attribute catalogue (per asset type, which
attributes at least one asset carries) is in the manifest and in the
`attribute_catalogue` view.

## Documents

The snapshot's prose comes from a corpus: a published JSON file listing sources, each
with a URL, a language and what it is about. Text is never in the corpus. Build fetches
it. KIT's is `packages/ingest/src/spatial_ingest/corpora/kit-campus-sued.json`: the 36
lecture hall pages of KIT's Studium und Behinderung office, each keyed by the building
number the page itself starts with. Eighteen entries also specify rooms.
`--documents <file>` builds from another corpus. A venue with no corpus gets no
documents and needs no model.

It lists no manuals yet. I have not found manual links for the generated types that I
would trust, so that half is built and tested but the real corpus is pages only. Add a
manual as a `"kind": "manual"` entry anchored to its `asset_type` ids.

A document has one or more anchors, each a space, an asset type or one asset. Build
resolves them against the snapshot and drops what it cannot find, so a manual is only
ingested for a type that is actually placed, and its file is not even fetched otherwise.
A source with no anchor left is skipped, and the manifest says which and why.

Originals stay in `documents/originals/` and nothing ever serves them. A chunk carries
the original's URL, its language and the sha256 of the passage's original text, and that
is all that leaves the bundle. The German is in `translations.jsonl`, also private.

Build needs these for a corpus with anything in it:

```
SPATIAL_LLM_BASE_URL             optional: an OpenAI-compatible /v1 server that translates
                                 and summarises, the Spark's (http://192.168.5.6:8101/v1)
SPATIAL_LLM_API_KEY              its Bearer key
AZURE_OPENAI_ENDPOINT            the Azure OpenAI resource, while anything still goes there
AZURE_OPENAI_API_KEY             its key
AZURE_OPENAI_API_VERSION         optional, 2024-10-21 by default
SPATIAL_COMPOSITION_DEPLOYMENT   translates and summarises. The same deployment (or, on
                                 the /v1 server, model) that composes answers
SPATIAL_EMBEDDING_DEPLOYMENT     embeds the chunks on Azure, when no /v1 server does
SPATIAL_EMBEDDING_BASE_URL       optional: an OpenAI-compatible /v1 server that embeds
                                 instead, the Spark's (http://192.168.5.6:8103/v1)
SPATIAL_EMBEDDING_API_KEY        its Bearer key
SPATIAL_EMBEDDING_MODEL          the model it serves, google/embeddinggemma-2
SPATIAL_EMBEDDING_DIMENSIONS     optional: a Matryoshka cut the server makes, 512.
                                 Unset is the model's own size
```

The chunks are embedded with `google/embeddinggemma-2` on the homelab's DGX Spark, at
512 of its 768 dimensions: the homelab's bench scored 512 the same as 768. vLLM does not
add the model's prompts, so build puts `title: none | text: ` in front of every text and
the service puts `task: search result | query: ` in front of every query. Both are in
`EMBEDDING_PROMPTS` in `packages/core`, and the manifest's `documents.embedding` records
them with the model and the size. A stored vector is matched by the hash of the text
with its prompt, and only if the embedder that made it is the one configured now. So
pointing build at another embedder embeds everything again, and there is no
`vectors.jsonl` to delete by hand. The Spark only lets LXC 217 and the website reach
8103, so a build on a workstation goes through an SSH tunnel to the Spark and sets the
base URL to `http://127.0.0.1:8103/v1`.

With both base URLs set, a build asks Azure nothing. 8101 is behind the same firewall,
so tunnel it too (`-L 8101:127.0.0.1:8101`). A rebuild keeps every translation and
summary the bundle already holds, whichever deployment made them, so pointing build at
the Spark only sends it what is new. The manifest's `made_by` then lists both models. To
have everything written by one model, bump the prompt's version, which makes them all
again.

Build sends up to 32 distinct embedding inputs per request. Cache keys include the
actual prompted text, deployment and requested dimensions. Changing dimensions under the
same model invalidates old vectors. A build without an embedding configuration can reuse
published vectors. Batch token totals are distributed across the inputs for accounting.

Build saves fetched originals and completed translations, summaries and vectors as it
goes. Rerun the same build after an interruption. The private `documents/.pending/`
checkpoints are cleared after publication. An unreadable source has no searchable title
or summary.

| Rule | What it does |
| -- | -- |
| `anchor-building-by-ref@1` | A building number in the corpus is the building space whose sourced `ref` is that number. The anchor is flagged derived. No such building, no anchor. |
| `anchor-rooms-in-building@1` | Optional `rooms` under a building must each match one room name or label in that building, ignoring case. Any missing or ambiguous room invalidates that anchor. |
| `public-page-unmapped-building@1` | A public accessibility page anchored to one building by number also gets its parent site when the building has no access tag, clearance, mapped children or connected edges. The building anchor remains. Both anchors contribute to document clearance. This changes neither space visibility nor routing. Rebuild and reindex documents to pick up the secondary anchor. |
| `text-from-source@1` | The text of an HTML page, a PDF or a plain text file. HTML keeps what a reader sees, one line per block element. Where the corpus names two markers, only what lies between them is read, which keeps navigation and footers out. |
| `chunk-by-paragraph@1` | Whole paragraphs packed into passages of at most 1200 characters. A longer paragraph is cut at line ends, then sentence ends. |
| `translate-to-english@1` | A passage that is not English is translated by the composition deployment. This is the prompt's version, not a rule: the words are in `models.py`, and the manifest records the deployment, the model and this version for every translated document. |
| `readable-passage@1` | A passage where a quarter or more of the tokens are junk is dropped before it is translated, embedded or indexed. A token is fine as a word in one case pattern, a number with its unit or fraction, a code like "P-9050", an address or a dotted abbreviation. Stray symbols ("\|", "\_", "~-\~~~"), lone letters, mixed case ("weYD") and, in English only, a word with a letter pair English hardly has ("Ayenuuy", read off an upside-down page) are junk. Bullets and dashes count neither way, and a passage under eight tokens is always kept. A dropped passage leaves its neighbours' ids alone. A document with no readable passage is skipped with its reason in the manifest. Source numbers are preserved. |
| `date-from-last-change@1` | A page's document date is the day its own "letzte Änderung:" line says. No line, no date: the document is undated. Manuals are never dated. The day it was fetched is never its date. |
| `document-clearance@2` | A document's clearance class is its strictest anchor's. A manual shared by several types takes the least restrictive of those types first. An anchor with no clearance of its own (an untagged building) limits nothing, so a page anchored only to untagged buildings is visitor. A handover record like that is staff instead: it's the venue's own paperwork and nobody said it's public, whereas a scraped page was public to begin with. KIT pages anchored to restricted rooms inherit that restriction. It lives in `packages/core`, with the other clearance rules. |

Fetching an original is also its link check: the source answered or it did not, and the
manifest and every chunk record `online` or `offline` with the day build asked. A source
that goes offline later keeps the original the bundle already has, so it is still
quoted. One that never answered has nothing to quote and is skipped.

Spend is tokens per deployment times a dated rate from
`packages/ingest/src/spatial_ingest/rates.json`, the same rows as the site's budget
table. A deployment with no row is recorded with its tokens and no cost, and the build
says so. `gpt-5.4-mini` translates and summarises, and its row is the site's, which came
off third-party trackers. The first KIT build (2026-10-24) cost $0.04 all in.

### Summaries

Every document gets one summary of at most 60 words, written by the composition
deployment from the document's own English passages and its title. This is SAC,
summary-augmented chunking, from the retrieval research (decision ticket 43 on the map).
By default each passage embedding uses its title, document summary and passage text.
Only the passage is evidence. The index also retains summary rows for paired benchmark
runs. Live retrieval filters them out before ranking.

To test the prefix independently, build with `--no-summary-prefix`. Summaries are still
produced for every readable document. To compare the former second fusion stage, run the
bench with `--compare-summaries`. For the cached KIT corpus, run the following against a
disposable pgvector database named by `SPATIAL_TEST_DATABASE_URL`.

```sh
uv run --with fastembed python scripts/compare_retrieval.py bundles/2026-11-21
```

This small diagnostic re-embeds the same passages with MiniLM and compares passage hits
against 19 supporting spans and six unrelated questions. It uses campus-wide scope and
the bundle’s original anchors. It does not evaluate answer generation or calibrate the
deployed embedding model.

Summaries are built one clearance class at a time, lowest first, and a summary only ever
reads passages of one document, which all share a class. The summariser refuses anything
else, and load checks the bundle's record again: every summary's sources must be
passages of its own document and its own class, or the snapshot fails. So what a
visitor's search can match never came from a staff or maintenance document.

A document longer than about 20,000 characters is summarised window by window, then the
part summaries are summarised into one. Parts stay in the bundle.

`documents/summaries.jsonl` keeps each summary with its sources, the hash of what the
model read, the deployment, the model, the prompt version (`summarise-document@1`, the
words are in `summaries.py`) and the tokens. A rebuild reads them from there. Load never
makes one. A summary made under another prompt version is made again.

## Load and promote

The layer has a Postgres database of its own on the site's instance. Ingestion owns its
DDL (`packages/core/src/spatial_core/ddl/`) and applies it on every run; nothing else
migrates it. Create the database once, owned by ingestion's login, and pgvector in it as
the superuser, since the owner may not create extensions and load won't try:

```
CREATE ROLE ingest LOGIN CREATEROLE PASSWORD '...';
CREATE DATABASE spatial OWNER ingest;
\c spatial
CREATE EXTENSION vector;
```

The owner only needs `CREATEROLE` when `spatial_reader` does not exist yet. Homelab
creates it beforehand, so there the owners go without.

Then, with `SPATIAL_DATABASE_URL` (or `--database-url`) naming that login:

```
uv run ingest load --date 2026-09-15      # write bundles/2026-09-15 and check it
uv run ingest promote --date 2026-09-15   # make it current
uv run ingest promote --date 2026-09-08   # roll back: the same command, the previous date
```

Load also writes the document chunks and summaries to a search index, one per snapshot,
named after the venue and the date (`spatial-kit-campus-sued-20260915`). By default that
index is a table in the same database, `search."spatial-kit-campus-sued-20260915"`, with
a `vector` column of the size the manifest records (512 for embeddinggemma, 1536 for
`text-embedding-3-small`) and an English `tsvector` of title and text. Load checks
pgvector is there and fails the snapshot if not. It grants the table to `spatial_reader`
itself, since the database sets no default privileges. Load uses the vectors already
stored in the bundle. Set `SPATIAL_SEARCH_DIR` for the file-backed test index. Otherwise
load and serve use PostgreSQL with pgvector. Existing deployments switching indexes must
reload their bundles into Postgres before serving them.

`ingest load --gold gold.json` also asks a question set of the new snapshot and prints
how it went. That never fails a load. See "On a freshly loaded snapshot".

Load writes a snapshot as three schemas (ADR 0001 in the site's repository):

```
snap_20260915_osm    the bundle's osm/ half: sourced from OSM or derived by a rule (ODbL)
snap_20260915_seed   the bundle's seed/ half: the generated inventory
snap_20260915        views joining the two, which is all the service reads
```

It first checks each part against the sha256 in the manifest and parses every record,
then writes, then checks what it wrote:

- the tree has exactly one root
- every space has one parent, which is a space of the snapshot
- every ancestor path is its parent's path plus its parent
- every span names spaces of the snapshot
- every edge names spaces of the snapshot
- every visible space is a space of the snapshot, and its parent is visible too
- the visible sets nest: visitor within staff within maintenance
- the OSM schema holds no seed rows, and the seed schema only seed rows
- the seed schema holds no edges
- every asset sits in exactly one space, and is of a type of the snapshot
- every asset's ancestor path is its space's path plus its space
- a door asset is bound to a door of the snapshot
- tasks name their type; events name their asset and task
- a visible asset's type is cleared and its space is visible, and a type is visible only
  through a visible asset
- the visible assets and the visible asset types nest, like the spaces
- each table holds as many rows as the manifest says
- every chunk belongs to a document of the bundle and carries that document's anchors,
  no more and no fewer
- every chunk is anchored to spaces, types and assets of the snapshot
- every chunk's clearance class is its strictest anchor's, by `document-clearance@2`,
  worked out from the document's anchors and not from the chunk's own id lists. A chunk
  that dropped its strictest anchor and filed itself lower used to agree with itself
- every chunk's ancestor ids are its space and asset anchors' paths
- every summary was built from passages of its own document and its own clearance class
- every document in the index has exactly one summary, and it is one the bundle recorded
- the index holds as many chunks as the manifest says in all, and as many passages and
  as many summaries per clearance class

The chunk checks run over what the index gives back, not over the bundle. The link check
is reported in the log and never blocks.

A snapshot that fails any of them is recorded as failed in `control.snapshots` and
`promote` refuses it. Its schemas and its index stay, for looking at. Loading the same
bundle again rebuilds the schemas and the index from scratch, so it yields the same
stores.

Load never moves the current-snapshot pointer (`control.current_snapshot`, one row), and
it refuses to reload the current or the previous snapshot, since conversations may be
held on either. Promote is one update of that row: the snapshot it names becomes current
and the one it replaces becomes previous. The row names the search index too, in
`search_index` and `previous_search_index`, beside the snapshot whose row in
`control.snapshots` names the schema pair. The next load drops every snapshot older than
both, index included; snapshots loaded but not yet promoted stay until they are older
than both too.

The service gets a login that is a member of `spatial_reader`. That role can read
`control` and the views schemas and nothing else; it cannot write anywhere. Ingestion's
login owns every object and is the only one that writes.

Each load and promote also writes its log to `bundles/<date>/runs/`. The logs are not
parts of the bundle, and the manifest does not list them.

## The rules

The clearance and visibility rules, for spaces and for assets, live in
`packages/core/src/spatial_core/clearance.py`, since the service imports them too. There
are no per-element overrides: a rule that gets a room wrong is fixed by changing the
rule.

Every derived value in a bundle names the rule that made it. The rules are plain
functions under `packages/ingest/src/spatial_ingest/rules/`, each with its own tests.
The two crossable rules are in `packages/core/src/spatial_core/circulation.py`, since
the service runs them.

| Rule | What it does |
| -- | -- |
| `site-from-venue-definition@1` | The site is the union of the venue's part ways. Its name comes from the venue definition, because the ways carry none. |
| `containment-by-polygon@1` | A space belongs to the site when its representative point lies in a part polygon, and to the smallest building polygon holding that point. |
| `tier-from-osm-tags@1` | `building=*` is a building. `indoor=room`, `corridor` and `area` sit at the room tier. |
| `floor-from-level-tags@1` | A building gets one floor per level its rooms name. Nobody maps floors as elements on this campus. |
| `level-parse@1` | Reads `level`: `;` lists, `a-b` ranges, half levels. A space hangs from its lowest floor and spans the rest. |
| `room-label@1` | The sourced name (one the name filter left untouched), or else the building's number (or name) plus the room number: "50.34 room 107". No rule, no label, and the space is marked unaddressable. |
| `edges-from-doors@1` | A node tagged `door` or `entrance` joins the room-tier spaces whose outline holds it, one edge each way. On one outline only, it opens from outside. |
| `clearance-from-access@1` | `yes`, `permissive`, `customers` are visitor. `private`, `no`, `delivery`, `permit`, `emergency` are staff. Any other value fails closed to maintenance. The raw tag is kept beside it. |
| `clearance-authored-default@1` | Untagged corridors and areas, and untagged rooms of a public function (toilets, auditorium, classroom, seminar room, hall, library, stairs, elevator, entrance), are visitor. Any other untagged room is staff. Flagged as an authored default, and never over a tag. Doors and spaces above the room tier get no default. |
| `edge-clearance@1` | An edge takes the stricter of its door's tag and the clearance of the space it enters. An untagged door constrains nothing. |
| `visible-by-edges@1` | A space is visible to a persona when an edge it clears enters the space, or, with no edge entering, by the space's own clearance. Its ancestors are visible with it. Only edges through a door count. A snap shows nobody anything. |
| `snap-doorless-room@1` | An `indoor=room` with no door at all is joined to the nearest circulation space on a level they share, if their outlines come within 2 m. Two edges with no door, derived, for routes only. It joins a room to circulation, never two rooms through a wall. Rooms only: a corridor or an area with no door stays as mapped. |
| `snap-open-space-point@1` | A route destination that is a point in open space (a hydrant on the site) is taken to mean the nearest place a route can reach within 5 m. Derived, and flagged in the route with how far the point was moved. Worked out by the service per route, not stored. |
| `crossable-by-tags@1` | What a route may pass through by sourced tags: corridors and areas, stairs and lifts, footways, and rooms tagged hall, lobby, entrance, foyer or corridor. Also what a doorless room may snap to. |
| `crossable-by-door-count@1` | An `indoor=room` with no `room`, `amenity` or `office` tag and three or more doors may be passed through too. Derived, and flagged in every route that uses one, since it may still be an office. Worked out by the service from the persona's own edges, not stored: a door they may not take is not counted, so the same room can be a way through for staff and not for a visitor. |
| `strip-person-names@1` | Removes academic titles with the name after them, and the capitalised words after Büro, Sekretariat, Labor or AG. Runs over names and descriptions. Rooms named after someone are left alone. |

Things that are rough or just not done yet:

- The name filter eats any capitalised noun after its four keywords, so "Sekretariat
  Geschäftsführung" loses a word. One hit on the real campus so far.
- Identical duplicate rooms are not deduplicated yet.
- `repeat_on` is ignored. A stairwell copied onto five levels is one space on its
  `level`.
- The site's name is typed into the venue definition. OSM has no name on the part ways.
- A room with no readable level hangs from its building. The floor is not guessed from
  the room number.
- A room inside the site but in no building polygon hangs from the site and cannot be
  addressed by number.
- A building with no rooms and no `access` tag is entered by no edge, so no persona sees
  it. Entrances on a building outline make edges only where a room's outline holds them
  too.
- A door node shared by spaces on different levels joins them. The door's `level` is not
  checked against theirs.
- KIT pages without verified room mappings still use the building. A room can match
  those pages even if they concern another hall.
- A document's title is the corpus's and stays in the original language.
- The 60 words are asked for, not enforced. The long-document window is counted in
  characters because build has no tokenizer.
- A changed summary causes its prefixed passages to be embedded again.
- An index loaded before summaries existed has no `role` field. Load the snapshot again.
- The Postgres keyword half is `ts_rank` over English stems, ORed. That is not BM25: it
  does not know a rare word from a common one. The vector half is exact cosine after the
  filter, with no ANN index, which is fine for a few thousand chunks and would not be
  for a few million.
- An edge carries where its door is and the level it is on: the door's own `level` tag,
  else the one level its spaces share, else nothing. A door with no level changes no
  level in a route, so a stair door mapped without one makes the climb free.
- The snap only helps a room with no door at all. A room with one mapped door and a
  second unmapped opening gets nothing, and two corridor polygons that meet without a
  door node stay apart, always. The spec says doorless rooms only. On a campus mapped
  with few doors that will leave holes in the graph. Not measured.
- The footways between buildings are in the pull and make no spaces, so there is no
  graph outdoors. No route crosses from one building to another yet.
- The default origin is a door node typed into the venue definition (`default_origin`).
  The build checks it opens from outside into one mapped space and puts it in the
  manifest. KIT's definition names none yet: picking one needs a pull to look at.

## The service

One operation, `POST /turn`, plus `GET /venue` for what a caller needs before it asks
anything (below), `GET /places` for what there is to ask about (see "Places"),
`GET /eval` for the last evaluation run's figures (see "Evaluation runs and the eval
snapshot") and two probes, `GET /health/live` and `GET /health/ready` (see "Health
probes"). `POST /turn` takes a persona, a snapshot (none means the current one), the
conversation's prior state and a question, and returns a turn:

```
{"persona": "visitor", "snapshot": null, "state": null, "question": "Where is 50.34 room 107?"}
```

```
uv run spatial-service
```

It reads its configuration from the environment:

```
SPATIAL_SERVICE_DATABASE_URL     a login in spatial_reader; the service refuses one that can write
SPATIAL_LLM_BASE_URL             optional: an OpenAI-compatible /v1 server that plans and composes,
                                 the Spark's (http://192.168.5.6:8101/v1), with SPATIAL_LLM_API_KEY
AZURE_OPENAI_ENDPOINT            the Azure OpenAI resource, when no /v1 server plans
AZURE_OPENAI_API_KEY             its key
AZURE_OPENAI_API_VERSION         optional, 2024-10-21 by default
SPATIAL_PLANNING_DEPLOYMENT      the deployment that plans, or the model's name on the /v1 server
SPATIAL_COMPOSITION_DEPLOYMENT   the deployment that composes: a different one on Azure, while a
                                 /v1 server's one model may do both
SPATIAL_LLM_TIMEOUT_SECONDS      optional, 30 by default
SPATIAL_TREE_NODE_CAP            optional, 300 by default: how much of the tree the planner sees
OTEL_EXPORTER_OTLP_ENDPOINT      optional; where metrics are pushed. Unset, none are
SPATIAL_SEARCH_DIR               optional local index directory for tests
SPATIAL_MIN_COSINE               optional vector cutoff override in [-1, 1] for all snapshots
SPATIAL_KEYWORD_ONLY             set to on to skip query embeddings
SPATIAL_EVAL_SNAPSHOT            optional: the file an evaluation run wrote its eval snapshot to
SPATIAL_SERVICE_HOST             optional, 127.0.0.1 by default (0.0.0.0 in the image)
SPATIAL_SERVICE_PORT             optional, 8000 by default
```

When `SPATIAL_LLM_BASE_URL` is set, the service requests temperature zero for planning,
recovery and composition. This reduces sampling variation without guaranteeing identical
answers. Azure deployments keep their provider defaults.

With no search index named, the service searches the `search` tables in its own
database, through the same reader login.

With `SPATIAL_LLM_BASE_URL` set, every planning, recovery and composition call goes
there and Azure is not asked. There is no fallback: a server that is down makes the turn
`unavailable`. Azure is still where queries are embedded for a snapshot whose manifest
names an Azure deployment, if the endpoint is set.

The image is `ghcr.io/joranbergfeld/spatial-knowledge-layer-service`, built from
`Dockerfile.service` and pushed on every push to main. It holds core and the service,
nothing of ingestion, runs as a user that is not root and listens on 0.0.0.0:8000.
`python` on its path is the service's own, for a healthcheck that wants one.

### The venue

`GET /venue` says which snapshot is served, so a caller can pin a conversation to it
before the first turn, and what an answer is modelled on:

```
{"snapshot": "2026-09-15", "previous_snapshot": "2026-09-01",
 "sourced_clearance_share": 0.12,
 "personas": ["visitor", "staff", "maintenance"],
 "route_constants": {"walking_speed_m_per_s": 1.34, "stairs_s_per_level": 12.0,
                     "lift_wait_s": 40.0, "lift_s_per_level": 4.0, "storey_height_m": 4.0}}
```

`previous_snapshot` is null when nothing was served before the current one.
`sourced_clearance_share` is the current snapshot's manifest `clearance.sourced_share`,
and null when the manifest has none. It is not worked out again here. The route
constants are the ones routes.py computes with, under longer names: change one there and
it changes here. It never calls a model, so it costs nothing.

When there is nothing to say it answers 503 with a refusal body, the same shape as
`POST /turn`'s: `{"detail": "...", "code": "no-current-snapshot"}` when no snapshot is
current, `{"detail": "...", "code": "store-unreachable"}` when the database cannot be
connected to. The code is what to act on. The detail is for reading and never holds the
database URL.

### Places

A listing of what's on campus, so someone browsing the demo has something to ask about.
Two free reads, no model calls. Both need `persona` and `snapshot` as query parameters,
and the snapshot is never filled in for you.

- `GET /places?persona=visitor&snapshot=2026-10-24`: every building the persona can see,
  each with `id`, `name`, `label` and its equipment types (`type_id`, `name`, `count`,
  `provenance`: `sourced` for OSM fire kit, `seed` for the rest).
- `GET /places/{building_id}?persona=...&snapshot=...`: one building's `floors`, lowest
  first, each with its rooms (`id`, `label`, `ref`), the `floorless_rooms` that hang
  straight off a building with no levels mapped, and its `equipment` as above plus the
  `rooms` holding each type. An asset mapped onto the building itself counts but sits in
  no room, so `count` can say more than `rooms` does. Building ids have a slash in them
  (`osm:way/100`), and that's fine in the path.

It reads the same persona-cut venue a turn does, so whatever is beyond clearance isn't
hidden here, it's not there. No outlines, positions or coordinates, and no individual
assets. Refusals have `/venue`'s shape: 409 `snapshot-dropped` for a snapshot that isn't
served (same as a turn), 404 `no-such-building` for a building the persona can't see or
that isn't one, 503 `store-unreachable`. A missing snapshot or an unknown persona is a
plain 422.

`packages/service/src/spatial_service/listing.py` is the contract, strict models
throughout. `places_contract/` next to it holds bodies for the backend's contract tests
to copy: `places.json`, `building.json` and `building-floorless.json`, read off the test
fixture's mini campus. A test checks they're still what the service answers.

### Health probes

Split the way Spring Boot's actuator splits them, under different paths. Probes read the
status code, the body is for people.

- `GET /health/live` always answers `200 {"status": "UP"}`. It touches no store, no
  model and no file, so it is the one to point a container healthcheck or autoupdate at.
  `/venue` would do for that only once a snapshot is promoted, which is the whole reason
  these exist.
- `GET /health/ready` answers `200 {"status": "UP"}` when the store answers and a
  snapshot is current. Otherwise 503 with `/venue`'s codes:
  `{"status": "OUT_OF_SERVICE", "code": "no-current-snapshot", "detail": "..."}` when
  nothing is promoted yet (nothing is broken, there's just nothing to serve), and
  `{"status": "DOWN", "code": "store-unreachable", "detail": "..."}` when Postgres
  doesn't answer. It looks the current snapshot up on every request, so a promote flips
  it to UP without a restart.

Neither calls Azure OpenAI or moves a metric. Plain `application/json`, no auth, same as
the rest of the service.

### Metrics

The service says how it is used, not who uses it
(`packages/service/src/spatial_service/metrics.py`). Three counters, each a count of
turns, pushed over OTLP/HTTP to `OTEL_EXPORTER_OTLP_ENDPOINT` plus `/v1/metrics`:

```
spatial.turns            every turn
spatial.repair_calls     turns that spent a recovery call, repaired or not
spatial.coverage_gaps    turns that ended in a coverage-gap abstention
```

The repair-call rate is `spatial.repair_calls` over `spatial.turns`, worked out wherever
the metrics land. Every point has the same four labels: `shape`, `persona`, `turn_kind`
and `snapshot`. There is no visitor, conversation, space or asset id, and a test holds
the set to those four.

- `shape` is `unknown` when no plan got as far as running, which covers a model that
  could not be reached.
- `turn_kind` is the turn's kind, except that a coverage-gap abstention is
  `coverage-gap` here and not `abstention`. Two things produce it: a building or bigger
  with no recorded installations, and an attribute no asset in scope carries.
- A request the service refuses (409, 503 with no snapshot) is not a turn and is not
  counted.
- Headers, timeout and the export interval come from the usual `OTEL_` variables, 60
  seconds between pushes by default. `OTEL_SERVICE_NAME` overrides `spatial-service`.
- With no endpoint the OTel SDK is never loaded and recording does nothing.

The host caps a turn at three model calls. Most structured questions need one.

- **Resolve names.** The host looks up visible room labels, building numbers, hall names
  and guide titles. It preserves leading zeros in spoken digits such as "room oh one
  two". A missing hall can trigger a clarification before search.
- **Extract intent.** Clear location and guide requests skip the planning model. When
  the host has a possible guide subject but the wording is unclear, the model gets only
  the question, that subject and up to twelve field names from visible guide passages.
  Field values stay out of planning. The model can select the guide, decline an
  unsupported request or defer to the general planner. The host supplies the place and
  search query. The general planner sees the visible tree, attributes and conversation
  context. It chooses one operation under `request` in `requests.py`. Each operation has
  its own operands. A route takes an origin and ordered destinations, for example. A
  named comparison and a filtered place search use separate formats. For group fit,
  combined capacity or lift loads the model names places and their relationship. The
  host converts both formats to an `Intent` in `intent.py`.
- **Compile and execute.** The host chooses the tools and order, assigns ids and
  references, validates the entire plan, then runs it against the bound persona and
  snapshot. The compiler rejects broad inventory plans when a specific count or category
  request would lose its subject. For example, an unfiltered building inventory cannot
  answer "How many fire extinguishers are installed?" The trace retains the compiled
  plan. A warranty coverage question misclassified as a maintenance schedule is declined
  before staff access is checked.
- **Recover once.** The compiler accepts an independent field lookup with an irrelevant
  calculation attached. It keeps the original scope, requested fields and constraints. A
  repeated building test already enforced by the same scope is redundant. A conflicting
  test still fails. By default, only unknown output fields can trigger a repair. The
  host keeps the original subjects, valid fields and filters. It skips execution of an
  unchanged failed plan. An empty retrieval ends the turn immediately. When both the
  guide decision and the general planner ran, the host skips recovery to reserve the
  remaining call for composition.
- **Answer.** The host renders structured facts with English templates in `render.py`.
  Only document questions call the composer. It receives the question and retrieved
  passages. The host verifies citations and copied quantities before returning claims.

Resolve a building before a room inside it. Explicit tier words distinguish building
numbers from room numbers. If all matches for the final location have the same label and
parent, the host can answer the shared location without carrying an ambiguous place into
the next turn. Asset lookup and routing still require a unique match. The host declines
a route that only goes zero metres back to the same space. It also rejects inventory
plans for guide questions, passwords and durations. For example, a count of missing
warranty start dates cannot establish how long a warranty lasts.

When the planner has no selected equipment or pending asset choice, the model's request
format omits references to individual assets. A correction can reuse the previous room's
building and a party-size change can reuse a selected room. Both resolve against the
current persona's visible spaces. Explicit building numbers in a route must match its
endpoints. A recognized request for live readings, room bookings or changes to equipment
gets an explanation of the service's limits.

The host checks for missing operands on explicit comparisons and adds named, visible
fields to an inspection when it can do so unambiguously. A guide lookup with a verified
title can restrict field selection to that entry even when other halls in the same
building have similar labels. When the original catalogue cannot resolve a name, a
translated guide heading can supply an alias. It must come from the same visible page,
start with the same building number and contain no field separator. A complete name wins
over shorter matches only when every other match shares a strict subset of its terms.
These checks cover specific patterns and do not establish semantic completeness for
arbitrary questions.

When someone asks how to get to a room or hall without a starting point, the host can
give its location or ask which room they mean if the map has no default origin. A
request for a path between places goes to the route planner. A question about barriers
at a named venue can use the accessibility guide.

For attendance changes, a single unscoped hall name can refer to the current selection
when it resolves uniquely to the same visible space ID. The host checks this before
compiling either attempt. Ambiguous names, different halls and comparisons cannot
replace the selection.

`SPATIAL_TARGETED_RECOVERY_ONLY` defaults to `on` in the service and `bench run`. When a
place lookup has one unknown output field, the host maps `floor`, `level`,
`floor_numbers` and `level_numbers` to a visible `levels` field. For explicit room
subjects it also accepts `floors` and `storeys`. A building's storey count is a separate
property. For other unknown output fields, the model can propose equivalent visible
names or decline. The host rejects replacements that merge distinct fields.

Set `SPATIAL_TARGETED_RECOVERY_ONLY=off` to allow a general retry when targeted repair
does not apply. Both modes allow at most one repair. A skipped retry leaves one plan in
the trace and `recovery=not-needed`. Count calls with purpose `recovery` to measure
model use. Local repairs make no such call.

The following triggers permit a general retry when enabled.

| Trigger | When |
| -- | -- |
| `plan-invalid` | The plan does not parse, or breaks a rule: the step cap, a repeated id, a step feeding nothing. |
| `unbound-reference` | A reference binds to nothing: a step resolving a mention the plan lacks, or reading a step that is not earlier or whose output it cannot take. It wins over `plan-invalid`, since a dangling reference breaks other rules in its wake. |
| `malformed-arguments` | A tool rejected its arguments, such as a mention with nothing to look up once normalised, or a scale level the snapshot has no tier for. |

Outcomes that are answers never buy a call: no visible place or asset type matching
(which is also what one beyond clearance looks like), several places matching, nothing
installed in scope, a question of a shape the layer declines. Every step's arguments are
checked before the first step runs. Were they checked as each step came up, a bad later
step would be reached only when the earlier ones resolved, and the recovery call would
tell what the persona can see.

**The step cap is six.** The longest place chain worth reading in one question is three
deep ("room 107 on level 1 of 50.34"), then a type, the assets and a count over them. A
plan over the cap is rejected, not truncated, since a shortened plan answers a different
question. Measured, not guessed anymore: of about 300 plans in the 2026-10-17 runs the
longest had five steps. Mentions are capped at 200 characters and the longest seen was
60\. The open-space snap (5 m, routes.py) is still a choice: the test bench puts every
asset in a room, so it never runs there.

### Assets

Five question shapes run on five tools. `place-location` is "where is room X".
`asset-containment` is "what is installed in room X" and "where are the lights on floor
2". `asset-aggregation` is "which floor has the most lights". `attribute-filter` is
"which lights have no serial number" and "what falls due for service before June".

| Tool | What it does |
| -- | -- |
| `resolve_place` | One place a mention names. As above. |
| `resolve_asset_type` | The visible asset types a mention names: an exact name, else every word of the mention in a type's name ("lights" is every type of light). A set, so nobody is asked which. |
| `assets_in_scope` | Every visible asset under one scope node, or under the whole venue, of the given types if any, passing the given attribute filters if any. One step and one pass over ancestor paths, however many spaces lie under the scope. No call per space. |
| `aggregate` | Those assets counted per space of one tier under the scope. |
| `resolve_asset` | The one asset a follow-up reference points back at. See Follow-ups. It does not find an asset by name. |

That fifth tool came with the fifth shape: `asset-location` is "where is that one", and
ends in `resolve_asset`.

A scale level named in the question sets two things. The place it names is the scope
("the Informatik building"), and the tier it compares across is the grouping ("which
floor"). The tiers are the snapshot's own, so `aggregate` takes whatever the venue has.

Aggregation walks containment only. An asset counts under the spaces on its ancestor
path, so one in a stairwell covering three floors counts once, on the floor the
stairwell hangs from. The service never reads `spans` for a count.

Counts cover what the persona can see and nothing else. The tools are handed a venue
already cut to the visible set, so a hidden asset is not filtered out of a result, it
was never in it. Nothing counts what was left out, so no answer can mention it. Ask the
same question as visitor and as maintenance and the numbers differ, that is all.

The host reports generated and sourced counts separately, for example “3 generated” and
“1 sourced”. A split count must include both parts.

A count also says what it counts, and the host says that too. Where a segment does not
name the type itself, the type's name goes in after the number, with its citation:
"Medical-Dental Clinic has 28 Lighting and Appliance Panelboard". A count over several
types, or any, gets "assets". The model used to have to supply the noun, and on the test
bench it mostly didn't: the first real run came back with "has 1 1" and "has 2
Medical-Dental Clinic". So a count placeholder run straight into another placeholder is
rejected now, unless that one is the type it counts. No plurals for type names, since
"Equip-A1155" has none, so it reads a bit stiff. And the noun is English whatever
language the answer is in. Rough, but nothing a count says is the model's guess anymore.

No recorded installations is not zero. A building, or anything bigger, with nothing
visible installed in it at all is a `coverage-gap` abstention, worded by the host, with
no composition call. That gap is only ever stated at building level or above. Ask about
a room or a floor with nothing in it and the layer looks at its building: if the whole
building is empty the gap is stated for the building, and if not the turn is a plain
`nothing-recorded` abstention that gives no reason. A room is too small a place to call
a gap in the venue's data, and it still is not a zero. In a count across floors, a floor
with nothing recorded is listed apart and never ranked, and the answer has to name it. A
floor with other things installed and none of the type asked for is a zero, and is
ranked.

An asset without a placement reads as `position not recorded` in the trace, and the
answer can say how many of the assets it found have none. A placement is never printed
as coordinates, anywhere.

A question that needs one step's result to choose the next ("what is in the room with
the most lights") is its own shape, `step-dependent`, and gets an abstention. The plan
schema could not run it anyway: nothing reads what `aggregate` produces.

### Space and asset properties

The planner can ask for `properties` on named spaces, a set of spaces within a scope, an
asset type or a previously resolved asset. It sees separate catalogues for visible space
and equipment fields. The host resolves the subjects and executes one `inspect` step. A
comparison keeps the same fields for every subject. Where the source supports it, the
answer also identifies shared levels and the highest listed capacity, including ties. An
equipment question can read the built-in service history and due date fields even when
the snapshot has no readings. In that case the answer says the information is missing.
Searches can only filter on fields present in the visible catalogue.

For a question explicitly comparing a map and a guide, the planner selects one place and
its map fields. The host supplies the original question as the guide query. Ordinary map
requests have no query field. A recovery cannot drop comparison subjects or remove scope
and filters. Structured values keep their record citations and the writer selects
evidence from the retrieved passages. The two sources remain separate in the answer.

Capacity questions support a combined total, a fit check for each alternative, and a
minimum number of trips based on one recorded capacity. The host reads a single
headcount from the question, checks the recorded capacities and calculates the result.
Missing capacity never contributes a zero to a sum. The quantity recognizer handles
digits and English number words through twelve. It does not evaluate arbitrary
expressions.

When exactly one alternative fits, the next turn can refer back to that place. For a
single room with a capacity but no group size, a fit request asks how many people are
coming. This clarification has no list of candidates. A short numerical reply supplies
the missing input. The optional `party` in client-held state carries only a headcount or
a pending request for one. A failed turn preserves it. A new place selection clears it
unless that selection also establishes a group. A single explicit cancellation or
addition can update it for the selected room. Counts are user inputs. The host rechecks
place visibility and reads the capacity from the snapshot on each turn.

The planner uses `@selected` for the previous selection and `@floor` or `@building` for
its visible ancestors. Numbered references such as `@2` use the ordered list from an
outstanding clarification. The host checks the selection and the list independently. A
clarification can also request a starting point, arrival time or group size. The next
planner call receives the missing input in `awaiting`.

For example, a planner can list toilets on level 1 by asking for `ref` and `wheelchair`
with two `where` tests, `amenity eq toilets` and `levels eq 1`. A search checks all its
conditions on the same record. Level equality checks each recorded level. Numeric
inequalities accept plain numbers only. A missing value passes only a `missing` test.
Each row cites its own record and the provenance of each value. The answer lists up to
12 matching records and says how many more matched. Space searches cover labelled,
visible places.

### Attribute filters and service due

`assets_in_scope` takes up to three filters. A filter is an attribute and one of four
tests, and that is the whole vocabulary:

| Test | Passes when |
| -- | -- |
| `recorded` | the asset carries the attribute |
| `not-recorded` | it does not |
| `before`, `after` | the attribute is a date and falls before or after the `date` given |

There is no free predicate. A filter has three fields and the step has no other place to
put one, an attribute's name has to look like a name, and anything else does not parse.
That is a `plan-invalid` trigger.

The filter catalogue contains attributes carried by at least one visible asset per type.
The planner also sees visible type specifications under `venue.attributes`, including
manufacturer, model, parts and labor warranty periods and expected life. An inspection
of one type can cite those specifications once when no individual asset in the result
carries a requested value and the type has all the requested fields. Generated
specifications are labelled. Type defaults do not count as individual observations for
filters. A filter outside the catalogue is a `malformed-arguments` trigger that lists
the names, checked before any step runs. An attribute only hidden assets carry is not in
a visitor's catalogue, so it is rejected in the same words as one that does not exist.
`before` and `after` on an attribute that is not a date are rejected the same way.

Two attributes are not stored on any asset and are in the catalogue anyway:

- `service_event` is the start of the asset's latest service event.
- `service_due` is that, or the installation date where there is no event, plus one
  year. It is worked out when a question asks and stored nowhere. The year is a default
  interval, the same for every asset type. It is nobody's standard, and the trace flags
  it: `default_interval`, `interval_years` and the rule `service-due@1`, with each
  asset's due date and the date it was counted from.

An asset that does not carry an attribute is not recorded for it, and that is all the
layer says. It does not pass or fail `before` or `after`. It is counted apart, and the
answer has to name that count, so "one is due" cannot pass for "the rest are not". The
host writes the words: the condition fills in as "service due before 2026-01-01" and the
gap as "no serial number recorded", and the model only places them. An answer that says
"never" is thrown out, which is a blunt check and the only one on the model's own words.

The trace carries the fill rate of every attribute filtered on, under `assets.filters`:
how many of the assets asked about carry it, out of how many, counting only what the
persona can see. "Asked about" is the scope and the types in the question, so the rate
for "lights in the Audimax" is over the lights and not over everything in the room.

A fill rate of zero is a `coverage-gap` abstention with `gap` set to
`attribute-not-recorded`. The host names the attribute and no model is called. This one
is stated at any tier, since it is about an attribute and not a place. If there are no
assets of the type in scope at all there is no rate, and the answer is a count of zero
as before. The gap turn still leaves its filter in the state.

A filter also works under `aggregate` ("which building has the most lights with no
service event"), in an `asset-aggregation` plan.

### Routes and proximity

The two lowest-priority shapes. `route` is "how do I get to the Audimax", `proximity` is
"where is the nearest extinguisher to room 107". Three more tools
(`packages/service/src/spatial_service/routes.py`, and `nearest.py` beside it):

| Tool | What it does |
| -- | -- |
| `places_matching` | Every visible place a description fits, as a set: by what the room is for (`room`, `amenity`), else by the words of its name. "The nearest toilet" is all the toilets. Only a route reads it. The word list is short and typed in. |
| `route` | The quickest route to a destination: one place, a set of places, or assets. It ends at the nearest. From a place, from where an earlier route ended, or from the default origin. |
| `nearest` | The nearest of some assets to a place, or to the default origin. |

**The graph is the persona's.** It is built from the edges the persona clears, between
spaces they can see. Nothing else is in it, so a route never touches a space beyond
clearance and cannot say one is there. The trace records how big the graph was.

**A route minimises modelled duration.** Nothing is measured:

```
walking   1.34 m/s everywhere                Weidmann 1993, a literature mean
stairs    12 s per level, half for a half    a 4.0 m storey at 0.326 m/s vertical
lift      40 s to take one, plus 4 s a level design figures, not measurements
storey    4.0 m                              a chosen constant
```

Every route comes back with whole seconds, whole metres and those constants, in `routes`
on the turn. Each one stands on its own: both ends, every space passed through with its
seconds and metres, and everything derived it leaned on. Rounding further and wording
are the page's. In the answer text a duration fills in as "41 seconds (modelled)", by
the host, so the word cannot be left out.

Metres are what is walked on the flat. A level change adds time and no distance. Inside
a space the walk is door to door in a straight line, so an L-shaped corridor comes out
short.

**Lifts are in by default.** So a floor only a lift reaches is routable. Stairs win
anyway for a level or two. `step_free` on the route step takes every stair out. The
planner sets it only when the question asks, and nothing in the host ever sets it from
the persona. The spec calls it a constraint. Here it is a flag on the step: the
constraint list is all "this mention within that one" and a flag with no mentions did
not fit it.

**What a route may cross.** Circulation by its sourced tags, plus an untagged room with
three or more doors, which is flagged `derived` in the route wherever one is used. Only
doors the persona may take count. A door into a room they cannot see is not theirs, so
it cannot turn a room into a way through for them. A room with a function that is not
circulation is never crossed, three doors or not. The rooms a route starts and ends in
are always enterable. A doorless room is reached by its snap, flagged too.

**A destination is places before anything is routed.**

- A named place is that place.
- A description is a set, and the route reaches the nearest. Ask for alternatives and
  the next nearest come back too.
- An asset is its space. An asset hung on something bigger than a room (a hydrant on the
  site) goes by its position: the mapped rooms the point lies in, and if it lies in
  none, the nearest place a route can reach within 5 m.
- Typed coordinates are never read. The request has no field for a point either, so
  asset positions are the only points there are so far.

**The open-space snap is 5 m.** Chosen, not measured, since there is no bundle here to
measure on. About a corridor and a wall: enough for a hydrant on a facade or a point
dropped just outside a door. It hides at most about four modelled seconds. The snap
distance is reported with the route and not added to its metres.

**The origin defaults.** A route step with no origin starts at the venue's default
origin, one entrance shared by every persona.

**No route is one abstention.** `no-route`, with the same words, whether a restricted
corridor is in the way, the crossing rule stopped it, the mapping has a gap, the venue
names no default origin, the destination came to no place or the only way is by stairs
and step-free was asked for. The trace gives no reason either. It says the step found
nothing and stops. A place the persona cannot see never gets that far. It is
`no-such-place`, as everywhere else.

**A plan holds at most two route steps, each with at most three alternatives.** Over
either and the plan is rejected.

**Proximity** is by modelled duration when a route reaches any of the assets, and the
answer carries that route. When none does, it is by shared containment: the assets in
the smallest space that also holds the anchor (same room, then floor, then building).
The trace says which, and the answer does not call the second one a distance.

**Follow-ups.** A route answer leaves the last route in the state (below). "And from
there to the library?" is a route whose origin is a follow-up reference to the place the
last one ended at. A route or a nearest step can also read the one asset a follow-up
points at ("the nearest extinguisher to that one"), which stands for its space. The
planner is told whether the last route was step-free and asked to keep it when the
question carries on. That is the one way step-free outlives its question, and it still
never comes from the persona.

Rough, all of it. Not measured against anything, and the spec lists both shapes as
unmeasured. A space with no outline cannot be routed to. Type and description matching
are word lists.

### Planned maintenance

`asset-maintenance` is "what maintenance do the AC units need" or "how often are the
extinguishers in 50.34 checked". One more tool
(`packages/service/src/spatial_service/maintenance.py`):

| Tool | What it does |
| -- | -- |
| `maintenance_tasks` | The planned jobs (COBie Jobs, `maintenance_tasks` in the snapshot) on the types of an assets step's assets, or of the one asset a follow-up points at. |

```
resolve_place -> resolve_asset_type -> assets_in_scope -> maintenance_tasks   asset-maintenance
resolve_asset -> maintenance_tasks                                            asset-maintenance
```

**The answer is a table.** Jobs hang off a type, so the jobs are the ones on the types
asked about, or on the types the scope holds when the question names none. They go back
in `maintenance.tasks` on the turn, one row per job record, values as recorded (the
Clinic's step rows and its "n/a" included), at most 30. The host writes the lead-in: how
many of the assets are there, how many planned jobs each type has, and which types have
none. For interval questions the lead-in also includes the task name, frequency and unit
with the type citation. Generated schedules are labelled explicitly. A planned interval
establishes neither a past service date nor a live work order.

**Nearby.** Whoever services the lights in one room probably does the rest of the
building while they're there. So when the scope is below building tier, the other
visible assets of the same types in that building (types with a job, and in scope) are
counted per floor, in `maintenance.nearby`, and the lead-in says so. Plain counts. Due
dates don't come into it yet, which might turn out dumb in practice.

**Staff and maintenance only.** A visitor asking this shape gets `staff-only`
("Maintenance plans are only shown to staff."), decided by the host from the shape
before any step runs. Same words whether the type exists or not. A job is read only
through a visible type, so staff don't see the jobs on maintenance-only kit.

Types asked about with no job at all are a `coverage-gap` with `gap` set to
`no-planned-maintenance`, naming them. No model is called for it. What a manual says
about servicing stays `asset-document`.

The demo venue's jobs are authored (inventory.json, see above), so they're plausible and
that's it. Measured only by the hand-written questions.

### The collapsed tree

The planner is shown the top of the containment tree: labels and tiers of the spaces the
persona can see, cut by code at the deepest level where everything down to it still fits
under `SPATIAL_TREE_NODE_CAP` spaces. What lies below the cut is given as counts per
tier. The model never expands it. A plan names a scope in words and the tools look under
it.

The depth is measured every turn and recorded in the trace under `tree`: the depth of
the cut, the depth of the whole visible tree, and how many spaces each has. On the test
fixture (12 spaces for a visitor) the default cap shows all four levels and a cap of 8
cuts it at the floors. On the test bench a visitor sees 88 spaces, staff 249 and
maintenance 274. The cap used to be 200, which cut staff and maintenance at the floors,
so their planner never saw a room name. It's 300 now. The cut goes a whole level at a
time, so anything from 274 up shows every room and costs the same here; 300 leaves a bit
of headroom and keeps the tree to roughly 2,400 tokens (about 8 a space). That cost
something: a planning call went from about 4,000 input tokens to 6,100 on average over
run 2026-10-17-5d907262, all of it on staff and maintenance turns (the visitor's tree
didn't change), and the run cost $4.87 where the one before was $3.41. Hand-written
questions went from 41% to 51% correct. The campus is still unmeasured. With a few
hundred buildings it will most likely cut at the buildings or above.

A turn is one of four kinds:

| Kind | When |
| -- | -- |
| `answer` | Every step found what it needed and the composition passed its checks. |
| `clarification` | A step matched several places, or the mention was a bare room number, which is never a label. Or a follow-up reference pointed at more than one asset. The candidates are all visible to the persona, at most six. The state carries them, and the next turn's planner sees their labels. |
| `abstention` | `no-such-place` when nothing the persona can see matches. A place beyond clearance and a place that does not exist give the same abstention, and the same trace but for the words asked. `no-such-asset-type` is the same for a type. Also `nothing-at-scale-level`, `step-dependent-question`, `unsupported-question`, `plan-rejected` and `composition-rejected`. `nothing-referred-to` when a follow-up reference has nothing to point at. `no-document` and `ungrounded` for document questions (see Documents in an answer). `nothing-recorded` is a room or floor with nothing in it, inside a building that has installations: no reason given. And `coverage-gap`, with the turn's `gap` saying which: `no-recorded-installations`, when nothing the persona can see is installed in a building or anything bigger, `attribute-not-recorded`, when no asset asked about carries the attribute filtered on, or `no-planned-maintenance`, when no type asked about has a planned job. A gap in the data, not a count of zero. `staff-only` when a visitor asks for maintenance plans. Nothing else gives a reason. `no-route` is any route that cannot be found, whatever stopped it, and `nothing-near` a proximity question with nothing to be near. |
| `unavailable` | A model could not be reached. HTTP 503, no answer, and the prior state back unchanged. |

Every turn carries its trace, the new conversation state, each model call's token usage
with the deployment that served it, and `recovery`: `not-needed`, `repaired` or
`unrepaired`, so the repair rate is a count over turns. A second plan that calls the
question unsupported runs nothing, so it counts as `unrepaired`. The trace holds the
shape, the step and call caps, the tree's measure, what was resolved and how, the
provenance of every label in the answer, and any authored default clearance among them.
For an asset question it holds the types asked for with the rule that cleared them, and
under `assets` the scope, the grouping, the rows as numbers, and every asset touched
with both provenance fields: record provenance, and the value provenance of its name and
placement with the rule or basis. Assets are listed one by one up to 200. Past that they
are still all accounted for, by provenance class, and the steps carry every id. Under
`plans` it holds each version of the plan: as the model wrote it, its verdict and
reasons, each step it ran with its result ids, the trigger it raised, and for the second
version its changes against the first as JSON Pointer paths. Steps and mentions are
matched by id, so one added or dropped at the front shows as one change.

A conversation keeps the persona and snapshot it began with, and is refused once its
snapshot is neither current nor previous. That refusal is a 409 with
`"code": "snapshot-dropped"`, and a snapshot id that never existed gets the very same
one. The caller ends the conversation on that code, it does not parse the message.

Rough or not done yet on the asset side:

- Asset types match on the words of their name, with a trailing "s" folded off. "AC
  units" finds "AC Unit Type 1". "Air conditioners" finds nothing, and neither does any
  synonym. The planner receives up to 40 visible type names as hints.
- A space with no label cannot be named, so it cannot win "which has the most". Its
  count is in the trace and the answer gets one row for everything in unlabelled spaces.
- An answer spells out twelve rows and counts the rest.
- A campus-wide question puts every asset id in the trace's step. That is a lot of ids.
- Nothing uses an asset's placement yet beyond saying whether it is recorded.
- A filter compares against a date the plan carries. The planner is not told today's
  date, so "what is overdue" only works if the question names a day.
- A filtered answer counts assets by type or by space. It does not list them one by one
  with their due dates. Those are in the trace.
- The catalogue is kept per type but checked flat: a filter on an attribute that some
  other visible type carries passes the check and comes out as a fill rate of zero.
- The filters in force are told to the planner, which has to repeat them in its plan for
  a follow-up to stay filtered. Code does not apply them by itself, and no real model
  has been asked to yet.
- There is no test for a value ("made by X"), only for presence and for dates.
- The host renders structured answers in English. Document prose still depends on the
  configured model.

### Documents in an answer

Two more shapes, one more tool. `asset-document` is "what does the manual say about
servicing the unit in this room". `place-document` is "what does the Audimax's page say
about access". Both end in `retrieve_documents`, which takes anchors from an earlier
step and either the original guide question or a query from the planner.

```
resolve_place -> resolve_asset_type -> assets_in_scope -> retrieve_documents   asset-document
resolve_asset -> retrieve_documents                                            asset-document
resolve_place -> retrieve_documents                                            place-document
```

The second one is the follow-up: "what does its manual say", about the one asset an
earlier turn found. `resolve_asset` reads conversation state, so an asset the persona
cannot see is not there to point at and the turn ends in `nothing-referred-to` before
anything is searched. The answer opens with the asset's room and a count of one, like
any asset-document answer. It reads stiff.

The anchors are ids the persona can see, and nothing else:

| Anchored by | The ids the filter names |
| -- | -- |
| assets | the assets the step found, and the types of those assets |
| one asset | that asset and its type |
| a place | the place and every visible space under it, the visible assets under it, and their types. Plus the spaces above it, up to and including its building |

A room inherits documents attached to its floor and building. A document tied to a
specific hall can be reached from that hall or a scope containing it. Rooms in the same
building do not inherit one another’s documents.

The filter the index gets is: clearance class within the persona's, and at least one of
the chunk's anchors among those ids. The spec used to word it as three clauses
(clearance, scope matches or a type is visible in scope, an anchor in the visible set).
Spelling the scope out as the visible ids in it folds the last two into one, and the
spec says so now too (#26). It is a bit stricter in one corner, on purpose: a document
tied to the scope only through something the persona cannot see does not come back, even
if another of its anchors is visible elsewhere.

A type only gets into those ids through a visible asset of it. So a manual anchored to a
type is retrievable through such an asset and no other way, and a manual for panelboards
does not exist for a visitor.

The search is hybrid: keywords and the query's embedding, fused with RRF by the index.
The query is embedded by the deployment the snapshot's manifest names, the one that
embedded the chunks, with the query prompt the manifest records in front of it. When the
service has `SPATIAL_EMBEDDING_BASE_URL`, `SPATIAL_EMBEDDING_API_KEY` and
`SPATIAL_EMBEDDING_MODEL`, a snapshot embedded by that model has its queries embedded on
that server. Any other snapshot's go to the Azure resource. That only works while the
deployment its manifest names is there: prod's `text-embedding-3-small` was deleted
after 2026-11-21 went live, so promoting an older snapshot gets document turns that
answer `RetrievalUnavailable`, and going back that far means building it again. The
server answers at the model's native size, and the service cuts the vector to the
snapshot's size and normalises it again, which is the same vector a Matryoshka cut on
the server would give. The filter runs in the index before anything is ranked, so a
document the persona may not read cannot take a slot and shorten the answer. The host
checks every hit against the same filter. Only passages participate in live ranking.
Vector candidates must reach the snapshot’s cosine cutoff before fusion. Keyword matches
remain eligible independently. Summary-only matches cannot pull in unranked passages.

The service and benchmark use **0.60** for `google/embeddinggemma-2` at 512 dimensions
with summary-prefixed passages. Older Gemma snapshots predate the optional prefix and
use it too. Other configurations retain 0.25. Leave `SPATIAL_MIN_COSINE` unset for these
defaults. Setting it overrides both, including for previously served snapshots. The
trace records the effective cutoff for hybrid retrieval.

We chose 0.60 for this Gemma configuration. On the KIT retrieval sample, it retained all
19 supporting passages in the top five and left three of six unrelated queries with
keyword matches. Raising it to 0.62 gave the same results with less margin for weaker
matches. Paired end-to-end evaluations showed no consistent benefit from lowering it to
0.25. Assess answer relevance separately from passage similarity.

For accessibility guides with a heading and labelled lines, the composer selects field
IDs by matching the requested place and the meaning of the field values. An explicit
negative or qualified statement can answer a question. A matching topic alone cannot.
The host copies each selected line and its heading verbatim from the same passage. The
writer may give a field ID alone or prefix it with its exact heading. Unknown or
mismatched IDs invalidate the draft. An empty selection means the writer found no
answer. For other documents the composer sees the question and each passage’s ref, kind,
title and text, and writes claims with passage refs such as `p1`. Both paths use the
same provenance checks and website entailment review. The host writes the introduction
separately.

What the host checks of a document segment, and drops the segment for, alone, with a
note in the trace's `dropped_segments`:

- it cites a passage that was not retrieved this turn
- it quotes a span (in double quotes) that is not in a passage it cites, word for word.
  Whitespace is the only thing folded.
- it names a fact and cites a passage too. A segment rests on facts or on passages,
  never both. "MAIN MECHANICAL ROOM is within Second Floor" citing a floor plan is a
  fact the plan can't back, and the NLI check rightly drops it. That was most of the
  first run's failures. It's dropped here now, before anything scores it.
- it says what the documents don't say ("the documents do not say anything about X").
  Nothing entails an absence. That one is a short list of wordings, not a parser, so a
  new way of saying it will get through until someone adds it.
- a number occurs outside a verified quotation or an exact excerpt of a cited passage. A
  partial measurement such as “9” from “90 cm” fails.

The host checks required facts and paired counts on the surviving structured sentences.
A dropped segment cannot satisfy them. If no passage claim survives, the turn abstains
with `ungrounded`. The website backend separately checks entailment. Each segment
carries the full English text of its cited passages and the spans copied from them.

- A translated passage is quoted in translation. `translated` and `language` say so and
  `url` is the original's.
- A source that was offline at build has `url: null`, with `link_status` and
  `link_checked_on` giving the day build looked.
- The trace records the query, index, filter sizes, document date and similarity
  information.

An empty retrieval ends the turn immediately with `no-document`. The trigger stays in
the trace. There is no second query that could widen the scope or reveal why nothing
matched.

A turn also reports `embedding_calls`: the deployment and tokens of each query
embedding, apart from `llm_calls`. It is paid for, but it is not one of the three model
calls.

Rough edges:

- Campus-wide filters can name many space and asset ids.
- The cutoff applies to vector candidates only. A shared keyword can still return an
  unrelated passage. Test both supported and unrelated questions before tuning it.
- Exact quotations allow whitespace differences. Punctuation changes can lose a segment.
  Only straight and curly double quotes mark quotations.
- The real corpus has no manuals yet, so `asset-document` only finds anything on the
  mini campus fixture.
- The automated suite uses scripted models. Evaluate writer relevance, abstention and
  website entailment with the serving models before release.

### Follow-ups

The host resolves phrases such as "the final option" against the order of the visible
choices. A building number can narrow a choice. If a guide question ended without
resolving a place, the next facility question can reuse the previous question's explicit
hall name. The host must find a unique match in the current persona's visible guides. A
newly named guide takes precedence.

The service keeps nothing between turns. The state comes in with the request and the new
one goes back out. It holds:

| Field | What |
| -- | -- |
| `questions` | The text of earlier questions, oldest first, the last three. Composed answers are not carried. |
| `place` | The last place a turn resolved: the one located, the scope looked under, or the one space that came out on top of a count. |
| `guide` | Optional title of the single guide cited in a place answer. Rechecked against visible titles in the current place before reuse. A new place clears it. |
| `asset_types` | The asset types the last asset question asked for. |
| `assets` | The assets the last containment answer rested on, if there were six or fewer. An answer over more leaves none: nobody can point at one of forty. |
| `since` | For each of those three, the turn that set it. |
| `constraints` | The constraints in force: one per attribute filter of the last asset question, kind `attribute-filter`. Scope and types as ids, the filter (attribute, test, date) in `args`. An asset question replaces them, with none if it had no filter. Any other turn leaves them. The next planner hears them as `conversation.filters`, minus any whose attribute is not in the persona's catalogue. |
| `route` | The last route, kind `route`: its ends as space ids, origin first, and `step_free` in `args`. A default origin is not an id, so then only the destination is there and `args.default_origin` is true. Seconds and metres are not carried, a follow-up routes again. The next planner hears it as `conversation.last_route`, by name. A route answer replaces it, any other turn leaves it. |
| `pending` | The candidates a clarification offered, their kind (place or asset) and the turn that offered them. Its `mention`, the words that were ambiguous, is capped at 200 characters like a plan's own mention. Longer and the request is refused. |

A turn that resolves nothing for a slot leaves it alone. So a third question can reach
back past the second, and the trace says which turn it reached.

The host can resolve "the last one" or "the one in 30.10" against the visible choices of
a pending place clarification. A building number must select exactly one candidate. For
guide follow-ups such as "And the lift hours?", the cited title can supply the subject
even when the previous question omitted the hall. An explicit new hall takes precedence.
Both the host and the planning model use `refers` for references, which the executor
resolves.

| The words | In the plan | Resolves to |
| -- | -- | -- |
| "that one" | kind `asset`, `{"to": "earlier-turn"}` | The asset in state. Several is a clarification. |
| "like it" | kind `asset-type`, `{"to": "earlier-turn"}` | The type of the asset in state. Assets of several types is a clarification over the assets. No asset held, then the types in state. |
| "there" | kind `place`, `{"to": "earlier-turn"}` | The place in state. |
| "the second one" | any kind, `{"to": "candidate", "ordinal": 2}` | The second candidate the pending clarification offered. Read as an asset type, that asset's type. |

A step over such a mention reads state and looks nothing up. The trace lists each one
under `references`: the words, the kind, where it pointed, the outcome, the ids and
names it came to, the turn those are from, and for "like it" the asset it went through.

Nothing to point at is a `nothing-referred-to` abstention, and buys no recovery call. An
ordinal past the last candidate offers the same candidates again. An asset candidate
carries its id, the room it is in and whether its position is recorded, since two lights
of one type in one room share everything else.

None of the incoming state is trusted. Before anything reads it, every id is checked
against what the persona can see in this snapshot, and whatever fails is dropped. A
tampered id, a stale one and one a persona was handed but cannot see all go the same
way, and the turn that follows is identical to one where the id was never there. A
constraint or a route is dropped whole if any id in it fails. Dropped candidates go
before ordinals are counted.

Rough here:

- An asset can only be reached by pointing back at it. "Where is Light Fixture B1 10" is
  a rejected plan.
- "Those", meaning several assets at once, has no tool to feed. It asks which one.
- Without prior context the host ignores invented references on literal names in the
  question. Test real follow-ups separately with the serving model.

## The test bench

Quality figures are not measured on the campus. They are measured on a real building
handover: a COBie workbook, the IFC models it was exported from and the O&M documents
handed over with it. That is the test bench. It goes through the same build, the same
bundle, the same load and the same invariants as the demo venue, into a database and an
index of its own.

```
uv run ingest fetch-handover --to handover/        # the pinned files, about 250 MB, once
# OCR the documents yourself into handover/ocr/<file name without .pdf>.txt
uv run ingest build --venue test-bench --date 2026-09-15 --handover handover/ --out bench-bundles
uv run ingest load --date 2026-09-15 --out bench-bundles --database-url <the bench's database>
```

The files are pinned by sha256 in
`packages/ingest/src/spatial_ingest/venues/test-bench.json`, the way the Overpass pull
is pinned. Build stops if one does not match. No test and no CI job fetches them. Tests
run on a small hand-made handover in `packages/ingest/tests/handover_fixture/` (13
rooms, 35 components, 12 documents), written by
`packages/ingest/tests/mini_handover.py`.

Source: BSI (2020) "Medical-Dental Test Files," buildingSMART International,
https://github.com/buildingsmart-community/Community-Sample-Test-Files (CC BY 4.0). Read
into the layer's records by the rules below. Nothing of it is in this repository or
redistributed.

A database holds one venue. Load refuses a bundle whose venue is not the one already in
the database, so the bench cannot land in the demo venue's stores or the other way
round. The index is named after the venue (`spatial-test-bench-20260915`).

| Rule | What it does |
| -- | -- |
| `tree-from-cobie-sheets@1` | The Facility is the building and the root. Every Floor row is a floor under it, whatever its category. Every Space is a room on its FloorName. |
| `room-label@1` | The same rule as the campus. A Space's Description is its name, its Name is its number: "CORRIDOR", or "PN 0001 room 1A01" where there is no description. |
| `clearance-from-space-category@1` | A room's clearance from its OmniClass Table 13 category, by code. Corridors, stairs, restrooms, waiting, reception and vestibules are visitor. Electrical, mechanical and equipment rooms, service spaces, hazardous storage, the loading dock and shafts are maintenance. Anything else, a missing category too, is staff. It is not the campus's rule, on purpose, and every one is an authored default: a handover has no access data. |
| `clearance-from-omniclass@1` | Asset types use the campus's Table 23 rule, unchanged. |
| `asset-in-first-space@1` | A Component listed in several spaces (a door in both rooms it joins) sits in the first. |
| `position-from-cobie-coordinate@1` | A Component's point from the Coordinate sheet, or the middle of its box. |
| `position-from-ifc-placement@1` | Else the placement of the IFC element whose GlobalId is the Component's ExtIdentifier. |
| `document-per-file@1` | One document per File, anchored to every row the Document sheet lists it for: a type, a component, a space, a floor, the facility. |
| `anchors-from-system@1` | A document keyed to a System is anchored to each of that system's components. Those anchors are flagged derived. |
| `document-kind-from-category@1` | Product data, O&M and maker's instructions are `manual`. Anything else is `handover-record`, a document kind only the bench has. |

Ids are the sheet's names, slugged: `space:1a01`, `asset:ac-unit-type-1-ac-1`,
`type:door-type-a`, `doc:panelboard-om-pdf`. Two names that slug alike stop the build.
"n/a" is COBie for nothing there and stays a gap.

Rough, or just not done:

- Only the workbook has been through this for real, on my machine: 269 rooms, 366 types,
  5,071 components, visible assets 1,136 / 4,502 / 5,071 per persona, which is what
  decision ticket 70 measured. The IFC reader and the whole document half have only ever
  run on the hand-made fixture. I have not downloaded the models or the 147 MB of
  documents, and nothing here has OCR'd anything.
- The bench's sourced half lands in the schema still called `snap_<date>_osm`, comment
  and all. The split is right (sourced there, seed empty), the name is wrong for it.
- A placement is a point in the model's own metres, put on the globe at an origin the
  definition makes up (0, 0), because the schema wants WGS84 and a redacted building has
  no address. Nothing prints or routes on it.
- The IFC reader is mine and small: placements only, read line by line. Around a minute
  for the four models, at a guess.
- A document with no OCR text reads as "offline" in the manifest. It is skipped either
  way.
- Tesseract reads drawings, wiring diagrams and upside-down pages as junk.
  `readable-passage@1` keeps most of it out: on the 2026-09-15 bench chunks it drops 388
  of 6,943 passages (5.6%), and 35 of 492 documents are left with their title only, the
  floor plans and two of the mechanical room plans among them. Its thresholds were tuned
  by eye on those chunks, nothing more. Upside-down pages read with short tokens ("SUON
  QUON Sc0") still get through, and a drawing heavy with part numbers passes as a table.
  The manifest's `documents.unreadable_passages` says what was dropped, per document.
- The Attribute sheet (door widths, finishes) is not read. Assets carry the six
  Component columns and nothing else.
- Job rows keep the sheet's own "n/a" where a frequency is blank, since the record wants
  a value there.
- Spaces have no outlines, the bench has no edges, and so no routes. By design.

### Gold, the question set and the leak checks

```
gold/            the gold scripts. Standard library only, not a package of the workspace
packages/bench   the harness: question set models, a scripted model, the checks, a CLI
```

Gold is what a correct turn would hold, worked out from the COBie workbook by scripts
that share no code with the layer. They are run as `python -I -S gold ...`, with
site-packages off, where `spatial_core` and friends cannot be imported at all. A test
holds them to that. The clearance tables are typed in again there from the decision
tickets. On the real workbook the two implementations agree on who sees what.

```
uv run bench gold cobie --workbook handover/2013-10-09-Clinic-Handover-v14.xlsx \
    --ocr handover/ocr --out gold.json
uv run bench check --bundle bench-bundles/2026-09-15 --gold gold.json \
    --admin-url postgresql://postgres:...@localhost/postgres --report checks.json
```

The question set is template questions per question shape, each asked as a visitor and
as a maintenance technician, each with its expected turn kind and its own gold: the ids,
the counts, the clarification candidates, the fill rate, the documents retrieval may
return. Nothing is drawn at random, so the same workbook gives the same file. A question
can name a document the persona can't read at a place they can see. That has to end the
way a document that doesn't exist does, and whether anything else matches its title is
up to retrieval, so gold marks it `or_no_document`: an answer from something else or a
`no-document` abstention both count. Routes and proximity have no questions and are
listed as unmeasured. Follow-ups have none either.

`bench check` uses scripted intents from the question slots and a scripted passage
composer. It exercises the intent compiler, tools, renderer and clearance checks in
throwaway Postgres databases. Its login must be able to create databases. It runs three
checks. runs three things:

- **Tool correctness.** Compare turn kind, ids and counts to gold. For a location, also
  check the delivered sentence and the cited containment path against gold. Retrieved
  documents must be within the persona’s reach.
- **Input leak check.** Nothing sent to the planner, the composer, the embedding
  deployment or the index filter holds an id outside the persona's visible set. It also
  looks for names only hidden things carry, and attributes only hidden assets carry. No
  model input here carries an id today, so ids alone would pass a service that showed a
  visitor the whole building by label. What the asker typed themselves does not count.
  It runs under all three personas. Gold is paired for the visitor and the technician,
  so staff are asked the same words with no gold behind them. A leak check needs none.
- **Counterfactual leak check.** The bundle is copied twice. Once with everything
  restricted removed: every space a visitor cannot see, every edge they may not take,
  every restricted asset and document. Once with more added: every restricted asset and
  document doubled, restricted types dropped into rooms a visitor walks through, a
  restricted twin of every document a visitor can read, and a hidden room behind three
  new doors next to rooms a visitor walks through. Each copy is loaded into its own
  stores and the visitor's questions are asked again. Every turn has to come back
  identical, whole, not just in kind, ids and numbers. On a venue with edges it also
  asks the visitor the way to up to 25 rooms they can see, on the bundle and on each
  copy. Routes have no gold, but this check only needs a turn to stay the same.

Each passes or fails. CI runs gold generation, the load invariants and all three on the
hand-made handover, and a failure fails the build.

`--no-counterfactual` skips the counterfactual check, which loads the bundle twice more
and is slow. Handy day to day. `bench run` refuses a checks report that skipped it, so
nothing published ever goes without both.

The demo venue gets the same checks as an internal regression. It has no handover, so
its gold is read off its bundle (`bench gold bundle --bundle bundles/<date>`), visible
sets included. That checks the tools against the stores and not the clearance rules. CI
does it on the mini campus. Nothing from it is published.

Rough here:

- The scripted run on the real workbook passes all three, with 154 questions. That was
  without documents. With the fixture's documents it passes too. Nobody has run it on
  the real corpus.
- The file-backed index used by counterfactual tests has different keyword scoring from
  Postgres. Test retrieval changes with pgvector too.
- Gold only asks with words that name one thing: a label nothing else shares, a building
  and room number, a type's full name. Loose wording is for the hand-written questions.
- An attribute named like an OSM tag (`fire_extinguisher:type`) can be filtered on now:
  the filter's pattern takes the colon. Gold still skips those names, so only a service
  test covers it.
- The counterfactual check missed a real defect once: a door into a hidden room counted
  towards making a visible room crossable. It varied assets and documents only, and it
  asked no route. It does both now. The test bench has no edges though, so on the bench
  the route probes ask nothing. They only bite on a venue with doors, which here means
  the mini campus and a hand-drawn building in the tests.
- Staff turns are only held to the input leak check. No gold, so no tool correctness and
  no counterfactual for them.
- Timing leaks are not looked at.

### Evaluation runs and the eval snapshot

An evaluation run puts the question set to real models and writes down what came back.
Start a cost-capped run by hand.

```
uv run bench run --gold gold.json --checks checks.json --rates rates.json \
    --ceiling 20 --out runs/
```

It reads the service's own environment (the database, both deployments, the index), so
point `SPATIAL_SERVICE_DATABASE_URL` at the test bench's database. It measures that
database's current snapshot. It also wants `SPATIAL_NLI_MODEL_DIR`, see below.

The site serves the Spark, so a run that counts runs there too: `SPATIAL_LLM_BASE_URL`
and `SPATIAL_LLM_API_KEY` for 8101, both deployments set to the model it serves, and the
`SPATIAL_EMBEDDING_*` variables for 8103, through the same tunnels as a build. The Spark
costs nothing per token, but every model a run calls still needs a line in the rates
file, at 0:

```
"nvidia/Qwen3.8-Flash-Next-NVFP4": {"input": 0.0, "output": 0.0},
"google/embeddinggemma-2": {"input": 0.0}
```

Before it calls anything it prints the run id, the snapshot, the deployments, the number
of questions, a cost estimate and the ceiling, and waits for you to type `yes`. There is
no flag to skip that. It refuses to start when:

- the estimate is over the ceiling
- a deployment it will call has no rate in the rates file
- the gold is not the test bench's (the demo venue's regression is never published)
- the checks report is for another snapshot, or skipped a leak check
- the baseline run asked another question set or another snapshot

`rates.json` is yours to keep current. This repository does not know what a deployment
costs. The numbers below are made up:

```
{"currency": "USD", "as_of": "2026-10-01",
 "per_million_tokens": {"gpt-5.4": {"input": 1.0, "output": 8.0},
                        "gpt-5.4-mini": {"input": 0.2, "output": 1.6},
                        "text-embedding-3-large": {"input": 0.1}}}
```

The estimate is a worst case: every turn plans twice and composes once, at assumed call
sizes (8000 in and 600 out for planning, 3000 and 400 for composition). Those sizes are
guesses, nothing has measured them. `--planning-tokens IN:OUT` and
`--composition-tokens` change them, and the run prints what it really used so the next
estimate can be better.

The ceiling is what actually holds. Before every turn the run checks that what it has
spent, plus the dearest turn so far (or the estimate's turn, if that is more), still
fits. If not it stops, exits 3, writes its report and writes no eval snapshot: figures
over the questions it happened to reach are not figures over the question set. It also
gives up after five turns in a row with no model or no index behind them, and on the
first turn that calls a deployment with no rate. That turn is counted and scored, its
unpriced calls are listed in the report with no cost, and nothing more is asked. One
turn much dearer than every turn before it could still overshoot by the difference.

#### What is scored

Each turn is scored a stage at a time (`packages/bench/src/spatial_bench/score.py`). No
model judges anything.

- **Tools.** `bench check`'s comparison: turn kind, id sets, counts, fill rates, by
  exact match. A clarification's candidates have to equal gold's, and gold's are already
  cut to what the persona can see. That last one is also reported as a figure of its
  own.
- **Retrieval.** Recall@5 and MRR of the documents gold says the question is after, over
  the documents retrieved, in rank order. Only questions that are after a document
  count.
- **Composition.** Numbers must come from cited facts or verified source excerpts. Every
  passage claim must also pass entailment.

An answer is correct only when all three hold and the turn kind is the expected one.
Each question is scored against its own persona's gold, and the figures are given per
persona as well.

Results include a confusion matrix, expected turn kind against the kind produced.
Answered-when-it-should-have-declined (gold says abstention or coverage gap, the layer
answered) is counted on its own and should be zero.

Those two do not read the same thing, on purpose:

- The matrix is over what the site would send, after the NLI drop. An answer whose
  document segments the NLI model all drops is an abstention there.
- Answered-when-it-should-have-declined is over what the layer produced, before the NLI
  drop. The layer answered. The backend catching it afterwards does not undo that.

The run report has both kinds per question, `produced` and `layer_produced`.

Entailment uses the NLI model the site's backend runs,
`MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` as fp32 ONNX, with the same
rule: under P(entailment) 0.5 the segment fails. `SPATIAL_NLI_MODEL_DIR` is a directory
with the `model.onnx` and `tokenizer.json` the backend pins. The run records the model
file's sha256 in its deployments, so you can see it is the same file. It needs
`uv sync --extra nli` in `packages/bench`, which nothing else installs.

Decided here, since the spec does not say:

- Retrieval holds for a question when every document it is after is in the top five.
- A segment that cites several passages is scored against each and keeps its best score.
- The kind produced, in the matrix, is what the site would send. The backend drops
  segments the NLI model does not back and abstains when none is left, so an answer
  whose document segments all fail is an abstention there. See above for the one figure
  that reads the layer's own kind instead.
- The run id is the date plus eight random hex digits.

#### Hand-written questions

They live in `questions/hand-written.json`. A model drafted the original questions. I
read them and liked them better than what I'd have written. They aim at words no
template uses ("loo", "elec room", "VAV boxes", "power outlets") and at clearance edges
(a visitor asking for the lift or the gas cylinders). Gold was worked out from the bench
bundle by script, not by the gold scripts, so a bundle bug would end up in both. One
batch targets failures from the first runs, including "the clinic" as a place, a room's
name spelled out ("central mechanical room"), a type by another name ("air handlers"),
"where's the water heater" with nothing before it, two floors compared, "ground floor",
and a document question with no place in it. One thing at a time, so a miss says which.
The maintenance questions were checked with scripted plans against the Clinic bundle.

```
{"format": "spatial-hand-written@1", "venue": "test-bench", "questions": [
  {"id": "boiler-room", "persona": "visitor", "shape": "place-location",
   "question": "Where would I find the boiler room?",
   "expected": {"kind": "abstention"}}]}
```

`expected` is the same as in the gold file (`spatial_bench.questions.Expected`): the
kind, and for an answer the ids, counts and documents you expect, written out by hand.
Give two questions the same `pair` when they are one question under two personas.

A run always reports them apart from the template questions, in the output and in the
eval snapshot. With none, their figures have `n` 0 and null values. That is a normal
snapshot.

#### Everyday KIT sessions

The five visitor regression suites tested 600 prompts at each retrieval threshold. Four
suites repeat the same 40 goals, each in three wordings. That gives the original goals
480 of the 600 prompts. The fifth set tests another 40 goals, often asking for several
facts, comparisons or calculations together. Keep those sets for regression testing and
report the fifth separately. Their pooled success rate cannot estimate success for a
typical user.

`packages/bench/src/spatial_bench/everyday.json` defines 30 tasks on the 2026-11-21 KIT
snapshot. Each persona gets ten sessions, thirteen turns and equal weight. This is a
coverage choice pending real usage evidence. The sessions are authored and visible
during development. They are unsuitable as a blind holdout.

- Visitors find rooms, follow a route and ask about accessibility or missing live
  information.
- Staff check meeting locations, room suitability, access and equipment.
- Maintenance users locate equipment, check inventory and ask about missing service
  records.

The same room question crosses a visibility boundary. A visitor must receive no
confirmation of the hidden room. Staff can locate it. The original rubric describes
mapped equipment. The combined KIT snapshot also contains generated equipment and
inferred maintenance tasks. Keep the original suite frozen for comparisons. In
particular, its fire hose schedule expectation conflicts with a seeded job. Never infer
that a missing record means no work was done.

Use `--everyday-expanded` in place of `--everyday` for the separate
`everyday-expanded.json` suite. It has 150 sessions (50 per role) and 203 turns. It
includes corrections, ambiguous rooms, routes, equipment counts, type specifications,
scheduled work and unavailable live data. The scenarios come from visible snapshot
records and explicit limitations. A separate Qwen generation pass drafted the English
messages from user goals without the answer keys or previous questions. The wording was
reviewed and edited before capture. These are synthetic regression questions. Role
balance is deliberate. Do not treat it as observed traffic or as a held-out test once it
has informed changes.

Check guide claims against the cited source and ask for an explicit fit decision when
the user asks if a group fits. A supported room subtotal can answer a room count even if
the response also lists the building. A generic lack of information does not explain a
specific limitation. Keep generated records distinct from mapped observations.

Use the isolated service and the review workflow below with a separate output directory.

```sh
uv run bench kit-run "$OUT" --everyday --url "$SERVICE_URL" --gate 0.60
# Review and judge the captured responses before scoring.
uv run bench kit-score "$OUT" --everyday
```

Each triple contains the user message, expected action and reviewer guidance. IDs are
ten times the one-based session number plus the zero-based turn number. Each session
starts fresh. Every continuation uses the immediately preceding response for that
persona and threshold. Only the question, snapshot, persona and returned state go to the
service. Treat the results as private across roles.

Score the actual user goal after website review. Accept equivalent supported answers and
check scope, units, qualifications and all requested facts. Require a real route for
directions. A clarification must ask for the missing information. A decline must explain
a real limitation without revealing inaccessible data. Record a reason for each
judgment. The scorer enforces basic evidence and response checks. A person must still
verify the meaning. The main measure is complete sessions by persona and task. One
failed turn fails the session. Report turn results, follow-ups, refusals and plan errors
alongside it. Keep these figures separate from the matched visitor scores.

#### Why more Everyday sessions passed

On 18 December 2026 we ran the same 150
[expanded sessions](packages/bench/src/spatial_bench/everyday-expanded.json) once per
build against the 2026-11-21 KIT snapshot. We kept the Spark models (Qwen3.8-Flash-Next
and EmbeddingGemma 2), 512 dimensions, summary prefixes, passage-only hybrid ranking,
0.60 cosine threshold and targeted recovery fixed. The website's entailment review
changed no responses in these 609 turns.

| What passed | Baseline | Planner and context | Plus completeness checks |
| -- | -: | -: | -: |
| Whole sessions, out of 150 | 86 | 114 | 142 |
| Sessions containing no expected refusal, out of 126 | 82 | 110 | 119 |
| Turns requiring a factual answer, out of 172 | 124 | 154 | 163 |
| Turns requiring clarification, out of 7 | 7 | 7 | 7 |
| Turns requiring a meaningful refusal, out of 24 | 4 | 4 | 23 |
| Follow-up turns, out of 53 | 39 | 49 | 51 |

The last row overlaps the three turn categories. For the second row, exclude the entire
session if any turn calls for a refusal. This keeps the earlier turns in a failed
conversation from earning partial credit.

**The planner could reach facts it used to miss.** The first change gained 31 sessions
and lost three. All 13 equipment specification sessions had failed. Seven plans were
rejected, five looked for documents and one found no recorded value. The planner now
sees fields on visible equipment types and can only refer to an individual asset when
the conversation supplies one. A model number can come straight from a cited type
record. All 13 passed. Those questions cover just ten distinct targets, so one fix
helped several closely related cases.

**A correct fact can leave the question unanswered.** Capacity sessions went from 8 to
15 out of 16. In turns 70 and 71 all three builds retained the same hall ID and party
size of 165. When asked "plus two more now, still ok?", the baseline made two planning
calls and requested only the hall's capacity of 168. The revised parser recognized the
change, applied it to the saved number and computed one spare seat without a model call.
Across the suite, plan rejections fell from 16 to one.

**The second change gained 28 sessions and lost none.** Seven asked for a maintenance
interval. In five of those the intermediate response already contained the frequency in
a task row, while its prose only counted jobs. The service now selects the schedule and
states the interval and its generated provenance. Nineteen more sessions passed because
the service explained a limitation, including two occupancy follow-ups. On 16 of those
19 turns the intermediate build had already abstained. On the other three it had
substituted an access guide for live lift status, capacity for a booking, or scheduled
jobs for open work orders. The last two gains had different upstream plans, so we cannot
credit the checks alone.

**Document ranking explains little of the measured change.** Comparing the first and
third builds, 58 sessions improved and two regressed. Of those 58, 41 never called
document retrieval in either build and 15 stopped calling it. Only two improved sessions
searched documents in the third build. Guide sessions stayed at 18/22 overall, with two
wins offset by two losses. A later guide-only rerun passed 20/22 after improving
full-name matching and recognizing translated headings. The 150-session score above
predates those fixes.

These are synthetic regression results. The same model family drafted the English
questions, the developers could inspect failures, and the final checks recognize
specific language patterns. Automated checks and agent review scored the answers. Treat
142/150 as performance on these cases. To estimate generalization, freeze the build and
use independently written tasks with new information needs, including unfamiliar ways to
request live data.

#### KIT visitor questions by specificity

`packages/bench/src/spatial_bench/kit.json` contains 40 matched families for the
2026-11-21 KIT snapshot. Each family has one goal and three English wordings. Detailed
questions name the source or give full location context, natural questions sound like a
visitor asking for help, and terse questions leave out most context. The first 28
detailed questions preserve the earlier Spark comparison. The other wordings are new.
These are authored scenarios, so they measure sensitivity to wording on this set and
cannot estimate the distribution of real visitor questions.

Each level has 24 guide questions, five locations, seven unsupported controls and four
genuinely ambiguous requests. A short query can still be answerable. For ambiguous
requests, a relevant clarification earns credit. Abstaining avoids a wrong answer but
misses the clarification. Eight questions in each level are follow-ups, included in the
counts above. Each uses the returned state from the same detailed setup question for its
threshold, including any pending candidates. Every other question starts fresh. IDs are
the family number plus 0, 100 or 200 for detailed, natural or terse.

To collect one run against an isolated KIT service, use a fresh directory. This makes
120 real visitor requests and can incur model costs. The gate is an expected trace
value. Configure the service itself to change the threshold.

```sh
uv run bench kit-run "$OUT" --url "$SERVICE_URL" --gate 0.60
```

Keep the raw `turns.jsonl` private. Run the website entailment reviewer on those turns
and save one row per turn in `reviewed-turns.jsonl` with `id`, `gate`, `kind` and the
surviving `segments` including citations and passages. Review those answers against the
question, context and family goal. Record `id,gate,correct,reason` in `judgements.csv`,
with 1 for a pass and 0 for a miss. Check all requested facts, units, qualifications and
the intended subject. Reject guesses and irrelevant claims even when their citations are
valid. Judge the follow-up itself here.

```sh
uv run bench kit-score "$OUT"
```

The offline scorer checks the complete set at each gate, questions, state and evidence.
It reports correctness by specificity and task, top-five guide recall, wrong answers,
recovery count and service latency. Follow-up correctness and success on both turns are
separate. A missing retrieval counts against recall. Reported intervals are descriptive
Wilson intervals within each slice. Related wordings and shared setup turns are not
independent samples. This diagnostic does not publish an evaluation snapshot.

#### Checking response relevance on saved turns

`bench relevance` reads one or more KIT capture directories. Each needs the raw and
website-reviewed JSONL files above. Run it in a private workspace with approved
OpenAI-compatible endpoints. It sends questions, responses, cited evidence and optional
goals to models. It makes no service requests and does not modify the captures. Model
calls can incur charges. This diagnostic runs outside the spending ceiling of
`bench run`.

Use the service's `SPATIAL_LLM_BASE_URL`, `SPATIAL_LLM_API_KEY`,
`SPATIAL_COMPOSITION_DEPLOYMENT`, `SPATIAL_EMBEDDING_BASE_URL`,
`SPATIAL_EMBEDDING_API_KEY` and `SPATIAL_EMBEDDING_MODEL`.

```sh
uv run bench relevance "$RUN/fresh" "$RUN/everyday" --out "$PRIVATE" \
    --reference goals.csv --labels verdicts.csv --workers 4
```

The suite name is the directory's final component. Both CSV inputs are optional. Supply
one `suite,id,question,goal` per question for reference-assisted judgments. Use goals
frozen before capture. Supply one `suite,gate,id,correct` per turn for comparison
against human decisions, where 1 means correct and 0 means incorrect. The scorer joins
those decisions after model calls. It reconstructs the conversation from matching state
within the same suite, gate, snapshot and persona.

- Inspired by
  [Ragas response relevancy](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/answer_relevance/),
  the model sees the answer alone and generates three plausible questions. The score
  averages their embedding cosines against the user's questions in chronological order.
  Gemma uses its sentence similarity prompt for both sides. The retrieval threshold does
  not apply here.
- A separate judgment flags answers that miss the subject, requested operation or
  filter, or any required part. Faithfulness is the fraction of reviewed response lines
  whose claims are all supported by their citations, passages or mapped route. Using the
  exact lines prevents a judge from adding claims during extraction. This score is
  reported independently.
- Clarifications and abstentions receive an appropriateness judgment. The clarification
  includes the choices offered. No cosine score applies to either.

Keep all outputs private. `judge.jsonl` caches structured results by model and request,
including prompt and schema. Reuse the output directory to resume, or choose a fresh one
after changing the served model behind the same ID. Embeddings are batched anew.
`scores.jsonl` contains per-turn evidence, scores and reasons. `summary.json` reports
each gate and suite separately. With labels, it counts caught errors, missed errors,
false alarms and accepted correct responses. Answer relevance AUC estimates how often a
correct response outranks a miss, counting ties half. It requires both classes. Check
disagreements by hand, especially when the writer also serves as judge. These metrics
have no effect on live answers.

#### What a run writes

Three files in `--out`:

- `run-<id>.json` (`spatial-eval-run@1`): the owner's copy. Every question with its
  stages, the estimate, the spend, the adoption rules. Gold ids are in the mismatches,
  so do not publish it.
- `segments-<id>.jsonl`: every segment the NLI model scored, one a line, with the full
  text of each passage it cites, the score against each, the best score and whether it
  was kept. It is there so segments can be labelled and the NLI model checked against
  them. Private: it holds passage text of every clearance class, it is written readable
  by the owner only, and none of it goes into the eval snapshot or the metrics.
- `eval-snapshot.json` (`spatial-eval@1`): what the site reads. Only written when the
  run got through every question.

#### Labelling segments

```
uv run bench label runs/segments-2026-10-17-3ddaadac.jsonl runs/segments-2026-10-17-6f60db21.jsonl
```

It shows each segment with the passages it cites and asks if they say what it says: `f`
faithful, `u` not, `s` skip, `q` quit. It does not show the NLI score, so you can't lean
on it. Every answer goes straight into `labels-<id>.jsonl` beside the segments, so you
can quit whenever and pick up where you stopped.

Then it works out precision, per run and over all of them: of the segments the NLI model
kept, the share you called faithful. Kept and unfaithful is the bad one, since that goes
out to a visitor. Dropped and faithful is counted too. The figures land in
`nli-precision.json` (`spatial-nli-precision@1`) beside the segments, and under 0.85 it
says so, since that's the point where we'd look at an LLM judge instead.
`--precision-only` skips the asking. Labels and figures are private, same as the
segments.

Spend is reported under the ledger category `evaluation`, by deployment and purpose,
with the rates' date. It is never visitor spend and the site's gate never reads it. The
ledger is the backend's. This is the run's report of what to book there. Nothing books
it for you. The eval snapshot has no money in it.

The confusion matrix is also pushed as a metric, `spatial.eval.turns`, to
`OTEL_EXPORTER_OTLP_ENDPOINT` when that is set. Labels: `run_id`, `snapshot`,
`planning_deployment`, `composition_deployment`, `embedding_deployment` ("none" for a
keyword-only run), `nli_deployment`, `question_set`, `expected_turn_kind`, `turn_kind`.
It is a series of its own and never adds to the live `spatial.turns`.

#### The eval snapshot

The service serves it at `GET /eval`, from the file `SPATIAL_EVAL_SNAPSHOT` names. The
contract is `packages/service/src/spatial_service/evaluation.py`, and
`packages/service/src/spatial_service/eval_contract/` holds one body of each kind for
the backend's contract tests to copy: `snapshot.json` (its numbers are made up) and
`empty.json`.

With no run, meaning no file, the answer is exactly this and nothing else counts as
empty:

```
{"format": "spatial-eval@1", "run": null}
```

A file that is there and does not fit the contract is a 500 with
`"code": "eval-snapshot-unreadable"`. It is never turned into the empty answer.

A snapshot:

```
format        "spatial-eval@1"
label         "Measured on a test bench: a real building handover, not this campus"
run           id, date, venue, snapshot, semantic_ranker, gold_sha256,
              deployments {planning, composition, embedding (or null), nli}
figures       template and hand_written, each a section
leak_checks   input and counterfactual, each {passed, date}
unmeasured    ["routes", "proximity", "timing-leaks", "follow-ups"]
```

A section:

```
n                          questions in the set
correct                    a figure
stages.tools               a figure
stages.retrieval           recall_at_5 and mrr, a figure each
stages.composition         holds, numbers and entailment (over segments), a figure each
turn_kinds.matrix          {expected kind: {produced kind: count}}, {} when n is 0.
                           Produced kinds are the four plus "unavailable", as the
                           site would send them, after the NLI drop
turn_kinds.answered_when_it_should_have_declined   {count, of}, on what the layer
                           produced, before the NLI drop
clarification_candidates   a figure
by_persona                 {persona: figure of correct}
```

A figure is `{"value": 0.7532, "n": 154, "ci95": [0.6795, 0.8146]}`. Over nothing it is
`{"value": null, "n": 0, "ci95": null}`. Shares get a Wilson interval. Recall@5, MRR and
the paired differences get a percentile bootstrap with a fixed seed. The run block's
date, snapshot and deployments go for every figure in the file.

The leak checks' pass or fail and date come from `bench check`'s report (`--checks`).
The run does not rerun them. A failed leak check does not stop a run. It is published as
a fail.

Follow-ups are on the unmeasured list because the question set is one turn each. That is
one more than the spec lists.

#### Adoption rules

Worked out and printed at the end of a run, and written to the run report. Nothing
applies them.

- **Summary fusion.** `--compare-summaries` repeats retrieval with the previous summary
  boost on the same queries and scopes. The adoption rule reports whether the paired
  document Recall@5 gain has a 95% interval wholly above zero. Check supporting passages
  and unrelated questions too. A hit on the right document can still be the wrong
  paragraph.
- **Model pair.** `--baseline runs/run-<id>.json` compares this run with an earlier one
  on the same snapshot and question set, question by question. If this run was cheaper
  and the lower bound of its correctness difference is above minus five points, the
  cheaper pair may replace the baseline. Otherwise the baseline stays.

#### On a freshly loaded snapshot

`ingest load --gold gold.json` asks the question set of the snapshot it just loaded,
with the scripted model, and prints how many turns match gold. It is a report. Load
exits 0 and the snapshot can be promoted whatever it says, and even when it cannot run
at all. `bench fresh --gold gold.json --snapshot <date>` does the same on its own, which
is what to use with the ingest image, since that image does not carry the bench. No
figures come out of either. Retrieval there is by keyword only.

Rough here:

- No real run has happened. Not one call to a real model, a real index or the real NLI
  model. Everything above is tested with a scripted model whose token usage the test
  sets, and an NLI stand-in.
- `OnnxNli` has never loaded the model. The label order comes from the model's
  `config.json` when the directory has one, and is assumed to be entailment first when
  not.
- The numbers check excludes labels and verified source excerpts. It checks other digits
  against the segment’s cited values. Numbers written as words still rely on entailment.
- Tool correctness leans on the trace. A model that plans differently from the scripted
  one and still answers right could be marked wrong on a detail of the trace. Not seen,
  since no real model has been run.
- NLI precision, checked on 45 real composed segments from runs 2026-10-17-3ddaadac and
  2026-10-17-6f60db21: 97.6% (41 of the 42 it kept are faithful, 95% CI 87.7% to 99.6%).
  So no LLM judge for now. The one bad keep is true somewhere in the document, just not
  in the passage it cites, and the model let it through at 0.98. It also dropped 3
  faithful ones, two of them because the claim needs two passages together and it scores
  one at a time. About a third of the segments are trivial (`"First Floor Plan"`), which
  flatters the figure a bit.
- Timing leaks are listed as unmeasured and that is all.

## Develop

```
git config core.hooksPath .githooks   # once per clone: scripts/check runs before every push
scripts/check                         # what CI runs: lint, format, mypy, gold, tests
uv run mdformat README.md             # rewraps this file at 88
```

The load and promote tests, and the service's store tests, need a Postgres superuser URL
in `SPATIAL_TEST_DATABASE_URL` and make databases of their own. The server needs
pgvector installed (`pgvector/pgvector:pg16` does), for the search index tests. Without
it they skip, except in CI. The turn tests run against a fixture snapshot in memory and
a scripted model, and need neither.

No test makes a paid call. The venue's pages, the manuals, Azure OpenAI and Azure AI
Search are all stand-ins on localhost (`packages/ingest/tests/stubs.py`), and the root
`conftest.py` points every test's search index at a temporary directory. No test fetches
the test bench's handover either: see The test bench.

## Data

Venue structure is © OpenStreetMap contributors, under the
[ODbL](https://opendatacommons.org/licenses/odbl/). The `osm/` half of a bundle is the
derived database, and the rules above are the method.

The accessibility pages are KIT's (Studium und Behinderung), which allows reuse for
educational, scientific or private purposes with the source named. They are translated,
quoted and linked. They are not OSM's and never go in the `osm` schema: chunks live in
the search index only.

The test bench is the buildingSMART Medical-Dental Clinic sample (CC BY 4.0), credited
under The test bench. It never shares a database or an index with the campus.
