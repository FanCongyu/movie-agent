# Iteration Three Design: Movie Knowledge Graph Agent

## Scope

Add a third workspace to the existing MovieLens application while preserving the iteration-one governance and iteration-two analysis workspaces. The new workspace builds a versioned movie-domain knowledge graph from registered iteration-one data and registered iteration-two artifacts, then exposes recommendation, graph-mining, and link-analysis results through controlled tools.

## Data boundary and graph version

The graph build requires a successful, registered iteration-one source and a successful, registered iteration-two analysis run whose clean-data version matches. Only ratings at or before `T1` participate in graph facts or graph projections. Validation data may be used only to choose documented parameters; test data may be used only for a final offline evaluation and never forms recommendation or graph edges.

The persisted graph contains User, Movie, Genre, and optional derived-analysis entities. It records rated edges, movie-genre edges, source/version metadata, cutoff time, and the provenance of derived iteration-two relationships. A manifest hashes every persisted artifact. A graph version is derived from its input versions, configuration, code fingerprint, and generated artifacts. All downstream results carry that graph version and are rejected when it is unavailable or inconsistent.

## Algorithms and tools

Six independent tools run only from a completed graph version:

| Task | Tool / algorithm | Output evidence |
| --- | --- | --- |
| Recommendation | Content-based genre/profile similarity | ranked unseen movies, score, matching genres and graph facts |
| Recommendation | Item-item collaborative filtering | ranked unseen movies, score, co-rated-neighbour evidence |
| Graph mining | Modularity community discovery | movie community, representative movies, modularity and graph statistics |
| Graph mining | Label-propagation community discovery | movie community, representative movies, convergence/statistics |
| Link analysis | PageRank | ranked movie nodes, score and projection metadata |
| Link analysis | Topic-sensitive/personalized PageRank | ranked movie nodes conditioned on a user or genre seed, score and seed evidence |

When no algorithm is selected, the Agent compares both methods belonging to the requested task. Invalid IDs, insufficient history/candidates, empty projections, unavailable graph builds, and version conflicts produce explicit statuses rather than synthetic results.

## Service and persistence

Introduce an `iteration3` backend module following the established analysis module pattern: schemas, storage, graph builder, algorithms, service, and routes. Build results live under a dedicated artifact directory, include a report/manifest and downloadable non-pickle evidence files, and record task lifecycle state in a dedicated SQLite store.

The natural-language endpoint performs conservative intent routing to registered tool names and returns `tools_called`. Direct tool endpoints remain available for independently testable invocation. Derived recommendation, community, and link-score records are persisted with algorithm and graph-version provenance.

## Frontend

Add an "Iteration Three" workspace/tab. It uses the application’s dark analytical visual language, with a graph-build command card, graph/version health summary, natural-language query surface, algorithm comparison cards, ranked tables, community summaries, and a representative SVG graph view. The page blocks task queries until a graph build has succeeded and renders backend evidence only.

## Error handling and verification

Graph construction validates source registration, input file hashes, time boundaries, iteration-two availability, and clean-version equality before producing a graph. Every tool verifies the graph manifest before loading artifacts. Tests cover graph eligibility/time leakage boundaries, all six direct tools, default dual-algorithm calls, evidence/provenance fields, error statuses, and API routing. The frontend TypeScript build validates UI integration.
