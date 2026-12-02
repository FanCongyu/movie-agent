# Iteration Three API

Prefix: `/api/graph`.

- `GET /sources` and `GET /analysis-runs`: eligible registered inputs.
- `POST /runs`: build graph with `{ "source_id", "analysis_run_id", "min_co_ratings", "min_user_history" }`.
- `GET /runs`, `GET /runs/{run_id}`, `GET /runs/{run_id}/report`: lifecycle and versioned evidence.
- `POST /runs/{run_id}/questions`: conservative natural-language routing.
- `POST /runs/{run_id}/tools/{tool}`: invoke an exact registered tool.
- `GET /runs/{run_id}/files/{name}`: download only manifest-verified evidence artifacts.

Tool payloads use `user_id`, `movie_id`, `genre`, `limit`, `algorithm`, and `exclude_movie_ids` according to task type. Errors return explicit status codes such as `NOT_COMPLETED`, `VERSION_MISMATCH`, `UNKNOWN_ENTITY`, `INSUFFICIENT_HISTORY`, and `INSUFFICIENT_CANDIDATES`.
