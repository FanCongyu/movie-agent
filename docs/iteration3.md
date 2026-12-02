# Iteration Three: Knowledge Graph Agent

Iteration three builds a versioned MovieLens graph from a registered iteration-one source and a successful, matching iteration-two analysis run. The builder stores User, Movie and Genre entities; T1-bounded rating and genre relationships; and provenance-marked iteration-two derived relations.

All task projections use only ratings at or before T1. The graph service rejects mismatched clean versions, altered artifacts, unknown entities, insufficient user history and unavailable graph runs.

## Registered tools

| Task | Tools |
| --- | --- |
| Recommendation | `recommend_content_genre`, `recommend_item_item_cf` |
| Community mining | `mine_communities_modularity`, `mine_communities_label_propagation` |
| Link analysis | `rank_movies_pagerank`, `rank_movies_personalized_pagerank` |

Unspecified algorithms invoke the two tools for the requested task. Recommendation output excludes already-rated movies and includes genre or co-rating evidence. Community and ranking scores describe graph structure only; they are not movie-quality claims.

## Verification

```powershell
./.venv/Scripts/python.exe -X utf8 -m unittest discover -s tests -v
npm --prefix frontend run build
```
