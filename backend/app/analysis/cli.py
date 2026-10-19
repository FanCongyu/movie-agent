"""python -m app.analysis.cli --source packaged-iteration1 [--components 2]."""
from __future__ import annotations

import argparse
import json

from ..config import settings
from ..db import TaskStore
from .schemas import AnalysisConfig, AnalysisCreate
from .service import AnalysisService


def main() -> int:
    parser = argparse.ArgumentParser(description="执行迭代二六算法完整训练、对照与登记")
    parser.add_argument("--source", default="packaged-iteration1")
    parser.add_argument("--clean-version")
    parser.add_argument("--clusters", type=int, default=5)
    parser.add_argument("--eps", type=float, default=2.0)
    parser.add_argument("--min-samples", type=int, default=10)
    parser.add_argument("--min-history", type=int, default=5)
    parser.add_argument("--components", type=int)
    parser.add_argument("--retention", type=float, default=0.9)
    parser.add_argument("--compare", choices=["kmeans", "dbscan"], default="kmeans")
    args = parser.parse_args()
    service = AnalysisService(settings, TaskStore(settings.state_db))
    request = AnalysisCreate(source_id=args.source, clean_version=args.clean_version,
                             config=AnalysisConfig(n_clusters=args.clusters, eps=args.eps, min_samples=args.min_samples, min_history=args.min_history,
                                                   n_components=args.components, retention=args.retention, comparison_clusterer=args.compare))
    row = service.create(request, asynchronous=False)
    print(json.dumps(row, ensure_ascii=False, indent=2))
    if row["status"] == "SUCCEEDED":
        report = service.report(row["run_id"])
        print(json.dumps({"classification_test": {name: value["test"] for name, value in report["classification"].items()}, "clustering": {name: value["metrics"] for name, value in report["clustering"].items()}, "reduction": {name: {"dimensions": value["dimensions"], "explained_variance_ratio": value["explained_variance_ratio"]} for name, value in report["reduction"].items()}, "seconds": report["execution"]["total_seconds"]}, ensure_ascii=False, indent=2))
    service.executor.shutdown(wait=True)
    return 0 if row["status"] == "SUCCEEDED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
