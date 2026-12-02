import json
from dataclasses import dataclass
from pathlib import Path

from ..analysis.data import Dataset, AnalysisError, load_dataset, read_json
from ..pipeline import hash_file


class GraphError(AnalysisError):
    pass


@dataclass
class GraphInputs:
    data: Dataset
    analysis_report: dict
    analysis_directory: Path


def load_graph_inputs(settings, governance_store, analysis_service, source_id: str, analysis_run_id: str) -> GraphInputs:
    try:
        directory = analysis_service.source_directory(source_id)
        data = load_dataset(directory, source_id)
        analysis_report = analysis_service.report(analysis_run_id)
        analysis_directory = analysis_service.directory(analysis_run_id)
    except KeyError as exc:
        raise GraphError("analysis run is not registered", "DATA_UNAVAILABLE") from exc
    except AnalysisError as exc:
        raise GraphError(str(exc), exc.status) from exc
    if analysis_report["versions"].get("clean_version") != data.manifest.get("clean_version"):
        raise GraphError("iteration-one and iteration-two clean versions differ", "VERSION_MISMATCH")
    return GraphInputs(data, analysis_report, analysis_directory)


def read_jsonl(path: Path) -> list[dict]:
    try:
        with path.open(encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]
    except (OSError, ValueError) as exc:
        raise GraphError(f"cannot read {path.name}: {exc}", "DATA_UNAVAILABLE") from exc


def verified_graph_file(directory: Path, name: str) -> Path:
    manifest = read_json(directory / "manifest.json")
    expected = manifest.get("files_sha256", {}).get(name)
    path = directory / name
    if not expected or not path.is_file():
        raise GraphError(f"graph evidence is unavailable: {name}", "DATA_UNAVAILABLE")
    if hash_file(path) != expected:
        raise GraphError(f"graph evidence hash mismatch: {name}", "VERSION_MISMATCH")
    return path
