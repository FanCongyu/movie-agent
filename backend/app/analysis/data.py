from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..pipeline import hash_file, hash_manifest

FEATURE_VERSION = "temporal-six-features-v1"
PROFILE_VERSION = "train-genre-profile-v1"


class AnalysisError(ValueError):
    def __init__(self, message: str, status: str = "DATA_UNAVAILABLE"):
        super().__init__(message)
        self.status = status


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise AnalysisError(f"无法读取 {path.name}：{exc}") from exc


@dataclass
class Dataset:
    users: dict[int, dict]
    movies: dict[int, dict]
    ratings: np.ndarray
    manifest: dict
    report: dict
    source_id: str

    @property
    def t1(self) -> int:
        return int(self.manifest["t1"])

    @property
    def t2(self) -> int:
        return int(self.manifest["t2"])


def rows(path: Path, expected: list[str]):
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames != expected:
            raise AnalysisError(f"{path.name} 表头不符合迭代一约定")
        yield from reader


def load_dataset(directory: Path, source_id: str, expected_version: str | None = None) -> Dataset:
    manifest, report = read_json(directory / "manifest.json"), read_json(directory / "report.json")
    for key in ("data_version", "clean_version", "rule_version", "scoring_version"):
        if not manifest.get(key) or manifest[key] != report.get(key):
            raise AnalysisError(f"报告与 manifest 的 {key} 不一致", "VERSION_MISMATCH")
    if expected_version and manifest["clean_version"] != expected_version:
        raise AnalysisError("指定清洗版本与输入版本不一致", "VERSION_MISMATCH")
    source_hashes = manifest.get("source_sha256", {})
    if set(source_hashes) != {"users.dat", "movies.dat", "ratings.dat"}:
        raise AnalysisError("缺少三张源表的哈希")
    if source_hashes != report.get("versions", {}).get("source_sha256"):
        raise AnalysisError("源表哈希在报告与 manifest 中不一致", "VERSION_MISMATCH")
    if manifest["data_version"] != f"raw-{hash_manifest(source_hashes)[:16]}":
        raise AnalysisError("源版本哈希校验失败", "VERSION_MISMATCH")
    clean_hashes = {}
    for table in ("users", "movies", "ratings"):
        path = directory / f"{table}.tsv"
        if not path.is_file():
            raise AnalysisError(f"缺少清洗数据 {path.name}")
        clean_hashes[path.name] = hash_file(path)
    if clean_hashes != manifest.get("clean_sha256") or clean_hashes != report.get("versions", {}).get("clean_sha256"):
        raise AnalysisError("清洗文件哈希与登记结果不一致", "VERSION_MISMATCH")
    payload = {"source": manifest["data_version"], "rule": manifest["rule_version"], "scoring": manifest["scoring_version"], "files": clean_hashes}
    if manifest["clean_version"] != f"clean-{hash_manifest(payload)[:16]}":
        raise AnalysisError("清洗版本派生校验失败", "VERSION_MISMATCH")
    split = report.get("time_split", {})
    t1, t2 = manifest.get("t1"), manifest.get("t2")
    if not isinstance(t1, int) or not isinstance(t2, int) or not 0 < t1 < t2 or t1 != split.get("t1") or t2 != split.get("t2"):
        raise AnalysisError("T1/T2 缺失或不一致", "VERSION_MISMATCH")
    try:
        users, movies = {}, {}
        for row in rows(directory / "users.tsv", ["UserID", "Gender", "Age", "Occupation", "Zip-code"]):
            uid = int(row["UserID"])
            if uid <= 0 or uid in users:
                raise AnalysisError("用户主键非正数或重复")
            users[uid] = row
        for row in rows(directory / "movies.tsv", ["MovieID", "Title", "Genres"]):
            mid = int(row["MovieID"])
            if mid <= 0 or mid in movies or not row["Genres"]:
                raise AnalysisError("电影主键或类型无效")
            movies[mid] = row
        records = []
        for row in rows(directory / "ratings.tsv", ["UserID", "MovieID", "Rating", "Timestamp"]):
            record = tuple(int(row[name]) for name in ("UserID", "MovieID", "Rating", "Timestamp"))
            uid, mid, rating, ts = record
            if uid not in users or mid not in movies or rating not in range(1, 6) or ts <= 0:
                raise AnalysisError("评分包含孤立外键、非法分值或时间戳")
            records.append(record)
        ratings = np.asarray(records, dtype=np.int64).reshape(-1, 4)
        if len(np.unique(ratings[:, [0, 1, 3]], axis=0)) != len(ratings):
            raise AnalysisError("清洗数据含重复或冲突评分事件")
        ratings = ratings[np.argsort(ratings[:, 3], kind="stable")]
    except (KeyError, TypeError, ValueError) as exc:
        if isinstance(exc, AnalysisError):
            raise
        raise AnalysisError(f"清洗表格式错误：{exc}") from exc
    counts = {"train": int(np.sum(ratings[:, 3] <= t1)), "validation": int(np.sum((ratings[:, 3] > t1) & (ratings[:, 3] <= t2))), "test": int(np.sum(ratings[:, 3] > t2))}
    if counts != split.get("counts") or min(counts.values()) == 0:
        raise AnalysisError("实际时间切分计数不符或存在空集合", "VERSION_MISMATCH")
    for table, actual in (("users", len(users)), ("movies", len(movies)), ("ratings", len(ratings))):
        if report.get("disposition", {}).get(table, {}).get("cleaned") != actual:
            raise AnalysisError(f"{table} 行数与迭代一报告不一致", "VERSION_MISMATCH")
    return Dataset(users, movies, ratings, manifest, report, source_id)
