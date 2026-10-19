from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from .config import Settings
from .db import TaskStore
from .models import SCORING_VERSION, RULE_VERSION, TaskStatus


APP_ID_RE = re.compile(r"application_\d+_\d+")
TABLE_FILES = {"users": "users.dat", "movies": "movies.dat", "ratings": "ratings.dat"}
TSV_HEADERS = {
    "U": "UserID\tGender\tAge\tOccupation\tZip-code\n",
    "M": "MovieID\tTitle\tGenres\n",
    "R": "UserID\tMovieID\tRating\tTimestamp\n",
}


def hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_manifest(values: dict) -> str:
    encoded = json.dumps(values, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def command(command: list[str], timeout: int = 3600) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(command, text=True, encoding="utf-8", errors="replace", capture_output=True, timeout=timeout)
    if result.returncode != 0:
        detail = (result.stderr or result.stdout)[-5000:]
        raise RuntimeError(f"命令执行失败（{command[0]}，退出码 {result.returncode}）：\n{detail}")
    return result


class WorkerRunner:
    def __init__(self, settings: Settings, task_id: str, task_dir: Path, add_app: Callable[[str], None]):
        self.settings = settings
        self.task_id = task_id
        self.task_dir = task_dir
        self.add_app = add_app
        configured = os.getenv("WORKER_PATH")
        self.worker = Path(configured) if configured else Path(__file__).resolve().parents[2] / "hadoop" / "hadoop_worker.py"
        self.hdfs_root = f"/movielens/tasks/{task_id}"
        self.raw_hdfs = ""

    def prepare(self, data_dir: Path, data_version: str) -> None:
        if self.settings.hadoop_mode == "local":
            return
        command(["hdfs", "dfs", "-mkdir", "-p", f"/movielens/raw/{data_version}", "/movielens/scripts", self.hdfs_root])
        for filename in TABLE_FILES.values():
            command(["hdfs", "dfs", "-put", "-f", str(data_dir / filename), f"/movielens/raw/{data_version}/{filename}"])
        command(["hdfs", "dfs", "-put", "-f", str(self.worker), "/movielens/scripts/hadoop_worker.py"])
        seed = self.task_dir / "seed.txt"
        seed.write_text("run\n", encoding="utf-8")
        command(["hdfs", "dfs", "-put", "-f", str(seed), f"{self.hdfs_root}/seed.txt"])
        self.raw_hdfs = f"/movielens/raw/{data_version}"

    def run(self, stage: str, mode: str, fmt: str, paths: dict[str, Path], hdfs_paths: dict[str, str] | None = None) -> Path:
        output = self.task_dir / f"{stage}.out"
        if self.settings.hadoop_mode == "local":
            args = [
                sys.executable, str(self.worker), "--mode", mode, "--format", fmt,
                "--users", str(paths["users"]), "--movies", str(paths["movies"]), "--ratings", str(paths["ratings"]),
            ]
            with output.open("w", encoding="utf-8", newline="") as handle:
                result = subprocess.run(
                    args, input="run\n", text=True, encoding="utf-8", errors="replace",
                    stdout=handle, stderr=subprocess.PIPE, timeout=3600,
                    env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                )
            if result.returncode != 0:
                raise RuntimeError(f"本地工作者失败：{result.stderr[-5000:]}")
            app_id = f"local-{stage}-{self.task_id[:8]}"
            self.add_app(app_id)
            return output

        hdfs_paths = hdfs_paths or {table: f"{self.raw_hdfs}/{name}" for table, name in TABLE_FILES.items()}
        hdfs_output = f"{self.hdfs_root}/{stage}"
        command(["hdfs", "dfs", "-rm", "-r", "-f", hdfs_output])
        streaming_jars = sorted((self.settings.hadoop_home / "share/hadoop/tools/lib").glob("hadoop-streaming-*.jar"))
        if not streaming_jars:
            raise RuntimeError("未找到 Hadoop Streaming JAR")
        aliases = ["hdfs:///movielens/scripts/hadoop_worker.py#hadoop_worker.py"]
        aliases.extend(f"hdfs://{hdfs_paths[table]}#{TABLE_FILES[table]}" for table in TABLE_FILES)
        mapper = f"python3 hadoop_worker.py --mode {mode} --format {fmt}"
        args = [
            "hadoop", "jar", str(streaming_jars[-1]),
            "-D", f"mapreduce.job.name=movielens-{stage}-{self.task_id[:8]}",
            "-D", "mapreduce.job.reduces=0",
            "-D", "mapreduce.job.maps=1",
            "-D", "mapreduce.input.fileinputformat.split.minsize=134217728",
            "-D", "yarn.app.mapreduce.am.resource.mb=512",
            "-D", "mapreduce.map.memory.mb=2560",
            "-D", "mapreduce.map.java.opts=-Xmx512m",
            "-files", ",".join(aliases),
            "-input", f"{self.hdfs_root}/seed.txt",
            "-output", hdfs_output,
            "-mapper", mapper,
        ]
        process = subprocess.Popen(args, text=True, encoding="utf-8", errors="replace", stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        output_lines: list[str] = []
        seen_apps: set[str] = set()
        assert process.stdout is not None
        for line in process.stdout:
            output_lines.append(line)
            for app_id in APP_ID_RE.findall(line):
                if app_id not in seen_apps:
                    seen_apps.add(app_id)
                    self.add_app(app_id)
        return_code = process.wait()
        combined = "".join(output_lines)
        if return_code != 0:
            raise RuntimeError(f"Hadoop Streaming 作业失败（退出码 {return_code}）：\n{combined[-5000:]}")
        command(["hdfs", "dfs", "-getmerge", hdfs_output, str(output)])
        (self.task_dir / f"{stage}.log").write_text(combined[-20000:], encoding="utf-8")
        return output

    def upload_clean(self, clean_paths: dict[str, Path]) -> dict[str, str]:
        if self.settings.hadoop_mode == "local":
            return {table: str(path) for table, path in clean_paths.items()}
        root = f"{self.hdfs_root}/clean"
        command(["hdfs", "dfs", "-mkdir", "-p", root])
        result = {}
        for table, path in clean_paths.items():
            target = f"{root}/{path.name}"
            command(["hdfs", "dfs", "-put", "-f", str(path), target])
            result[table] = target
        return result


def parse_single_json(path: Path, tag: str) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            prefix, separator, value = line.rstrip("\r\n").partition("\t")
            if separator and prefix == tag:
                return json.loads(value)
    raise RuntimeError(f"{path.name} 中未生成 {tag} 结果")


def split_clean_output(source: Path, task_dir: Path) -> tuple[dict[str, Path], dict]:
    paths = {
        "users": task_dir / "users.tsv",
        "movies": task_dir / "movies.tsv",
        "ratings": task_dir / "ratings.tsv",
    }
    quarantine_path = task_dir / "quarantine.jsonl"
    duplicate_path = task_dir / "duplicates.jsonl"
    files = {
        "U": paths["users"].open("w", encoding="utf-8", newline=""),
        "M": paths["movies"].open("w", encoding="utf-8", newline=""),
        "R": paths["ratings"].open("w", encoding="utf-8", newline=""),
        "Q": quarantine_path.open("w", encoding="utf-8", newline=""),
        "D": duplicate_path.open("w", encoding="utf-8", newline=""),
    }
    for tag in ("U", "M", "R"):
        files[tag].write(TSV_HEADERS[tag])
    metadata = None
    try:
        with source.open("r", encoding="utf-8") as handle:
            for raw in handle:
                tag, separator, payload = raw.rstrip("\r\n").partition("\t")
                if not separator:
                    continue
                if tag in files:
                    files[tag].write(payload + "\n")
                elif tag == "META":
                    metadata = json.loads(payload)
    finally:
        for handle in files.values():
            handle.close()
    if metadata is None:
        raise RuntimeError("清洗作业未生成 META 统计")
    return paths, metadata


def make_markdown(result: dict) -> str:
    lines = [
        "# MovieLens 1M 数据治理评估报告", "",
        f"- 任务标识：`{result['task_id']}`",
        f"- 原始数据版本：`{result['data_version']}`",
        f"- 清洗数据版本：`{result['clean_version']}`",
        f"- 清洗规则：`{result['rule_version']}`",
        f"- 评分方案：`{result['scoring_version']}`", "",
        "## 五维质量评分", "",
        "| 维度 | 清洗前 | 清洗后 | 变化 |", "| --- | ---: | ---: | ---: |",
    ]
    for dimension in ("Accurate", "Complete", "Unique", "Up-to-date", "Consistent"):
        before = result["scores"]["before"][dimension]
        after = result["scores"]["after"][dimension]
        lines.append(f"| {dimension} | {before:.2f} | {after:.2f} | {after-before:+.2f} |")
    lines.extend(["", "## 数据处置", "", "| 数据表 | 输入 | 清洗后 | 修复 | 去重 | 隔离 |", "| --- | ---: | ---: | ---: | ---: | ---: |"])
    for table, values in result["disposition"].items():
        lines.append(f"| {table} | {values['input']} | {values['cleaned']} | {values['repaired']} | {values['duplicate']} | {values['quarantine']} |")
    lines.extend([
        "", "## 时间边界", "",
        f"- T1：`{result['time_split']['t1']}`（{result['time_split']['t1_utc']}）",
        f"- T2：`{result['time_split']['t2']}`（{result['time_split']['t2_utc']}）",
        f"- 训练/验证/测试记录数：{result['time_split']['counts']}", "",
        "## Hadoop 执行证据", "",
    ])
    for app in result["execution"]["applications"]:
        lines.append(f"- `{app}`")
    lines.extend(["", "## 评价限制", ""])
    lines.extend(f"- {item}" for item in result["limitations"])
    lines.extend([
        "", "> 完成任务不代表现实真实性已得到验证。被隔离或删除的记录不表述为已修复。", "",
    ])
    return "\n".join(lines)


class GovernancePipeline:
    def __init__(self, settings: Settings, store: TaskStore):
        self.settings = settings
        self.store = store

    def _status(self, task_id: str, status: TaskStatus, **values) -> None:
        self.store.update(task_id, status, **values)

    def run(self, task_id: str) -> None:
        task_dir = self.settings.artifact_dir / task_id
        task_dir.mkdir(parents=True, exist_ok=True)
        try:
            self._status(task_id, TaskStatus.VALIDATING)
            source_paths = {table: self.settings.data_dir / filename for table, filename in TABLE_FILES.items()}
            missing = [str(path) for path in source_paths.values() if not path.is_file()]
            if missing:
                raise FileNotFoundError(f"缺少数据文件：{', '.join(missing)}")
            source_hashes = {path.name: hash_file(path) for path in source_paths.values()}
            data_version = f"raw-{hash_manifest(source_hashes)[:16]}"
            self._status(task_id, TaskStatus.VALIDATING, data_version=data_version)
            runner = WorkerRunner(self.settings, task_id, task_dir, lambda app: self.store.add_application(task_id, app))
            runner.prepare(self.settings.data_dir, data_version)

            self._status(task_id, TaskStatus.PRE_EVALUATING)
            pre_output = runner.run("pre-evaluate", "evaluate", "dat", source_paths)
            before = parse_single_json(pre_output, "PROFILE")

            self._status(task_id, TaskStatus.CLEANING)
            clean_output = runner.run("clean", "clean", "dat", source_paths)
            clean_paths, clean_meta = split_clean_output(clean_output, task_dir)
            hdfs_clean = runner.upload_clean(clean_paths)

            self._status(task_id, TaskStatus.POST_EVALUATING)
            post_output = runner.run("post-evaluate", "evaluate", "tsv", clean_paths, hdfs_clean)
            after = parse_single_json(post_output, "PROFILE")

            self._status(task_id, TaskStatus.REPORTING)
            clean_hashes = {path.name: hash_file(path) for path in clean_paths.values()}
            clean_version_payload = {
                "source": data_version,
                "rule": RULE_VERSION,
                "scoring": SCORING_VERSION,
                "files": clean_hashes,
            }
            clean_version = f"clean-{hash_manifest(clean_version_payload)[:16]}"
            apps = self.store.get(task_id)["hadoop_applications"]
            result = {
                "task_id": task_id,
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "data_version": data_version,
                "clean_version": clean_version,
                "rule_version": RULE_VERSION,
                "scoring_version": SCORING_VERSION,
                "scores": {"before": before["scores"], "after": after["scores"]},
                "indicators": {"before": before["indicators"], "after": after["indicators"]},
                "disposition": clean_meta["counts"],
                "fixes": clean_meta["fixes"],
                "quarantine_reasons": clean_meta["reasons"],
                "representative_issues": before["samples"],
                "time_split": {
                    "t1": clean_meta["t1"], "t2": clean_meta["t2"],
                    "t1_utc": clean_meta["t1_utc"], "t2_utc": clean_meta["t2_utc"],
                    "counts": clean_meta["split_counts"],
                },
                "versions": {"source_sha256": source_hashes, "clean_sha256": clean_hashes},
                "limitations": before["limitations"],
                "execution": {
                    "engine": "Hadoop Streaming on YARN" if self.settings.hadoop_mode == "streaming" else "local test runner",
                    "verified_hadoop": self.settings.hadoop_mode == "streaming" and any(app.startswith("application_") for app in apps),
                    "applications": apps,
                    "hdfs_root": runner.hdfs_root if self.settings.hadoop_mode == "streaming" else None,
                },
            }
            result_path = task_dir / "report.json"
            result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
            (task_dir / "report.md").write_text(make_markdown(result), encoding="utf-8")
            manifest = {
                "schema_version": "manifest-v1",
                "data_version": data_version,
                "clean_version": clean_version,
                "rule_version": RULE_VERSION,
                "scoring_version": SCORING_VERSION,
                "t1": clean_meta["t1"], "t2": clean_meta["t2"],
                "source_sha256": source_hashes,
                "clean_sha256": clean_hashes,
            }
            (task_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
            archive = task_dir / f"movielens-{clean_version}.zip"
            with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as bundle:
                for name in ("users.tsv", "movies.tsv", "ratings.tsv", "quarantine.jsonl", "duplicates.jsonl", "report.json", "report.md", "manifest.json"):
                    bundle.write(task_dir / name, name)
            self._status(task_id, TaskStatus.SUCCEEDED, result_path=str(result_path), clean_version=clean_version)
        except Exception as exc:
            self._status(task_id, TaskStatus.FAILED, error=str(exc)[-5000:])
