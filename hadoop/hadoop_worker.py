#!/usr/bin/env python3
"""Hadoop Streaming worker for MovieLens evaluation and cleaning.

The worker deliberately uses only Python's standard library so YARN containers
can execute it without installing application dependencies. A seed file creates
one mapper; all dataset files are localized through Hadoop Streaming ``-files``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable


RULE_VERSION = "clean-rules-v1.0.0"
SCORING_VERSION = "scoring-v1.0.0"
TIME_START = 946684800  # 2000-01-01T00:00:00Z
TIME_END = 1046476799  # 2003-02-28T23:59:59Z
AGES = {1, 18, 25, 35, 45, 50, 56}
GENDERS = {"M", "F"}
OCCUPATIONS = set(range(21))
GENRES = {
    "Action", "Adventure", "Animation", "Children's", "Comedy", "Crime",
    "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror", "Musical",
    "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western",
}
EXPECTED = {"users": 5, "movies": 3, "ratings": 4}
HEADERS = {
    "users": ["UserID", "Gender", "Age", "Occupation", "Zip-code"],
    "movies": ["MovieID", "Title", "Genres"],
    "ratings": ["UserID", "MovieID", "Rating", "Timestamp"],
}
ZIP_RE = re.compile(r"^\d{5}(?:-\d{4})?$")
YEAR_RE = re.compile(r"\((?:18|19|20)\d{2}\)$")


def emit(tag: str, payload: object) -> None:
    if isinstance(payload, str):
        value = payload
    else:
        value = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    sys.stdout.write(f"{tag}\t{value}\n")


def iter_lines(path: Path, fmt: str) -> Iterable[tuple[int, str]]:
    encoding = "utf-8" if fmt == "tsv" else "latin-1"
    with path.open("r", encoding=encoding, errors="strict", newline="") as handle:
        for number, raw in enumerate(handle, 1):
            line = raw.rstrip("\r\n")
            if fmt == "tsv" and number == 1:
                continue
            yield number, line


def split_fields(line: str, table: str, fmt: str) -> tuple[list[str], bool, bool]:
    expected = EXPECTED[table]
    if fmt == "tsv":
        fields = line.split("\t")
        return fields, len(fields) == expected, False
    strict = line.split("::")
    if len(strict) == expected:
        return strict, True, False
    # Only repair delimiters that are unambiguous for their schema. Movie titles
    # legitimately contain commas and colons, so movies never use this fallback.
    if table == "users":
        candidate = line.split(":" if "::" not in line else "\0")
        if len(candidate) == expected:
            return candidate, False, True
        candidate = line.split(",")
        if len(candidate) == expected:
            return candidate, False, True
    if table == "ratings":
        candidate = line.split(",")
        if len(candidate) == expected:
            return candidate, False, True
    return strict, False, False


def safe_int(value: str) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def padded(fields: list[str], size: int) -> list[str]:
    return (fields[:size] + [""] * size)[:size]


def normalize_timestamp(value: str) -> tuple[int | None, bool]:
    parsed = safe_int(value)
    if parsed is None:
        return None, False
    if TIME_START <= parsed <= TIME_END:
        return parsed, False
    if abs(parsed) >= 10_000_000_000 and parsed % 1000 == 0:
        seconds = parsed // 1000
        if TIME_START <= seconds <= TIME_END:
            return seconds, True
    return None, False


def validate(table: str, fields: list[str], schema_ok: bool, alt: bool) -> dict:
    expected = EXPECTED[table]
    values = padded(fields, expected)
    stripped = [value.strip() for value in values]
    fixes: list[str] = []
    errors: list[str] = []
    if not schema_ok and not alt:
        errors.append("FIELD_COUNT")
    if alt:
        fixes.append("DELIMITER_NORMALIZED")
    if values != stripped:
        fixes.append("WHITESPACE_TRIMMED")
    if any(value == "" for value in stripped):
        errors.append("MISSING_REQUIRED")

    normalized: tuple | None = None
    type_ok = False
    domain: dict[str, bool] = {}
    if table == "users":
        uid, gender, age_text, occupation_text, zipcode = stripped
        user_id, age, occupation = safe_int(uid), safe_int(age_text), safe_int(occupation_text)
        type_ok = user_id is not None and age is not None and occupation is not None
        domain = {
            "gender_domain": gender in GENDERS,
            "age_domain": age in AGES,
            "occupation_domain": occupation in OCCUPATIONS,
            "zip_format": bool(ZIP_RE.fullmatch(zipcode)),
        }
        if not type_ok:
            errors.append("TYPE_INVALID")
        for key, valid in domain.items():
            if not valid:
                errors.append(key.upper())
        if not errors:
            normalized = (user_id, gender, age, occupation, zipcode)
    elif table == "movies":
        mid, title, genre_text = stripped
        movie_id = safe_int(mid)
        type_ok = movie_id is not None
        raw_genres = [genre.strip() for genre in genre_text.split("|") if genre.strip()]
        unique_genres = list(dict.fromkeys(raw_genres))
        if unique_genres != raw_genres:
            fixes.append("DUPLICATE_GENRE_REMOVED")
        domain = {
            "genre_domain": bool(unique_genres) and all(genre in GENRES for genre in unique_genres),
            "title_year": bool(YEAR_RE.search(title)),
        }
        if not type_ok:
            errors.append("TYPE_INVALID")
        if not domain["genre_domain"]:
            errors.append("GENRE_DOMAIN")
        if not domain["title_year"]:
            errors.append("TITLE_YEAR")
        if not errors:
            normalized = (movie_id, title, "|".join(unique_genres))
    else:
        uid, mid, rating_text, timestamp_text = stripped
        user_id, movie_id, rating = safe_int(uid), safe_int(mid), safe_int(rating_text)
        timestamp, milliseconds = normalize_timestamp(timestamp_text)
        type_ok = user_id is not None and movie_id is not None and rating is not None and safe_int(timestamp_text) is not None
        domain = {
            "rating_domain": rating in {1, 2, 3, 4, 5},
            "timestamp_domain": timestamp is not None,
        }
        if not type_ok:
            errors.append("TYPE_INVALID")
        if not domain["rating_domain"]:
            errors.append("RATING_DOMAIN")
        if not domain["timestamp_domain"]:
            errors.append("TIMESTAMP_DOMAIN")
        if milliseconds:
            fixes.append("TIMESTAMP_MS_TO_SECONDS")
        if not errors:
            normalized = (user_id, movie_id, rating, timestamp)
    return {
        "values": stripped,
        "normalized": normalized,
        "fixes": fixes,
        "errors": list(dict.fromkeys(errors)),
        "schema_ok": schema_ok,
        "type_ok": type_ok,
        "domain": domain,
    }


def parse(path: Path, table: str, fmt: str) -> Iterable[dict]:
    for line_no, line in iter_lines(path, fmt):
        fields, schema_ok, alt = split_fields(line, table, fmt)
        item = validate(table, fields, schema_ok, alt)
        item.update(line_no=line_no, original=line)
        yield item


def add_sample(samples: dict[str, list[dict]], reason: str, table: str, item: dict) -> None:
    if len(samples[reason]) < 5:
        samples[reason].append({
            "table": table,
            "line": item["line_no"],
            "reason": reason,
            "original": item["original"][:500],
        })


def metric(rate: float, passed: int | float, total: int | float) -> dict:
    return {"rate": round(max(0.0, min(1.0, rate)), 8), "passed": passed, "total": total}


def profile(paths: dict[str, Path], fmt: str) -> dict:
    counts = Counter()
    issues = Counter()
    samples: dict[str, list[dict]] = defaultdict(list)
    completeness: dict[str, list[int]] = {}
    accuracy: dict[str, list[int]] = {
        name: [0, 0] for name in (
            "rating_domain", "timestamp_domain", "gender_domain", "age_domain",
            "occupation_domain", "genre_domain", "title_year",
        )
    }
    schema_pass = type_pass = all_rows = 0
    user_payloads: dict[int, set[tuple]] = defaultdict(set)
    movie_payloads: dict[int, set[tuple]] = defaultdict(set)
    user_rows = Counter()
    movie_rows = Counter()
    exact_ratings = Counter()
    event_ratings: dict[tuple[int, int, int], set[int]] = defaultdict(set)
    event_rows = Counter()
    valid_timestamps: list[int] = []

    for table in ("users", "movies", "ratings"):
        for item in parse(paths[table], table, fmt):
            counts[table] += 1
            all_rows += 1
            schema_pass += int(item["schema_ok"])
            type_pass += int(item["type_ok"])
            for index, field in enumerate(HEADERS[table]):
                key = f"{table}.{field}"
                bucket = completeness.setdefault(key, [0, 0])
                bucket[1] += 1
                bucket[0] += int(index < len(item["values"]) and item["values"][index] != "")
            for reason in item["errors"]:
                issues[f"{table}.{reason}"] += 1
                add_sample(samples, f"{table}.{reason}", table, item)
            if not item["schema_ok"]:
                issues[f"{table}.SCHEMA"] += 1
                add_sample(samples, f"{table}.SCHEMA", table, item)

            if table == "users":
                for name in ("gender_domain", "age_domain", "occupation_domain"):
                    accuracy[name][1] += 1
                    accuracy[name][0] += int(item["domain"].get(name, False))
                if item["normalized"] is not None:
                    uid, *payload = item["normalized"]
                    user_payloads[uid].add(tuple(payload))
                    user_rows[uid] += 1
            elif table == "movies":
                for name in ("genre_domain", "title_year"):
                    accuracy[name][1] += 1
                    accuracy[name][0] += int(item["domain"].get(name, False))
                if item["normalized"] is not None:
                    mid, *payload = item["normalized"]
                    movie_payloads[mid].add(tuple(payload))
                    movie_rows[mid] += 1
            else:
                for name in ("rating_domain", "timestamp_domain"):
                    accuracy[name][1] += 1
                    accuracy[name][0] += int(item["domain"].get(name, False))
                normalized = item["normalized"]
                if normalized is not None:
                    uid, mid, rating, timestamp = normalized
                    exact_ratings[normalized] += 1
                    event = (uid, mid, timestamp)
                    event_ratings[event].add(rating)
                    event_rows[event] += 1
                    valid_timestamps.append(timestamp)

    accepted_users = {key for key, values in user_payloads.items() if len(values) == 1}
    accepted_movies = {key for key, values in movie_payloads.items() if len(values) == 1}
    conflicting_users = {key for key, values in user_payloads.items() if len(values) > 1}
    conflicting_movies = {key for key, values in movie_payloads.items() if len(values) > 1}
    conflicting_events = {key for key, values in event_ratings.items() if len(values) > 1}

    user_ref_pass = movie_ref_pass = ref_total = 0
    for item in parse(paths["ratings"], "ratings", fmt):
        normalized = item["normalized"]
        if normalized is None:
            continue
        ref_total += 1
        user_ref_pass += int(normalized[0] in accepted_users)
        movie_ref_pass += int(normalized[1] in accepted_movies)

    indicator: dict[str, dict] = {}
    for name, (passed, total) in accuracy.items():
        indicator[f"accurate.{name}"] = metric(passed / total if total else 0, passed, total)
    for name, (passed, total) in completeness.items():
        indicator[f"complete.{name}"] = metric(passed / total if total else 0, passed, total)

    user_duplicate = sum(value - 1 for value in user_rows.values() if value > 1)
    movie_duplicate = sum(value - 1 for value in movie_rows.values() if value > 1)
    rating_duplicate = sum(value - 1 for value in exact_ratings.values() if value > 1)
    indicator["unique.users"] = metric(1 - user_duplicate / counts["users"] if counts["users"] else 0, counts["users"] - user_duplicate, counts["users"])
    indicator["unique.movies"] = metric(1 - movie_duplicate / counts["movies"] if counts["movies"] else 0, counts["movies"] - movie_duplicate, counts["movies"])
    indicator["unique.ratings"] = metric(1 - rating_duplicate / counts["ratings"] if counts["ratings"] else 0, counts["ratings"] - rating_duplicate, counts["ratings"])

    valid_time_count = len(valid_timestamps)
    time_total = counts["ratings"]
    time_rate = valid_time_count / time_total if time_total else 0
    coverage = 0.0
    if valid_timestamps:
        coverage = (max(valid_timestamps) - TIME_START) / (TIME_END - TIME_START)
        coverage = max(0.0, min(1.0, coverage))
    indicator["up_to_date.valid_timestamp"] = metric(time_rate, valid_time_count, time_total)
    indicator["up_to_date.historical_coverage"] = metric(coverage, max(valid_timestamps) if valid_timestamps else 0, TIME_END)

    user_conflict_rows = sum(user_rows[key] for key in conflicting_users)
    movie_conflict_rows = sum(movie_rows[key] for key in conflicting_movies)
    rating_conflict_rows = sum(event_rows[key] for key in conflicting_events)
    valid_user_rows = sum(user_rows.values())
    valid_movie_rows = sum(movie_rows.values())
    valid_rating_rows = sum(exact_ratings.values())
    consistent_values = {
        "schema": (schema_pass, all_rows),
        "types": (type_pass, all_rows),
        "user_key": (valid_user_rows - user_conflict_rows, valid_user_rows),
        "movie_key": (valid_movie_rows - movie_conflict_rows, valid_movie_rows),
        "rating_event": (valid_rating_rows - rating_conflict_rows, valid_rating_rows),
        "user_reference": (user_ref_pass, ref_total),
        "movie_reference": (movie_ref_pass, ref_total),
    }
    for name, (passed, total) in consistent_values.items():
        indicator[f"consistent.{name}"] = metric(passed / total if total else 0, passed, total)

    groups = {
        "Accurate": [v for k, v in indicator.items() if k.startswith("accurate.")],
        "Complete": [v for k, v in indicator.items() if k.startswith("complete.")],
        "Unique": [v for k, v in indicator.items() if k.startswith("unique.")],
        "Consistent": [v for k, v in indicator.items() if k.startswith("consistent.")],
    }
    scores = {name: round(100 * sum(v["rate"] for v in values) / len(values), 2) for name, values in groups.items()}
    scores["Up-to-date"] = round(100 * (0.8 * time_rate + 0.2 * coverage), 2)
    return {
        "scoring_version": SCORING_VERSION,
        "scores": scores,
        "indicators": indicator,
        "counts": dict(counts),
        "issues": dict(issues),
        "samples": dict(samples),
        "limitations": [
            "准确性仅验证格式、合法域和内部合理性，不能证明用户自填属性或电影信息在现实世界中真实。",
            "时效性衡量数据对 MovieLens 2000—2003 历史研究场景的适用性，不代表当前偏好。",
        ],
    }


def quarantine(table: str, item: dict, reasons: list[str], disposition: str = "QUARANTINE") -> dict:
    return {
        "table": table,
        "line": item["line_no"],
        "disposition": disposition,
        "reasons": reasons,
        "rule_version": RULE_VERSION,
        "original": item["original"],
    }


def clean(paths: dict[str, Path]) -> dict:
    stats = {table: Counter(input=0, cleaned=0, repaired=0, duplicate=0, quarantine=0) for table in EXPECTED}
    fixes = Counter()
    reasons = Counter()
    payloads: dict[str, dict[int, set[tuple]]] = {
        "users": defaultdict(set), "movies": defaultdict(set),
    }
    # First pass resolves entity identity without guessing among legal conflicts.
    for table in ("users", "movies"):
        for item in parse(paths[table], table, "dat"):
            stats[table]["input"] += 1
            if item["normalized"] is not None:
                key, *payload = item["normalized"]
                payloads[table][key].add(tuple(payload))
    accepted = {table: {key for key, values in payloads[table].items() if len(values) == 1} for table in ("users", "movies")}
    seen_entity: dict[str, set[tuple]] = {"users": set(), "movies": set()}
    tags = {"users": "U", "movies": "M"}
    for table in ("users", "movies"):
        for item in parse(paths[table], table, "dat"):
            normalized = item["normalized"]
            if normalized is None:
                stats[table]["quarantine"] += 1
                for reason in item["errors"]:
                    reasons[f"{table}.{reason}"] += 1
                emit("Q", quarantine(table, item, item["errors"] or ["INVALID_RECORD"]))
                continue
            key = normalized[0]
            if key not in accepted[table]:
                stats[table]["quarantine"] += 1
                reasons[f"{table}.KEY_CONFLICT"] += 1
                emit("Q", quarantine(table, item, ["KEY_CONFLICT"]))
                continue
            if normalized in seen_entity[table]:
                stats[table]["duplicate"] += 1
                reasons[f"{table}.EXACT_DUPLICATE"] += 1
                emit("D", quarantine(table, item, ["EXACT_DUPLICATE"], "DEDUPLICATED"))
                continue
            seen_entity[table].add(normalized)
            stats[table]["cleaned"] += 1
            if item["fixes"]:
                stats[table]["repaired"] += 1
                fixes.update(f"{table}.{name}" for name in item["fixes"])
            emit(tags[table], "\t".join(str(value).replace("\t", " ") for value in normalized))

    # First ratings pass records exact duplicates and contradictory same-time events.
    exact_counts = Counter()
    event_ratings: dict[tuple[int, int, int], set[int]] = defaultdict(set)
    for item in parse(paths["ratings"], "ratings", "dat"):
        stats["ratings"]["input"] += 1
        normalized = item["normalized"]
        if normalized is None:
            continue
        uid, mid, rating, timestamp = normalized
        if uid not in accepted["users"] or mid not in accepted["movies"]:
            continue
        exact_counts[normalized] += 1
        event_ratings[(uid, mid, timestamp)].add(rating)
    conflicting_events = {event for event, values in event_ratings.items() if len(values) > 1}
    seen_ratings: set[tuple] = set()
    retained_timestamps: list[int] = []
    for item in parse(paths["ratings"], "ratings", "dat"):
        normalized = item["normalized"]
        if normalized is None:
            stats["ratings"]["quarantine"] += 1
            for reason in item["errors"]:
                reasons[f"ratings.{reason}"] += 1
            emit("Q", quarantine("ratings", item, item["errors"] or ["INVALID_RECORD"]))
            continue
        uid, mid, rating, timestamp = normalized
        ref_errors = []
        if uid not in accepted["users"]:
            ref_errors.append("ORPHAN_USER")
        if mid not in accepted["movies"]:
            ref_errors.append("ORPHAN_MOVIE")
        if ref_errors:
            stats["ratings"]["quarantine"] += 1
            for reason in ref_errors:
                reasons[f"ratings.{reason}"] += 1
            emit("Q", quarantine("ratings", item, ref_errors))
            continue
        # Count redundant copies independently from an event conflict. One copy
        # of each distinct rating remains available for conflict evidence; any
        # additional identical rows are classified as deduplicated surplus.
        if normalized in seen_ratings:
            stats["ratings"]["duplicate"] += 1
            reasons["ratings.EXACT_DUPLICATE"] += 1
            emit("D", quarantine("ratings", item, ["EXACT_DUPLICATE"], "DEDUPLICATED"))
            continue
        seen_ratings.add(normalized)
        if (uid, mid, timestamp) in conflicting_events:
            stats["ratings"]["quarantine"] += 1
            reasons["ratings.EVENT_CONFLICT"] += 1
            emit("Q", quarantine("ratings", item, ["EVENT_CONFLICT"]))
            continue
        retained_timestamps.append(timestamp)
        stats["ratings"]["cleaned"] += 1
        if item["fixes"]:
            stats["ratings"]["repaired"] += 1
            fixes.update(f"ratings.{name}" for name in item["fixes"])
        emit("R", "\t".join(str(value) for value in normalized))

    retained_timestamps.sort()
    if retained_timestamps:
        t1 = retained_timestamps[int((len(retained_timestamps) - 1) * 0.8)]
        t2 = retained_timestamps[int((len(retained_timestamps) - 1) * 0.9)]
    else:
        t1 = t2 = None
    split = {
        "train": sum(value <= t1 for value in retained_timestamps) if t1 else 0,
        "validation": sum(t1 < value <= t2 for value in retained_timestamps) if t1 and t2 else 0,
        "test": sum(value > t2 for value in retained_timestamps) if t2 else 0,
    }
    for table, values in stats.items():
        assert values["input"] == values["cleaned"] + values["duplicate"] + values["quarantine"], (table, values)
    result = {
        "rule_version": RULE_VERSION,
        "counts": {table: dict(values) for table, values in stats.items()},
        "fixes": dict(fixes),
        "reasons": dict(reasons),
        "t1": t1,
        "t2": t2,
        "t1_utc": datetime.fromtimestamp(t1, timezone.utc).isoformat() if t1 else None,
        "t2_utc": datetime.fromtimestamp(t2, timezone.utc).isoformat() if t2 else None,
        "split_counts": split,
    }
    emit("META", result)
    return result


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("evaluate", "clean"), required=True)
    parser.add_argument("--format", choices=("dat", "tsv"), default="dat")
    parser.add_argument("--users", default="users.dat")
    parser.add_argument("--movies", default="movies.dat")
    parser.add_argument("--ratings", default="ratings.dat")
    args = parser.parse_args()
    # Consume the seed input so Hadoop Streaming records normal mapper activity.
    seed = sys.stdin.read()
    if not seed.strip():
        return 0
    paths = {"users": Path(args.users), "movies": Path(args.movies), "ratings": Path(args.ratings)}
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"localized dataset files missing: {missing}")
    if args.mode == "clean":
        clean(paths)
    else:
        emit("PROFILE", profile(paths, args.format))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
