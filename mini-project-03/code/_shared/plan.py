"""수업용 공통 값, 로컬 입출력과 실행 기록. 설치 전에도 읽을 수 있다."""

import hashlib
import json
import os
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

ENGINE = Path(__file__).resolve().parent
ROOT = ENGINE.parents[1]
DATA = ROOT / "data"
IS_EXAMPLE = os.environ.get("MP03_MODE", "practice") == "completion"
OUT = ROOT / "results" / ("completion" if IS_EXAMPLE else "practice")
WORK = ROOT / ".work" / ("completion" if IS_EXAMPLE else "practice")
CK = WORK / "checkpoints"
BOOK = (
    ROOT
    / "code"
    / ("SLM_Qwen_MiniProject_Completion.ipynb" if IS_EXAMPLE else "SLM_Qwen_MiniProject.ipynb")
)
ARCHIVE = ROOT / "results" / ("completion.zip" if IS_EXAMPLE else "submission.zip")
RESUME = ROOT / "results" / ("resume_completion.zip" if IS_EXAMPLE else "resume.zip")
STUDENT = "Qwen/Qwen2.5-0.5B-Instruct"
TEACHER = "Qwen/Qwen2.5-7B-Instruct"
REVS = {
    "student": "7ae557604adf67be50417f59c2c2f167def9a775",
    "teacher": "a09a35458c702b33eeacc393d103063234e8bc28",
}
LABELS = ("security", "card", "transaction", "account")
GIB = 1024**3
GOALS = dict(miss=6.0, false_alarm=1.2, general=97.0, max_gib=13)
MAX_NEW = 24
MAX_INPUT = 512
CHECKSUMS = {
    "candidates": "68864beb56c52d53950d6d53c4be7effae8db74e0b43d009a03b480225afd2ee",
    "val": "c8cfebe24709b48d6a96438e3eab48267acd2636989fd46dc9e3c4e653a70927",
    "teacher_val": "a2debf36fd4bbb093cc77b7a1c9c68a020d4854b358ef8b86726d966c01b55ad",
    "test": "9755ff6f5a293ac642333eb76a7fe82157d46e9b835484179cf87456521e47f5",
}


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def require(test, message):
    if not test:
        raise ValueError(message)


def digest(obj):
    if isinstance(obj, str):
        obj = obj.encode()
    if not isinstance(obj, bytes):
        obj = json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    return hashlib.sha256(obj).hexdigest()


def sha(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for blk in iter(lambda: f.read(4194304), b""):
            h.update(blk)
    return h.hexdigest()


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def rows(p):
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def write(p, s):
    p.parent.mkdir(exist_ok=True, parents=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    tmp.write_text(s, encoding="utf-8")
    tmp.replace(p)


def save(p, obj):
    write(p, json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n")


def save_rows(p, items):
    write(p, "".join(json.dumps(x, ensure_ascii=False, allow_nan=False) + "\n" for x in items))


def valid_key(s):
    return " ".join(
        re.findall(r"\w+|[^\w\s.,!?'’\"“”:–—()\-;]", unicodedata.normalize("NFKC", s).casefold())
    )


def load(name):
    require(name in ("candidates", "val", "teacher_val"), "개발 단계에서 읽을 수 없는 자료입니다.")
    p = DATA / (name + ".jsonl")
    require(sha(p) == CHECKSUMS[name], f"{name} 파일 불일치. 원본 ZIP을 확인하세요.")
    return rows(p)


def score_file(name):
    return OUT / "metrics" / (name + ".json")


def pred_file(name):
    return OUT / "predictions" / (name + ".jsonl")


def train_file(name):
    return OUT / "training" / (name + ".json")


DOCS = ROOT / "docs"


def stamp():
    return digest(
        [
            sha(ENGINE / name)
            for name in (
                "plan.py",
                "mini3_tools.py",
                "mini3_checks.py",
                "practice.py",
                "report.py",
                "assets.py",
                "requirements.txt",
            )
        ]
    )
