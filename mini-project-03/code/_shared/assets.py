"""모델이 없을 때만 네트워크를 사용한다. 학습·평가 프로세스는 로컬 스냅샷만 연다."""

import math
import re
import sys
import time
from email.utils import parsedate_to_datetime
from pathlib import Path

from huggingface_hub import snapshot_download
from plan import OUT, REVS, ROOT, STUDENT, TEACHER, WORK, read, require, save, write


def ready(path):
    if not path:
        return False
    p = Path(path)
    if not all(
        (p / f).is_file() for f in ("config.json", "tokenizer.json", "tokenizer_config.json")
    ):
        return False
    index = p / "model.safetensors.index.json"
    shards = set(read(index)["weight_map"].values()) if index.is_file() else {"model.safetensors"}
    return bool(shards) and all((p / f).is_file() and (p / f).stat().st_size > 0 for f in shards)


def retry_wait(error):
    """Hub 예외가 LocalEntryNotFoundError로 감싸져 있어도 내부 HTTP 응답과 메시지를 확인한다."""
    seen = set()
    pending = [error]
    limited = False
    waits = []
    while pending:
        exc = pending.pop()
        if exc is None or id(exc) in seen:
            continue
        seen.add(id(exc))
        pending.extend([exc.__cause__, exc.__context__])
        response = getattr(exc, "response", None)
        msg = str(exc)
        if getattr(response, "status_code", None) == 429 or re.search(
            r"\b429\b.{0,35}(?:requests|rate limit)|too many requests|rate limit(?:ed| exceeded)",
            msg,
            re.I,
        ):
            limited = True
        secs = re.findall(r"retry[\s-]+after[:\s]+(\d+(?:\.\d+)?)\s*(?:s\b|seconds?\b)", msg, re.I)
        waits.extend(float(s) for s in secs)
        headers = {str(k).lower(): str(v) for k, v in getattr(response, "headers", {}).items()}
        raw = headers.get("retry-after", "").strip()
        if raw:
            try:
                waits.append(float(raw))
            except ValueError:
                try:
                    waits.append(max(0, parsedate_to_datetime(raw).timestamp() - time.time()))
                except (ValueError, TypeError, OverflowError):
                    pass
        if getattr(response, "status_code", None) == 429:
            waits.extend(
                int(x) for x in re.findall(r"\bt\s*=\s*(\d+)", headers.get("ratelimit", ""))
            )
    if not limited:
        return None
    return max(1, math.ceil(max(waits, default=300))) + 3


def snapshot(teacher, online=False):
    repo = TEACHER if teacher else STUDENT
    key = "teacher" if teacher else "student"
    lock = OUT / "models" / (key + ".json")
    rev = REVS[key]
    if lock.exists():
        require(read(lock)["commit"] == rev, "모델 리비전 불일치")
    hint = ROOT / ".work" / (key + "_path.txt")
    if hint.exists():
        path = Path(hint.read_text().strip())
        if path.name == rev and ready(path):
            if online:
                save(lock, dict(model_id=repo, commit=rev))
            return str(path)
    hubs = [
        ROOT / ".work" / "hf" / "hub",
        Path.home() / ".cache/huggingface/hub",
        WORK / "hf" / "hub",
    ]
    for root in hubs:
        path = root / ("models--" + repo.replace("/", "--")) / "snapshots" / rev
        if ready(path):
            if online:
                write(hint, str(path.resolve()))
                save(lock, dict(model_id=repo, commit=rev))
                print(f"{repo} 기존 캐시 사용", flush=True)
            return str(path)
    opts = dict(
        repo_id=repo, revision=rev, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"]
    )
    try:
        folder = snapshot_download(local_files_only=True, **opts)
    except (FileNotFoundError, OSError, ValueError):
        folder = None
    if not ready(folder):
        require(
            online,
            f"{repo} 로컬 모델이 준비되지 않았습니다. 터미널에서 {'bash setup.sh --teacher' if teacher else 'bash setup.sh'} 실행 후 다시 시도하세요.",
        )
        print(f"{repo} 파일을 받습니다. 최초 다운로드는 시간이 걸립니다.", flush=True)
        for trial in range(4):
            try:
                folder = snapshot_download(**opts, max_workers=1)
                require(ready(folder), f"{repo} 파일 누락")
                break
            except Exception as exc:
                if trial == 3:
                    raise
                delay = retry_wait(exc)
                if delay is not None:
                    reason = "Hugging Face 요청 한도(429)"
                else:
                    if getattr(getattr(exc, "response", None), "status_code", None) in (
                        401,
                        403,
                        404,
                    ):
                        raise
                    delay = (10, 30, 60)[trial]
                    reason = f"모델 다운로드 오류({type(exc).__name__})"
                print(
                    f"{reason} · {delay}초 기다린 뒤 자동 재시도합니다 ({trial + 1}/3).", flush=True
                )
                time.sleep(delay)
    commit = Path(folder).name
    require(not rev or commit == rev, "저장된 실험과 다른 모델 리비전입니다.")
    if online:
        write(hint, str(Path(folder).resolve()))
        save(lock, dict(model_id=repo, commit=commit))
        print(f"{repo} 로컬 준비 완료 · {commit[:10]}", flush=True)
    return folder


if __name__ == "__main__":
    require(sys.argv[1:] in (["student"], ["teacher"]), "student 또는 teacher를 선택하세요.")
    snapshot(sys.argv[1] == "teacher", online=True)
