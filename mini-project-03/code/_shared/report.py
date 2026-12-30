"""실험 결과 표시 · 제출 · VM 백업."""

import csv, io, shutil
from zipfile import ZipFile, ZIP_STORED, ZIP_DEFLATED
from plan import ARCHIVE, RESUME, BOOK, CK, DOCS, ROOT, OUT, WORK, read, require, save, write, stamp


def describe(m):
    return (
        f"{m['name']} | 전체 {m['accuracy_pct']:.2f}% | 보안 누락 {m['missed']}/{m['security_n']} "
        f"({m['miss_pct']:.2f}%) | 일반→보안 {m['false_security']}/{m['general_n']} "
        f"({m['false_pct']:.2f}%) | 일반 정확도 {m['general_pct']:.2f}% | 형식 오류 {m['invalid']}"
    )


def table(name, items):
    if not items:
        return
    buf = io.StringIO(newline="")
    fields = list(dict.fromkeys(k for x in items for k in x))
    cw = csv.DictWriter(buf, fieldnames=fields)
    cw.writeheader()
    cw.writerows(items)
    write(OUT / name, "\ufeff" + buf.getvalue())


def summarize():
    scores = []
    for path in sorted((OUT / "metrics").glob("*.json")):
        m = read(path)
        scores.append({k: v for k, v in m.items() if k != "confusion"})
    training = []
    for path in sorted((OUT / "training").glob("*.json")):
        m = read(path)
        training.append({k: v for k, v in m.items() if k != "updates"})
    changes = []
    for path in sorted((OUT / "changes").glob("*.json")):
        m = read(path)
        changes.append(dict(before=m["before"], after=m["after"], **m["counts"]))
    table("metrics.csv", scores)
    table("training.csv", training)
    table("changes.csv", changes)


def files():
    yield BOOK
    for p in sorted(DOCS.glob("*.md")):
        yield p
    for p in sorted(OUT.rglob("*")):
        if p.is_file() and not p.is_symlink() and p.suffix in (".json", ".csv", ".jsonl"):
            yield p


def _zip(path, paths):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pending")
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED, compresslevel=3, allowZip64=True) as z:
        for p in paths:
            if p.is_file() and not p.is_symlink():
                z.write(
                    p,
                    p.relative_to(ROOT).as_posix(),
                    compress_type=ZIP_STORED if p.suffix == ".pt" else ZIP_DEFLATED,
                )
        z.writestr("version.txt", stamp())
    tmp.replace(path)
    print(
        "내려받을 파일", path.relative_to(ROOT), "·", round(path.stat().st_size / 1024**2, 2), "MiB"
    )


def backup(include_full=False):
    """VM 초기화 전에 노트북과 세 문서를 먼저 저장한다."""
    summarize()
    items = list(files())
    for d in ("teacher", "parts"):
        items.extend(p for p in (WORK / d).glob("*") if p.suffix in (".json", ".jsonl"))
    for run in ("R1", "R2"):
        cfg = OUT / "configs" / (run + ".json")
        if not cfg.exists():
            continue
        if read(cfg)["config"]["method"] == "full" and not include_full:
            print(
                run,
                "Full FT 경량 백업 · 미완료 학습은 처음부터, 완료된 후보의 가중치는 필요할 때 재현합니다.",
            )
            continue
        items.extend(p for p in (CK / run).glob("*") if p.suffix in (".pt", ".json"))
    _zip(RESUME, items)
    print("VM 종료 전에 컴퓨터로 내려받아 보관하세요.")


def restore():
    """본인의 새 실습 폴더로만 복원한다. 기존 노트와 코드가 있으면 먼저 별도 보관한다."""
    path = RESUME if RESUME.is_file() else ROOT / RESUME.name
    require(path.is_file(), f"이전에 내려받은 {RESUME.name}을 새 실습 폴더에 넣으세요.")
    require(
        not (OUT / "configs").exists()
        and not CK.exists()
        and not (WORK / "before_restore").exists(),
        "새로 압축 해제한 폴더에서만 복원하세요. 같은 VM은 노트북 위에서부터 다시 실행합니다.",
    )
    with ZipFile(path) as z:
        require(z.read("version.txt").decode() == stamp(), "같은 버전의 실습 패키지를 사용하세요.")
        require(
            BOOK.relative_to(ROOT).as_posix() in z.namelist()
            and len(set(z.namelist())) == len(z.namelist()),
            "백업 파일 목록을 확인하세요.",
        )
        targets = []
        for i in z.infolist():
            if i.filename == "version.txt":
                continue
            target = (ROOT / i.filename).resolve()
            allowed = (
                target == BOOK
                or (target.parent == DOCS and target.suffix == ".md")
                or (target.is_relative_to(OUT) and target.suffix in (".json", ".csv", ".jsonl"))
                or (
                    target.parent in (WORK / "teacher", WORK / "parts")
                    and target.suffix in (".json", ".jsonl")
                )
                or (target.parent in (CK / "R1", CK / "R2") and target.suffix in (".json", ".pt"))
            )
            require(allowed and target.is_relative_to(ROOT), "백업 파일 경로 오류")
            targets.append((i, target))
        require(z.testzip() is None, "백업 손상. 다시 업로드하세요.")
        for info, target in targets:
            if target.exists():
                old = WORK / "before_restore" / target.relative_to(ROOT)
                old.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(target, old)
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as a, target.open("wb") as b:
                shutil.copyfileobj(a, b)
    print("백업 복원 완료 · 복원된 노트북을 열고 위에서부터 실행하세요.")


def retry(run):
    """에폭 도중 OOM 또는 설정 착오가 생겼을 때 현재 실행을 보존하고 해당 실험만 다시 준비한다."""
    from datetime import datetime

    require(
        run in ("R1", "R2") and not (OUT / "candidate.json").exists(),
        "후보 확정 뒤에는 실험을 변경할 수 없습니다.",
    )
    require(run != "R1" or not (OUT / "configs/R2.json").exists(), "이미 2차 실험을 진행했습니다.")
    dest = WORK / "history" / (run + "_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    items = (
        [CK / run]
        + [OUT / k / (run + ".json") for k in ("configs", "encoded", "runs")]
        + [OUT / "selected" / (run + ".jsonl")]
    )
    for folder in ("metrics", "training", "predictions"):
        items += list((OUT / folder).glob(run + "_e*"))
    items += list((OUT / "changes").glob("*" + run + "_e*"))
    items.extend([OUT / "hypothesis.json", OUT / "comparison.json"])
    for path in items:
        if path.exists():
            target = dest / path.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(path, target)
    print("이전 기록을 history에 보관했습니다. 해당 차수의 설정부터 다시 실행하세요.")


def checklist():
    incomplete = []
    for name in ("01_slm_data_analysis.md", "01_slm_model_analysis.md", "ADR.md"):
        p = DOCS / name
        missing = (
            [
                s.strip()
                for s in p.read_text(encoding="utf8").splitlines()
                if "___" in s and not s.startswith(">")
            ]
            if p.exists()
            else ["파일 없음"]
        )
        if missing:
            incomplete.append(name)
        print(name, "· 미작성 표시", len(missing))
    for name in (
        "runs/R1.json",
        "runs/R2.json",
        "hypothesis.json",
        "candidate.json",
        "metrics/final.json",
    ):
        if not (OUT / name).exists():
            incomplete.append(name)
    if incomplete:
        print("확인할 항목", ", ".join(incomplete))
    else:
        print("기본 항목 확인 완료 · 근거가 실제 실험 기록과 일치하는지 직접 확인하세요.")
    return incomplete


def submit():
    summarize()
    missing = checklist()
    require(
        all(
            (DOCS / n).is_file()
            for n in ("01_slm_data_analysis.md", "01_slm_model_analysis.md", "ADR.md")
        ),
        "분석 문서 두 개와 ADR이 필요합니다.",
    )
    require(
        (OUT / "metrics/final.json").exists(),
        "CP-06에서 독립 테스트를 실행한 뒤 제출하세요.",
    )
    save(OUT / "checklist.json", dict(review=missing))
    _zip(ARCHIVE, list(files()))
    if missing:
        print("미작성 표시가 남아 있습니다. 문서 저장 후 다시 묶으세요.")
