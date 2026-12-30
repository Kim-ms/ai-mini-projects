"""은행 고객 문의 분류 모델의 데이터 검수, 실험 실행, CP별 검증과 결과 기록."""

import fcntl
import math
import json
from zipfile import ZipFile
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path

import torch
import mini3_checks as check
import mini3_tools as t
from plan import (
    WORK,
    OUT,
    CK,
    DATA,
    GIB,
    LABELS,
    CHECKSUMS,
    stamp,
    now,
    digest,
    load,
    rows,
    pred_file,
    read,
    require,
    save,
    save_rows,
    score_file,
    sha,
)
from report import describe


@contextmanager
def checkpoint_messages():
    """공용 모듈의 SFT 반환값과 독립 테스트 관련 안내에 노트북의 CP 번호를 표시한다."""
    try:
        yield
    except ValueError as exc:
        message = str(exc)
        if message.endswith("의 반환값을 확인하세요."):
            raise ValueError(
                "CP 3-3 · encode_one은 head, full, labels를 키로 갖는 딕셔너리를 반환해야 합니다."
            ) from None
        if message.endswith("에서 독립 테스트를 실행한 뒤 제출하세요."):
            raise ValueError("CP 6-3에서 독립 테스트를 완료한 뒤 CP 6-4를 실행하세요.") from None
        raise


def ready(n, *values):
    """빈칸이 남아 있으면 GPU를 사용하기 전에 위치를 알려준다."""

    def empty(v):
        if v is Ellipsis or v is None or (isinstance(v, str) and not v.strip()):
            return True
        if callable(v):
            return "____" in getattr(v.__code__, "co_names", ())
        if isinstance(v, dict):
            return any(empty(x) for x in v.values())
        if isinstance(v, (list, tuple)):
            return any(empty(x) for x in v)
        return False

    require(not any(empty(v) for v in values), f"{n} · 빈칸을 채운 뒤 해당 코드 셀과 검증 셀을 순서대로 다시 실행하세요.")


def begin():
    t.environment()
    t.snapshot(False)
    v, p = load("val"), load("candidates")
    counts = check.data(p, v)
    save(OUT / "data_check.json", counts)
    for title, k in [("학습 후보", "pool"), ("검증", "val")]:
        print(f"{title} {sum(counts[k].values()):,}건")
        for label, count in sorted(counts[k].items()):
            print(f"  {label:15s} {count:5}건   {count * 100 / sum(counts[k].values()):5.2f}%")
    return p, v


def inspect_pool(pool, *, word="", label="", intent="", limit=10):
    keep = [
        x
        for x in pool
        if word.lower() in x["text"].lower()
        and (not label or x["label"] == label)
        and (not intent or x["intent"] == intent)
    ]
    print("검색 결과", len(keep), "건")
    for x in keep[:limit]:
        print(x["id"], x["label"], x["intent"], "·", x["text"])


def review(pool, decisions):
    """원본을 보존한다. id -> (수정 레이블 또는 keep/drop, 검수 근거)."""
    p = {r["id"]: dict(r) for r in pool}
    require(
        isinstance(decisions, dict) and decisions,
        "CP 3-1 · 검토한 ID와 근거를 남기세요. 모두 유지해도 됩니다.",
    )
    audit = []
    for uid, item in decisions.items():
        require(
            uid in p and isinstance(item, (list, tuple)) and len(item) == 2,
            f"CP 3-1 · 검수 ID와 형식을 확인하세요. {uid}",
        )
        change, why = item
        ready("CP 3-1", change, why)
        require(
            change in (*LABELS, "keep", "drop"),
            "CP 3-1 · 검수 결과는 keep, drop 또는 업무 레이블을 사용하세요.",
        )
        audit.append(dict(**p[uid], decision=change, reason=why))
        if change == "drop":
            del p[uid]
        elif change != "keep":
            p[uid]["label"] = change
    save(OUT / "audit.json", audit)
    print("검토", len(audit), "건", dict(Counter(x["decision"] for x in audit)))
    return list(p.values())


def training(sample, pool, val):
    require(isinstance(sample, list), "학습 데이터는 문항 딕셔너리의 리스트입니다.")
    check.training(sample, pool, val)
    print("학습", len(sample), "건", dict(Counter(x["label"] for x in sample)))
    return sample


def check_prompt(fn):
    ready("CP 2-1", fn)
    for q in ["Can I use my card?", "지난달 거래를 확인하고 싶습니다."]:
        msgs = fn(q)
        require(
            isinstance(msgs, list)
            and len(msgs) == 2
            and [x["role"] for x in msgs] == ["system", "user"],
            "CP 2-1 · system과 user 메시지를 순서대로 구성하세요.",
        )
        s = msgs[0]["content"]
        require(
            isinstance(s, str) and s.strip() and msgs[1]["content"] == q,
            "CP 2-1 · 지시문에는 업무 기준을, user에는 문의 원문만 넣으세요.",
        )
        require(
            all(label in s for label in LABELS) and "label" in s and "json" in s.lower(),
            "CP 2-1 · 지시문에 네 레이블과 JSON 필드 label을 포함하세요.",
        )
    print("CP 2-1 · 메시지 구조 확인 완료")


def check_metrics(decode, metrics):
    ready("CP 2-2", decode)
    ready("CP 2-3", metrics)
    check.grading(decode, metrics)
    require(
        decode('{"label":"security","origin":"bank"}') == "invalid",
        "CP 2-2 · 허용되지 않은 키를 확인하세요.",
    )
    fake = [
        dict(id=str(i), gold=g, pred=p)
        for i, (g, p) in enumerate(
            [
                ("card", "invalid"),
                ("account", "account"),
                ("transaction", "security"),
                ("transaction", "security"),
                ("card", "transaction"),
                ("security", "card"),
                ("security", "security"),
                ("security", "security"),
            ]
        )
    ]
    s = metrics(fake)
    assert_metrics(s)
    require(
        s["correct"] == 3
        and s["general_correct"] == 1
        and s["missed"] == 1
        and s["false_security"] == 2,
        "CP 2-3 · 정답, 보안 누락, 오경보를 다시 집계하세요.",
    )
    print("CP 2-3 · 보안 누락, 오경보, 일반 문의 정확도 검증 완료")


def assert_metrics(m):
    for key, a, n in [
        ("accuracy_pct", m["correct"], m["n"]),
        ("miss_pct", m["missed"], m["security_n"]),
        ("false_pct", m["false_security"], m["general_n"]),
        ("general_pct", m["general_correct"], m["general_n"]),
    ]:
        require(
            math.isclose(m[key], 100 * a / n, rel_tol=1e-9), f"CP 2-3 · {key}의 분모와 반올림을 확인하세요."
        )
    return m


def examples(name, val, *, gold="", pred="", limit=5, errors_only=True):
    source = {x["id"]: x for x in val}
    items = [
        r
        for r in rows(pred_file(name))
        if (not gold or r["gold"] == gold)
        and (not pred or r["pred"] == pred)
        and (not errors_only or r["gold"] != r["pred"])
    ]
    print(name, "해당 문항", len(items), "건")
    for r in items[:limit]:
        print(r["id"], r["gold"], "→", r["pred"], source[r["id"]]["text"])
        if r["pred"] == "invalid":
            print("  응답", repr(r["raw"])[:150])


def check_mask(api, sample):
    ready("CP 3-3", api.encode_one)
    tok = t.tokenizer(t.snapshot(False))
    examples = [
        dict(id=f"toy{i}", text="A short inquiry." + " Please help." * i, label=x)
        for i, x in enumerate(LABELS)
    ]
    with checkpoint_messages():
        encoded = t.encode(tok, examples + sample[:4], api.prompt, api.encode_one)
    t.peek(tok, encoded)
    print("CP 3-3 · 학습 경계·정답 복원·패딩 확인 완료")


def check_trace(fn):
    ready("CP 4-1", fn)
    cases = [
        ("security", "invalid", "security"),
        ("transaction", "security", "card"),
        ("card", "account", "security"),
        ("security", "security", "invalid"),
        ("account", "account", "account"),
        ("card", "card", "security"),
        ("transaction", "security", "transaction"),
    ]
    a = [dict(id=str(i), gold=g, pred=p) for i, (g, p, _) in enumerate(cases)]
    b = [dict(id=str(i), gold=g, pred=q) for i, (g, _, q) in enumerate(cases)][::-1]
    check.compare_sets(a, b, fn(a, b))
    print("CP 4-1 · ID 순서가 다른 문항과 무효 응답에 대한 점검 완료")


def show(items):
    for r in items:
        print(describe(r))
        if r.get("epoch"):
            print(
                f"  검증 Loss {r['val_loss']:.5f} · 학습 전체 최대 할당 {r['run_peak_bytes'] / GIB:.3f} GiB"
            )


def choose(items, name):
    require(name in [r["name"] for r in items], "검증 결과표에 표시된 후보 이름을 그대로 입력하세요.")
    return deepcopy(next(r for r in items if r["name"] == name))


def run(name, config, sample, val, api):
    """OOM 발생 시 현재 에폭을 완료로 표시하지 않는다."""
    check.config(config)
    if name == "R2":
        registered = read(OUT / "hypothesis.json")
        require(registered["train2"] == digest(sample), "학습 전에 등록한 2차 데이터와 다릅니다.")
        original = read(OUT / "configs/R1.json")["config"]
        expected = {
            k: [original.get(k), config.get(k)]
            for k in original.keys() | config.keys()
            if original.get(k) != config.get(k)
        }
        require(expected == registered["settings"], "학습 전에 등록한 2차 설정과 다릅니다.")
    require(name in ("R1", "R2"), "실험 이름 오류")
    require(
        not (OUT / "candidate.json").exists() or (OUT / "runs" / f"{name}.json").exists(),
        "테스트 후보가 이미 고정됐습니다.",
    )
    t.clean()
    failed = False
    try:
        with checkpoint_messages():
            data = t.fit(name, deepcopy(config), deepcopy(sample), val, api)
    except torch.cuda.OutOfMemoryError:
        failed = True
    t.clean()
    if failed:
        raise RuntimeError(
            "GPU 메모리가 부족합니다. 다른 커널을 종료한 뒤 README의 메모리 재시도 절차를 확인하세요."
        )
    return data


def change_summary(before, after, c1, c2):
    left = {x["id"]: x["label"] for x in before}
    right = {x["id"]: x["label"] for x in after}
    d = dict(
        added=len(right.keys() - left.keys()),
        removed=len(left.keys() - right.keys()),
        relabeled=sum(left[i] != right[i] for i in left.keys() & right.keys()),
        order_changed=[x["id"] for x in before] != [x["id"] for x in after],
    )
    keys = sorted(k for k in c1.keys() | c2.keys() if c1.get(k) != c2.get(k))
    edits = {k: [c1.get(k), c2.get(k)] for k in keys}
    print("문항 변화", d)
    for k in keys:
        print(k, c1.get(k), "→", c2.get(k))
    print("유효 배치", c1["batch"] * c1["accum"], "→", c2["batch"] * c2["accum"])
    return d, edits


def register(train1, train2, cfg1, cfg2, first_name, ep2, hypothesis, success, controls, distilled):
    ready("CP 4-2", first_name)
    ready("CP 5-2", ep2, hypothesis, success, controls)
    check.config(cfg2)
    check.training(train2, load("candidates"), load("val"))
    require(type(ep2) is int and 1 <= ep2 <= cfg2["epochs"], "CP 5-2 · 2차에서 비교할 에폭을 확인하세요.")
    reference = read(OUT / "configs/R1.json")
    require(
        cfg1 == reference["config"] and digest(train1) == reference["train_digest"],
        "CP 5-3 · 1차 데이터나 설정이 바뀌었습니다. 복사본에 2차 조건을 적용하세요.",
    )
    require(cfg1["seed"] == cfg2["seed"], "CP 5-3 · 비교하는 두 실험은 같은 시드로 시작하세요.")
    require(first_name in [x["name"] for x in read(OUT / "runs/R1.json")], "CP 4-2 · 1차 기준을 확인하세요.")
    d, edits = change_summary(train1, train2, cfg1, cfg2)
    require(
        digest(train1) != digest(train2) or edits,
        "CP 5-3 · 학습 조건이 같습니다. 가설을 확인할 변경을 추가하세요.",
    )
    if distilled:
        require(
            train2 == distill(train1, None, cached_only=True),
            "CP 5-3 · 증류 실험은 선택한 1차 문항의 교사 응답을 사용하세요.",
        )
    if d["order_changed"] or d["relabeled"] or d["added"]:
        if edits:
            print(
                "데이터와 설정이 함께 변경됐습니다. 한 가설에 모두 필요한지 점검하고 독립적인 변경은 되돌리세요."
            )
    info = dict(
        reference=first_name,
        comparison=f"R2_e{ep2}",
        hypothesis=hypothesis,
        success=success,
        controls=controls,
        changes=d,
        settings=edits,
        train2=digest(train2),
        distilled=distilled,
    )
    file = OUT / "hypothesis.json"
    if file.exists() and ((CK / "R2/latest.json").exists() or (OUT / "runs/R2.json").exists()):
        require(
            read(file) == info,
            f"CP 5-2 · 학습 전 고정한 개선 계획이 바뀌었습니다. {file}을 확인하세요.",
        )
    save(file, info)
    print("CP 5-3 · 실험 전 가설과 비교 조건 기록 완료")
    return info


def comparison(plan, first, second, val, trace):
    x = choose(first, plan["reference"])
    y = choose(second, plan["comparison"])
    show([x, y])
    print("판정 기준", plan["success"])
    counts = t.compare(x["name"], y["name"], trace, val)
    for k in ("accuracy_pct", "miss_pct", "false_pct", "general_pct"):
        print(k, f"{y[k] - x[k]:+.3f}%p")
    return counts


def distill(train, api, cached_only=False):
    """CP 5-2. 응답 증류를 선택한 경우에만 학습 문항을 사용한다. 학습 응답을 만들 때도 정답을 전달하지 않는다."""
    check.training(train, load("candidates"), load("val"))
    folder = WORK / "teacher"
    out = folder / "responses.jsonl"
    meta = OUT / "distill.json"
    key = digest([r["id"] for r in train])
    if out.exists() and meta.exists():
        record = read(meta)
        require(
            record["ids"] == key and record["hash"] == sha(out),
            "교사 응답을 만든 학습 문항과 다릅니다.",
        )
        if api:
            require(
                record["prompt"] == digest(t.messages_for(train, api)),
                "교사 생성에 사용한 지시문이 달라졌습니다.",
            )
    else:
        require(not cached_only, "먼저 학습 문항의 교사 응답을 생성하세요.")
        path = t.snapshot(True)
        tok = t.tokenizer(path)
        spec = dict(ids=key, prompt=digest(t.messages_for(train, api)))
        if (folder / "config.json").exists():
            require(read(folder / "config.json") == spec, "이전 교사 생성 조건을 확인하세요.")
        save(folder / "config.json", spec)
        messages = sorted(
            t.messages_batch(tok, train, api.prompt), key=lambda r: len(r["head"]), reverse=True
        )
        model, _ = t.model_for(path)
        responses = {}
        for i in range(0, len(messages), 128):
            part = messages[i : i + 128]
            f = folder / f"part_{i}.jsonl"
            if not f.exists():
                preds, _ = t.auto_batch("교사", lambda b: t.generate_eval(model, tok, part, b), 8)
                save_rows(f, [dict(id=u, pred=api.decode(x["raw"])) for u, x in preds.items()])
            chunk = rows(f)
            require(
                [r["id"] for r in chunk] == [r["id"] for r in part], "교사 응답 ID를 확인하세요."
            )
            responses.update({r["id"]: r for r in chunk})
            print("교사 학습 신호", len(responses), "/", len(train))
        del model
        t.clean()
        save_rows(out, [responses[x["id"]] for x in train])
        save(
            meta,
            dict(
                **spec,
                hash=sha(out),
                fallback=sum(x["pred"] == "invalid" for x in responses.values()),
            ),
        )
    signals = rows(out)
    require(
        len(signals) == len(train) and all(x["id"] == y["id"] for x, y in zip(train, signals)),
        "교사 응답 누락",
    )
    revised = [
        dict(x, label=y["pred"]) if y["pred"] in LABELS else dict(x) for x, y in zip(train, signals)
    ]
    print(
        "교사 응답으로 변경된 정답",
        sum(a != b for a, b in zip(train, revised)),
        "건 · 형식 오류 원래 정답 사용",
        read(meta)["fallback"],
        "건",
    )
    return revised


def replay_full(item, api, val):
    """경량 백업에서 Full FT 가중치가 없을 때 선택한 에폭까지만 재현한다."""
    name = item["name"]
    run = name.split("_")[0]
    cfg = read(OUT / "configs" / f"{run}.json")["config"]
    require(cfg["method"] == "full", "CP 6-2 · 어댑터가 없습니다. 백업 파일을 확인하세요.")
    pool = {r["id"]: r for r in load("candidates")}
    sample = [
        dict(pool[r["id"]], label=r["label"]) for r in rows(OUT / "selected" / f"{run}.jsonl")
    ]
    require(
        digest(sample) == read(OUT / "configs" / f"{run}.json")["train_digest"],
        "복원할 문항이 원본과 다릅니다.",
    )
    print("경량 백업 · 선택한 Full FT 체크포인트를 동일 조건으로 재현합니다.")
    folder = t.snapshot(False)
    tok = t.tokenizer(folder)
    with checkpoint_messages():
        data = t.encode(tok, sample, api.prompt, api.encode_one)
    require(
        read(OUT / "encoded" / f"{run}.json")["signature"]
        == digest([dict(id=r["id"], ids=r["full"]) for r in data]),
        "토큰화 변경을 확인하세요.",
    )
    t.seed_all(cfg["seed"])
    model, _ = t.model_for(folder, cfg)
    micro = cfg["batch"]
    eff = micro * cfg["accum"]
    params, opt, sched = t.optimizers(model, cfg, math.ceil(len(data) / eff) * cfg["epochs"])
    import random

    for e in range(1, item["epoch"] + 1):
        model.train()
        seed = cfg["seed"] * 100 + e
        t.seed_all(seed)
        order = list(range(len(data)))
        random.Random(seed).shuffle(order)
        for start in range(0, len(data), eff):
            t.update(
                model,
                params,
                opt,
                sched,
                [data[j] for j in order[start : start + eff]],
                tok.pad_token_id,
                micro,
            )
        print("  재현한 에폭", e)
    del opt, sched, params
    model.eval()
    ordered = sorted(
        t.messages_batch(tok, val, api.prompt), key=lambda x: len(x["head"]), reverse=True
    )
    out = t.generate_eval(model, tok, ordered, item["generation_batch"])
    require(
        all(api.decode(out[x["id"]]["raw"]) == x["pred"] for x in rows(pred_file(name))),
        "재현한 예측이 달라 테스트를 열지 않았습니다. 원래 가중치가 있는 백업을 사용하세요.",
    )
    path = t.checkpoint_path(item)
    t.save_pt({n: p.detach() for n, p in model.named_parameters() if p.requires_grad}, path)
    meta = read(OUT / "training" / f"{name}.json")
    meta["original_sha"] = meta["weight_sha"]
    meta["weight_sha"] = sha(path)
    meta["replay_verified"] = len(val)
    save(OUT / "training" / f"{name}.json", meta)


def final_once(choice, api, load_weights, val, reason, confirmed=False):
    ready("CP 6-1", reason)
    require(confirmed is True, "CP 6-3 · 후보와 선정 근거를 확인한 뒤 CONFIRM을 True로 설정하세요.")
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK / "final.lock").open("a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = _predict(choice, api, load_weights, val, reason)
    t.clean()
    print("CP 6-3 · 동일 후보의 검증 결과와 독립 테스트 결과 비교")
    show([choice, result])
    print("행은 실제 업무, 열은 예측 업무입니다.")
    for key, r in result["confusion"].items():
        print(key, r)
    print("결과", score_file("final"))
    return result


def _predict(choice, api, loader, val, reason):
    name = choice["name"]
    path = OUT / "candidate.json"
    require(
        all((OUT / "runs" / f"{r}.json").exists() for r in ("R1", "R2")),
        "먼저 두 실험을 완료하세요.",
    )
    prompt_id = digest(t.messages_for(val, api))
    require(
        read(OUT / "configs/base.json")["prompt"] == prompt_id,
        "원본과 동일한 지시문으로 평가하세요.",
    )
    if path.exists():
        lock = read(path)
        require(
            lock["name"] == name and lock["version"] == stamp() and lock["prompt_id"] == prompt_id,
            "CP 6-3 · 테스트 후보가 이미 고정되어 변경할 수 없습니다.",
        )
        if score_file("final").is_file():
            m = read(score_file("final"))
            require(
                m["candidate"] == name
                and m["n"] == 3060
                and sha(score_file(name)) == lock["validation_sha256"],
                "기존 최종 평가 기록을 확인하세요.",
            )
            print("완료된 독립 테스트를 불러왔습니다. 추가 평가는 실행하지 않습니다.")
            return m
    else:
        require(
            not score_file("final").exists() and not (WORK / "parts").exists(),
            "기존 테스트 기록을 확인하세요.",
        )
    m = t.verified(name, val, api)
    require(m is not None, "검증 예측이 없습니다.")
    t.clean()
    if name == "base":
        entry = dict(
            name=name,
            version=stamp(),
            validation_sha256=sha(score_file(name)),
            measured_peak_gib=None,
        )
        folder = t.snapshot(False)
        model, _ = t.model_for(folder)
        tok = t.tokenizer(folder)
    else:
        require(name.startswith(("R1_e", "R2_e")), "CP 6-1 · 원본 또는 1·2차 학습 후보를 고르세요.")
        item = choose(read(OUT / "runs" / (name.split("_")[0] + ".json")), name)
        if not t.checkpoint_path(item).is_file():
            replay_full(item, api, val)
            t.clean()
        entry = t.attach_entry(item)
        model, tok = t.restore_for_test(entry, loader)
        # 복원 동작을 후보의 저장 텐서 전체와 대조한다.
        expected = torch.load(
            t.checkpoint_path(item), map_location="cpu", weights_only=True, mmap=True
        )
        params = dict(model.named_parameters())
        require(
            all(
                k in params and torch.equal(params[k].detach().cpu(), v)
                for k, v in expected.items()
            ),
            "CP 6-2 · 복원한 가중치와 저장된 가중치가 다릅니다. load_weights를 확인하세요.",
        )
        del params, expected
    if path.exists():
        require(
            all(
                lock[k] == v
                or k == "weights_sha256"
                and read(OUT / "training" / f"{name}.json").get("original_sha") == lock[k]
                for k, v in entry.items()
            ),
            "후보가 변경됐습니다.",
        )
    batch = m["generation_batch"]
    sample = sorted(
        t.messages_batch(tok, val, api.prompt), key=lambda x: len(x["head"]), reverse=True
    )[:batch]
    verified = t.generate_eval(model, tok, sample, batch)
    old = {x["id"]: x["pred"] for x in rows(pred_file(name))}
    require(
        all(api.decode(x["raw"]) == old[i] for i, x in verified.items()),
        "CP 6-3 · 검증 재생성 불일치. 아직 테스트를 열지 않았습니다.",
    )
    if not path.exists():
        lock = dict(**entry, prompt_id=prompt_id, reason=reason, when=now())
        save(path, lock)
    # 후보 확정 및 복원 검사가 끝난 후에만 테스트 원문과 정답을 연다.
    test_file = DATA / "test.zip"
    require(sha(test_file) == CHECKSUMS["test"], "독립 테스트 파일 오류")
    with ZipFile(test_file) as archive:
        test = [
            json.loads(line) for line in archive.read("test.jsonl").splitlines() if line.strip()
        ]
    check.separate(load("candidates") + val, test)
    require(
        len(test) == 3060
        and len({r["id"] for r in test}) == 3060
        and all(r["label"] in LABELS for r in test),
        "테스트 문항을 확인하세요.",
    )
    inputs = [dict(id=r["id"], text=r["text"]) for r in test]
    ordered = sorted(
        t.messages_batch(tok, inputs, api.prompt), key=lambda x: len(x["head"]), reverse=True
    )
    outputs = []
    for i in range(0, len(ordered), 256):
        part = ordered[i : i + 256]
        f = WORK / "parts" / f"{i}.jsonl"
        if not f.exists():
            gen, _ = t.auto_batch("테스트", lambda b: t.generate_eval(model, tok, part, b), batch)
            save_rows(f, list(gen.values()))
        piece = rows(f)
        require([r["id"] for r in piece] == [r["id"] for r in part], "테스트 응답 ID 불일치")
        outputs.extend(piece)
        print("독립 테스트", len(outputs), "/", len(test))
    predictions = t.pair_predictions(test, outputs, api)
    m = assert_metrics(check.audit_predictions(predictions, test, api.decode, api.score))
    result = dict(name="final", candidate=name, **m, peak_gib=lock["measured_peak_gib"])
    save(score_file("final"), result)
    return result


def check_restore(loader):
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        layer = torch.nn.Linear(3, 2)
        layer.bias.requires_grad_(False)
        before = layer.bias.detach().clone()
        path = Path(tmp) / "sample.pt"
        goal = torch.arange(6, dtype=layer.weight.dtype).reshape(2, 3)
        torch.save({"weight": goal}, path)
        loader(layer, path)
        require(
            torch.equal(layer.weight, goal)
            and torch.equal(layer.bias, before)
            and not layer.training,
            "CP 6-2 · 복사된 값, 고정 파라미터, 평가 모드를 확인하세요.",
        )
        print("CP 6-2 · 작은 모델의 복원 확인 완료")
