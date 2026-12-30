"""학습 자료와 문항 단위 평가를 독립적으로 확인하는 검증 함수."""

import json
from collections import Counter

from plan import LABELS, require, valid_key


def data(pool, val):
    for x, size, sec in ((pool, 7887, 636), (val, 1987, 144)):
        require(
            len(x) == len({r["id"] for r in x}) == size and len({r["intent"] for r in x}) == 77,
            "데이터 크기, ID 또는 의도 개수 오류",
        )
        require(
            set(r["label"] for r in x) == set(LABELS)
            and sum(r["label"] == "security" for r in x) == sec,
            "업무 분포 불일치",
        )
    separate(pool, val)
    return {k: dict(Counter(r["label"] for r in x)) for k, x in [("pool", pool), ("val", val)]}


def separate(a, b):
    require(not {r["id"] for r in a}.intersection(r["id"] for r in b), "데이터 간 ID 중복")
    require(
        not {valid_key(r["text"]) for r in a}.intersection(valid_key(r["text"]) for r in b),
        "데이터 간 문의 중복",
    )


def training(dataset, pool, val):
    by_id = {r["id"]: r for r in pool}
    require(
        0 < len(dataset) <= 3000 and len({r["id"] for r in dataset}) == len(dataset),
        "학습 건수 또는 ID 중복 오류",
    )
    for r in dataset:
        q = by_id.get(r["id"])
        require(
            q and q["text"] == r["text"] and r["label"] in LABELS,
            "학습 후보 이외의 문항 또는 잘못된 레이블",
        )
    separate(dataset, val)


def config(cfg):
    require(cfg["method"] in ("full", "lora", "qlora"), "학습 방식 오류")
    require(
        isinstance(cfg["batch"], int)
        and cfg["batch"] > 0
        and isinstance(cfg["accum"], int)
        and cfg["accum"] > 0,
        "배치 또는 누적 오류",
    )
    require(
        isinstance(cfg["lr"], (int, float))
        and 0 < cfg["lr"] < 1
        and isinstance(cfg["epochs"], int)
        and cfg["epochs"] >= 1,
        "학습률 또는 에폭 오류",
    )
    require(isinstance(cfg["gc"], bool) and isinstance(cfg["seed"], int), "GC와 시드 자료형 오류")
    require(isinstance(cfg.get("seed"), int) and 0 <= cfg["seed"] < 2**32, "시드를 확인하세요.")
    if cfg["method"] != "full":
        a = cfg["adapter"]
        known = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
        require(
            isinstance(a["target_modules"], list) and set(a["target_modules"]) <= known,
            "target_modules에 사용할 모듈 이름을 확인하세요.",
        )
        require(
            type(a["r"]) is int
            and type(a["lora_alpha"]) in (float, int)
            and type(a["lora_dropout"]) in (float, int),
            "어댑터 설정을 확인하세요.",
        )
        require(
            a["r"] > 0
            and a["lora_alpha"] > 0
            and 0 <= a["lora_dropout"] < 1
            and a["target_modules"],
            "LoRA 설정 오류",
        )


def json_object(text):
    def unique(pairs):
        if len(dict(pairs)) != len(pairs):
            raise ValueError("중복 키")
        return dict(pairs)

    try:
        return json.loads(text.strip(), object_pairs_hook=unique)
    except (TypeError, AttributeError, RecursionError, ValueError):
        return None


def grading(decode, metrics):
    for lab in LABELS:
        require(decode("  " + json.dumps({"label": lab}) + "\n") == lab, "유효 레이블 오류")
    for text in [
        "card",
        '{"label":"CARD"}',
        '["account"]',
        '{"label":"card","label":"card"}',
        '{"label":"card", "why":true}',
        '{"label":null}',
        '{"label":["card"]}',
        '{"label":"card"} 설명',
    ]:
        require(decode(text) == "invalid", "형식 오류 처리 확인")
    x = [
        dict(id=str(i), gold=g, pred=p)
        for i, (g, p) in enumerate(
            [
                ("security", "invalid"),
                ("security", "security"),
                ("card", "security"),
                ("card", "card"),
                ("account", "invalid"),
                ("transaction", "card"),
            ]
        )
    ]
    s = metrics(x)
    require(
        [
            s[k]
            for k in ("invalid", "missed", "miss_pct", "false_security", "false_pct", "general_pct")
        ]
        == [2, 1, 50, 1, 25, 25],
        "분모 또는 무효 응답 처리 확인",
    )
    print("출력 형식과 업무 지표 확인 완료")


def audit_predictions(pred, truth, decode, metrics):
    expected = {r["id"]: r["label"] for r in truth}
    require(
        len(pred) == len(truth) == len(expected) and {r["id"]: r["gold"] for r in pred} == expected,
        "평가 ID 또는 정답 불일치",
    )
    require(all(decode(r["raw"]) == r["pred"] for r in pred), "예측 파싱 결과 불일치")
    s = metrics(pred)
    sec = {r["id"] for r in truth if r["label"] == "security"}
    errors = {r["id"] for r in pred if r["gold"] != r["pred"]}
    alarms = {r["id"] for r in pred if r["pred"] == "security"} - sec
    require(
        (s["correct"], s["missed"], s["false_security"], s["general_correct"])
        == (
            len(pred) - len(errors),
            len(errors & sec),
            len(alarms),
            len(pred) - len(sec) - len(errors - sec),
        ),
        "문항별 재집계 불일치",
    )
    require(
        s["security_n"] == len(sec)
        and s["general_n"] == len(pred) - len(sec)
        and s["n"] == len(pred),
        "보안과 일반 문의의 분모를 확인하세요.",
    )
    for field, total, n in [
        ("accuracy_pct", s["correct"], s["n"]),
        ("miss_pct", s["missed"], s["security_n"]),
        ("false_pct", s["false_security"], s["general_n"]),
        ("general_pct", s["general_correct"], s["general_n"]),
    ]:
        require(abs(s[field] - 100 * total / n) < 1e-8, f"{field} 산식과 반올림을 확인하세요.")
    return s


def compare_sets(first, second, changes):
    a, b = {r["id"]: r for r in first}, {r["id"]: r for r in second}
    require(
        len(first) == len(a) == len(b) == len(second) and a.keys() == b.keys(),
        "동일 문항이 아닙니다.",
    )
    require(all(a[i]["gold"] == b[i]["gold"] for i in a), "비교 기준 정답 변경")

    def masks(d):
        errors = {k for k, r in d.items() if r["gold"] != r["pred"]}
        misses = {k for k in errors if d[k]["gold"] == "security"}
        fp = {k for k in errors if d[k]["pred"] == "security"}
        return errors, misses, fp

    w, s, f = masks(a)
    x, t, g = masks(b)
    targets = (w - x, x - w, w & x, s - t, t - s, f - g, g - f)
    for k, v in zip(
        ("fixed", "regressed", "still_wrong", "recovered", "new_miss", "fp_removed", "fp_added"),
        targets,
    ):
        require(len(changes[k]) == len(v) and set(changes[k]) == v, "문항 변화 추적 오류 " + k)
