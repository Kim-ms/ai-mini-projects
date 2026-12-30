"""학습, 평가, 모델 상태 저장과 복원을 지원하는 공통 코드."""

import os

os.environ.update(
    USE_HUB_KERNELS="0",
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    TOKENIZERS_PARALLELISM="false",
)
import gc
import json
import math
import random
import shutil
import sys
import time
from collections import Counter
from importlib import metadata

import mini3_checks as check
import torch
from assets import snapshot
from plan import (
    CK,
    GIB,
    MAX_INPUT,
    MAX_NEW,
    OUT,
    ROOT,
    digest,
    load,
    pred_file,
    read,
    require,
    rows,
    save,
    save_rows,
    score_file,
    sha,
    stamp,
    train_file,
)
from report import describe
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

DEVICE = torch.device("cuda:0")


def seed_all(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if DEVICE.type == "cuda":
        torch.cuda.manual_seed_all(seed)


def clean():
    gc.collect()
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()


def tick(reset=False):
    if DEVICE.type == "cuda":
        torch.cuda.synchronize(DEVICE)
        if reset:
            torch.cuda.reset_peak_memory_stats(DEVICE)
    return time.monotonic()


def gib(which="memory_allocated"):
    if DEVICE.type != "cuda":
        return 0.0
    return round(getattr(torch.cuda, which)(DEVICE) / GIB, 4)


def peak(prefix):
    return {
        prefix + "_peak_gib": gib("max_memory_allocated"),
        prefix + "_reserved_gib": gib("max_memory_reserved"),
    }


def environment():
    libs = {}
    for name in (
        "torch",
        "transformers",
        "accelerate",
        "peft",
        "bitsandbytes",
        "huggingface-hub",
        "tokenizers",
        "safetensors",
        "numpy",
        "triton",
    ):
        try:
            libs[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            libs[name] = None
    env = dict(
        python=sys.version.split()[0],
        packages=libs,
        use_hub_kernels=False,
        offline_workers=True,
        cuda=torch.version.cuda,
        torch_version=str(torch.__version__),
        cuda_available=torch.cuda.is_available(),
        free_disk_gib=round(shutil.disk_usage(ROOT).free / GIB, 2),
    )
    save(OUT / "environment.json", env)
    require(
        torch.cuda.is_available(), "CUDA GPU가 보이지 않습니다. GPU가 연결된 VM인지 확인하세요."
    )
    torch.cuda.set_device(0)
    prop = torch.cuda.get_device_properties(0)
    env.update(
        gpu=prop.name,
        gpu_gib=round(prop.total_memory / GIB, 3),
        free_gpu_gib=round(torch.cuda.mem_get_info()[0] / GIB, 2),
        bf16=torch.cuda.is_bf16_supported(),
        capability=list(torch.cuda.get_device_capability(0)),
    )
    save(OUT / "environment.json", env)
    require(env["bf16"], "BF16 사용이 가능한 GPU가 필요합니다.")
    a = torch.eye(16, dtype=torch.bfloat16, device=DEVICE)
    require(torch.equal(a @ a, a), "BF16 행렬곱 오류")
    print(
        f"GPU {env['gpu']} · GPU 여유 {env['free_gpu_gib']} GiB · 디스크 여유 {env['free_disk_gib']} GiB"
    )
    print(libs)


def tokenizer(folder):
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    require(tok.chat_template and tok.eos_token_id is not None, "채팅 템플릿 또는 종료 토큰 누락")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def messages_batch(tok, source, make_messages):
    # 생성용 경로에는 정답이나 intent를 전달하지 않는다.
    heads = [
        tok.apply_chat_template(
            make_messages(x["text"]), tokenize=False, add_generation_prompt=True
        )
        for x in source
    ]
    ids = tok(heads, padding=False, truncation=False, add_special_tokens=False)["input_ids"]
    require(len(ids) == len(source) and all(0 < len(y) <= MAX_INPUT for y in ids), "입력 길이 오류")
    return [dict(id=r["id"], head=h) for r, h in zip(source, ids)]


def encode(tok, source, make_messages, encode_one):
    prepared = []
    for row in source:
        ex = encode_one(tok, make_messages(row["text"]), row["label"])
        require(
            isinstance(ex, dict) and set(ex) == {"head", "full", "labels"},
            "직접 작성 5의 반환값을 확인하세요.",
        )
        n = len(ex["head"])
        full = ex["full"]
        labels = ex["labels"]
        require(
            0 < n < len(full) <= MAX_INPUT
            and len(labels) == len(full)
            and full[:n] == ex["head"]
            and full[-1] == tok.eos_token_id,
            "토큰 경계 오류 " + row["id"],
        )
        require(labels[:n] == [-100] * n and labels[n:] == full[n:], "Label Masking 오류")
        require(
            tok.decode(full[n:-1], skip_special_tokens=False)
            == json.dumps({"label": row["label"]}),
            "정답 복원 불일치",
        )
        prepared.append(dict(**ex, id=row["id"], nt=len(full) - n))
    ref = messages_batch(tok, source, make_messages)
    require(
        all(a["head"] == b["head"] for a, b in zip(prepared, ref)),
        "생성 입력과 학습의 지시문 토큰이 다릅니다.",
    )
    return prepared


def collate(items, pad, generate=False):
    key = "head" if generate else "full"
    size = max(len(x[key]) for x in items)
    ids, mask, labels = [], [], []
    for x in items:
        tokens = x[key]
        k = size - len(tokens)
        if generate:
            ids.append([pad] * k + tokens)
            mask.append([0] * k + [1] * len(tokens))
        else:
            ids.append(tokens + [pad] * k)
            mask.append([1] * len(tokens) + [0] * k)
            labels.append(x["labels"] + [-100] * k)
    out = dict(input_ids=ids, attention_mask=mask)
    if not generate:
        out["labels"] = labels
    return {k: torch.tensor(v, device=DEVICE, dtype=torch.long) for k, v in out.items()}


def model_for(folder, cfg=None):
    method = cfg["method"] if cfg else "base"
    checkpointing = cfg["gc"] if cfg else False
    options = dict(
        local_files_only=True,
        use_safetensors=True,
        use_kernels=False,
        device_map={"": str(DEVICE)},
        dtype=torch.float32 if method == "full" else torch.bfloat16,
        attn_implementation="sdpa",
    )
    if method == "qlora":
        from transformers import BitsAndBytesConfig

        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    model = AutoModelForCausalLM.from_pretrained(folder, **options)
    require(not getattr(model, "use_kernels", False), "외부 Hub 커널이 활성화돼 있습니다.")
    if method == "base":
        model.eval()
        return model, dict(load_gib=gib())
    model.config.use_cache = False
    if method == "qlora":
        from peft import prepare_model_for_kbit_training

        require(getattr(model, "is_loaded_in_4bit", False), "4비트 모델 로드 실패")
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    if method in ("lora", "qlora"):
        # 모델 파일을 불러오는 과정에서 RNG를 소비해도 초기 어댑터는 같은 시드로 맞춘다.
        seed_all(cfg["seed"])
        from peft import LoraConfig, TaskType, get_peft_model

        adapter = LoraConfig(task_type=TaskType.CAUSAL_LM, **cfg["adapter"])
        model = get_peft_model(model, adapter)
        for name, p in model.named_parameters():
            if p.requires_grad:
                require("lora_" in name, f"학습 대상 오류 {name}")
                if p.dtype != torch.float32:
                    p.data = p.data.float()
    if checkpointing:
        model.activation_checkpointing_enable(
            activation_checkpointing_kwargs={"use_reentrant": False}
        )
    require(bool(model.is_activation_checkpointing) == checkpointing, "활성화 체크포인팅 상태 오류")
    params = [p for p in model.parameters() if p.requires_grad]
    require(
        params and all(p.dtype == torch.float32 for p in params), "FP32 학습 파라미터 확인 실패"
    )
    if method == "full":
        require(
            all(p.requires_grad for p in model.parameters()), "Full FT 미학습 파라미터가 있습니다."
        )
    model.train()
    clean()
    return model, dict(
        load_gib=gib(),
        trainable=sum(p.numel() for p in params),
        grad_checkpointing=checkpointing,
        train_precision="fp32 params / bf16 autocast",
    )


def auto_batch(name, fn, initial):
    size = initial
    while True:
        try:
            return fn(size), size
        except torch.cuda.OutOfMemoryError:
            if size <= 1:
                raise
        clean()
        size //= 2
        print(f"{name} 메모리 부족. 평가 배치를 {size}로 낮춰 재시도합니다.", flush=True)


@torch.inference_mode()
def loss_eval(model, tok, ordered, bs):
    weighted = 0.0
    total = 0
    with torch.autocast(DEVICE.type, dtype=torch.bfloat16):
        for i in range(0, len(ordered), bs):
            chunk = ordered[i : i + bs]
            count = sum(x["nt"] for x in chunk)
            loss = model(**collate(chunk, tok.pad_token_id), use_cache=False).loss
            weighted += loss.item() * count
            total += count
    if not math.isfinite(weighted):
        raise FloatingPointError("검증 Loss가 유한하지 않습니다.")
    return dict(val_loss=round(weighted / total, 8), val_target_tokens=total)


@torch.inference_mode()
def generate_eval(model, tok, ordered, bs):
    result = {}
    with torch.autocast(DEVICE.type, dtype=torch.bfloat16):
        for i in range(0, len(ordered), bs):
            chunk = ordered[i : i + bs]
            batch = collate(chunk, tok.pad_token_id, generate=True)
            pred = model.generate(
                **batch,
                max_new_tokens=MAX_NEW,
                num_beams=1,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                repetition_penalty=1.0,
                pad_token_id=tok.pad_token_id,
                use_cache=True,
            )
            out = pred[:, batch["input_ids"].shape[1] :]
            decoded = tok.batch_decode(
                out, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            for x, raw in zip(chunk, decoded):
                result[x["id"]] = dict(id=x["id"], raw=raw)
            if i // bs and i // bs % max(1, 512 // bs) == 0:
                print(f"  생성 {min(i + bs, len(ordered))}/{len(ordered)}", flush=True)
    require(len(result) == len(ordered), "생성 응답 누락")
    return result


def optimizers(model, cfg, total):
    params = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=0.0, foreach=False)
    sched = get_linear_schedule_with_warmup(
        optim, num_warmup_steps=round(total * 0.05), num_training_steps=total
    )
    return params, optim, sched


def update(model, params, optim, sched, items, pad, micro):
    # 유효 배치 전체의 정답 토큰 수로 정규화한다. 마지막 8건도 독립적으로 1회 업데이트한다.
    total = sum(x["nt"] for x in items)
    total_loss = torch.zeros((), device=DEVICE, dtype=torch.float32)
    optim.zero_grad(set_to_none=True)
    for start in range(0, len(items), micro):
        part = items[start : start + micro]
        weight = sum(x["nt"] for x in part) / total
        batch = collate(part, pad)
        with torch.autocast(DEVICE.type, dtype=torch.bfloat16):
            loss = model(**batch, use_cache=False).loss * weight
        loss.backward()
        total_loss += loss.detach().float()
        del loss, batch
    grad = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    lr = optim.param_groups[0]["lr"]
    optim.step()
    sched.step()
    optim.zero_grad(set_to_none=True)
    value = total_loss.item()
    if not math.isfinite(value):
        raise FloatingPointError("학습 Loss가 유한하지 않습니다.")
    return dict(
        loss=round(value, 8),
        lr=lr,
        grad_norm=round(grad.item(), 6),
        samples=len(items),
        target_tokens=total,
        seq_len=max(len(x["full"]) for x in items),
    )


def save_pt(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    torch.save(obj, temp)
    temp.replace(path)


def commit(model, opt, sched, folder, meta, cfg):
    # 학습 대상만 저장한다. PEFT에서는 어댑터만, Full FT에서는 공유 텐서를 한 번만 기록한다.
    epoch = meta["epoch"]
    save_pt(
        {n: p.detach() for n, p in model.named_parameters() if p.requires_grad},
        folder / f"weights_{epoch}.pt",
    )
    if epoch < cfg["epochs"]:
        save_pt(
            dict(optim=opt.state_dict(), scheduler=sched.state_dict()), folder / f"state_{epoch}.pt"
        )
    meta["weight_sha"] = sha(folder / f"weights_{epoch}.pt")
    save(OUT / "training" / (meta["name"] + ".json"), meta)
    save(folder / "latest.json", dict(epoch=epoch, stamp=stamp(), name=meta["name"]))
    if epoch > 1:
        (folder / f"state_{epoch - 1}.pt").unlink(missing_ok=True)


def restore(model, opt, sched, folder, cfg):
    if not (folder / "latest.json").exists():
        return 0
    info = read(folder / "latest.json")
    require(info["stamp"] == stamp(), "코드가 달라졌습니다. 이전 실험과 섞을 수 없습니다.")
    epoch = info["epoch"]
    require(
        read(train_file(info["name"]))["weight_sha"] == sha(folder / f"weights_{epoch}.pt"),
        "가중치 파일이 손상됐습니다.",
    )
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    saved = torch.load(
        folder / f"weights_{epoch}.pt", weights_only=True, map_location="cpu", mmap=True
    )
    require(saved.keys() == params.keys(), "저장된 학습 대상과 다릅니다.")
    with torch.no_grad():
        for name, p in params.items():
            p.copy_(saved[name])
    del saved
    if epoch < cfg["epochs"]:
        state = torch.load(
            folder / f"state_{epoch}.pt", weights_only=True, map_location="cpu", mmap=True
        )
        opt.load_state_dict(state["optim"])
        sched.load_state_dict(state["scheduler"])
    print(f"저장된 {epoch}에폭 학습 상태를 복원했습니다.", flush=True)
    return epoch


from typing import NamedTuple


class API(NamedTuple):
    prompt: object
    decode: object
    score: object
    encode_one: object = None


def pair_predictions(source, unlabelled, api):
    answers = {r["id"]: r["raw"] for r in unlabelled}
    require(len(source) == len(answers) == len(unlabelled), "응답 수 또는 중복 ID 확인")
    return [
        dict(id=x["id"], gold=x["label"], raw=answers[x["id"]], pred=api.decode(answers[x["id"]]))
        for x in source
    ]


def verified(name, source, api):
    if not score_file(name).is_file() or not pred_file(name).is_file():
        return None
    pred = rows(pred_file(name))
    m = read(score_file(name))
    require(
        all(
            m[k] == v
            for k, v in check.audit_predictions(pred, source, api.decode, api.score).items()
        ),
        "지표 재검증 실패 " + name,
    )
    return m


def evaluate(name, model, tok, val, api, encoded=None, meta=None):
    model.eval()
    clean()
    info = {}
    if encoded is not None:
        ordered = sorted(encoded, key=lambda x: len(x["head"]), reverse=True)
        start = tick(True)
        loss, lb = auto_batch(name, lambda b: loss_eval(model, tok, ordered, b), 8)
        info.update(**loss, loss_seconds=round(tick() - start, 3), loss_batch=lb, **peak("loss"))
        # 정답을 포함한 토큰 배열은 생성 함수로 넘기지 않는다.
        ordered = [dict(id=x["id"], head=x["head"]) for x in ordered]
    else:
        ordered = sorted(
            messages_batch(tok, val, api.prompt), key=lambda x: len(x["head"]), reverse=True
        )
    clean()
    start = tick(True)
    print(f"[{name}] 검증 {len(val):,}건 생성", flush=True)
    gen, bs = auto_batch(name, lambda b: generate_eval(model, tok, ordered, b), 32)
    info.update(
        generation_seconds=round(tick() - start, 3), generation_batch=bs, **peak("generate")
    )
    pred = pair_predictions(val, list(gen.values()), api)
    if meta:
        for k in (
            "method",
            "epoch",
            "seed",
            "micro_batch",
            "accumulation",
            "gc",
            "train_loss",
            "train_peak_gib",
            "train_seconds",
        ):
            info[k] = meta[k]
    return persist_eval(name, pred, val, api, info)


def persist_eval(name, pred, source, api, info):
    m = dict(name=name, **check.audit_predictions(pred, source, api.decode, api.score), **info)
    save_rows(pred_file(name), pred)
    save(score_file(name), m)
    print(describe(m), flush=True)
    return m


def messages_for(data, api):
    return [api.prompt(x["text"]) for x in data]


def baseline(val, api):
    path = OUT / "configs/base.json"
    recipe = dict(version=stamp(), prompt=digest(messages_for(val, api)))
    if path.exists():
        require(
            read(path) == recipe,
            "기존 원본 평가와 지시문이 다릅니다. 실험 중에는 프롬프트를 동일하게 유지하세요.",
        )
    save(path, recipe)
    score = verified("base", val, api)
    if score:
        print("기존 평가 확인", describe(score))
        return score
    folder = snapshot(False)
    tok = tokenizer(folder)
    seed_all(43)
    model, _ = model_for(folder)
    return evaluate("base", model, tok, val, api)


def teacher_score(val, api):
    pred = pair_predictions(val, load("teacher_val"), api)
    return persist_eval(
        "teacher",
        pred,
        val,
        api,
        dict(source="Qwen2.5-7B-Instruct · 고정 프롬프트 검증용"),
    )


def compare(a, b, trace, val, show=2):
    left = rows(pred_file(a))
    right = rows(pred_file(b))
    detail = trace(left, right)
    check.compare_sets(left, right, detail)
    counts = {k: len(v) for k, v in detail.items()}
    save(OUT / "changes" / f"{a}__{b}.json", dict(before=a, after=b, counts=counts, ids=detail))
    print(
        f"{a} → {b}   정답 회복 {counts['fixed']} · 신규 오답 {counts['regressed']} · 공통 오답 {counts['still_wrong']}"
    )
    print(
        f"보안 회복 {counts['recovered']} · 새 누락 {counts['new_miss']} · 오경보 해소 {counts['fp_removed']} · 새 오경보 {counts['fp_added']}"
    )
    byid = {x["id"]: x["text"] for x in val}
    for k in ("recovered", "new_miss", "fp_added"):
        for i in detail[k][:show]:
            print(f"  {k} | {i} | {byid[i]}")
    return counts


def peek(tok, samples):
    batch = collate(samples[:8], tok.pad_token_id)
    require(
        int((batch["labels"] != -100).sum()) == sum(x["nt"] for x in samples[:8]),
        "마스킹 검증 오류",
    )
    require(
        bool((batch["labels"][batch["attention_mask"] == 0] == -100).all()),
        "padding이 손실 계산에 들어갑니다.",
    )
    first = samples[0]
    print(
        "첫 학습 문항",
        first["id"],
        "· 손실 대상",
        first["nt"],
        "토큰 ·",
        tok.decode(first["full"][-first["nt"] :]),
    )


def signature(name, cfg, train, api):
    return dict(
        name=name,
        config=cfg,
        version=stamp(),
        prompt=api.prompt("<inquiry>"),
        prompt_id=digest(messages_for(load("val"), api)),
        train_digest=digest(train),
        n=len(train),
        distribution=dict(Counter(x["label"] for x in train)),
    )


def fit(name, cfg, train, val, api):
    require(name in ("R1", "R2"), "실험 이름을 확인하세요.")
    check.training(train, load("candidates"), val)
    check.config(cfg)
    record_path = OUT / "configs" / f"{name}.json"
    spec = signature(name, cfg, train, api)
    require(
        read(OUT / "configs/base.json")["prompt"] == spec["prompt_id"],
        "원본 평가와 다른 프롬프트입니다.",
    )
    if (
        record_path.exists()
        and read(record_path) != spec
        and not (CK / name / "latest.json").exists()
        and not any((OUT / "training").glob(name + "_*.json"))
    ):
        require(not (OUT / "candidate.json").exists(), "테스트 후보가 고정됐습니다.")
        print("에폭이 완료되기 전 수정한 조건을 적용합니다.")
    elif record_path.exists():
        require(
            read(record_path) == spec,
            "실험 조건이 달라졌습니다. 기존 조건을 복원하세요. 메모리 문제로 중단했다면 README의 재시도 절차를 따르세요.",
        )
    save(record_path, spec)
    save_rows(
        OUT / "selected" / f"{name}.jsonl", [dict(id=x["id"], label=x["label"]) for x in train]
    )
    runs = [f"{name}_e{i}" for i in range(1, cfg["epochs"] + 1)]
    if all(verified(k, val, api) is not None and train_file(k).exists() for k in runs):
        print(name, "완료된 학습을 재사용합니다.")
        return run_table(name)
    clean()
    folder = snapshot(False)
    tok = tokenizer(folder)
    data = encode(tok, train, api.prompt, api.encode_one)
    valid = encode(tok, val, api.prompt, api.encode_one)
    peek(tok, data)
    save(
        OUT / "encoded" / f"{name}.json",
        dict(signature=digest([{"id": x["id"], "ids": x["full"]} for x in data])),
    )
    micro = cfg["batch"]
    effective = micro * cfg["accum"]
    steps = math.ceil(len(data) / effective)
    print(
        f"[{name}] {cfg['method']} · 배치 {micro} × 누적 {cfg['accum']} · GC {cfg['gc']} · {steps}회/에폭",
        flush=True,
    )
    seed_all(cfg["seed"])
    model, meta = model_for(folder, cfg)
    params, opt, sched = optimizers(model, cfg, steps * cfg["epochs"])
    runfolder = CK / name
    last = restore(model, opt, sched, runfolder, cfg)
    require(all(verified(k, val, api) for k in runs[: max(0, last - 1)]), "이전 에폭 결과 누락")
    if last and not verified(runs[last - 1], val, api):
        key = runs[last - 1]
        evaluate(key, model, tok, val, api, valid, read(train_file(key)))
    for epoch in range(last + 1, cfg["epochs"] + 1):
        key = runs[epoch - 1]
        model.train()
        epoch_seed = cfg["seed"] * 100 + epoch
        seed_all(epoch_seed)
        order = list(range(len(train)))
        random.Random(epoch_seed).shuffle(order)
        clean()
        start_time = tick(True)
        updates = []
        for i, start in enumerate(range(0, len(data), effective), 1):
            part = [data[j] for j in order[start : start + effective]]
            record_step = update(model, params, opt, sched, part, tok.pad_token_id, micro)
            updates.append(dict(step=(epoch - 1) * steps + i, **record_step))
            if i == 1 or i % 25 == 0 or i == steps:
                print(
                    f"[{key}] {i}/{steps} · loss {record_step['loss']:.4f} · 최대 {gib('max_memory_allocated'):.2f} GiB",
                    flush=True,
                )
        secs = tick() - start_time
        peakbytes = int(torch.cuda.max_memory_allocated(DEVICE)) if DEVICE.type == "cuda" else 0
        require(
            sched.last_epoch == epoch * steps and sum(x["samples"] for x in updates) == len(train),
            "학습 스텝 누락",
        )
        target_n = sum(x["target_tokens"] for x in updates)
        result = dict(
            name=key,
            method=cfg["method"],
            seed=cfg["seed"],
            epoch=epoch,
            micro_batch=micro,
            accumulation=cfg["accum"],
            effective_batch=effective,
            gc=cfg["gc"],
            max_lr=cfg["lr"],
            index_order_sha256=digest(order),
            optimizer_steps=steps,
            total_steps=epoch * steps,
            samples=len(data),
            targets=target_n,
            train_seconds=round(secs, 3),
            train_loss=round(sum(x["loss"] * x["target_tokens"] for x in updates) / target_n, 8),
            train_peak_bytes=peakbytes,
            **meta,
            **peak("train"),
            updates=updates,
        )
        commit(model, opt, sched, runfolder, result, cfg)
        if peakbytes > 13 * GIB:
            print(
                "13GiB 초과 · 이 실행은 원인 분석에 사용할 수 있습니다. 제약을 지킨 후보와 구분하세요."
            )
        evaluate(key, model, tok, val, api, valid, result)
    return run_table(name)


def run_table(name):
    cfg = read(OUT / "configs" / f"{name}.json")["config"]
    names = [f"{name}_e{i}" for i in range(1, cfg["epochs"] + 1)]
    peak_bytes = max(read(train_file(k))["train_peak_bytes"] for k in names)
    result = []
    for k in names:
        m = read(score_file(k))
        result.append(dict(**m, run_peak_bytes=peak_bytes))
    print(
        f"{name} 전체 학습 최대 할당 {peak_bytes / GIB:.3f} GiB · 13GiB 제한 {'충족' if peak_bytes <= 13 * GIB else '초과'}"
    )
    for item in result:
        print(describe(item), "· 검증 Loss", item["val_loss"])
    save(OUT / "runs" / f"{name}.json", result)
    return result


def checkpoint_path(item):
    name = item["name"]
    run = name.rsplit("_e", 1)[0]
    return CK / run / ("weights_" + str(item["epoch"]) + ".pt")


def attach_entry(item):
    name = item["name"]
    run = name.rsplit("_e", 1)[0]
    cfg = read(OUT / "configs" / f"{run}.json")["config"]
    path = checkpoint_path(item)
    meta = read(train_file(name))
    require(
        path.is_file() and sha(path) == meta["weight_sha"], "선택한 체크포인트 무결성 검증 실패"
    )
    return dict(
        name=name,
        epoch=item["epoch"],
        version=stamp(),
        config=cfg,
        weights_sha256=meta["weight_sha"],
        validation_sha256=sha(score_file(name)),
        measured_peak_gib=item["run_peak_bytes"] / GIB,
    )


def restore_for_test(entry, loader):
    folder = snapshot(False)
    cfg = entry["config"]
    seed_all(cfg["seed"])
    model, _ = model_for(folder, cfg)
    loader(model, checkpoint_path(entry))
    model.eval()
    return model, tokenizer(folder)
