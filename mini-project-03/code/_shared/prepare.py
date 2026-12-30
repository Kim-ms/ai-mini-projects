"""수업용 독립 환경과 Jupyter 커널 준비."""

import os, re, shutil, subprocess, sys
from plan import ENGINE, OUT, ROOT, WORK, stamp, require, save, write, load
import mini3_checks as check


def call(args):
    return subprocess.run([str(x) for x in args], cwd=ROOT).returncode


def worker(exe, job):
    # Hub 조회를 위한 프로세스와 실제 GPU 작업을 분리한다.
    env = dict(os.environ, USE_HUB_KERNELS="0", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    return subprocess.run(
        [str(exe), "-c", "import mini3_tools as t; t.environment()"], cwd=ROOT, env=env, check=False
    ).returncode


def checked(args, title):
    code = call(args)
    if code:
        raise RuntimeError(f"{title} 실패 (종료 코드 {code})")


def output(args):
    try:
        result = subprocess.run(
            args, cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=60
        )
        return result.stdout.strip() if result.returncode == 0 else ""
    except (OSError, subprocess.TimeoutExpired):
        return ""


def choose_python():
    for exe in dict.fromkeys(
        [
            sys.executable,
            *[shutil.which(x) for x in ("python3.12", "python3.11", "python3.13", "python3")],
        ]
    ):
        if (
            exe
            and output(
                [
                    exe,
                    "-c",
                    "import sys;print(3==sys.version_info.major and 11<=sys.version_info.minor<=13)",
                ]
            )
            == "True"
        ):
            return exe
    # 오래된 기본 Python은 별도 경로에 설치한 uv로 3.12를 준비한다.
    tools = WORK / "bootstrap"
    uv = shutil.which("uv")
    if not uv:
        checked([sys.executable, "-m", "pip", "install", "--target", tools, "uv"], "보조 도구 설치")
        uv = tools / "bin" / "uv"
    os.environ["UV_PYTHON_INSTALL_DIR"] = str(WORK / "python")
    checked([uv, "python", "install", "3.12", "--no-bin"], "Python 3.12 설치")
    path = output([uv, "python", "find", "3.12"])
    require(path, "Python 3.11~3.13 실행 파일을 찾지 못했습니다.")
    return path


def usable_torch(py):
    script = (
        "import torch as t, importlib.metadata as md; v=tuple(map(int,t.__version__.split('.')[:2])); "
        "assert (2,8)<=v<(3,0) and t.cuda.is_available() and t.cuda.is_bf16_supported(); "
        "x=t.eye(16,dtype=t.bfloat16,device='cuda'); assert t.equal(x@x,x); print(md.version('torch'))"
    )
    return output([py, "-c", script])


def prepare():
    py = choose_python()
    ver = output([py, "-c", "import sys; print(sys.version.split()[0])"])
    print(
        "Python",
        ver,
        "· 디스크 여유 %.1f GiB" % (shutil.disk_usage(ROOT).free / 1024**3),
        flush=True,
    )
    smi = output(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"]
    )
    gpu_torch = usable_torch(py)
    save(OUT / "host.json", dict(python=ver, gpu=smi, system_torch=gpu_torch or None))
    if not smi and not gpu_torch:
        raise RuntimeError("GPU를 찾지 못했습니다. NVIDIA GPU가 연결된 Linux VM인지 확인하세요.")
    print(smi)
    # PyTorch는 GPU까지 확인된 버전만 재사용한다. 나머지는 현재 프로젝트 전용 가상환경에 설치한다.
    driver = re.search(r",\s*(\d+)\.", smi)
    major = int(driver.group(1)) if driver else 0
    fallback = "2.15.0" if major >= 580 else "2.8.0"
    for isolated in [False, True] if gpu_torch else [True]:
        folder = ROOT / (".venv" if isolated else ".venv_gpu")
        exe = folder / "bin" / "python"
        pin = fallback if isolated else gpu_torch
        marker = folder / ".configured"
        tag = stamp() + "/" + pin + "/" + ver
        if not exe.exists() or not (folder / "bin" / "pip").exists():
            args = [py, "-m", "venv"]
            if not isolated:
                args.append("--system-site-packages")
            if call(args + [folder]):
                # 일부 Ubuntu 이미지에서는 ensurepip가 별도 패키지다.
                tools = WORK / "venv_bootstrap"
                checked(
                    [py, "-m", "pip", "install", "--target", tools, "virtualenv"], "virtualenv 설치"
                )
                subprocess.run(
                    [
                        py,
                        "-m",
                        "virtualenv",
                        *([] if isolated else ["--system-site-packages"]),
                        str(folder),
                    ],
                    env=dict(os.environ, PYTHONPATH=str(tools)),
                    check=True,
                )

        if not marker.is_file() or marker.read_text() != tag:
            print(
                ("전용 환경에 PyTorch 설치 " if isolated else "VM의 GPU용 PyTorch 재사용 ") + pin,
                flush=True,
            )
            args = [
                exe,
                "-m",
                "pip",
                "install",
                "--timeout",
                "180",
                "--retries",
                "4",
                "--no-cache-dir",
                "--progress-bar",
                "off",
                "-r",
                ENGINE / "requirements.txt",
                "torch==" + pin,
            ]
            if call(args):
                if not isolated:
                    print("기존 환경과 의존성이 맞지 않아 전용 환경에서 재시도합니다.")
                    continue
                raise RuntimeError("패키지 설치 실패. results/setup.log를 확인하세요.")
        if worker(exe, "env") == 0:
            write(marker, tag)
            return exe
        if not isolated:
            print("기존 환경 검사에 실패했습니다. 전용 환경에서 재시도합니다.")
    raise RuntimeError("GPU 또는 패키지 점검에 실패했습니다.")


def main():
    flags = set(sys.argv[1:])
    require(
        flags <= {"--check-only", "--teacher", "--restore", "--completion"},
        "bash setup.sh [--check-only] [--restore] [--teacher] [--completion]",
    )
    p, v = load("candidates"), load("val")
    check.data(p, v)
    require(
        [r["id"] for r in load("teacher_val")] == [r["id"] for r in v], "교사 검증 응답 확인 필요"
    )
    print("학습 후보, 검증 문항, 교사 응답 확인 완료")
    from plan import DATA, CHECKSUMS, sha, BOOK, DOCS

    require(
        BOOK.is_file()
        and all(
            (DOCS / n).is_file()
            for n in ("01_slm_data_analysis.md", "01_slm_model_analysis.md", "ADR.md")
        ),
        "노트북 또는 문서 양식이 없습니다.",
    )
    require(sha(DATA / "test.zip") == CHECKSUMS["test"], "독립 테스트 파일을 확인하세요.")
    if "--check-only" in flags:
        return
    if "--restore" in flags:
        from report import restore

        restore()
    WORK.mkdir(exist_ok=True, parents=True)
    exe = prepare()
    if call([exe, "-c", "import ipykernel"]):
        checked(
            [exe, "-m", "pip", "install", "--no-cache-dir", "ipykernel>=6.29,<8"],
            "Jupyter 커널 설치",
        )
    checked(
        [
            exe,
            "-m",
            "ipykernel",
            "install",
            "--user",
            "--name",
            "mini-project-03",
            "--display-name",
            "Mini Project 03",
        ],
        "커널 등록",
    )
    checked([exe, "-u", ENGINE / "assets.py", "student"], "0.5B 로컬 준비")
    if "--teacher" in flags:
        checked([exe, "-u", ENGINE / "assets.py", "teacher"], "선택 과제용 7B 준비")
    env = dict(os.environ, USE_HUB_KERNELS="0", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    subprocess.run(
        [
            str(exe),
            "-c",
            "import mini3_tools as t; import practice; from peft import LoraConfig; import bitsandbytes; tok=t.tokenizer(t.snapshot(False));print('토크나이저 준비 완료')",
        ],
        cwd=ROOT,
        env=env,
        check=True,
    )
    print("준비 완료 ·", BOOK.relative_to(ROOT), "에서 Mini Project 03 커널을 선택하세요.")


if __name__ == "__main__":
    main()
