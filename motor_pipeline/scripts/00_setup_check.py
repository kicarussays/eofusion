"""
Step 0: 환경/설치 확인
================================
가장 먼저 실행해서 필요한 패키지들이 설치되어 있는지 확인합니다.

실행:
    python scripts/00_setup_check.py

만약 패키지가 없다면:
    pip install femr==0.2.4 meds-etl==0.3.11 xformers torch transformers
    # (xformers는 CUDA 환경에서 설치. MacOS는 주의)

참고: femr는 MEDS v3 스키마를 사용하므로 meds-etl 0.3.x 버전을 설치해야 합니다.
"""
import sys
import importlib


REQUIRED = [
    # (패키지명, 설치커맨드 힌트)
    ("femr",         "pip install femr==0.2.4"),
    ("meds",         "pip install meds"),
    ("meds_reader",  "pip install meds_reader"),
    ("meds_etl",     "pip install meds-etl==0.3.11"),
    ("torch",        "pip install torch"),
    ("transformers", "pip install transformers"),
    ("datasets",     "pip install datasets"),
    ("polars",       "pip install polars"),
    ("pyarrow",      "pip install pyarrow"),
    ("numpy",        "pip install numpy"),
    ("pandas",       "pip install pandas"),
    ("sklearn",      "pip install scikit-learn"),
]

OPTIONAL = [
    ("xformers",     "pip install xformers  # GPU 있을 때 권장"),
]


def check(packages, label):
    print(f"\n[{label}]")
    missing = []
    for pkg, hint in packages:
        try:
            mod = importlib.import_module(pkg)
            ver = getattr(mod, "__version__", "?")
            print(f"  ✓ {pkg:<15s} {ver}")
        except Exception as e:
            print(f"  ✗ {pkg:<15s} NOT INSTALLED   ->  {hint}")
            missing.append(pkg)
    return missing


def main():
    print(f"Python: {sys.version}")

    missing_req = check(REQUIRED, "Required")
    missing_opt = check(OPTIONAL, "Optional")

    # CUDA / GPU 확인
    print("\n[GPU]")
    try:
        import torch
        if torch.cuda.is_available():
            n = torch.cuda.device_count()
            print(f"  ✓ CUDA available. {n} device(s).")
            for i in range(n):
                print(f"    - GPU {i}: {torch.cuda.get_device_name(i)}")
        else:
            print("  ! CUDA not available. MOTOR inference will run on CPU (slow).")
    except Exception as e:
        print(f"  ? torch not importable: {e}")

    print("\n" + "=" * 60)
    if missing_req:
        print(f"FAIL: {len(missing_req)} required package(s) missing: {missing_req}")
        sys.exit(1)
    else:
        print("OK: all required packages are installed.")
    print("=" * 60)


if __name__ == "__main__":
    main()