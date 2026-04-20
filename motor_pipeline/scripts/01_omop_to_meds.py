"""
Step 1: OMOP CDM → MEDS 포맷 변환
================================
FEMR/MOTOR는 OMOP 원본 테이블을 직접 사용하지 않고, MEDS(Medical Event Data Standard) 포맷을 사용합니다.
이 스크립트는 `meds_etl_omop` CLI를 호출해 OMOP → MEDS 변환을 수행합니다.

사전 준비:
  1) OMOP 테이블들 (person, visit_occurrence, condition_occurrence, drug_exposure,
     procedure_occurrence, measurement, observation, death, concept ...)을
     CSV 또는 parquet로 한 디렉터리에 모아둔다.
  2) 그 경로를 config.OMOP_SOURCE_DIR 에 설정.

주의:
  - meds-etl은 반드시 0.3.x (MEDS v3) 버전이어야 합니다.
  - Stanford STARR-OMOP이라면 `femr_stanford_omop_fixer` 를 추가로 돌립니다.

실행:
    python scripts/01_omop_to_meds.py
    # 또는 Stanford STARR-OMOP이면:
    python scripts/01_omop_to_meds.py --stanford
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

# config import를 위해 상위 폴더 경로 추가
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config


def run(cmd):
    """커맨드 실행 + 실시간 로그"""
    print(f"\n$ {' '.join(str(c) for c in cmd)}")
    result = subprocess.run(cmd)
    if result.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {result.returncode}")


def check_omop_source():
    """OMOP 소스 디렉터리에 필수 파일이 있는지 가볍게 확인"""
    src = config.OMOP_SOURCE_DIR
    if not src.exists():
        raise FileNotFoundError(
            f"OMOP source dir not found: {src}\n"
            f"=> config.py의 OMOP_SOURCE_DIR을 맞게 설정하거나, "
            f"환경변수 OMOP_SOURCE_DIR을 지정하세요."
        )
    # 대소문자/확장자 다양성 고려 — 'person' 또는 'Person' 등을 찾습니다.
    files = [p.name.lower() for p in src.rglob("*") if p.is_file()]
    has_person = any("person" in f for f in files)
    has_concept = any("concept" in f for f in files)
    print(f"OMOP source dir : {src}")
    print(f"  - person.* found : {has_person}")
    print(f"  - concept.* found: {has_concept}")
    if not has_person:
        print("  [WARN] person 테이블이 안 보입니다. 폴더를 확인하세요.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stanford", action="store_true",
        help="Stanford STARR-OMOP 데이터라면 femr_stanford_omop_fixer를 추가 실행",
    )
    parser.add_argument(
        "--num-proc", type=int, default=config.NUM_PROC,
        help="meds_etl_omop 병렬 프로세스 수",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="기존 MEDS 출력 폴더가 있어도 덮어씀",
    )
    args = parser.parse_args()

    check_omop_source()

    meds_raw = config.MEDS_RAW_DIR
    meds_out = config.MEDS_DIR

    if meds_raw.exists() and any(meds_raw.iterdir()):
        if args.force:
            print(f"[--force] removing {meds_raw}")
            shutil.rmtree(meds_raw)
            meds_raw.mkdir(parents=True)
        else:
            print(f"[skip] {meds_raw} already has contents. Use --force to redo.")

    # ==========================================================
    # 1) OMOP -> MEDS (raw)
    # ==========================================================
    if not any(meds_raw.iterdir()):
        run([
            "meds_etl_omop",
            str(config.OMOP_SOURCE_DIR),
            str(meds_raw),
            "--num_proc", str(args.num_proc),
        ])

    # ==========================================================
    # 2) (옵션) Stanford fixer OR simple copy
    # ==========================================================
    if args.stanford:
        if meds_out.exists() and any(meds_out.iterdir()):
            if args.force:
                shutil.rmtree(meds_out); meds_out.mkdir(parents=True)
            else:
                print(f"[skip] {meds_out} already has contents. Use --force to redo.")
                return
        run(["femr_stanford_omop_fixer", str(meds_raw), str(meds_out)])
    else:
        # STARR-OMOP이 아니면 raw 결과를 그대로 최종으로 사용
        if meds_out.resolve() != meds_raw.resolve():
            if meds_out.exists():
                shutil.rmtree(meds_out)
            shutil.copytree(meds_raw, meds_out)

    print("\n" + "=" * 60)
    print(f"DONE. MEDS output: {meds_out}")
    print("=" * 60)
    # 내용물 간단 출력
    for p in sorted(meds_out.rglob("*"))[:20]:
        print(" ", p.relative_to(meds_out))


if __name__ == "__main__":
    main()