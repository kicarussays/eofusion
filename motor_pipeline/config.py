"""
MOTOR Pipeline Configuration
전체 파이프라인에서 사용하는 경로/상수를 한 곳에서 관리합니다.
각 스크립트는 이 파일을 import해서 사용합니다.
"""
import os
from pathlib import Path

# =========================================================
# 기본 경로 설정 (환경에 맞게 수정하세요)
# =========================================================
BASE_DIR = Path(os.environ.get("MOTOR_BASE_DIR", "/remote/home/jmkim96/"))

# OMOP CDM 데이터가 위치한 경로 (CSV 또는 parquet 파일들이 들어있는 폴더)
# 예: person.csv, visit_occurrence.csv, condition_occurrence.csv, ...
OMOP_SOURCE_DIR = Path(os.environ.get("OMOP_SOURCE_DIR", "/remote/home/jmkim96/data/omop_deid"))

# MEDS 변환 결과 저장 경로
MEDS_RAW_DIR = BASE_DIR / "data" / "meds_raw"      # meds_etl_omop 직접 결과
MEDS_DIR     = BASE_DIR / "data" / "meds"          # (Stanford fixer 등 적용 후) 최종 MEDS

# Ontology 저장 경로 (Athena에서 다운받은 OMOP vocab을 넣거나, MEDS metadata 사용)
# https://athena.ohdsi.org/ 에서 다운로드 가능
ATHENA_DOWNLOAD_DIR = BASE_DIR / "data" / "athena"
ONTOLOGY_PATH       = BASE_DIR / "data" / "ontology.pkl"

# 라벨(Task) 저장 경로
LABELS_DIR = BASE_DIR / "output" / "labels"

# 사전학습된 MOTOR 모델 (HuggingFace)
MOTOR_MODEL_NAME = "StanfordShahLab/motor-t-base"
MOTOR_LOCAL_DIR  = BASE_DIR / "models" / "motor-t-base"

# 생성된 feature/embedding 저장 경로
FEATURES_DIR = BASE_DIR / "output" / "features"

# =========================================================
# 하이퍼파라미터
# =========================================================
# 각 환자 representation을 뽑을 시점(prediction time) 기준 정의
NUM_PROC = 4         # 병렬 프로세스 수

# =========================================================
# 디렉터리 생성
# =========================================================
for d in [MEDS_RAW_DIR, MEDS_DIR, ATHENA_DOWNLOAD_DIR, LABELS_DIR,
          MOTOR_LOCAL_DIR, FEATURES_DIR]:
    d.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    # config 확인용
    print("=" * 60)
    print("MOTOR Pipeline Configuration")
    print("=" * 60)
    print(f"BASE_DIR:         {BASE_DIR}")
    print(f"OMOP_SOURCE_DIR:  {OMOP_SOURCE_DIR}  (exists: {OMOP_SOURCE_DIR.exists()})")
    print(f"MEDS_DIR:         {MEDS_DIR}         (exists: {MEDS_DIR.exists()})")
    print(f"ONTOLOGY_PATH:    {ONTOLOGY_PATH}    (exists: {ONTOLOGY_PATH.exists()})")
    print(f"MOTOR_MODEL_NAME: {MOTOR_MODEL_NAME}")
    print(f"FEATURES_DIR:     {FEATURES_DIR}")