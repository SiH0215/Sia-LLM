
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download

REPO_ID = "google/gemma-4-12B-it-qat-q4_0-gguf"

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models" / "gemma-4-12B-it-qat-q4_0-gguf"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

api = HfApi()

files = api.list_repo_files(REPO_ID)

model_files = [
    f for f in files
    if f.lower().endswith(".gguf")
    and "mmproj" not in f.lower()
    and "q4_0" in f.lower()
]

if not model_files:
    raise RuntimeError("Q4_0 GGUF 모델 파일을 찾지 못했습니다.")

print("모델 다운로드 시작")

for filename in model_files:
    path = hf_hub_download(
        repo_id=REPO_ID,
        filename=filename,
        local_dir=MODEL_DIR
    )

    print(f"다운로드 완료: {path}")

print("모든 다운로드 완료")
