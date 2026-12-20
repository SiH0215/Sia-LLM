# 실행 환경

## 로컬 대화

Windows PowerShell에서 Python 환경과 의존성을 준비하고 Gemma GGUF를 다운로드합니다.

```powershell
python -m pip install -r requirements.txt
python gemma/download.py
```

| 파일 | 배치 경로 |
|---|---|
| llama.cpp 서버 실행기와 동봉 DLL | `.cache/llama.cpp-b12977/` |
| Gemma 4 12B IT QAT Q4_0 GGUF | `gemma/models/gemma-4-12B-it-qat-q4_0-gguf/` |
| GGUF로 변환된 시아 LoRA 어댑터 | `gemma/sia-curated-50-lora/adapter.gguf` |

서버는 루프백 주소 `127.0.0.1`에 바인딩됩니다. 실행기의 기본 설정은 Vulkan 장치 `Vulkan1`입니다. 장치 이름을 맞추려면 [gemma.py](../sia_module/gemma.py)를 확인하세요.

사용자 관련 장기 기억과 과거 대화 검색을 쓰려면 로컬 임베딩 스냅샷을 준비합니다.

```powershell
python -c "from huggingface_hub import snapshot_download; snapshot_download('intfloat/multilingual-e5-small', cache_dir='.cache/embeddings')"
python el_sia.py
```

| 실행 명령 | 동작 |
|---|---|
| `python el_sia.py` | 기본 Gemma와 장기 기억, 관계 지표를 사용하는 텍스트 대화 |
| `python el_sia.py --lora` | 준비된 시아 LoRA GGUF까지 적용한 대화 |
| `python el_sia.py --no-memory` | 장기 기억과 관계 분석을 끈 대화 |
| `python el_sia.py --thoughts` | 모델을 띄우지 않고 시아의 생각 변화 이력 조회 |

입력창에서 `reset`은 현재 문맥을 초기화하고 `exit`는 세션을 종료합니다. 대화 원문과 상태가 담긴 `memory_DB/`는 실행 중 로컬에 생성됩니다.

## 학습

CUDA와 BF16을 지원하는 GPU, 해당 GPU에 맞는 CUDA 지원 PyTorch 환경이 필요합니다. 학습 스크립트는 PEFT 어댑터를 저장하며 llama.cpp에서 적용할 때는 별도로 준비한 GGUF 어댑터를 사용합니다.

```powershell
python gemma/train.py --check-data
python gemma/train.py --output-dir gemma/sia-curated-50-lora
```

## 테스트

```powershell
python -m unittest discover -s tests
```

테스트는 기분 변화, 과거 대화 처리, 기억 복구, 시간 문맥 등 Python 로직을 확인합니다.
