# 실행 환경

## 1. 모델과 실행 파일 준비

Windows PowerShell로 저장소 폴더를 열고, 필요한 Python 패키지와 Gemma 모델을 받습니다.

```powershell
python -m pip install -r requirements.txt
python gemma/download.py
```

| 파일 | 넣을 위치 |
|---|---|
| llama.cpp 서버 실행기와 동봉 DLL | `.cache/llama.cpp-b12977/` |
| Gemma 4 12B IT QAT Q4_0 GGUF | `gemma/models/gemma-4-12B-it-qat-q4_0-gguf/` |
| 선택 사항 · GGUF로 변환한 시아 LoRA 어댑터 | `gemma/sia-curated-50-lora/adapter.gguf` |

모델 서버는 PC 내부 주소 `127.0.0.1`에서 실행됩니다. 기본 GPU 설정은 `Vulkan1`입니다. 다른 장치를 쓰려면 `--device` 값을 바꿉니다. [gemma.py](../sia_module/gemma.py)

## 2. 대화 시작

임베딩 모델을 받기 전에 답변 생성부터 확인하려면 `python el_sia.py --no-memory`를 실행합니다. 이때도 대화 원문과 기분은 SQLite에 저장됩니다.

장기 기억과 과거 대화 검색을 쓰려면 임베딩 모델도 받은 뒤 시아를 실행합니다.

```powershell
python -c "from huggingface_hub import snapshot_download; snapshot_download('intfloat/multilingual-e5-small', cache_dir='.cache/embeddings')"
python el_sia.py
```

| 실행 명령 | 동작 |
|---|---|
| `python el_sia.py` | 기본 Gemma로 대화. 장기 기억과 관계지표 사용 |
| `python el_sia.py --lora` | 시아의 말투를 학습한 LoRA 어댑터를 적용해 대화 |
| `python el_sia.py --no-memory` | 장기 기억과 관계 분석을 끈 대화 |
| `python el_sia.py --thoughts` | 모델 실행 없이 시아가 전에 어떤 생각을 했는지 조회 |

대화 중에 `reset`을 입력하면 현재 세션에서 참고하던 대화 내용을 비웁니다. `exit`를 입력하면 세션을 끝냅니다. 대화 원문과 상태는 PC의 `memory_DB/` 폴더에 저장됩니다.

## 3. LoRA 어댑터 학습

학습에는 CUDA와 BF16을 지원하는 GPU와 CUDA용 PyTorch가 필요합니다. 학습 결과는 PEFT 어댑터로 저장됩니다. llama.cpp에 적용하려면 어댑터를 GGUF로 변환해 위 표의 위치에 둡니다.

```powershell
python gemma/train.py --check-data
python gemma/train.py --output-dir gemma/sia-curated-50-lora
```

## 4. 테스트

```powershell
python -m unittest discover -s tests
```

기분지표 갱신, 과거 대화 검색, 기억 복구, 시간대별 응답 규칙을 확인하는 테스트입니다.
