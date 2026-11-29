# AG News BERT 입력 길이 실험

AG News 뉴스 분류에서 BERT의 최대 입력 길이(32, 64, 128토큰)에 따른 분류 성능과 학습 시간을 비교하는 프로젝트입니다.

## 실험 구성

- 데이터셋: AG News
- 학습/검증 데이터: 학습 20,000건, 검증 4,000건으로 층화 분할
- 최종 평가 데이터: 공식 테스트 분할
- 기준 모델: TF-IDF + 로지스틱 회귀
- 제안 모델: `bert-base-uncased`를 최대 길이 32, 64, 128로 각각 미세 조정
- 주요 지표: Macro-F1
- 보조 지표: Accuracy, 에폭별 학습 시간
- 상세 설정: `config/experiment.yaml`

## 폴더 구성

```text
config/          실험 설정
 data/raw/       원본 데이터 (Git 제외)
 data/processed/ 전처리 데이터 (Git 제외)
 src/            학습 및 평가 코드
 results/        결과 표와 그래프
 logs/           학습 로그
 checkpoints/    모델 체크포인트 (Git 제외)
```

## 환경 설정

사용할 컴퓨터의 Python과 CUDA 환경을 먼저 확인하세요. PyTorch는 CUDA 지원 여부에 따라 설치 명령이 달라질 수 있으므로, `requirements.txt`의 일반 패키지를 설치하기 전에 해당 컴퓨터에 맞는 PyTorch 설치 방법을 확인해야 합니다.

가상환경 예시

```bash
python -m venv .venv
```

Windows PowerShell에서 활성화

```powershell
.venv\Scripts\Activate.ps1
```

Linux 또는 macOS에서 활성화

```bash
source .venv/bin/activate
```

일반 패키지 설치

```bash
python -m pip install -r requirements.txt
```

실제 Python, PyTorch, CUDA, GPU 버전은 실행하는 컴퓨터에서 확인해 `ENVIRONMENT.md`에 기록하세요.
