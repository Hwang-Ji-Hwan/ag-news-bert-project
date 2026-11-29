# 실행 환경 기록

이 문서는 프로젝트를 실제로 실행한 컴퓨터의 환경을 기록합니다. 현재 값 중 임시 작업공간에서 확인한 항목과 사용자 PC에서 다시 확인할 항목을 구분했습니다.

## 프로젝트 실행 컴퓨터

| 항목 | 기록 |
|---|---|
| 기록일 | 2026-11-29 |
| 운영체제 | 실제 학습 컴퓨터에서 확인 후 기입 |
| Python | 실제 학습 컴퓨터에서 확인 후 기입 |
| PyTorch | 설치 후 버전 기입 |
| Transformers | 설치 후 버전 기입 |
| CUDA | `torch.cuda.is_available()` 및 `torch.version.cuda`로 확인 |
| GPU | `torch.cuda.get_device_name(0)`로 확인 |
| CPU / 메모리 | 실제 학습 컴퓨터에서 확인 후 기입 |

## 현재 임시 작업공간에서 확인된 값

아래는 프로젝트 코드 실행 PC의 사양이 아니라, 폴더를 만든 임시 Linux 작업공간의 값입니다.

| 항목 | 값 |
|---|---|
| 운영체제 | Linux x86_64 |
| Python | 3.12.14 |
| PyTorch | 미설치 |
| Transformers / Datasets | 미설치 |
| CUDA / GPU | 이 작업공간에서 사용 불가 |
| NumPy | 2.3.5 |
| pandas | 2.2.3 |
| scikit-learn | 1.8.0 |

## 사용자 PC 참고 정보

이전 대화에서 보고한 PC 사양은 Intel Core i5-13400F, RAM 32GB, NVIDIA RTX 4060 Ti입니다. 실제 프로젝트 실행 시 운영체제, GPU 메모리 용량, NVIDIA 드라이버, CUDA 및 패키지 버전을 확인해 위 표를 갱신하세요.
