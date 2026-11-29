# AG News 텍스트 분류 참고 논문 요약·번역

이 문서는 제출한 계획서의 참고문헌 세 편을 바탕으로 작성했다. 각 논문의 초록과 연구에 직접 필요한 부분을 한국어로 의역하고, 연구 질문·방법·결과·프로젝트 적용점을 정리했다. 원문 전체의 문장별 직역본은 포함하지 않는다.

## 한눈에 보기

| 논문 | 프로젝트에서의 역할 | 직접적인 관련성 |
|---|---|---|
| Devlin et al. (2019), BERT | 제안 모델의 구조와 미세 조정 근거 | BERT 분류 구조와 입력 길이에 따른 계산량 해석 |
| Zhang et al. (2015), Character-level CNNs | AG News 데이터와 전통적·신경망 비교 결과의 출처 | 데이터 구성 및 TF-IDF n-gram 기준점 |
| Joulin et al. (2017), fastText | 빠르고 강한 어휘 기반 분류기 참고 | 효율적 기준 모델의 필요성, 다만 계획서의 TF-IDF+Logistic Regression과는 다른 모델 |

---

## 1. BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding

**서지 정보:** Jacob Devlin, Ming-Wei Chang, Kenton Lee, Kristina Toutanova. NAACL-HLT 2019, pp. 4171–4186. DOI: `10.18653/v1/N19-1423`.

**원문:** [ACL Anthology 논문 페이지 및 PDF](https://aclanthology.org/N19-1423/) · [arXiv HTML/PDF](https://arxiv.org/abs/1810.04805)

### 초록의 한국어 요약 번역(의역)

BERT는 트랜스포머 인코더를 이용해 문맥의 왼쪽과 오른쪽 정보를 함께 학습하는 언어 표현 모델이다. 사전학습된 모델에 작업별 출력층을 추가하고 전체 모델을 미세 조정하면, 질문 응답이나 문장 관계 판단 등 여러 자연어 처리 문제에 적용할 수 있다. 논문은 당시 11개 과제에서 기존 최고 성능을 갱신했다고 보고한다.

### 핵심 내용

1. **양방향 문맥 사전학습:** 입력 토큰 일부를 가리는 마스크 언어 모델(MLM) 목표로, 가려진 토큰을 양쪽 문맥에서 예측하도록 학습한다.
2. **입력 표현:** 토큰 임베딩, 문장 구분 임베딩, 위치 임베딩을 더해 입력을 구성한다. `[CLS]`를 시퀀스 앞에 두고, 분류에서는 해당 위치의 최종 은닉 표현을 문장 전체 표현으로 사용한다.
3. **미세 조정:** 사전학습 파라미터를 초기값으로 삼아 작업 데이터로 BERT 전체와 분류층을 함께 학습한다. 분류 문제에서는 `[CLS]` 표현에 선형 출력층을 연결한다.
4. **시퀀스 길이와 비용:** 논문은 사전학습의 최대 입력을 512 토큰으로 두고, 대부분의 사전학습 단계를 길이 128로 수행한 뒤 일부를 512로 수행했다. 셀프 어텐션의 연산량은 길이에 대해 대략 제곱으로 증가하므로 긴 입력은 계산 비용이 커진다.

분류층은 개념적으로 다음처럼 쓸 수 있다.

$$
\mathbf{p}=\operatorname{softmax}(W\mathbf{h}_{[CLS]}+\mathbf{b})
$$

여기서 $\mathbf{h}_{[CLS]}$는 `[CLS]` 위치의 최종 표현이고, $W,\mathbf{b}$는 네 주제 클래스를 예측하는 출력층의 파라미터다.

### 프로젝트에 어떻게 쓰이는가

- `bert-base-uncased`를 네 클래스 분류에 적용하는 구조적 근거로 사용한다.
- 최대 길이 32, 64, 128을 비교할 때, 긴 입력이 더 많은 문맥을 보존할 수 있지만 어텐션 연산과 메모리 비용도 증가한다는 해석 근거를 제공한다.
- 이 논문 자체는 AG News에서 32/64/128 길이를 통제 비교한 연구가 아니다. 따라서 프로젝트의 핵심 기여는 BERT 논문 결과를 재현하는 것이 아니라, 동일한 데이터·학습 조건에서 입력 길이 효과를 측정하는 데 있다.

### 읽을 때 볼 곳

- §3.1: MLM과 다음 문장 예측 사전학습
- §3.2: 분류 문제에서 `[CLS]` 표현과 출력층 사용
- Appendix A.2–A.3: 최대 입력 길이와 미세 조정 설정

---

## 2. Character-level Convolutional Networks for Text Classification

**서지 정보:** Xiang Zhang, Junbo Zhao, Yann LeCun. *Advances in Neural Information Processing Systems 28 (NIPS 2015)*, pp. 649–657.

**원문:** [NeurIPS 논문 페이지](https://papers.nips.cc/paper/5782-character-level-convolutional-networks-for-text-classification) · [arXiv](https://arxiv.org/abs/1509.01626)

### 초록의 한국어 요약 번역(의역)

이 연구는 텍스트를 단어가 아닌 문자 수준 입력으로 보고 1차원 합성곱 신경망으로 분류하는 방법을 실험한다. 저자들은 여러 대규모 데이터셋에서 문자 CNN을 전통적 BoW·n-gram·TF-IDF 모델 및 단어 기반 CNN·RNN과 비교한다. 문자 CNN은 일부 조건에서 경쟁력 있는 결과를 보였으며, 그 성능은 데이터 규모와 텍스트 정제 정도 등에 영향을 받는다.

### 핵심 내용

1. **문자 수준 분류:** 문장을 고정 길이 문자 시퀀스로 바꾸고, 문자별 원-핫 표현에 1차원 합성곱·최대 풀링을 적용한다. 단어 분리나 단어 임베딩을 사용하지 않는 접근이다.
2. **AG News 구성:** 원시 AG 뉴스 코퍼스에서 가장 큰 네 범주를 골라 제목과 설명을 사용했다. 논문 실험 데이터는 클래스별 학습 30,000건·테스트 1,900건으로, 총 학습 120,000건·테스트 7,600건이다.
3. **비교 결과:** AG News에서 n-gram TF-IDF 기준 모델의 테스트 오류율은 7.64%로 보고됐다(정확도로 환산하면 92.36%). 이 값은 논문 당시의 데이터 구성·전처리·모델 설정에 따른 결과이며, 현재 프로젝트의 점수와 직접 같은 조건이라고 가정하면 안 된다.
4. **저자들의 해석:** 수십만 건 규모에서는 n-gram TF-IDF와 같은 전통적 방법도 강한 기준으로 남는다. 문자 CNN의 상대적 이점은 데이터 크기와 텍스트 특성에 따라 달라졌다.

### 프로젝트에 어떻게 쓰이는가

- AG News의 네 범주와 제목·설명 필드를 사용하는 데이터 구성의 출처로 인용한다.
- TF-IDF 계열 기준선이 타당한 비교 대상인 이유와 과거 결과를 설명할 때 참고한다.
- 계획서의 로지스틱 회귀 기준 모델과 논문의 분류기는 완전히 동일하지 않을 수 있으므로, 논문 점수는 참고값으로만 제시한다. 프로젝트에서 사용할 정확한 TF-IDF 설정과 분할로 기준 모델을 직접 다시 학습해야 한다.

### 읽을 때 볼 곳

- §2.2: 문자 입력 표현
- §3.1: 전통적 BoW·TF-IDF·n-gram 기준 모델
- §4: AG News 데이터 통계와 비교 결과
- §5: 데이터 규모에 따른 결과 해석

---

## 3. Bag of Tricks for Efficient Text Classification

**서지 정보:** Armand Joulin, Edouard Grave, Piotr Bojanowski, Tomas Mikolov. EACL 2017, Volume 2: Short Papers, pp. 427–431.

**원문:** [ACL Anthology 논문 페이지 및 PDF](https://aclanthology.org/E17-2068/) · [arXiv](https://arxiv.org/abs/1607.01759)

### 초록의 한국어 요약 번역(의역)

이 논문은 단순하면서도 학습과 추론이 빠른 텍스트 분류기 fastText를 제안한다. 단어 및 n-gram 특징의 임베딩을 평균해 문장 표현을 만들고 선형 분류기로 범주를 예측한다. 논문 실험에서 fastText는 여러 데이터셋에서 복잡한 신경망과 비슷한 정확도를 보이면서 훨씬 빠르게 학습·추론했다.

### 핵심 내용

1. **모델 구조:** 단어와 n-gram 특징을 임베딩하고 평균해 텍스트 표현을 만든 뒤, 선형 분류기와 소프트맥스로 클래스를 예측한다.
2. **단어 순서 정보:** 기본 BoW는 단어 순서를 잃는다. fastText는 단어 n-gram을 추가해 가까운 단어 순서 정보를 일부 반영한다.
3. **속도와 결과:** 논문은 AG News에서 fastText(은닉 차원 10, bigram 사용)의 정확도를 92.5%로 보고한다. 논문 설정에서 fastText는 빠르게 학습됐지만, 이 수치를 현재 실험과 직접 비교할 때는 데이터 전처리·분할과 평가 프로토콜 차이를 함께 밝혀야 한다.
4. **대규모 클래스 처리:** 클래스가 매우 많을 때 허프만 트리 기반 계층적 소프트맥스로 계산량을 줄이는 방법도 설명한다. 네 클래스인 AG News 실험에서는 이 기법이 핵심 병목은 아니다.

개념적 계산 흐름은 다음과 같다.

$$
\mathbf{z}=\frac{1}{|F|}\sum_{f\in F}\mathbf{e}_f,
\qquad
\mathbf{p}=\operatorname{softmax}(W\mathbf{z}+\mathbf{b})
$$

여기서 $F$는 문서의 단어 및 선택한 n-gram 특징 집합이고, $\mathbf{e}_f$는 각 특징의 임베딩이다.

### 프로젝트에 어떻게 쓰이는가

- 신경망 기준선 외에 빠른 어휘 기반 분류기가 유용한 비교점이라는 근거로 사용한다.
- 단, fastText와 계획서의 **TF-IDF + 로지스틱 회귀**는 서로 다른 모델이다. fastText 결과를 TF-IDF+Logistic Regression의 성능처럼 인용하지 않는다.
- 이 연구는 BERT 입력 길이를 32/64/128로 바꾸는 실험을 다루지 않는다. 따라서 실행 시간 대비 성능을 비교하는 프로젝트의 배경 및 경량 모델 사례로 제한해 인용한다.

### 읽을 때 볼 곳

- §2: 모델 구조, 계층적 소프트맥스, n-gram 특징
- §3.1: 데이터셋 비교와 AG News 결과
- §4: 속도와 정확도에 대한 저자들의 결론

---

## 세 논문을 프로젝트에 연결하는 방식

| 프로젝트 구성 | 주된 근거 | 보고서에서의 표현 |
|---|---|---|
| AG News 데이터와 전통 모델 맥락 | Zhang et al. (2015) | 데이터·과거 기준 결과의 출처로 인용하고, 현재 실험 점수와 구분한다. |
| BERT 네 클래스 분류 | Devlin et al. (2019) | 사전학습 후 `[CLS]` 표현과 분류층을 사용해 미세 조정한다. |
| 긴 입력의 계산 부담 | Devlin et al. (2019) | 길이 증가가 문맥 보존뿐 아니라 어텐션 계산량 증가도 가져온다고 설명한다. |
| 경량 텍스트 분류기 | Joulin et al. (2017) | 빠른 어휘 기반 분류기의 사례로 소개하되, TF-IDF+Logistic Regression과 구별한다. |
| 입력 길이 32/64/128의 직접 효과 | 본 프로젝트 실험 | 기존 세 논문에서 직접 결론을 가져오지 말고, 동일 조건 실험 결과로 답한다. |

## 참고문헌

1. Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. *Proceedings of NAACL-HLT 2019*, 4171–4186. https://doi.org/10.18653/v1/N19-1423
2. Zhang, X., Zhao, J., & LeCun, Y. (2015). Character-level Convolutional Networks for Text Classification. *Advances in Neural Information Processing Systems 28*, 649–657. https://papers.nips.cc/paper/5782-character-level-convolutional-networks-for-text-classification
3. Joulin, A., Grave, E., Bojanowski, P., & Mikolov, T. (2017). Bag of Tricks for Efficient Text Classification. *Proceedings of EACL 2017: Volume 2, Short Papers*, 427–431. https://doi.org/10.18653/v1/E17-2068
