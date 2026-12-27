# QuarterFNO V3.2 · 앙상블을 직접 학습하는 구면 신경 연산자

QuarterFNO V3의 확률 예보 부분을 다시 만든 버전이다. 목표는 GenCast([Price 외 2024](https://arxiv.org/abs/2312.15796))를 그 논문의 평가 방법으로 넘는 것이다.

**현재 상태.** 코드는 실제로 실행했다. 테스트 55개가 모두 통과한다. 5.625° ERA5로 CPU에서 1,214회 갱신한 모형을, 같은 격자로 내린 GenCast의 실제 2020년 예보와 같은 사례, 같은 채점 코드로 비교했다. 측정은 아직 진행 중이다. 지금까지 끝난 비교에서는 어느 버전도 GenCast에 미치지 못했다(공정 CRPS가 평균 3.1배 이상). 같은 학습량에서 V3.2는 V3보다 평균 CRPS가 10.9% 낮고, 3일 이후에서 좋으며 하루 이내에서는 나쁘다. GPU에서는 실행하지 못했다. 가중치와 기상 자료는 저장소에 넣지 않았다.

## V3에서 바뀐 점

V3는 다음 상태의 평균과 표준편차를 내고, 학습이 끝난 뒤 모든 지역과 시각에 공통인 83×83 상관행렬 하나로 잡음을 더해 앙상블을 만들었다. 학습은 평균 경로 하나만 따라갔다. V3.2는 신경망이 잡음장을 입력으로 받아 멤버를 직접 만들고, 그 멤버들의 CRPS로 학습한다.

| 바뀐 점 | 이유 | 구현 |
|---|---|---|
| 출력이 평균·표준편차 대신 표본 하나다. 잡음장을 달리하면 다른 멤버가 된다 | 사후에 더하는 고정 상관 잡음은 흐름에 따라 달라지는 불확실성과 변수 사이의 물리적 관계를 담지 못한다 | [model.py](aerofno/v3/model.py) |
| 잡음은 구면 조화 공간에서 뽑은 등방성 가우스장 4개다. 상관 길이는 5000, 2500, 1250 km와 평탄 스펙트럼이다 | 위경도 격자 칸마다 독립으로 뽑은 잡음은 극 근처에서 지나치게 촘촘하다. GenCast가 확산 잡음에 쓴 방법이다 | [noise.py](aerofno/v3/noise.py) `SphereNoise` |
| 잡음이 예보 스텝 사이에 학습되는 시간 상관을 가진다 | 모형 오차는 12시간마다 새로 생기지 않고 며칠씩 이어진다. 서울대 DSBA의 DSSD 연산자를 예보 스텝 축에 적용했다 | [noise.py](aerofno/v3/noise.py) `Memory` |
| 학습 목표가 거의 공정한 앙상블 CRPS다(α = 0.95, 멤버 2개) | 가우스 가정 없이 실제 멤버의 분포를 채점한다. GenCast보다 낮은 CRPS를 보고한 [FGN](https://arxiv.org/abs/2506.10772)과 [AIFS-CRPS](https://arxiv.org/abs/2412.15832)가 확산 대신 쓰는 방식이다 | [scores.py](aerofno/v3/scores.py), [objective.py](aerofno/v3/objective.py) |
| 학습 중에도 멤버마다 자기 잡음과 자기 예측을 따라 롤아웃한다 | V3는 평균 경로로 학습하고 추론에서는 잡음이 섞인 상태를 넣어, 학습과 추론의 입력 분포가 달랐다 | [objective.py](aerofno/v3/objective.py) `rollout` |
| 2×2, 4×4칸 면적 평균의 CRPS를 손실에 더한다 | 격자 칸별 CRPS는 주변 분포만 본다. GenCast가 평가에 쓰는 공간 풀링 CRPS를 학습 항으로 옮겼다 | [objective.py](aerofno/v3/objective.py) `pool` |
| 물리 항이 제곱 벌점에서 진단량의 CRPS로 바뀌었다 | 멤버마다 제곱 벌점을 주면 멤버들이 평균으로 모여 퍼짐이 줄어든다 | [physics.py](aerofno/v3/physics.py) |
| 변수 가중치는 기압에 비례하고, 2 m 기온 1, 나머지 지표 변수 0.1이다. 오차는 12시간 변화량의 크기로 나눈다 | GenCast가 GraphCast에서 가져온 가중치와 잔차 정규화다 | [objective.py](aerofno/v3/objective.py) `channel_weights` |
| 정규화 기준선이 격자별 계절·일주기 기후값이다 | V3는 변수마다 전 지구 평균 하나를 썼다. 학습 전 기준 예보의 15일 2 m 기온 오차가 8.8 K에서 2.3 K로 줄었다 | [codec.py](aerofno/v3/codec.py) `fit_stats` |
| 신경망이 보정하는 첫 추정이 감쇠 지속에서, 자료에 맞춘 선형 전파자로 바뀌었다 | 신경망 없이도 12시간 오차가 500 hPa 지오포텐셜 37%, 해면기압 30% 줄어든다. KAIST OSI의 Koopman 논문이 쓰는 연산자 적합 절차를 따랐다 | [propagator.py](aerofno/v3/propagator.py) |
| MoE 라우터가 지역마다 따로 도는 계절 주기와 반구별 계절을 본다 | V3의 라우터는 지역 비율과 예보 시간만 보았다. 같은 지역이라도 계절에 따라 다른 전문가를 쓸 수 있다 | [experts.py](aerofno/v3/experts.py) `seasonal` |
| 학습 사례를 한 바퀴마다 새로 섞어 겹치지 않게 꺼낸다 | 매번 독립으로 뽑는 것보다 수렴률이 좋다. KAIST 윤철희 교수 연구실의 결과다 | [train.py](aerofno/v3/train.py) `reshuffled` |
| 학습률 예열과 코사인 감쇠 | V3는 학습률이 고정이었다. GenCast의 학습 설정과 같은 형태다 | [train.py](aerofno/v3/train.py) `schedule` |
| 선택형 SAM 단계. 반경은 학습률을 따라 줄어든다 | SAM은 포스텍 OPT, 반경 감쇠는 윤철희 교수 연구실의 결과를 따랐다. 기본값은 꺼 둔다 | [train.py](aerofno/v3/train.py) `update` |
| GenCast 방식 채점 도구 | V3에는 앙상블을 채점하는 코드가 없었다 | [scores.py](aerofno/v3/scores.py), [reference.py](aerofno/v3/reference.py), [evaluate.py](aerofno/v3/evaluate.py) |
| `TimeLinear`가 저랭크 보정을 가중치에 먼저 합친다 | 결과는 같고 행렬 곱이 세 번에서 한 번으로 준다 | [temporal.py](aerofno/v3/temporal.py) |

A·B·C·D 단계, 계층형 MoE, 구면 조화 연산자, 역추적 이류, 다중 시간 LoRA, 극점 처리, 자료 형식은 V3와 같다.

## 참고한 연구실 논문

[포스텍 OPT](https://opt.postech.ac.kr/publications.html), 서울대 DSBA([학회](https://dsba.snu.ac.kr/international-conference/), [학술지](https://dsba.snu.ac.kr/international-journal/)), [KAIST OSI](https://osi.kaist.ac.kr/publications/), [KAIST 윤철희 교수](https://chulheeyun.github.io/publication/)의 논문 목록을 읽고 다음과 같이 반영했다.

| 논문 | 연구실 | 판단 |
|---|---|---|
| Dynamical State-Space Diffusion for Spatiotemporal Prediction (Lee, Kim, Kang, ICLR 2027, [arXiv 2611.06652](https://arxiv.org/abs/2611.06652)) | 서울대 DSBA | **반영.** 감쇠 진동 모드의 안정한 상태공간 모형으로 시간 상관 잡음을 만드는 연산자를 가져왔다. 원 논문은 확산 과정의 프레임 축에 쓰고, 여기서는 앙상블 멤버를 만드는 잡음장의 예보 스텝 축에 쓴다 |
| Critical Influence of Overparameterization on Sharpness-aware Minimization (Shin, Lee 외, UAI 2025, [arXiv 2311.17539](https://arxiv.org/abs/2311.17539)) | 포스텍 OPT | **선택 옵션으로 반영.** `training.sharpness`가 양수이면 SAM 단계를 쓴다. 이 논문은 SAM의 이득이 과매개변수화될수록 커진다고 보고한다. 이 모형은 자료에 비해 매개변수가 적다 |
| SASSHA (Shin, Lee 외, ICML 2025, [arXiv 2502.18153](https://arxiv.org/abs/2502.18153)) | 포스텍 OPT | 보류. 롤아웃을 통과하는 헤시안 대각 추정이 필요해 비용이 크다. SAM의 효과를 먼저 확인한다 |
| Hardware-Native Joint Sparse-Quantization for Trillion-Scale Mixture-of-Experts (Lee, Lee, Alistarh, ICLR 2027, [arXiv 2610.02241](https://arxiv.org/abs/2610.02241)) | 포스텍 OPT | 보류. 순전파 시간의 약 63%가 MoE여서, 0.25° 추론 비용을 줄일 때의 후보다 |
| naPINN: Noise-Adaptive Physics-Informed Neural Networks (Kim, Kang, NeurIPS 2026 워크숍, [arXiv 2602.02547](https://arxiv.org/abs/2602.02547)) | 서울대 DSBA | 반영하지 않음. 큰 잔차의 가중치를 낮추는 신뢰도 게이트는 극한 현상의 가중치를 낮추고, CRPS가 적정 점수라는 성질을 깨뜨린다 |
| COMET (Park 외, NeurIPS 2026, [arXiv 2602.01635](https://arxiv.org/abs/2602.01635)) | 서울대 DSBA | 반영하지 않음. 시계열 이상 탐지용 코드북 방법이라 예보 손실에 쓸 자리가 없다 |
| Granularity Fusion Transformer (Park 외, Knowledge-Based Systems 2025) | 서울대 DSBA | 초록을 열람하지 못해 판단하지 않았다 |
| SGD with Shuffling: Optimal Rates Without Component Convexity and Large Epoch Requirements (Ahn, Yun, Sra, NeurIPS 2020), Tighter Lower Bounds for Shuffling SGD (Cha, Lee, Yun, ICML 2023) | KAIST 윤철희 | **반영.** 학습 사례를 복원 추출하던 것을 한 바퀴마다 새로 섞는 비복원 추출로 바꿨다. 여러 바퀴를 도는 긴 학습에서 수렴률이 좋다. CPU 측정에서는 한 바퀴도 돌지 않아 같은 사례의 반복만 없앤다 |
| Practical Sharpness-Aware Minimization Cannot Converge All the Way to Optima (Si, Yun, NeurIPS 2023) | KAIST 윤철희 | **반영.** 확률적 SAM은 반경이 고정이면 최적점의 근방까지만 수렴한다. `sharpness`를 최대 학습률에서의 반경으로 두고 학습률 일정에 비례해 줄인다 |
| AMUSE: Anytime Muon with Stable Gradient Evaluation (NeurIPS 2026), Schedule-Free Methods for Language Model Training (NeurIPS 2025), DASH: Warm-Starting Neural Network Training Without Loss of Plasticity (NeurIPS 2024) | KAIST 윤철희 | 보류. 옵티마이저 교체와 이어 학습 기법은 조정 실험이 따로 필요하다 |
| Learn from the Core, Fit to the Data: Deep Koopman Learning of the Atmosphere (Jeong, Cho, Yun, Ryu, ICLR 2027) | KAIST OSI | **일부 반영.** 받은 PDF로 본문을 읽었다. 이 논문은 전이 연산자의 특징(사전)을 고르는 데 쓴 표본으로 연산자까지 맞추면 랭크가 클수록 과적합한다는 것을 보이고, 역학 코어의 예보로 사전을 학습한 뒤 자료로는 연산자만 맞추자고 제안한다. 여기에는 논문이 기준선으로 쓴 조합을 가져왔다. 학습하지 않는 POD 사전 위에서 수축과 랭크 절단으로 연산자를 맞추고, 수축과 랭크는 적합에 쓰지 않은 구간에서 고른다. 그 연산자가 모형의 첫 추정이다. 코어로 학습한 사전은 역학 코어가 없어 구현하지 않았다. 논문의 평가는 예보 오차가 아니라 VAMP-E 점수이므로, 예보 점수에 주는 효과는 아래에서 따로 쟀다. 같은 저자들의 선행 논문([arXiv 2507.07222](https://arxiv.org/abs/2507.07222))은 초록만 확인했다 |
| Remember, Don't Descend: Online Retrieval Episodic Memory for Test-Time Adaptation in Time-Series Forecasting (ICLR 2027) | KAIST OSI | 판단 보류. 같은 이유로 읽지 못했다 |
| MoHAVE: Mixture of Hierarchical Audio-Visual Experts ([arXiv 2502.10447](https://arxiv.org/abs/2502.10447), ICML 2025), Relaxed Recursive Transformers: Effective Parameter Sharing with Layer-wise LoRA (ICLR 2025) | KAIST OSI | 새로 가져온 것은 없다. 계층형 전문가 혼합과 공유 가중치 위의 LoRA는 V3에 이미 있는 구조다. MoHAVE의 초록은 입력 맥락에 따라 전문가 그룹을 골라 쓴다고 설명하는데, 이번에 넣은 계절·지역 라우팅도 맥락을 게이트에 직접 넣는다는 점에서 같은 방향이다. 초록만 확인했고 본문의 게이트 구조는 검토하지 않았다 |

네 목록의 나머지 논문은 언어 모형, 검색, 가지치기, 연합 학습, 최적화 이론의 다른 주제여서 이번 목표와 거리가 멀었다.

## 핵심 동작

모형은 12시간 간격의 기상장 두 장, 달력 정보, 잡음장에서 다음 12시간 상태의 표본 하나를 계산한다. 83개 변수를 모두 예측하고, 예측한 상태를 그다음 단계에 넣는다. 30회 반복하면 15일이다. 기본 설정은 [configs/v3.json](configs/v3.json)에 있다.

| 처리 순서 | 역할 | 구현 |
|---|---|---|
| 입력 | 기후값에서 벗어난 편차, 12시간 변화량, 지리 6개, 달력 8개를 폭 96으로 사상하고 잡음장의 선형 사상을 더한다 | [model.py](aerofno/v3/model.py) |
| A | 격자별 대칭 좌표와 대수 좌표, 12개 지역 토큰 교환, 2단계 전문가 선택 | [quarter.py](aerofno/quarter.py), [experts.py](aerofno/v3/experts.py) |
| A → B | 경도 FFT와 위도 르장드르 변환으로 구면 조화 계수 계산. 같은 차수의 모든 방위 모드가 채널 혼합 행렬을 공유 | [atlas_sphere.py](aerofno/atlas_sphere.py) |
| B → C | 최근 두 시점의 바람과 기압 연직속도로 중간 시각을 추정해 구면·기압 좌표에서 출발 위치 역추적 | [atlas_sphere.py](aerofno/atlas_sphere.py) |
| C → D | 경도 순환과 극점 너머 180° 회전을 적용한 국소 합성곱 | [model.py](aerofno/v3/model.py) |
| D → 출력 | 은닉층에 잡음장의 선형 사상을 한 번 더 더하고, 83개 변수의 12시간 변화를 낸다. 물리 단위로 복원한다 | [codec.py](aerofno/v3/codec.py) |

출력은 `첫 추정 + s·δ`다. `δ`는 신경망의 출력이고 `s`는 첫 추정이 남기는 오차의 변수별 크기다. 첫 추정은 선형 전파자의 예보이며([선형 첫 추정](#선형-첫-추정)), 전파자를 끄면(`propagator_modes: 0`) 감쇠 지속 `ρ·x`와 `s = √(1−ρ²)`가 된다. `x`는 현재 편차, `ρ`는 변수별 12시간 시차 상관이다. 전파자가 이미 예보한 변화량은 별도의 선형 사상(`hint`)으로 줄기에도 알려 준다. 손실과 검증 점수는 `s`가 아니라 감쇠 지속이 남기는 크기 `√(1−ρ²)`로 나눈다. 그래서 첫 추정을 바꿔도 변수별 가중과 점수의 단위는 그대로다. 잡음은 줄기의 입력(`stir`)과 출력 직전의 은닉층(`spark`) 두 곳에 들어간다. 앞의 것은 연산자들이 흐름에 맞게 변형하고, 뒤의 것은 퍼짐의 크기를 직접 정한다. 두 사상 모두 `TimeLinear`여서 예보 시간에 따라 달라진다.

**A·B·C·D 공통 구조**는 경도별 Fourier 분기, 대칭·대수 좌표, 지역 간 어텐션과 계층형 MoE다. 대칭 좌표는 순서대로 원 3개, 5차원 구면, 실사영평면의 사영행렬 좌표, 2차원 구면 2개다. 대수 좌표에는 이차식, 랭크 1 이하의 행렬, 2×2 소행렬식, 베로네세 사상을 사용한다. 이 제약들은 일부 잠재 좌표에 적용된다. 위치 정보와 지형을 포함한 전체 신경망의 회전 등변성을 보장하지 않는다.

**계층형 MoE**는 각 단계에 상위 그룹 4개와 그룹당 하위 전문가 4개를 둔다. 격자별 기상 특징, 7대륙·5대양 면적 비율, 예보 경과 시간을 라우터에 입력한다. 상위 2개 그룹에서 각각 하위 2개를 골라 총 4개 전문가만 계산하고, 각 경로의 두 선택 가중치를 곱해 합산한다. 전체 격자의 선택 빈도에 변동계수 제곱 페널티를 적용한다.

`seasonal_routing`이 켜져 있으면 두 라우터가 계절 항 50개를 더 받는다. 48개는 12개 지역 비율에 예보 대상 시각의 연주기와 반년주기(사인, 코사인)를 곱한 값으로, 지역마다 자기 계절 주기를 갖게 한다. 2개는 연주기에 위도의 사인을 곱한 값으로, 태평양처럼 적도에 걸친 지역 안에서 남북 반구의 계절을 구분한다. 전문가 수와 격자 칸마다 계산하는 전문가 수는 그대로다. 이 가중치는 0에서 시작하므로 학습 전에는 계절 항이 없는 라우터와 똑같이 동작한다. 지역이나 계절 조합마다 전문가를 따로 두려면 `groups`와 `experts`를 늘리면 되지만 그만큼 전문가 하나가 보는 자료가 줄어든다.

**다중 시간 LoRA**는 [temporal.py](aerofno/v3/temporal.py)의 `TimeLinear`가 담당한다. 한 선형층 안에서 입력 행렬 A를 공유하고 12·24·48·72·120·240·360시간에 각각 출력 행렬 B를 둔다. 중간 시각은 인접한 두 B를 선형 보간한다. 기본 랭크와 α는 모두 8이다.

```text
W(h) = W₀ + (α / r) B(h) A
B(h) = (1 − λ) Bᵢ + λ Bᵢ₊₁
λ = (h − hᵢ) / (hᵢ₊₁ − hᵢ)
```

`lead`는 초기 시각부터 센 1~30의 정수이며 `h = 12 × lead`다. B의 초기값은 0이다.

## 선형 첫 추정

[propagator.py](aerofno/v3/propagator.py)는 다음 12시간 편차의 선형 예보를 만들고, 신경망은 그 나머지만 맞춘다.

1. **사전.** 정규화한 편차장을 변수마다 차수 `propagator_degree`(기본 20)까지의 구면 조화 계수로 바꾼다. 훈련 구간에서 고른 약 3,000개 상태의 계수에서 주성분(POD 모드) `propagator_modes`개(기본 256)를 구한다. 학습되는 것은 없다.
2. **현재 상태.** 최근 두 분석장의 주성분을 이어 붙인 512개 수다. 신경망과 마찬가지로 12시간 변화 경향을 볼 수 있다.
3. **연산자.** 각 주성분을 제곱평균제곱근으로 나누고, 입력과 출력의 2차 모멘트에 수축 `λ`를 더해 백색화한 뒤, 교차 모멘트의 특이값 분해를 랭크 `k`에서 자른다. 수축이 0이고 랭크가 최대이면 최소제곱 회귀와 같다.
4. **선택.** 훈련 구간의 앞 90%로 맞추고, 14일을 띄운 뒤의 마지막 10%에서 오차가 가장 작은 `λ`(0, 0.01, 0.1, 0.3, 1)와 `k`(5부터 모드 수까지 10개)를 고른다. 30스텝을 반복 적용하므로 두 스텝 점화식의 스펙트럼 반경이 1 미만인 후보만 받는다. 고른 설정으로 훈련 구간 전체에서 다시 맞춘다.
5. **남는 오차의 크기.** `s`는 마지막 10%에서 앞 90%의 연산자로 잰 값이다. 맞춘 구간에서 재면 실제보다 작게 나오고, 그러면 신경망이 내야 할 퍼짐이 과소평가된다.

첫 추정은 모드가 펼치는 부분공간 안에서는 연산자의 예보이고, 그 밖(작은 규모와 모드에 잡히지 않은 성분)에서는 종전대로 `ρ`를 곱한 감쇠 지속이다. 모드와 연산자는 구면 조화 공간에 저장하므로 크기가 격자 해상도와 무관하다. 기본값에서 약 37 MB다.

3~5번은 KAIST OSI의 Koopman 논문(Learn from the Core, Fit to the Data)이 전이 연산자를 맞추는 절차다. 이 논문은 맞춘 자료에서 고른 랭크가 검증 자료에서 무너진다는 것을 보였고, 그래서 선택과 `s`의 추정을 모두 적합에 쓰지 않은 구간으로 옮겼다. 1번의 POD 사전은 논문이 기준선으로 쓴 것이며, 편차에서 만든다는 점에서 선형 역모형([Penland와 Sardeshmukh 1995](https://doi.org/10.1175/1520-0442(1995)008%3C1999:TOGOTS%3E2.0.CO;2))의 사전과 같다. 2번의 두 시각 입력은 논문에 없는 선택이다. 논문의 본 제안인 역학 코어로 학습한 사전은 구현하지 않았다.

## 잡음장과 시간 기억

`SphereNoise`는 구면 조화 계수를 표준 정규분포에서 뽑고 차수별 진폭을 곱해 격자로 합성한다. 진폭은 상관 길이 `L`에 대해 `C_l ∝ exp(−l(l+1)(L/R)²/2)`이고, `L = 0`이면 절단 차수(`noise_degree`, 기본 24)까지 평탄하다. 덧셈 정리로 모든 격자 칸의 분산을 1로 맞춘다. 극점을 포함하는 격자에서는 극점마다 값이 하나다. 학습되는 매개변수는 없다.

`Memory`는 이 잡음장들을 예보 스텝 사이에서 섞는다. 감쇠 진동 모드 `P`쌍(`noise_pairs`, 기본 6)을 모든 잡음장이 공유한다.

```text
qₙ = exp(−aₙ / 2 + i ωₙ)                     모드의 극점. aₙ > 0이므로 항상 안정하다
uⱼ = Σₙ rₙ Re(qₙʲ) / Z                        기억 핵. 에너지 합이 1이 되게 Z로 나눈다
w₀ = √γ,  wⱼ = √(1 − γ) uⱼ₋₁                 충격 응답. γ는 스텝마다 새로 들어오는 잡음의 비율
κ_d = Σⱼ wⱼ wⱼ₊d                             정상 자기공분산. κ₀ = 1
ε_t = Σ_{s ≤ t} L_ts ξ_s,   L = chol(κ_|t−s|)  백색 계수 ξ에서 상관 잡음 ε를 만든다
```

`aₙ`, `ωₙ`, 잡음장별 `rₙ`(소프트맥스)과 `γ`(시그모이드)가 CRPS 손실로 함께 학습된다. `L`은 하삼각이어서 미래의 잡음이 과거로 새지 않고, 행의 노름이 1이어서 신경망은 모든 예보 시간에 같은 크기의 잡음을 본다. `noise_pairs`를 0으로 두면 스텝마다 독립인 잡음이 된다. DSSD와 다른 점은 세 가지다. 확산의 프레임 축이 아니라 자기회귀 예보의 스텝 축에 쓴다. `γ`를 잡음장마다 따로 둔다. 한 스텝이 시차 1이어서 주파수를 `[0, π]`로 제한한다.

멤버별 난수열은 기준 시드, 초기 시각, 멤버 번호로 정한다. 같은 멤버는 묶음 크기와 관계없이 같은 예보를 낸다.

## 학습 목적과 물리 제약

[objective.py](aerofno/v3/objective.py)의 한 스텝 손실은 다음과 같다. 각 항의 가중치는 `loss`에서 설정한다.

```text
손실 = CRPS + 0.25 · 풀링 CRPS + 0.001 · (전문가 부하 불균형 + mass + water + energy + hydrostatic)
CRPS = 평균 |xᵢ − y| − (1 − (1 − α)/M) / (2M(M − 1)) · Σᵢⱼ |xᵢ − xⱼ|
```

`α = 0`이면 GenCast의 평가식(M개 멤버의 경험 분포), `α = 1`이면 멤버 수와 무관한 공정 CRPS다. 기본값 0.95는 [Lang 외 2024](https://arxiv.org/abs/2412.15832)의 거의 공정한 CRPS다. 멤버가 둘일 때 공정 CRPS는 두 멤버가 정답을 사이에 두기만 하면 얼마나 벌어져 있든 0이 되는데, α를 1보다 조금 낮추면 그 경우에도 벌어진 만큼 작은 벌점이 남는다. CRPS는 정규화한 편차 공간에서 면적 가중 평균으로 계산한다. 강수와 비습은 제곱근 변환한 값이다.

[physics.py](aerofno/v3/physics.py)의 물리 항은 멤버와 정답에서 같은 진단량을 계산하고 그 진단량의 CRPS를 낸다.

| 항 | 진단량 | 무차원화 기준 |
|---|---|---|
| mass | 전 지구 평균 해면기압 | 100 Pa |
| water | 기주 수증기와 12시간 누적 강수의 합 | 10 kg/m² |
| energy | 습윤 정적 에너지와 수평 운동에너지의 기주 적분 | 10 MJ/m² |
| hydrostatic | 인접 기압면의 지오포텐셜 차이와 가온도 층후식 사이의 잔차 | 100 m²/s² |

모든 물리 항은 **학습용 소프트 제약**이다. 복사·증발·수평 수송을 관측하지 않으므로 수지를 닫지 않고 정답의 진단량 분포에 맞춘다. 83개 출력에 지표기압이 없어 mass는 대리 지표다. 지표기압 자료를 제공하면 정답 시각에 지표 위에 완전히 위치한 층만 적분에 사용한다. 강수와 비습은 복원할 때 음수가 되지 않게 제한한다.

미래 정답과 지표기압은 손실에서만 사용한다. 예보 길이를 단계적으로 늘리며 `detach_every=2`로 두 단계마다 역전파 경로를 끊는다. LoRA 기준 시각은 각 1.0, 나머지는 각 0.25로 가중한 후 현재 예보 길이 안에서 합이 1이 되도록 정규화한다. 학습 사례는 커리큘럼 단계마다 훈련 구간의 모든 시작 시각을 새로 섞은 순서로 꺼내고, 다 쓰면 다시 섞는다. 학습률은 `warmup`회 동안 선형으로 올린 뒤 전체 갱신 횟수에 걸쳐 `lr_floor` 비율까지 코사인으로 내린다. `sharpness`가 양수이면 [Foret 외 2021](https://arxiv.org/abs/2010.01412)의 SAM 단계를 쓴다. 기울기 방향으로 반경만큼 옮긴 가중치에서 같은 사례와 같은 잡음으로 기울기를 다시 구하므로 갱신 한 번의 비용이 두 배다. `sharpness`는 최대 학습률에서의 반경이고 학습률에 비례해 줄어든다.

새 격자에서는 훈련 구간에서 고른 `normalization_frames`쌍으로 정규화 통계를 추정하고, 최대 `propagator_frames`개의 시작 시각으로 선형 전파자를 맞춘다. `climatology`가 `harmonic`이면 격자 칸마다 달력 항 8개(연주기, 반년 주기, 00/12 UTC 차이와 그 연주기)를 최소제곱으로 맞춘 기후값을 기준선으로 쓴다. `constant`이면 V3처럼 변수별 상수 하나다. 편차의 크기와 12시간 시차 상관은 변수마다 하나다. 조화 기준선은 격자 칸과 변수마다 값 8개를 저장하므로 0.25°에서는 약 2.8 GB다.

마지막 커리큘럼 단계에서, 고정된 검증 시작 시각 최대 8개에 대해 멤버 `validation_members`개를 전체 예보 길이까지 굴린 앙상블 CRPS가 가장 낮은 가중치를 고른다. 이 점수는 학습 손실과 같은 정규화 공간의 값이다. 첫 추정과 무관한 단위여서, 선형 전파자를 켠 실행과 끈 실행의 `validation_crps`를 그대로 비교할 수 있다. 물리 단위 점수는 아래의 평가 도구로 낸다.

## 입력 형식

- `state.npy`는 float32 `[T,83,H,W]`이며 00·12 UTC가 연속되어야 한다.
- `coords.npz`에는 `time`(datetime64[h]), `lat`, `lon`, `levels`, `names`, `units`를 넣는다. 위도는 남에서 북으로 증가하며 중심 격자와 양극 포함 격자를 받는다. 경도는 0°부터 등간격으로 증가하며 360°를 제외하고 격자 수는 짝수다.
- 선택 사항인 `surface_pressure.npy`는 float32 `[T,H,W]`, 단위는 Pa다.
- `grid.npz`에는 위도·경도와 `static[6,H,W]`, `regions[H,W,12]`가 필요하다. 정적 변수 순서는 sin 위도, cos 위도, cos 경도, sin 경도, 육지 비율, 지표고도(m)/1800이다. 지역 비율은 합이 1이며 처음 7개의 합은 육지 비율이다. [data.py](aerofno/v3/data.py)의 `REGIONS`와 `channels()`가 순서와 단위를 정의한다.

| 채널 번호 | 물리량 |
|---|---|
| 0–4 | 2 m 기온(K), 해면기압(Pa), 10 m 동서·남북풍(m/s), 직전 12시간 강수(m) |
| 5–17, 18–30 | 기온(K), 비습(kg/kg) |
| 31–43, 44–56 | 동서풍, 남북풍(m/s) |
| 57–69, 70–82 | 지오포텐셜(m²/s²), 기압 연직속도(Pa/s) |

각 연직 변수는 50·100·150·200·250·300·400·500·600·700·850·925·1000 hPa 순이다. 극점을 포함하면 스칼라는 극점별로 한 값을 공유하고, 수평풍은 공통 접평면으로 회전해 평균한 후 각 경도의 기저로 되돌린다.

## 사용법

Python 3.11 이상과 PyTorch 2.8 기준이다. 아래 명령 가운데 5.625° 경로는 이번에 Python 3.13에서 실행했다.

```bash
python -m pip install -r requirements.txt
python scripts/atlas_era.py --out data/atlas --start 2010-01-01 --stop 2021-01-16T12
python scripts/quarter_static.py --out examples/quarter
python scripts/wide_regions.py --out examples/quarter/regions.npz
python -m aerofno.v3.data --data data/atlas --source examples/quarter --out data/grid.npz
python -m pytest tests
```

`atlas_era.py`는 WeatherBench 2 ERA5의 5.625° 대기장을 받는다. 위 기간은 약 5.5 GB다. `quarter_static.py`와 `wide_regions.py`는 0.25° 정적 지리 자료를 준비하고, `v3.data`가 이를 면적 가중으로 집계한다. **0.25° 예보에는 721×1440 격자와 위 83개 변수를 갖춘 별도의 대기장 자료가 필요하다.** 0.25°에서는 학습과 추론을 실행하지 않았다. 최대 차수 10과 경도 모드 수 12는 해상도에 맞춰 자동으로 커지지 않는다.

### 학습

[train.py](aerofno/v3/train.py)에 `--grid`, `--atlas`, `--base` 중 하나를 전달한다. 매번 새로운 출력 폴더를 사용한다.

| 모드 | 갱신하는 파라미터 |
|---|---|
| `joint` | 전체 모델, LoRA, 잡음 기억 |
| `backbone` | LoRA와 잡음 기억을 제외한 전체 모델 |
| `transfer` | 계층형 MoE와 분기 게인, 잡음 사상, 첫 추정 사상, LoRA, 잡음 기억. Atlas 또는 V3.2 가중치 필요 |
| `lora` | A·B 행렬과 잡음 기억만 갱신. 기준 V3.2 전체 가중치 필요 |

```bash
# 새 모델. 기본 설정은 GPU용 확장 설정이다(아래 "GPU에서 실행")
python -m aerofno.v3.train --data data/atlas --grid data/grid.npz --mode joint --out runs/v32

# 아래 측정에 쓴 CPU용 짧은 설정. 2스레드에서 약 35분
python -m aerofno.v3.train --data data/atlas --grid data/grid.npz --config configs/bench_cpu.json --device cpu --out runs/bench

# 기존 32×64 Atlas의 가중치를 가져오는 경우
python -m aerofno.v3.train --data data/atlas --atlas results/atlas --mode transfer --out runs/transfer

# 전체 모델에서 시간 보정과 잡음 기억만 미세 조정하는 경우
python -m aerofno.v3.train --data data/atlas --base runs/v32/model.pt --mode lora --out runs/adapt
```

`run.json`에 설정과 검증 시각, 선형 전파자가 고른 수축과 랭크, `history.jsonl`에 손실 항목과 검증 기록을 남긴다. `model.pt`는 선택된 가중치다. V3와 달리 학습 뒤의 잡음 보정 단계가 없다. LoRA 전용 모드에서는 A·B 행렬과 잡음 기억을 `lora.pt`에도 저장하고, [checkpoint.py](aerofno/v3/checkpoint.py)가 적용할 기준 파일의 SHA-256을 확인한다. 체크포인트 형식은 `quarterfno-v3.2`이며 V3 체크포인트는 읽지 않는다. Atlas에서 가져올 때는 평균을 내던 출력 행만 옮기고 잡음 사상은 새로 시작하며, 선형 전파자는 Atlas의 정규화 통계 위에서 새로 맞춘다. 이 경로의 가중치 이식은 합성 파일로만 시험했고, 이식 뒤의 전파자 적합은 실행해 보지 않았다.

### GPU에서 실행

기본 설정 [configs/v3.json](configs/v3.json)은 V3의 확장 설정(2016~2018년 학습, 2019년 검증, 7단계 3,700회 갱신, 마지막 200회는 30스텝 롤아웃)을 V3.2의 구조로 옮긴 것이다. 값이 같은 항목은 그대로 두었다.

| V3 확장 설정 | V3.2 기본 설정 | 비고 |
|---|---|---|
| `architecture` 14개 항목 | 같음 | 폭 96, 그룹 4 × 전문가 4, `checkpoint_stages: true` |
| `period` 2016-01-01, 2019-01-01, 2020-01-01 | 같음 | |
| `seed`, `batch: 1`, `lr`, `weight_decay`, `grad_clip`, `detach_every`, `validation_cases`, `curriculum`, `check_every`, `lead_weights`, `other_lead_weight` | 같음 | 갱신 한 번에 사례 1개를 멤버 2개로 굴린다 |
| `loss`의 `balance`, `mass`, `water`, `energy`, `hydrostatic` | 같음 | |
| `forecast`의 `steps`, `members`, `member_batch`, `seed` | 같음 | GPU에서는 명령줄의 `--member-batch`로 키운다 |
| `normalization_frames: 256` | `1024` | 격자 칸마다 기후값 8개를 맞추게 되어 표본을 늘렸다. 256으로 되돌려도 실행된다 |
| `noise_frames`, `noise_shrinkage`, `forecast.spatial_filter` | 없음 | 학습 뒤에 잡음을 보정하던 단계가 없어졌다 |
| `loss.mse` | 없음 | 평균의 MSE 대신 `loss.pooled`(풀링 CRPS)가 들어갔다 |
| 없음 | `noise_degree`, `noise_lengths_km`, `noise_pairs`, `propagator_degree`, `propagator_modes`, `seasonal_routing`, `members`, `fairness`, `lr_floor`, `warmup`, `sharpness`, `validation_members`, `climatology`, `propagator_frames`, `pool_factors`, `loss_channels` | 위 절들에서 설명한 V3.2의 새 항목 |

```bash
# 0. CUDA용 PyTorch를 설치한 뒤, GPU 경로를 먼저 점검한다. GPU가 있으면 cuda 항목이 함께 실행된다
python -m pytest tests -k each_device -v

# 1. 자료: "사용법"의 준비 명령과 같고, 이 설정에는 2016년부터만 있으면 된다(약 2.5 GB)
python scripts/atlas_era.py --out data/atlas --start 2016-01-01 --stop 2021-01-16T12
python scripts/quarter_static.py --out examples/quarter
python scripts/wide_regions.py --out examples/quarter/regions.npz
python -m aerofno.v3.data --data data/atlas --source examples/quarter --out data/grid.npz

# 2. 학습
python -m aerofno.v3.train --data data/atlas --grid data/grid.npz --device cuda --out runs/gpu

# 3. GenCast와 같은 사례로 채점하고 비교한다
python -m aerofno.v3.evaluate --model runs/gpu/model.pt --data data/atlas --out runs/gpu/scorecard.npz \
    --device cuda --start 2020-01-01T00 --stop 2021-01-01T00 --stride 44 --block 4 \
    --leads 12 24 48 72 120 168 240 360 --members 50 --member-batch 50
python scripts/bench_table.py --reference reference/gencast_2020_64x32.npz --runs "V3.2=runs/gpu/scorecard.npz"
```

`--device`의 기본값은 CUDA가 있으면 `cuda`다. 정규화 통계와 선형 전파자는 CPU에서 맞춘 뒤 모형과 함께 GPU로 옮긴다. `history.jsonl`의 각 기록에 시작부터의 경과 시간(`seconds`)이 들어가고, GPU에서는 최대 메모리 사용량(`gpu_peak_gb`)도 남는다. `--tf32`를 주면 최근 NVIDIA GPU에서 float32 곱셈을 TF32로 계산해 빨라진다. 메모리가 부족하면 `checkpoint_stages`가 켜져 있는지 확인하고 `--member-batch`를 줄인다. 지원하는 장치는 CPU와 CUDA다. Apple GPU(MPS)에는 float64가 없는데 좌표 버퍼와 잡음 기억이 float64를 쓰므로, `--device mps`는 시작할 때 오류로 끝난다. 정규화 통계와 선형 전파자를 맞출 때 주기억장치를 가장 많이 쓴다(2010~2018년 9년치에서 최대 6.4 GB를 썼다. 3년치인 기본 설정에서는 재지 않았다). GenCast의 자료 분할을 쓰려면 `period.start`를 `1979-01-01T00`으로 바꾸고 그 기간의 자료를 받는다.

**이 컨테이너에는 GPU가 없어 GPU에서는 실행하지 못했다.** 확인한 것은 세 가지다. 기본 설정 그대로 단계마다 갱신 한 번씩, 30스텝 롤아웃과 검증, 채점까지 CPU에서 끝까지 실행된다(한 스레드로 약 3분). 학습 한 스텝, 검증, 앙상블 예보를 장치별로 돌리는 테스트가 CPU에서 통과한다. 테스트 전체를 돌리면서 장치를 지정하지 않고 텐서를 만드는 호출을 모두 기록해 보니, 모형을 만들 때의 매개변수와 버퍼(모형과 함께 옮겨진다), CPU에서 끝나는 통계 적합과 채점, 곧바로 모형의 장치로 옮기는 입력뿐이었다. GPU에서의 속도, 메모리, 수치 결과는 확인하지 못했으므로 0번 점검부터 실행하기를 권한다.

### 앙상블 예보

```bash
python -m aerofno.v3.predict --model runs/v32/model.pt --input data/atlas --init 2020-01-12T12 --out runs/forecast
python -m aerofno.v3.predict --model runs/v32/model.pt --adapter runs/adapt/lora.pt --input data/atlas --init 2020-01-12T12 --out runs/adapted-forecast
```

초기장 두 장과 좌표를 담은 `input.npz`를 사용할 때는 `--init`을 생략한다. 기본은 멤버 50개다. `--member-batch`로 한 번에 계산할 멤버 수를 정한다. 각 시각의 `mean.npy`와 `spread.npy`는 물리 단위이며 표준편차 분모는 멤버 수다. `--keep-members`를 지정하면 멤버별 파일도 남긴다. `complete.json`이 있어야 집계가 완료된 결과다. 모든 멤버는 같은 분석장에서 출발한다. GenCast가 쓰는 초기장 섭동(ERA5 EDA)은 넣지 않았다.

### GenCast 방식 평가

[scores.py](aerofno/v3/scores.py)는 GenCast 논문 E.2절의 지표를 면적 가중 전 지구 평균으로 계산한다. CRPS(식 E1), 앙상블 평균 RMSE, 퍼짐, 퍼짐/오차 비(식 E6), 순위 히스토그램이다. 점수표는 초기 시각·예보 시간·변수별 값을 모두 보관하므로, 두 예보를 같은 사례끼리 짝지어 검정할 수 있다.

```bash
# 1. WeatherBench 2에 공개된 GenCast 예보를 같은 격자의 ERA5로 채점한다. 예보는 저장하지 않고 점수만 남긴다
python -m aerofno.v3.reference --dataset gencast/2020-64x32_equiangular_conservative.zarr \
    --data data/atlas --out reference/gencast_2020_64x32.npz --label "GenCast" \
    --start 2020-01-01T00 --stop 2021-01-01T00 --stride 44 --block 4 \
    --leads 12 24 48 72 120 168 240 360 --members 50

# 2. 같은 초기 시각과 예보 시간으로 모형을 채점한다
python -m aerofno.v3.evaluate --model runs/bench/model.pt --data data/atlas --out runs/bench/scorecard.npz \
    --start 2020-01-01T00 --stop 2021-01-01T00 --stride 44 --block 4 \
    --leads 12 24 48 72 120 168 240 360 --members 50 --member-batch 10

# 3. 공통 사례에서 변수·예보 시간별 CRPS를 비교한다
python -m aerofno.v3.scores runs/bench/scorecard.npz reference/gencast_2020_64x32.npz
python scripts/bench_table.py --reference reference/gencast_2020_64x32.npz --runs V3.2=runs/bench/scorecard.npz
```

1번의 결과는 [reference/gencast_2020_64x32.npz](reference/gencast_2020_64x32.npz)에 넣어 두었다. 22일마다 연속 네 번의 초기 시각을 골라 68개 사례, 멤버 50개다. 같은 사례의 IFS ENS 점수표([reference/ifs_ens_2020_64x32.npz](reference/ifs_ens_2020_64x32.npz), `--dataset ifs_ens/2018-2022-64x32_equiangular_conservative.zarr`)도 있다. 두 기준을 서로 비교하면 GenCast가 152개 표적 모두에서 IFS ENS보다 CRPS가 낮게 나와(평균 14%) GenCast 논문과 같은 방향이다. 다만 IFS ENS를 자기 분석장이 아닌 ERA5로 채점했으므로 짧은 예보 시간에서 IFS ENS에 불리하다. 멤버 수가 다른 두 앙상블은 `--fair`로 공정 CRPS를 비교한다. `scores`의 검정은 초기 시각별 CRPS 차이에 대한 대응 표본 검정이며, 연속 사례의 자기상관만큼 표본 수를 줄인다.

## 측정 결과

**이 절은 남은 실행이 끝나는 대로 갱신한다.** SAM, 시드만 바꾼 반복, 손실 단위를 고친 뒤의 선형 전파자와 기본 구성은 아직 측정 중이다.

측정 조건은 다음과 같다. 5.625° ERA5, 2010~2018년 학습, 2019년 검증, [configs/bench_cpu.json](configs/bench_cpu.json)의 1,214회 갱신, 시드 하나다. 채점은 2020년의 초기 시각 34개(22일마다 연속 2개), 멤버 16개, 예보 시간 8개다. GenCast와 IFS ENS는 멤버가 50개여서 공정 CRPS로 비교했다. 표적은 WeatherBench 2의 5.625° GenCast 예보에 들어 있는 GenCast 점수표 변수 19개(지표 4개와 500·700·850 hPa의 5개 변수)와 예보 시간 8개의 조합 152개다. "유의"는 초기 시각별 차이의 대응 표본 검정에서 p < 0.05인 경우다.

GenCast 대비 공정 CRPS의 평균 차이다. V3는 zip 원본 코드를 같은 자료와 같은 커리큘럼으로 학습한 것이다. 어느 모형도 152개 표적 가운데 GenCast보다 좋은 것이 없다.

| 모형 | 평균 | 12 h | 24 h | 48 h | 72 h | 120 h | 168 h | 240 h | 360 h |
|---|---|---|---|---|---|---|---|---|---|
| IFS ENS | +19% | +54% | +34% | +22% | +17% | +10% | +8% | +5% | +4% |
| V3 | +246% | +308% | +346% | +369% | +343% | +241% | +165% | +109% | +84% |
| ① 앙상블 직접 학습 | +239% | +376% | +408% | +393% | +321% | +186% | +113% | +69% | +50% |
| ② ① + 조화 기후값, 재섞기 | +215% | +345% | +387% | +369% | +296% | +161% | +91% | +46% | +23% |

구성 요소별 효과다. 같은 초기 시각끼리 짝지은 공정 CRPS의 상대 차이이고, 음수가 개선이다. 마지막 열은 50~1000 hPa의 8개 고도를 모두 넣은 352개 표적의 평균이다.

| 비교 | 평균 | 유의하게 좋은 표적 | 유의하게 나쁜 표적 | 12 h | 24 h | 48 h | 72 h | 120 h | 168 h | 240 h | 360 h | 모든 고도 평균 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V3 → ① | −3.4% | 49% | 39% | +16.8% | +13.8% | +5.0% | −5.0% | −14.9% | −16.4% | −13.9% | −12.2% | −2.0% |
| ① → ② | −8.7% | 91% | 1% | −5.9% | −4.2% | −5.4% | −6.3% | −8.5% | −9.9% | −12.7% | −16.3% | −7.9% |
| V3 → ② | −10.9% | 66% | 28% | +10.0% | +9.2% | −0.4% | −10.7% | −21.8% | −24.1% | −24.0% | −25.6% | −9.1% |
| 시간 기억(②에서 뺀 것과 비교) | −1.1% | 72% | 7% | +0.1% | −0.0% | −0.3% | −0.8% | −1.3% | −1.7% | −2.1% | −2.8% | −1.1% |
| ② + 계절·지역 라우팅 | −0.0% | 23% | 1% | −0.0% | −0.1% | −0.1% | −0.1% | −0.0% | +0.0% | −0.0% | +0.0% | −0.0% |
| ② + 선형 전파자(손실 단위를 고치기 전) | −0.7% | 31% | 25% | +2.7% | +0.6% | −2.1% | −2.2% | −2.1% | −1.0% | −0.4% | −1.4% | −3.2% |

- **V3와의 차이.** 같은 학습량에서 ②는 V3보다 평균 10.9% 낮다. 72시간 이후에서 좋고 12~24시간에서는 9~10% 나쁘다.
- **시간 기억.** 효과는 작고(1.1%) 예보 시간이 길수록 커진다. 다만 기억의 매개변수는 초기값에서 0.01 미만으로만 움직였다. 따라서 이 차이는 학습된 기억이 아니라 초기 상관 구조(12시간 시차 상관 0.58)의 효과다.
- **계절·지역 라우팅.** 이 학습량에서는 차이가 0.1% 미만이다. 0에서 출발하는 가중치여서 1,214회로는 라우팅을 거의 바꾸지 못한다.
- **선형 전파자.** 이 실행에서는 전파자를 켜면 손실이 전파자의 잔차 크기로 나뉘어, 변수별 가중이 함께 바뀌었다. 성층권 지오포텐셜은 20~30% 좋아지고 12시간의 바람과 습도는 2~7% 나빠졌다. 지금 코드는 손실 단위를 첫 추정과 무관하게 고쳤고, 그 상태의 측정은 진행 중이다.

같은 34개 사례에서 잰 퍼짐/오차 비(1이면 보정된 앙상블)의 19개 변수 평균이다. V3는 퍼짐이 과대하고 V3.2는 과소하며, 예보 시간이 길수록 더 작아진다.

| 모형 | 12 h | 24 h | 48 h | 72 h | 120 h | 168 h | 240 h | 360 h |
|---|---|---|---|---|---|---|---|---|
| GenCast | 0.97 | 0.96 | 0.93 | 0.93 | 0.93 | 0.95 | 0.99 | 1.00 |
| IFS ENS | 0.79 | 0.86 | 0.94 | 0.98 | 0.97 | 0.97 | 0.98 | 0.97 |
| V3 | 1.33 | 1.44 | 1.53 | 1.63 | 1.69 | 1.57 | 1.31 | 1.12 |
| ② | 0.83 | 0.87 | 0.88 | 0.85 | 0.79 | 0.75 | 0.73 | 0.74 |
| ②에서 시간 기억 제외 | 0.85 | 0.87 | 0.84 | 0.80 | 0.73 | 0.69 | 0.64 | 0.62 |

## GenCast를 넘으려면 남은 일

위 격차의 대부분은 방법이 아니라 규모에서 온다. GenCast는 1979~2018년 자료로 1° 격자에서 200만 스텝(묶음 32), 0.25°에서 6만 4천 스텝을 학습했다. 이 저장소의 측정은 9년치 5.625° 자료로 1,214회 갱신한 것이다.

1. **학습 규모.** 기본 설정의 3,700회는 CPU 측정의 약 세 배이고 긴 롤아웃 학습이 훨씬 많지만, GenCast의 200만 스텝과는 여전히 500배 이상 차이가 난다. GenCast 수준을 노리려면 1979~2018년 전체로 10만 회 이상의 학습이 필요하다고 본다. 이것은 추정이며 어느 쪽도 실행해 보지 않았다.
2. **해상도.** 여기서 비교한 GenCast 점수는 0.25° 예보를 5.625°로 면적 평균한 것이다. 5.625°에서 직접 계산하는 모형은 격자보다 작은 운동을 표현하지 못하므로, 같은 수준에 가려면 1° 이하에서 학습한 뒤 같은 방법으로 내려서 비교해야 한다. 0.25° 자료 준비와 메모리 검증이 먼저다. 구면 조화 차수 10과 경도 모드 12도 해상도에 맞게 늘려야 한다.
3. **초기장 불확실성.** 지금은 모든 멤버가 같은 분석장에서 출발해 초반 퍼짐을 모형 잡음만으로 만든다. GenCast는 ERA5 EDA 섭동을 초기장에 더한다.
4. **평가 범위.** 기준 점수표는 WeatherBench 2가 5.625°로 제공하는 500·700·850 hPa와 지표 변수만 담는다. 극값 지표(Brier, REV), 공간 풀링 CRPS 평가, 태풍 경로, 풍력 평가는 구현하지 않았다.
5. **연구실 논문의 후속 후보.** KAIST OSI Koopman 논문의 본 제안대로 역학 코어(예를 들어 논문이 쓴 Dinosaur)의 예보로 사전을 학습해 지금의 POD 사전을 바꾸는 것, Muon 계열 옵티마이저, SASSHA의 2차 최적화, MoE 희소 양자화로 0.25° 추론 비용 줄이기, FGN처럼 전 지구에 공통인 저차원 잡음을 `noise_lengths_km`에 긴 상관 길이로 추가하는 것이다. 모두 시험하지 않았다.

## 검증 범위

`python -m pytest tests`로 55개 테스트를 실행했고 모두 통과했다. V3에서 가져온 격자·자료 분리, 전문가 선택과 미분, LoRA 보간과 동결, 극점 처리, 디스크 집계 테스트에 더해 다음을 시험한다.

- 잡음장: 모든 위도에서 단위 분산, 지정한 상관 길이, 극점의 단일 값, 멤버별 난수열의 재현성
- 시간 기억: 하삼각(인과성), 행 노름 1, 대각 원소가 √γ 이상, 정상성, 짧은 구간이 긴 구간의 앞부분과 같음, 닫힌 형태의 공분산이 충격 응답을 직접 더한 값과 일치
- 점수: CRPS 추정량 세 가지가 명시적 쌍 합과 일치, 보정된 정규 앙상블에서 공정 CRPS가 멤버 수와 무관, 순위 히스토그램, 대응 표본 비교
- 학습: 멤버가 자기 예측을 다시 입력함, 미래 정답이 다음 입력에 새지 않음, SAM 반경이 학습률을 따르고 갱신은 원래 가중치에서 출발함, 학습률 일정, 표본 재섞기, 어댑터 결합, 멤버가 묶음 크기와 무관함
- 물리 항: 단위와 부호, 지표 마스크, 보정된 앙상블이 퍼짐 때문에 불이익을 받지 않음
- 기후값: 합성 2년 자료에서 주기, 편차 크기, 시차 상관을 복원
- 선형 첫 추정: 구면 조화 변환의 왕복과 에너지 보존, 부분공간 안에서만 감쇠 지속을 대체함, 수축 없는 최대 랭크 적합이 최소제곱과 일치, 83개 장에 숨긴 감쇠 회전 모드 3쌍을 복원하고 `s`가 이론상의 잡음 바닥과 12% 안에서 일치, 전파자를 넣기 전에는 기존 출력과 같고 체크포인트에 저장됨
- 계절 라우팅: 가중치가 0이면 기존 라우터와 같은 출력, 한 지역의 계절 항이 그 지역의 선택만 바꿈, 위도 항이 두 반구를 반대로 움직임, 한 묶음 안의 사례가 서로 다른 계절이어도 됨

확인하지 않은 것은 다음과 같다. 0.25° 격자에서의 학습·추론·메모리와 선형 전파자 적합, 기본 설정의 긴 학습, 실제 Atlas 가중치 이식, GPU 실행, FGN 예보 채점.

자료 출처는 [WeatherBench 2](https://weatherbench2.readthedocs.io/en/latest/data-guide.html)의 ERA5와 GenCast 예보, [Natural Earth](https://www.naturalearthdata.com/)다. [ERA5 이용 조건 참고 파일](docs/reverse_era5_license.txt)을 함께 제공한다.
