# QuarterFNO V3.3 · 앙상블을 직접 학습하는 구면 신경 연산자

QuarterFNO V3의 확률 예보 부분을 다시 만든 버전이다. 목표는 GenCast([Price 외 2024](https://arxiv.org/abs/2312.15796))를 그 논문의 평가 방법으로 넘는 것이다.

**현재 상태.** 코드는 실제로 실행했다. 테스트 125개가 모두 통과한다. 5.625° ERA5로 CPU에서 학습한 모형을, 같은 격자로 내린 GenCast의 실제 2020년 예보와 같은 사례, 같은 채점 코드로 비교했다. **GenCast를 넘지 못했다.** 공정 CRPS의 격차는 V3.2의 3.1배에서 V3.3의 1.6배로 줄었다. GenCast보다 좋은 표적은 152개 가운데 하나도 없다. 기후값 예보보다는 15일까지 모든 표적에서 낫다. V3.2는 3일까지만 뚜렷이 나았다. 수치는 [측정 결과](#측정-결과)에 있다. GPU에서는 실행하지 못했다. 가중치와 기상 자료는 저장소에 넣지 않았다.

**요청으로 넣은 기법.** 개념 층, 가지치기, 가운데 단계 반복을 V3.2에 선택 기능으로 넣고 같은 조건에서 쟀다. 어느 것도 GenCast와의 격차를 줄이지 못했고 기본값은 모두 꺼져 있다. 개념 층은 CRPS를 2.5~3.9% 높였고, 2회 반복은 연산을 1.4배 쓰고도 차이가 없었으며(0.0%), 단계 가중치의 절반을 자르고 다시 맞춘 모형은 0.2% 높았다. 개념 층의 진단에서 앙상블의 퍼짐이 격자 규모에서는 부족하고 큰 규모에서는 지나치다는 것을 찾았다. 큰 구역 평균을 손실에 넣으면 큰 규모의 CRPS가 12~24시간에 6~34% 낮아지지만, GenCast와 비교하는 격자 칸 CRPS는 좋아지지 않는다(+0.9%).

## 약점 보강 루프: V3.2에서 V3.3으로

V3.2의 약점을 재고, 웹에서 방법을 찾고, 구조를 고치고, 같은 조건에서 다시 재는 과정을 네 번 돌렸다. 방법은 400~1,000회의 짧은 학습으로 2019년에서 고르고, 고른 것만 전체 학습을 해서 2020년 34개 사례로 GenCast와 비교했다. 2020년 점수로 방법을 고르지 않았다.

| 회전 | 잰 약점 | 찾은 방법 | 넣은 것 | GenCast 대비 공정 CRPS |
|---|---|---|---|---|
| 시작 | | | V3.2(아래의 ③) | 3.1배 |
| 1 | 12~24시간 오차가 크다. 학습한 해와 하지 않은 해의 오차가 거의 같아 과적합이 아니라 과소적합이고, 12시간 오차 분산의 절반이 격자 한두 칸 규모에 있다 | 적은 연산으로 GenCast 수준을 보고한 [U-Cast](https://arxiv.org/abs/2604.09041)와 [Otter](https://arxiv.org/abs/2606.26421)의 Muon, 결정론 사전 학습, 국소 합성곱. [Arcomano 외](https://par.nsf.gov/servlets/purl/10287977)의 닫힌 해 국소 모형 | Muon, 위도 띠의 국소 첫 추정(궤적 3회 반복), 결정론 사전 학습, 매듭 이어받기 | 2.3배 |
| 2 | 고산 지역이 크게 약하다. 12시간 오차가 그 지역 평년 편차의 비율로 티베트 고원 0.53, 전 지구 0.33이다. 해상도와 이류 보간은 이 단계의 병목이 아니었다 | 위치마다 학습되는 지형 편향을 쓴 [AtmoNAT](https://gmd.copernicus.org/articles/19/11149/2026/), 지역을 나눠 정밀화한 [OneForecast](https://arxiv.org/abs/2502.00338), 원격 상관 주의 집중의 [TelePiT](https://arxiv.org/abs/2506.08049), 층마다 변조로 들어가는 잡음의 [FGN](https://arxiv.org/abs/2506.10772) | 격자 칸별 회귀, 넓은 줄기와 지역·계절 변조, bf16 | 2.0배 |
| 3 | 5일 이후가 약하다. 앙상블 평균이 설명하는 기후값 편차의 분산이 10일에 GenCast 41%, 1회전 모형 5%이고 15일에 19% 대 0%다. 30스텝을 굴린 갱신도 4회뿐이다 | 결정론 학습을 길게 하는 [Sonny-ENS](https://arxiv.org/pdf/2611.01614)의 배분, [Searth Transformer](https://arxiv.org/abs/2601.09467)와 [Aurora](https://arxiv.org/abs/2405.13063)의 긴 롤아웃 학습, [닫힌 해 출력층](https://arxiv.org/abs/2510.04606) | 묶음 1개의 잦은 갱신, 긴 학습(한 스텝 10,400회, 롤아웃 1,620회), 단계별 학습률 | 1.8배 |
| 4 | 12~72시간이 여전히 GenCast의 2배 이상이다. 신경망에 남은 오차의 일부를 운동 방정식이 예측한다 | 저해상도 역학 모형과 기계 학습을 합친 [Arcomano 외 2022](https://doaj.org/article/2f149eae2cb04ebd9c87e534fa378e53), 역학 코어를 신경망에 넣은 [NeuralGCM](https://arxiv.org/abs/2311.07222) | [역학 코어](#역학-코어)의 예보를 두 회귀와 신경망에 입력, 한 스텝 11,400회 추가 학습 | 1.6배 |

**요청하신 지역 분할과 연결.** 티베트 고원 같은 극단적인 지역의 특징을 따로 나누고, 그 지역을 주변과 전 지구에 연결해 달라는 요청은 2회전에서 다뤘다. 지역 분할은 격자 칸별 회귀로 넣었고 이득이 컸다. 신경망까지 포함한 모형에서 티베트 고원의 앙상블 평균 오차는 평년 편차의 비율로 24시간 0.87에서 0.43, 72시간 1.10에서 0.60으로 줄었다. 전 지구도 0.64에서 0.32, 0.91에서 0.52로 함께 줄어서, 고산 지역이 상대적으로 약한 것은 그대로다. 주변 연결은 국소 첫 추정과 격자 칸별 회귀의 이웃 8칸으로 들어 있다. 주변에서 전 지구까지를 거리별로 잇는 주의 집중 층도 따로 만들어 쟀지만 이득이 0.1~0.2%였다. 먼 곳과의 연결은 그 층이 없어도 이미 있다. 티베트 고원에서 6,000 km 밖의 분석장을 기후값으로 가리고 예보하면 오차가 하루 예보는 6%, 3일 예보는 13%, 5~7일 예보는 20~25% 커진다([지역 분할과 연결의 효과](#지역-분할과-연결의-효과)). 4회전의 역학 코어는 운동 방정식을 거치는 연결이다. 산을 넘는 바람과 기압의 변화가 파동과 이류를 타고 주변으로, 이어서 먼 곳으로 퍼지는 것을 직접 계산한다. 코어가 없는 3회전 모형에서는 같은 조건의 증가가 1%, 5%, 16~18%였으므로, 코어를 넣은 뒤 먼 곳의 정보를 더 많이 쓰게 되었다.

**앞서 제안하신 계절·지역 MoE.** V3.3에서는 전문가를 고르는 대신 같은 지역·계절 정보로 층의 배율과 문턱을 바꾼다([넓은 줄기와 지역·계절 변조](#넓은-줄기와-지역계절-변조)). 전문가를 골라 모으고 흩는 비용이 없어서 같은 시간에 더 넓은 층을 쓸 수 있고, 400회 학습에서 CRPS가 4~5% 낮았다. 계층형 MoE와 계절 라우팅은 `trunk: routed`로 그대로 쓸 수 있다.

## V3에서 바뀐 점

V3는 다음 상태의 평균과 표준편차를 내고, 학습이 끝난 뒤 모든 지역과 시각에 공통인 83×83 상관행렬 하나로 잡음을 더해 앙상블을 만들었다. 학습은 평균 경로 하나만 따라갔다. V3.2부터는 신경망이 잡음장을 입력으로 받아 멤버를 직접 만들고, 그 멤버들의 CRPS로 학습한다. 표의 앞부분은 V3.2에서, 마지막 일곱 줄은 V3.3에서 바뀐 것이다. V3.3의 변경은 모두 설정으로 켜며, 끄면 V3.2와 비트 단위로 같은 결과를 낸다.

| 바뀐 점 | 이유 | 구현 |
|---|---|---|
| 출력이 평균·표준편차 대신 표본 하나다. 잡음장을 달리하면 다른 멤버가 된다 | 사후에 더하는 고정 상관 잡음은 흐름에 따라 달라지는 불확실성과 변수 사이의 물리적 관계를 담지 못한다 | [model.py](aerofno/v3/model.py) |
| 잡음은 구면 조화 공간에서 뽑은 등방성 가우스장 4개다. 상관 길이는 5000, 2500, 1250 km와 평탄 스펙트럼이다 | 위경도 격자 칸마다 독립으로 뽑은 잡음은 극 근처에서 지나치게 촘촘하다. GenCast가 확산 잡음에 쓴 방법이다 | [noise.py](aerofno/v3/noise.py) `SphereNoise` |
| 잡음이 예보 스텝 사이에 학습되는 시간 상관을 가진다 | 모형 오차는 12시간마다 새로 생기지 않고 며칠씩 이어진다. 서울대 DSBA의 DSSD 연산자를 예보 스텝 축에 적용했다. CPU 측정에서 5~10일의 CRPS가 1~2% 낮았다 | [noise.py](aerofno/v3/noise.py) `Memory` |
| 학습 목표가 거의 공정한 앙상블 CRPS다(α = 0.95, 멤버 2개) | 가우스 가정 없이 실제 멤버의 분포를 채점한다. GenCast보다 낮은 CRPS를 보고한 [FGN](https://arxiv.org/abs/2506.10772)과 [AIFS-CRPS](https://arxiv.org/abs/2412.15832)가 확산 대신 쓰는 방식이다 | [scores.py](aerofno/v3/scores.py), [objective.py](aerofno/v3/objective.py) |
| 학습 중에도 멤버마다 자기 잡음과 자기 예측을 따라 롤아웃한다 | V3는 평균 경로로 학습하고 추론에서는 잡음이 섞인 상태를 넣어, 학습과 추론의 입력 분포가 달랐다 | [objective.py](aerofno/v3/objective.py) `rollout` |
| 2×2, 4×4칸 면적 평균의 CRPS를 손실에 더한다 | 격자 칸별 CRPS는 주변 분포만 본다. GenCast가 평가에 쓰는 공간 풀링 CRPS를 학습 항으로 옮겼다 | [objective.py](aerofno/v3/objective.py) `pool` |
| 물리 항이 제곱 벌점에서 진단량의 CRPS로 바뀌었다 | 멤버마다 제곱 벌점을 주면 멤버들이 평균으로 모여 퍼짐이 줄어든다 | [physics.py](aerofno/v3/physics.py) |
| 변수 가중치는 기압에 비례하고, 2 m 기온 1, 나머지 지표 변수 0.1이다. 오차는 12시간 변화량의 크기로 나눈다 | GenCast가 GraphCast에서 가져온 가중치와 잔차 정규화다 | [objective.py](aerofno/v3/objective.py) `channel_weights` |
| 정규화 기준선이 격자별 계절·일주기 기후값이다 | V3는 변수마다 전 지구 평균 하나를 썼다. 학습 전 기준 예보의 15일 2 m 기온 오차가 8.8 K에서 2.3 K로 줄었다. CPU 측정에서 재섞기와 함께 CRPS를 평균 8.7% 낮췄다 | [codec.py](aerofno/v3/codec.py) `fit_stats` |
| 신경망이 보정하는 첫 추정이 감쇠 지속에서, 자료에 맞춘 선형 전파자로 바뀌었다 | 신경망 없이도 12시간 오차가 500 hPa 지오포텐셜 37%, 해면기압 30% 줄어든다. KAIST OSI의 Koopman 논문이 쓰는 연산자 적합 절차를 따랐다. 학습한 모형에서는 2~5일의 CRPS가 2% 낮아지고 12시간은 3% 높아졌다 | [propagator.py](aerofno/v3/propagator.py) |
| MoE 라우터가 지역마다 따로 도는 계절 주기와 반구별 계절을 본다 | V3의 라우터는 지역 비율과 예보 시간만 보았다. 같은 지역이라도 계절에 따라 다른 전문가를 쓸 수 있다. CPU 측정에서는 차이가 0.1% 미만이었다 | [experts.py](aerofno/v3/experts.py) `seasonal` |
| 학습 사례를 한 바퀴마다 새로 섞어 겹치지 않게 꺼낸다 | 매번 독립으로 뽑는 것보다 수렴률이 좋다. KAIST 윤철희 교수 연구실의 결과다 | [train.py](aerofno/v3/train.py) `reshuffled` |
| 학습률 예열과 코사인 감쇠 | V3는 학습률이 고정이었다. GenCast의 학습 설정과 같은 형태다 | [train.py](aerofno/v3/train.py) `schedule` |
| 선택형 SAM 단계. 반경은 학습률을 따라 줄어든다 | SAM은 포스텍 OPT, 반경 감쇠는 윤철희 교수 연구실의 결과를 따랐다. CPU 측정에서 12~72시간의 CRPS가 1~2% 낮았지만 학습 시간이 약 1.8배여서 기본값은 꺼 둔다 | [train.py](aerofno/v3/train.py) `update` |
| 선택형 개념 층. 망의 중간(B 단계 뒤)에서 12개 지역의 평균값을 물리량으로 진술하고 뒤 단계에 알려 준다 | 요청에 따라 포스텍 OPT의 개념 병목 논문을 옮겼다. 망이 중간에 무엇을 예상하는지 읽고 고쳐 줄 수 있다. CPU 측정에서 CRPS가 2.5~3.9% 높아져서 기본값은 꺼 둔다 | [model.py](aerofno/v3/model.py), [concepts.py](aerofno/v3/concepts.py) |
| 선택형 가운데 단계 반복. B와 C 단계를 같은 가중치로 여러 번 돈다 | 요청에 따라 How to Loop Your Transformer의 가운데 묶음 반복과 정규화한 재주입을 옮겼다. 매개변수를 거의 늘리지 않고 깊이를 늘린다. CPU 측정에서 2회 반복은 연산이 1.4배 들고 점수 차이가 없어서 기본값은 꺼 둔다 | [model.py](aerofno/v3/model.py) |
| 가지치기 도구. 학습이 끝난 모형의 단계 가중치를 잘라 내고 블록 단위로 다시 맞춘다 | 요청에 따라 포스텍 OPT의 가지치기 논문의 절차를 옮겼다. 절반을 자르고 다시 맞추면 CRPS가 0.2% 높아질 뿐이었다. 지금 구현은 연산량을 줄이지 않는다 | [prune.py](aerofno/v3/prune.py) |
| GenCast 방식 채점 도구 | V3에는 앙상블을 채점하는 코드가 없었다 | [scores.py](aerofno/v3/scores.py), [reference.py](aerofno/v3/reference.py), [evaluate.py](aerofno/v3/evaluate.py) |
| `TimeLinear`가 저랭크 보정을 가중치에 먼저 합친다 | 결과는 같고 행렬 곱이 세 번에서 한 번으로 준다 | [temporal.py](aerofno/v3/temporal.py) |
| **V3.3.** 첫 추정에 위도 띠마다의 국소 회귀를 더하고, 예보한 바람으로 궤적을 다시 계산하며 세 번 되풀이한다 | 12시간 오차의 절반이 격자 한두 칸 규모에 있었다. 첫 추정의 12시간 오차가 변수에 따라 16~53% 준다 | [local.py](aerofno/v3/local.py) |
| **V3.3.** 격자 칸마다 자기 회귀를 하나씩 더 가진다 | 티베트 고원과 안데스처럼 같은 위도의 다른 곳과 전혀 다른 지역이 있다. 요청에 따른 지역 분할이다. 24시간 첫 추정의 오차가 티베트 고원에서 30%, 안데스에서 23%, 전 지구에서 5% 준다 | [cells.py](aerofno/v3/cells.py) |
| **V3.3.** 대기의 운동 방정식을 푸는 작은 역학 코어의 예보를 두 회귀와 신경망에 넣는다 | 통계와 신경망이 자료만 보고 배우던 비선형 역학을 직접 계산한다. 위도 띠 회귀까지의 12시간 오차가 평균 15%, 지오포텐셜은 26~44%, 해면기압은 30% 더 준다 | [dynamics.py](aerofno/v3/dynamics.py) |
| **V3.3.** 계층형 MoE 대신 넓은 피드포워드 층 하나와 지역·계절·잡음 변조를 쓴다 | 토큰을 전문가별로 모으고 흩는 비용이 없어서 같은 시간에 폭을 96에서 256으로 넓힐 수 있다. 400회 학습에서 CRPS가 12시간 4%, 24시간 5% 낮았다 | [experts.py](aerofno/v3/experts.py) `WideLayer`, `Modulation` |
| **V3.3.** 가중치 행렬을 Muon으로 학습한다 | 600회 학습에서 12~24시간 CRPS가 같은 학습률의 AdamW보다 21~23%, 학습률을 네 배로 올린 AdamW보다 10% 낮았다 | [optim.py](aerofno/v3/optim.py) |
| **V3.3.** 멤버 하나의 결정론 학습으로 시작한다. 단계별 학습률, 매듭 이어받기도 넣었다 | 평균을 절반 비용으로 먼저 맞춘다. 600회 가운데 400회를 이렇게 쓰면 12~24시간 CRPS가 4~7% 낮았다 | [train.py](aerofno/v3/train.py), [temporal.py](aerofno/v3/temporal.py) `extend` |
| **V3.3.** 선택형 전 지구 연결 층. 칸마다 지구 128개 구역을 거리별로 참조한다 | 요청에 따라 넣었다. CRPS가 0.1~0.2% 낮아질 뿐이고 학습 시간이 약 40% 늘어서 기본값은 꺼 둔다 | [links.py](aerofno/v3/links.py) |

A·B·C·D 단계, 구면 조화 연산자, 역추적 이류, 다중 시간 LoRA, 극점 처리, 자료 형식은 V3와 같다. 계층형 MoE는 `trunk: routed`에 V3 그대로 남아 있다.

## 참고한 연구실 논문

[포스텍 OPT](https://opt.postech.ac.kr/publications.html), 서울대 DSBA([학회](https://dsba.snu.ac.kr/international-conference/), [학술지](https://dsba.snu.ac.kr/international-journal/)), [KAIST OSI](https://osi.kaist.ac.kr/publications/), [KAIST 윤철희 교수](https://chulheeyun.github.io/publication/)의 논문 목록을 읽고 다음과 같이 반영했다. 요청과 함께 따로 받은 논문도 같은 표에 넣었다.

| 논문 | 연구실 | 판단 |
|---|---|---|
| Dynamical State-Space Diffusion for Spatiotemporal Prediction (Lee, Kim, Kang, ICLR 2027, [arXiv 2611.06652](https://arxiv.org/abs/2611.06652)) | 서울대 DSBA | **반영.** 감쇠 진동 모드의 안정한 상태공간 모형으로 시간 상관 잡음을 만드는 연산자를 가져왔다. 원 논문은 확산 과정의 프레임 축에 쓰고, 여기서는 앙상블 멤버를 만드는 잡음장의 예보 스텝 축에 쓴다 |
| Critical Influence of Overparameterization on Sharpness-aware Minimization (Shin, Lee 외, UAI 2025, [arXiv 2311.17539](https://arxiv.org/abs/2311.17539)) | 포스텍 OPT | **선택 옵션으로 반영.** `training.sharpness`가 양수이면 SAM 단계를 쓴다. 이 논문은 SAM의 이득이 과매개변수화될수록 커진다고 보고한다. 이 모형은 자료에 비해 매개변수가 적다. 측정한 이득은 12~72시간에서 1~2%였고 5일 이후에는 없었다 |
| SASSHA (Shin, Lee 외, ICML 2025, [arXiv 2502.18153](https://arxiv.org/abs/2502.18153)) | 포스텍 OPT | 보류. 롤아웃을 통과하는 헤시안 대각 추정이 필요해 비용이 크다. SAM의 이득이 작아서 우선순위를 낮췄다 |
| Hardware-Native Joint Sparse-Quantization for Trillion-Scale Mixture-of-Experts (Lee, Lee, Alistarh, ICLR 2027, [arXiv 2610.02241](https://arxiv.org/abs/2610.02241)) | 포스텍 OPT | 보류. 순전파 시간의 약 63%가 MoE여서, 0.25° 추론 비용을 줄일 때의 후보다 |
| An Analysis of Concept Bottleneck Models: Measuring, Understanding, and Mitigating the Impact of Noisy Annotations (Park, Mun, Oh, Lee, NeurIPS 2025, [arXiv 2505.16705](https://arxiv.org/abs/2505.16705)) | 포스텍 OPT | **선택 옵션으로 반영.** 요청과 함께 받은 PDF로 본문을 읽었다. 망의 중간에 개념 층을 넣고, 논문의 불확실성 기반 개입을 진단으로 구현했다. 논문의 주제인 개념 라벨의 잡음은 여기서는 생기지 않고, 논문의 학습 처방인 SAM은 이미 있었다. 측정에서는 점수가 2.5~3.9% 나빠졌고, 불확실성 순서로 고른 개입이 무작위보다 낫지 않았다. 다만 이 층의 진단이 앙상블 퍼짐의 규모별 불균형을 드러냈다([개념 층의 효과](#개념-층의-효과)) |
| Rethinking Pruning Large Language Models: Benefits and Pitfalls of Reconstruction Error Minimization (Shin, Park, Lee, Lee 2024, [arXiv 2406.15524](https://arxiv.org/abs/2406.15524)) | 포스텍 OPT | **도구로 반영.** 요청과 함께 받은 PDF로 본문을 읽었다. 블록 단위 재구성, 전역 전파, 자기 생성 보정 자료를 구현했다. 재구성은 절반을 자른 손실을 1.0%에서 0.2%로 줄였다. 전역 전파는 차이가 없었고, 논문이 경고한 보정 자료 과적합은 보이지 않았다([가지치기의 효과](#가지치기의-효과)) |
| naPINN: Noise-Adaptive Physics-Informed Neural Networks (Kim, Kang, NeurIPS 2026 워크숍, [arXiv 2602.02547](https://arxiv.org/abs/2602.02547)) | 서울대 DSBA | 반영하지 않음. 큰 잔차의 가중치를 낮추는 신뢰도 게이트는 극한 현상의 가중치를 낮추고, CRPS가 적정 점수라는 성질을 깨뜨린다 |
| COMET (Park 외, NeurIPS 2026, [arXiv 2602.01635](https://arxiv.org/abs/2602.01635)) | 서울대 DSBA | 반영하지 않음. 시계열 이상 탐지용 코드북 방법이라 예보 손실에 쓸 자리가 없다 |
| Granularity Fusion Transformer (Park 외, Knowledge-Based Systems 2025) | 서울대 DSBA | 초록을 열람하지 못해 판단하지 않았다 |
| SGD with Shuffling: Optimal Rates Without Component Convexity and Large Epoch Requirements (Ahn, Yun, Sra, NeurIPS 2020), Tighter Lower Bounds for Shuffling SGD (Cha, Lee, Yun, ICML 2023) | KAIST 윤철희 | **반영.** 학습 사례를 복원 추출하던 것을 한 바퀴마다 새로 섞는 비복원 추출로 바꿨다. 여러 바퀴를 도는 긴 학습에서 수렴률이 좋다. CPU 측정에서는 한 바퀴도 돌지 않아 같은 사례의 반복만 없앤다 |
| Practical Sharpness-Aware Minimization Cannot Converge All the Way to Optima (Si, Yun, NeurIPS 2023) | KAIST 윤철희 | **반영.** 확률적 SAM은 반경이 고정이면 최적점의 근방까지만 수렴한다. `sharpness`를 최대 학습률에서의 반경으로 두고 학습률 일정에 비례해 줄인다 |
| AMUSE: Anytime Muon with Stable Gradient Evaluation (NeurIPS 2026), Schedule-Free Methods for Language Model Training (NeurIPS 2025), DASH: Warm-Starting Neural Network Training Without Loss of Plasticity (NeurIPS 2024) | KAIST 윤철희 | 보류. V3.3에서 넣은 옵티마이저는 AMUSE가 고친 변형이 아닌 보통의 Muon이다. 세 논문의 기법은 조정 실험이 따로 필요하다 |
| Learn from the Core, Fit to the Data: Deep Koopman Learning of the Atmosphere (Jeong, Cho, Yun, Ryu, ICLR 2027) | KAIST OSI | **일부 반영.** 받은 PDF로 본문을 읽었다. 이 논문은 전이 연산자의 특징(사전)을 고르는 데 쓴 표본으로 연산자까지 맞추면 랭크가 클수록 과적합한다는 것을 보이고, 역학 코어의 예보로 사전을 학습한 뒤 자료로는 연산자만 맞추자고 제안한다. 여기에는 논문이 기준선으로 쓴 조합을 가져왔다. 학습하지 않는 POD 사전 위에서 수축과 랭크 절단으로 연산자를 맞추고, 수축과 랭크는 적합에 쓰지 않은 구간에서 고른다. 그 연산자가 모형의 첫 추정이다. 코어로 학습한 사전은 구현하지 않았다. 대신 V3.3에서 넣은 [역학 코어](#역학-코어)의 예보를 첫 추정의 회귀에 직접 넣는다. 논문의 평가는 예보 오차가 아니라 VAMP-E 점수이므로, 예보 점수에 주는 효과는 아래에서 따로 쟀다. 같은 저자들의 선행 논문([arXiv 2507.07222](https://arxiv.org/abs/2507.07222))은 초록만 확인했다 |
| Remember, Don't Descend: Online Retrieval Episodic Memory for Test-Time Adaptation in Time-Series Forecasting (ICLR 2027) | KAIST OSI | 판단 보류. 같은 이유로 읽지 못했다 |
| MoHAVE: Mixture of Hierarchical Audio-Visual Experts ([arXiv 2502.10447](https://arxiv.org/abs/2502.10447), ICML 2025), Relaxed Recursive Transformers: Effective Parameter Sharing with Layer-wise LoRA (ICLR 2025) | KAIST OSI | 새로 가져온 것은 없다. 계층형 전문가 혼합과 공유 가중치 위의 LoRA는 V3에 이미 있는 구조다. MoHAVE의 초록은 입력 맥락에 따라 전문가 그룹을 골라 쓴다고 설명하는데, 이번에 넣은 계절·지역 라우팅도 맥락을 게이트에 직접 넣는다는 점에서 같은 방향이다. 초록만 확인했고 본문의 게이트 구조는 검토하지 않았다 |
| How to Loop Your Transformer: Loop Scaling, Specialization, and Parallel Inference (Ekbote 외 2026, [arXiv 2610.40325](https://arxiv.org/abs/2610.40325)) | 네 목록 밖(FAIR at Meta, MIT). 따로 받은 논문 | **선택 옵션으로 반영.** 받은 PDF의 본문을 결론까지 읽었고 부록은 읽지 않았다. 가운데 묶음 반복과 정규화한 재주입을 구현했다. 반복별 저랭크 보정과 병렬 반복은 넣지 않았다. 측정에서 2회 반복은 점수 차이가 없었다. 논문도 반복의 이득이 학습량이 많은 구간에서 난다고 보고한다([가운데 단계 반복의 효과](#가운데-단계-반복의-효과)) |

네 목록의 나머지 논문은 언어 모형, 검색, 연합 학습, 최적화 이론의 다른 주제여서 이번 목표와 거리가 멀었다. 개념 병목과 가지치기도 처음에는 같은 이유로 넣지 않았고, 요청을 받아 위의 두 편을 반영했다.

## 핵심 동작

모형은 12시간 간격의 기상장 두 장, 달력 정보, 잡음장에서 다음 12시간 상태의 표본 하나를 계산한다. 83개 변수를 모두 예측하고, 예측한 상태를 그다음 단계에 넣는다. 30회 반복하면 15일이다. V3.3의 설정은 [configs/v33.json](configs/v33.json), V3.2의 설정은 [configs/v3.json](configs/v3.json)이다. 이 절은 두 버전에 공통인 구조와 V3.2의 줄기를 설명하고, V3.3에서 더한 것은 뒤의 세 절에 있다.

| 처리 순서 | 역할 | 구현 |
|---|---|---|
| 입력 | 기후값에서 벗어난 편차, 12시간 변화량, 지리 6개, 달력 8개를 폭 96(V3.3은 256)으로 사상하고 잡음장의 선형 사상을 더한다 | [model.py](aerofno/v3/model.py) |
| A | 격자별 대칭 좌표와 대수 좌표, 12개 지역 토큰 교환, 2단계 전문가 선택(V3.3은 넓은 층 하나) | [quarter.py](aerofno/quarter.py), [experts.py](aerofno/v3/experts.py) |
| A → B | 경도 FFT와 위도 르장드르 변환으로 구면 조화 계수 계산. 같은 차수의 모든 방위 모드가 채널 혼합 행렬을 공유 | [atlas_sphere.py](aerofno/atlas_sphere.py) |
| B → C | 최근 두 시점의 바람과 기압 연직속도로 중간 시각을 추정해 구면·기압 좌표에서 출발 위치 역추적 | [atlas_sphere.py](aerofno/atlas_sphere.py) |
| C → D | 경도 순환과 극점 너머 180° 회전을 적용한 국소 합성곱 | [model.py](aerofno/v3/model.py) |
| D → 출력 | 은닉층에 잡음장의 선형 사상을 한 번 더 더하고, 83개 변수의 12시간 변화를 낸다. 물리 단위로 복원한다 | [codec.py](aerofno/v3/codec.py) |

출력은 `첫 추정 + s·δ`다. `δ`는 신경망의 출력이고 `s`는 첫 추정이 남기는 오차의 변수별 크기다. 첫 추정은 선형 전파자의 예보이고([선형 첫 추정](#선형-첫-추정)) V3.3은 이것을 국소 회귀로 더 고친다([국소 첫 추정과 격자 칸별 보정](#국소-첫-추정과-격자-칸별-보정)). 전파자를 끄면(`propagator_modes: 0`) 감쇠 지속 `ρ·x`와 `s = √(1−ρ²)`가 된다. `x`는 현재 편차, `ρ`는 변수별 12시간 시차 상관이다. 전파자가 이미 예보한 변화량은 별도의 선형 사상(`hint`)으로 줄기에도 알려 준다. 손실과 검증 점수는 `s`가 아니라 감쇠 지속이 남기는 크기 `√(1−ρ²)`로 나눈다. 그래서 첫 추정을 바꿔도 변수별 가중과 점수의 단위는 그대로다. 잡음은 줄기의 입력(`stir`)과 출력 직전의 은닉층(`spark`) 두 곳에 들어간다. 앞의 것은 연산자들이 흐름에 맞게 변형하고, 뒤의 것은 퍼짐의 크기를 직접 정한다. 두 사상 모두 `TimeLinear`여서 예보 시간에 따라 달라진다.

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

3~5번은 KAIST OSI의 Koopman 논문(Learn from the Core, Fit to the Data)이 전이 연산자를 맞추는 절차다. 이 논문은 맞춘 자료에서 고른 랭크가 검증 자료에서 무너진다는 것을 보였고, 그래서 선택과 `s`의 추정을 모두 적합에 쓰지 않은 구간으로 옮겼다. 1번의 POD 사전은 논문이 기준선으로 쓴 것이며, 편차에서 만든다는 점에서 선형 역모형([Penland와 Sardeshmukh 1995](https://doi.org/10.1175/1520-0442(1995)008%3C1999:TOGOTS%3E2.0.CO;2))의 사전과 같다. 2번의 두 시각 입력은 논문에 없는 선택이다. 논문의 본 제안인 역학 코어로 학습한 사전은 구현하지 않았다. V3.3의 [역학 코어](#역학-코어)는 사전이 아니라 예보 자체로 첫 추정에 들어간다.

## 국소 첫 추정과 격자 칸별 보정

선형 전파자가 놓치는 12시간 오차는 대부분 격자 한두 칸 규모에 있다. V3.3은 전파자의 예보를 두 단계로 더 고친 뒤 신경망에 넘긴다. 둘 다 최소제곱의 닫힌 해라서 훈련 자료를 한 번 훑으면 끝나고 경사 하강을 쓰지 않는다. 대기 모형의 국소 부분을 닫힌 해로 학습하는 방법은 [Arcomano 외 2022](https://par.nsf.gov/servlets/purl/10287977)를 따랐다.

**위도 띠의 공통 회귀**([local.py](aerofno/v3/local.py), `local_components`, `local_passes`). 칸마다 첫 추정의 오차를 그 칸의 기둥, 지난 12시간의 변화, 첫 추정, 12시간 동안 바람이 실어 오는 연직 기둥, 이웃 8개 기둥의 연직 주성분 32개로 회귀한다. 가중치는 위도 띠마다 한 벌이다. 코리올리 매개변수와 칸의 폭이 위도에 따라 다르기 때문이다. 동서 이웃은 남북 이웃과 비슷한 거리에 있는 칸으로 잡는다. 극 옆의 띠에서 바로 옆 칸(약 30 km)을 쓰면 반복 예보가 사흘 안에 그 띠에서부터 발산했다. 이 보정을 세 번 되풀이하고, 두 번째부터는 방금 낸 예보의 바람으로 궤적을 다시 계산한다. 반라그랑주 모형의 [반복 궤적 계산](https://www.ecmwf.int/sites/default/files/elibrary/2015/15302-numerical-sensitivity-ecmwf-model-semi-lagrangian-departure-point-iterations.pdf)과 같은 생각이다. 능형 계수는 훈련 구간의 마지막 10%에서 5일 반복 예보의 오차가 가장 작은 것을 고른다.

**격자 칸별 회귀**([cells.py](aerofno/v3/cells.py), `cell_components`, `cell_around`). 위도 띠의 공통 가중치는 같은 띠의 다른 곳과 전혀 다른 지역에 맞지 않는다. 티베트 고원에서는 500 hPa 아래의 층이 땅속이고, 안데스에서는 칸 하나에 산맥의 양쪽이 들어간다. 그래서 2,048개 칸이 각자 예측 변수 208개(역학 코어를 켜면 266개)의 회귀를 하나씩 더 가진다. 예보 기관이 관측소마다 모형 출력 통계를 맞추는 것([Glahn과 Lowry 1972](https://doi.org/10.1175/1520-0450(1972)011%3C1203:TUOMOS%3E2.0.CO;2))과 같은 방법이다. 예측 변수는 자기 기둥, 이웃 8개 기둥, 00시와 12시의 구분, 계절이다. 능형 벌점이 가중치를 0으로, 곧 위도 띠의 공통 회귀로 끌어당기므로 자료가 뒷받침하는 만큼만 띠에서 벗어난다. 이 단계가 있으면 신경망 출력에 곱하는 크기 `s`도 칸마다 따로 갖는다.

이 회귀들은 버퍼로 저장되고(역학 코어를 켰을 때 위도 띠 981만 개, 칸별 4,522만 개 수) 학습되는 매개변수가 아니다. 9년 자료에서 맞추는 데 CPU 2스레드로 위도 띠의 회귀가 8분, 칸별 회귀가 7분 걸렸다. 코어의 예보를 미리 저장해 두었을 때의 시간이다.

## 역학 코어

통계로 맞춘 첫 추정은 궤적을 빼면 상태에 대해 선형이다. 흐름이 자기 자신을 나르고 비트는 비선형 변화는 신경망이 자료만 보고 배워야 했다. [dynamics.py](aerofno/v3/dynamics.py)는 그 부분을 운동 방정식으로 직접 계산한다. 저해상도 역학 모형의 예보를 회귀에 넣으면 어느 한쪽보다 정확하다는 [Arcomano 외 2022](https://doaj.org/article/2f149eae2cb04ebd9c87e534fa378e53)와, 역학 코어를 신경망에 넣은 [NeuralGCM](https://arxiv.org/abs/2311.07222)의 방향이다. `core_truncation`이 0이면 꺼진다.

**방정식.** 정역학 원시 방정식의 소용돌이도, 발산, 가온도, 비습, 지표 기압의 로그를 삼각 절단 T31의 스펙트럼 변환법으로 푼다([Hoskins와 Simmons 1975](https://doi.org/10.1002/qj.49710142918)). 연직은 분석장의 13개 기압면을 가운데 둔 σ층 13개이고 차분은 [Simmons와 Burridge 1981](https://www.ecmwf.int/bibcite/reference/76415)을 따른다. 시간은 30분 간격의 반음해 도약법이다. 분석장을 σ층으로 옮기면 균형이 조금 깨져 중력파가 생기므로, 중력파 항의 시간 평균을 새 시각 쪽으로 치우치게(0.8) 해서 감쇠시킨다. 가장 짧은 파는 6시간의 e-감쇠 시간을 가진 ∇⁸ 확산으로 줄인다.

**수증기.** 비습은 바람을 따라 움직이고 공기를 가볍게 한다. 상대 습도 80%를 넘는 수증기는 2시간의 시간 규모로 응결해 비가 되고, 그 잠열이 유일한 가열이다. 복사, 난류, 대류, 지표 플럭스는 없다. 학습되는 수도 없다.

**예보로 옮기기.** 코어의 예보는 분석장에 코어가 계산한 변화를 더한 것이다. 기압면과 σ층 사이의 내삽 오차가 대부분 상쇄된다. 강수와 연직 속도는 코어의 값을 그대로 쓴다. 바람이 시간 간격의 한계를 넘어 발산한 멤버에는 "변화 없음"을 예보로 준다.

**첫 추정과 신경망에 넣는 방법.**

1. 코어의 평균 오차를 격자 칸마다 달력 항 8개로 맞춰 뺀다(`drift`). 가열이 거의 없는 코어라서 계절과 시각에 따라 체계적으로 틀린다.
2. 코어의 예보와 지금까지의 첫 추정의 차이를 위도 띠의 회귀와 격자 칸별 회귀의 예측 변수로 더한다. 회귀가 변수, 고도, 위도, 지역마다 코어를 얼마나 믿을지 정한다.
3. 마지막 첫 추정과 코어의 차이를 0에서 시작하는 선형 층(`advice`)으로 줄기에 알려 준다.

롤아웃에서는 멤버마다 자기 상태에서 코어를 다시 돌린다. 코어를 통과하는 기울기는 계산하지 않고, 차이를 상수로 두어 통계 첫 추정의 기울기가 그 자리를 대신한다. 첫 스텝에 쓸 예보는 분석장마다 한 번만 계산해 자료 폴더에 저장해 둘 수 있다([학습](#학습)).

**비용과 한계.** 32×64 격자에서 멤버 하나의 12시간 예보가 CPU 한 스레드로 약 0.25초다. 코어의 해상도는 5.625° 격자와 같고 대류, 복사, 난류가 없다. 그래서 도움은 중위도의 바람과 지오포텐셜에서 크고, 열대와 2 m 기온, 강수, 높은 고원에서는 작다([역학 코어의 효과](#역학-코어의-효과)).

## 넓은 줄기와 지역·계절 변조

`trunk: dense`이면 각 단계의 계층형 MoE 자리에 폭 1024의 피드포워드 층 하나가 들어가고, 지역과 계절은 정규화한 잠재장의 배율과 이동([FiLM](https://arxiv.org/abs/1709.07871))으로 작용한다([experts.py](aerofno/v3/experts.py) `WideLayer`, `Modulation`). 12개 지역마다 상수, 연주기, 반년주기가 있고, 연주기에 위도의 사인을 곱한 항이 두 반구의 계절을 가른다. 라우터가 받던 것과 같은 정보다. 이동은 은닉 유닛의 문턱을 옮기므로 지역과 계절에 따라 다른 유닛이 켜진다. 잡음장도 같은 방법으로 모든 단계에 들어간다. [FGN](https://arxiv.org/abs/2506.10772)의 방식이다. 모든 변조는 0에서 시작한다.

전문가를 골라 토큰을 모으고 흩는 비용이 없어져서 같은 시간에 폭을 96에서 256으로 넓힐 수 있다. 줄기는 `precision: bf16`으로 계산하고, 첫 추정과 출력층은 float32로 남긴다. `local_kernel`은 각 단계가 칸 주위 5×5를 보는 합성곱을 더한다.

`trunk: routed`는 V3.2의 계층형 MoE 그대로이고, V3.2의 설정 파일들이 이것을 쓴다.

## 주변과 전 지구의 연결

칸 하나가 받는 정보는 네 가지 거리에서 온다. 이웃 8칸은 국소 첫 추정과 5×5 합성곱, 12시간 동안 바람이 불어온 곳은 역추적 궤적, 대륙과 대양은 12개 지역 토큰의 교환, 전 지구는 선형 전파자의 모드 256개와 구면 조화 연산자다. [역학 코어](#역학-코어)의 예보에는 이 거리들이 이류와 파동으로 이어진 결과가 들어 있다.

[links.py](aerofno/v3/links.py)(`links`)는 이것을 한 층으로 명시한다. 칸마다 지구를 나눈 128개 구역의 평균에 주의를 기울이고, 헤드마다 1,000 km(주변)에서 20,000 km(전 지구)까지 학습되는 도달 거리를 가진다. 구역마다 학습되는 키가 있어서 특정한 먼 곳을 부를 수도 있다. 원격 상관을 주의 집중으로 넣은 [TelePiT](https://arxiv.org/abs/2506.08049)를 참고했다. 측정한 이득이 0.1~0.2%뿐이어서 기본값은 꺼 둔다([지역 분할과 연결의 효과](#지역-분할과-연결의-효과)).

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
       + 0.25 · 개념 CRPS          (개념 층이 있을 때만. 아래 "개념 층")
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

## 개념 층

`architecture.concepts`에 변수 이름을 적으면 망의 중간, B 단계 바로 뒤에 개념 층이 생긴다. 기본값은 빈 목록이고 그때는 층이 없다. 포스텍 OPT의 개념 병목 논문([Park 외, NeurIPS 2025](https://arxiv.org/abs/2505.16705))을 계기로 넣었다. 구현은 [model.py](aerofno/v3/model.py)와 [concepts.py](aerofno/v3/concepts.py)에 있다.

1. **개념.** 12개 지역마다 지정한 변수의 다음 상태를 면적 가중으로 평균한 값이다. 단위는 정규화한 편차다. 측정에는 GenCast 점수표의 19개 변수를 지정했으므로 개념이 228개다. 참값은 검증 시각의 분석장에서 그대로 계산된다.
2. **진술.** 지역별로 평균한 잠재 벡터에서 선형 층 하나로 읽는다. 첫 추정이 이미 함의하는 값에 더하는 형태이고, 더하는 양의 단위는 개념마다 훈련 구간에서 잰 첫 추정 주변의 퍼짐(`concept_scale`)이다.
3. **전달.** 진술한 개념을 0으로 초기화한 선형 층으로 격자에 되돌려 C, D 단계에 알려 준다. 처음에는 개념 층이 없는 모형과 출력이 같다. 기존 경로는 그대로 남으므로 엄밀한 병목이 아니라 잔차 경로가 있는 개념 층이다. 228개 수만 통과시키는 엄밀한 병목은 격자 세부를 버리므로 예보에는 쓸 수 없다.
4. **학습.** 멤버들이 진술한 개념을 참값에 대한 CRPS로 채점해 손실에 `loss.concept`(0.25)만큼 더한다. `training.concept_teacher`가 양수이면 학습 중 그 비율의 개념을 참값으로 바꿔서 뒤 단계에 알려 준다. 뒤 단계가 들은 개념에 의존하게 만드는 방법이다(Concept Embedding Models, Espinosa Zarlenga 외, NeurIPS 2022의 무작위 개입 학습). 채점은 언제나 망이 스스로 진술한 값으로 하고, 검증과 추론에서는 참값을 넣지 않는다.
5. **개입.** `forward(..., guide, known)`으로 일부 개념을 주어진 값으로 바꿔서 뒤 단계에 알려 줄 수 있다. [concepts.py](aerofno/v3/concepts.py)를 실행하면 예보 스텝마다 개념의 일부를 참값으로 바꿨을 때의 점수를 잰다. 논문의 불확실성 기반 개입처럼 멤버 사이의 퍼짐이 큰 개념부터 고르거나(`spread`), 무작위로 고른다(`random`). 이 진단은 예보 시점 이후의 분석장을 쓰므로 그 점수는 개념 층의 성질이지 예보 성능이 아니다.

논문의 주제는 사람이 붙인 개념 라벨의 잡음이다. 여기서는 라벨이 분석장에서 계산되고 검증도 같은 분석장으로 하므로 라벨 잡음 문제는 생기지 않는다. 논문의 학습 단계 처방인 SAM은 `training.sharpness`로 이미 있다.

## 가지치기

[prune.py](aerofno/v3/prune.py)는 학습이 끝난 모형의 가중치를 잘라 내고, 남은 가중치를 원래 모형에 다시 맞춘다. 포스텍 OPT의 논문([Shin 외 2024](https://arxiv.org/abs/2406.15524))이 정리한 절차를 따랐다.

1. **대상.** 네 단계 안의 선형 층, 곧 지역 주의, 사영, 전문가다. CPU 측정 모형에서는 394만 매개변수 중 243만 개(61.5%)이고 그 97%가 전문가의 가중치다. 자른 모형에서는 층마다 불리언 `mask`가 생긴다. 마스크는 저랭크 시간 보정을 합친 뒤의 가중치에 곱하므로, 모든 예보 시간에서 같은 자리가 0이고 이어서 학습해도 0으로 남는다. 저랭크 인자 122만 개(31%)는 그대로 저장한다.
2. **기준.** `magnitude`는 층마다 크기가 작은 가중치를 자른다. `wanda`는 출력마다 |가중치| × 입력 노름이 작은 가중치를 자른다(Sun 외, ICLR 2024). 크기는 30개 예보 스텝에 걸쳐 평균한 합친 가중치의 크기다.
3. **블록 단위 재구성.** 단계 하나를 블록으로 보고, 같은 입력에 대해 원래 단계의 출력과의 제곱 오차를 Adam으로 줄인다. 설정은 논문과 같다. 10 에폭, 배치 8, 학습률 2e-4에서 0까지 선형 감쇠, 가중치 감쇠와 기울기 자르기 없음이다.
4. **전역 전파.** `--inputs dense`이면 각 단계의 입력을 원래 모형이 전파한 값으로 쓴다. `--inputs pruned`이면 앞에서 이미 자르고 맞춘 단계들이 전파한 값을 쓴다.
5. **보정 자료.** `--calibration analyses`는 훈련 구간의 분석장을 쓴다. `generated`는 원래 모형이 스스로 만든 상태, 곧 자기 예보의 상태를 쓴다. 예보의 두 번째 스텝부터 모형은 자기 출력을 입력으로 받으므로, 언어 모형이 스스로 생성한 글에 해당하는 것이 이 상태다.
6. **보고.** 단계별 재구성 오차를 보정 자료와 검증 연도의 예보 상태에서 따로 잰다. 오차는 원래 모형의 단계 출력에 대한 상대 제곱 오차다. `--validate`를 주면 학습 때와 같은 검증 CRPS도 두 모형에 대해 잰다.

논문의 층 단위 재구성(SparseGPT)과 교차 블록 재구성은 구현하지 않았다. 지금 구현에서 가지치기는 파일 크기도 연산 시간도 줄이지 않는다. 가중치를 0이 든 밀집 행렬로 저장하고 마스크를 더하므로 파일은 오히려 4% 커지고(59.6 MB에서 62.1 MB), 행렬 곱도 밀집 연산이다. 희소 저장과 희소 연산은 구현하지 않았다. 여기서 재는 것은 가중치를 절반 없앴을 때 예보 점수가 얼마나 변하는가이다.

## 가운데 단계 반복

`architecture.loops`가 2 이상이면 가운데 두 단계 B와 C를 같은 가중치로 그 횟수만큼 반복한다. 기본값은 1이고 그때는 반복이 없다. 받은 논문 How to Loop Your Transformer([Ekbote 외 2026](https://arxiv.org/abs/2610.40325))의 방법을 이 구조에 옮겼다. 구현은 [model.py](aerofno/v3/model.py)에 있다.

1. **어디를 반복하는가.** 논문은 층 전체를 반복하는 방식이 같은 매개변수 수에서 가장 좋고, 학습 연산량이 제약일 때는 가운데 블록만 한 묶음으로 반복하는 방식(middle-stack)이 연산량 대비 이득이 가장 크다고 보고한다. 이 프로젝트의 제약은 연산량이므로 가운데 방식을 골랐다. 논문의 규칙대로 블록 4개 중 처음과 마지막 ⌊4/3⌋ = 1개, 곧 A와 D는 한 번만 실행하고 B와 C를 한 묶음으로 반복한다. 2회 반복이면 단계 호출이 4번에서 6번으로 늘고, 매개변수는 정규화 이득 2 × 96개만 는다.
2. **반복 사이의 전달.** 두 번째 통과부터의 입력은, 첫 통과에 들어온 상태와 직전 통과가 내놓은 상태를 각각 RMS 정규화한 뒤 절반씩 더한 것이다. 논문은 반복마다 처음의 토큰 임베딩을 다시 넣어 주고 두 입력을 따로 정규화해 고정 비율로 섞으면, 그냥 이어서 반복하는 것보다 좋고 안정적이라고 보고한다. 논문의 임베딩에 해당하는 것이 여기서는 반복 구간에 처음 들어온 상태다. 논문은 학습되는 게이트도 비교했는데 고정 비율과 차이가 작아서 고정 비율을 썼다.
3. **반복 구간에 든 것.** B 단계, 궤적 이류 특징의 주입, C 단계다. 궤적 특징은 입력에서 한 번 계산하고 통과마다 다시 더한다. 개념 층이 있으면 마지막 통과의 B 뒤에서 한 번만 진술한다. 전문가 부하 손실은 통과에 대해 평균한다.
4. **넣지 않은 것.** 반복마다 다른 저랭크 보정은 넣지 않았다. 논문에서 그 이득은 2회 반복에서 0.0001 BPB로 거의 없고 4회 이상에서 뚜렷해진다. 병렬 반복(PLT)도 넣지 않았다. 토큰을 하나씩 생성할 때의 지연을 줄이는 방법이고, 직전 토큰의 은닉 상태를 받으므로 여기에 옮기면 직전 예보 스텝의 은닉 상태를 다음 스텝에 넘겨야 한다. 그러면 두 장의 상태만으로 다음 상태를 내는 지금의 구조가 아니게 된다.

QuarterFNO의 롤아웃은 그 자체가 같은 가중치를 예보 스텝마다 다시 쓰는 반복이다. 다중 시간 LoRA는 논문의 반복별 저랭크 보정 W + (α/r)·B⁽ˡ⁾A⁽ˡ⁾와 같은 꼴이고, 반복 번호 자리에 예보 스텝이 온다. 다만 A를 스텝끼리 공유하고 B를 기준 시각 7개 사이에서 보간한다.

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
| `transfer` | 계층형 MoE와 분기 게인, 잡음 사상, 첫 추정과 코어 사상, 개념 층, 반복 사이의 정규화, LoRA, 잡음 기억. Atlas 또는 V3.2 가중치 필요 |
| `lora` | A·B 행렬과 잡음 기억만 갱신. 기준 V3.2 전체 가중치 필요 |

```bash
# 새 모델. 기본 설정은 V3.3의 GPU용 설정(configs/v33.json)이다(아래 "GPU에서 실행")
python -m aerofno.v3.train --data data/atlas --grid data/grid.npz --mode joint --out runs/v33

# 아래 측정에 쓴 CPU용 설정. 1,214회 갱신하고, 2스레드에서 V3.2는 약 30분, V3.3은 첫 추정 적합까지 약 65분 걸린다
python -m aerofno.v3.train --data data/atlas --grid data/grid.npz --config configs/bench_cpu.json --device cpu --out runs/bench
python -m aerofno.v3.train --data data/atlas --grid data/grid.npz --config configs/bench_cpu_v33.json --device cpu --out runs/bench33

# 약점 보강 루프의 마지막 모형을 만드는 순서(CPU 2~4스레드로 모두 약 5시간 반).
# 3회전: 역학 코어 없이 한 스텝 예보를 10,400회 학습한다
python -m aerofno.v3.train --data data/atlas --grid data/grid.npz --config configs/bench_cpu_v33_long.json \
    --device cpu --out runs/v33_long
# 4회전: 역학 코어의 예보를 자료 폴더에 저장한다. 생략하면 필요할 때마다 다시 계산한다
python -m aerofno.v3.dynamics --data data/atlas --grid data/grid.npz --config configs/bench_cpu_v33_core.json
# 코어를 더하고 첫 추정의 회귀를 다시 맞춘 뒤 한 스텝 예보를 11,400회 더 학습한다. 신경망의 가중치는 이어받는다
python -m aerofno.v3.train --data data/atlas --base runs/v33_long/model.pt --config configs/bench_cpu_v33_core.json \
    --device cpu --out runs/v33_core
# 여러 날을 이어 굴리는 롤아웃 학습 1,620회. core_truncation을 0으로 바꾸고 runs/v33_long에서 시작하면 3회전의 모형이다
python -m aerofno.v3.train --data data/atlas --base runs/v33_core/model.pt --config configs/bench_cpu_v33_rollout.json \
    --device cpu --out runs/v33_rollout

# 기존 32×64 Atlas의 가중치를 가져오는 경우
python -m aerofno.v3.train --data data/atlas --atlas results/atlas --mode transfer --out runs/transfer

# 전체 모델에서 시간 보정과 잡음 기억만 미세 조정하는 경우
python -m aerofno.v3.train --data data/atlas --base runs/v33/model.pt --mode lora --out runs/adapt
```

`run.json`에 설정과 검증 시각, 선형 전파자가 고른 수축과 랭크, `history.jsonl`에 손실 항목과 검증 기록을 남긴다. `model.pt`는 선택된 가중치다. V3와 달리 학습 뒤의 잡음 보정 단계가 없다. LoRA 전용 모드에서는 A·B 행렬과 잡음 기억을 `lora.pt`에도 저장하고, [checkpoint.py](aerofno/v3/checkpoint.py)가 적용할 기준 파일의 SHA-256을 확인한다. 체크포인트 형식은 `quarterfno-v3.2`이며 V3 체크포인트는 읽지 않는다. Atlas에서 가져올 때는 평균을 내던 출력 행만 옮기고 잡음 사상은 새로 시작하며, 선형 전파자는 Atlas의 정규화 통계 위에서 새로 맞춘다. 이 경로의 가중치 이식은 합성 파일로만 시험했고, 이식 뒤의 전파자 적합은 실행해 보지 않았다.

### V3.3의 학습 순서

약점 보강 루프에서 고른 것들이다. 모두 `training`과 `curriculum`의 설정이고, V3.2의 설정 파일들에서는 꺼져 있다.

- **결정론 사전 학습.** 커리큘럼 단계에 `"members": 1`을 주면 잡음 없이 멤버 하나를 평균 절대 오차로 학습한다. CRPS 학습(멤버 2개)의 절반 비용으로 평균을 먼저 맞추고, 그다음에 퍼짐을 배운다. [U-Cast](https://arxiv.org/abs/2604.09041)와 [Sonny-ENS](https://arxiv.org/pdf/2611.01614)의 순서다.
- **Muon**([optim.py](aerofno/v3/optim.py), `optimizer: muon`). 행과 열이 16 이상인 가중치 행렬은 운동량을 가까운 직교 행렬로 바꿔 갱신하고, 나머지(LoRA, 편향, 지역 토큰, 변조, 스펙트럼 계수)는 AdamW로 갱신한다.
- **작은 묶음.** 같은 사례 수라면 묶음 1개로 두 배 자주 갱신하는 편이 나았다.
- **단계별 학습률.** 모든 단계에 `peak`를 주면 단계마다 자기 최댓값에서 `lr_floor`까지 따로 내려간다. 주지 않으면 전체 갱신에 코사인 하나를 쓴다. 갱신 한 번이 비싸서 횟수가 적은 뒤 단계가 감쇠의 끝부분만 받는 것을 막는다.
- **매듭 이어받기**(`extend_knots`). 짧은 롤아웃만 학습한 다중 시간 LoRA는 그보다 먼 매듭이 0으로 남아 있다. 단계가 끝날 때 마지막으로 학습한 매듭의 값을 먼 매듭에 복사한다. `--base`로 이어 학습할 때는 기준 모형이 이미 학습한 매듭을 건드리지 않는다.

### GPU에서 실행

GPU용 설정은 두 가지다.

- **[configs/v33.json](configs/v33.json)**(기본값). V3.3의 구조에 긴 학습을 붙인 것이다. 2010~2018년으로 학습하고 2019년으로 검증한다. 묶음 4개로 29,300회 갱신하는데, 결정론 한 스텝 20,000회, CRPS 한 스텝 4,000회, 2·4·8·30스텝 롤아웃 3,000·1,500·600·200회 순서다. 구조와 순서는 CPU에서 고른 것이고, 횟수와 묶음 크기는 재 보지 않은 제안이다. `precision: bf16`은 이 형식을 지원하는 GPU(NVIDIA Ampere 이후)를 전제로 한다. 그 이전의 GPU에서는 `float32`로 바꾼다.
- **[configs/v3.json](configs/v3.json)**. 요청하신 V3의 확장 설정(2016~2018년 학습, 2019년 검증, 7단계 3,700회 갱신, 마지막 200회는 30스텝 롤아웃)을 V3.2의 구조로 옮긴 것이다. `--config configs/v3.json`으로 쓴다. 값이 같은 항목은 그대로 두었다.

| V3 확장 설정 | `configs/v3.json` | 비고 |
|---|---|---|
| `architecture` 14개 항목 | 같음 | 폭 96, 그룹 4 × 전문가 4, `checkpoint_stages: true` |
| `period` 2016-01-01, 2019-01-01, 2020-01-01 | 같음 | |
| `seed`, `batch: 1`, `lr`, `weight_decay`, `grad_clip`, `detach_every`, `validation_cases`, `curriculum`, `check_every`, `lead_weights`, `other_lead_weight` | 같음 | 갱신 한 번에 사례 1개를 멤버 2개로 굴린다 |
| `loss`의 `balance`, `mass`, `water`, `energy`, `hydrostatic` | 같음 | |
| `forecast`의 `steps`, `members`, `member_batch`, `seed` | 같음 | GPU에서는 명령줄의 `--member-batch`로 키운다 |
| `normalization_frames: 256` | `1024` | 격자 칸마다 기후값 8개를 맞추게 되어 표본을 늘렸다. 256으로 되돌려도 실행된다 |
| `noise_frames`, `noise_shrinkage`, `forecast.spatial_filter` | 없음 | 학습 뒤에 잡음을 보정하던 단계가 없어졌다 |
| `loss.mse` | 없음 | 평균의 MSE 대신 `loss.pooled`(풀링 CRPS)가 들어갔다 |
| 없음 | `noise_degree`, `noise_lengths_km`, `noise_pairs`, `propagator_degree`, `propagator_modes`, `seasonal_routing`, `members`, `fairness`, `lr_floor`, `warmup`, `sharpness`, `validation_members`, `climatology`, `propagator_frames`, `pool_factors`, `loss_channels`, `concepts`, `sparse`, `loops`, `concept_teacher`, `loss.concept` | 위 절들에서 설명한 V3.2의 새 항목. `concepts`는 빈 목록, `sparse`는 `false`, `loops`는 1이 기본값이어서 개념 층, 마스크, 반복이 없다. V3.3의 항목도 모두 끈 값으로 적혀 있다 |

```bash
# 0. CUDA용 PyTorch를 설치한 뒤, GPU 경로를 먼저 점검한다. GPU가 있으면 cuda 항목이 함께 실행된다
python -m pytest tests -k each_device -v

# 1. 자료: "사용법"의 준비 명령과 같다(약 5.5 GB). configs/v3.json만 쓰면 2016년부터 받아도 된다(약 2.5 GB)
python scripts/atlas_era.py --out data/atlas --start 2010-01-01 --stop 2021-01-16T12
python scripts/quarter_static.py --out examples/quarter
python scripts/wide_regions.py --out examples/quarter/regions.npz
python -m aerofno.v3.data --data data/atlas --source examples/quarter --out data/grid.npz

# 2. 역학 코어의 12시간 예보를 분석장마다 계산해 자료 폴더에 저장한다(configs/v33.json만 해당, 약 5 GB).
#    생략해도 학습은 되지만 회귀 적합과 한 스텝 학습이 코어를 매번 다시 돌린다
python -m aerofno.v3.dynamics --data data/atlas --grid data/grid.npz --config configs/v33.json --device cuda --batch 64

# 3. 학습
python -m aerofno.v3.train --data data/atlas --grid data/grid.npz --device cuda --out runs/gpu

# 4. GenCast와 같은 사례로 채점하고 비교한다
python -m aerofno.v3.evaluate --model runs/gpu/model.pt --data data/atlas --out runs/gpu/scorecard.npz \
    --device cuda --start 2020-01-01T00 --stop 2021-01-01T00 --stride 44 --block 4 \
    --leads 12 24 48 72 120 168 240 360 --members 50 --member-batch 50
python scripts/bench_table.py --reference reference/gencast_2020_64x32.npz --runs "V3.3=runs/gpu/scorecard.npz"
```

`--device`의 기본값은 CUDA가 있으면 `cuda`다. 정규화 통계와 첫 추정의 회귀는 CPU에서 맞춘 뒤 모형과 함께 GPU로 옮긴다. CPU 2스레드에서 약 20분 걸렸다. `history.jsonl`의 각 기록에 시작부터의 경과 시간(`seconds`)이 들어가고, GPU에서는 최대 메모리 사용량(`gpu_peak_gb`)도 남는다. `--tf32`를 주면 최근 NVIDIA GPU에서 float32 곱셈을 TF32로 계산해 빨라진다. 메모리가 부족하면 `checkpoint_stages`가 켜져 있는지 확인하고 `--member-batch`를 줄인다. 지원하는 장치는 CPU와 CUDA다. Apple GPU(MPS)에는 float64가 없는데 좌표 버퍼와 잡음 기억이 float64를 쓰므로, `--device mps`는 시작할 때 오류로 끝난다. 이 적합에서 주기억장치를 가장 많이 쓴다(정규화 통계와 선형 전파자는 9년치에서 최대 6.4 GB를 썼다. V3.3의 회귀까지 넣은 최댓값은 재지 않았고, 15 GB인 이 컨테이너에서 실행된다). GenCast의 자료 분할을 쓰려면 `period.start`를 `1979-01-01T00`으로 바꾸고 그 기간의 자료를 받는다.

**이 컨테이너에는 GPU가 없어 GPU에서는 실행하지 못했다.** 확인한 것은 세 가지다. 두 설정 모두 단계마다 갱신 한 번씩, 30스텝 롤아웃과 검증, 채점까지 CPU에서 끝까지 실행된다. `configs/v3.json`은 설정 그대로, `configs/v33.json`은 적합과 검증에 쓰는 사례 수를 줄여서 돌렸다. 학습 한 스텝, 검증, 앙상블 예보를 장치별로 돌리는 테스트가 CPU에서 통과한다. 테스트 전체를 돌리면서 장치를 지정하지 않고 텐서를 만드는 호출을 모두 기록해 보니, 모형을 만들 때의 매개변수와 버퍼(모형과 함께 옮겨진다), CPU에서 끝나는 통계 적합과 채점, 곧바로 모형의 장치로 옮기는 입력뿐이었다. GPU에서의 속도, 메모리, 수치 결과는 확인하지 못했으므로 0번 점검부터 실행하기를 권한다.

### 앙상블 예보

```bash
python -m aerofno.v3.predict --model runs/v33/model.pt --input data/atlas --init 2020-01-12T12 --out runs/forecast
python -m aerofno.v3.predict --model runs/v33/model.pt --adapter runs/adapt/lora.pt --input data/atlas --init 2020-01-12T12 --out runs/adapted-forecast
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

# 4. 예측 능력이 없는 기준선을 같은 사례로 채점한다
python -m aerofno.v3.climatology --data data/atlas --like reference/gencast_2020_64x32.npz \
    --out reference/climatology_2020_64x32.npz --first-year 2011 --last-year 2018 --window 2

# 5. 기후값 앙상블 대비 공정 CRPS를 예보 시간별로 그린다. matplotlib이 필요하다
python scripts/skill_figure.py --baseline reference/climatology_2020_64x32.npz --targets reference/gencast_2020_64x32.npz \
    --runs "V3.2=runs/bench/scorecard.npz" "GenCast=reference/gencast_2020_64x32.npz" --out runs/bench/skill.png
```

1번의 결과는 [reference/gencast_2020_64x32.npz](reference/gencast_2020_64x32.npz)에 넣어 두었다. 22일마다 연속 네 번의 초기 시각을 골라 68개 사례, 멤버 50개다. 같은 사례의 IFS ENS 점수표([reference/ifs_ens_2020_64x32.npz](reference/ifs_ens_2020_64x32.npz), `--dataset ifs_ens/2018-2022-64x32_equiangular_conservative.zarr`)도 있다. 두 기준을 서로 비교하면 GenCast가 152개 표적 모두에서 IFS ENS보다 CRPS가 낮게 나와(평균 14%) GenCast 논문과 같은 방향이다. 다만 IFS ENS를 자기 분석장이 아닌 ERA5로 채점했으므로 짧은 예보 시간에서 IFS ENS에 불리하다. 멤버 수가 다른 두 앙상블은 `--fair`로 공정 CRPS를 비교한다. `bench_table.py`는 두 실행을 서로 비교할 때에도 기준 점수표에 있는 변수만 쓴다. `scores`의 검정은 초기 시각별 CRPS 차이에 대한 대응 표본 검정이며, 연속 사례의 자기상관만큼 표본 수를 줄인다.

4번의 결과는 [reference/climatology_2020_64x32.npz](reference/climatology_2020_64x32.npz)에 있다. 예보하려는 시각과 같은 날짜(±2일), 같은 시각의 2011~2018년 분석장 40개를 멤버로 쓴다. 초기 시각보다 앞선 분석장만 쓰므로 예보 시점에 실제로 낼 수 있는 예보이고, 계절과 일주기만 알 뿐 지금의 날씨는 전혀 모른다. 어떤 예보 시간에서 이 앙상블보다 CRPS가 낮아야 그 시간에 예측 능력이 있다고 말할 수 있다.

### 규모별 퍼짐 진단

```bash
# 예보와 분석장을 같은 크기의 구역으로 평균한 뒤의 퍼짐/오차 비. 1이 보정이고, 1보다 크면 그 규모에서 멤버들이 지나치게 다르다
python scripts/spread_by_scale.py --model runs/bench/model.pt --data data/atlas --targets reference/gencast_2020_64x32.npz \
    --start 2020-01-01T00 --stop 2021-01-01T00 --stride 44 --leads 12 24 48 120 --out runs/bench/spread_by_scale.json
```

격자 칸, `--blocks`의 구역 크기(기본 2, 4, 8, 16칸), 전 지구 평균의 순서로 한 줄씩 낸다. 점수표의 퍼짐/오차 비는 격자 칸에서만 재므로, 멤버들이 큰 규모에서 함께 움직이는 정도는 이 진단으로 본다. `--out`의 파일에는 변수마다의 비와 구역 평균의 공정 CRPS가 들어 있다.

### 지역별 진단

```bash
# 바다, 낮은 육지, 티베트 고원 같은 지역마다 앙상블 평균의 오차를 그 지역의 평년 편차로 나눈 값. 모형 여러 개를 나란히 놓는다
python scripts/skill_by_place.py --model runs/a/model.pt runs/b/model.pt --data data/atlas \
    --start 2019-01-01T00 --stop 2020-01-01T00 --stride 29 --leads 12 24 72

# 한 지역의 예보가 얼마나 먼 곳의 정보를 쓰는지. 지역에서 --known km보다 먼 곳의 분석장을 기후값으로 바꾸고 예보한다
python scripts/reach.py --model runs/b/model.pt --data data/atlas --place "티베트 고원" \
    --start 2019-01-01T00 --stop 2020-01-01T00 --stride 29 --leads 12 24 72 120 --known 1500 3000 6000 10000
```

측정값은 [지역 분할과 연결의 효과](#지역-분할과-연결의-효과)에 있다.

### 개념 층과 개입 진단

```bash
# 개념 층을 넣어 학습한다. 이 설정은 CPU용 짧은 설정에 GenCast 점수표의 19개 변수를 개념으로 지정한 것이다
python -m aerofno.v3.train --data data/atlas --grid data/grid.npz --config configs/bench_cpu_concepts.json --device cpu --out runs/concepts

# 진단. 예보 스텝마다 개념의 30%를 참값으로 바꿔 알려 줬을 때의 점수다. --share 0이 같은 멤버로 만든 기준선이다
python -m aerofno.v3.concepts --model runs/concepts/model.pt --data data/atlas --out runs/concepts/told_0.npz \
    --share 0 --start 2020-01-01T00 --stop 2021-01-01T00 --stride 44 --leads 12 24 48 72 120
python -m aerofno.v3.concepts --model runs/concepts/model.pt --data data/atlas --out runs/concepts/told_30.npz \
    --share 0.3 --order spread --start 2020-01-01T00 --stop 2021-01-01T00 --stride 44 --leads 12 24 48 72 120
python -m aerofno.v3.scores runs/concepts/told_30.npz runs/concepts/told_0.npz --fair
```

진단의 멤버(기본 8개)는 한 배치로 돌린다. 멤버 사이의 퍼짐으로 개념을 고르기 때문이다. 스텝마다 순전파를 두 번 하므로 예보보다 두 배 느리다. 점수표 옆에 같은 이름의 `.json`이 생기고, 첫 스텝의 개념을 첫 추정, 개념 층의 진술, 완성된 예보의 지역 평균이 각각 얼마나 맞히는지가 들어 있다. 세 곳마다 앙상블 평균의 RMS 오차, 멤버의 퍼짐, 공정 CRPS이고 단위는 개념마다의 척도다.

### 가지치기

```bash
# 단계 가중치의 절반을 Wanda로 자르고, 원래 모형이 만든 예보 상태 128개로 단계별 재구성을 한다
python -m aerofno.v3.prune --model runs/bench/model.pt --data data/atlas --out runs/bench/sparse.pt \
    --sparsity 0.5 --criterion wanda --reconstruct --inputs dense --calibration generated --samples 128 --validate

# 자른 모형은 다른 모형과 같은 방법으로 예보하고 채점한다
python -m aerofno.v3.evaluate --model runs/bench/sparse.pt --data data/atlas --out runs/bench/sparse_scorecard.npz \
    --start 2020-01-01T00 --stop 2021-01-01T00 --stride 44 --block 4 \
    --leads 12 24 48 72 120 168 240 360 --members 50 --member-batch 10
```

`sparse.pt` 옆에 같은 이름의 `.json` 보고서가 생긴다. 자른 비율, 단계별 재구성 오차(보정 자료와 검증 연도의 예보 상태), `--validate`를 줬을 때의 검증 CRPS가 들어 있다. `--reconstruct`를 빼면 자르기만 한다.

## 측정 결과

모든 모형을 같은 조건에서 채점했다. 5.625° ERA5의 2010~2018년으로 학습하고 2019년으로 검증하고 방법을 골랐다. 채점은 2020년의 초기 시각 34개(22일마다 연속 2개), 멤버 16개, 예보 시간 8개다. GenCast와 IFS ENS는 멤버가 50개, 기후값 앙상블은 40개여서 모두 공정 CRPS로 비교했다. 표적은 WeatherBench 2의 5.625° GenCast 예보에 들어 있는 GenCast 점수표 변수 19개(지표 4개와 500·700·850 hPa의 5개 변수)와 예보 시간 8개의 조합 152개다. "유의"는 초기 시각별 차이의 대응 표본 검정에서 p < 0.05인 경우다. V3.3의 회전별 결과를 먼저 적고, 그 뒤의 절들은 V3.2와 선택 기능의 측정이다.

### V3.3: 회전별 결과

| 회전 | 첫 추정 | 신경망 | 학습 |
|---|---|---|---|
| 시작(③) | 선형 전파자 | 계층형 MoE, 폭 96, 매개변수 394만 개 | AdamW, 사례 2개 묶음으로 1,214회 |
| 1 | + 위도 띠의 국소 회귀 | 같음 | Muon, 사례 2개 묶음으로 1,214회. 처음 600회는 결정론 |
| 2 | + 격자 칸별 회귀 | 넓은 층과 지역·계절 변조, 폭 256, 매개변수 490만 개 | 1회전과 같음 |
| 3 | 같음 | 같음 | 사례 1개 묶음으로 한 스텝 10,400회, 롤아웃 1,620회 |
| 4 | + 역학 코어 | 같음, 코어를 읽는 층 하나 추가 | 3회전의 한 스텝 학습에서 이어서 한 스텝 11,400회, 롤아웃 1,620회 |

GenCast 대비 공정 CRPS의 평균 차이다. GenCast보다 좋은 표적은 어느 회전에도 없다. 4회전 모형은 12시간에서 가장 멀고(+95%) 예보가 길어질수록 가까워져서 15일에는 +6%이고, 그 가운데 500~850 hPa 남북풍은 +3%다. IFS ENS보다는 평균 31%, 15일에는 2% 높다.

| 모형 | 평균 | 더 좋은 표적 | 12 h | 24 h | 48 h | 72 h | 120 h | 168 h | 240 h | 360 h |
|---|---|---|---|---|---|---|---|---|---|---|
| IFS ENS | +19% | 0% | +54% | +34% | +22% | +17% | +10% | +8% | +5% | +4% |
| 시작(V3.2, ③) | +212% | 0% | +358% | +390% | +356% | +285% | +155% | +89% | +45% | +21% |
| 1회전 | +130% | 0% | +192% | +209% | +214% | +190% | +116% | +68% | +33% | +14% |
| 2회전 | +103% | 0% | +157% | +166% | +167% | +149% | +93% | +56% | +28% | +10% |
| 3회전 | +76% | 0% | +121% | +119% | +117% | +105% | +69% | +45% | +22% | +9% |
| 4회전 | +56% | 0% | +95% | +89% | +83% | +74% | +50% | +32% | +15% | +6% |

기후값 앙상블 대비 차이다. 0보다 낮아야 그 예보 시간에 예측 능력이 있다.

![기후값 앙상블 대비 공정 CRPS](docs/skill.png)

| 모형 | 평균 | 더 좋은 표적 | 12 h | 24 h | 48 h | 72 h | 120 h | 168 h | 240 h | 360 h |
|---|---|---|---|---|---|---|---|---|---|---|
| GenCast | −59.8% | 100% | −91.0% | −87.7% | −81.7% | −75.5% | −60.1% | −44.4% | −26.4% | −12.0% |
| IFS ENS | −55.7% | 100% | −86.0% | −83.4% | −77.7% | −71.3% | −56.1% | −40.2% | −22.4% | −8.9% |
| 시작(V3.2, ③) | −15.8% | 59% | −60.9% | −44.8% | −23.7% | −11.6% | −1.5% | +3.7% | +6.5% | +6.2% |
| 1회전 | −30.5% | 93% | −74.8% | −64.5% | −46.7% | −32.8% | −16.0% | −7.3% | −2.2% | +0.4% |
| 2회전 | −36.3% | 100% | −77.6% | −69.0% | −54.1% | −41.9% | −24.9% | −13.8% | −6.0% | −2.9% |
| 3회전 | −42.0% | 100% | −80.3% | −73.7% | −61.8% | −51.4% | −33.7% | −19.9% | −10.4% | −4.5% |
| 4회전 | −46.8% | 100% | −82.3% | −76.8% | −67.1% | −58.0% | −40.9% | −26.7% | −15.3% | −6.9% |

회전 사이의 변화다. 음수가 개선이고, 마지막 열은 50~1000 hPa의 8개 고도를 모두 넣은 352개 표적의 평균이다.

| 비교 | 평균 | 유의하게 좋은 표적 | 유의하게 나쁜 표적 | 12 h | 24 h | 48 h | 72 h | 120 h | 168 h | 240 h | 360 h | 모든 고도 평균 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 시작 → 1회전 | −20.7% | 99% | 0% | −35.8% | −36.0% | −30.4% | −24.1% | −14.7% | −10.6% | −8.2% | −5.4% | −19.9% |
| 1회전 → 2회전 | −9.7% | 98% | 0% | −11.5% | −13.2% | −14.2% | −13.6% | −10.7% | −7.1% | −3.9% | −3.3% | −9.1% |
| 2회전 → 3회전 | −11.2% | 99% | 0% | −13.6% | −16.5% | −17.6% | −16.8% | −11.9% | −7.0% | −4.7% | −1.7% | −9.4% |
| 3회전 → 4회전 | −10.2% | 99% | 0% | −11.5% | −13.2% | −14.8% | −14.4% | −11.1% | −8.7% | −5.5% | −2.6% | −11.8% |
| 시작 → 4회전 | −40.9% | 100% | 0% | −56.0% | −58.9% | −57.4% | −52.8% | −40.2% | −29.4% | −20.4% | −12.4% | −40.2% |

3회전은 구조를 바꾸지 않고 학습량만 늘린 것인데도 평균 11.2% 낮아졌다. 4회전의 변화에는 역학 코어와 한 스텝 학습 11,400회 추가가 함께 들어 있다. 코어만의 효과는 아래의 선별 실험(12시간 8.7%, 24시간 13.7%)과 첫 추정의 비교로 따로 잰 것이 전부다. 롤아웃 학습의 몫은 4회전에서 거의 없었다. 2019년 검증 CRPS가 한 스텝 학습 뒤의 0.5376에서 0.5370으로 0.1% 낮아졌을 뿐이다(12~72시간은 0.3~2.4% 개선, 5~10일은 0.9~1.3% 악화, 15일은 1.5% 개선). 검증은 사례 8개와 멤버 4개뿐이어서 1% 안팎의 차이는 잡음일 수 있다. 3회전에서는 롤아웃 학습이 3.6% 낮췄다.

공정 CRPS를 물리 단위로 적으면 다음과 같다.

| 변수 | 예보 시간 | GenCast | IFS ENS | 기후값 앙상블 | 시작(V3.2, ③) | 4회전 |
|---|---|---|---|---|---|---|
| geopotential_500 (m²/s²) | 24 h | 17.59 | 21.75 | 361.3 | 133.4 | 34.82 |
| geopotential_500 (m²/s²) | 120 h | 100.7 | 107.3 | 368.9 | 346.8 | 164.1 |
| geopotential_500 (m²/s²) | 360 h | 311.2 | 322.2 | 376.7 | 390.5 | 335.1 |
| temperature_850 (K) | 24 h | 0.1859 | 0.2811 | 1.569 | 0.7816 | 0.3625 |
| temperature_850 (K) | 120 h | 0.5671 | 0.6494 | 1.59 | 1.509 | 0.8556 |
| temperature_850 (K) | 360 h | 1.438 | 1.497 | 1.632 | 1.739 | 1.53 |
| 2m_temperature (K) | 24 h | 0.1368 | 0.3159 | 1.017 | 0.5783 | 0.2909 |
| 2m_temperature (K) | 120 h | 0.374 | 0.5037 | 1.035 | 1 | 0.601 |
| 2m_temperature (K) | 360 h | 0.877 | 0.9396 | 1.035 | 1.129 | 0.9633 |
| mean_sea_level_pressure (Pa) | 24 h | 20.75 | 28.39 | 317.7 | 147.4 | 39.79 |
| mean_sea_level_pressure (Pa) | 120 h | 102 | 108.8 | 321.9 | 317.7 | 165 |
| mean_sea_level_pressure (Pa) | 360 h | 280 | 289.8 | 325.9 | 344.3 | 296.4 |

퍼짐/오차 비다. 1이 보정된 앙상블이다.

| 모형 | 12 h | 24 h | 48 h | 72 h | 120 h | 168 h | 240 h | 360 h |
|---|---|---|---|---|---|---|---|---|
| GenCast | 0.97 | 0.96 | 0.93 | 0.93 | 0.93 | 0.95 | 0.99 | 1.00 |
| IFS ENS | 0.79 | 0.86 | 0.94 | 0.98 | 0.97 | 0.97 | 0.98 | 0.97 |
| 기후값 앙상블 | 0.96 | 0.96 | 0.96 | 0.97 | 0.96 | 0.95 | 0.95 | 0.95 |
| 시작(V3.2, ③) | 0.82 | 0.84 | 0.79 | 0.76 | 0.72 | 0.70 | 0.71 | 0.74 |
| 1회전 | 0.81 | 0.84 | 0.85 | 0.87 | 0.87 | 0.88 | 0.89 | 0.89 |
| 2회전 | 0.84 | 0.87 | 0.86 | 0.87 | 0.88 | 0.87 | 0.90 | 0.91 |
| 3회전 | 0.86 | 0.88 | 0.87 | 0.87 | 0.88 | 0.88 | 0.91 | 0.93 |
| 4회전 | 0.87 | 0.89 | 0.89 | 0.89 | 0.90 | 0.91 | 0.95 | 0.95 |

V3.2에서는 예보가 길어질수록 퍼짐이 모자랐다(5~15일 0.70~0.74). 4회전 모형은 12시간 0.87에서 15일 0.95로 모든 예보 시간에서 나아졌지만, GenCast(0.93~1.00)보다는 아직 퍼짐이 작다.

### 같은 해상도의 공개 모형과의 비교

격자 간격 5.625°에서 나온 공개 결과와 나란히 놓은 3일과 5일의 RMSE다. 위 다섯 줄은 [Rasp와 Thuerey 2021](https://arxiv.org/abs/2008.08626)의 표에서 옮긴 값이다. 그 논문과 여기는 평가한 해와 사례가 다르고, 여기의 값은 멤버 16개의 평균이라 결정론 예보보다 RMSE가 낮게 나온다. 그러므로 크기의 비교로만 읽는다.

| 모형 | 학습 자료 | 500 hPa 지오포텐셜 (m²/s²) | 850 hPa 기온 (K) | 2 m 기온 (K) |
|---|---|---|---|---|
| IFS T42 | 물리 모형 | 489 / 743 | 3.09 / 3.83 | 3.21 / 3.69 |
| IFS T63 | 물리 모형 | 268 / 463 | 1.85 / 2.52 | 2.04 / 2.44 |
| ResNet, ERA5만 | ERA5 37년 | 314 / 561 | 1.79 / 2.82 | 1.53 / 2.32 |
| ResNet, 사전 학습 후 직접 예보 | 기후 모형 150년 + ERA5 37년 | 268 / 523 | 1.65 / 2.52 | 1.42 / 2.03 |
| 운영 IFS | 물리 모형 | 154 / 334 | 1.36 / 2.03 | 1.35 / 1.77 |
| V3.2, 앙상블 평균 | ERA5 9년 | 632 / 766 | 2.62 / 3.06 | 1.92 / 2.22 |
| V3.3, 앙상블 평균 | ERA5 9년 | 228 / 391 | 1.25 / 1.86 | 1.05 / 1.43 |
| GenCast, 앙상블 평균 | ERA5 40년, 0.25° | 109 / 243 | 0.70 / 1.25 | 0.57 / 0.93 |

V3.3은 세 변수 모두 T42와 T63의 IFS, ResNet보다 오차가 작다. 운영 IFS와 비교하면 500 hPa 지오포텐셜은 3일에 1.5배, 5일에 1.2배이고 850 hPa와 2 m 기온은 더 작다. 다만 운영 IFS의 값은 다른 해의 결정론 예보이므로 기온에서 앞섰다고 말할 수는 없다. 같은 사례의 GenCast와는 1.5~2.1배의 차이가 남는다.

### 요소별 선별 실험

회전마다 여러 가지를 함께 바꿨으므로 위의 표는 그 묶음의 효과다. 요소 하나하나의 효과는 짧은 학습으로 따로 쟀다. 한 스텝 예보만 400~600회 학습한 뒤, 2019년에서 고르게 뽑은 초기 시각 48개에서 멤버 4개로 잰 정규화 CRPS의 변화다. 학습을 한 번씩만 했고 시드는 모두 같다.

| 바꾼 것 | 비교 대상 | 갱신 | 12 h | 24 h | 판단 |
|---|---|---|---|---|---|
| 학습률을 네 배로 올린 AdamW | V3.2의 AdamW | 600 | −14.1% | −12.0% | |
| Muon | V3.2의 AdamW | 600 | −22.6% | −20.8% | 채택 |
| 위도 띠의 국소 회귀(통과 1회) | Muon | 600 | −4.3% | −3.0% | 채택, 통과는 3회로 늘림 |
| 600회 가운데 처음 400회를 결정론으로 | Muon + 국소 회귀 | 600 | −4.3% | −6.8% | 채택 |
| 넓은 층과 변조, bf16 | 계층형 MoE | 400 | −4.1% | −5.2% | 채택 |
| 격자 칸별 회귀 | 넓은 층 | 400 | −5.4% | −5.7% | 채택 |
| 거리별 전 지구 주의 집중(`links`) | 넓은 층 + 칸별 회귀 | 400 | −0.1% | −0.2% | 선택 기능으로만 남김. 시간 약 1.4배 |
| 격자 칸별 신경망 변조(`places`) | 넓은 층 + 칸별 회귀 | 400 | +0.0% | +0.0% | 선택 기능으로만 남김 |
| 사례 1개 묶음으로 두 배 자주 갱신 | 사례 2개 묶음 | 800 | −1.0% | −1.5% | 채택 |
| 역학 코어 | 넓은 층 + 칸별 회귀 | 400 | −8.7% | −13.7% | 채택 |

짧은 학습의 이득이 긴 학습에서도 그대로 남는다는 뜻은 아니다. 다음은 시험했지만 이득이 없어서 코드에 넣지 않은 것이다. 롤아웃을 여러 구간으로 나눠 이어달리며 구간마다 갱신하는 학습(Searth Transformer의 relay)은 보통의 롤아웃 학습보다 나을 것이 없었다. 2019년 검증 CRPS 0.647에서 출발해 비슷한 연산을 쓰면, 8스텝 이어달리기 1,000회와 보통의 롤아웃 314회가 모두 0.633이었고 30스텝 이어달리기는 0.671로 나빠졌다. 출력층을 최소제곱의 닫힌 해로 다시 맞추는 것과, 지금의 상태에서 7일 이후를 바로 예측하는 선형 회귀도 이득이 없었다. 코어가 직전 12시간에 틀린 만큼을 회귀에 알려 주는 것은 첫 추정의 오차를 0.5% 줄이는 데 그쳤다.

### 지역 분할과 연결의 효과

**지역별 오차.** 앙상블 평균의 오차를 그 지역의 평년 편차로 나눈 값이다. 1이면 기후값과 같다. 2019년의 초기 시각 26개, 멤버 4개, 83개 변수의 평균이다([skill_by_place.py](scripts/skill_by_place.py)). 시작 모형은 고산 지역이 바다와 낮은 육지보다 뚜렷이 나빴고, 티베트 고원과 안데스의 3일 예보는 기후값보다도 나빴다.

| 지역 (칸 수) | 24 h 시작(③) | 24 h 2회전 | 24 h 3회전 | 24 h 4회전 | 72 h 시작(③) | 72 h 2회전 | 72 h 3회전 | 72 h 4회전 |
|---|---|---|---|---|---|---|---|---|
| 전 지구 (2048) | 0.640 | 0.399 | 0.357 | 0.321 | 0.913 | 0.675 | 0.592 | 0.520 |
| 바다 (1104) | 0.631 | 0.390 | 0.350 | 0.313 | 0.916 | 0.670 | 0.586 | 0.516 |
| 해안 (254) | 0.647 | 0.410 | 0.366 | 0.331 | 0.915 | 0.683 | 0.601 | 0.529 |
| 낮은 육지 (406) | 0.674 | 0.420 | 0.377 | 0.342 | 0.925 | 0.695 | 0.614 | 0.541 |
| 그 밖의 높은 육지 (100) | 0.711 | 0.442 | 0.399 | 0.358 | 0.948 | 0.698 | 0.618 | 0.537 |
| 티베트 고원 (11) | 0.868 | 0.494 | 0.459 | 0.428 | 1.096 | 0.716 | 0.640 | 0.595 |
| 로키·멕시코 고원 (6) | 0.729 | 0.413 | 0.379 | 0.346 | 0.992 | 0.709 | 0.608 | 0.532 |
| 안데스 (6) | 0.776 | 0.485 | 0.454 | 0.426 | 1.029 | 0.694 | 0.628 | 0.567 |
| 그린란드 (15) | 0.702 | 0.435 | 0.387 | 0.351 | 0.930 | 0.670 | 0.573 | 0.506 |
| 남극 고원 (146) | 0.736 | 0.453 | 0.401 | 0.354 | 0.968 | 0.760 | 0.665 | 0.556 |

모든 지역의 오차가 크게 줄었고, 티베트 고원과 안데스의 3일 예보도 이제 기후값보다 뚜렷이 낫다. 다만 고산 지역이 상대적으로 약한 것은 그대로다. 티베트 고원의 값을 전 지구의 값으로 나누면 24시간은 1.36에서 1.33, 72시간은 1.20에서 1.14로 조금 줄었을 뿐이다. 아래의 격자 칸별 회귀는 고산 지역에서 이득이 훨씬 컸지만, 그 뒤의 긴 학습과 역학 코어의 이득은 고산 지역에서 더 작았다.

**지역 분할: 격자 칸별 회귀.** 신경망을 빼고 첫 추정만 비교한 같은 비율이다. 화살표의 왼쪽이 위도 띠의 공통 회귀까지, 오른쪽이 격자 칸별 회귀를 더한 것이다.

| 지역 | 12 h | 24 h | 72 h |
|---|---|---|---|
| 전 지구 | 0.331 → 0.315 | 0.451 → 0.427 | |
| 티베트 고원 | 0.530 → 0.385 | 0.690 → 0.483 | 1.101 → 0.735 |
| 로키·멕시코 고원 | 0.422 → 0.338 | 0.542 → 0.440 | |
| 안데스 | 0.490 → 0.377 | 0.626 → 0.482 | |
| 그린란드 | 0.366 → 0.326 | 0.555 → 0.491 | |

티베트 고원의 오차가 12시간 27%, 24시간 30%, 72시간 33% 줄었다. 지표 변수의 이득은 전 지구에서도 크다. 2 m 기온의 RMSE가 12시간에 0.81 K에서 0.66 K로 줄었다. 신경망을 400회 학습한 뒤에도 이득이 남아서 CRPS가 12시간 5.4%, 24시간 5.7% 낮다.

**주변과 전 지구의 연결.** 격자 칸별 회귀의 예측 변수를 넓혀 보았다(2019년 12시간 오차).

| 더한 것 | 전 지구 | 티베트 고원 |
|---|---|---|
| 이웃 8칸까지(채택) | 0.3170 | 0.406 |
| + 두 줄, 네 줄 떨어진 칸 | −0.1% | −2.0% |
| + 전 지구 모드 32개 | +0.1% | +0.5% |
| + 자기 기둥의 성분을 24개에서 32개로 | −0.3% | −2.0% |

신경망의 네 단계에 거리별 전 지구 주의 집중 층(`links: 8`)을 넣으면 400회 학습에서 CRPS가 12시간 0.1%, 24시간 0.2% 낮아졌고, 갱신 한 번의 시간은 약 40% 늘었다. 24시간 이내와 짧은 학습에서만 쟀으므로 긴 예보 시간의 원격 상관에 주는 효과는 알 수 없다.

**예보가 실제로 쓰는 정보의 범위.** 연결 층의 이득이 작은 것이 모형에 먼 곳과의 연결이 없어서인지 확인했다. 티베트 고원에서 일정한 거리 안의 분석장만 주고, 그 밖은 그 날짜의 기후값으로 바꾼 뒤 예보했다([reach.py](scripts/reach.py), 4회전 모형, 2019년 초기 시각 26개, 멤버 4개). 값은 티베트 고원의 앙상블 평균 오차를 평년 편차로 나눈 비율이고, 괄호 안은 전 지구의 분석장을 모두 준 예보보다 커진 정도다.

| 분석장을 아는 범위 | 지구 면적 | 12 h | 24 h | 48 h | 72 h | 120 h | 168 h |
|---|---|---|---|---|---|---|---|
| 전 지구 | 100% | 0.375 | 0.428 | 0.527 | 0.595 | 0.693 | 0.820 |
| 10,000 km 안 | 61% | 0.391 (+4%) | 0.438 (+2%) | 0.542 (+3%) | 0.607 (+2%) | 0.728 (+5%) | 0.863 (+5%) |
| 6,000 km 안 | 31% | 0.397 (+6%) | 0.454 (+6%) | 0.597 (+13%) | 0.670 (+13%) | 0.868 (+25%) | 0.982 (+20%) |
| 3,000 km 안 | 12% | 0.409 (+9%) | 0.485 (+13%) | 0.714 (+35%) | 0.829 (+40%) | 0.960 (+39%) | 1.049 (+28%) |
| 1,500 km 안 | 5% | 0.440 (+17%) | 0.584 (+36%) | 0.848 (+61%) | 0.945 (+59%) | 1.049 (+52%) | 1.101 (+34%) |

하루 예보는 대부분 6,000 km 안의 정보로 정해지고, 3일 예보는 10,000 km까지, 5~7일 예보는 전 지구의 정보를 쓴다. 연결 층이 없어도 먼 곳과의 연결은 있다는 뜻이다. 같은 측정을 역학 코어가 없는 3회전 모형으로 하면 6,000 km 밖을 가렸을 때의 증가가 하루 1%, 3일 5%, 5~7일 16~18%로 더 작다. 코어를 넣은 뒤 먼 곳의 정보를 더 많이 쓰게 되었다. 다만 분석장과 기후값을 이어 붙인 경계에서는 바람과 기압의 균형이 깨지고, 코어는 거기서 생기는 파동도 계산한다. 4회전 모형의 12~24시간 증가에는 이 영향이 섞여 있을 수 있다.

### 역학 코어의 효과

먼저 코어만 놓고, 코어가 계산한 12시간 변화와 분석장의 변화 사이의 상관이다. 2019년의 초기 시각 243개에서 쟀고 어떤 보정도 하지 않은 값이다.

| 지역 | 500 hPa 고도 | 해면기압 | 500 hPa 기온 | 850 hPa 기온 | 500 hPa 동서풍 | 850 hPa 동서풍 | 700 hPa 비습 | 500 hPa 연직 속도 | 강수 | 10 m 동서풍 | 2 m 기온 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 전 지구 | 0.93 | 0.83 | 0.88 | 0.68 | 0.86 | 0.72 | 0.72 | 0.79 | 0.61 | 0.52 | 0.21 |
| 열대(남북 20° 안) | 0.53 | 0.30 | 0.59 | 0.35 | 0.75 | 0.52 | 0.59 | 0.59 | 0.52 | 0.24 | 0.12 |

신경망이 이미 아는 것인지도 먼저 확인했다. 2회전 신경망의 12시간 오차를 신경망 자신의 변화량과 코어의 변화량에 위도별로 회귀하고, 맞추지 않은 주(2019년)에서 쟀다. 코어를 더하면 오차가 평균 3.8%, 지오포텐셜은 10%, 해면기압은 7% 더 줄었다. 비습, 강수, 2 m 기온은 줄지 않았다. 신경망의 남은 오차 일부를 운동 방정식이 예측한다는 뜻이어서 코어를 넣기로 했다.

다음은 코어를 넣은 첫 추정의 12시간 오차를 넣지 않은 첫 추정의 오차로 나눈 값이다. 두 회귀를 같은 자료(2010~2018년)로 다시 맞춰 비교했고, 능형 벌점을 고르는 마지막 10% 구간에서 잰 오차다. 신경망은 들어 있지 않다.

| 지역 | 전체 83개 | 지오포텐셜 | 해면기압 | 동서풍 | 남북풍 | 기온 | 연직 속도 | 비습 | 강수 | 2 m 기온 |
|---|---|---|---|---|---|---|---|---|---|---|
| 전 지구 | 0.85 | 0.67 | 0.71 | 0.84 | 0.85 | 0.88 | 0.94 | 0.94 | 0.96 | 0.96 |
| 열대(20° 안) | 0.89 | 0.78 | 0.80 | 0.88 | 0.87 | 0.90 | 0.95 | 0.95 | 0.96 | 0.96 |
| 40~60° | 0.83 | 0.64 | 0.68 | 0.81 | 0.83 | 0.85 | 0.92 | 0.93 | 0.95 | 0.96 |
| 티베트 고원 | 0.93 | 0.75 | 0.87 | 0.93 | 0.94 | 0.95 | 0.98 | 1.00 | 0.97 | 0.99 |
| 안데스 | 0.92 | 0.79 | 0.81 | 0.92 | 0.94 | 0.94 | 0.97 | 0.98 | 0.95 | 0.96 |

이득은 중위도의 지오포텐셜, 해면기압, 바람에서 크다. 열대, 2 m 기온, 강수에서 작고, 티베트 고원과 안데스에서도 전 지구 평균의 절반이다. 코어에는 대류와 복사가 없고, 5.625° 격자의 매끄러운 지형 위에서 계산하기 때문으로 보인다. 신경망을 짧게 학습한 뒤에 남는 이득은 위의 표에 있다.

### V3.2: 비교한 구성

여기부터의 절은 V3.2의 측정이다. 채점 조건은 위와 같고, 학습은 모두 [configs/bench_cpu.json](configs/bench_cpu.json)의 1,214회 갱신이다. 비교한 구성은 넷이다.

- **V3**: zip 원본 코드를 같은 자료와 같은 커리큘럼으로 학습한 것
- **①**: 앙상블 직접 학습(구면 잡음장, 시간 기억, 앙상블 CRPS). 정규화는 V3처럼 변수별 전 지구 평균이다
- **②**: ① + 격자별 조화 기후값(정규화 표본 256 → 1024개) + 표본 재섞기
- **③**: ② + 선형 전파자 + 계절·지역 라우팅. `configs/bench_cpu.json` 그대로다. V3.2의 기본 구성이고 보강 루프의 출발점이다

### V3.2: GenCast와의 비교

GenCast 대비 공정 CRPS의 평균 차이다. 어느 구성도 152개 표적 가운데 GenCast보다 좋은 것이 없다.

| 모형 | 평균 | 더 좋은 표적 | 12 h | 24 h | 48 h | 72 h | 120 h | 168 h | 240 h | 360 h |
|---|---|---|---|---|---|---|---|---|---|---|
| IFS ENS | +19% | 0% | +54% | +34% | +22% | +17% | +10% | +8% | +5% | +4% |
| 기후값 앙상블 | +399% | 0% | +1197% | +849% | +514% | +342% | +160% | +82% | +36% | +14% |
| V3 | +246% | 0% | +308% | +346% | +369% | +343% | +241% | +165% | +109% | +84% |
| ① | +239% | 0% | +376% | +408% | +393% | +321% | +186% | +113% | +69% | +50% |
| ② | +215% | 0% | +345% | +387% | +369% | +296% | +161% | +91% | +46% | +23% |
| ③ | +212% | 0% | +358% | +390% | +356% | +285% | +155% | +89% | +45% | +21% |

### V3.2: 기후값 예보와의 비교

기후값 앙상블은 지금의 날씨를 전혀 모르는 예보다. 어떤 예보 시간에서 이보다 CRPS가 낮아야 그 시간에 예측 능력이 있다.

| 모형 | 평균 | 더 좋은 표적 | 12 h | 24 h | 48 h | 72 h | 120 h | 168 h | 240 h | 360 h |
|---|---|---|---|---|---|---|---|---|---|---|
| GenCast | −59.8% | 100% | −91.0% | −87.7% | −81.7% | −75.5% | −60.1% | −44.4% | −26.4% | −12.0% |
| IFS ENS | −55.7% | 100% | −86.0% | −83.4% | −77.7% | −71.3% | −56.1% | −40.2% | −22.4% | −8.9% |
| V3 | +6.9% | 42% | −65.0% | −49.4% | −20.9% | +2.3% | +31.8% | +44.2% | +52.1% | +60.5% |
| ① | −5.1% | 47% | −59.2% | −42.8% | −17.5% | −3.5% | +10.2% | +16.8% | +23.9% | +31.1% |
| ② | −14.9% | 55% | −62.0% | −45.3% | −22.1% | −9.8% | +0.5% | +4.6% | +7.1% | +7.9% |
| ③ | −15.8% | 59% | −60.9% | −44.8% | −23.7% | −11.6% | −1.5% | +3.7% | +6.5% | +6.2% |

GenCast와 IFS ENS는 15일까지 모든 표적에서 기후값 앙상블보다 낫다. ③은 3일까지 뚜렷이 낫고(−12%) 5일에는 같은 수준이며(−1.5%) 7일 이후에는 4~7% 나쁘다. V3는 3일부터 기후값보다 나쁘고 15일에는 60% 나쁘다. 따라서 V3와 비교한 5일 이후의 개선은 예측 능력이 생긴 것이 아니라, 기후값에서 멀어지던 예보가 기후값 근처에 머물게 된 것이다. 15일에 GenCast와의 차이가 21%로 줄어드는 것도 같은 이유다. 그 시간에는 GenCast도 기후값보다 12% 나을 뿐이다.

### V3.2: 구성 요소별 효과

같은 초기 시각끼리 짝지은 공정 CRPS의 상대 차이이고, 음수가 개선이다. 마지막 열은 50~1000 hPa의 8개 고도를 모두 넣은 352개 표적의 평균이다.

| 비교 | 평균 | 유의하게 좋은 표적 | 유의하게 나쁜 표적 | 12 h | 24 h | 48 h | 72 h | 120 h | 168 h | 240 h | 360 h | 모든 고도 평균 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ②의 시드만 변경 | +0.6% | 12% | 20% | −0.2% | +0.2% | +0.4% | +0.5% | +0.3% | +0.3% | +0.4% | +3.0% | +0.6% |
| V3 → ① | −3.4% | 49% | 39% | +16.8% | +13.8% | +5.0% | −5.0% | −14.9% | −16.4% | −13.9% | −12.2% | −2.0% |
| ① → ② | −8.7% | 91% | 1% | −5.9% | −4.2% | −5.4% | −6.3% | −8.5% | −9.9% | −12.7% | −16.3% | −7.9% |
| ② → ③ | −0.7% | 30% | 23% | +2.9% | +0.7% | −2.1% | −2.0% | −2.0% | −0.9% | −0.6% | −1.5% | −3.2% |
| V3 → ③ | −11.4% | 68% | 24% | +13.3% | +9.9% | −2.7% | −12.6% | −23.4% | −24.8% | −24.4% | −26.7% | −12.0% |
| 시간 기억(②에서 뺀 것과 비교) | −1.1% | 72% | 7% | +0.1% | −0.0% | −0.3% | −0.8% | −1.3% | −1.7% | −2.1% | −2.8% | −1.1% |
| ② + 계절·지역 라우팅 | −0.0% | 23% | 1% | −0.0% | −0.1% | −0.1% | −0.1% | −0.0% | +0.0% | −0.0% | +0.0% | −0.0% |
| ② + 선형 전파자(손실 단위를 고치기 전) | −0.7% | 31% | 25% | +2.7% | +0.6% | −2.1% | −2.2% | −2.1% | −1.0% | −0.4% | −1.4% | −3.2% |
| ② + SAM | −0.8% | 55% | 18% | −1.9% | −2.2% | −1.9% | −1.2% | −0.1% | +0.5% | +0.4% | +0.4% | −0.6% |

**먼저 첫 행의 시드 차이를 본다.** 구성은 그대로 두고 시드만 바꿔도 평균이 0.6% 달라지고, 표적의 12%가 유의하게 좋게, 20%가 유의하게 나쁘게 나온다. 예보 시간별 평균은 10일까지 0.5% 안에서, 15일에서는 3% 움직인다. 대응 표본 검정은 초기 시각의 표본 변동만 반영하고 학습의 무작위성은 반영하지 않는다. 그러므로 이 크기 이하의 차이와 이 정도의 유의 표적 비율은 구성의 효과라고 말할 수 없다.

아래는 ③, SAM, 시간 기억을 ②의 다른 시드와 비교한 것이다. 두 표에서 방향과 크기가 같은 것만 효과로 읽는다.

| 비교 | 평균 | 유의하게 좋은 표적 | 유의하게 나쁜 표적 | 12 h | 24 h | 48 h | 72 h | 120 h | 168 h | 240 h | 360 h | 모든 고도 평균 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ③ | −1.2% | 39% | 21% | +3.1% | +0.5% | −2.4% | −2.5% | −2.3% | −1.2% | −0.9% | −4.0% | −3.7% |
| SAM | −1.3% | 52% | 12% | −1.8% | −2.4% | −2.3% | −1.7% | −0.4% | +0.3% | +0.1% | −2.2% | −1.2% |
| 시간 기억(뺀 것과 비교) | −0.5% | 28% | 12% | −0.1% | +0.2% | +0.0% | −0.3% | −1.0% | −1.4% | −1.8% | +0.1% | −0.5% |

- **V3 → ③.** 평균 11.4% 낮다. 2일 이후에서 좋아지고 12시간과 24시간에서는 13%, 10% 나쁘다. 짧은 예보 시간의 열세는 퍼짐이 아니라 정확도에서 온다. ③의 앙상블 평균 RMSE는 12시간과 24시간에서 V3보다 14%, 11% 크다. V3는 평균 경로 하나를 MSE와 가우스 CRPS로 맞추고, V3.2는 멤버 2개의 CRPS만으로 평균과 퍼짐을 함께 배운다.
- **① → ②.** 격자별 조화 기후값, 정규화 표본 수, 재섞기를 함께 바꾼 것이다. 모든 예보 시간에서 4~16% 좋아졌고 표적의 91%에서 유의하다. 이 측정에서 가장 크고 분명한 개선이다. 세 변경을 따로 재지는 않았다.
- **선형 전파자(② → ③).** 2~5일에서 2% 좋아지고 12시간에서 3% 나빠진다. 두 시드와의 비교에서 같다. 152개 표적의 평균(−0.7%, −1.2%)은 시드 차이와 구별되지 않는다. 8개 고도의 평균으로 보면 2일에 지오포텐셜이 11%, 기온이 4% 좋아지고, 12시간의 바람과 습도, 지표 변수는 2~3% 나빠진다. 50·100 hPa 지오포텐셜은 12시간부터 14~22% 좋아져서, 모든 고도를 넣은 평균은 3.2% 낮다. 83개 변수 전체로 재는 2019년 검증 CRPS도 0.780에서 0.752로 낮아졌다. 퍼짐/오차 비는 2~7일에서 더 작아진다(아래 표).
- **손실 단위.** 손실 단위를 고치기 전의 코드로 학습한 전파자 실행과 ③의 차이는 모든 예보 시간에서 0.2% 이내다. 12시간이 나빠지는 것이 손실을 전파자의 잔차 크기로 나눈 탓이라는 추정은 맞지 않았다. 전파자 자체의 효과이고, 원인은 확인하지 못했다.
- **계절·지역 라우팅.** 모든 예보 시간에서 0.1% 미만이다. 0에서 출발하는 가중치가 1,214회 동안 일반 라우터 가중치의 약 1/3 크기까지만 자랐고, 같은 시드에서 출발했으므로 시드 차이보다도 작게 나온다. 효과가 있는지는 이 측정으로 알 수 없다. ③에는 켜져 있다.
- **시간 기억.** 5~10일에서 1~2% 낮고 두 시드에서 같다. 12~48시간에는 차이가 없고, 15일은 시드에 따라 −2.8%와 +0.1%로 갈린다. 기억의 매개변수는 초기값에서 0.01 미만으로만 움직였다. 따라서 이 차이는 학습된 기억이 아니라 초기 상관 구조(12시간 시차 상관 0.58)의 효과다.
- **SAM.** 12~72시간에서 1.2~2.4% 낮고 두 시드와의 비교에서 같다. 5일 이후에는 차이가 없다. 갱신마다 기울기를 두 번 계산해 학습 시간이 약 1.8배 들었다. 같은 시간을 일반 학습에 쓴 경우와는 비교하지 않았다. 기본값은 꺼 둔다.

### V3.2: 변수별 점수

공정 CRPS의 34개 사례 평균이다. 단위는 변수 이름 옆에 있다.

| 변수 | 예보 시간 | GenCast | IFS ENS | 기후값 앙상블 | V3 | ③ |
|---|---|---|---|---|---|---|
| geopotential_500 (m²/s²) | 24 h | 17.59 | 21.75 | 361.3 | 117.2 | 133.4 |
| geopotential_500 (m²/s²) | 120 h | 100.7 | 107.3 | 368.9 | 449 | 346.8 |
| geopotential_500 (m²/s²) | 360 h | 311.2 | 322.2 | 376.7 | 638.6 | 390.5 |
| temperature_850 (K) | 24 h | 0.1859 | 0.2811 | 1.569 | 0.8482 | 0.7816 |
| temperature_850 (K) | 120 h | 0.5671 | 0.6494 | 1.59 | 2.299 | 1.509 |
| temperature_850 (K) | 360 h | 1.438 | 1.497 | 1.632 | 3.188 | 1.739 |
| 2m_temperature (K) | 24 h | 0.1368 | 0.3159 | 1.017 | 0.6677 | 0.5783 |
| 2m_temperature (K) | 120 h | 0.374 | 0.5037 | 1.035 | 2.116 | 1 |
| 2m_temperature (K) | 360 h | 0.877 | 0.9396 | 1.035 | 3.781 | 1.129 |
| mean_sea_level_pressure (Pa) | 24 h | 20.75 | 28.39 | 317.7 | 132.8 | 147.4 |
| mean_sea_level_pressure (Pa) | 120 h | 102 | 108.8 | 321.9 | 384.2 | 317.7 |
| mean_sea_level_pressure (Pa) | 360 h | 280 | 289.8 | 325.9 | 411.9 | 344.3 |

### V3.2: 퍼짐과 오차

퍼짐/오차 비(1이면 보정된 앙상블)의 19개 변수 평균이다.

| 모형 | 12 h | 24 h | 48 h | 72 h | 120 h | 168 h | 240 h | 360 h |
|---|---|---|---|---|---|---|---|---|
| GenCast | 0.97 | 0.96 | 0.93 | 0.93 | 0.93 | 0.95 | 0.99 | 1.00 |
| IFS ENS | 0.79 | 0.86 | 0.94 | 0.98 | 0.97 | 0.97 | 0.98 | 0.97 |
| 기후값 앙상블 | 0.96 | 0.96 | 0.96 | 0.97 | 0.96 | 0.95 | 0.95 | 0.95 |
| V3 | 1.33 | 1.44 | 1.53 | 1.63 | 1.69 | 1.57 | 1.31 | 1.12 |
| ② | 0.83 | 0.87 | 0.88 | 0.85 | 0.79 | 0.75 | 0.73 | 0.74 |
| ②의 시드만 변경 | 0.85 | 0.89 | 0.89 | 0.88 | 0.84 | 0.81 | 0.82 | 0.84 |
| ②에서 시간 기억 제외 | 0.85 | 0.87 | 0.84 | 0.80 | 0.73 | 0.69 | 0.64 | 0.62 |
| ③ | 0.82 | 0.84 | 0.79 | 0.76 | 0.72 | 0.70 | 0.71 | 0.74 |

V3는 퍼짐이 과대하고 V3.2는 과소하다. ②의 15일 값은 시드에 따라 0.74와 0.84다. 시간 기억을 빼면 0.62로 더 작다. ③은 2~7일에서 ②보다 작고, 원인은 확인하지 않았다.

### 개념 층의 효과

③에 개념 층을 넣어 같은 자료, 같은 갱신 횟수, 같은 시드로 학습했다. 개념은 GenCast 점수표의 19개 변수 × 12개 지역 = 228개이고 `loss.concept`는 0.25다([configs/bench_cpu_concepts.json](configs/bench_cpu_concepts.json)). 둘째 실행은 학습 중 개념의 25%를 참값으로 바꿔서 뒤 단계에 알려 주었다(`concept_teacher` 0.25). 표는 ③과 비교한 공정 CRPS의 상대 차이이고 양수가 나빠진 것이다.

| 비교 | 평균 | 유의하게 좋은 표적 | 유의하게 나쁜 표적 | 12 h | 24 h | 48 h | 72 h | 120 h | 168 h | 240 h | 360 h | 모든 고도 평균 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ③ + 개념 층 | +3.9% | 1% | 91% | +7.1% | +5.4% | +4.4% | +4.0% | +3.4% | +2.6% | +2.2% | +2.1% | +2.6% |
| ③ + 개념 층, 학습 중 참값 25% 주입 | +2.5% | 3% | 82% | +0.8% | +0.1% | +1.1% | +2.1% | +3.8% | +3.7% | +3.4% | +4.8% | +2.3% |
| 참고: ② → ②의 시드만 변경 | +0.6% | 12% | 20% | −0.2% | +0.2% | +0.4% | +0.5% | +0.3% | +0.3% | +0.4% | +3.0% | +0.6% |

**개념 층은 이 측정에서 점수를 낮췄다.** CRPS가 평균 3.9%, 2.5% 높고 표적의 91%, 82%에서 유의하게 나쁘다. 시드만 바꿨을 때의 차이(0.6%, 20%)보다 훨씬 크다. 2019년 검증 CRPS도 0.752에서 0.773, 0.775로 높아졌다. 어느 실행도 GenCast와의 격차를 줄이지 못했다. GenCast 대비 CRPS는 ③이 +212%, 두 실행이 +226%, +218%다.

아래는 같은 19개 변수에서 앙상블 평균 RMSE와 퍼짐을 ③과 비교한 것이다.

| 실행 | 양 | 12 h | 24 h | 48 h | 72 h | 120 h | 168 h | 240 h | 360 h |
|---|---|---|---|---|---|---|---|---|---|
| ③ + 개념 층 | 앙상블 평균 RMSE | +4.8% | +3.9% | +2.0% | +1.1% | +0.5% | −0.3% | −0.2% | +0.3% |
| ③ + 개념 층 | 퍼짐 | −13.1% | −8.5% | −13.7% | −15.5% | −14.7% | −14.4% | −11.5% | −6.8% |
| ③ + 개념 층, 학습 중 참값 25% 주입 | 앙상블 평균 RMSE | −0.2% | −0.2% | −0.3% | −0.0% | +1.0% | +1.0% | +1.3% | +3.4% |
| ③ + 개념 층, 학습 중 참값 25% 주입 | 퍼짐 | −8.9% | −3.3% | −10.1% | −13.6% | −13.4% | −11.8% | −6.0% | +5.2% |

나빠진 주된 이유는 퍼짐이 줄어든 것이다. ③도 이미 퍼짐이 부족했는데(퍼짐/오차 비 0.70~0.84), 개념 층을 넣으면 퍼짐이 최대 16% 더 줄어 그 비가 0.61~0.81이 된다(참값을 주입한 실행의 15일만 퍼짐이 5% 늘었다). 참값을 주입한 실행은 3일까지 앙상블 평균의 정확도가 ③과 같고(0.3% 이내) 퍼짐만 줄었다. 주입하지 않은 실행은 12~24시간의 RMSE도 4~5% 크다. 퍼짐이 어디서 줄었는지는 아래의 정확도 진단과 [규모별 퍼짐](#규모별-퍼짐)에서 드러난다.

**개념 층이 아는 것.** 첫 스텝(12시간)의 개념을 세 곳에서 쟀다. 단위는 개념마다의 척도이고, 2020년 17개 사례와 멤버 8개에서 구했다. 오차는 앙상블 평균의 RMS 오차, 퍼짐은 멤버 표준편차의 RMS다. 첫 추정은 값이 하나여서 퍼짐이 없고 CRPS가 평균 절대 오차다.

| 실행 | 위치 | 앙상블 평균의 RMS 오차 | 표본 잡음을 뺀 오차 | 멤버의 퍼짐 | 퍼짐/오차 비 | 공정 CRPS |
|---|---|---|---|---|---|---|
| 모든 실행 | 첫 추정이 함의하는 값 | 1.144 | 1.144 | — | — | 0.906 |
| ③ | 완성된 예보의 지역 평균 | 1.376 | 1.065 | 2.462 | 1.90 | 0.738 |
| ③ + 개념 층 | 개념 층의 진술 | 1.153 | 1.115 | 0.834 | 0.77 | 0.634 |
| ③ + 개념 층 | 완성된 예보의 지역 평균 | 1.222 | 1.079 | 1.626 | 1.41 | 0.642 |
| ③ + 개념 층, 학습 중 참값 25% 주입 | 개념 층의 진술 | 1.147 | 1.106 | 0.858 | 0.79 | 0.624 |
| ③ + 개념 층, 학습 중 참값 25% 주입 | 완성된 예보의 지역 평균 | 1.163 | 1.042 | 1.461 | 1.33 | 0.610 |

- **지역 평균의 중심은 어느 것도 첫 추정보다 조금만 낫다.** 멤버 8개의 평균에는 멤버의 표본 잡음(퍼짐²/8)이 섞이므로 이를 뺀 오차로 비교한다. 완성된 예보는 첫 추정보다 6~9% 낮고(1.04~1.08 대 1.14), 개념 층의 진술은 2.5~3.3% 낮다(1.11~1.12). 12시간 뒤의 지역 평균에 관해서는 이 학습량의 신경망이 선형 첫 추정에 더하는 것이 작고, 망의 중간에서 읽은 진술에는 그 절반 이하가 들어 있다.
- **진술의 CRPS가 첫 추정보다 30% 낮은 것은 대부분 값 하나 대신 분포를 진술해서다.** 중심이 같고 퍼짐이 보정된 정규 분포의 CRPS는 평균 절대 오차의 71%다. 개념 층이 주로 배운 것은 첫 추정이 얼마나 틀릴 수 있는가이다.
- **③의 앙상블은 지역 평균에서 퍼짐이 지나치다.** 퍼짐/오차 비가 1.90이다. 격자 칸에서는 같은 12시간에 0.82로 부족했다([퍼짐과 오차](#v32-퍼짐과-오차)). 개념 층을 넣은 두 실행은 이 비가 1.33~1.41이고, 지역 평균의 CRPS가 ③보다 13~17% 낮다(0.738 대 0.610~0.642). 개념 층은 자기가 채점받는 양은 개선했다. 그런데 격자 칸의 퍼짐도 함께 줄어서(12시간의 비 0.82에서 0.69~0.75) 격자 칸으로 채점하는 표적에서는 나빠졌다. 이 불균형은 [규모별 퍼짐](#규모별-퍼짐)에서 따로 쟀다.

**개입.** 예보 스텝마다 개념의 일부를 그 시각의 참값으로 바꿔서 뒤 단계에 알려 준 결과다. 같은 멤버 잡음으로 아무것도 알려 주지 않은 예보와 비교한 공정 CRPS의 상대 차이다. 2020년 17개 사례, 멤버 8개, 5일까지이고 표적은 19개 변수 × 5개 예보 시간 = 95개다. 미래의 분석장을 쓰므로 예보 성능이 아니고, 뒤 단계가 개념을 얼마나 쓰는지를 재는 진단이다.

| 실행 | 알려 준 비율 | 고르는 순서 | 평균 | 유의하게 좋은 표적 | 유의하게 나쁜 표적 | 12 h | 24 h | 48 h | 72 h | 120 h |
|---|---|---|---|---|---|---|---|---|---|---|
| ③ + 개념 층 | 30% | 퍼짐이 큰 개념부터 | +0.6% | 12% | 29% | −0.0% | +0.1% | +0.3% | +0.6% | +2.1% |
| ③ + 개념 층 | 30% | 무작위 | +0.4% | 8% | 44% | −0.0% | +0.1% | +0.4% | +0.5% | +0.8% |
| ③ + 개념 층 | 100% | 전부 | +3.9% | 15% | 57% | −0.1% | +0.4% | +2.3% | +4.9% | +12.1% |
| ③ + 개념 층, 학습 중 참값 25% 주입 | 30% | 퍼짐이 큰 개념부터 | −1.1% | 57% | 0% | −0.1% | −0.6% | −1.1% | −1.4% | −2.4% |
| ③ + 개념 층, 학습 중 참값 25% 주입 | 30% | 무작위 | −1.7% | 82% | 1% | −0.5% | −0.8% | −1.5% | −2.2% | −3.6% |
| ③ + 개념 층, 학습 중 참값 25% 주입 | 100% | 전부 | +0.1% | 22% | 22% | +0.7% | +1.0% | +1.2% | +0.3% | −2.5% |

- **참값을 주입해 학습한 실행은 들은 개념을 쓴다.** 개념의 30%를 알려 주면 CRPS가 1.1~1.7% 낮아지고 예보 시간이 길수록 커져서 5일에 2.4~3.6%다. 5일에 지오포텐셜과 해면기압이 6~10%, 기온과 바람이 1~4% 좋아지고 습도는 2% 이하다. 다만 5일까지 모든 스텝에서 참값을 알려 준 것치고는 작은 효과다.
- **전부 알려 주면 이득이 없다(+0.1%).** 학습 때는 25%만 참값이었으므로, 전부 참값인 입력은 학습에서 본 적이 없다.
- **주입 없이 학습한 실행은 알려 줘도 좋아지지 않는다.** 30%에서 0.4~0.6%, 전부 알려 주면 3.9%(5일에 12%) 나빠진다. 개입을 염두에 두지 않고 학습한 개념 모형은 개입에 잘 반응하지 않는다는 Concept Embedding Models의 보고와 같은 방향이다.
- **불확실성 순서는 무작위보다 낫지 않았다.** 참값을 주입한 실행에서 퍼짐이 큰 개념부터 고르면 −1.1%, 무작위로 고르면 −1.7%이고, 둘을 직접 비교하면 무작위가 0.6% 낮으며 표적의 46%에서 유의하다. 논문은 불확실성이 큰 개념부터 고치는 쪽이 낫다고 보고하는데, 여기서는 재현되지 않았다. 사례 6개에서 보면 퍼짐 순서로 고른 개념은 변수별로는 고르게(변수마다 21~38%), 지역별로는 치우쳐(지역마다 11~47%) 분포했다. 무작위 선택은 사례와 스텝마다 고르게 퍼지므로 그 차이일 수 있으나 확인하지 않았다. 무작위 선택의 난수는 한 벌만 썼다.

### 가지치기의 효과

③의 네 단계 안 가중치 243만 개 가운데 절반을 잘랐다. 검증 CRPS는 2019년의 고정된 시작 시각 8개에서 30스텝까지 굴린 값이고 원래 모형은 0.7520이다. 원래 모형과 자른 모형이 같은 사례와 같은 잡음을 쓰지만, 사례가 8개뿐이어서 0.1% 단위의 차이는 구별된다고 말하기 어렵다. 재구성 오차는 네 단계의 평균이고, 두 모형을 각각 처음부터 돌려서 단계 출력의 차이를 잰다.

| 기준 | 재구성 | 단계 입력 | 보정 자료 | 표본 | 재구성 오차, 보정 자료 | 재구성 오차, 검증 연도의 예보 상태 | 검증 CRPS | 원래 모형 대비 |
|---|---|---|---|---|---|---|---|---|
| 크기 | 안 함 | — | 자기 예보 상태 | 128 | 2.23% | 2.03% | 0.7627 | +1.43% |
| Wanda | 안 함 | — | 자기 예보 상태 | 128 | 1.42% | 1.32% | 0.7592 | +0.96% |
| Wanda | 함 | 자른 모형이 전파 | 자기 예보 상태 | 128 | 0.35% | 0.39% | 0.7538 | +0.24% |
| Wanda | 함 | 원래 모형이 전파 | 자기 예보 상태 | 128 | 0.35% | 0.39% | 0.7538 | +0.24% |
| Wanda | 함 | 원래 모형이 전파 | 분석장 | 128 | 0.35% | 0.47% | 0.7536 | +0.21% |
| Wanda | 함 | 원래 모형이 전파 | 자기 예보 상태 | 32 | 0.68% | 0.70% | 0.7553 | +0.44% |
| Wanda | 함 | 원래 모형이 전파 | 분석장 | 32 | 0.63% | 0.76% | 0.7543 | +0.31% |

- **절반을 잘라도 점수는 조금만 변한다.** 검증 CRPS가 크기 기준 1.4%, Wanda 기준 1.0% 높아진다. 논문의 블록 단위 재구성을 하면 재구성 오차가 1.4%에서 0.35%로 줄고 손실이 0.2%로 준다.
- **전역 전파와 순차 전파는 차이가 없다.** 단계가 4개뿐이고 단계마다의 오차가 0.5% 이하여서, 앞 단계의 오차가 뒤로 쌓일 여지가 작다. 논문이 다룬 언어 모형은 블록이 수십 개다.
- **보정 자료의 종류.** 분석장으로 보정하면 보정 자료에서의 오차는 같지만(0.35%) 검증 연도의 예보 상태에서는 0.47%로, 자기 예보 상태로 보정한 0.39%보다 크다. 표본 32개에서도 같다(0.76% 대 0.70%). 스스로 만든 자료로 보정하면 일반화가 낫다는 논문의 결과와 같은 방향이다. 다만 검증 CRPS는 분석장으로 보정한 쪽이 높지 않았다(0.21% 대 0.24%, 0.31% 대 0.44%). 재구성 오차의 이 차이가 예보 점수로 이어지지는 않았다.
- **보정 자료에 대한 과적합은 보이지 않았다.** 자기 예보 상태로 보정하면 보정 자료와 처음 보는 자료에서의 오차가 표본 128개에서 0.35%와 0.39%, 32개에서 0.68%와 0.70%다. 표본이 적을 때 오차가 큰 것은 같은 에폭 수에서 갱신 횟수가 4분의 1이기 때문으로 보인다. 표본 수와 갱신 횟수를 따로 바꿔 보지는 않았다.

Wanda로 자르고 전역 전파로 재구성한 변형(자기 예보 상태 128개)을 다른 실행과 같은 34개 사례로 채점했다.

| 비교 | 평균 | 유의하게 좋은 표적 | 유의하게 나쁜 표적 | 12 h | 24 h | 48 h | 72 h | 120 h | 168 h | 240 h | 360 h | 모든 고도 평균 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ③을 절반 자르고 재구성 | +0.2% | 0% | 43% | +0.2% | +0.2% | +0.1% | +0.1% | +0.2% | +0.2% | +0.3% | +0.3% | +0.2% |
| 참고: ② → ②의 시드만 변경 | +0.6% | 12% | 20% | −0.2% | +0.2% | +0.4% | +0.5% | +0.3% | +0.3% | +0.4% | +3.0% | +0.6% |

검증에서와 같이 0.2% 높다. 모든 예보 시간에서 0.1~0.3%이고, 유의하게 좋아진 표적은 없으며 43%에서 유의하게 나쁘다. 같은 가중치에서 출발한 두 모형은 예보가 거의 같아서 대응 표본 검정이 이만큼 작은 차이도 가려낸다. 앙상블 평균의 RMSE는 0.2% 안에서 같고 퍼짐이 0.2~1.5% 줄었다. GenCast 대비 CRPS는 +212%에서 +213%가 된다.

가지치기는 점수를 올리는 방법이 아니고, 지금 구현에서는 비용도 줄이지 않는다. 0이 된 가중치를 밀집 행렬에 그대로 두기 때문이다. 이 측정이 말해 주는 것은 단계 가중치의 절반이 없어도 점수가 거의 같다는 것, 곧 이 학습량에서는 전문가의 용량이 남는다는 것이다.

### 가운데 단계 반복의 효과

③에서 `loops`만 2로 바꿔 같은 자료, 같은 갱신 횟수, 같은 시드로 학습했다. 매개변수는 3,943,647개에서 192개 늘었다. 한 스레드에서 번갈아 잰 연산 시간은 순전파가 1.35배, 순전파와 역전파가 1.44배다.

| 비교 | 평균 | 유의하게 좋은 표적 | 유의하게 나쁜 표적 | 12 h | 24 h | 48 h | 72 h | 120 h | 168 h | 240 h | 360 h | 모든 고도 평균 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ③ + 가운데 단계 2회 반복 | +0.0% | 22% | 22% | −0.2% | −0.0% | +0.2% | +0.2% | +0.2% | −0.0% | −0.1% | +0.2% | −0.0% |
| 참고: ② → ②의 시드만 변경 | +0.6% | 12% | 20% | −0.2% | +0.2% | +0.4% | +0.5% | +0.3% | +0.3% | +0.4% | +3.0% | +0.6% |

**2회 반복은 이 학습량에서 효과가 없었다.** 평균 차이가 0.0%이고, 유의하게 좋은 표적과 나쁜 표적이 22%씩이며, 모든 예보 시간에서 0.2% 안이다. 시드만 바꿨을 때의 차이(0.6%)보다 작다. 2019년 검증 CRPS는 0.7520과 0.7533이다. GenCast 대비 CRPS는 +212%로 그대로다.

| 실행 | 양 | 12 h | 24 h | 48 h | 72 h | 120 h | 168 h | 240 h | 360 h |
|---|---|---|---|---|---|---|---|---|---|
| ③ + 가운데 단계 2회 반복 | 앙상블 평균 RMSE | −0.2% | +0.0% | +0.1% | +0.1% | −0.0% | −0.3% | −0.3% | −0.0% |
| ③ + 가운데 단계 2회 반복 | 퍼짐 | +0.0% | −0.1% | −0.4% | −0.7% | −0.9% | −1.1% | −0.3% | +0.5% |

앙상블 평균의 RMSE는 0.3% 안에서 같고 퍼짐은 1.1% 안에서 같다.

논문의 결과와 어긋나지 않는다. 논문에서 반복 횟수를 늘리면 이득이 줄거나 포화하거나 뒤집히는데, 학습량이 적을수록 더 일찍 그렇게 된다. 논문이 반복이 연산량 대비로도 이득이라고 보고하는 것은 매개변수에 비해 학습 토큰이 많은 구간이다. 이 측정은 학습 자료를 한 바퀴도 돌지 않은 1,214회 갱신이라 학습량이 적은 쪽이다. 같은 갱신 횟수에서 연산을 1.4배 쓰고도 이득이 없었으므로, 같은 연산량을 일반 학습에 더 쓴 경우와는 비교하지 않았다. 반복 횟수는 2회만, 학습량은 이것 하나만 시험했다. 기본값은 1로 둔다.

### 규모별 퍼짐

개념 층 진단에서 ③의 앙상블이 지역 평균에서 퍼짐이 지나치다는 것이 드러나서, 규모별로 다시 쟀다. 예보와 분석장을 같은 크기의 구역으로 면적 평균한 뒤의 퍼짐/오차 비이고 1이 보정이다. 19개 변수의 평균, 2020년 17개 사례, 멤버 8개다([scripts/spread_by_scale.py](scripts/spread_by_scale.py)).

| 실행 | 평균하는 구역 | 12 h | 24 h | 48 h | 120 h |
|---|---|---|---|---|---|
| ③ | 격자 칸 (5.6°) | 0.83 | 0.84 | 0.80 | 0.73 |
| ③ | 2×2칸 (11°) | 0.92 | 0.88 | 0.81 | 0.74 |
| ③ | 4×4칸 (22.5°) | 1.06 | 1.00 | 0.89 | 0.81 |
| ③ | 8×8칸 (45°) | 1.37 | 1.35 | 1.19 | 1.01 |
| ③ | 16×16칸 (90°) | 1.65 | 1.76 | 1.67 | 1.48 |
| ③ | 전 지구 평균 | 2.01 | 1.91 | 1.89 | 2.08 |

- **③의 퍼짐은 작은 규모에서 부족하고 큰 규모에서 지나치다.** 격자 칸에서 0.73~0.84이고, 90° 구역 평균은 1.5~1.8, 전 지구 평균은 1.9~2.1이다. 멤버들이 넓은 범위에서 지나치게 함께 움직인다.
- **손실이 채점하는 규모까지만 맞는다.** 학습 손실은 격자 칸과 2×2, 4×4칸 평균의 CRPS를 채점한다. 12~24시간에 그 규모의 비는 0.83~1.06이고, 손실에 없는 8×8칸부터 1.35 이상이다. 격자 칸의 CRPS는 칸마다의 분포만 보므로, 멤버들이 얼마나 넓은 범위에서 함께 움직이는지를 정하지 못한다. 잡음장의 상관 길이(최대 5000 km)도 한 원인일 수 있으나 바꿔 보지 않았다.

**큰 구역 평균을 손실에 넣은 실험.** 이 불균형을 직접 겨냥했다. `pool_factors`를 [2, 4]에서 [2, 4, 8, 16, 32]로 늘리고, 구역 크기마다의 가중치가 그대로이도록 `loss.pooled`를 0.25에서 0.625로 올려 ③과 같은 조건으로 학습했다. 코드 변경은 없다. 아래는 네 실행의 퍼짐/오차 비이고, 칸마다 12시간 / 5일의 값이다.

| 평균하는 구역 | ③ | ③ + 큰 구역 평균의 CRPS | ③ + 개념 층 | ③ + 개념 층, 학습 중 참값 25% 주입 |
|---|---|---|---|---|
| 격자 칸 (5.6°) | 0.83 / 0.73 | 0.85 / 0.72 | 0.70 / 0.62 | 0.77 / 0.63 |
| 2×2칸 (11°) | 0.92 / 0.74 | 0.87 / 0.66 | 0.76 / 0.62 | 0.82 / 0.62 |
| 4×4칸 (22.5°) | 1.06 / 0.81 | 0.86 / 0.62 | 0.87 / 0.65 | 0.89 / 0.63 |
| 8×8칸 (45°) | 1.37 / 1.01 | 0.97 / 0.72 | 1.14 / 0.75 | 1.09 / 0.73 |
| 16×16칸 (90°) | 1.65 / 1.48 | 1.04 / 1.05 | 1.40 / 1.08 | 1.30 / 1.01 |
| 전 지구 평균 | 2.01 / 2.08 | 1.32 / 1.38 | 1.84 / 1.44 | 1.52 / 1.06 |

큰 구역 손실을 넣은 실행은 12시간에 45°와 90° 구역의 비가 0.97, 1.04로 맞고 전 지구 평균이 2.0에서 1.3으로 내려갔다. 격자 칸의 비는 그대로다. 개념 층도 큰 규모의 과대 퍼짐을 줄였지만 격자 칸의 퍼짐까지 줄였다. 큰 구역 손실을 넣은 실행은 대신 11°와 22.5° 구역의 비가 낮아졌다(5일에 0.66, 0.62).

구역 평균의 공정 CRPS를 ③과 비교하면 다음과 같다. 칸마다 12시간 / 24시간 / 2일 / 5일의 값이고 음수가 개선이다. 같은 17개 사례와 같은 난수열을 썼고 유의성 검정은 하지 않았다.

| 평균하는 구역 | ③ + 큰 구역 평균의 CRPS | ③ + 개념 층 | ③ + 개념 층, 학습 중 참값 25% 주입 |
|---|---|---|---|
| 격자 칸 (5.6°) | 0% / 0% / 0% / +1% | +7% / +5% / +4% / +4% | +1% / 0% / +1% / +4% |
| 2×2칸 (11°) | 0% / 0% / +1% / +2% | +7% / +5% / +5% / +4% | +1% / 0% / +2% / +5% |
| 4×4칸 (22.5°) | −2% / 0% / +2% / +4% | +3% / +3% / +5% / +5% | −1% / 0% / +3% / +6% |
| 8×8칸 (45°) | −8% / −6% / −1% / +2% | −4% / −1% / +1% / +3% | −7% / −5% / 0% / +6% |
| 16×16칸 (90°) | −18% / −20% / −13% / −7% | −13% / −10% / −7% / −7% | −16% / −12% / −5% / +2% |
| 전 지구 평균 | −34% / −31% / −22% / −10% | −16% / −9% / −8% / −13% | −22% / −9% / +8% / +28% |

큰 구역 손실을 넣은 실행은 45° 이상의 규모에서 12~24시간의 CRPS가 6~34% 낮다. 90° 구역과 전 지구 평균은 5일까지 계속 낮고, 대신 22.5° 구역이 2~5일에 2~4% 높다. 개념 층도 90° 구역의 12~24시간에서 10~16% 낮지만 격자 칸에서 높고, 참값을 주입한 실행의 전 지구 평균은 5일에 28% 높다.

34개 사례의 점수표, 곧 GenCast와 비교하는 격자 칸 CRPS에서는 다음과 같다.

| 비교 | 평균 | 유의하게 좋은 표적 | 유의하게 나쁜 표적 | 12 h | 24 h | 48 h | 72 h | 120 h | 168 h | 240 h | 360 h | 모든 고도 평균 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ③ + 큰 구역 평균의 CRPS | +0.9% | 20% | 45% | −0.2% | −0.2% | −0.2% | +0.0% | +0.8% | +1.2% | +2.3% | +3.2% | +0.9% |
| 참고: ② → ②의 시드만 변경 | +0.6% | 12% | 20% | −0.2% | +0.2% | +0.4% | +0.5% | +0.3% | +0.3% | +0.4% | +3.0% | +0.6% |

| 실행 | 양 | 12 h | 24 h | 48 h | 72 h | 120 h | 168 h | 240 h | 360 h |
|---|---|---|---|---|---|---|---|---|---|
| ③ + 큰 구역 평균의 CRPS | 앙상블 평균 RMSE | +0.2% | +0.2% | +0.2% | +0.2% | +0.2% | −0.1% | −0.4% | +0.1% |
| ③ + 큰 구역 평균의 CRPS | 퍼짐 | +1.3% | +3.0% | +4.8% | +2.8% | −2.0% | −7.3% | −15.9% | −18.1% |

**격자 칸 CRPS는 좋아지지 않았다.** 3일까지 0.2% 안에서 같고 5일부터 0.8~3.2% 높다. 평균은 +0.9%이고 GenCast 대비 CRPS는 +212%에서 +213%가 된다. 긴 예보 시간에서 나빠진 것은 퍼짐이 줄어서다. 10~15일의 퍼짐이 16~18% 작고 퍼짐/오차 비가 0.71~0.74에서 0.60~0.61이 됐다. 앙상블 평균의 RMSE는 0.4% 안에서 같다. ③에서는 큰 규모의 과대 퍼짐이 긴 예보 시간의 퍼짐 부족을 일부 가리고 있었던 것으로 보인다. 15일의 차이(3.2%)는 시드만 바꿨을 때의 차이(3.0%)와 구별되지 않는다. 기본 설정은 바꾸지 않았다.

큰 규모의 과대 퍼짐은 손실에 그 규모를 넣으면 1,214회 갱신으로도 크게 준다. 그러나 지금의 표적인 격자 칸 CRPS는 이 개선을 반영하지 않는다. GenCast 논문은 공간 구조를 풀링 CRPS로 따로 평가한다. 위의 구역 평균 CRPS가 비슷한 양이지만 정의가 같지 않고, GenCast 예보를 이 방법으로 채점해 두지 않아서 큰 규모에서 GenCast와 비교한 값은 없다.

### 점수표와 재현

각 실행의 점수표, 학습 기록, 설정을 [results/cpu_bench](results/cpu_bench)에 넣어 두었다. 가중치는 넣지 않았다.

| 폴더 | 구성 |
|---|---|
| `v3` | V3 |
| `v32_ensemble` | ① |
| `v32_harmonic` | ② |
| `v32_seed2` | ②의 시드만 3321에서 4407로 바꾼 것 |
| `v32_no_memory` | ②에서 `noise_pairs`를 0으로 둔 것 |
| `v32_seasonal` | ② + 계절·지역 라우팅 |
| `v32_propagator_old_units` | ② + 선형 전파자. 손실 단위를 고치기 전의 코드로 학습했다 |
| `v32_sam` | ② + SAM(`sharpness` 0.05) |
| `v32_default` | ③ |
| `v32_concepts` | ③ + 개념 층([configs/bench_cpu_concepts.json](configs/bench_cpu_concepts.json)). `told_*.npz`는 개입 진단의 점수표이고, 같은 이름의 `.json`에 첫 스텝 개념의 정확도가 있다 |
| `v32_concepts_teacher` | ③ + 개념 층, `concept_teacher` 0.25. 같은 진단 파일이 있다 |
| `v32_loop2` | ③에서 `loops`를 2로 둔 것 |
| `v32_pruned` | ③을 절반 자른 7가지 변형의 보고(`*.json`)와, Wanda로 자르고 재구성한 변형(`wanda_rebuilt`)의 점수표 |
| `v32_coarse_pool` | ③에서 `pool_factors`를 [2, 4, 8, 16, 32], `loss.pooled`를 0.625로 둔 것 |
| `v33_round1` ~ `v33_round4` | 약점 보강 루프의 회전별 모형. 3회전과 4회전의 폴더에는 한 스텝 학습(`one_step_*`)과 롤아웃 학습의 기록이 따로 있다 |

`v32_default`, `v32_concepts`, `v32_concepts_teacher`, `v32_coarse_pool`의 `spread_by_scale.json`에는 규모별 퍼짐/오차 비와 구역 평균의 공정 CRPS가 있다.

```bash
python scripts/bench_table.py --reference reference/gencast_2020_64x32.npz --fair --baseline V3 \
    --runs V3=results/cpu_bench/v3/scorecard.npz V3.2=results/cpu_bench/v32_default/scorecard.npz
```

### 이 측정의 한계

- 구성과 회전마다 학습은 한 번이다. 반복은 ②의 시드 하나뿐이어서, 시드 차이의 크기도 표본 하나로 본 것이다.
- 사례 34개, 멤버 16개다. 한 해의 사례이므로 계절별로 나누어 볼 만큼 많지 않다.
- 모든 멤버가 같은 ERA5 분석장에서 출발한다. GenCast는 초기장에 EDA 섭동을 더한다.
- GenCast와 IFS ENS의 점수는 0.25° 예보를 WeatherBench 2가 5.625°로 면적 평균한 것을 채점한 값이다. IFS ENS는 자기 분석장이 아닌 ERA5로 채점해 짧은 예보 시간에서 불리하다.
- 해상도 하나(5.625°)에서의 비교다. V3.2의 구성 요소 비교는 학습량 하나(1,214회)에서 했다. 구성 요소의 효과가 긴 학습이나 높은 해상도에서도 같다는 근거는 없다.
- 개념 층, 가운데 단계 반복, 큰 구역 평균 손실은 설정마다 학습을 한 번 했다. 개념 손실의 가중치, 참값 주입 비율, 반복 횟수, 구역 크기의 조합은 한 가지씩만 시험했다.
- 개입 진단, 첫 스텝 개념의 정확도, 규모별 퍼짐은 사례 17개, 멤버 8개에서 쟀다. 가지치기 비교의 검증 CRPS는 사례 8개이고, 34개 사례로 채점한 것은 한 변형뿐이다.

## GenCast를 넘으려면 남은 일

남은 격차의 대부분은 해상도와 학습 규모에서 온다고 본다. GenCast는 0.25° 분석장에서 출발하고, 1979~2018년 자료로 1° 격자에서 200만 스텝(묶음 32), 0.25°에서 6만 4천 스텝을 학습했다. 여기서는 9년치 5.625° 자료로 한 사례씩 2만 3,420회 갱신했다.

1. **GPU에서 V3.3의 긴 학습.** [configs/v33.json](configs/v33.json)은 묶음 4개로 29,300회 갱신한다. CPU의 3·4회전을 합친 것보다 사례 수가 약 다섯 배 많고, 30스텝 롤아웃 갱신은 열 배다. 3회전에서 학습량만 늘려도 2020년의 CRPS가 12~72시간에 14~18%, 5일에 12% 낮아졌으므로 가장 먼저 해 볼 일이다. 다만 이 해상도의 긴 학습만으로 GenCast에 닿는다는 근거는 없다. 아래의 해상도와 함께 가야 한다고 본다. 롤아웃의 몫도 확인해야 한다. 4회전에서는 롤아웃 학습이 검증 CRPS를 0.1%밖에 낮추지 못했으므로, 한 스텝 단계가 끝난 모형(커리큘럼을 둘로 나눠 학습한다)과 롤아웃을 마친 모형을 따로 채점하는 것이 좋다.
2. **해상도.** 5.625° 분석장에는 격자보다 작은 운동이 없어서, 0.25°에서 출발하는 GenCast의 짧은 예보를 이 해상도에서 따라잡기는 어렵다고 본다. 다음 해상도로는 1.5°가 알맞다. [U-Cast](https://arxiv.org/abs/2604.09041)는 1.5° 격자의 1979~2019년 자료를 H200 GPU 약 12일치로 학습해, 같은 1.5°에서 GenCast보다 평균 0.21% 낮은 CRPS를 보고했다(모형 4개를 묶은 결과다). [ArchesWeatherGen](https://arxiv.org/abs/2412.12971)도 1.5°에서 IFS ENS를 앞섰다고 보고했다. 이 저장소에서는 1.5° 자료를 준비하고, 두 회귀와 역학 코어를 그 해상도에 맞춰 다시 맞추고 다시 계산해야 하며(`core_truncation` 106과 더 짧은 `core_step`), 구면 조화 차수 10과 경도 모드 12도 늘려야 한다. 메모리 검증이 먼저다. 코어의 도움도 해상도와 함께 커질 것으로 본다. 절단 차수를 21에서 31로 올렸을 때, 맞추지 않은 주(2019년)의 첫 추정 오차가 줄어드는 폭이 평균 1.2%에서 4.6%로, 500 hPa 고도는 3.7%에서 12.5%로 커졌다.
3. **5일 이후.** 앙상블 평균이 설명하는 기후값 편차의 분산은 10일에 GenCast 41%, IFS ENS 37%, V3.3 25%이고, 15일에 19%, 15%, 12%다. CPU에서는 30스텝을 굴린 갱신이 20회뿐이어서 긴 롤아웃 학습의 효과를 아직 모른다. 지난 10일의 평균을 격자 칸별 회귀의 예측 변수로 더해 보았지만 10~15일의 설명 분산이 0.2~0.3%p 늘 뿐이었다. 해수면 온도는 시험하지 않았다. GenCast와 U-Cast는 입력으로 쓰지만, WeatherBench 2의 5.625° 파일에는 값이 전부 비어 있어서 다른 해상도의 자료에서 만들어야 한다.
4. **초기장 불확실성.** 지금은 모든 멤버가 같은 분석장에서 출발해 초반 퍼짐을 모형 잡음만으로 만든다. GenCast는 ERA5 EDA 섭동을 초기장에 더한다.
5. **퍼짐.** V3.3의 퍼짐/오차 비는 0.87~0.95로 아직 1보다 작다. V3.2에서는 큰 구역 평균을 손실에 넣으면 큰 규모의 퍼짐이 맞춰지는 대신 긴 예보 시간의 퍼짐이 줄었다. V3.3에서도 같은지는 재지 않았다. [규모별 퍼짐 진단](#규모별-퍼짐-진단)이 같은 방법으로 잰다.
6. **역학 코어의 물리.** 코어의 도움은 열대, 2 m 기온, 강수에서 작다. 복사 냉각, 지표 열 교환, 대류 조절을 간단한 식으로 넣는 것이 후보다([Held와 Suarez 1994](https://collaborate.princeton.edu/en/publications/a-proposal-for-the-intercomparison-of-the-dynamical-cores-of-atmo/)의 온도 이완, [Frierson 2007](https://math.nyu.edu/~gerber/pages/climod/files/frierson-JAS-convection_scheme_circulation_impact-2007.pdf)의 단순화한 Betts-Miller 대류 조절). 이것들은 시험하지 않았다. 지표 마찰만 선형 감쇠로 넣은 변형은 절단 차수 21에서 재 봤고 이득이 없었다. 티베트 고원과 안데스는 여전히 가장 약한 지역이고(24시간 오차가 전 지구 평균의 1.3배), 코어의 이득도 그곳에서 전 지구의 절반이었다. 5.625° 격자에서는 산맥 하나가 칸 몇 개로 뭉개지므로 해상도를 올렸을 때 먼저 확인할 곳이다.
7. **평가 범위.** 기준 점수표는 WeatherBench 2가 5.625°로 제공하는 500·700·850 hPa와 지표 변수만 담는다. 극값 지표(Brier, REV), GenCast 논문의 공간 풀링 CRPS 평가, 태풍 경로, 풍력 평가는 구현하지 않았다.
8. **연구실 논문의 후속 후보.** KAIST OSI Koopman 논문의 본 제안대로 역학 코어의 예보로 사전을 학습해 지금의 POD 사전을 바꾸는 것이 이제 가능하다. 논문이 쓴 Dinosaur 대신 여기의 코어를 쓰면 된다. SASSHA의 2차 최적화, AMUSE의 Muon 변형, FGN처럼 전 지구에 공통인 저차원 잡음을 `noise_lengths_km`에 긴 상관 길이로 추가하는 것도 후보다. 모두 시험하지 않았다.
9. **요청으로 넣은 세 기법.** 개념 층, 가운데 단계 반복, 가지치기는 V3.2에서만 쟀다. 반복은 논문에서 학습량이 많을수록 이득이 커지므로 GPU의 긴 학습에서 V3.3의 줄기로 다시 재야 한다. 개념 층은 손실 가중치를 낮추는 것, 진술을 앙상블 평균에만 채점하는 것이 후보다. 가지치기는 희소 연산을 구현해야 비용이 준다.

## 검증 범위

`python -m pytest tests`로 125개 테스트를 실행했고 모두 통과했다. V3에서 가져온 격자·자료 분리, 전문가 선택과 미분, LoRA 보간과 동결, 극점 처리, 디스크 집계 테스트에 더해 다음을 시험한다.

- 잡음장: 모든 위도에서 단위 분산, 지정한 상관 길이, 극점의 단일 값, 멤버별 난수열의 재현성
- 시간 기억: 하삼각(인과성), 행 노름 1, 대각 원소가 √γ 이상, 정상성, 짧은 구간이 긴 구간의 앞부분과 같음, 닫힌 형태의 공분산이 충격 응답을 직접 더한 값과 일치
- 점수: CRPS 추정량 세 가지가 명시적 쌍 합과 일치, 보정된 정규 앙상블에서 공정 CRPS가 멤버 수와 무관, 순위 히스토그램, 대응 표본 비교(같은 점수끼리는 p = 1)
- 규모별 퍼짐: 구역이 격자 칸 하나일 때 점수표와 같은 값, 전 지구 평균, 멤버가 어디서나 같은 값만큼 다르면 모든 규모에서 퍼짐이 같고 칸마다 독립이면 구역이 커질수록 줄어듦
- 검증 시각: 요청한 시각의 분석장이 자료에 정확히 있어야 함. 자료보다 앞선 시각, 뒤의 시각, 두 분석장 사이의 시각은 거부함
- 기후값 앙상블: 지난 해들의 같은 날짜와 같은 시각만 모음(2월 29일 포함), 값이 자기 색인인 합성 자료에서 평균 제곱 오차·분산·CRPS가 손으로 계산한 값과 일치, 초기 시각 이후의 분석장이나 자료에 없는 시각이 필요하면 거부함
- 학습 목적의 단위: 첫 추정이 남기는 퍼짐 `s`를 두 배로 하고 출력층을 절반으로 줄인 모형이 같은 멤버와 같은 검증 점수를 냄. 고치기 전의 목적 함수에서는 이 시험이 실패한다
- 학습: 멤버가 자기 예측을 다시 입력함, 미래 정답이 다음 입력에 새지 않음, SAM 반경이 학습률을 따르고 갱신은 원래 가중치에서 출발함, 학습률 일정, 표본 재섞기, 어댑터 결합, 멤버가 묶음 크기와 무관함
- 물리 항: 단위와 부호, 지표 마스크, 보정된 앙상블이 퍼짐 때문에 불이익을 받지 않음
- 기후값: 합성 2년 자료에서 주기, 편차 크기, 시차 상관을 복원
- 선형 첫 추정: 구면 조화 변환의 왕복과 에너지 보존, 부분공간 안에서만 감쇠 지속을 대체함, 수축 없는 최대 랭크 적합이 최소제곱과 일치, 83개 장에 숨긴 감쇠 회전 모드 3쌍을 복원하고 `s`가 이론상의 잡음 바닥과 12% 안에서 일치, 전파자를 넣기 전에는 기존 출력과 같고 체크포인트에 저장됨
- 계절 라우팅: 가중치가 0이면 기존 라우터와 같은 출력, 한 지역의 계절 항이 그 지역의 선택만 바꿈, 위도 항이 두 반구를 반대로 움직임, 한 묶음 안의 사례가 서로 다른 계절이어도 됨
- 개념 층: 처음에는 개념 층이 없는 모형과 출력이 같음, 개념이 지정한 변수의 면적 가중 지역 평균임, 진술이 첫 추정에 더해지고 개입이 뒤 단계가 듣는 값만 바꿈, 손실은 망 자신의 진술을 채점하고 참값 주입은 학습에서만 일어남, 척도 적합과 체크포인트 왕복, 개념 층이 생기기 전의 파일을 읽음, 진술을 더하지 않는 층의 정확도가 첫 추정의 오차와 같음, 퍼짐이 큰 개념부터 고르는 순서, 진단 명령의 끝까지 실행
- 가지치기: 마스크가 모든 예보 시간의 합친 가중치와 그 기울기를 0으로 함, 자르기 전에는 원래 모형과 같은 출력, 크기 기준은 층에서 가장 작은 가중치를 자르고 Wanda 기준은 출력마다 같은 수를 자르되 신호가 없는 입력부터 자름, 보정 자료가 분석장 또는 모형 자신의 예보 상태임, 재구성이 자른 단계를 원래 단계에 가깝게 되돌림, 두 가지 전파 방식의 단계 입력, 명령의 끝까지 실행과 이어 학습 뒤에도 0으로 남는 가중치
- 가운데 단계 반복: 단계 호출이 [1, 2, 2, 1]회이고 새 매개변수는 정규화 이득뿐임, 두 번째 통과의 입력이 처음 상태와 직전 상태를 각각 RMS 정규화해 절반씩 더한 값임, 기울기 체크포인트를 켠 학습에서 두 통과 모두로 기울기가 흐름, 체크포인트 왕복과 반복이 생기기 전의 파일 읽기, 개념을 마지막 통과에서 한 번만 진술함, 반복하는 모형의 재구성 오차를 단계별로 모음
- 국소 첫 추정(V3.3): 극점 너머로 이어지는 바깥 칸, 새 모듈은 아무것도 더하지 않고 이웃 8칸을 읽음, 모든 위도에서 이웃까지의 거리가 비슷함, 뒤 통과가 앞 통과의 예보와 그 바람의 궤적을 읽음, 공통 전파자가 놓친 이동을 합성 자료에서 찾아냄
- 격자 칸별 보정(V3.3): 예측 변수가 기둥, 계절, 이웃의 값과 일치, 가중치가 자기 칸에만 작용함, 고원에서만 다른 규칙을 따르는 합성 자료에서 그 규칙을 배움
- 넓은 줄기(V3.3): 지역·계절·반구·잡음 변조가 손으로 계산한 값과 일치, 새 변조는 아무것도 바꾸지 않음, 모든 부분에 기울기가 흐름, 단계에 들어간 잡음만으로도 멤버가 달라짐, bf16 결과가 float32와 가깝고 출력과 기울기는 float32임
- 전 지구 연결(V3.3): 구역이 면적 평균이고 거리가 대권 거리와 일치함, 주의 집중이 내용과 거리를 함께 따름, 연결과 칸별 변조가 효과 없이 시작해 학습됨
- 최적화(V3.3): 직교화가 방향을 지키고 크기를 없앰, 매개변수마다 옵티마이저가 하나임, AdamW 묶음이 PyTorch의 AdamW와 일치, 멤버 하나의 학습이 잡음 없는 평균 절대 오차임, 단계별 학습률, 이어 학습할 때 이미 학습한 매듭을 건드리지 않음
- 역학 코어(V3.3): 구면 조화 변환과 바람 변환의 왕복, 균형 잡힌 정지·회전 대기가 12시간 뒤에도 그대로임, 수증기 무늬가 바람을 따라 옮겨 감, 응결한 물이 비의 양과 같고 잠열이 공기에 남음(10% 안), 멤버가 서로 독립이고 발산한 멤버는 변화 없음으로 처리됨, 코어를 넣은 망이 처음에는 넣지 않은 망과 같은 출력을 냄, 저장한 코어 예보로 학습한 결과가 직접 계산한 것과 같음, 다른 설정으로 저장한 예보는 거부함, 회귀가 코어의 평균 오차를 빼고 코어가 아는 것을 배움
- 지역별 진단(V3.3): 지역이 지구를 빠짐없이 나누고 높은 고원을 이름으로 찾음, 지역별 오차가 점수표와 일치, 분석장을 모두 아는 예보는 원래 예보와 같고 모두 가린 예보는 날씨와 무관하게 기후값에서 시작한 예보임
- 장치: 학습 한 번, 검증, 예보가 지정한 장치에서 끝까지 실행됨(CUDA가 없으면 CPU 항목만 실행된다), MPS는 거부함. V3.2의 시험에는 선형 전파자, 개념 층, 2회 반복이, V3.3의 시험에는 두 회귀, 연결 층, 칸별 변조, bf16, Muon이 켜져 있다

테스트 밖에서 실행으로 확인한 것은 다음과 같다.

- 새 기능을 끈 지금 코드와 그 기능을 넣기 전의 코드가, 같은 시드로 6회 갱신하고 검증한 뒤 같은 학습 기록과 비트 단위로 같은 가중치를 낸다. 구성 요소별 비교의 전제다. 선형 전파자와 계절 라우팅, 개념 층과 가지치기 마스크, 가운데 단계 반복을 넣을 때마다 확인했다. V3.3의 기능을 모두 끈 지금 코드는 ③의 가중치에서 시작해 예보 한 번과 갱신 두 번을 V3.2의 코드와 비교했고, 출력, 손실, 가중치가 모두 비트 단위로 같았다. 개념 층을 넣을 때 한 번 어긋났는데, 순전파 값은 같고 첫 추정을 계산하는 연산의 순서만 달라서 두 스텝 이상 굴리는 갱신의 기울기 합산이 마지막 자리에서 달라진 것이었다. 순서를 되돌려 맞췄다. 개념 층을 넣은 두 실행은 되돌리기 전의 코드로 학습했다
- 기후값 점수표를 34개 사례로 만든 것과 68개 사례로 만든 것이 겹치는 34개 사례에서 같은 값이다
- 저장한 GenCast와 IFS ENS 점수표의 검증 시각 544개가 모두 채점에 쓴 자료에 있다
- GPU용 두 설정의 커리큘럼 단계(`configs/v3.json` 7개, `configs/v33.json` 6개)가 CPU에서 끝까지 실행된다([GPU에서 실행](#gpu에서-실행))

확인하지 않은 것은 다음과 같다. 0.25° 격자에서의 학습·추론·메모리와 첫 추정의 적합, GPU용 설정의 긴 학습, 실제 Atlas 가중치 이식, GPU 실행, FGN 예보 채점.

자료 출처는 [WeatherBench 2](https://weatherbench2.readthedocs.io/en/latest/data-guide.html)의 ERA5와 GenCast 예보, [Natural Earth](https://www.naturalearthdata.com/)다. [ERA5 이용 조건 참고 파일](docs/reverse_era5_license.txt)을 함께 제공한다.
