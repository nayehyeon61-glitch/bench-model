# QuarterFNO V3 · 구면 신경 연산자와 다중 시간 LoRA

이 버전은 **소스 코드와 실행 설정**이다. 학습, 추론, 수치 테스트와 GenCast 비교는 수행하지 않았다. 가중치, 기상 자료, 측정 성능은 포함하지 않는다. 아래의 수치와 명령은 향후 실행에 사용할 초깃값과 예시다.

## 핵심 동작

모델은 12시간 간격의 과거 기상장 두 장과 달력 정보에서 다음 12시간의 조건부 분포를 계산한다. 각 단계에서 83개 변수를 모두 예측하고, 예측한 상태를 그다음 단계에 넣는다. 30회 반복하면 15일이다. 기본 설정은 [configs/v3.json](configs/v3.json)에 있다.

| 처리 순서 | 역할 | 구현 |
|---|---|---|
| 입력 | 현재 편차, 12시간 변화량, 지리 6개, 달력 8개를 폭 96으로 사상 | [model.py](aerofno/v3/model.py) |
| A | 격자별 대칭 좌표와 대수 좌표, 12개 지역 토큰 교환, 2단계 전문가 선택 | [quarter.py](aerofno/quarter.py), [experts.py](aerofno/v3/experts.py) |
| A → B | 경도 FFT와 위도 르장드르 변환으로 구면 조화 계수 계산. 같은 차수의 모든 방위 모드가 채널 혼합 행렬을 공유 | [atlas_sphere.py](aerofno/atlas_sphere.py) |
| B → C | 최근 두 시점의 바람과 기압 연직속도로 중간 시각을 추정해 구면·기압 좌표에서 출발 위치 역추적 | [atlas_sphere.py](aerofno/atlas_sphere.py) |
| C → D | 경도 순환과 극점 너머 180° 회전을 적용한 국소 합성곱 | [model.py](aerofno/v3/model.py) |
| D → 출력 | 83개 변수에 대한 정규화 공간의 평균과 양의 표준편차를 계산하고 물리 단위로 복원 | [codec.py](aerofno/v3/codec.py) |

**A·B·C·D 공통 구조**는 경도별 Fourier 분기, 대칭·대수 좌표, 지역 간 어텐션과 계층형 MoE다. 대칭 좌표는 순서대로 원 3개, 5차원 구면, 실사영평면의 사영행렬 좌표, 2차원 구면 2개다. 대수 좌표에는 이차식, 랭크 1 이하의 행렬, 2×2 소행렬식, 베로네세 사상을 사용한다. 이 제약들은 일부 잠재 좌표에 적용된다. 위치 정보와 지형을 포함한 전체 신경망의 회전 등변성을 보장하지 않는다.

**계층형 MoE**는 각 단계에 상위 그룹 4개와 그룹당 하위 전문가 4개를 둔다. 격자별 기상 특징, 7대륙·5대양 면적 비율, 예보 경과 시간을 라우터에 입력한다. 상위 2개 그룹에서 각각 하위 2개를 골라 총 4개 전문가만 계산하고, 각 경로의 두 선택 가중치를 곱해 합산한다. 지역 12개는 관측 가능한 조건이다. 4개 상위 그룹의 의미는 학습으로 정해진다. 전체 격자의 선택 빈도에 변동계수 제곱 페널티를 적용한다.

**다중 시간 LoRA**는 [temporal.py](aerofno/v3/temporal.py)의 `TimeLinear`가 담당한다. 한 선형층 안에서 입력 행렬 A를 공유하고 12·24·48·72·120·240·360시간에 각각 출력 행렬 B를 둔다. 중간 시각은 인접한 두 B를 선형 보간한다. 기본 랭크와 α는 모두 8이다.

```text
W(h) = W₀ + (α / r) B(h) A
B(h) = (1 − λ) Bᵢ + λ Bᵢ₊₁
λ = (h − hᵢ) / (hᵢ₊₁ − hᵢ)
```

`lead`는 초기 시각부터 센 1~30의 정수이며 `h = 12 × lead`다. 입력, 지역 어텐션 QKV, 대칭·대수 좌표 사상, 전문가의 입출력, 구면·국소·이류 결과 투영과 최종 출력에 LoRA를 적용한다. 게이트는 예보 시간을 직접 받는다. B의 초기값은 0이다. 한 시각의 보정 행렬을 병합해 30단계 전체에 재사용하면 시간 의존성이 사라진다.

## 학습 목적과 물리 제약

[objective.py](aerofno/v3/objective.py)는 면적 가중 Gaussian CRPS에 정규화 공간 MSE, 전문가 부하 불균형, [physics.py](aerofno/v3/physics.py)의 물리 단위 제약을 더한다. 기압면별 기온·비습·수평풍·지오포텐셜의 연직 적분에는 기압 두께를 사용한다. 각 항의 가중치는 `loss`에서 설정한다.

| 항 | 예측과 정답 사이에서 비교하는 양 | 무차원화 기준 |
|---|---|---|
| mass | 전 지구 평균 해면기압 변화 | 100 Pa |
| water | 기주 수증기 변화와 12시간 누적 강수의 합 | 10 kg/m² |
| energy | 습윤 정적 에너지와 수평 운동에너지의 기주 적분 변화 | 10 MJ/m² |
| hydrostatic | 인접 기압면의 지오포텐셜 차이와 가온도 층후식 사이의 잔차 | 100 m²/s² |

모든 물리 항은 **학습용 소프트 제약**이다. 두 변화량의 시작 상태가 같아 차이를 취할 때 상쇄된다. 복사·증발·수평 수송을 모두 관측하지 않으므로 열린 기주의 수지를 정답과 비교한다. 83개 출력에 실제 지표기압이 없어 mass는 대리 지표다. 지표기압 자료를 제공하면 정답 시각에 지표 위에 완전히 위치한 층만 물리 적분에 사용한다. 없으면 지형 아래 외삽값이 포함될 수 있다. 이 마스크는 CRPS나 MSE에는 적용되지 않는다. 강수와 비습은 복원할 때 음수가 되지 않게 제한한다.

학습 시 정규화된 평균을 물리 단위로 복원해 다음 단계에 넣는다. 미래 정답과 지표기압은 손실에서만 사용한다. 예보 길이를 1·2·4·6·10·20·30단계로 늘리며 `detach_every=2`로 두 단계마다 두 상태의 역전파 경로만 끊는다. 0이면 모든 단계를 연결한다. LoRA 기준 시각은 각 1.0, 나머지는 각 0.25로 가중한 후 현재 예보 길이 안에서 합이 1이 되도록 정규화한다.

기본 학습 기간은 2016~2018년, 검증은 2019년이다. 두 입력과 모든 정답이 같은 구간 안에 들어오는 시작점만 허용한다. 새 격자에서는 훈련 자료의 채널별 평균·표준편차·시차 상관을 추정한다. Atlas 이식 시 기존 계절 배경장을 사용한다. 최종 길이에서 고정된 검증 시작 시각 최대 8개의 평균 CRPS가 가장 낮은 가중치를 고른다. 이 점수는 조건부 중심 경로를 따른 변환 공간 점수이며, 실제 단위의 50개 앙상블 CRPS와 별도로 해석해야 한다.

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

## 향후 사용법

프로젝트 루트에서 Python 3.11 이상과 PyTorch 2.8을 기준으로 작성했다. 이 문서의 명령은 실행하지 않았다. 자료 준비 스크립트는 외부 자료를 내려받으므로 기존 파일이 있으면 생략한다.

```bash
python -m pip install -r requirements.txt
python scripts/atlas_era.py --out data/atlas --start 2016-01-01 --stop 2021-01-01
python scripts/quarter_static.py --out examples/quarter
python scripts/wide_regions.py --out examples/quarter/regions.npz
python -m aerofno.v3.data --data data/atlas --source examples/quarter --out data/grid.npz
```

`atlas_era.py`는 WeatherBench 2 ERA5의 5.625° 대기장을 준비한다. `quarter_static.py`와 `wide_regions.py`는 0.25° 정적 지리 자료를 준비한다. `v3.data`는 지리 자료만 면적 가중 집계한다. **0.25° 예보에는 721×1440 격자와 위 83개 변수를 갖춘 별도의 대기장 자료가 필요하다.** 이 압축 파일에는 0.25° 전 변수 다운로드 도구와 학습된 모델이 없다. 해당 격자에서 메모리 사용량과 안정성은 검증하지 않았다. 최대 차수 10과 경도 모드 수 12는 초기 설정이며 해상도에 맞춰 자동으로 커지지 않는다.

### 가중치 초기화와 학습 범위

[train.py](aerofno/v3/train.py)에 `--grid`, `--atlas`, `--base` 중 하나를 전달한다. 매번 새로운 출력 폴더를 사용한다.

| 모드 | 갱신하는 파라미터 |
|---|---|
| `joint` | 전체 모델과 LoRA |
| `backbone` | LoRA를 제외한 전체 모델 |
| `transfer` | 새 계층형 MoE와 분기 게인, LoRA. Atlas 또는 V3 가중치 필요 |
| `lora` | V3의 A·B 행렬만 갱신. 기준 V3 전체 가중치 필요 |

```bash
# 새 모델
python -m aerofno.v3.train --data data/atlas --grid data/grid.npz --mode joint --out runs/v3

# 선택 경로. 기존 32×64 Atlas의 가중치를 가져오는 경우
python -m aerofno.v3.train --data data/atlas --atlas results/atlas --mode transfer --out runs/transfer

# V3 전체 모델에서 시간 보정만 미세 조정하는 경우
python -m aerofno.v3.train --data data/atlas --base runs/v3/model.pt --mode lora --out runs/adapt
```

기존 Atlas에서 가져오는 것은 `weights.pt`와 `lock.json`으로 확인한 공통 신경망 파라미터, 지형과 정규화 통계다. 이때 새 MoE 분기 게인을 0에서 시작한다. 기존 Compact 어댑터, 별도의 Atlas MoE 가중치와 잡음 모형은 가져오지 않는다. V3 재학습은 동일한 격자·구조의 전체 가중치로 시작하며 옵티마이저는 새로 만든다.

`run.json`에 자료 설정·학습 범위와 검증 시각, `history.jsonl`에 훈련 항목과 최종 길이 검증 기록을 남긴다. `latest.pt`와 `selected.pt`는 보정 전 파일이다. 선택된 가중치로 훈련 구간의 12시간 잔차 상관을 추정한 뒤 `model.pt`를 저장한다. LoRA 전용 모드에서는 어댑터와 잡음 보정값을 `lora.pt`에도 저장한다. [checkpoint.py](aerofno/v3/checkpoint.py)는 적용할 기준 파일의 SHA-256을 확인한다.

### 앙상블 예보

```bash
python -m aerofno.v3.predict --model runs/v3/model.pt --input data/atlas --init 2020-01-12T12 --out runs/forecast
python -m aerofno.v3.predict --model runs/v3/model.pt --adapter runs/adapt/lora.pt --input data/atlas --init 2020-01-12T12 --out runs/adapted-forecast
```

초기장 두 장과 좌표를 담은 `input.npz`를 사용할 때는 `--init`을 생략한다. [noise.py](aerofno/v3/noise.py)는 훈련 잔차에서 추정한 83×83 상관행렬을 모든 지역과 시각에 공유한다. 단위 분산 공간 필터와 Cholesky 인자를 사용하며 단계별 잡음은 독립적으로 뽑는다. 멤버별 난수열은 기준 시드·초기 시각·멤버 번호로 정한다. 시간 의존성은 각 멤버가 자신의 이전 예측을 다시 입력하면서 생긴다. 확률 보정 성능은 검증 전이다.

[predict.py](aerofno/v3/predict.py)는 기본 50개 멤버를 한 개씩 처리한다. `--member-batch`로 묶음 크기를 바꿀 수 있다. 각 시각의 `mean.npy`와 `spread.npy`는 원래 물리 단위이며 표준편차 분모는 멤버 수다. `--keep-members`를 지정하면 멤버별 파일도 남긴다. `complete.json`이 있어야 집계가 완료된 결과다. 0.25°에서 float32 30시점 평균·표준편차만 약 19.3 GiB, 개별 멤버 50개까지 저장하면 총 약 501 GiB가 필요하다. 이는 배열 크기에 따른 계산값이다.

### 검증 범위

`tests/test_v3_*.py`에 격자·자료 분리, 전문가 선택과 미분, 물리 항 단위, LoRA 보간과 동결, 재귀 입력, 극점 처리, 어댑터 결합, 디스크 집계의 테스트 코드를 작성했다. 향후 실행 명령은 `python -m pytest tests/test_v3_*.py`다. 이번 작업에서는 파이썬 소스 구문과 JSON 형식, 배포 파일 구성만 정적으로 확인했다. 기존 GenCast 비교 결과는 V3 결과로 사용할 수 없다.

자료 출처는 [WeatherBench 2 ERA5](https://weatherbench2.readthedocs.io/en/latest/data-guide.html), [Natural Earth](https://www.naturalearthdata.com/)다. [ERA5 이용 조건 참고 파일](docs/reverse_era5_license.txt)을 함께 제공한다.
