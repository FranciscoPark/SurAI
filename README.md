# SurAI v2: 테니스 복식 영상 분석

테니스 복식 경기 영상을 넣으면 다음을 자동으로 찾아 줍니다.

- **코트**: 영상 속 코트 선을 찾아 실제 코트 좌표(미터)로 바꿉니다.
- **선수 4명**: 위치와 팀을 찾습니다(네트 건너편 2명과 카메라 쪽 2명).
- **공**: 궤적을 따라갑니다.
- **바운스와 타구**: 공이 튄 곳과 친 순간을 찾습니다.
- **랠리**: 랠리 구간을 나눕니다.

결과는 JSON 파일과, 화면에 그림을 덧입힌 영상(미니맵 포함), 랠리만 모은 하이라이트 영상으로 나옵니다. 사람이 손댈 필요 없이 영상 하나가 처음부터 끝까지 처리되는 것이 목표입니다.

> 개인 토이 프로젝트입니다. 이 `v2` 브랜치는 옛 코드(`main` 브랜치)를 쓰지 않고 새로 작성했습니다.

## 설치

Python 3.10 이상이 필요합니다. 결과 영상을 H.264로 저장하려면 ffmpeg도 있으면 좋습니다.

```bash
git clone -b v2 https://github.com/FranciscoPark/SurAI.git
cd SurAI
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"          # 영상 내려받기 도구까지 쓰려면 ".[dev,data]"
```

PyTorch는 기기에 맞는 것이 설치됩니다. NVIDIA GPU, Apple Silicon(MPS), CPU 모두 동작합니다. 처음 실행할 때 사전학습 가중치를 저장소 밖에 자동으로 내려받습니다.

- 선수 감지(RF-DETR): `~/.cache/roboflow`
- 공 감지(WASB): `~/.cache/surai`

## 사용법

```bash
# 영상 전체 분석
surai analyze match.mp4 -o out/

# 2분 지점부터 60초만 분석
surai analyze match.mp4 -o out/ --start 120 --duration 60

# 감지는 다시 하지 않고 이벤트 판정·렌더링만 다시 하기(설정을 바꿔 볼 때)
surai analyze match.mp4 -o out/ --reuse-detections

# 사진 한 장에서 코트만 찾아 그려 보기
surai court frame.jpg -o court.jpg
```

주요 옵션:

| 옵션 | 설명 |
|---|---|
| `--player-model nano\|small\|medium` | 선수 감지 모델 크기. 작을수록 빠릅니다. 기본값은 medium입니다. |
| `--player-stride N` | 선수 감지를 N프레임마다 한 번만 합니다. |
| `--device auto\|cpu\|cuda\|mps` | 계산 장치 |
| `--no-video` | 결과 영상 없이 JSON만 만듭니다. |

결과 파일 형식은 [docs/OUTPUT.md](docs/OUTPUT.md)에 있습니다.

## 잘 되는 영상

- 카메라가 **베이스라인 뒤쪽 높은 곳에 고정**되어 있고, 코트 전체가 보이는 영상(유튜브 동호인 대회 중계에 흔한 구도)
- 720p 이상
- 화면 전환, 확대, 리플레이 구간은 "코트 없음"으로 처리되어 분석에서 빠집니다.

## 작동 방식

1. **코트** (`src/surai/court/`)
   - 4초 단위로 프레임 7장의 중앙값 이미지를 만들어 선수와 공을 지웁니다.
   - 밝고 가는 흰 선 픽셀을 찾고, 허프 변환으로 직선을 뽑습니다.
   - "가로선 2개 × 세로선 2개" 조합마다 코트 모형을 맞춰 보고, 선 픽셀과 가장 잘 겹치는 변환(호모그래피)을 고릅니다.
   - 네트 위 흰 띠가 먼 쪽 베이스라인으로 잘못 잡히지 않도록, 선이 코트 모서리 밖으로 이어지면 감점합니다.
2. **선수** (`src/surai/players.py`)
   - RF-DETR로 사람을 찾습니다.
   - 발 위치가 코트 근처인 사람만 남겨 관중, 심판, 볼퍼슨을 거릅니다.
   - 네트 양쪽으로 2명씩 자리(`far_1`, `far_2`, `near_1`, `near_2`)를 정해 추적합니다.
3. **공** (`src/surai/ball/`)
   - WASB(HRNet)로 연속 3프레임에서 공 위치 히트맵을 만듭니다.
   - 궤적이 이어지는 후보를 고릅니다.
   - 한자리에 멈춰 있는 오검출과 튀는 점을 지우고, 짧게 끊긴 곳을 메웁니다.
4. **이벤트** (`src/surai/events.py`)
   - 공의 방향이 크게 꺾이는 순간을 찾습니다.
   - 그 순간 선수 근처이면 타구, 떨어지다 올라가면 바운스로 판정합니다.
   - 바운스 위치를 코트 좌표로 바꿔 안·밖을 정합니다.
   - 공이 이어서 보이는 구간을 랠리로 묶습니다.
5. **그리기** (`src/surai/render.py`): 결과 영상과 미니맵을 그립니다.

## 정확도 (직접 만든 평가 세트 기준, v0.3)

자세한 내용은 [docs/EVAL.md](docs/EVAL.md)에 있습니다.

| 항목 | 결과 |
|---|---|
| 코트 인식(실제 영상 30장 검수) | 30/30 |
| 선수 4명 감지(16장 검수) | 62/64 자리 |
| 공 위치(4개 클립 검수, 8px 이내) | F1 0.967 |
| 타구 / 바운스 | F1 0.816 / 0.667, 바운스 안·밖 5/5 |
| 랠리 구간(검증 영상, 점수판 기준) | 재현율 0.78, 정밀도 0.91 |
| 처리 속도 | 720p 기준 Apple M4에서 초당 약 18프레임(60fps 영상은 30fps로 처리) |

## 데이터 위치

영상, 프레임, 가중치, 결과 영상은 저장소에 넣지 않고 `~/surai-data`에 둡니다.

| 폴더 | 내용 |
|---|---|
| `~/surai-data/videos/` | 개발·평가용 영상(`tools/videos.csv`), `train/`에는 학습용 60초 구간 |
| `~/surai-data/eval/` | 공 평가 타일과 실행 결과(`ball/`, `ball_runs/`), 이벤트 후보(`events/`), 코트 평가 |
| `~/surai-data/train/ball/` | 공 의사라벨 데이터셋(512×288 프레임과 `labels.json`) |
| `~/surai-data/weights/` | WASB 원래 가중치, 미세조정 시험 가중치(`wasb_ft_v1.pth.tar`, 채택하지 않음, 공개하지 않음) |
| `~/surai-data/outputs/` | 분석 결과(JSON, 오버레이, 하이라이트) |

공 모델 미세조정을 다시 하려면 다음을 실행합니다.

```bash
python train/make_ball_dataset.py ~/surai-data/videos/train/*.mp4 --out ~/surai-data/train/ball
python train/train_ball.py --data ~/surai-data/train/ball --out ~/surai-data/weights/wasb_ft.pth.tar \
    --val-video t_rkjwKQN-8o0 --iters 1500
python eval/eval_ball.py --videos ~/surai-data/videos --out ~/surai-data/eval/ball_runs/ft \
    --weights ~/surai-data/weights/wasb_ft.pth.tar
```

## 개발

```bash
pytest            # 단위 테스트(모델을 내려받지 않음, 몇 초)
ruff check src tests eval tools
python tools/fetch_videos.py --out data/videos     # tools/videos.csv의 영상 내려받기(커밋되지 않음)
python eval/eval_court.py --videos data/videos      # 코트 인식 평가
```

`data/`, `outputs/`, `*.mp4`, 가중치 파일은 `.gitignore`로 막혀 있습니다. 내려받은 영상과 가중치는 저장소에 올리지 않습니다. 가져다 쓴 코드와 모델의 라이선스는 [docs/THIRD_PARTY.md](docs/THIRD_PARTY.md)에 있습니다.

## 라이선스

이 저장소의 코드는 MIT입니다([LICENSE](LICENSE)). 내려받아 쓰는 모델 가중치에는 각각의 조건이 따릅니다(위 문서 참고).
