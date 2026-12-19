# 가져다 쓴 코드·모델과 라이선스

라이선스는 2026-12-19에 각 저장소의 LICENSE·README 원문으로 확인했습니다.

## 저장소에 포함된 코드

| 파일 | 출처 | 라이선스 | 비고 |
|---|---|---|---|
| `src/surai/ball/hrnet.py` | [nttcom/WASB-SBDT](https://github.com/nttcom/WASB-SBDT) `src/models/hrnet.py`. 그 원본은 Microsoft HRNet(Bin Xiao) | MIT (Copyright (c) 2023 NTT Communications Corporation), 원본도 MIT | 파일 끝의 데모용 `__main__` 블록만 지웠습니다. |

그 밖의 코드는 모두 이 브랜치에서 새로 작성했습니다. 코트 인식은 Farin et al., "Robust camera calibration for sport videos using court models" (SPIE 2004)에 공개된 방법을 참고해 직접 구현했습니다. 라이선스가 없는 저장소(예: yastrebksv/TennisCourtDetector, yastrebksv/TrackNet)의 코드는 쓰지 않았습니다.

## 실행할 때 내려받는 모델 (저장소에 넣지 않음)

| 모델 | 용도 | 코드 라이선스 | 가중치·학습 데이터 | 받는 곳 |
|---|---|---|---|---|
| RF-DETR Medium/Small/Nano ([roboflow/rf-detr](https://github.com/roboflow/rf-detr)) | 사람(선수) 감지 | Apache-2.0 | 이 크기들은 Apache-2.0으로 공개됩니다(README의 License 절). COCO로 사전학습했습니다. | `rfdetr` 패키지가 `~/.cache/roboflow`에 자동으로 내려받습니다. |
| WASB 테니스 가중치 (`wasb_tennis_best.pth.tar`, [MODEL_ZOO](https://github.com/nttcom/WASB-SBDT/blob/main/MODEL_ZOO.md)) | 공 감지 | MIT | TrackNet 테니스 데이터셋(방송 중계 영상에서 뽑은 프레임)으로 학습했습니다. **원 데이터셋의 이용 조건은 확인하지 못했습니다.** 개인 토이 프로젝트 용도로만 씁니다. | `surai`가 처음 실행될 때 Google Drive에서 `~/.cache/surai`로 내려받습니다(SHA-256 검사). |

## 파이썬 의존성

numpy(BSD), opencv-python(Apache-2.0), scipy(BSD), torch(BSD), rfdetr(Apache-2.0), gdown(MIT), pillow(MIT-CMU). 선택 의존성: yt-dlp(Unlicense), pytest(MIT), ruff(MIT).

## 쓰지 않은 것

- Ultralytics YOLO: AGPL-3.0이라 쓰지 않았습니다.
- SORT(`sort.py`, GPL-3.0)와 옛 SurAI 코드는 이 브랜치에서 지웠습니다. 옛 코드는 `main` 브랜치에 그대로 남아 있습니다.

## 영상

`tools/videos.csv`에는 개발·평가에 쓴 유튜브 영상의 주소만 적어 둡니다. 영상 파일, 영상에서 뽑은 프레임, 결과 영상은 저장소에 넣지 않습니다(`.gitignore`로 막아 둠). 영상의 권리는 각 채널에 있습니다.
