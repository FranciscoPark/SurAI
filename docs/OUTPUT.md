# 결과 파일 형식

`surai analyze VIDEO -o OUT`을 실행하면 `OUT/` 폴더에 다음 파일이 생깁니다.

| 파일 | 내용 |
|---|---|
| `analysis.json` | 분석 결과 전체(아래 형식) |
| `overlay.mp4` | 원본 영상 위에 코트 선, 선수 상자, 공 궤적, 바운스(초록: 안, 빨강: 밖), 타구(보라색 +)를 그리고, 오른쪽 위에 미니맵을 넣은 영상 |
| `highlights.mp4` | 랠리 구간만 이어 붙인 영상 |
| `preview.jpg` | 이벤트가 가장 많은 랠리의 가운데 장면 |
| `detections.pkl` | 감지 중간 결과. `--reuse-detections`로 다시 쓸 수 있습니다. 내부용이라 형식은 바뀔 수 있습니다. |

## 좌표계

- **이미지 좌표**: 픽셀 단위이고 원점은 왼쪽 위입니다.
- **코트 좌표**: 미터 단위입니다.
  - x는 코트를 가로지르는 방향입니다. 카메라에서 볼 때 왼쪽 복식 사이드라인이 0, 오른쪽이 10.97입니다.
  - y는 코트 길이 방향입니다. 먼 쪽 베이스라인이 0, 가까운 쪽 베이스라인이 23.77, 네트가 11.885입니다.
- **프레임 번호**: `video.start_s`부터 센 번호입니다. 시간은 `frame / fps`입니다.

## `analysis.json`

```jsonc
{
  "version": "0.2.0",
  "video": {"path": "...", "fps": 30.0, "width": 1280, "height": 720, "start_s": 0.0, "frames": 900},
  "court": [  // 카메라 구간별 코트. found=false는 코트가 보이지 않는 구간(리플레이, 화면 전환 등)
    {"start_frame": 0, "end_frame": 840, "found": true, "score": 0.93,
     "homography_court_to_image": [[...], [...], [...]],  // 코트(m) -> 이미지(px)
     "corners_image": [[x, y], ...]}  // 먼 쪽 왼쪽, 먼 쪽 오른쪽, 가까운 쪽 오른쪽, 가까운 쪽 왼쪽 모서리
  ],
  "players": {  // far_1/far_2 = 네트 건너편, near_1/near_2 = 카메라 쪽. 자리 기준 이름이라 코트를 바꾸면 이어지지 않습니다.
    "far_1": {"side": "far", "columns": ["frame","x1","y1","x2","y2","court_x","court_y"], "rows": [[0, ...], ...]}
  },
  "ball": {"columns": ["frame","x","y","interpolated"], "rows": [[12, 640.5, 300.2, 0], ...]},
  "events": [
    {"type": "hit", "frame": 97, "time_s": 3.23, "xy": [x, y], "court": [cx, cy], "player": "near_2",
     "inside": null, "speed_kmh": 72.5, "shot_speed_kmh": 48.0},
     // shot_speed_kmh: 친 사람 발 위치에서 다음 이벤트(바운스 위치 또는 다음 타구자 발 위치)까지의 바닥 거리 / 시간.
     //   평균 속도라 실제 최고 속도보다 낮다. 다음 이벤트가 2.5초 안에 없으면 null.
     // speed_kmh: 내부 판정용 대략값(공중의 공을 바닥에 투영해 먼 쪽 타구는 크게 틀림). 통계에는 shot_speed_kmh를 쓴다.
    {"type": "bounce", "frame": 120, "time_s": 4.0, "xy": [x, y], "court": [cx, cy], "player": null,
     "inside": true, "speed_kmh": null}
  ],
  // 랠리 = 네트 양쪽이 번갈아 친 빠른 샷(약 45km/h 이상)의 연속. hits = 그 샷 수
  "rallies": [{"start": 0, "end": 450, "hits": 4, "bounces": 2, "start_s": 0.0, "end_s": 15.0}],
  "stats": {"rallies": 64, "rally_shots": 480, "rally_bounces": 211, "hits_all": 630, "bounces_all": 326,
            "ball_visible_ratio": 0.86, "court_found_ratio": 0.993,
            "players": {"far_1": {"seen_ratio": 0.986, "rally_distance_m": 477.0, "rally_shots": 72}}},
  "timing": {"court_s": 20.2, "detect_s": 150.2, "events_s": 0.1, "render_s": 20.3, "processing_fps": 12.0}
}
```

`court` 값은 타구 순간 공의 이미지 위치를 바닥 평면에 투영한 것입니다. 공이 바닥에 닿는 바운스에서는 정확하지만, 타구(공이 공중에 있음)에서는 대략적인 위치일 뿐입니다.
