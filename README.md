# Realtime Seat System - Camera

학생식당 좌석이 비어 있는지 카메라로 판단해서 **LED 매트릭스**와 **웹사이트**에 실시간으로 보여주는 시스템입니다.

```
OpenMV 카메라 (YOLOv8n으로 머리 감지)
   ├── Wi-Fi (TCP 5000, "0100") ──▶ Arduino UNO Q ──▶ LED 매트릭스 4개 (빨강 = 사용 중, 초록 = 빈자리)
   └── Wi-Fi (HTTPS API)        ──▶ 웹 서버       ──▶ 좌석 현황 웹페이지
```

## 폴더 구조

| 경로 | 내용 |
| --- | --- |
| `camera/main.py` | 카메라 최종 코드 (OpenMV Cam RT1062) |
| `camera/config_private.example.py` | 비밀값 설정 예시 |
| `camera/experiments/` | 개발 단계별 코드 (01 → 09), 이전 최종 코드(`main_yolo_lc_old.py`) |
| `camera/tools/` | ROM 확인, 장치 키 삭제, 머리 감지 모델 변환(`export_head_model.py`) |

## 카메라 판정 방식

- **YOLOv8n 머리 감지 모델**(`head_v8n_160.tflite`)로 화면에서 사람 머리를 찾습니다.
  - 처음에는 사람 전체를 찾는 YOLO LC(약 3fps)를 썼지만, 위에서 비스듬히 내려다보는 구도라 붙어 앉은 사람이 박스 하나로 합쳐지거나 박스가 의자까지 길게 잡혔습니다.
  - 머리는 사람마다 따로 보이고 잘 가려지지 않아서 머리 감지로 바꿨습니다. 붙어 앉은 3명을 각각 구분했고, 사진 한 장에 약 1.8초(0.56fps) 걸립니다.
  - 모델은 PC에서 `camera/tools/export_head_model.py`로 int8 TFLite로 변환해 카메라 드라이브에 복사합니다(용량이 커서 깃허브에는 올리지 않음).
- 머리 중심점에서 **가장 가까운 좌석**이 **60픽셀 이내**면 그 좌석을 사용 중으로 봅니다. 한 사람은 좌석 하나에만 배정합니다.
- 좌석 영역은 의자가 아니라 **앉은 사람의 머리가 화면에 보이는 위치**에 맞춥니다(`09_head_detect_v8n.py`로 확인).
- 빈자리 → 사용 중: **사진 2장 연속**(약 2~5초) 감지되면 바뀝니다.
- 사용 중 → 빈자리: **20초** 동안 계속 비어 있어야 바뀝니다(화장실 등 잠깐 자리 비움 대비).

## 개발 단계 (`camera/experiments`)

| 파일 | 내용 |
| --- | --- |
| `01_brightness_test.py` | 카메라 연결 확인, 영역 밝기 측정 |
| `02_seat_detect.py` | 배경 차분으로 좌석 변화 감지 |
| `03_seat_detect_ai.py` | 배경 차분 + person_detect AI (의자 이동 구분) |
| `04_seat_detect_yolo.py` | YOLO LC로 사람 위치 감지 → 좌석 판정 |
| `05_seat_send_udp.py` | UNO Q로 UDP 전송 (초기 시도) |
| `06_seat_send_tcp.py` | UNO Q로 TCP 전송 (`0010` 형식) |
| `07_seat_send_server.py` | 웹 서버 API(세션, 좌석 보고) 연동 |
| `08_seat_send_pairing.py` | 웹 서버 자동 등록(페어링) 추가 |
| `main_yolo_lc_old.py` | 08 + 자리 비움 20초 유지 (YOLO LC 버전 최종) |
| `09_head_detect_v8n.py` | YOLOv8n 머리 감지 실험 (속도 측정, 좌석 위치 맞추기) |
| `../main.py` | 머리 감지 + UNO Q/웹 서버 연동 + 절전 (최종) |

## 실행 방법

### 카메라 (OpenMV IDE)
1. `camera/config_private.example.py`를 복사해 `config_private.py`로 이름을 바꾸고 값을 채웁니다.
2. `config_private.py`와 모델 파일 `head_v8n_160.tflite`를 카메라 드라이브에 복사합니다.
3. `main.py`를 열고 **도구 → OpenMV Cam에 오픈 스크립트 저장(main.py로)** 를 누릅니다.
4. 처음 실행하면 페어링 코드로 서버에 등록하고, 관리자 승인 후 받은 장치 키를 `device_key.txt`에 저장합니다.

UNO Q(LED)와 웹 서버 코드는 각 담당 팀원이 관리합니다.

## 통신 형식

| 방향 | 방식 | 내용 |
| --- | --- | --- |
| 카메라 → UNO Q | TCP 5000 | `0100\n` (좌석 1~4, 0 = 빈자리, 1 = 사용 중), 변경 시 즉시 + 5초마다 |
| UNO Q → 카메라 | TCP 5000 | `SLEEP` / `WAKE` (절전 요청). 카메라는 모든 좌석이 `0000`일 때만 잠들고 `SLEEPING 0000`, 깨면 `AWAKE` 전송 |
| 카메라 → 웹 서버 | HTTPS | `POST /hardware/reports` (`occupied: true/false`), 변경 시 즉시 + 10초마다 |

## 주의

`config_private.py`와 `device_key.txt`는 비밀값이 들어 있어 깃허브에 올리지 않습니다(`.gitignore`).
