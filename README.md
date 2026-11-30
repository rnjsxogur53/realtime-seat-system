# Realtime Seat System - Camera

학생식당 좌석이 비어 있는지 카메라로 판단해서 **LED 매트릭스**와 **웹사이트**에 실시간으로 보여주는 시스템입니다.

```
OpenMV 카메라 (YOLO LC로 사람 감지)
   ├── Wi-Fi (TCP 5000, "0100") ──▶ Arduino UNO Q ──▶ LED 매트릭스 4개 (빨강 = 사용 중, 초록 = 빈자리)
   └── Wi-Fi (HTTPS API)        ──▶ 웹 서버       ──▶ 좌석 현황 웹페이지
```

## 폴더 구조

| 경로 | 내용 |
| --- | --- |
| `camera/main.py` | 카메라 최종 코드 (OpenMV Cam RT1062) |
| `camera/config_private.example.py` | 비밀값 설정 예시 |
| `camera/experiments/` | 개발 단계별 코드 (01 → 08) |
| `camera/tools/` | ROM 확인, 장치 키 삭제용 보조 코드 |

## 카메라 판정 방식

- **YOLO LC**(`/rom/yolo_lc_192.tflite`)로 화면 전체에서 사람을 찾습니다. 일반 YOLO는 이 보드에서 너무 느려(약 0.06fps) 경량 모델을 썼고, 약 3fps로 동작합니다.
- 좌석 영역의 **30% 이상**이 사람 박스와 겹치면 사용 중으로 봅니다. 한 사람은 가장 많이 겹치는 좌석 하나에만 배정합니다.
- 빈자리 → 사용 중: **1.5초** 동안 계속 감지되면 바뀝니다.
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
| `../main.py` | 08 + 자리 비움 20초 유지 (최종) |

## 실행 방법

### 카메라 (OpenMV IDE)
1. `camera/config_private.example.py`를 복사해 `config_private.py`로 이름을 바꾸고 값을 채웁니다.
2. `config_private.py`를 카메라 드라이브에 복사합니다.
3. `main.py`를 열고 **도구 → OpenMV Cam에 오픈 스크립트 저장(main.py로)** 를 누릅니다.
4. 처음 실행하면 페어링 코드로 서버에 등록하고, 관리자 승인 후 받은 장치 키를 `device_key.txt`에 저장합니다.

UNO Q(LED)와 웹 서버 코드는 각 담당 팀원이 관리합니다.

## 통신 형식

| 방향 | 방식 | 내용 |
| --- | --- | --- |
| 카메라 → UNO Q | TCP 5000 | `0100\n` (좌석 1~4, 0 = 빈자리, 1 = 사용 중), 변경 시 즉시 + 5초마다 |
| 카메라 → 웹 서버 | HTTPS | `POST /hardware/reports` (`occupied: true/false`), 변경 시 즉시 + 10초마다 |

## 주의

`config_private.py`와 `device_key.txt`는 비밀값이 들어 있어 깃허브에 올리지 않습니다(`.gitignore`).
