# 07_seat_send_server.py
# 06_seat_send_tcp.py + 웹 서버 전송 (웹 담당 "하드웨어 연동 API" 형식)
#   - UNO Q   : Wi-Fi(TCP)로 "0100" + 줄바꿈 (LED용) - 06과 동일
#   - 웹 서버 : 1) 부팅 후 POST /hardware/session 으로 세션 열기 (한 번만)
#               2) POST /hardware/reports 로 좌석 상태 보고 (바뀌면 바로, 아니면 10초마다)
#                  {"device_uid":..., "session_id":..., "sequence":N,
#                   "seats":[{"number":1,"occupied":true}, ...]}
#   - 영상, 좌표, 사람 정보는 서버로 보내지 않음
import csi
import time
import ml
import gc
import network
import socket
from ml.postprocessing.darknet import YoloLC

try:
    import requests
except ImportError:
    requests = None

# ================= 네트워크 설정 (여기만 바꾸면 돼) =================
WIFI_SSID = "YOUR_WIFI_SSID"
WIFI_PASSWORD = "YOUR_WIFI_PASSWORD"

SEND_TO_UNOQ = True
UNOQ_IP = "172.20.10.5"       # UNO Q의 IP (UNO Q 터미널에서 ip -4 addr show wlan0)
UNOQ_PORT = 5000              # 팀원 main.py의 PORT와 같아야 함
TCP_TIMEOUT = 1               # UNO Q 연결/전송 기다리는 최대 시간(초)
UNOQ_HEARTBEAT_MS = 5000      # UNO Q: 안 바뀌어도 이 간격마다 전송

SEND_TO_SERVER = True
API_BASE = "https://YOUR_SERVER"   # 웹 담당한테 받기 (끝에 / 붙이지 말기)
DEVICE_UID = "camera-1"               # 웹 담당이 등록한 장치 UID
DEVICE_KEY = "여기에-장치-키"           # 웹 담당이 준 장치 키 (다른 사람한테 보여주지 말기!)
HTTP_TIMEOUT = 3              # 서버 응답 기다리는 최대 시간(초)
REPORT_MS = 10000             # 서버: 안 바뀌어도 이 간격마다 보고 (API 문서 권장 10초)

# 카메라 좌석(SEATS 순서) -> 서버에 등록된 좌석 번호
# 서버 관리자 화면에 등록된 번호와 꼭 같아야 함 (하나라도 없으면 보고 전체가 거부됨)
SEAT_NUMBERS = [1, 2, 3, 4]

WIFI_RETRY_MS = 10000         # Wi-Fi 끊겼을 때 재연결 시도 간격

# ================= 좌석 / 판정 설정 =================
SEATS = [
    (50, 150, 50, 50),    # 좌석 1 (앞쪽 왼쪽)
    (200, 150, 50, 50),   # 좌석 2 (앞쪽 오른쪽)
    (50, 60, 50, 50),     # 좌석 3 (뒤쪽 왼쪽)
    (200, 60, 50, 50),    # 좌석 4 (뒤쪽 오른쪽)
]

DETECT_TH = 0.4
OVERLAP_TH = 0.3
HOLD_MS = 1500
SHOW_PERSON = True
SHOW_SUMMARY = True
DEBUG = True

GREEN = (0, 220, 0)
RED = (255, 40, 40)
GRAY = (170, 170, 170)
BLUE = (40, 120, 255)
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)


def put_text(img, x, y, text, color):
    try:
        img.draw_string(x, y, text, color=color)
    except TypeError:
        img.draw_string((x, y), text, color=color)


def overlap_ratio(seat, box):
    sx, sy, sw, sh = seat
    bx, by, bw, bh = box
    ix = max(0, min(sx + sw, bx + bw) - max(sx, bx))
    iy = max(0, min(sy + sh, by + bh) - max(sy, by))
    return (ix * iy) / (sw * sh)


# ================= Wi-Fi =================
wlan = network.WLAN(network.STA_IF)
wlan.active(True)
last_wifi_try = -WIFI_RETRY_MS


def wifi_ok(now):
    global last_wifi_try
    if wlan.isconnected():
        return True
    if time.ticks_diff(now, last_wifi_try) >= WIFI_RETRY_MS:
        last_wifi_try = now
        print("Wi-Fi 연결 시도:", WIFI_SSID)
        try:
            wlan.connect(WIFI_SSID, WIFI_PASSWORD)
        except OSError as e:
            print("Wi-Fi 연결 오류:", e)
    return False


wlan.connect(WIFI_SSID, WIFI_PASSWORD)
for _ in range(20):
    if wlan.isconnected():
        break
    time.sleep_ms(500)
if wlan.isconnected():
    print("Wi-Fi 연결됨, 카메라 IP:", wlan.ifconfig()[0])
else:
    print("Wi-Fi 아직 연결 안 됨 - 감지는 계속하고 연결되면 전송 시작")

# ================= UNO Q (TCP) =================
tcp = None


def send_unoq(values):
    global tcp
    msg = ("".join(str(v) for v in values) + "\n").encode()
    try:
        if tcp is None:
            addr = socket.getaddrinfo(UNOQ_IP, UNOQ_PORT)[0][-1]
            tcp = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            tcp.settimeout(TCP_TIMEOUT)
            tcp.connect(addr)
            print("UNO Q 연결됨:", UNOQ_IP, UNOQ_PORT)
        tcp.send(msg)
    except Exception:
        if tcp is not None:
            try:
                tcp.close()
            except Exception:
                pass
        tcp = None
        raise


# ================= 웹 서버 (하드웨어 연동 API) =================
HEADERS = {
    "Authorization": "Bearer " + DEVICE_KEY,
    "Content-Type": "application/json",
}

session_id = None
sequence = 0
server_stopped = False        # 401/413/422 등 설정 문제면 전송 중단 (반복해봐야 계속 거부됨)
next_try = 0                  # 이 시각 전에는 서버 요청 안 함 (실패 후 대기)
backoff_ms = 1000
last_report = None            # 마지막으로 서버가 받아준 보고 내용
last_report_time = -REPORT_MS


def post(path, body):
    # (상태코드, 응답 JSON 또는 None) 반환. 연결 실패는 예외
    try:
        r = requests.post(API_BASE + path, json=body, headers=HEADERS, timeout=HTTP_TIMEOUT)
    except TypeError:
        # timeout 인자를 지원하지 않는 requests 버전 대비
        r = requests.post(API_BASE + path, json=body, headers=HEADERS)
    try:
        code = r.status_code
        try:
            data = r.json()
        except Exception:
            data = None
    finally:
        r.close()
    return code, data


def error_code(data):
    try:
        return data["error"]["code"]
    except Exception:
        return "?"


def open_session():
    global session_id, sequence
    code, data = post("/hardware/session", {"device_uid": DEVICE_UID})
    if code == 200 and data and "session_id" in data:
        session_id = data["session_id"]
        sequence = 0
        print("서버 세션 시작:", session_id,
              "좌석 만료 %s초" % data.get("seat_timeout_seconds"))
        return True
    print("세션 실패: HTTP %d %s" % (code, error_code(data)))
    if code in (401, 413, 422):
        stop_server(code, data)
    return False


def stop_server(code, data):
    global server_stopped
    server_stopped = True
    print("!! 서버 전송 중단 (HTTP %d %s) - 장치 UID/키/좌석 번호 설정 확인 필요"
          % (code, error_code(data)))


def server_tick(now, values, force):
    # 반환: "o" 성공, "x" 실패/대기, "!" 설정 문제로 중단
    global session_id, sequence, next_try, backoff_ms, last_report, last_report_time
    if server_stopped:
        return "!"
    if time.ticks_diff(now, next_try) < 0:
        return "x"

    # 판단 중(None/2)인 좌석은 빼고 보냄 -> 서버에서 만료되면 unknown 처리됨
    seats = [{"number": SEAT_NUMBERS[i], "occupied": v == 1}
             for i, v in enumerate(values) if v in (0, 1)]
    if not force and seats == last_report:
        return "o"

    try:
        if session_id is None and not open_session():
            next_try = time.ticks_add(now, 5000)        # 세션 실패: 5초 뒤 재시도
            return "!" if server_stopped else "x"

        body = {"device_uid": DEVICE_UID, "session_id": session_id,
                "sequence": sequence, "seats": seats}
        code, data = post("/hardware/reports", body)
    except Exception as e:
        # 연결 실패: 결과를 모르니 이번 시퀀스는 버리고 다음엔 새 번호로 (건너뛰기 허용됨)
        print("서버 연결 실패:", e)
        sequence += 1
        next_try = time.ticks_add(now, backoff_ms)
        backoff_ms = min(backoff_ms * 2, 8000)
        return "x"

    if code == 200:
        sequence += 1
        backoff_ms = 1000
        last_report = seats
        last_report_time = now
        if data and data.get("duplicate"):
            print("서버: 중복 보고로 처리됨")
        return "o"

    err = error_code(data)
    if code == 409 and err == "session_required":
        print("서버: 세션 다시 열기")
        session_id = None
        next_try = time.ticks_add(now, 1000)
        return "x"
    if code in (401, 409, 413, 422):
        stop_server(code, data)
        return "!"
    # 5xx 등: 잠깐 기다렸다 다시
    print("서버 오류: HTTP %d %s" % (code, err))
    sequence += 1
    next_try = time.ticks_add(now, backoff_ms)
    backoff_ms = min(backoff_ms * 2, 8000)
    return "x"


if SEND_TO_SERVER and requests is None:
    print("!! requests 모듈이 없어서 서버 전송 불가")
    SEND_TO_SERVER = False
if SEND_TO_SERVER and len(SEAT_NUMBERS) != len(SEATS):
    print("!! SEAT_NUMBERS 개수가 SEATS 개수와 달라서 서버 전송 불가")
    SEND_TO_SERVER = False

# ================= AI 모델 =================
model = ml.Model("/rom/yolo_lc_192.tflite", postprocess=YoloLC(threshold=DETECT_TH))
labels = list(model.labels)
print("라벨:", labels)
PERSON_IDS = [i for i, nm in enumerate(labels) if "person" in nm.lower()]
if not PERSON_IDS:
    PERSON_IDS = list(range(len(labels)))

# ================= 카메라 =================
cam = csi.CSI()
cam.reset()
cam.pixformat(csi.RGB565)
cam.framesize(csi.QVGA)
cam.snapshot(time=2000)
print("감지 시작")

n = len(SEATS)
state = [None] * n
cand = [None] * n
since = [time.ticks_ms()] * n
last_print = time.ticks_ms()
last_unoq = None
last_unoq_time = -UNOQ_HEARTBEAT_MS
u_msg = "-"
s_msg = "-"
clock = time.clock()

# ================= 메인 루프 =================
while True:
    clock.tick()
    img = cam.snapshot()
    now = time.ticks_ms()

    # 1) 사람 찾기
    people = []
    for cls, dets in enumerate(model.predict([img])):
        if cls not in PERSON_IDS:
            continue
        for rect, score in dets:
            people.append((tuple(int(v) for v in rect), score))

    # 2) 사람마다 가장 많이 겹치는 좌석 하나에만 배정
    best = [0.0] * n
    for rect, score in people:
        ratios = [overlap_ratio(s, rect) for s in SEATS]
        k = max(range(n), key=lambda j: ratios[j])
        if ratios[k] > best[k]:
            best[k] = ratios[k]

    # 3) 좌석 상태 확정
    for i in range(n):
        c = 1 if best[i] >= OVERLAP_TH else 0
        if c != cand[i]:
            cand[i] = c
            since[i] = now
        elif time.ticks_diff(now, since[i]) >= HOLD_MS:
            state[i] = c

    values = [2 if s is None else s for s in state]
    ready = None not in state
    online = wifi_ok(now)

    # 4-1) UNO Q: 바뀌면 바로, 아니면 5초마다 (판단 중에는 안 보냄)
    if SEND_TO_UNOQ and ready and online and (
            values != last_unoq or
            time.ticks_diff(now, last_unoq_time) >= UNOQ_HEARTBEAT_MS):
        last_unoq_time = now
        try:
            send_unoq(values)
            if values != last_unoq:
                print("UNO Q 전송:", values)
            last_unoq = values
            u_msg = "o"
        except Exception as e:
            u_msg = "x"
            print("UNO Q 전송 실패:", e)

    # 4-2) 서버: 바뀌면 바로, 아니면 10초마다
    if SEND_TO_SERVER and ready and online:
        force = time.ticks_diff(now, last_report_time) >= REPORT_MS
        s_msg = server_tick(now, values, force)

    # ---- 화면 표시 ----
    if SHOW_PERSON:
        for rect, score in people:
            img.draw_rectangle(rect, color=BLUE, thickness=1)
            put_text(img, rect[0] + 2, rect[1] + 2, "%.2f" % score, BLUE)

    for i, roi in enumerate(SEATS):
        x, y, w, h = roi
        color = GRAY if state[i] is None else (RED if state[i] == 1 else GREEN)
        img.draw_rectangle(roi, color=color, thickness=2)
        put_text(img, x + 3, y + 3, str(i + 1), color)

    if SHOW_SUMMARY:
        wifi = "W" if online else "-"
        summary = "%d/%d %s U%s S%s" % (state.count(0), n, wifi, u_msg, s_msg)
        img.draw_rectangle((0, 0, len(summary) * 8 + 6, 14), color=BLACK, fill=True)
        put_text(img, 3, 2, summary, WHITE)

    if DEBUG and time.ticks_diff(now, last_print) >= 1000:
        last_print = now
        print("사람 %d명" % len(people),
              "결과:", values, "seq:", sequence, "fps: %.1f" % clock.fps())

    gc.collect()
