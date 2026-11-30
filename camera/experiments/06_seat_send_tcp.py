# 06_seat_send_tcp.py  (UNO Q로 TCP 5000 포트에 "0010" 전송하는 최신 버전)
# 04_seat_detect_yolo.py + Wi-Fi 전송
#   - UNO Q   : Wi-Fi(TCP)로 "0100" + 줄바꿈 전송 (LED용, 팀원 main.py 형식)
#   - 웹 서버 : HTTP POST로 {"seats":[0,1,0,0], ...} 전송 (자리 표시용)
#   - 상태가 바뀌면 바로 보내고, 안 바뀌어도 HEARTBEAT_MS마다 한 번씩 보냄 (살아있다는 신호)
#   - 0 = 빈자리, 1 = 사용 중, 2 = 판단 불가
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
UNOQ_IP = "172.20.10.5"      # UNO Q의 IP (UNO Q 터미널에서 hostname -I)
UNOQ_PORT = 5000              # 팀원 main.py의 PORT와 같아야 함
TCP_TIMEOUT = 1               # UNO Q 연결/전송 기다리는 최대 시간(초)

SEND_TO_SERVER = False        # 웹 서버 준비되면 True로
SERVER_URL = "http://192.168.0.20:5000/api/seats"   # 웹 담당한테 받기
HTTP_TIMEOUT = 2              # 서버 응답 기다리는 최대 시간(초)

HEARTBEAT_MS = 5000           # 상태가 안 바뀌어도 이 간격마다 전송
WIFI_RETRY_MS = 10000         # Wi-Fi 끊겼을 때 재연결 시도 간격
CAMERA_ID = "cam1"            # 카메라가 여러 대일 때 구분용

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
    # 연결돼 있으면 True. 끊겨 있으면 WIFI_RETRY_MS마다 재연결 "시도"만 하고 기다리지 않음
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


# 처음 한 번은 최대 10초까지 기다려봄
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
    # 연결이 없으면 새로 연결하고 "0100\n" 전송. 실패하면 연결을 버리고 다음에 다시 연결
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


# ================= 웹 서버 (HTTP) =================
seq = 0


def send_server(values):
    global seq
    seq += 1
    data = {"camera": CAMERA_ID, "seq": seq, "seats": values}
    if requests is None:
        raise OSError("requests 모듈 없음")
    r = requests.post(SERVER_URL, json=data, timeout=HTTP_TIMEOUT)
    code = r.status_code
    r.close()
    if code != 200:
        raise OSError("HTTP %d" % code)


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
last_sent = None              # 마지막으로 보낸 값
last_send_time = -HEARTBEAT_MS
net_msg = ""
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

    # 4) 전송: 값이 바뀌었거나 HEARTBEAT_MS가 지났을 때만
    changed = values != last_sent
    due = time.ticks_diff(now, last_send_time) >= HEARTBEAT_MS
    ready = None not in state       # 처음 1.5초(판단 중)에는 안 보냄 - UNO Q는 0/1만 받음
    if ready and (changed or due):
        last_send_time = now
        online = wifi_ok(now)
        ok_u = ok_s = True
        if SEND_TO_UNOQ and online:
            try:
                send_unoq(values)
            except Exception as e:
                ok_u = False
                print("UNO Q 전송 실패:", e)
        elif SEND_TO_UNOQ:
            ok_u = False
        if SEND_TO_SERVER and online:
            try:
                send_server(values)
            except Exception as e:
                ok_s = False
                print("서버 전송 실패:", e)
        elif SEND_TO_SERVER:
            ok_s = False
        if ok_u and ok_s:
            last_sent = values
        net_msg = "U%s S%s" % ("o" if ok_u else "x", "o" if ok_s else "x")
        if changed:
            print("전송:", values, net_msg)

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
        wifi = "W" if wlan.isconnected() else "-"
        summary = "%d/%d %s %s" % (state.count(0), n, wifi, net_msg)
        img.draw_rectangle((0, 0, len(summary) * 8 + 6, 14), color=BLACK, fill=True)
        put_text(img, 3, 2, summary, WHITE)

    if DEBUG and time.ticks_diff(now, last_print) >= 1000:
        last_print = now
        print("사람 %d명" % len(people),
              "겹침:", ["%.2f" % b for b in best],
              "결과:", values, "fps: %.1f" % clock.fps())

    gc.collect()
