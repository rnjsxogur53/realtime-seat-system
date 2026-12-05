# main.py — OpenMV 카메라 최종 코드 (머리 감지 버전)
# 감지 모델을 YOLO LC(사람 전체) -> YOLOv8n 머리 감지로 교체 (이전 버전: experiments/main_yolo_lc_old.py)
#   - 비밀값(Wi-Fi, UNO Q IP, 서버 주소, 페어링 코드)은 config_private.py에서 불러옴
#   - 모델 파일 head_v8n_160.tflite를 카메라 드라이브 루트에 복사해야 함
#   - 추론 약 1.8초/장 (0.56fps, 09_head_detect_v8n.py로 측정) -> HOLD_MS 1000 (사진 2장 연속 확인)
#   - 머리 박스 중심 -> 가장 가까운 좌석 중심 (SEAT_DIST_TH 이내)
# UNO Q에서 같은 TCP 연결로 SLEEP/WAKE를 받는다.
# 절전 중 UNO Q: SLEEPING 0000, 웹 서버: 기존 0000 보고.
import csi
import time
import ml
import gc
import network
import socket
import select
import machine
import ubinascii
from ml.postprocessing.ultralytics import YoloV8

try:
    import requests
except ImportError:
    requests = None

# ================= 절전 현장 조정값 (밀리초) =================
POWER_SAVE = True             # False: UNO Q의 절전 요청을 무시
UNOQ_HEARTBEAT_MS = 5000      # main.py의 IDLE_TIMEOUT(초)보다 짧게 설정
SLEEP_POLL_MS = 200          # 절전 중 TCP 명령 확인 사이의 대기
TCP_RETRY_MS = 1000          # UNO Q TCP 재연결 간격
CAMERA_WARMUP_MS = 2000      # 부팅 및 센서 복귀 후 영상 안정화

# ================= 네트워크 설정 (여기만 바꾸면 돼) =================
# 비밀값은 config_private.py에 따로 저장 (깃허브에 올리지 않음)
# config_private.example.py를 복사해서 config_private.py로 만들고 값을 채워줘
from config_private import WIFI_SSID, WIFI_PASSWORD, UNOQ_IP, API_BASE, PAIRING_CODE

SEND_TO_UNOQ = True          # UNO Q 연결할 때 True로
UNOQ_PORT = 5000              # 팀원 main.py의 PORT와 같아야 함
TCP_TIMEOUT = 1               # UNO Q 연결/전송 기다리는 최대 시간(초)

SEND_TO_SERVER = True
DEVICE_UID = ""               # 비워두면 카메라 하드웨어 고유번호를 자동으로 사용 (권장)
DEVICE_KEY = ""               # 수동 등록으로 키를 받았을 때만 입력. 비워두면 자동 등록
KEY_FILE = "device_key.txt"   # 자동 등록으로 받은 키를 카메라 안에 저장하는 파일
HTTP_TIMEOUT = 3              # 서버 응답 기다리는 최대 시간(초)
REPORT_MS = 10000             # 서버: 안 바뀌어도 이 간격마다 보고 (API 문서 권장 10초)

# 카메라 좌석(SEATS 순서) -> 서버에 등록된 좌석 번호
# 서버 관리자 화면에 등록된 번호와 꼭 같아야 함 (하나라도 없으면 보고 전체가 거부됨)
SEAT_NUMBERS = [1, 2, 3, 4]

WIFI_RETRY_MS = 10000         # Wi-Fi 끊겼을 때 재연결 시도 간격

# ================= 좌석 / 판정 설정 =================
SEATS = [
    (30, 150, 60, 60),    # 좌석 1 (앞쪽 왼쪽)
    (220, 150, 60, 60),   # 좌석 2 (앞쪽 오른쪽)
    (50, 50, 60, 60),     # 좌석 3 (뒤쪽 왼쪽)
    (200, 50, 60, 60),    # 좌석 4 (뒤쪽 오른쪽)
]

DETECT_TH = 0.3
OVERLAP_TH = 0.3
SEAT_DIST_TH = 60       # 머리 박스 중심이 좌석 중심에서 이 거리(픽셀) 안에 있어야 그 좌석에 앉은 것으로 봄
HOLD_MS = 1000          # 모델이 느려서(약 1.8초/장) 사진 2장 연속으로 보이면 착석
LEAVE_HOLD_MS = 20000   # 사용 중 -> 빈자리는 20초 동안 계속 비어 있어야 바뀜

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
last_wifi_try = time.ticks_add(time.ticks_ms(), -WIFI_RETRY_MS)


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
tcp_poll = None
tcp_buffer = b""
next_tcp_try = time.ticks_ms()


def close_unoq():
    global tcp, tcp_poll, tcp_buffer
    if tcp is not None:
        try:
            tcp.close()
        except OSError:
            pass
    tcp = tcp_poll = None
    tcp_buffer = b""


def send_unoq(frame):
    payload = frame + b"\n"
    try:
        while payload:
            written = tcp.send(payload)
            if not written:
                raise OSError("UNO Q 소켓 전송 중 종료")
            payload = payload[written:]
        return True
    except OSError as e:
        print("UNO Q 전송 실패:", e)
        close_unoq()
        return False


def connect_unoq(now):
    global tcp, tcp_poll, next_tcp_try
    if time.ticks_diff(now, next_tcp_try) < 0:
        return
    next_tcp_try = time.ticks_add(now, TCP_RETRY_MS)
    try:
        addr = socket.getaddrinfo(UNOQ_IP, UNOQ_PORT)[0][-1]
        tcp = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        tcp.settimeout(TCP_TIMEOUT)
        tcp.connect(addr)
        tcp_poll = select.poll()
        tcp_poll.register(tcp, select.POLLIN)
        if send_unoq(b"AWAKE" if awake else b"SLEEPING 0000"):
            print("UNO Q 연결됨:", UNOQ_IP, UNOQ_PORT)
    except OSError as e:
        print("UNO Q 연결 실패:", e)
        close_unoq()


def read_commands():
    global tcp_buffer
    commands = []
    try:
        for event in tcp_poll.poll(0):
            flags = event[1]
            if flags & (select.POLLHUP | select.POLLERR):
                raise OSError("UNO Q 소켓 종료")
            if flags & select.POLLIN:
                chunk = tcp.recv(32)
                if not chunk:
                    raise OSError("UNO Q 연결 종료")
                tcp_buffer += chunk
        while b"\n" in tcp_buffer:
            line, tcp_buffer = tcp_buffer.split(b"\n", 1)
            commands.append(line.rstrip(b"\r"))
        if len(tcp_buffer) > 32:
            raise OSError("UNO Q 명령 길이 초과")
    except OSError as e:
        print("UNO Q 명령 수신 실패:", e)
        close_unoq()
    return commands


# ================= 웹 서버 (하드웨어 연동 API) =================
# 흐름: [장치 키 없음] 등록 요청 -> 관리자 승인 대기 -> 키 받기 -> 수령 확인 -> 키 파일에 저장
#       [장치 키 있음] 세션 열기 -> 좌석 보고 (바뀌면 바로, 아니면 10초마다)
if not DEVICE_UID:
    DEVICE_UID = ubinascii.hexlify(machine.unique_id()).decode()
print("장치 UID:", DEVICE_UID)


def load_key():
    if DEVICE_KEY:
        return DEVICE_KEY
    try:
        with open(KEY_FILE) as f:
            k = f.read().strip()
            return k or None
    except OSError:
        return None


def save_key(k):
    try:
        with open(KEY_FILE, "w") as f:
            f.write(k)
        print("장치 키를 카메라에 저장함:", KEY_FILE)
    except OSError as e:
        print("!! 장치 키 저장 실패 (재부팅하면 다시 등록 필요):", e)


device_key = load_key()
# 등록 단계: "register" -> "status" -> "confirm" -> "ready"
if device_key:
    prov = "ready"
    print("저장된 장치 키 사용")
elif PAIRING_CODE:
    prov = "register"
else:
    prov = "stopped"
    print("!! 장치 키도 페어링 코드도 없음 - PAIRING_CODE를 넣어줘")
reg_secret = None

session_id = None
sequence = 0
server_stopped = prov == "stopped"
next_try = 0
backoff_ms = 1000
last_report = None
last_report_time = -REPORT_MS


def post(path, body, token):
    # (상태코드, 응답 JSON 또는 None) 반환. 연결 실패는 예외
    headers = {"Authorization": "Bearer " + token, "Content-Type": "application/json"}
    try:
        r = requests.post(API_BASE + path, json=body, headers=headers, timeout=HTTP_TIMEOUT)
    except TypeError:
        r = requests.post(API_BASE + path, json=body, headers=headers)
    try:
        code = r.status_code
        try:
            data = r.json()
        except Exception:
            data = None
    finally:
        # OpenMV의 requests 응답에는 close()가 없을 수 있어서 있을 때만 호출
        closer = getattr(r, "close", None)
        if closer:
            try:
                closer()
            except Exception:
                pass
    return code, data


def error_code(data):
    try:
        return data["error"]["code"]
    except Exception:
        return "?"


def stop_server(msg):
    global server_stopped
    server_stopped = True
    print("!! 서버 전송 중단:", msg)


def wait(now, ms):
    global next_try
    next_try = time.ticks_add(now, ms)


def fail_backoff(now):
    global backoff_ms
    wait(now, backoff_ms)
    backoff_ms = min(backoff_ms * 2, 8000)


def provisioning_step(now):
    # 등록 단계를 한 걸음 진행 (오래 기다리는 동안에도 감지/UNO Q 전송은 계속 돌아감)
    global prov, reg_secret, device_key, backoff_ms
    if prov == "register":
        code, data = post("/provisioning/register",
                          {"device_uid": DEVICE_UID, "seat_numbers": SEAT_NUMBERS,
                           "model": "OpenMV RT1062", "firmware_version": "1.0"},
                          PAIRING_CODE)
        if code == 200 and data and data.get("registration_secret"):
            reg_secret = data["registration_secret"]
            prov = "status"
            backoff_ms = 1000
            print("등록 요청 완료 - 관리자 페이지에서 승인해줘 (UID %s)" % DEVICE_UID)
            wait(now, int(data.get("retry_after_seconds") or 10) * 1000)
            return
        err = error_code(data)
        if code == 429:
            print("등록: 요청이 너무 많음, 60초 대기")
            wait(now, 60000)
        elif code == 409 and err == "device_already_registered":
            stop_server("이 카메라는 이미 등록됨 - 웹 담당에게 장치 키 재발급 또는 장치 삭제 요청")
        elif code in (401, 413, 422):
            stop_server("등록 실패 HTTP %d %s - 페어링 코드 확인/새 코드 필요" % (code, err))
        else:
            print("등록: HTTP %d %s, 다시 시도" % (code, err))
            fail_backoff(now)
        return

    if prov == "status":
        code, data = post("/provisioning/status", {"device_uid": DEVICE_UID}, reg_secret)
        if code == 401:
            print("등록: 비밀값 무효 - 다시 등록")
            prov = "register"
            wait(now, 1000)
            return
        if code != 200 or not data:
            print("등록 상태 확인: HTTP %d %s" % (code, error_code(data)))
            fail_backoff(now)
            return
        backoff_ms = 1000
        st = data.get("status")
        if st == "pending":
            print("관리자 승인 대기 중...")
            wait(now, int(data.get("retry_after_seconds") or 10) * 1000)
        elif st == "approved" and data.get("credential"):
            device_key = data["credential"]       # 항상 마지막으로 받은 키만 사용
            save_key(device_key)
            prov = "confirm"
            print("승인됨 - 장치 키 받음")
        elif st == "completed":
            if device_key:
                prov = "ready"
            else:
                stop_server("등록은 끝났는데 키가 없음 - 웹 담당에게 키 재발급 요청")
        else:
            stop_server("등록 %s - 새 페어링 코드 필요" % st)
        return

    if prov == "confirm":
        code, data = post("/hardware/registration/confirm", {"device_uid": DEVICE_UID}, device_key)
        if code == 200:
            prov = "ready"
            print("등록 완료! 이제 좌석 보고 시작")
        else:
            # 확인 실패: 상태를 다시 확인 (completed면 키 그대로, approved면 새 키)
            print("수령 확인 실패 HTTP %d %s - 상태 다시 확인" % (code, error_code(data)))
            prov = "status"
            fail_backoff(now)


def open_session():
    global session_id, sequence
    code, data = post("/hardware/session", {"device_uid": DEVICE_UID}, device_key)
    if code == 200 and data and "session_id" in data:
        session_id = data["session_id"]
        sequence = 0
        print("서버 세션 시작:", session_id,
              "좌석 만료 %s초" % data.get("seat_timeout_seconds"))
        return True
    print("세션 실패: HTTP %d %s" % (code, error_code(data)))
    if code in (401, 413, 422):
        stop_server("세션 HTTP %d %s - 장치 키/활성 상태 확인" % (code, error_code(data)))
    return False


def server_tick(now, values, force):
    # 반환: "o" 성공, "x" 실패/대기, "p" 등록 진행 중, "!" 설정 문제로 중단
    global session_id, sequence, backoff_ms, last_report, last_report_time
    if server_stopped:
        return "!"
    if time.ticks_diff(now, next_try) < 0:
        return "p" if prov != "ready" else ("o" if last_report is not None else "x")

    try:
        if prov != "ready":
            provisioning_step(now)
            return "!" if server_stopped else "p"

        seats = [{"number": SEAT_NUMBERS[i], "occupied": v == 1}
                 for i, v in enumerate(values) if v in (0, 1)]
        if not force and seats == last_report:
            return "o"

        if session_id is None and not open_session():
            wait(now, 5000)
            return "!" if server_stopped else "x"

        body = {"device_uid": DEVICE_UID, "session_id": session_id,
                "sequence": sequence, "seats": seats}
        code, data = post("/hardware/reports", body, device_key)
    except Exception as e:
        # 연결 실패: 결과를 모르니 다음엔 새 시퀀스로 (건너뛰기 허용됨)
        print("서버 연결 실패:", e)
        if prov == "ready":
            sequence += 1
        fail_backoff(now)
        return "x"

    if code == 200:
        sequence += 1
        backoff_ms = 1000
        last_report = seats
        last_report_time = now
        return "o"

    err = error_code(data)
    if code == 409 and err == "session_required":
        print("서버: 세션 다시 열기")
        session_id = None
        wait(now, 1000)
        return "x"
    if code in (401, 409, 413, 422):
        stop_server("보고 HTTP %d %s - 장치 키/좌석 번호 확인" % (code, err))
        return "!"
    print("서버 오류: HTTP %d %s" % (code, err))
    sequence += 1
    fail_backoff(now)
    return "x"


if SEND_TO_SERVER and requests is None:
    print("!! requests 모듈이 없어서 서버 전송 불가")
    SEND_TO_SERVER = False
if SEND_TO_SERVER and len(SEAT_NUMBERS) != len(SEATS):
    print("!! SEAT_NUMBERS 개수가 SEATS 개수와 달라서 서버 전송 불가")
    SEND_TO_SERVER = False

# ================= AI 모델 =================
MODEL_PATH = "head_v8n_160.tflite"   # 카메라 드라이브 루트에 복사한 머리 감지 모델
LOAD_TO_FB = False                   # 메모리 부족(MemoryError) 나면 True로
model = ml.Model(MODEL_PATH, load_to_fb=LOAD_TO_FB,
                 postprocess=YoloV8(threshold=DETECT_TH, nms_threshold=0.4, nms_sigma=0.5))
print("모델 로드:", MODEL_PATH)
# 머리 1종류만 있는 모델이라 0번 = 머리 (라벨 정보가 없을 수 있어서 고정)
PERSON_IDS = [0]

# ================= 카메라 =================
cam = csi.CSI()
cam.reset()
cam.pixformat(csi.RGB565)
cam.framesize(csi.QVGA)
cam.snapshot(time=CAMERA_WARMUP_MS)
print("감지 시작")

n = len(SEATS)
awake = True
sensor_asleep = False
state = [None] * n
cand = [None] * n
since = [time.ticks_ms()] * n
last_print = time.ticks_ms()
last_unoq = None
last_unoq_time = time.ticks_add(time.ticks_ms(), -UNOQ_HEARTBEAT_MS)
u_msg = "-"
s_msg = "-"
clock = time.clock()

def restore_detection():
    global awake, sensor_asleep, state, cand, since, last_unoq
    if sensor_asleep:
        try:
            cam.sleep(False)
        except Exception as e:
            print("센서 복귀 실패, CSI 재설정:", e)
            cam.reset()
            cam.pixformat(csi.RGB565)
            cam.framesize(csi.QVGA)
        cam.snapshot(time=CAMERA_WARMUP_MS)
    sensor_asleep = False
    awake = True
    state = [None] * n
    cand = [None] * n
    since = [time.ticks_ms()] * n
    last_unoq = None


# ================= 메인 루프 =================
while True:
    clock.tick()
    now = time.ticks_ms()
    online = wifi_ok(now)
    if not online and tcp is not None:
        close_unoq()

    commands = read_commands() if tcp is not None else []
    sleep_requested = POWER_SAVE and b"SLEEP" in commands and b"WAKE" not in commands
    if b"WAKE" in commands:
        restore_detection()
        if tcp is not None:
            send_unoq(b"AWAKE")
        print("WAKE: 새 영상으로 좌석 재확인")

    if SEND_TO_UNOQ and online and tcp is None:
        connect_unoq(time.ticks_ms())
        last_unoq = None

    if not awake:
        now = time.ticks_ms()
        values = [0] * n
        if tcp is not None and time.ticks_diff(now, last_unoq_time) >= UNOQ_HEARTBEAT_MS:
            last_unoq_time = now
            if not send_unoq(b"SLEEPING 0000"):
                continue
        if SEND_TO_SERVER and online:
            force = time.ticks_diff(now, last_report_time) >= REPORT_MS
            server_tick(now, values, force)
        time.sleep_ms(SLEEP_POLL_MS)
        continue

    img = cam.snapshot()
    now = time.ticks_ms()

    # 1) 머리 찾기 (변수 이름은 기존 코드와 맞추려고 people 그대로 사용)
    people = []
    for cls, dets in enumerate(model.predict([img])):
        if cls not in PERSON_IDS:
            continue
        for rect, score in dets:
            people.append((tuple(int(v) for v in rect), score))

    # 2) 머리마다 "박스 중심"에서 가장 가까운 좌석 하나에만 배정
    best = [0.0] * n
    for rect, score in people:
        cx = rect[0] + rect[2] // 2
        cy = rect[1] + rect[3] // 2
        dists = [((cx - (sx + sw // 2)) ** 2 + (cy - (sy + sh // 2)) ** 2) ** 0.5
                 for sx, sy, sw, sh in SEATS]
        k = min(range(n), key=lambda j: dists[j])
        if dists[k] <= SEAT_DIST_TH:
            best[k] = 1.0

    # 3) 좌석 상태 확정
    #    - 빈자리 -> 사용 중: HOLD_MS(1초, 실제로는 사진 2장) 동안 계속 사람이 보이면
    #    - 사용 중 -> 빈자리: LEAVE_HOLD_MS(20초) 동안 계속 비어 있으면 (화장실 등 잠깐 자리 비움 대비)
    for i in range(n):
        c = 1 if best[i] >= OVERLAP_TH else 0
        if c != cand[i]:
            cand[i] = c
            since[i] = now
        else:
            hold = LEAVE_HOLD_MS if (state[i] == 1 and c == 0) else HOLD_MS
            if time.ticks_diff(now, since[i]) >= hold:
                state[i] = c

    values = [2 if s is None else s for s in state]
    ready = None not in state
    online = wifi_ok(now)

    # 좌석이 미확정이어도 연결 유지. 점유 후보가 생기면 빈자리 타이머를 취소.
    if not ready:
        frame = b"UNKNOWN"
    elif all(s == 0 for s in state) and (1 in cand or not POWER_SAVE):
        frame = b"BUSY 0000"
    else:
        frame = "".join(str(v) for v in values).encode()
    if sleep_requested and tcp is not None and frame == b"0000":
        if send_unoq(b"SLEEPING 0000"):
            awake = False
            last_unoq_time = time.ticks_ms()
            try:
                cam.sleep(True)
                sensor_asleep = True
            except Exception as e:
                print("센서 절전 미지원, 촬영/추론만 중지:", e)
            continue
    if tcp is not None and (
            frame != last_unoq or
            time.ticks_diff(now, last_unoq_time) >= UNOQ_HEARTBEAT_MS):
        last_unoq_time = now
        u_msg = "o" if send_unoq(frame) else "x"
        if u_msg == "o":
            if frame != last_unoq:
                print("UNO Q 전송:", frame)
            last_unoq = frame

    # 4-2) 서버: 바뀌면 바로, 아니면 10초마다
    if SEND_TO_SERVER and ready and online:
        force = time.ticks_diff(now, last_report_time) >= REPORT_MS
        s_msg = server_tick(now, values, force)

    # ---- 화면 표시 ----
    if SHOW_PERSON:
        for rect, score in people:
            img.draw_rectangle(rect, color=BLUE, thickness=1)
            put_text(img, rect[0] + 2, rect[1] + 2, "%.2f" % score, BLUE)
            # 머리 중심점 (이 점에서 가장 가까운 좌석으로 판정)
            img.draw_rectangle((rect[0] + rect[2] // 2 - 2, rect[1] + rect[3] // 2 - 2, 5, 5),
                               color=BLUE, fill=True)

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
        print("머리 %d명" % len(people),
              "결과:", values, "seq:", sequence, "fps: %.1f" % clock.fps())

    gc.collect()
