# 04_seat_detect_yolo.py
# YOLO LC로 화면 전체에서 사람을 찾고, 사람 박스가 어느 좌석과 겹치는지로 착석 판단
#   - 배경 저장 필요 없음 (의자가 움직여도, 시작할 때 사람이 있어도 OK)
#   - 사람 한 명은 가장 많이 겹치는 좌석 "하나"에만 배정 (앞사람이 뒷좌석까지 USED로 만드는 것 방지)
import csi
import time
import ml
import gc
from ml.postprocessing.darknet import YoloLC

# ================= 설정 =================
# 좌석 영역 (x, y, 가로, 세로) - 02/03에서 맞춘 값 그대로 복사해와
SEATS = [
    (50, 150, 50, 50),    # 좌석 1 (앞쪽 왼쪽)
    (200, 150, 50, 50),   # 좌석 2 (앞쪽 오른쪽)
    (50, 60, 50, 50),    # 좌석 3 (뒤쪽 왼쪽)
    (200, 60, 50, 50),    # 좌석 4 (뒤쪽 오른쪽)
]

DETECT_TH = 0.4    # YOLO가 사람이라고 판단하는 최소 점수 (낮추면 더 많이 잡지만 오인식 증가)
OVERLAP_TH = 0.3   # 좌석 박스의 몇 %가 사람 박스와 겹쳐야 그 좌석에 앉았다고 볼지
HOLD_MS = 1500     # 같은 판단이 이 시간 동안 계속돼야 상태 확정
SHOW_PERSON = True # 찾은 사람 박스를 파란색으로 표시
DEBUG = True       # 1초마다 좌석별 겹침 비율 출력
SHOW_SUMMARY = True  # 왼쪽 위 빈자리 개수(예: 4/6) 표시

GREEN = (0, 220, 0)
RED = (255, 40, 40)
GRAY = (170, 170, 170)
BLUE = (40, 120, 255)
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)


def put_text(img, x, y, text, color):
    # OpenMV 5.x에서 draw_string 인자 형식이 바뀐 경우를 대비해 두 방식 다 시도
    try:
        img.draw_string(x, y, text, color=color)
    except TypeError:
        img.draw_string((x, y), text, color=color)


def overlap_ratio(seat, box):
    # 좌석 박스 넓이 중 사람 박스와 겹치는 비율 (0~1)
    sx, sy, sw, sh = seat
    bx, by, bw, bh = box
    ix = max(0, min(sx + sw, bx + bw) - max(sx, bx))
    iy = max(0, min(sy + sh, by + bh) - max(sy, by))
    return (ix * iy) / (sw * sh)


# ================= AI 모델 =================
model = ml.Model("/rom/yolo_lc_192.tflite", postprocess=YoloLC(threshold=DETECT_TH))
print(model)
labels = list(model.labels)
print("라벨:", labels)

# 사람 클래스 번호 찾기 (클래스가 하나뿐이면 그게 사람)
PERSON_IDS = [i for i, n in enumerate(labels) if "person" in n.lower()]
if not PERSON_IDS:
    PERSON_IDS = list(range(len(labels)))
    print("person 라벨을 못 찾아서 모든 클래스를 사람으로 취급")

# ================= 카메라 초기화 =================
cam = csi.CSI()
cam.reset()
cam.pixformat(csi.RGB565)
cam.framesize(csi.QVGA)          # 320 x 240
cam.snapshot(time=2000)
print("감지 시작")

n = len(SEATS)
state = [None] * n
cand = [None] * n
since = [time.ticks_ms()] * n
last_print = time.ticks_ms()
clock = time.clock()

# ================= 메인 루프 =================
while True:
    clock.tick()
    img = cam.snapshot()
    now = time.ticks_ms()

    # 1) 사람 찾기
    people = []
    result = model.predict([img])
    for cls, dets in enumerate(result):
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

    # 3) 좌석 상태 결정 (HOLD_MS 동안 같은 판단이면 확정)
    for i in range(n):
        c = 1 if best[i] >= OVERLAP_TH else 0
        if c != cand[i]:
            cand[i] = c
            since[i] = now
        elif time.ticks_diff(now, since[i]) >= HOLD_MS:
            state[i] = c

    # ---- 화면에 표시 ----
    if SHOW_PERSON:
        for rect, score in people:
            img.draw_rectangle(rect, color=BLUE, thickness=1)
            put_text(img, rect[0] + 2, rect[1] + 2, "%.2f" % score, BLUE)

    # 좌석 박스: 색으로만 상태 표시 + 왼쪽 위에 작은 좌석 번호
    for i, roi in enumerate(SEATS):
        x, y, w, h = roi
        if state[i] is None:
            color = GRAY
        elif state[i] == 1:
            color = RED
        else:
            color = GREEN
        img.draw_rectangle(roi, color=color, thickness=2)
        put_text(img, x + 3, y + 3, str(i + 1), color)

    if SHOW_SUMMARY:
        summary = "%d/%d" % (state.count(0), n)
        img.draw_rectangle((0, 0, len(summary) * 8 + 6, 14), color=BLACK, fill=True)
        put_text(img, 3, 2, summary, WHITE)

    # 나중에 아두이노/서버로 보낼 값 (0=빈자리, 1=사용중, 2=판단불가)
    send = [2 if s is None else s for s in state]

    if DEBUG and time.ticks_diff(now, last_print) >= 1000:
        last_print = now
        print("사람 %d명" % len(people),
              "겹침:", ["%.2f" % b for b in best],
              "결과:", send, "fps: %.1f" % clock.fps())

    gc.collect()
