# 09_head_detect_v8n.py
# 실험: YOLO LC(사람 전체) 대신 YOLOv8n 머리 감지 모델로 좌석 판단
#   - 위에서 내려다보는 구도에서 "머리"만 찾으니, 겹친 사람이 한 박스로 합쳐지거나
#     박스가 의자까지 길게 늘어나는 문제를 줄이는 게 목적
#   - 머리 박스 중심 -> 가장 가까운 좌석 중심 (SEAT_DIST_TH 이내일 때만)
#   - 네트워크 전송 없음. 속도(fps)와 정확도만 보는 실험용 코드
#
# 준비: PC에서 tools/export_head_model.py로 만든 .tflite를 카메라 드라이브 루트에 복사
#       (파일 이름이 다르면 MODEL_PATH만 바꾸면 됨)
#
# 판단 기준 (터미널의 "추론 ms" / fps):
#   fps 0.5 이상       -> 사용 가능. HOLD_MS ~3000으로
#   fps 0.2 ~ 0.5      -> 동작은 하지만 반응 느림 (정확도-속도 트레이드오프로 설명)
#   fps 0.2 미만       -> 시연엔 무리. YOLO LC 유지
import csi
import time
import ml
import gc
from ml.postprocessing.ultralytics import YoloV8

# ================= 설정 =================
MODEL_PATH = "head_v8n_160.tflite"   # 카메라 드라이브에 복사한 모델 파일
LOAD_TO_FB = False                   # 메모리 부족(MemoryError) 나면 True로

# 주의: 머리 방식에서는 좌석 박스를 "의자"가 아니라 "앉은 사람 머리가 화면에 보이는 곳"에 둬야 함
#       사선 시점이라 머리는 의자보다 화면 위쪽(뒤쪽)에 찍힘. PC 테스트에서도 2번 자리에 앉은 사람
#       머리가 4번 박스 근처에 잡혔음 -> 각 자리에 실제로 앉아 보고 노란 십자(머리 중심) 위치로 다시 맞추기
SEATS = [
    (30, 150, 60, 60),    # 좌석 1
    (220, 150, 60, 60),   # 좌석 2
    (50, 50, 60, 60),     # 좌석 3
    (200, 50, 60, 60),    # 좌석 4
]

DETECT_TH = 0.3        # 머리라고 볼 최소 점수
NMS_TH = 0.4           # 겹친 박스 정리 기준 (머리끼리는 잘 안 겹쳐서 YOLO LC보다 느슨하게)
NMS_SIGMA = 0.5
SEAT_DIST_TH = 60      # 머리 중심과 좌석 중심 사이 최대 거리(픽셀)
HOLD_MS = 3000         # 빈자리 -> 착석 (모델이 느려서 1500보다 길게)
LEAVE_HOLD_MS = 20000  # 착석 -> 빈자리

SHOW_HEAD = True
DEBUG = True

GREEN = (0, 220, 0)
RED = (255, 40, 40)
GRAY = (170, 170, 170)
BLUE = (40, 120, 255)
YELLOW = (255, 220, 0)
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)


def put_text(img, x, y, text, color):
    try:
        img.draw_string(x, y, text, color=color)
    except TypeError:
        img.draw_string((x, y), text, color=color)


def put_cross(img, x, y, color):
    try:
        img.draw_cross((x, y), color=color, size=4)
    except TypeError:
        img.draw_cross(x, y, color=color, size=4)


def put_circle(img, x, y, r, color):
    try:
        img.draw_circle((x, y, r), color=color)
    except TypeError:
        img.draw_circle(x, y, r, color=color)


SEAT_CENTERS = [(x + w // 2, y + h // 2) for (x, y, w, h) in SEATS]

# ================= AI 모델 =================
print("모델 로드:", MODEL_PATH)
model = ml.Model(MODEL_PATH, load_to_fb=LOAD_TO_FB,
                 postprocess=YoloV8(threshold=DETECT_TH,
                                    nms_threshold=NMS_TH, nms_sigma=NMS_SIGMA))
print(model)
# 머리 1종류만 있는 모델이라 0번 = 머리 (라벨 정보가 없을 수도 있어서 고정)
HEAD_IDS = [0]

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
infer_total = 0
infer_count = 0
infer_min = None
infer_max = 0
clock = time.clock()

# ================= 메인 루프 =================
while True:
    clock.tick()
    img = cam.snapshot()

    # 1) 머리 찾기 (추론 시간 따로 측정)
    t0 = time.ticks_ms()
    outputs = model.predict([img])
    dt = time.ticks_diff(time.ticks_ms(), t0)
    infer_total += dt
    infer_count += 1
    infer_max = max(infer_max, dt)
    infer_min = dt if infer_min is None else min(infer_min, dt)
    now = time.ticks_ms()

    heads = []
    for cls, dets in enumerate(outputs):
        if cls not in HEAD_IDS:
            continue
        for rect, score in dets:
            heads.append((tuple(int(v) for v in rect), score))

    # 2) 머리 중심 -> 가장 가까운 좌석 (거리 SEAT_DIST_TH 이내만)
    seen = [0] * n
    for rect, score in heads:
        cx = rect[0] + rect[2] // 2
        cy = rect[1] + rect[3] // 2
        best_k = -1
        best_d = SEAT_DIST_TH * SEAT_DIST_TH
        for k, (sx, sy) in enumerate(SEAT_CENTERS):
            d = (cx - sx) * (cx - sx) + (cy - sy) * (cy - sy)
            if d <= best_d:
                best_d = d
                best_k = k
        if best_k >= 0:
            seen[best_k] = 1

    # 3) 상태 확정 (cand/since 방식)
    for i in range(n):
        c = seen[i]
        if c != cand[i]:
            cand[i] = c
            since[i] = now
        else:
            hold = LEAVE_HOLD_MS if (state[i] == 1 and c == 0) else HOLD_MS
            if time.ticks_diff(now, since[i]) >= hold:
                state[i] = c

    values = [2 if s is None else s for s in state]

    # ---- 화면 표시 ----
    if SHOW_HEAD:
        for rect, score in heads:
            img.draw_rectangle(rect, color=BLUE, thickness=1)
            cx = rect[0] + rect[2] // 2
            cy = rect[1] + rect[3] // 2
            put_cross(img, cx, cy, YELLOW)
            put_text(img, rect[0] + 2, rect[1] + 2, "%.2f" % score, BLUE)

    for i, roi in enumerate(SEATS):
        x, y, w, h = roi
        color = GRAY if state[i] is None else (RED if state[i] == 1 else GREEN)
        img.draw_rectangle(roi, color=color, thickness=2)
        put_circle(img, SEAT_CENTERS[i][0], SEAT_CENTERS[i][1], SEAT_DIST_TH, color)
        put_text(img, x + 3, y + 3, str(i + 1), color)

    summary = "%d/%d %dms" % (state.count(0), n, dt)
    img.draw_rectangle((0, 0, len(summary) * 8 + 6, 14), color=BLACK, fill=True)
    put_text(img, 3, 2, summary, WHITE)

    if DEBUG and time.ticks_diff(now, last_print) >= 1000:
        last_print = now
        avg = infer_total // infer_count
        print("머리 %d명" % len(heads), "결과:", values,
              "추론 %dms (평균 %d, 최소 %d, 최대 %d)" % (dt, avg, infer_min, infer_max),
              "fps: %.2f" % clock.fps())

    gc.collect()
