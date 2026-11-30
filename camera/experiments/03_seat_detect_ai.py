# 03_seat_detect_ai.py
# 배경 차분 + AI 사람 감지로 좌석 착석 여부 판단
#   1단계: 배경과 비교해서 좌석 박스에 "변화"가 있는지 확인 (빠름)
#   2단계: 변화가 있는 좌석만 잘라서 AI에게 "사람이야?" 물어봄 (느림)
#   -> 변화 + 사람  = USED   (빨강)
#   -> 변화 + 사람X = OBJECT (노랑: 의자 이동, 가방 등. 빈자리로 취급)
#   -> 변화 없음    = EMPTY  (초록)
import csi
import time
import ml
import gc

# ================= 설정 =================
# 좌석 영역 (x, y, 가로, 세로) - 프레임 버퍼에서 드래그한 값으로 바꿔줘
SEATS = [
    (40, 150, 70, 60),    # 좌석 1
    (125, 168, 70, 60),   # 좌석 2
    (150, 72, 55, 45),    # 좌석 3
    (218, 84, 55, 45),    # 좌석 4
]

DIFF_TH = 15      # 변화량이 이보다 크면 AI 검사 (작으면 바로 EMPTY)
PERSON_TH = 0.6   # AI 사람 점수가 이보다 크면 사람으로 판단 (0~1)
AI_PAD_UP = 0.6   # AI 검사할 때 박스를 위로 얼마나 늘릴지 (0.6 = 박스 높이의 60%)
                  # 앉은 사람의 머리/상체가 의자 박스 위로 나오니까 같이 보여주려고
HOLD_MS = 1500    # 같은 판단이 이 시간 동안 계속돼야 상태 확정
DEBUG = True      # 1초마다 좌석별 변화량 / 사람 점수 출력

EMPTY, USED, OBJECT = 0, 1, 3

GREEN = (0, 220, 0)
RED = (255, 40, 40)
YELLOW = (255, 210, 0)
GRAY = (170, 170, 170)
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
STYLE = {
    None: (GRAY, "WAIT"),
    EMPTY: (GREEN, "EMPTY"),
    USED: (RED, "USED"),
    OBJECT: (YELLOW, "OBJECT"),
}


def put_text(img, x, y, text, color):
    # OpenMV 5.x에서 draw_string 인자 형식이 바뀐 경우를 대비해 두 방식 다 시도
    try:
        img.draw_string(x, y, text, color=color)
    except TypeError:
        img.draw_string((x, y), text, color=color)


def val(x):
    # 펌웨어에 따라 통계값이 속성일 수도, 함수일 수도 있어서 둘 다 처리
    return x() if callable(x) else x


def expand_up(roi, w_img, h_img):
    # AI용 박스: 위쪽으로 늘리고 화면 밖으로 안 나가게 자르기
    x, y, w, h = roi
    extra = int(h * AI_PAD_UP)
    ny = max(0, y - extra)
    nh = min(h_img - ny, h + (y - ny))
    nw = min(w_img - x, w)
    return (x, ny, nw, nh)


# ================= AI 모델 =================
try:
    model = ml.Model("/rom/person_detect.tflite")
except Exception as e:
    print("모델을 못 불러왔어:", e)
    print("-> 펌웨어 업데이트할 때 'ROMFS 파일 시스템을 재설정합니다'를 체크해서 다시 해봐")
    raise

print(model)
labels = list(model.labels)
print("라벨:", labels)

# "person" 라벨 위치 찾기 ("no_person" 같은 건 제외)
PERSON_IDX = None
for i, name in enumerate(labels):
    n = name.lower()
    if "person" in n and "no" not in n and "not" not in n:
        PERSON_IDX = i
if PERSON_IDX is None:
    PERSON_IDX = len(labels) - 1
    print("person 라벨을 못 찾아서", labels[PERSON_IDX], "을(를) 사람으로 사용")


def person_score(img, roi):
    crop = img.copy(roi=roi)
    out = model.predict([crop])[0].flatten().tolist()
    del crop
    return out[PERSON_IDX]


# ================= 카메라 초기화 =================
cam = csi.CSI()
cam.reset()
cam.pixformat(csi.RGB565)
cam.framesize(csi.QVGA)          # 320 x 240
cam.snapshot(time=2000)

for name in ("auto_gain", "auto_whitebal", "auto_exposure"):
    try:
        getattr(cam, name)(False)
    except Exception as e:
        print(name, "고정 실패(무시해도 됨):", e)

# ================= 배경 저장 =================
print("3초 안에 모든 좌석을 비워줘. 카메라도 움직이지 마!")
cam.snapshot(time=3000)
bg = cam.snapshot().copy()
work = bg.copy()
IMG_W, IMG_H = bg.width(), bg.height()
AI_ROIS = [expand_up(r, IMG_W, IMG_H) for r in SEATS]
print("배경 저장 완료 - 감지 시작")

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

    # 1단계: 배경과의 차이
    work.replace(img)
    work.difference(bg)

    levels = []
    scores = []
    for i, roi in enumerate(SEATS):
        level = val(work.get_statistics(roi=roi).l_mean)
        levels.append(level)

        # 2단계: 변화가 있을 때만 AI 검사 (그림 그리기 전에 원본 영상으로)
        if level > DIFF_TH:
            score = person_score(img, AI_ROIS[i])
            c = USED if score > PERSON_TH else OBJECT
        else:
            score = 0.0
            c = EMPTY
        scores.append(score)

        # 같은 판단이 HOLD_MS 이상 유지돼야 상태 확정
        if c != cand[i]:
            cand[i] = c
            since[i] = now
        elif time.ticks_diff(now, since[i]) >= HOLD_MS:
            state[i] = c

    # ---- 화면에 표시 (AI 검사가 다 끝난 뒤에 그려야 박스가 AI 입력에 안 섞임) ----
    for i, roi in enumerate(SEATS):
        x, y, w, h = roi
        color, text = STYLE[state[i]]
        label = "%d %s" % (i + 1, text)
        ly = max(0, y - 12)
        img.draw_rectangle(roi, color=color, thickness=2)
        img.draw_rectangle((x, ly, len(label) * 8 + 4, 12), color=color, fill=True)
        put_text(img, x + 2, ly + 1, label, BLACK)

    used = state.count(USED)
    summary = "EMPTY %d/%d" % (n - used - state.count(None), n)
    img.draw_rectangle((0, 0, len(summary) * 8 + 6, 14), color=BLACK, fill=True)
    put_text(img, 3, 2, summary, WHITE)

    # 나중에 아두이노/서버로 보낼 값 (0=빈자리, 1=사용중, 2=판단불가)
    # OBJECT(의자 이동, 짐)는 빈자리(0)로 보냄
    result = [2 if s is None else (1 if s == USED else 0) for s in state]

    if DEBUG and time.ticks_diff(now, last_print) >= 1000:
        last_print = now
        print("변화량:", [int(v) for v in levels],
              "사람점수:", ["%.2f" % s for s in scores],
              "결과:", result, "fps: %.1f" % clock.fps())

    gc.collect()
