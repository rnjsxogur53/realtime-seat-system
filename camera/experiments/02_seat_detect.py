# 02_seat_detect.py
# 대각선 카메라로 좌석 4개의 착석 여부를 표시 (배경 차분 방식)
#   - 시작할 때 "빈 좌석" 배경을 한 장 저장
#   - 매 프레임 배경과의 차이를 좌석 영역별로 계산
#   - 차이가 크면 USED(빨강), 작으면 EMPTY(초록)
import csi
import time

# ================= 설정 =================
# 좌석 영역 (x, y, 가로, 세로)
# 프레임 버퍼에서 의자(앉는 면 + 등받이)를 드래그해서 나온 값으로 바꿔줘
SEATS = [
    (50, 150, 50, 50),    # 좌석 1 (앞쪽 왼쪽)
    (200, 150, 50, 50),   # 좌석 2 (앞쪽 오른쪽)
    (50, 60, 50, 50),    # 좌석 3 (뒤쪽 왼쪽)
    (200, 60, 50, 50),    # 좌석 4 (뒤쪽 오른쪽)
]

ON_TH = 25       # 변화량이 이보다 크면 "앉음" 후보
OFF_TH = 15      # 변화량이 이보다 작으면 "빈자리" 후보 (사이 값이면 현재 상태 유지)
HOLD_MS = 1500   # 후보 상태가 이 시간 동안 계속돼야 확정 (지나가는 사람 무시용)
DEBUG = True     # True면 1초마다 좌석별 변화량 출력 -> 임계값 정할 때 사용

GREEN = (0, 220, 0)
RED = (255, 40, 40)
GRAY = (170, 170, 170)
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)


def put_text(img, x, y, text, color):
    # OpenMV 5.x에서 draw_string 인자 형식이 바뀐 경우를 대비해 두 방식 다 시도
    try:
        img.draw_string(x, y, text, color=color)
    except TypeError:
        img.draw_string((x, y), text, color=color)


def val(x):
    # 펌웨어에 따라 통계값이 속성일 수도, 함수일 수도 있어서 둘 다 처리
    return x() if callable(x) else x


# ================= 카메라 초기화 =================
cam = csi.CSI()
cam.reset()
cam.pixformat(csi.RGB565)
cam.framesize(csi.QVGA)          # 320 x 240
cam.snapshot(time=2000)          # 자동 노출 안정화

# 밝기가 저절로 바뀌면 배경 차이가 생겨서 오인식 -> 자동 조절 끄기 시도
for name in ("auto_gain", "auto_whitebal", "auto_exposure"):
    try:
        getattr(cam, name)(False)
    except Exception as e:
        print(name, "고정 실패(무시해도 됨):", e)

# ================= 배경 저장 =================
print("3초 안에 모든 좌석을 비워줘. 카메라도 움직이지 마!")
cam.snapshot(time=3000)
bg = cam.snapshot().copy()       # 빈 좌석 배경
work = bg.copy()                 # 계산용 작업 버퍼 (한 번만 만들어서 재사용)
print("배경 저장 완료 - 감지 시작")

# None = 판단 중, 0 = 빈자리, 1 = 사용 중
state = [None] * len(SEATS)
cand = [None] * len(SEATS)
since = [time.ticks_ms()] * len(SEATS)
last_print = time.ticks_ms()

# ================= 메인 루프 =================
while True:
    img = cam.snapshot()
    now = time.ticks_ms()

    # 현재 화면과 배경의 차이 이미지 만들기 (화면에 보이는 img는 그대로 둠)
    work.replace(img)
    work.difference(bg)

    levels = []
    for i, roi in enumerate(SEATS):
        level = val(work.get_statistics(roi=roi).l_mean)
        levels.append(level)

        # 히스테리시스: 두 임계값 사이면 현재 상태 유지
        if level > ON_TH:
            c = 1
        elif level < OFF_TH:
            c = 0
        else:
            c = state[i] if state[i] is not None else cand[i]

        # 같은 후보가 HOLD_MS 이상 유지돼야 상태 확정
        if c is not None:
            if c != cand[i]:
                cand[i] = c
                since[i] = now
            elif time.ticks_diff(now, since[i]) >= HOLD_MS:
                state[i] = c

        # ---- 화면에 표시 ----
        x, y, w, h = roi
        if state[i] is None:
            color, text = GRAY, "WAIT"
        elif state[i] == 1:
            color, text = RED, "USED"
        else:
            color, text = GREEN, "EMPTY"

        label = "%d %s" % (i + 1, text)
        ly = max(0, y - 12)
        img.draw_rectangle(roi, color=color, thickness=2)
        img.draw_rectangle((x, ly, len(label) * 8 + 4, 12), color=color, fill=True)
        put_text(img, x + 2, ly + 1, label, BLACK)

    # 왼쪽 위 요약
    empty = state.count(0)
    summary = "EMPTY %d/%d" % (empty, len(SEATS))
    img.draw_rectangle((0, 0, len(summary) * 8 + 6, 14), color=BLACK, fill=True)
    put_text(img, 3, 2, summary, WHITE)

    # 나중에 아두이노/서버로 보낼 값 (0=빈자리, 1=사용중, 2=판단불가)
    result = [s if s is not None else 2 for s in state]

    if DEBUG and time.ticks_diff(now, last_print) >= 1000:
        last_print = now
        print("변화량:", [int(v) for v in levels], "상태:", result)
