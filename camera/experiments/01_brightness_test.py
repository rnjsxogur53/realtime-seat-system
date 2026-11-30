import csi
import time

cam = csi.CSI()
cam.reset()
cam.pixformat(csi.GRAYSCALE)
cam.framesize(csi.QVGA)       # 320 x 240
cam.snapshot(time=2000)       # 노출 안정화 2초

while True:
    img = cam.snapshot()
    stats = img.get_statistics(roi=(50, 50, 100, 80))
    img.draw_rectangle((50, 50, 100, 80), color=255)
    print("평균 밝기:", stats.mean)
    time.sleep_ms(500)
