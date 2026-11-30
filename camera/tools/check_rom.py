import os
try:
    print(os.listdir("/rom"))
except Exception as e:
    print("ROM 없음:", e)
