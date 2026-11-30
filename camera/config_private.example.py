# config_private.example.py
# 이 파일을 복사해서 config_private.py로 이름을 바꾸고 값을 채운 뒤,
# main.py와 같이 OpenMV 카메라 드라이브에 넣어줘.
# config_private.py는 .gitignore에 있어서 깃허브에 올라가지 않음.

WIFI_SSID = "YOUR_WIFI_SSID"          # 핫스팟 이름
WIFI_PASSWORD = "YOUR_WIFI_PASSWORD"  # 핫스팟 비밀번호
UNOQ_IP = "172.20.10.5"               # UNO Q IP (UNO Q 터미널: ip -4 addr show wlan0)
API_BASE = "https://YOUR_SERVER/api/v1"   # 웹 서버 주소 (끝에 /api/v1 포함)
PAIRING_CODE = "YOUR_PAIRING_CODE"    # 관리자 페이지에서 발급 (등록 끝나면 비워도 됨)
