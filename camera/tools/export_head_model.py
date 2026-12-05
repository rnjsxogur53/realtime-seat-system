# export_head_model.py  (PC에서 실행, 카메라 아님)
# YOLOv8n 머리 감지 모델(.pt) -> OpenMV용 int8 TFLite 변환
#
# 사용법:
#   python export_head_model.py 모델.pt            # 160, 128, 192 세 크기 전부
#   python export_head_model.py 모델.pt 160        # 한 크기만
#
# 결과: 이 스크립트 옆 out/ 폴더에 head_v8n_<크기>.tflite
#       -> 카메라 드라이브 루트에 복사하고 09_head_detect_v8n.py의 MODEL_PATH 맞추기
#
# 필요: Python 3.11 (3.13+는 tensorflow가 안 깔림)
#   Windows에서 실제로 돌아간 버전 조합 (최신 ultralytics 8.4는 Windows에서 tflite 변환을 막아둠):
#     pip install --extra-index-url https://download.pytorch.org/whl/cpu ^
#         "ultralytics==8.3.200" "torch==2.8.0" "torchvision==0.23.0" "tensorflow-cpu==2.19.*" ^
#         "tf_keras==2.19.*" "onnx2tf==1.26.3" "onnx<1.19" onnxslim onnxruntime sng4onnx ^
#         onnx_graphsurgeon "numpy<2.1"
#   (onnx2tf 1.27+는 Windows용이 없는 ai_edge_litert를 요구해서 1.26.3 고정)
#   Linux/Colab이면 pip install ultralytics 만으로 됨
import shutil
import sys
from pathlib import Path

from ultralytics import YOLO


def export(pt, size, out_dir):
    model = YOLO(pt)
    print("클래스:", model.names)
    # int8=True: 정수 양자화 (보드에서 int8이어야 빠르고 OpenMV 후처리와 맞음)
    # nms=False: NMS는 카메라(YoloV8 후처리)에서 함
    # data: int8 보정용 샘플 이미지 (기본 coco8 - 사람 사진이 있어서 머리 모델에도 무난)
    saved = model.export(format="tflite", int8=True, imgsz=size, nms=False, data="coco8.yaml")
    saved_dir = Path(saved).parent
    # 입력/출력까지 int8인 파일을 써야 함 (OpenMV YoloV8 후처리가 int8 출력을 가정)
    cands = sorted(saved_dir.glob("*full_integer_quant.tflite"))
    if not cands:
        raise SystemExit("full_integer_quant.tflite를 못 찾음: %s" % saved_dir)
    dst = out_dir / ("head_v8n_%d.tflite" % size)
    shutil.copy(cands[0], dst)
    print("완료:", dst, "%.1f KB" % (dst.stat().st_size / 1024))
    return dst


def main():
    if len(sys.argv) < 2:
        print(__doc__ if __doc__ else "python export_head_model.py 모델.pt [크기]")
        raise SystemExit(1)
    pt = sys.argv[1]
    sizes = [int(s) for s in sys.argv[2:]] or [160, 128, 192]
    for s in sizes:
        if s % 32:
            raise SystemExit("크기는 32의 배수여야 함: %d" % s)
    out_dir = Path(__file__).resolve().parent / "out"
    out_dir.mkdir(exist_ok=True)
    for s in sizes:
        export(pt, s, out_dir)


if __name__ == "__main__":
    main()
