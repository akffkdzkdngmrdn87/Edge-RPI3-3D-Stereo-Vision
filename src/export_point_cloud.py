"""스테레오 영상에서 3D 점군을 계산하여 .ply 파일로 저장하는 프로그램입니다.

사용 예)
  카메라 촬영 : python3 export_point_cloud.py --output result.ply
  저장된 영상 : python3 export_point_cloud.py --left left.jpg --right right.jpg --output result.ply

좌표계(단위: cm): X = 오른쪽, Y = 아래쪽, Z = 카메라 전방
"""
import argparse      # 명령행 인자를 처리하기 위한 표준 라이브러리입니다.
import os            # 파일 경로 처리를 위한 표준 라이브러리입니다.
import sys           # 오류 발생 시 프로그램을 종료하기 위한 표준 라이브러리입니다.

import cv2           # 영상 처리 및 스테레오 매칭을 위한 OpenCV입니다.
import numpy as np   # 행렬 연산을 위한 Numpy입니다.

WIDTH, HEIGHT = 320, 240   # 다른 프로그램과 동일한 연산 해상도입니다.
MAGIC_FACTOR = 1800.0      # 거리 환산 상수(f * B, 단위: px*cm)로, live_distance_radar.py 와 같은 값입니다.
FOCAL_PIXELS = 277.0       # 320x240 해상도 기준 초점거리(px)로, live_distance_radar.py 와 같은 값입니다.
WARMUP_FRAMES = 10         # 카메라 노출이 안정될 때까지 버리는 프레임 수입니다.


def load_maps(path):
    # compute_calib.py 가 생성한 왜곡 보정 및 수평 정렬용 매핑 데이터를 불러옵니다.
    try:
        data = np.load(path)
        return [data[name] for name in ('map1_l', 'map2_l', 'map1_r', 'map2_r')]
    except (OSError, KeyError, ValueError):
        sys.exit(f"오류: 캘리브레이션 파일을 읽을 수 없습니다: {path}")


def create_matcher():
    # 거리 측정 프로그램과 동일한 파라미터로 SGBM 인스턴스를 생성합니다.
    return cv2.StereoSGBM_create(
        minDisparity=0, numDisparities=64, blockSize=11,
        P1=8 * 1 * 11 ** 2, P2=32 * 1 * 11 ** 2,
        disp12MaxDiff=10, uniquenessRatio=5,
        speckleWindowSize=100, speckleRange=32,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
    )


def read_image_pair(left_path, right_path):
    # 저장된 좌/우 영상 1쌍을 읽고 해상도를 확인합니다.
    pair = []
    for path in (left_path, right_path):
        image = cv2.imread(path)
        if image is None:
            sys.exit(f"오류: 영상을 읽을 수 없습니다: {path}")
        if image.shape[:2] != (HEIGHT, WIDTH):
            sys.exit(f"오류: 영상 해상도는 {WIDTH}x{HEIGHT} 이어야 합니다: {path}")
        pair.append(image)
    return [tuple(pair)]


def capture_pairs(count):
    # 사용 가능한 카메라 장치 번호를 탐색합니다.
    slots = []
    for i in range(10):
        cam = cv2.VideoCapture(i, cv2.CAP_V4L2)
        if cam.isOpened() and cam.read()[0]:
            slots.append(i)
        cam.release()
    if len(slots) < 2:
        sys.exit("오류: 2대의 카메라를 인식할 수 없습니다. 연결 상태를 확인하십시오.")

    # 다른 프로그램과 동일하게 두 번째 장치를 좌측, 첫 번째 장치를 우측으로 할당합니다.
    cams = [cv2.VideoCapture(slots[1], cv2.CAP_V4L2), cv2.VideoCapture(slots[0], cv2.CAP_V4L2)]
    pairs = []
    try:
        for cam in cams:
            cam.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
            cam.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
            cam.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        for i in range(WARMUP_FRAMES + count):
            ok_l, left = cams[0].read()
            ok_r, right = cams[1].read()
            # 초기 프레임과 읽기에 실패한 프레임은 사용하지 않습니다.
            if i >= WARMUP_FRAMES and ok_l and ok_r:
                pairs.append((left, right))
    finally:
        for cam in cams:
            cam.release()
    if not pairs:
        sys.exit("오류: 카메라에서 영상을 읽지 못했습니다.")
    return pairs


def compute_disparity(pairs, maps):
    # 각 영상 쌍의 시차를 계산하고, 픽셀별 중앙값으로 프레임 간 변동을 줄입니다.
    matcher = create_matcher()
    results, color = [], None
    for left, right in pairs:
        rect_l = cv2.remap(left, maps[0], maps[1], cv2.INTER_LINEAR)
        rect_r = cv2.remap(right, maps[2], maps[3], cv2.INTER_LINEAR)
        raw = matcher.compute(cv2.cvtColor(rect_l, cv2.COLOR_BGR2GRAY),
                              cv2.cvtColor(rect_r, cv2.COLOR_BGR2GRAY))
        # SGBM 출력은 실제 시차의 16배인 정수이므로 16으로 나눕니다.
        results.append(raw.astype(np.float32) / 16.0)
        color = rect_l   # 점의 색상은 마지막 좌측 보정 영상에서 가져옵니다.

    stack = np.stack(results)
    valid = stack > 0   # 0 이하의 값은 매칭에 실패한 픽셀입니다.
    # 절반을 초과하는 프레임에서 유효한 픽셀만 사용합니다.
    reliable = valid.sum(axis=0) * 2 > len(results)
    disparity = np.zeros((HEIGHT, WIDTH), np.float32)
    masked = np.where(valid, stack, np.nan)[:, reliable]
    if masked.size:
        disparity[reliable] = np.nanmedian(masked, axis=0)
    return disparity, color


def disparity_to_points(disparity, color, max_distance):
    # 핀홀 카메라 모델로 각 픽셀 (u, v)를 3D 좌표로 변환합니다.
    #   Z = f * B / d,  X = (u - cx) * Z / f,  Y = (v - cy) * Z / f
    v, u = np.nonzero(disparity > 0)
    z = MAGIC_FACTOR / disparity[v, u]
    near = z <= max_distance   # 설정 거리보다 먼 점은 제외합니다.
    u, v, z = u[near], v[near], z[near]
    x = (u - WIDTH / 2.0) * z / FOCAL_PIXELS
    y = (v - HEIGHT / 2.0) * z / FOCAL_PIXELS
    # OpenCV의 색상 순서(BGR)를 PLY의 순서(RGB)로 바꿉니다.
    return np.column_stack((x, y, z)), color[v, u][:, ::-1]


def write_ply(path, points, colors):
    # MeshLab 등에서 열 수 있는 ASCII PLY 형식으로 저장합니다.
    header = "\n".join([
        "ply", "format ascii 1.0", "comment unit: cm",
        f"element vertex {len(points)}",
        "property float x", "property float y", "property float z",
        "property uchar red", "property uchar green", "property uchar blue",
        "end_header"
    ])
    np.savetxt(path, np.hstack((points, colors)), fmt="%.3f %.3f %.3f %d %d %d",
               header=header, comments="")


def main():
    default_calib = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stereo_calib.npz")
    parser = argparse.ArgumentParser(description="스테레오 영상에서 3D 점군(.ply)을 추출합니다.")
    parser.add_argument("--left", help="좌측 영상 파일 (생략 시 카메라 촬영)")
    parser.add_argument("--right", help="우측 영상 파일 (생략 시 카메라 촬영)")
    parser.add_argument("--calib", default=default_calib, help="캘리브레이션 파일 경로")
    parser.add_argument("--output", default="point_cloud.ply", help="저장할 .ply 파일 경로")
    parser.add_argument("--frames", type=int, default=10, help="카메라 촬영 시 사용할 프레임 수")
    parser.add_argument("--max-distance", type=float, default=500.0, help="저장할 최대 거리(cm)")
    args = parser.parse_args()

    if bool(args.left) != bool(args.right):
        parser.error("--left 와 --right 는 함께 지정해야 합니다.")
    if args.frames < 1:
        parser.error("--frames 는 1 이상이어야 합니다.")

    maps = load_maps(args.calib)
    pairs = read_image_pair(args.left, args.right) if args.left else capture_pairs(args.frames)
    disparity, color = compute_disparity(pairs, maps)
    points, colors = disparity_to_points(disparity, color, args.max_distance)
    if len(points) == 0:
        sys.exit("오류: 유효한 시차가 없어 점군을 생성할 수 없습니다.")
    write_ply(args.output, points, colors)
    print(f"저장 완료: {args.output} (점 {len(points)}개, "
          f"거리 중앙값 {np.median(points[:, 2]):.1f} cm)")


if __name__ == '__main__':
    main()
