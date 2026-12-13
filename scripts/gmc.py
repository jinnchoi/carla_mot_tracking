# gmc.py : 카메라(내 차)가 움직여서 화면 전체가 밀리는 양을 프레임마다 구합니다 (BoT-SORT의 GMC, sparseOptFlow와 같은 방법).
#   1) 이전 프레임을 절반 크기 흑백으로 줄이고 특징점(모서리)을 찾음
#   2) 광학 흐름(Lucas-Kanade)으로 그 점들이 이번 프레임 어디로 갔는지 따라감
#   3) RANSAC으로 "회전+배율+이동" 2×3 행렬 하나를 맞춤 (움직이는 차·사람 점은 이상치로 빠짐)
# 결과는 C:/autonomous/gmc/<seq>.npy에 저장해 두고 다음부터는 다시 계산하지 않습니다.
import glob, os
import cv2
import numpy as np

from tp_paths import SEQ_ROOT, GMC_DIR   # 12단계: python v2.py tune|test 로 새 데이터
DOWNSCALE = 2


def _gray(path):
    img = cv2.imread(path)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = g.shape
    return cv2.resize(g, (w // DOWNSCALE, h // DOWNSCALE))


def compute_warps(frames):
    """frames: 이미지 경로 목록 → N×2×3 (warps[i] = i-1번째 → i번째 프레임 이동, warps[0] = 단위 행렬)"""
    eye = np.array([[1, 0, 0], [0, 1, 0]], float)
    warps = [eye.copy()]
    prev = _gray(frames[0])
    for path in frames[1:]:
        cur = _gray(path)
        A = eye.copy()
        pts = cv2.goodFeaturesToTrack(prev, maxCorners=1000, qualityLevel=0.01, minDistance=1,
                                      blockSize=3, useHarrisDetector=False, k=0.04)
        if pts is not None and len(pts) > 4:
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev, cur, pts, None)
            ok = st.reshape(-1) == 1
            p0, p1 = pts[ok], nxt[ok]
            if len(p0) > 4:
                M, _ = cv2.estimateAffinePartial2D(p0, p1, method=cv2.RANSAC)
                if M is not None:
                    A = M.astype(float)
                    A[:, 2] *= DOWNSCALE          # 절반 크기에서 구한 이동을 원래 크기로
        warps.append(A)
        prev = cur
    return np.stack(warps)


def load_warps(seq):
    path = os.path.join(GMC_DIR, f'{seq}.npy')
    if os.path.exists(path):
        return np.load(path)
    frames = sorted(glob.glob(os.path.join(SEQ_ROOT, seq, 'img', '*.jpg')))
    warps = compute_warps(frames)
    os.makedirs(GMC_DIR, exist_ok=True)
    np.save(path, warps)
    shift = np.abs(warps[:, :, 2]).mean(axis=0)
    print(f'  gmc {seq}: {len(warps)} frames, 평균 이동 x {shift[0]:.2f}px y {shift[1]:.2f}px (저장 {path})')
    return warps
