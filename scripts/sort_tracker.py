# sort_tracker.py : 칼만 필터 + 헝가리안 매칭으로 만든 SORT 방식 다중 객체 추적기 (13-1·13-2 이론 구현)
# use_kalman=False로 만들면 움직임 예측 없이 "지난 프레임 상자와 겹치는 것"만 잇는 IoU 추적기가 됩니다.
# 10-7에서 넣은 선택 기능 (기본값은 모두 꺼짐 → 기존 결과와 똑같음):
#   noise='scaled' : 칼만 잡음을 상자 크기에 비례하게 (DeepSORT·BoT-SORT 방식, 위치 1/20, 속도 1/160)
#   warp           : update(dets, warp)에 2×3 화면 이동 행렬을 주면 예측 상자를 같이 옮김 (BoT-SORT의 카메라 움직임 보정)
#   oru=True       : 놓쳤다 다시 찾으면, 마지막 관측과 지금 관측 사이를 직선으로 이은 가상 관측으로 칼만을 다시 갱신 (OC-SORT ORU)
#   ocr=True       : 첫 매칭에서 짝 못 찾은 트랙을 "예측 상자" 대신 "마지막으로 본 상자"로 한 번 더 매칭 (OC-SORT OCR)
# 16단계 선택 기능 (기본값 꺼짐):
#   low_thr=0.1    : 짝 없는 확정 트랙을 확신도 0.1~det_thr 탐지와 한 번 더 매칭 (ByteTrack의 두 번째 매칭과 같은 생각, 새 트랙은 안 만듦)
#   margin=0.1     : 저신뢰도 매칭에서 1등·2등 IoU 차이가 0.1보다 작으면 건너뜀 (모호성 차단)
#   low_classes={0}: 저신뢰도 복구를 이 클래스(0 = 보행자)에만 적용 (None = 모든 클래스)
import numpy as np
from scipy.optimize import linear_sum_assignment

STD_POS, STD_VEL = 1 / 20, 1 / 160     # noise='scaled'일 때 상자 크기 대비 잡음 비율 (BoT-SORT KalmanFilterXYWH와 같은 값)


def iou_matrix(a, b):
    """a: N×4, b: M×4 (x1,y1,x2,y2) → N×M IoU"""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    a, b = np.asarray(a, float)[:, None, :], np.asarray(b, float)[None, :, :]
    iw = np.clip(np.minimum(a[..., 2], b[..., 2]) - np.maximum(a[..., 0], b[..., 0]), 0, None)
    ih = np.clip(np.minimum(a[..., 3], b[..., 3]) - np.maximum(a[..., 1], b[..., 1]), 0, None)
    inter = iw * ih
    area_a = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1])
    area_b = (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    return inter / (area_a + area_b - inter + 1e-9)


def to_z(box):
    x1, y1, x2, y2 = box
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], float)


def warp_z(z, A):
    """상자 [cx, cy, w, h]에 2×3 화면 이동 A를 적용 (상태에 쓰는 _warp와 같은 방식)"""
    out = np.empty(4)
    out[:2] = A[:, :2] @ z[:2] + A[:, 2]
    out[2:] = A[:, :2] @ z[2:]
    return out


class Track:
    """물체 하나의 기록. 상태 = [중심x, 중심y, 너비, 높이, 각각의 속도 4개] (등속 모델)"""
    next_id = 1

    def __init__(self, box, cls, use_kalman, noise='fixed'):
        z = to_z(box)
        self.noise = noise
        self.x = np.concatenate([z, np.zeros(4)])
        if noise == 'scaled':
            w, h = z[2], z[3]
            std = [2 * STD_POS * w, 2 * STD_POS * h, 2 * STD_POS * w, 2 * STD_POS * h,
                   10 * STD_VEL * w, 10 * STD_VEL * h, 10 * STD_VEL * w, 10 * STD_VEL * h]
            self.P = np.diag(np.square(std))
        else:
            self.P = np.diag([10, 10, 10, 10, 1000, 1000, 1000, 1000]).astype(float)  # 처음엔 속도를 모름
        self.F = np.eye(8)
        self.F[:4, 4:] = np.eye(4)                       # 다음 위치 = 지금 위치 + 속도
        self.Hm = np.eye(4, 8)                           # 우리가 보는 것은 위치·크기 4개뿐
        self.Q = np.diag([1, 1, 1, 1, 0.01, 0.01, 0.01, 0.01])  # 움직임의 불확실성 (fixed일 때)
        self.R = np.diag([1, 1, 10, 10])                 # 탐지 상자의 흔들림 (fixed일 때)
        self.cls = cls
        self.use_kalman = use_kalman
        self.id = Track.next_id
        Track.next_id += 1
        self.hits = 1                 # 지금까지 매칭된 횟수
        self.time_since_update = 0    # 마지막 매칭 뒤 지난 프레임 수
        self.last_z = z.copy()        # 마지막으로 본 상자 (OCR·ORU용)
        self.saved = (self.x.copy(), self.P.copy())   # 마지막 갱신 직후 상태 (ORU용)
        self.warps = []               # 마지막 갱신 뒤 적용한 화면 이동 (ORU 재생용)

    def _q(self):
        if self.noise != 'scaled':
            return self.Q
        w, h = max(self.x[2], 1), max(self.x[3], 1)
        return np.diag(np.square([STD_POS * w, STD_POS * h, STD_POS * w, STD_POS * h,
                                  STD_VEL * w, STD_VEL * h, STD_VEL * w, STD_VEL * h]))

    def _r(self):
        if self.noise != 'scaled':
            return self.R
        w, h = max(self.x[2], 1), max(self.x[3], 1)
        return np.diag(np.square([STD_POS * w, STD_POS * h, STD_POS * w, STD_POS * h]))

    def _kf_predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self._q()
        self.x[2:4] = np.maximum(self.x[2:4], 1)

    def _kf_update(self, z):
        y = z - self.Hm @ self.x
        S = self.Hm @ self.P @ self.Hm.T + self._r()
        K = self.P @ self.Hm.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(8) - K @ self.Hm) @ self.P

    def _warp(self, A):
        """2×3 화면 이동 A를 상태에 적용 (BoT-SORT multi_gmc와 같은 방식: (x,y)·(w,h)·속도 쌍마다 회전·배율, 위치에 이동)"""
        R8 = np.kron(np.eye(4), A[:, :2])
        self.x = R8 @ self.x
        self.x[:2] += A[:, 2]
        self.P = R8 @ self.P @ R8.T

    def predict(self, warp=None):
        if self.use_kalman:
            self._kf_predict()
            if warp is not None:
                self._warp(warp)
                self.warps.append(warp)
        self.time_since_update += 1
        return self.box()

    def update(self, box, oru=False):
        z = to_z(box)
        if self.use_kalman:
            gap = self.time_since_update
            if oru and gap > 1:
                # OC-SORT ORU: 마지막 갱신 상태로 되돌린 뒤, 마지막 관측→지금 관측을 직선으로 나눈 가상 관측으로 다시 갱신
                # (카메라 보정을 켰으면 마지막 관측도 프레임마다 같은 화면 이동으로 옮겨서, 같은 좌표계에서 이음)
                self.x, self.P = self.saved[0].copy(), self.saved[1].copy()
                anchors, a = [], self.last_z.copy()
                for i in range(gap):
                    if i < len(self.warps):
                        a = warp_z(a, self.warps[i])
                    anchors.append(a)
                for i in range(1, gap + 1):
                    self._kf_predict()
                    if i - 1 < len(self.warps):
                        self._warp(self.warps[i - 1])
                    a = anchors[i - 1]
                    self._kf_update(a + (z - anchors[-1]) * i / gap)
            else:
                self._kf_update(z)
            self.saved = (self.x.copy(), self.P.copy())
        else:
            self.x[:4] = z
        self.warps = []
        self.last_z = z
        self.hits += 1
        self.time_since_update = 0

    def box(self):
        cx, cy, w, h = self.x[:4]
        return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]

    def last_box(self):
        cx, cy, w, h = self.last_z
        return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]


def match(boxes_a, classes_a, dets, thr):
    """IoU 헝가리안 매칭(종류가 다르면 짝짓지 않음). (a 번호, det 번호) 목록"""
    iou = iou_matrix(boxes_a, [d[:4] for d in dets])
    for i, c in enumerate(classes_a):
        for j, d in enumerate(dets):
            if c != int(d[5]):
                iou[i, j] = 0
    pairs = []
    if iou.size:
        rows, cols = linear_sum_assignment(-iou)
        pairs = [(r, c) for r, c in zip(rows, cols) if iou[r, c] >= thr]
    return pairs


def match_low(boxes_a, classes_a, dets, thr, margin=0.0):
    """16단계: 저신뢰도 탐지와의 매칭. match()와 같되, margin > 0이면 모호한 짝을 버림:
    트랙 쪽에서 1등·2등 탐지의 IoU 차이, 또는 탐지 쪽에서 1등·2등 트랙의 IoU 차이가 margin보다 작으면 건너뜀.
    (저신뢰도 탐지의 70%가 오탐이라, 비슷하게 겹치는 후보가 둘 이상이면 틀린 짝일 가능성이 큼)"""
    iou = iou_matrix(boxes_a, [d[:4] for d in dets])
    for i, c in enumerate(classes_a):
        for j, d in enumerate(dets):
            if c != int(d[5]):
                iou[i, j] = 0
    if not iou.size:
        return []
    rows, cols = linear_sum_assignment(-iou)
    pairs = []
    for r, c in zip(rows, cols):
        if iou[r, c] < thr:
            continue
        if margin > 0:
            row2 = np.sort(iou[r])[-2] if iou.shape[1] > 1 else 0.0
            col2 = np.sort(iou[:, c])[-2] if iou.shape[0] > 1 else 0.0
            if iou[r, c] - max(row2, col2) < margin:
                continue
        pairs.append((r, c))
    return pairs


class Tracker:
    def __init__(self, max_age=30, min_hits=3, iou_thr=0.3, det_thr=0.3, use_kalman=True,
                 noise='fixed', oru=False, ocr=False, low_thr=None, margin=0.0, low_classes=None):
        self.max_age = max_age        # 이 프레임 수만큼 안 보여도 ID를 기억 (20fps에서 30 = 1.5초)
        self.min_hits = min_hits      # 누적으로 이만큼 매칭돼야 결과로 내보냄(잡음 거르기, 연속일 필요는 없음)
        self.iou_thr = iou_thr        # 이보다 덜 겹치면 같은 물체로 보지 않음
        self.det_thr = det_thr        # 확신도가 이보다 낮은 탐지는 버림
        self.use_kalman = use_kalman
        self.noise, self.oru, self.ocr = noise, oru, ocr
        self.low_thr = low_thr        # 16단계 T1: 확정 트랙만 low_thr~det_thr 탐지와 한 번 더 짝지음 (None = 끔)
        self.margin = margin          # 16단계 T2: 1등과 2등 IoU 차이가 이보다 작으면 짝짓지 않음 (0 = 끔)
        self.low_classes = low_classes  # 16단계 T1P·T2P: 복구를 이 클래스에만 (None = 모든 클래스)
        self.tracks = []
        Track.next_id = 1

    def update(self, dets, warp=None):
        """dets: [[x1, y1, x2, y2, conf, cls], ...] → [[x1, y1, x2, y2, id, cls], ...]
        warp: 지난 프레임 → 이번 프레임 화면 이동(2×3). 주면 예측 상자를 같이 옮김"""
        lows = [d for d in dets if self.low_thr is not None and self.low_thr <= d[4] < self.det_thr
                and (self.low_classes is None or int(d[5]) in self.low_classes)]
        dets = [d for d in dets if d[4] >= self.det_thr]
        preds = [t.predict(warp) for t in self.tracks]                  # 1) 모든 트랙의 다음 위치 예측 (+ 화면 이동 보정)
        pairs = match(preds, [t.cls for t in self.tracks], dets, self.iou_thr)   # 2)~3) IoU + 헝가리안
        matched_t, matched_d = {r for r, _ in pairs}, {c for _, c in pairs}
        if self.ocr:                                                    # 3b) OCR: 남은 트랙은 마지막으로 본 상자로 한 번 더
            rest_t = [i for i in range(len(self.tracks)) if i not in matched_t]
            rest_d = [j for j in range(len(dets)) if j not in matched_d]
            if rest_t and rest_d:
                sub = match([self.tracks[i].last_box() for i in rest_t], [self.tracks[i].cls for i in rest_t],
                            [dets[j] for j in rest_d], self.iou_thr)
                pairs += [(rest_t[a], rest_d[b]) for a, b in sub]
                matched_t, matched_d = {r for r, _ in pairs}, {c for _, c in pairs}
        low_pairs = []
        if lows:                                                        # 3c) 저신뢰도 복구: 아직 짝 없는 '확정' 트랙만
            rest_t = [i for i in range(len(self.tracks))
                      if i not in matched_t and self.tracks[i].hits >= self.min_hits]
            if rest_t:
                low_pairs = match_low([preds[i] for i in rest_t], [self.tracks[i].cls for i in rest_t],
                                      lows, self.iou_thr, self.margin)
                low_pairs = [(rest_t[a], b) for a, b in low_pairs]
        for r, c in pairs:
            self.tracks[r].update(dets[c][:4], oru=self.oru)
        for r, c in low_pairs:                                          # 저신뢰도 탐지는 기존 트랙만 이어 줌(새 트랙은 안 만듦)
            self.tracks[r].update(lows[c][:4], oru=self.oru)
        for j, d in enumerate(dets):                                    # 4) 짝 없는 탐지 = 새 물체
            if j not in matched_d:
                self.tracks.append(Track(d[:4], int(d[5]), self.use_kalman, self.noise))
        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]  # 5) 오래 안 보이면 삭제
        return [t.box() + [t.id, t.cls] for t in self.tracks
                if t.time_since_update == 0 and t.hits >= self.min_hits]
