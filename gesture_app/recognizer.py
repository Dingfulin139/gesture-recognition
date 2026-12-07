"""MediaPipe 手部关键点检测与方向鲁棒的规则手势分类。

分类同时使用三维关节角、指尖相对关节的距离比例及掌部尺度，
避免仅凭屏幕 y/x 方向判断手指伸展，从而降低正反手、左右手和镜像画面的影响。
"""
import math
from pathlib import Path
import statistics
import time

import cv2
import mediapipe as mp


MODEL_PATH = Path(__file__).with_name("hand_landmarker.task")

# 稳定输出的连续命中帧数；未达标时只显示“识别中”，不输出候选手势。
DEBOUNCE_FRAME = 5
# 已确认结果与当前候选不一致多少帧后清除；稳定新候选会立即替换旧结果。
RELEASE_GRACE_FRAME = 12
# 完全丢失手部检测时保持上次稳定结果的最长帧数。
NO_HAND_GRACE_FRAME = 12
# 同一只手允许跨越的最大画面横向跳变，用于关联双手数量短暂变化前后的状态。
HAND_TRACK_MAX_X_DELTA = 0.35
# 是否逐帧将手势条件命中情况输出到控制台；调试完成后可设为 False。
DEBUG_GESTURE_LOG = True
# 各手指 PIP、DIP 角度达到此值时视为伸直；按食指到小指分别配置。
FINGER_EXTENSION_ANGLE_LIMITS = (
    (140.0, 125.0), (140.0, 125.0),
    (138.0, 123.0), (135.0, 120.0),
)
# 伸直手指的指尖需超出 PIP 的掌根距离比例，用来排除仅末节翘起。
FINGER_EXTENSION_REACH_RATIO = 1.03
# 手指任一主要关节明显弯曲即可计为蜷曲（按 PIP、DIP 顺序）。
FINGER_CURL_ANGLE_LIMITS = (145.0, 140.0)
# 拇指伸直角度及相对食指掌指关节的张开量。
THUMB_EXTENSION_ANGLE_MIN_DEG = 142.0
THUMB_SPREAD_REACH_RATIO = 1.12
# 收拢拇指的指尖到掌心中心距离上限；可涵盖拇指跨掌心攥拳。
THUMB_CURL_PALM_DISTANCE_MAX_RATIO = 1.25
# 点赞时拇指沿掌心纵轴伸出的最小比例。
THUMB_UP_IP_HEIGHT_RATIO = 0.10
THUMB_UP_MCP_HEIGHT_RATIO = 0.14
# 拇指、食指指尖接近的相对掌尺度上限。
THUMB_INDEX_RING_DISTANCE_RATIO = 0.42
# OK 的闭环面积（掌面面积比例）上下限，需同时满足闭环距离条件。
OK_RING_AREA_MIN_RATIO = 0.006
OK_RING_AREA_MAX_RATIO = 0.75
# 数字 0 空心圈：需超过最小掌面开口面积，并且不可接近紧拳面积。
ZERO_HOLE_AREA_MIN_RATIO = 0.045
FIST_HOLE_AREA_MAX_RATIO = 0.025
# 10 线段交叉的最小交叉角正弦值；避免几乎平行的线段误算为相交。
CROSSING_MIN_SINE = 0.18
# 数字 2 / 剪刀两指的最小指尖间距比例。
PEACE_TIP_SPREAD_MIN_RATIO = 0.34
# 指定“向上”的食指/中指指尖相对掌指关节的最小图像高度差比例。
FINGER_UP_MIN_RATIO = 0.08
# 数字 5 / 布相邻伸直指尖的最小张开间距比例。
OPEN_HAND_SPREAD_MIN_RATIO = 0.16
# MediaPipe 的世界坐标 z 轴：负方向表示朝向摄像头。
CAMERA_FORWARD_Z_SIGN = -1.0
# 指尖相对掌心前伸达到掌长的此比例时，认为明显朝镜头突出。
FINGER_FORWARD_MIN_RATIO = 0.28
# 7 的食/中/无名指横向并拢最大间距（相对掌长）。
NUMBER_7_TIP_LATERAL_MAX_RATIO = 0.34
# 7/9 的前后几何使用的掌平面法线需与相机方向至少达到此对齐度。
PALM_NORMAL_MIN_CAMERA_ALIGNMENT = 0.30
# 7 三个目标指尖的最大三维距离（相对掌长），防止只在图像平面看似并拢。
NUMBER_7_TIP_3D_DISTANCE_MAX_RATIO = 0.58
# 7 的拇指必须内收，允许的最大横向偏移和前向突出量（相对掌长）。
NUMBER_7_THUMB_LATERAL_MAX_RATIO = 0.48
NUMBER_7_NON_TARGET_FORWARD_MAX_RATIO = 0.08
# 9 的中/无名/小指必须位于掌平面后方；负值保留少量深度噪声余量。
NUMBER_9_NON_TARGET_FORWARD_MAX_RATIO = -0.02
NUMBER_9_THUMB_LATERAL_MIN_RATIO = 0.48
# 蜷曲手指尖到掌心基准的三维距离上限（相对掌长）。
NUMBER_7_PINKY_PALM_DISTANCE_MAX_RATIO = 1.65
NUMBER_9_CURLED_TIP_PALM_DISTANCE_MAX_RATIO = 1.75
# 深度几何在连续帧上取中值，压制单帧 z 抖动。
DEPTH_METRIC_SMOOTHING_FRAMES = 3
# 7/9 的前后关系比普通手势严格，要求连续命中更多帧。
DEPTH_GESTURE_DEBOUNCE_FRAME = 7
# 掌面面积、零长向量、共线与端点比较的数值容差。
GEOMETRY_EPSILON = 1e-8
SEGMENT_INTERSECTION_EPSILON = 1e-6
MIN_PALM_AREA = 1e-6
MIN_PALM_SPAN = 0.015


class HandGestureRecognizer:
    """检测最多两只手，并输出普通手势和数字手势。"""

    FINGER_JOINTS = (
        (5, 6, 7, 8), (9, 10, 11, 12),
        (13, 14, 15, 16), (17, 18, 19, 20),
    )
    LABELS = {
        "THUMBS_UP": "点赞", "FIST": "握拳",
        "OK": "OK 手势", "PEACE": "剪刀手 / 数字 2",
        "NUMBER_0": "数字 0", "NUMBER_1": "数字 1",
        "NUMBER_2": "数字 2", "NUMBER_3": "数字 3",
        "NUMBER_4": "数字 4", "NUMBER_5": "张开手掌 / 数字 5",
        "NUMBER_6": "数字 6", "NUMBER_7": "数字 7",
        "NUMBER_8": "数字 8", "NUMBER_9": "数字 9",
        "NUMBER_10": "数字 10", "UNKNOWN": "未识别手势",
    }

    def __init__(self, max_hands=2, detection_confidence=0.55,
                 tracking_confidence=0.55):
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(f"MediaPipe 手部模型文件不存在：{MODEL_PATH}")
        self.vision = mp.tasks.vision
        self.mp_draw = self.vision.drawing_utils
        self._last_timestamp_ms = 0
        options = self.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
            running_mode=self.vision.RunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence,
            min_hand_presence_confidence=0.50,
        )
        self.hands = self.vision.HandLandmarker.create_from_options(options)
        self._last_hand_count = None
        self._debounce_states = []
        self._lost_frame_count = 0
        self._last_stable_items = []
        self._pose_frame_index = 0
        self._pose_depth_histories = []

    @staticmethod
    def _dist(a, b):
        return math.sqrt((a.x-b.x)**2 + (a.y-b.y)**2 + (a.z-b.z)**2)

    @staticmethod
    def _image_point(lm, index, image_size):
        height, width = image_size
        point = lm[index]
        return point.x * width, point.y * height

    @staticmethod
    def _polygon_area(points):
        return abs(sum(
            points[i][0] * points[(i + 1) % len(points)][1]
            - points[(i + 1) % len(points)][0] * points[i][1]
            for i in range(len(points))
        )) * 0.5

    @staticmethod
    def _orientation(a, b, c):
        return (
            (b[0] - a[0]) * (c[1] - a[1])
            - (b[1] - a[1]) * (c[0] - a[0])
        )

    @classmethod
    def _segments_intersect(cls, a, b, c, d):
        """Strict 2D crossing: shared endpoints and near-parallel overlap do not count."""
        ab_c = cls._orientation(a, b, c)
        ab_d = cls._orientation(a, b, d)
        cd_a = cls._orientation(c, d, a)
        cd_b = cls._orientation(c, d, b)
        ab_len = math.hypot(b[0] - a[0], b[1] - a[1])
        cd_len = math.hypot(d[0] - c[0], d[1] - c[1])
        if ab_len < GEOMETRY_EPSILON or cd_len < GEOMETRY_EPSILON:
            return False, 0.0
        sine = abs(ab_c) / (ab_len * cd_len)
        crosses = (
            ab_c * ab_d < -(SEGMENT_INTERSECTION_EPSILON ** 2)
            and cd_a * cd_b < -(SEGMENT_INTERSECTION_EPSILON ** 2)
            and sine >= CROSSING_MIN_SINE
        )
        return crosses, sine

    @staticmethod
    def _angle(a, b, c):
        u = (a.x-b.x, a.y-b.y, a.z-b.z)
        v = (c.x-b.x, c.y-b.y, c.z-b.z)
        nu = math.sqrt(sum(t*t for t in u))
        nv = math.sqrt(sum(t*t for t in v))
        if nu < GEOMETRY_EPSILON or nv < GEOMETRY_EPSILON:
            return 0.0
        cosine = sum(x*y for x, y in zip(u, v))/(nu*nv)
        return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))

    @classmethod
    def _finger_states(cls, lm, world_lm=None):
        """逐指按独立关节角阈值及掌根 reach 判定伸直状态。"""
        p = world_lm if world_lm is not None else lm
        states = []
        angles = []
        for finger_index, (mcp, pip, dip, tip) in enumerate(cls.FINGER_JOINTS):
            pip_angle = cls._angle(p[mcp], p[pip], p[dip])
            dip_angle = cls._angle(p[pip], p[dip], p[tip])
            palm_to_tip = cls._dist(p[0], p[tip])
            palm_to_pip = cls._dist(p[0], p[pip])
            pip_limit, dip_limit = FINGER_EXTENSION_ANGLE_LIMITS[finger_index]
            extended = (
                pip_angle >= pip_limit and dip_angle >= dip_limit
                and palm_to_tip > palm_to_pip * FINGER_EXTENSION_REACH_RATIO
            )
            states.append(extended)
            angles.append((pip_angle, dip_angle))
        return states, angles

    @staticmethod
    def _forward_poke_metrics(points, palm_center, palm_scale):
        """把掌平面归一化为局部 z 轴，再计算前伸、并拢和横向偏移。"""
        scale = max(palm_scale, GEOMETRY_EPSILON)
        lateral = (
            points[17].x - points[5].x,
            points[17].y - points[5].y,
            points[17].z - points[5].z,
        )
        lateral_length = math.sqrt(sum(component * component for component in lateral))
        if lateral_length < GEOMETRY_EPSILON:
            return {
                "forward_ratios": {name: 0.0 for name in (
                    "thumb", "index", "middle", "ring", "pinky"
                )},
                "camera_z_ratios": {},
                "triple_lateral_spread": float("inf"),
                "triple_3d_spread": float("inf"),
                "thumb_lateral_ratio": 0.0,
                "tip_palm_distances": {},
                "palm_normal_alignment": 0.0,
            }
        lateral_axis = tuple(component / lateral_length for component in lateral)
        longitudinal = (
            points[9].x - points[0].x,
            points[9].y - points[0].y,
            points[9].z - points[0].z,
        )
        normal = (
            lateral_axis[1] * longitudinal[2] - lateral_axis[2] * longitudinal[1],
            lateral_axis[2] * longitudinal[0] - lateral_axis[0] * longitudinal[2],
            lateral_axis[0] * longitudinal[1] - lateral_axis[1] * longitudinal[0],
        )
        normal_length = math.sqrt(sum(component * component for component in normal))
        if normal_length < GEOMETRY_EPSILON:
            return {
                "forward_ratios": {name: 0.0 for name in (
                    "thumb", "index", "middle", "ring", "pinky"
                )},
                "camera_z_ratios": {},
                "triple_lateral_spread": float("inf"),
                "triple_3d_spread": float("inf"),
                "thumb_lateral_ratio": 0.0,
                "tip_palm_distances": {},
                "palm_normal_alignment": 0.0,
            }
        normal = tuple(component / normal_length for component in normal)
        if normal[2] * CAMERA_FORWARD_Z_SIGN < 0:
            normal = tuple(-component for component in normal)
        palm_normal_alignment = abs(normal[2])

        tip_ids = {"thumb": 4, "index": 8, "middle": 12, "ring": 16, "pinky": 20}

        def point_offset(point_id):
            point = points[point_id]
            return (
                point.x - palm_center[0],
                point.y - palm_center[1],
                point.z - palm_center[2],
            )

        forward = {
            name: sum(value * axis for value, axis in zip(point_offset(point_id), normal))
            / scale
            for name, point_id in tip_ids.items()
        }
        camera_z_ratios = {
            name: (points[point_id].z - palm_center[2])
            * CAMERA_FORWARD_Z_SIGN / scale
            for name, point_id in tip_ids.items()
        }

        def lateral_position(point_id):
            return sum(
                value * axis
                for value, axis in zip(point_offset(point_id), lateral_axis)
            )

        lateral_positions = [lateral_position(point_id) for point_id in (8, 12, 16)]
        triple_lateral_spread = (
            max(lateral_positions) - min(lateral_positions)
        ) / scale
        triple_3d_spread = max(
            HandGestureRecognizer._dist(points[first], points[second])
            for first, second in ((8, 12), (12, 16), (8, 16))
        ) / scale
        thumb_offset = (
            points[4].x - points[2].x,
            points[4].y - points[2].y,
            points[4].z - points[2].z,
        )
        thumb_lateral_ratio = abs(sum(
            value * axis for value, axis in zip(thumb_offset, lateral_axis)
        )) / scale
        tip_palm_distances = {
            name: math.sqrt(sum(value * value for value in point_offset(point_id)))
            / scale
            for name, point_id in tip_ids.items()
        }
        return {
            "forward_ratios": forward,
            "camera_z_ratios": camera_z_ratios,
            "triple_lateral_spread": triple_lateral_spread,
            "triple_3d_spread": triple_3d_spread,
            "thumb_lateral_ratio": thumb_lateral_ratio,
            "tip_palm_distances": tip_palm_distances,
            "palm_normal_alignment": palm_normal_alignment,
        }

    @classmethod
    def _thumb_state(cls, lm, world_lm=None):
        p = world_lm if world_lm is not None else lm
        angle = cls._angle(p[2], p[3], p[4])
        # 拇指是否张开，比较指尖和 IP 关节到食指掌指关节的距离。
        tip_span = cls._dist(p[4], p[5])
        ip_span = cls._dist(p[3], p[5])
        thumb_extended = (
            angle >= THUMB_EXTENSION_ANGLE_MIN_DEG
            and tip_span > ip_span * THUMB_SPREAD_REACH_RATIO
        )
        return thumb_extended, angle

    def _gesture_metrics(self, lm, world_lm=None, image_size=None):
        p = world_lm if world_lm is not None else lm
        fingers, angles = self._finger_states(lm, world_lm)
        thumb, thumb_angle = self._thumb_state(lm, world_lm)
        palm_span = self._dist(p[0], p[9])
        palm_scale = max(palm_span, GEOMETRY_EPSILON)
        thumb_index_distance = self._dist(p[4], p[8])
        ring_distance_ratio = thumb_index_distance / palm_scale
        palm_center = tuple(
            sum(getattr(p[i], axis) for i in (0, 5, 9, 13, 17)) / 5
            for axis in ("x", "y", "z")
        )
        thumb_center_distance = math.sqrt(sum(
            (getattr(p[4], axis) - center) ** 2
            for axis, center in zip(("x", "y", "z"), palm_center)
        ))
        forward_metrics = self._forward_poke_metrics(p, palm_center, palm_scale)
        thumb_curled = (
            not thumb
            and thumb_center_distance / palm_scale
            <= THUMB_CURL_PALM_DISTANCE_MAX_RATIO
        )
        curled = [
            not is_extended and (
                self._angle(p[mcp], p[pip], p[dip]) < FINGER_CURL_ANGLE_LIMITS[0]
                or self._angle(p[pip], p[dip], p[tip]) < FINGER_CURL_ANGLE_LIMITS[1]
            )
            for is_extended, (mcp, pip, dip, tip)
            in zip(fingers, self.FINGER_JOINTS)
        ]
        all_fingers_curled = all(curled)
        image_size = image_size or (1, 1)
        polygon_ids = (2, 3, 4, 8, 7, 6, 5)
        ring_polygon = [
            self._image_point(lm, point_id, image_size)
            for point_id in polygon_ids
        ]
        palm_polygon = [
            self._image_point(lm, point_id, image_size)
            for point_id in (0, 5, 9, 13, 17)
        ]
        palm_area = max(self._polygon_area(palm_polygon), MIN_PALM_AREA)
        hole_ratio = self._polygon_area(ring_polygon) / palm_area
        wrist_point = self._image_point(lm, 0, image_size)
        middle_mcp_point = self._image_point(lm, 9, image_size)
        palm_vector = (
            middle_mcp_point[0] - wrist_point[0],
            middle_mcp_point[1] - wrist_point[1],
        )
        image_palm_scale = max(
            math.hypot(palm_vector[0], palm_vector[1]),
            GEOMETRY_EPSILON,
        )
        palm_up = (
            palm_vector[0] / image_palm_scale,
            palm_vector[1] / image_palm_scale,
        )

        def projects_toward_palm_up(tip_id, mcp_id):
            tip_point = self._image_point(lm, tip_id, image_size)
            mcp_point = self._image_point(lm, mcp_id, image_size)
            along = (
                (tip_point[0] - mcp_point[0]) * palm_up[0]
                + (tip_point[1] - mcp_point[1]) * palm_up[1]
            )
            return along >= FINGER_UP_MIN_RATIO * image_palm_scale

        index_up = projects_toward_palm_up(8, 5)
        middle_up = projects_toward_palm_up(12, 9)
        thumb_tip_point = self._image_point(lm, 4, image_size)
        thumb_mcp_point = self._image_point(lm, 2, image_size)
        thumb_ip_point = self._image_point(lm, 3, image_size)
        thumb_along = (
            (thumb_tip_point[0] - thumb_mcp_point[0]) * palm_up[0]
            + (thumb_tip_point[1] - thumb_mcp_point[1]) * palm_up[1]
        )
        thumb_ip_along = (
            (thumb_ip_point[0] - thumb_mcp_point[0]) * palm_up[0]
            + (thumb_ip_point[1] - thumb_mcp_point[1]) * palm_up[1]
        )
        thumb_up = (
            thumb
            and thumb_along >= THUMB_UP_MCP_HEIGHT_RATIO * image_palm_scale
            and thumb_along - thumb_ip_along
            >= THUMB_UP_IP_HEIGHT_RATIO * image_palm_scale
        )
        cross, cross_sine = self._segments_intersect(
            self._image_point(lm, 5, image_size),
            self._image_point(lm, 8, image_size),
            self._image_point(lm, 9, image_size),
            self._image_point(lm, 12, image_size),
        )
        fingertip_distances = [
            self._dist(p[i], p[j]) / palm_scale
            for i, j in ((4, 8), (4, 12), (8, 12))
        ]
        # 5 要求所有手指伸展且指尖相互张开；相邻四指逐对验证。
        open_hand_spread = all(
            self._dist(p[a], p[b]) / palm_scale >= OPEN_HAND_SPREAD_MIN_RATIO
            for a, b in ((8, 12), (12, 16), (16, 20))
        )
        diagnostics = {
            "fingers": fingers,
            "curled": curled,
            "finger_angles": angles,
            "thumb_extended": thumb,
            "thumb_curled": thumb_curled,
            "thumb_up": thumb_up,
            "thumb_angle": thumb_angle,
            "thumb_index_distance": thumb_index_distance,
            "thumb_index_ratio": ring_distance_ratio,
            "forward_ratios": forward_metrics["forward_ratios"],
            "camera_z_ratios": forward_metrics["camera_z_ratios"],
            "triple_lateral_spread": forward_metrics["triple_lateral_spread"],
            "triple_3d_spread": forward_metrics["triple_3d_spread"],
            "thumb_lateral_ratio": forward_metrics["thumb_lateral_ratio"],
            "tip_palm_distances": forward_metrics["tip_palm_distances"],
            "palm_normal_alignment": forward_metrics["palm_normal_alignment"],
            "hole_ratio": hole_ratio,
            "cross": cross,
            "cross_sine": cross_sine,
            "all_curled": all_fingers_curled,
            "all_five_curled": all_fingers_curled and thumb_curled,
            "fingertip_distances": fingertip_distances,
            "open_hand_spread": open_hand_spread,
            "index_up": index_up,
            "middle_up": middle_up,
            "palm_scale": palm_scale,
            "palm_valid": palm_span >= MIN_PALM_SPAN,
            "hole_area": self._polygon_area(ring_polygon),
            "palm_area": palm_area,
        }
        return diagnostics

    def _smooth_depth_metrics(self, diagnostics, hand_x):
        if not diagnostics.get("forward_ratios"):
            return diagnostics
        frame = getattr(self, "_active_process_frame", None)
        if frame is None:
            self._pose_frame_index = getattr(self, "_pose_frame_index", 0) + 1
            frame = self._pose_frame_index
        histories = getattr(self, "_pose_depth_histories", [])
        self._pose_depth_histories = [
            state for state in histories
            if frame - state["last_frame"] <= NO_HAND_GRACE_FRAME
        ]
        choices = [
            (abs(state["last_x"] - hand_x), state)
            for state in self._pose_depth_histories
            if state["last_frame"] != frame
        ]
        if choices:
            distance, state = min(choices, key=lambda choice: choice[0])
        else:
            distance, state = float("inf"), None
        if state is None or distance > HAND_TRACK_MAX_X_DELTA:
            state = {"last_x": hand_x, "last_frame": frame, "samples": []}
            self._pose_depth_histories.append(state)
        state["last_x"] = hand_x
        state["last_frame"] = frame
        sample = {
            "forward_ratios": dict(diagnostics["forward_ratios"]),
            "triple_lateral_spread": diagnostics["triple_lateral_spread"],
            "triple_3d_spread": diagnostics["triple_3d_spread"],
            "thumb_lateral_ratio": diagnostics["thumb_lateral_ratio"],
            "tip_palm_distances": dict(diagnostics["tip_palm_distances"]),
            "palm_normal_alignment": diagnostics["palm_normal_alignment"],
        }
        state["samples"].append(sample)
        state["samples"] = state["samples"][-DEPTH_METRIC_SMOOTHING_FRAMES:]
        diagnostics["raw_forward_ratios"] = dict(diagnostics["forward_ratios"])
        diagnostics["raw_tip_palm_distances"] = dict(
            diagnostics["tip_palm_distances"]
        )
        diagnostics["forward_ratios"] = {
            name: statistics.median(
                item["forward_ratios"][name] for item in state["samples"]
            )
            for name in sample["forward_ratios"]
        }
        diagnostics["triple_lateral_spread"] = statistics.median(
            item["triple_lateral_spread"] for item in state["samples"]
        )
        diagnostics["triple_3d_spread"] = statistics.median(
            item["triple_3d_spread"] for item in state["samples"]
        )
        diagnostics["thumb_lateral_ratio"] = statistics.median(
            item["thumb_lateral_ratio"] for item in state["samples"]
        )
        diagnostics["tip_palm_distances"] = {
            name: statistics.median(
                item["tip_palm_distances"][name] for item in state["samples"]
            )
            for name in sample["tip_palm_distances"]
        }
        diagnostics["palm_normal_alignment"] = statistics.median(
            item["palm_normal_alignment"] for item in state["samples"]
        )
        return diagnostics


    @classmethod
    def _core_shape_metrics(cls, lm, world_lm=None):
        """
        核心五类手势的独立几何指标。
        角度以 MCP-PIP-TIP 为顶点角：180°=伸直，角度越小弯曲越明显。
        距离统一除以 wrist(0) 到 middle_mcp(9) 的掌长。
        """
        p = world_lm if world_lm is not None else lm
        scale = cls._dist(p[0], p[9])
        if scale < MIN_PALM_SPAN:
            return {"valid": False}

        finger_joints = {
            "index": (5, 6, 7, 8),
            "middle": (9, 10, 11, 12),
            "ring": (13, 14, 15, 16),
            "pinky": (17, 18, 19, 20),
        }
        angles = {}
        states = {}
        tip_palm = {}
        palm_center = tuple(
            sum(getattr(p[i], axis) for i in (0, 5, 9, 13, 17)) / 5.0
            for axis in ("x", "y", "z")
        )
        for name, (mcp, pip, dip, tip) in finger_joints.items():
            # 主角度：MCP-PIP-TIP；辅助角度用于识别只在 DIP 处弯曲的手指。
            full_angle = cls._angle(p[mcp], p[pip], p[tip])
            pip_angle = cls._angle(p[mcp], p[pip], p[dip])
            dip_angle = cls._angle(p[pip], p[dip], p[tip])
            angles[name] = {
                "full": full_angle, "pip": pip_angle, "dip": dip_angle
            }
            tip_palm[name] = math.sqrt(sum(
                (getattr(p[tip], axis) - center) ** 2
                for axis, center in zip(("x", "y", "z"), palm_center)
            )) / scale
            # 伸直要求整指接近直线；明显弯折由主角度或 PIP/DIP 辅助角度确认。
            states[name] = (
                full_angle >= 155.0
                and pip_angle >= 145.0
                and dip_angle >= 135.0
            )

        # 拇指单独处理：用 CMC/MCP-IP-TIP 方向角 + 相对食指 MCP 的横向展开距离。
        thumb_angle = cls._angle(p[2], p[3], p[4])
        thumb_tip_to_index_mcp = cls._dist(p[4], p[5]) / scale
        thumb_ip_to_index_mcp = cls._dist(p[3], p[5]) / scale
        thumb_reach = cls._dist(p[2], p[4]) / scale
        thumb_extended = (
            thumb_angle >= 145.0
            and thumb_tip_to_index_mcp >= thumb_ip_to_index_mcp * 1.10
            and thumb_reach >= 0.48
        )
        thumb_tip_palm = math.sqrt(sum(
            (getattr(p[4], axis) - center) ** 2
            for axis, center in zip(("x", "y", "z"), palm_center)
        )) / scale
        thumb_curled = (
            not thumb_extended
            and thumb_tip_palm <= 1.30
            and thumb_tip_to_index_mcp <= 1.05
        )

        # 7：食/中/无名三指指尖必须聚拢；取三组 3D 距离最大值，归一化掌长。
        pair_distances = {
            "index_middle": cls._dist(p[8], p[12]) / scale,
            "middle_ring": cls._dist(p[12], p[16]) / scale,
            "index_ring": cls._dist(p[8], p[16]) / scale,
        }
        triple_tip_spread = max(pair_distances.values())

        # 9：食指必须是弯钩而非直指；同时检查指尖相对掌长和相对其他指尖的高度。
        index_angle = angles["index"]["full"]
        index_hook = 105.0 <= index_angle <= 154.0
        other_tip_ids = (12, 16, 20)
        # 用 wrist->middle MCP 作为掌部纵向轴，投影不依赖画面朝上/朝下。
        longitudinal = (
            p[9].x - p[0].x, p[9].y - p[0].y, p[9].z - p[0].z
        )
        longitudinal_len = math.sqrt(sum(v * v for v in longitudinal))
        longitudinal = tuple(v / max(longitudinal_len, GEOMETRY_EPSILON)
                             for v in longitudinal)
        def projection(point_id):
            return sum(
                (getattr(p[point_id], axis) - getattr(p[0], axis)) * component
                for axis, component in zip(("x", "y", "z"), longitudinal)
            ) / scale
        index_tip_height = projection(8) - sum(
            projection(i) for i in other_tip_ids
        ) / 3.0

        # 紧拳：四指各自弯曲，指尖都靠近掌心；拇指也必须收回。
        fingers_curled = all(
            (angles[name]["full"] < 145.0
             or angles[name]["pip"] < 135.0
             or angles[name]["dip"] < 125.0)
            and tip_palm[name] <= 1.35
            for name in ("index", "middle", "ring", "pinky")
        )
        all_curled = fingers_curled and thumb_curled

        return {
            "valid": True,
            "angles": angles,
            "finger_extended": states,
            "tip_palm": tip_palm,
            "thumb_angle": thumb_angle,
            "thumb_extended": thumb_extended,
            "thumb_curled": thumb_curled,
            "thumb_tip_palm": thumb_tip_palm,
            "thumb_index_ratio": thumb_tip_to_index_mcp,
            "triple_tip_distances": pair_distances,
            "triple_tip_spread": triple_tip_spread,
            "index_hook": index_hook,
            "index_tip_height": index_tip_height,
            "all_curled": all_curled,
            "palm_scale": scale,
        }

    @classmethod
    def _classify_core_shapes(cls, lm, world_lm=None):
        """
        只负责用户指定的 1/8/7/9/石头五类；不匹配时返回 None，
        由原有分类器继续识别项目其他手势。
        """
        g = cls._core_shape_metrics(lm, world_lm)
        if not g.get("valid"):
            return None, g

        f = g["finger_extended"]
        index, middle, ring, pinky = (
            f["index"], f["middle"], f["ring"], f["pinky"]
        )
        curled_flags = {
            name: (
                (g["angles"][name]["full"] < 145.0
                 or g["angles"][name]["pip"] < 135.0
                 or g["angles"][name]["dip"] < 125.0)
                and g["tip_palm"][name] <= 1.45
            )
            for name in ("middle", "ring", "pinky")
        }
        others_curled = all(curled_flags.values())
        pinky_curled = curled_flags["pinky"]

        # ① 数字 1：食指直；中/无名/小指弯；拇指明确收回。
        # ② 数字 8：与 1 完全相反的拇指条件——拇指必须伸出。
        if index and others_curled and g["thumb_curled"]:
            return ("数字 1", "NUMBER_1"), g
        if index and others_curled and g["thumb_extended"]:
            return ("数字 8", "NUMBER_8"), g

        # ③ 数字 7：食/中/无名三指伸直，小指和拇指收回，三指尖聚拢。
        # 0.48 是相对掌长的最大两两距离；阈值过小会让轻微侧视漏检。
        if (
            index and middle and ring and not pinky
            and g["thumb_curled"] and pinky_curled
            and g["triple_tip_spread"] <= 0.48
        ):
            return ("数字 7", "NUMBER_7"), g

        # ④ 数字 9：食指角度处于弯钩区间，而不是伸直区间；
        # 指尖需比其余收回手指高出至少 0.12 个掌长。
        if (
            g["index_hook"] and others_curled and g["thumb_curled"]
            and 0.12 <= g["index_tip_height"] <= 1.10
            and g["tip_palm"]["index"] >= 0.35
        ):
            return ("数字 9", "NUMBER_9"), g

        # ⑤ 石头：四指都明显弯折且指尖靠近掌心，拇指也必须收拢。
        if g["all_curled"]:
            return ("握拳 / 石头", "FIST"), g

        return None, g

    def _classify(self, lm, world_lm=None, image_size=None):
        """按指定优先级逐条件短路；返回 (label, code, diagnostics)。"""
        core_result, core = self._classify_core_shapes(lm, world_lm)
        if core_result is not None:
            label, code = core_result
            diagnostics = self._gesture_metrics(lm, world_lm, image_size)
            diagnostics["core_shape"] = core
            diagnostics["candidate"] = code
            diagnostics["checks"] = {code: True}
            diagnostics["core_shape_match"] = code
            return label, code, diagnostics
        d = self._gesture_metrics(lm, world_lm, image_size)
        d["core_shape"] = core
        d = self._smooth_depth_metrics(d, lm[0].x)
        if not d["palm_valid"]:
            checks = {
                name: False for name in (
                    "OK", "NUMBER_10", "THUMBS_UP", "FIST", "NUMBER_0",
                    "NUMBER_1", "NUMBER_2 / PEACE", "NUMBER_3", "NUMBER_4",
                    "NUMBER_5 / PAPER", "NUMBER_6", "NUMBER_7", "NUMBER_8",
                    "NUMBER_9", "SCISSORS_FALLBACK", "PAPER_FALLBACK",
                )
            }
            return "未识别手势", "UNKNOWN", self._with_candidate(
                d, checks, "UNKNOWN"
            )
        index, middle, ring, pinky = d["fingers"]
        curl_index, curl_middle, curl_ring, curl_pinky = d["curled"]
        thumb = d["thumb_extended"]
        thumb_curled = d["thumb_curled"]
        thumb_up = d["thumb_up"]
        ring_closed = d["thumb_index_ratio"] <= THUMB_INDEX_RING_DISTANCE_RATIO
        other_three_extended = middle and ring and pinky

        # 先计算全部量化条件供日志核对，再按固定优先级短路返回。
        forward = d.get("forward_ratios", {})
        index_forward = forward.get("index", 0.0)
        middle_forward = forward.get("middle", 0.0)
        ring_forward = forward.get("ring", 0.0)
        pinky_forward = forward.get("pinky", 0.0)
        thumb_forward = forward.get("thumb", 0.0)
        palm_normal_valid = (
            d.get("palm_normal_alignment", 0.0)
            >= PALM_NORMAL_MIN_CAMERA_ALIGNMENT
        )
        peace_spread = (
            self._dist(world_lm[8] if world_lm else lm[8],
                       world_lm[12] if world_lm else lm[12])
            / d["palm_scale"] >= PEACE_TIP_SPREAD_MIN_RATIO
        )
        seven_forward = (
            index_forward >= FINGER_FORWARD_MIN_RATIO
            and middle_forward >= FINGER_FORWARD_MIN_RATIO
            and ring_forward >= FINGER_FORWARD_MIN_RATIO
        )
        seven_rest_retracted = (
            pinky_forward <= NUMBER_7_NON_TARGET_FORWARD_MAX_RATIO
            and thumb_forward <= NUMBER_7_NON_TARGET_FORWARD_MAX_RATIO
        )
        nine_rest_retracted = all(
            forward_ratio <= NUMBER_9_NON_TARGET_FORWARD_MAX_RATIO
            and d.get("tip_palm_distances", {}).get(name, float("inf"))
            <= NUMBER_9_CURLED_TIP_PALM_DISTANCE_MAX_RATIO
            for name, forward_ratio in (
                ("middle", middle_forward),
                ("ring", ring_forward),
                ("pinky", pinky_forward),
            )
        )
        checks = {
            "OK": (
                ring_closed
                and OK_RING_AREA_MIN_RATIO <= d["hole_ratio"] <= OK_RING_AREA_MAX_RATIO
                and other_three_extended
            ),
            "NUMBER_10": (
                d["cross"] and index and middle and curl_ring and curl_pinky
                and thumb_curled
            ),
            "THUMBS_UP": thumb_up and all(d["curled"]),
            "FIST": (
                d["all_five_curled"]
                and d["hole_ratio"] <= FIST_HOLE_AREA_MAX_RATIO
            ),
            "NUMBER_0": (
                d["all_five_curled"] and ring_closed
                and d["hole_ratio"] >= ZERO_HOLE_AREA_MIN_RATIO
                and d["hole_ratio"] > FIST_HOLE_AREA_MAX_RATIO
            ),
            # 1 额外要求拇指未伸直，避免点赞/侧向拇指姿势串号。
            "NUMBER_1": (
                index and d["index_up"] and curl_middle and curl_ring
                and curl_pinky and thumb_curled
            ),
            "NUMBER_2 / PEACE": (
                index and middle and curl_ring and curl_pinky and not thumb
                and thumb_curled and peace_spread and not d["cross"]
                and d["index_up"] and d["middle_up"]
            ),
            "NUMBER_3": (
                index and middle and ring and curl_pinky and thumb_curled
                and max(index_forward, middle_forward, ring_forward)
                < FINGER_FORWARD_MIN_RATIO
            ),
            "NUMBER_4": all(d["fingers"]) and thumb_curled,
            "NUMBER_5 / PAPER": (
                all(d["fingers"]) and thumb and d["open_hand_spread"]
            ),
            "NUMBER_6": (
                thumb and pinky and curl_index and curl_middle and curl_ring
            ),
            "NUMBER_7": (
                index and middle and ring and curl_pinky and thumb_curled
                and palm_normal_valid and seven_forward and seven_rest_retracted
                and d.get("triple_lateral_spread", float("inf"))
                <= NUMBER_7_TIP_LATERAL_MAX_RATIO
                and d.get("triple_3d_spread", float("inf"))
                <= NUMBER_7_TIP_3D_DISTANCE_MAX_RATIO
                and d.get("thumb_lateral_ratio", float("inf"))
                <= NUMBER_7_THUMB_LATERAL_MAX_RATIO
                and d.get("tip_palm_distances", {}).get("pinky", float("inf"))
                <= NUMBER_7_PINKY_PALM_DISTANCE_MAX_RATIO
            ),
            "NUMBER_8": (
                thumb and index and curl_middle and curl_ring and curl_pinky
                and d["thumb_index_ratio"] > THUMB_INDEX_RING_DISTANCE_RATIO
                and index_forward < FINGER_FORWARD_MIN_RATIO
            ),
            "NUMBER_9": (
                index and curl_middle and curl_ring and curl_pinky
                and palm_normal_valid
                and index_forward >= FINGER_FORWARD_MIN_RATIO
                and nine_rest_retracted
                and d.get("thumb_lateral_ratio", 0.0)
                >= NUMBER_9_THUMB_LATERAL_MIN_RATIO
            ),
            "SCISSORS_FALLBACK": (
                index and middle and curl_ring and curl_pinky and peace_spread
                and not d["cross"] and thumb_curled
            ),
            "PAPER_FALLBACK": (
                all(d["fingers"]) and thumb and d["open_hand_spread"]
            ),
        }
        # 数字 2 以剪刀手代码兼容现有猜拳模式，文字仍明确显示数字 2。
        priority = (
            ("OK", "OK", "OK 手势"),
            ("NUMBER_10", "NUMBER_10", "数字 10"),
            ("THUMBS_UP", "THUMBS_UP", "点赞"),
            ("FIST", "FIST", "握拳"),
            ("NUMBER_0", "NUMBER_0", "数字 0"),
            ("NUMBER_1", "NUMBER_1", "数字 1"),
            ("NUMBER_2 / PEACE", "PEACE", "剪刀手 / 数字 2"),
            ("NUMBER_3", "NUMBER_3", "数字 3"),
            ("NUMBER_4", "NUMBER_4", "数字 4"),
            ("NUMBER_5 / PAPER", "NUMBER_5", "张开手掌 / 数字 5"),
            ("NUMBER_6", "NUMBER_6", "数字 6（打电话）"),
            ("NUMBER_7", "NUMBER_7", "数字 7"),
            ("NUMBER_8", "NUMBER_8", "数字 8"),
            ("NUMBER_9", "NUMBER_9", "数字 9"),
            ("SCISSORS_FALLBACK", "PEACE", "剪刀手 / 剪刀"),
            ("PAPER_FALLBACK", "NUMBER_5", "张开手掌 / 布"),
        )
        for condition_name, code, label in priority:
            if checks[condition_name]:
                return label, code, self._with_candidate(d, checks, condition_name)
        return "未识别手势", "UNKNOWN", self._with_candidate(d, checks, "UNKNOWN")

    @staticmethod
    def _with_candidate(diagnostics, checks, candidate):
        result = dict(diagnostics)
        result["checks"] = dict(checks)
        result["candidate"] = candidate
        return result

    def _debounce_items(self, items):
        """按横向位置延续每只手的状态，手数变化不清空仍可见手的防抖。"""
        self._lost_frame_count = 0
        matched_states = set()
        item_states = []
        for item in items:
            choices = [
                (abs(state["last_x"] - item["x"]), index)
                for index, state in enumerate(self._debounce_states)
                if index not in matched_states
            ]
            if choices:
                distance, state_index = min(choices)
            else:
                distance, state_index = float("inf"), -1
            if distance > HAND_TRACK_MAX_X_DELTA:
                self._debounce_states.append({
                    "candidate": None,
                    "count": 0,
                    "stable": "UNKNOWN",
                    "release_count": 0,
                    "miss_count": 0,
                    "last_x": item["x"],
                })
                state_index = len(self._debounce_states) - 1
            matched_states.add(state_index)
            state = self._debounce_states[state_index]
            state["last_x"] = item["x"]
            state["miss_count"] = 0
            item_states.append(state)

        self._last_hand_count = len(items)
        for state_index, state in enumerate(self._debounce_states):
            if state_index not in matched_states:
                state["candidate"] = None
                state["count"] = 0
                state["miss_count"] += 1
                if state["stable"] != "UNKNOWN":
                    state["release_count"] += 1
                if state["release_count"] >= RELEASE_GRACE_FRAME:
                    state["stable"] = "UNKNOWN"

        for item, state in zip(items, item_states):
            candidate = item["candidate_code"]
            if candidate == "UNKNOWN":
                state["candidate"] = None
                state["count"] = 0
            elif candidate == state["candidate"]:
                state["count"] += 1
            else:
                state["candidate"] = candidate
                state["count"] = 1
            if candidate == state["stable"]:
                state["release_count"] = 0
            elif state["stable"] != "UNKNOWN":
                state["release_count"] += 1
                if state["release_count"] >= RELEASE_GRACE_FRAME:
                    state["stable"] = "UNKNOWN"
            required_frames = (
                DEPTH_GESTURE_DEBOUNCE_FRAME
                if candidate in ("NUMBER_7", "NUMBER_9")
                else DEBOUNCE_FRAME
            )
            if state["count"] >= required_frames:
                state["stable"] = candidate
                state["release_count"] = 0

            item["candidate"] = candidate
            item["debounce_count"] = state["count"]
            item["debounce_required"] = required_frames
            item["code"] = state["stable"]
            if state["stable"] != "UNKNOWN":
                item["label"] = self.LABELS.get(state["stable"], state["stable"])
            elif candidate == "UNKNOWN":
                item["label"] = "未识别手势"
            else:
                item["label"] = f"识别中 {item['candidate_label']}"
        self._last_stable_items = [
            {
                "label": item["label"],
                "code": item["code"],
                "hand": item.get("hand", item_index + 1),
                "x": item.get("x", 0.5),
            }
            for item_index, item in enumerate(items)
            if item["code"] != "UNKNOWN"
        ]
        self._debounce_states = [
            state for state in self._debounce_states
            if state["miss_count"] < NO_HAND_GRACE_FRAME
            or state["stable"] != "UNKNOWN"
        ]
        return items

    @staticmethod
    def _format_debug_checks(checks):
        return " ".join(
            f"{name}={'命中' if matched else '未命中'}"
            for name, matched in checks.items()
        )

    def _draw_debug_overlay(self, frame, items):
        h, w = frame.shape[:2]
        finger_names = ("食", "中", "无", "小")
        for item in items:
            lm = item["landmarks"]
            debug = item["debug"]
            wrist_x = int(lm[0].x * w)
            wrist_y = int(lm[0].y * h)
            x = max(8, min(w - 300, wrist_x - 20))
            y = max(22, wrist_y - 125)
            finger_state = " ".join(
                f"{name}:{'直' if straight else '弯'}"
                for name, straight in zip(finger_names, debug["fingers"])
            )
            lines = (
                f"{item['label']} 候选:{item['candidate_label']} "
                f"{item['debounce_count']}/{item['debounce_required']}",
                f"手指 {finger_state} 拇指:{'直' if debug['thumb_extended'] else '弯'}",
                f"拇食距:{debug['thumb_index_distance']:.3f} "
                f"掌心洞:{debug['hole_ratio']:.3f}",
                f"掌面法线对齐:{debug['palm_normal_alignment']:.2f} "
                f"前伸 食/中/无/小:{debug['forward_ratios']['index']:.2f}/"
                f"{debug['forward_ratios']['middle']:.2f}/"
                f"{debug['forward_ratios']['ring']:.2f}/"
                f"{debug['forward_ratios']['pinky']:.2f}",
                f"三指横/3D距:{debug['triple_lateral_spread']:.2f}/"
                f"{debug['triple_3d_spread']:.2f} "
                f"拇指横:{debug['thumb_lateral_ratio']:.2f}",
                f"中无小掌距:{debug['tip_palm_distances']['middle']:.2f}/"
                f"{debug['tip_palm_distances']['ring']:.2f}/"
                f"{debug['tip_palm_distances']['pinky']:.2f}",
                f"交叉:{'是' if debug['cross'] else '否'} "
                f"交叉角sin:{debug['cross_sine']:.2f}",
                f"洞面积:{debug['hole_area']:.1f}/{debug['palm_area']:.1f}",
            )
            for line_index, text in enumerate(lines):
                cv2.putText(
                    frame, text, (x, y + line_index * 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                    (0, 255, 255), 1, cv2.LINE_AA
                )
            if DEBUG_GESTURE_LOG:
                angles = ",".join(
                    f"{pip:.0f}/{dip:.0f}" for pip, dip in debug["finger_angles"]
                )
                print(
                    f"[GestureDebug] hand={item['hand']} "
                    f"candidate={item['candidate_label']} "
                    f"debounce={item['debounce_count']}/{item['debounce_required']} "
                    f"fingers={finger_state} "
                    f"thumb_index={debug['thumb_index_distance']:.4f} "
                    f"ring_ratio={debug['thumb_index_ratio']:.3f} "
                    f"forward={debug['forward_ratios']} "
                    f"camera_z={debug['camera_z_ratios']} "
                    f"palm_normal={debug['palm_normal_alignment']:.3f} "
                    f"tip_palm={debug['tip_palm_distances']} "
                    f"triple_3d={debug['triple_3d_spread']:.3f} "
                    f"seven_lateral={debug['triple_lateral_spread']:.3f} "
                    f"thumb_lateral={debug['thumb_lateral_ratio']:.3f} "
                    f"hole_ratio={debug['hole_ratio']:.4f} "
                    f"cross={debug['cross']} cross_sine={debug['cross_sine']:.3f} "
                    f"joint_angles={angles} "
                    f"core_angles={debug.get('core_shape', {}).get('angles', {})} "
                    f"core_extended={debug.get('core_shape', {}).get('finger_extended', {})} "
                    f"core_tip_palm={debug.get('core_shape', {}).get('tip_palm', {})} "
                    f"core_tip_dist={debug.get('core_shape', {}).get('triple_tip_distances', {})} "
                    f"core_thumb={debug.get('core_shape', {}).get('thumb_extended', None)} "
                    f"checks[{self._format_debug_checks(debug['checks'])}]",
                    flush=True,
                )

    def process(self, frame):
        self._pose_frame_index += 1
        self._active_process_frame = self._pose_frame_index
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp = max(time.monotonic_ns() // 1_000_000, self._last_timestamp_ms+1)
        self._last_timestamp_ms = timestamp
        result = self.hands.detect_for_video(image, timestamp)
        items = []
        world_hands = result.hand_world_landmarks or []
        for i, lm in enumerate(result.hand_landmarks or []):
            self.mp_draw.draw_landmarks(
                frame, lm, self.vision.HandLandmarksConnections.HAND_CONNECTIONS
            )
            world = world_hands[i] if i < len(world_hands) else None
            label, code, debug = self._classify(lm, world, frame.shape[:2])
            items.append({
                "label": label,
                "candidate_label": label,
                "candidate_code": code,
                "code": "UNKNOWN",
                "hand": i + 1,
                "x": lm[0].x,
                "landmarks": lm,
                "debug": debug,
            })
        self._active_process_frame = None
        items.sort(key=lambda item: item["x"])
        for i, item in enumerate(items, 1):
            item["hand"] = i
        if items:
            items = self._debounce_items(items)
            self._draw_debug_overlay(frame, items)
        else:
            self._lost_frame_count += 1
            for state in self._debounce_states:
                state["candidate"] = None
                state["count"] = 0
                if state["stable"] != "UNKNOWN":
                    state["release_count"] += 1
                if state["release_count"] >= RELEASE_GRACE_FRAME:
                    state["stable"] = "UNKNOWN"
            if self._lost_frame_count > NO_HAND_GRACE_FRAME:
                self._debounce_states.clear()
                self._last_hand_count = 0
                self._last_stable_items = []
            elif self._last_stable_items:
                items = [dict(item) for item in self._last_stable_items]
        return frame, items, len(items)

    def close(self):
        self.hands.close()
