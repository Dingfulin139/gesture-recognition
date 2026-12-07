import math
import unittest

from gesture_app.gui import GestureApp
from gesture_app.recognizer import DEPTH_GESTURE_DEBOUNCE_FRAME, HandGestureRecognizer


def classify_rps(code):
    return GestureApp._rps_type(code)


def decide_winner(left, right):
    return GestureApp._rps_winner(left, right)


class Value:
    def __init__(self):
        self.value = None

    def set(self, value):
        self.value = value


class Button:
    def __init__(self):
        self.visible = False

    def winfo_manager(self):
        return "pack" if self.visible else ""

    def pack(self, **_kwargs):
        self.visible = True

    def pack_forget(self):
        self.visible = False


class ModeHarness:
    _rps_type = staticmethod(classify_rps)
    _rps_winner = staticmethod(decide_winner)
    _stable_mode_signature = GestureApp._stable_mode_signature
    _update_rps = GestureApp._update_rps
    _update_calculator = GestureApp._update_calculator
    _set_mode = GestureApp._set_mode
    _edit_calculator_first = GestureApp._edit_calculator_first
    _confirm_calculator_second = GestureApp._confirm_calculator_second
    _retry_calculator_second = GestureApp._retry_calculator_second


def mode_harness():
    app = ModeHarness()
    app.mode_candidate = None
    app.mode_candidate_count = 0
    app.mode_result_var = Value()
    app.mode_detail_var = Value()
    app.result_var = Value()
    app.status_var = Value()
    app.edit_first_button = Button()
    app.confirm_second_button = Button()
    app.retry_second_button = Button()
    app.mode = "calculator"
    return app


class Landmark:
    def __init__(self, x, y, z=0.0):
        self.x = x
        self.y = y
        self.z = z


class GestureModeTests(unittest.TestCase):
    def _classify_with_metrics(self, metrics):
        recognizer = HandGestureRecognizer.__new__(HandGestureRecognizer)
        defaults = {
            "fingers": [False, False, False, False],
            "curled": [True, True, True, True],
            "finger_angles": [(100, 100)] * 4,
            "thumb_extended": False,
            "thumb_curled": True,
            "thumb_up": False,
            "thumb_angle": 100,
            "thumb_index_distance": 0.1,
            "thumb_index_ratio": 0.1,
            "forward_ratios": {
                "thumb": 0.0, "index": 0.0, "middle": 0.0,
                "ring": 0.0, "pinky": 0.0,
            },
            "camera_z_ratios": {},
            "triple_lateral_spread": 0.1,
            "triple_3d_spread": 0.2,
            "thumb_lateral_ratio": 0.1,
            "tip_palm_distances": {
                "thumb": 0.5, "index": 1.5, "middle": 1.0,
                "ring": 1.0, "pinky": 1.0,
            },
            "palm_normal_alignment": 1.0,
            "hole_ratio": 0.0,
            "cross": False,
            "cross_sine": 0.0,
            "all_curled": True,
            "all_five_curled": True,
            "fingertip_distances": [0.1, 0.1, 0.1],
            "open_hand_spread": False,
            "index_up": False,
            "middle_up": False,
            "palm_scale": 1.0,
            "palm_valid": True,
            "hole_area": 0.0,
            "palm_area": 10.0,
        }
        defaults.update(metrics)
        recognizer._gesture_metrics = lambda *_args: defaults
        points = [Landmark(0, 0) for _ in range(21)]
        return recognizer._classify(points)

    def test_rps_uses_screen_left_and_right_and_reports_winner(self):
        app = mode_harness()
        hands = [
            {"code": "PEACE", "hand": 1, "x": 0.8},
            {"code": "FIST", "hand": 2, "x": 0.2},
        ]

        for _ in range(4):
            app._update_rps(hands)

        self.assertEqual(app.mode_result_var.value, "左方：石头　｜　右方：剪刀")
        self.assertEqual(app.mode_detail_var.value, "结果：左玩家胜")

    def test_calculator_reports_division_by_zero(self):
        app = mode_harness()
        app.calc_phase = "second"
        app.calc_first = 7
        app.calc_operator = "/"
        app.calc_expression = ""
        app.mode_candidate = ("number", 0)
        app.mode_candidate_count = 3

        app._update_calculator([{"code": "NUMBER_0"}])

        self.assertEqual(app.calc_second, 0)
        self.assertEqual(app.calc_phase, "second_confirm")
        app._confirm_calculator_second()
        self.assertEqual(app.calc_result, "错误：0不能当除数")
        self.assertEqual(app.calc_expression, "7 / 0 =")
        self.assertEqual(app.calc_phase, "result")

    def test_calculator_second_number_can_be_retried_before_confirmation(self):
        app = mode_harness()
        app.calc_phase = "second_confirm"
        app.calc_first = 8
        app.calc_operator = "+"
        app.calc_second = 3
        app._retry_calculator_second()

        self.assertEqual(app.calc_phase, "second")
        self.assertIsNone(app.calc_second)
        self.assertFalse(app.confirm_second_button.visible)
        self.assertFalse(app.retry_second_button.visible)

    def test_calculator_accepts_scissors_as_number_two(self):
        app = mode_harness()
        app.calc_phase = "first"
        app.calc_first = None
        app.calc_operator = None
        app.calc_second = None
        app.calc_result = None
        app.calc_expression = ""
        app.mode_candidate = ("number", 2)
        app.mode_candidate_count = 3

        app._update_calculator([{"code": "PEACE"}])

        self.assertEqual(app.calc_first, 2)
        self.assertEqual(app.calc_phase, "operator")

    def test_calculator_can_correct_the_first_number_before_operator(self):
        app = mode_harness()
        app.mode = "calculator"
        app.calc_phase = "operator"
        app.calc_first = 2
        app.calc_operator = None
        app.mode_candidate = ("number", 5)
        app.mode_candidate_count = 2

        app._update_calculator([{"code": "NUMBER_5"}])

        self.assertEqual(app.calc_first, 5)
        self.assertEqual(app.mode_result_var.value, "5 ?")

    def test_calculator_edit_button_restarts_first_operand_entry(self):
        app = mode_harness()
        app.mode = "calculator"
        app.calc_phase = "result"
        app.calc_first = 4
        app.calc_operator = "+"
        app.calc_second = 5
        app.calc_result = 9
        app.calc_expression = "4 + 5 ="
        app.edit_first_button.pack()

        app._edit_calculator_first()

        self.assertEqual(app.calc_phase, "first")
        self.assertIsNone(app.calc_first)
        self.assertIsNone(app.calc_result)
        self.assertFalse(app.edit_first_button.visible)

    def test_normal_mode_resets_the_selected_interactive_mode(self):
        app = mode_harness()
        app.mode = "calculator"
        app.running = True
        app.last_gesture_signature = ("FIST",)
        app.calc_phase = "result"
        app.calc_first = 4
        app.calc_operator = "+"
        app.calc_second = 5
        app.calc_result = 9
        app.calc_expression = "4 + 5 ="

        app._set_mode("normal")

        self.assertEqual(app.mode, "normal")
        self.assertEqual(app.calc_phase, "first")
        self.assertIsNone(app.calc_result)
        self.assertIsNone(app.last_gesture_signature)
        self.assertEqual(app.mode_result_var.value, "普通识别模式")

    def test_finger_extension_is_invariant_to_mirroring_and_rotation(self):
        points = [Landmark(0, 0) for _ in range(21)]
        fingers = ((5, 6, 7, 8), (9, 10, 11, 12),
                   (13, 14, 15, 16), (17, 18, 19, 20))
        for mcp, pip, dip, tip in fingers:
            for index, point in zip(
                (mcp, pip, dip, tip),
                (Landmark(0, 0), Landmark(0, 1),
                 Landmark(0, 2), Landmark(0, 3)),
            ):
                points[index] = point

        self.assertEqual(
            HandGestureRecognizer._finger_states(points)[0],
            [True, True, True, True],
        )
        mirrored_and_rotated = [
            Landmark(-point.y, point.x, point.z) for point in points
        ]
        self.assertEqual(
            HandGestureRecognizer._finger_states(mirrored_and_rotated)[0],
            [True, True, True, True],
        )

        mcp, pip, dip, tip = fingers[0]
        points[pip] = Landmark(1, 0)
        points[dip] = Landmark(1, 1)
        points[tip] = Landmark(0, 1)
        self.assertEqual(
            HandGestureRecognizer._finger_states(points)[0],
            [False, True, True, True],
        )

    def test_strict_segment_crossing_excludes_a_v_shape(self):
        crossed, _ = HandGestureRecognizer._segments_intersect(
            (0.0, 0.0), (1.0, 1.0), (0.0, 1.0), (1.0, 0.0)
        )
        separated_v, _ = HandGestureRecognizer._segments_intersect(
            (0.0, 0.0), (0.4, 1.0), (0.6, 1.0), (1.0, 0.0)
        )

        self.assertTrue(crossed)
        self.assertFalse(separated_v)

    def test_classifier_priority_is_ok_first_and_evaluates_every_rule(self):
        recognizer = HandGestureRecognizer.__new__(HandGestureRecognizer)
        recognizer._gesture_metrics = lambda *_args: {
            "fingers": [True, True, True, True],
            "curled": [True, True, True, True],
            "finger_angles": [(170, 170)] * 4,
            "thumb_extended": True,
            "thumb_curled": True,
            "thumb_up": True,
            "thumb_angle": 170,
            "thumb_index_distance": 0.1,
            "thumb_index_ratio": 0.1,
            "hole_ratio": 0.05,
            "cross": True,
            "cross_sine": 0.5,
            "all_curled": True,
            "all_five_curled": True,
            "fingertip_distances": [0.1, 0.1, 0.1],
            "open_hand_spread": True,
            "index_up": True,
            "middle_up": True,
            "palm_scale": 1.0,
            "palm_valid": True,
            "hole_area": 1.0,
            "palm_area": 20.0,
        }
        points = [Landmark(0, 0) for _ in range(21)]

        label, code, diagnostics = recognizer._classify(points)

        self.assertEqual((label, code), ("OK 手势", "OK"))
        self.assertGreaterEqual(len(diagnostics["checks"]), 15)
        self.assertTrue(diagnostics["checks"]["NUMBER_10"])

    def test_loose_finger_patterns_for_five_seven_and_nine_are_reachable(self):
        base = {
            "fingers": [False, False, False, False],
            "curled": [True, True, True, True],
            "finger_angles": [(100, 100)] * 4,
            "thumb_extended": False,
            "thumb_curled": True,
            "thumb_up": False,
            "thumb_angle": 100,
            "thumb_index_distance": 0.1,
            "thumb_index_ratio": 0.1,
            "forward_ratios": {
                "thumb": 0.0, "index": 0.0, "middle": 0.0,
                "ring": 0.0, "pinky": 0.0,
            },
            "camera_z_ratios": {},
            "triple_lateral_spread": 0.1,
            "triple_3d_spread": 0.2,
            "thumb_lateral_ratio": 0.1,
            "tip_palm_distances": {
                "thumb": 0.5, "index": 1.5, "middle": 1.0,
                "ring": 1.0, "pinky": 1.0,
            },
            "palm_normal_alignment": 1.0,
            "hole_ratio": 0.0,
            "cross": False,
            "cross_sine": 0.0,
            "all_curled": True,
            "all_five_curled": True,
            "fingertip_distances": [0.1, 0.1, 0.1],
            "open_hand_spread": False,
            "index_up": True,
            "middle_up": True,
            "palm_scale": 1.0,
            "palm_valid": True,
            "hole_area": 0.0,
            "palm_area": 10.0,
        }

        five = dict(
            base,
            fingers=[True, True, True, True],
            curled=[False, False, False, False],
            thumb_extended=True,
            thumb_curled=False,
            open_hand_spread=True,
            all_curled=False,
            all_five_curled=False,
        )
        seven = dict(
            base,
            fingers=[True, True, True, False],
            curled=[False, False, False, True],
            forward_ratios={
                "thumb": 0.0, "index": 0.40, "middle": 0.38,
                "ring": 0.36, "pinky": 0.05,
            },
            triple_lateral_spread=0.25,
            thumb_lateral_ratio=0.20,
            all_curled=False,
            all_five_curled=False,
        )
        nine = dict(
            base,
            fingers=[True, False, False, False],
            curled=[False, True, True, True],
            thumb_extended=True,
            thumb_curled=False,
            forward_ratios={
                "thumb": 0.05, "index": 0.40, "middle": -0.05,
                "ring": -0.04, "pinky": -0.03,
            },
            thumb_lateral_ratio=0.65,
            all_curled=True,
            all_five_curled=False,
        )

        self.assertEqual(self._classify_with_metrics(five)[:2],
                         ("张开手掌 / 数字 5", "NUMBER_5"))
        self.assertEqual(self._classify_with_metrics(seven)[:2],
                         ("数字 7", "NUMBER_7"))
        self.assertEqual(self._classify_with_metrics(nine)[:2],
                         ("数字 9", "NUMBER_9"))

    def test_seven_and_nine_require_distinct_forward_and_thumb_geometry(self):
        seven = {
            "fingers": [True, True, True, False],
            "curled": [False, False, False, True],
            "thumb_extended": False,
            "thumb_curled": True,
            "thumb_up": False,
            "thumb_index_ratio": 0.8,
            "all_curled": False,
            "all_five_curled": False,
            "forward_ratios": {
                "thumb": 0.02, "index": 0.38, "middle": 0.36,
                "ring": 0.35, "pinky": 0.04,
            },
            "triple_lateral_spread": 0.24,
            "thumb_lateral_ratio": 0.18,
        }
        nine = dict(
            seven,
            fingers=[True, False, False, False],
            curled=[False, True, True, True],
            thumb_extended=True,
            thumb_curled=False,
            thumb_index_ratio=0.8,
            forward_ratios={
                "thumb": 1.2, "index": 0.39, "middle": -0.05,
                "ring": -0.04, "pinky": -0.03,
            },
            thumb_lateral_ratio=0.62,
        )

        self.assertEqual(self._classify_with_metrics(seven)[1], "NUMBER_7")
        # 9 requires all three non-target fingertips to remain behind the palm plane.
        self.assertEqual(self._classify_with_metrics(nine)[1], "NUMBER_9")
        self.assertEqual(
            self._classify_with_metrics(dict(
                nine,
                forward_ratios=dict(nine["forward_ratios"], middle=0.001),
            ))[1],
            "UNKNOWN",
        )
        # The thumb's z value is diagnostic only; its horizontal spread decides 9.
        self.assertEqual(
            self._classify_with_metrics(dict(
                nine,
                forward_ratios=dict(nine["forward_ratios"], thumb=1.2),
            ))[1],
            "NUMBER_9",
        )

        seven_thumb_splayed = dict(seven, thumb_lateral_ratio=0.75)
        self.assertEqual(self._classify_with_metrics(seven_thumb_splayed)[1], "UNKNOWN")

        seven_middle_forward_missing = dict(
            seven,
            forward_ratios=dict(seven["forward_ratios"], middle=0.12),
        )
        self.assertEqual(
            self._classify_with_metrics(seven_middle_forward_missing)[1],
            "UNKNOWN",
        )

    def test_forward_poke_metrics_use_camera_depth_and_palm_lateral_axis(self):
        points = [Landmark(0.0, 0.0, 0.0) for _ in range(21)]
        points[0] = Landmark(0.0, -1.0, 0.0)
        points[9] = Landmark(0.0, 0.0, 0.0)
        points[5] = Landmark(-0.5, 0.0, 0.0)
        points[17] = Landmark(0.5, 0.0, 0.0)
        points[2] = Landmark(0.0, 0.0, 0.0)
        points[4] = Landmark(0.6, 0.0, 0.0)
        points[8] = Landmark(-0.1, 0.0, -0.4)
        points[12] = Landmark(0.0, 0.0, -0.35)
        points[16] = Landmark(0.1, 0.0, -0.32)

        metrics = HandGestureRecognizer._forward_poke_metrics(
            points, (0.0, 0.0, 0.0), 1.0
        )

        self.assertAlmostEqual(metrics["forward_ratios"]["index"], 0.4)
        self.assertAlmostEqual(metrics["forward_ratios"]["middle"], 0.35)
        self.assertAlmostEqual(metrics["triple_lateral_spread"], 0.2)
        self.assertAlmostEqual(
            metrics["triple_3d_spread"], math.sqrt(0.2 ** 2 + 0.08 ** 2)
        )
        self.assertAlmostEqual(metrics["thumb_lateral_ratio"], 0.6)
        self.assertAlmostEqual(metrics["palm_normal_alignment"], 1.0)

    def test_forward_metrics_are_rotation_normalized_and_ignore_depth_spikes(self):
        points = [Landmark(0.0, 0.0, 0.0) for _ in range(21)]
        points[0] = Landmark(0.0, -1.0, 0.0)
        points[9] = Landmark(0.0, 0.0, 0.0)
        points[5] = Landmark(-0.5, 0.0, 0.0)
        points[17] = Landmark(0.5, 0.0, 0.0)
        points[8] = Landmark(-0.1, 0.0, -0.4)
        points[12] = Landmark(0.0, 0.0, -0.35)
        points[16] = Landmark(0.1, 0.0, -0.32)
        baseline = HandGestureRecognizer._forward_poke_metrics(
            points, (0.0, 0.0, 0.0), 1.0
        )

        angle = math.radians(35.0)
        rotated = [
            Landmark(
                point.x * math.cos(angle) + point.z * math.sin(angle),
                point.y,
                -point.x * math.sin(angle) + point.z * math.cos(angle),
            )
            for point in points
        ]
        rotated_metrics = HandGestureRecognizer._forward_poke_metrics(
            rotated, (0.0, 0.0, 0.0), 1.0
        )
        self.assertAlmostEqual(
            rotated_metrics["forward_ratios"]["index"],
            baseline["forward_ratios"]["index"],
        )

        recognizer = HandGestureRecognizer.__new__(HandGestureRecognizer)
        recognizer._pose_frame_index = 0
        recognizer._pose_depth_histories = []
        samples = []
        for value in (0.38, 1.4, 0.36):
            recognizer._pose_frame_index += 1
            diagnostics = {
                "forward_ratios": {
                    "thumb": 0.0, "index": value, "middle": -0.1,
                    "ring": -0.1, "pinky": -0.1,
                },
                "triple_lateral_spread": 0.2,
                "triple_3d_spread": 0.3,
                "thumb_lateral_ratio": 0.6,
                "tip_palm_distances": {
                    "thumb": 0.5, "index": 1.5, "middle": 1.0,
                    "ring": 1.0, "pinky": 1.0,
                },
                "palm_normal_alignment": 1.0,
            }
            samples.append(
                recognizer._smooth_depth_metrics(diagnostics, 0.5)
            )
        self.assertAlmostEqual(samples[-1]["forward_ratios"]["index"], 0.38)

    def test_degenerate_landmarks_are_not_classified_as_a_fist(self):
        recognizer = HandGestureRecognizer.__new__(HandGestureRecognizer)
        points = [Landmark(0, 0) for _ in range(21)]

        label, code, _ = recognizer._classify(points)

        self.assertEqual((label, code), ("未识别手势", "UNKNOWN"))

    def test_debounce_hides_one_frame_gesture_until_threshold(self):
        recognizer = HandGestureRecognizer.__new__(HandGestureRecognizer)
        recognizer._last_hand_count = None
        recognizer._debounce_states = []
        item = {
            "candidate_code": "FIST",
            "candidate_label": "握拳",
            "label": "握拳",
            "hand": 1,
            "x": 0.5,
        }

        first_frame = recognizer._debounce_items([dict(item)])[0]
        self.assertEqual(first_frame["code"], "UNKNOWN")
        self.assertEqual(first_frame["debounce_count"], 1)

        for _ in range(3):
            output = recognizer._debounce_items([dict(item)])[0]
        self.assertEqual(output["code"], "UNKNOWN")

        confirmed = recognizer._debounce_items([dict(item)])[0]
        self.assertEqual(confirmed["code"], "FIST")
        self.assertEqual(confirmed["debounce_count"], 5)

    def test_depth_gestures_require_seven_consecutive_frames(self):
        recognizer = HandGestureRecognizer.__new__(HandGestureRecognizer)
        recognizer._last_hand_count = None
        recognizer._debounce_states = []
        item = {
            "candidate_code": "NUMBER_7",
            "candidate_label": "数字 7",
            "label": "数字 7",
            "hand": 1,
            "x": 0.5,
        }

        for _ in range(DEPTH_GESTURE_DEBOUNCE_FRAME - 1):
            output = recognizer._debounce_items([dict(item)])[0]
            self.assertEqual(output["code"], "UNKNOWN")
        output = recognizer._debounce_items([dict(item)])[0]
        self.assertEqual(output["code"], "NUMBER_7")
        self.assertEqual(output["debounce_required"], DEPTH_GESTURE_DEBOUNCE_FRAME)

    def test_confirmed_gesture_survives_brief_unknown_frames(self):
        recognizer = HandGestureRecognizer.__new__(HandGestureRecognizer)
        recognizer._last_hand_count = None
        recognizer._debounce_states = []
        item = {
            "candidate_code": "FIST",
            "candidate_label": "握拳",
            "label": "握拳",
            "hand": 1,
            "x": 0.5,
        }
        for _ in range(5):
            output = recognizer._debounce_items([dict(item)])[0]
        self.assertEqual(output["code"], "FIST")

        missing = dict(item, candidate_code="UNKNOWN", candidate_label="未识别手势")
        for _ in range(3):
            output = recognizer._debounce_items([dict(missing)])[0]
        self.assertEqual(output["code"], "FIST")
        self.assertEqual(output["label"], "握拳")
        for _ in range(9):
            output = recognizer._debounce_items([dict(missing)])[0]
        self.assertEqual(output["code"], "UNKNOWN")

    def test_hand_count_change_keeps_the_visible_hands_stable_state(self):
        recognizer = HandGestureRecognizer.__new__(HandGestureRecognizer)
        recognizer._last_hand_count = None
        recognizer._debounce_states = []
        recognizer._lost_frame_count = 0
        recognizer._last_stable_items = []

        pair = [
            {"candidate_code": "FIST", "candidate_label": "握拳", "label": "", "x": 0.25, "hand": 1},
            {"candidate_code": "PEACE", "candidate_label": "剪刀", "label": "", "x": 0.75, "hand": 2},
        ]
        for _ in range(5):
            output = recognizer._debounce_items([dict(item) for item in pair])
        self.assertEqual([item["code"] for item in output], ["FIST", "PEACE"])

        remaining = recognizer._debounce_items([dict(pair[1])])
        self.assertEqual(remaining[0]["code"], "PEACE")


if __name__ == "__main__":
    unittest.main()
