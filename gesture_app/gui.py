"""Tkinter 图形界面。"""
import csv
import queue
import threading
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox, filedialog

import cv2
from PIL import Image, ImageTk

from .camera import CameraWorker


class GestureApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("MediaPipe 智能手势识别系统")
        screen_width = self.winfo_screenwidth()
        screen_height = self.winfo_screenheight()
        width = min(1280, max(640, screen_width - 40))
        height = min(840, max(480, screen_height - 80))
        self.window_width = width
        self.geometry(
            f"{width}x{height}+{max(0, (screen_width - width) // 2)}"
            f"+{max(0, (screen_height - height) // 2)}"
        )
        self.minsize(min(900, width), min(650, height))
        self.configure(bg="#eef2f7")

        self.events = queue.Queue()
        self.camera = None
        self.running = False
        self.last_frame = None
        self.last_gesture_signature = None
        self.gesture_counts = {}
        self.history = []
        self.start_time = None
        self.mode = "normal"
        self.mode_candidate = None
        self.mode_candidate_count = 0
        self.calc_phase = "first"
        self.calc_first = None
        self.calc_operator = None
        self.calc_second = None
        self.calc_result = None
        self.calc_expression = ""
        self._build_style()
        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.after(30, self._poll_events)
        self.bind("<KeyPress-a>", lambda event: self._press_operator("a"))
        self.bind("<KeyPress-s>", lambda event: self._press_operator("s"))
        self.bind("<KeyPress-t>", lambda event: self._press_operator("t"))
        self.bind("<KeyPress-d>", lambda event: self._press_operator("d"))
        self.bind("<KeyPress-r>", lambda event: self._reset_current_mode())
        self.bind("<Return>", lambda event: self._confirm_calculator_second())

    def _build_style(self):
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TFrame", background="#eef2f7")
        style.configure("Panel.TFrame", background="white")
        style.configure("Title.TLabel", background="#eef2f7",
                        foreground="#172554", font=("Microsoft YaHei", 20, "bold"))
        style.configure("Sub.TLabel", background="#eef2f7",
                        foreground="#64748b", font=("Microsoft YaHei", 10))
        style.configure("PanelTitle.TLabel", background="white",
                        foreground="#1e293b", font=("Microsoft YaHei", 12, "bold"))
        style.configure("Metric.TLabel", background="white",
                        foreground="#2563eb", font=("Microsoft YaHei", 20, "bold"))
        style.configure("TButton", font=("Microsoft YaHei", 10), padding=8)
        style.configure("Primary.TButton", background="#2563eb",
                        foreground="white", padding=9)
        style.map("Primary.TButton", background=[("active", "#1d4ed8")])

    def _build_ui(self):
        header = ttk.Frame(self, padding=(22, 18, 22, 8))
        header.pack(fill="x")
        ttk.Label(header, text="智能手势识别系统", style="Title.TLabel").pack(anchor="w")
        ttk.Label(
            header, text="基于 Python + OpenCV + MediaPipe Tasks Vision 的实时视觉交互应用",
            style="Sub.TLabel"
        ).pack(anchor="w", pady=(4, 0))

        body = ttk.Frame(self, padding=(18, 10, 18, 18))
        body.pack(fill="both", expand=True)

        left = ttk.Frame(body, style="Panel.TFrame", padding=12)
        left.pack(side="left", fill="both", expand=True, padx=(0, 10))
        ttk.Label(left, text="实时摄像头画面", style="PanelTitle.TLabel").pack(anchor="w")

        # 独立控制栏固定放在视频画面上方，避免窗口缩放时按钮被画面挤压或覆盖。
        controls = ttk.Frame(left, style="Panel.TFrame")
        controls.pack(fill="x", pady=(10, 0))
        self.start_btn = ttk.Button(
            controls, text="打开摄像头", style="Primary.TButton",
            command=self.start_camera
        )
        self.start_btn.pack(side="left", padx=(0, 8))
        self.stop_btn = ttk.Button(
            controls, text="关闭摄像头", command=self.stop_camera, state="disabled"
        )
        self.stop_btn.pack(side="left", padx=(0, 8))
        ttk.Button(controls, text="导出识别记录", command=self.export_csv).pack(side="left")
        ttk.Button(
            controls, text="普通模式", command=lambda: self._set_mode("normal")
        ).pack(side="left", padx=(8, 0))
        ttk.Button(
            controls, text="石头剪刀布", command=lambda: self._set_mode("rps")
        ).pack(side="left", padx=(8, 0))
        ttk.Button(
            controls, text="加减乘除", command=lambda: self._set_mode("calculator")
        ).pack(side="left", padx=(8, 0))

        self.mode_panel = tk.Frame(left, bg="#eff6ff", padx=12, pady=8)
        self.mode_panel.pack(fill="x", pady=(8, 0))
        self.mode_result_var = tk.StringVar(value="普通识别模式")
        self.mode_detail_var = tk.StringVar(value="先打开摄像头，再选择识别模式")
        tk.Label(
            self.mode_panel, textvariable=self.mode_result_var,
            bg="#eff6ff", fg="#1e3a8a", font=("Microsoft YaHei", 13, "bold")
        ).pack(anchor="w")
        tk.Label(
            self.mode_panel, textvariable=self.mode_detail_var,
            bg="#eff6ff", fg="#334155", font=("Microsoft YaHei", 11),
            justify="left"
        ).pack(anchor="w", pady=(3, 0))
        self.edit_first_button = ttk.Button(
            self.mode_panel, text="修改第一个数",
            command=self._edit_calculator_first
        )
        self.confirm_second_button = ttk.Button(
            self.mode_panel, text="确认第二个数",
            command=self._confirm_calculator_second
        )
        self.retry_second_button = ttk.Button(
            self.mode_panel, text="重新识别第二个数",
            command=self._retry_calculator_second
        )

        # 视频区域独立占用剩余空间，按钮栏不会覆盖中央画面及识别标注。
        self.video_label = tk.Label(
            left, text="点击上方“打开摄像头”开始识别",
            bg="#0f172a", fg="white", font=("Microsoft YaHei", 14),
            width=1, height=1
        )
        self.video_label.pack(fill="both", expand=True, pady=(10, 0))

        right_width = max(260, min(320, int(self.window_width * 0.27)))
        right = ttk.Frame(
            body, style="Panel.TFrame", padding=14, width=right_width
        )
        right.pack(side="right", fill="y")
        right.pack_propagate(False)

        ttk.Label(right, text="识别结果", style="PanelTitle.TLabel").pack(anchor="w")
        self.result_var = tk.StringVar(value="等待识别")
        ttk.Label(right, textvariable=self.result_var, style="Metric.TLabel",
                  wraplength=right_width - 35).pack(anchor="w", pady=(12, 18))

        ttk.Label(right, text="检测到的手", style="PanelTitle.TLabel").pack(anchor="w")
        self.hands_var = tk.StringVar(value="0")
        ttk.Label(right, textvariable=self.hands_var, style="Metric.TLabel").pack(
            anchor="w", pady=(5, 16)
        )

        ttk.Separator(right).pack(fill="x", pady=8)
        ttk.Label(right, text="本次识别统计", style="PanelTitle.TLabel").pack(anchor="w")
        self.total_var = tk.StringVar(value="识别事件：0")
        ttk.Label(right, textvariable=self.total_var,
                  background="white", foreground="#334155").pack(anchor="w", pady=5)

        ttk.Separator(right).pack(fill="x", pady=8)
        ttk.Label(right, text="手势说明", style="PanelTitle.TLabel").pack(anchor="w")
        guide = (
            "✋ 张开手掌：五指伸展\n"
            "✊ 握拳：五指收回并拢\n"
            "✌ 数字 2 / 剪刀：食指、中指分开伸展\n"
            "👍 点赞：大拇指向上，四指收拢\n"
            "👌 OK：拇指与食指靠近\n"
            "数字 0：空心环　10：食中指交叉\n"
            "模式键：R 重置当前模式"
        )
        tk.Label(right, text=guide, bg="white", fg="#475569",
                 justify="left", font=("Microsoft YaHei", 10),
                 wraplength=right_width - 35,
                 ).pack(anchor="w", pady=(8, 12))

        self.status_var = tk.StringVar(value="状态：尚未启动")
        ttk.Label(self, textvariable=self.status_var, anchor="w",
                  background="#dbeafe", foreground="#1e40af",
                  padding=(18, 8)).pack(fill="x", side="bottom")

    def start_camera(self):
        if self.running:
            return
        self.running = True
        self.start_time = datetime.now()
        self.camera = CameraWorker(
            frame_callback=lambda frame, gestures, count:
                self.events.put(("frame", frame, gestures, count)),
            status_callback=lambda msg: self.events.put(("status", msg))
        )
        self.start_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.status_var.set("状态：正在检测摄像头设备，请稍候……")
        self.result_var.set("正在连接摄像头")
        if self.mode == "normal":
            self.mode_detail_var.set("摄像头启动后将显示手势识别结果")
        elif self.mode == "rps":
            self.mode_detail_var.set("摄像头启动后，请左右玩家同时出手")
        else:
            self.mode_detail_var.set("摄像头启动后，请伸出第一个数字")
        if not self.camera.open_camera_on_main():
            self.camera = None
            self.running = False
            self.start_btn.configure(state="normal")
            self.stop_btn.configure(state="disabled")
            return
        self.camera.start()

    def stop_camera(self):
        # 先标记停止，避免事件队列中尚未处理的旧帧重新覆盖黑屏。
        self.running = False
        camera, self.camera = self.camera, None
        if camera:
            camera.stop()
        self.last_frame = None
        self.video_label.configure(
            image="", text="点击上方“打开摄像头”开始识别"
        )
        self.video_label.image = None
        self.hands_var.set("0")
        self.start_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")
        self.status_var.set("状态：摄像头已关闭")

    def _poll_events(self):
        try:
            while True:
                event = self.events.get_nowait()
                if event[0] == "status":
                    msg = event[1]
                    self.status_var.set("状态：" + msg)
                    # 摄像头打开失败时恢复按钮，避免界面一直显示为运行状态。
                    if msg.startswith("ERROR:") or msg == "摄像头已停止":
                        self.running = False
                        self.start_btn.configure(state="normal")
                        self.stop_btn.configure(state="disabled")
                        if msg.startswith("ERROR:"):
                            self.result_var.set("启动失败：" + msg[6:])
                elif event[0] == "frame":
                    # 忽略关闭摄像头前排队的帧，防止黑屏被旧画面覆盖。
                    if self.running:
                        self._show_frame(event[1])
                        self._update_results(event[2], event[3])
        except queue.Empty:
            pass
        self.after(30, self._poll_events)

    def _show_frame(self, frame):
        self.last_frame = frame.copy()
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        image.thumbnail((760, 540))
        photo = ImageTk.PhotoImage(image=image)
        self.video_label.configure(image=photo, text="")
        self.video_label.image = photo

    def _update_results(self, gestures, hand_count):
        self.hands_var.set(str(hand_count))
        if self.mode == "rps":
            self.result_var.set("石头剪刀布模式")
            self._update_rps(gestures)
            return
        if self.mode == "calculator":
            self.result_var.set("加减乘除模式")
            self._update_calculator(gestures)
            return
        if not gestures:
            self.result_var.set("未检测到手部")
            self.mode_result_var.set("普通识别模式")
            self.mode_detail_var.set("请将手放入摄像头画面")
            self.last_gesture_signature = None
            return

        labels = [g["label"] for g in gestures]
        self.result_var.set(" / ".join(labels))
        self.mode_result_var.set("普通识别模式")
        self.mode_detail_var.set(" / ".join(labels))
        signature = tuple(g["code"] for g in gestures)

        # 同一连续手势只记一次；手势发生变化时记录新事件。
        if signature != self.last_gesture_signature:
            now = datetime.now()
            for gesture in gestures:
                label = gesture["label"]
                self.gesture_counts[label] = self.gesture_counts.get(label, 0) + 1
                self.history.append({
                    "time": now.strftime("%Y-%m-%d %H:%M:%S"),
                    "gesture": label,
                    "code": gesture["code"],
                    "hand": gesture["hand"],
                })
            self.last_gesture_signature = signature
            self.total_var.set(f"识别事件：{len(self.history)}")

    def _set_mode(self, mode):
        self.mode = mode
        self.mode_candidate = None
        self.mode_candidate_count = 0
        self.last_gesture_signature = None
        self.edit_first_button.pack_forget()
        self.confirm_second_button.pack_forget()
        self.retry_second_button.pack_forget()
        if mode == "normal":
            self.calc_phase = "first"
            self.calc_first = None
            self.calc_operator = None
            self.calc_second = None
            self.calc_result = None
            self.calc_expression = ""
            self.result_var.set("普通模式：等待识别")
            self.mode_result_var.set("普通识别模式")
            self.mode_detail_var.set(
                "摄像头已启动，可继续进行普通手势识别"
                if self.running else "请先打开摄像头"
            )
            self.status_var.set("状态：普通识别模式")
        elif mode == "rps":
            self.result_var.set("石头剪刀布模式")
            self.mode_result_var.set("石头剪刀布")
            self.mode_detail_var.set("等待左右双方出手：石头（握拳）、剪刀（V）、布（张开手掌）")
            self.status_var.set("状态：石头剪刀布模式")
        else:
            self._reset_calculator()
            self.status_var.set("状态：加减乘除模式")

    def _reset_current_mode(self):
        if self.mode == "rps":
            self._set_mode("rps")
        elif self.mode == "calculator":
            self._reset_calculator()
        else:
            self.mode_candidate = None

    def _reset_calculator(self):
        self.calc_phase = "first"
        self.calc_first = None
        self.calc_operator = None
        self.calc_second = None
        self.calc_result = None
        self.calc_expression = ""
        self.mode_candidate = None
        self.mode_candidate_count = 0
        self.result_var.set("计算器：请伸出第一个数（0～10）")
        self.mode_result_var.set("加减乘除")
        self.mode_detail_var.set("请伸出第一个数（0～10）")
        self.edit_first_button.pack_forget()
        self.confirm_second_button.pack_forget()
        self.retry_second_button.pack_forget()
        self.status_var.set("状态：加减乘除模式")

    def _edit_calculator_first(self):
        if self.mode != "calculator":
            return
        self.calc_phase = "first"
        self.calc_first = None
        self.calc_operator = None
        self.calc_second = None
        self.calc_result = None
        self.calc_expression = ""
        self.mode_candidate = None
        self.mode_candidate_count = 0
        self.mode_result_var.set("加减乘除")
        self.mode_detail_var.set("请重新伸出第一个数（0～10）")
        self.edit_first_button.pack_forget()
        self.confirm_second_button.pack_forget()
        self.retry_second_button.pack_forget()

    def _stable_mode_signature(self, signature):
        if signature == self.mode_candidate:
            self.mode_candidate_count += 1
        else:
            self.mode_candidate = signature
            self.mode_candidate_count = 1
        return self.mode_candidate_count >= 3

    def _update_rps(self, gestures):
        valid = [g for g in gestures if g["code"] in ("FIST", "PEACE", "NUMBER_5")]
        if len(valid) < 2:
            self.mode_result_var.set("石头剪刀布")
            self.mode_detail_var.set(
                f"等待左右双方出手（当前有效手势：{len(valid)}/2）"
            )
            self.mode_candidate = None
            self.mode_candidate_count = 0
            return

        left = sorted(valid, key=lambda g: g.get("x", g["hand"]))[0]
        right = sorted(valid, key=lambda g: g.get("x", g["hand"]))[1]
        left_type = self._rps_type(left["code"])
        right_type = self._rps_type(right["code"])
        signature = (left_type, right_type)
        if not self._stable_mode_signature(signature):
            self.mode_result_var.set("石头剪刀布")
            self.mode_detail_var.set(
                f"识别中：左方 {left_type}　｜　右方 {right_type}"
            )
            return

        winner = self._rps_winner(left_type, right_type)
        self.mode_result_var.set(f"左方：{left_type}　｜　右方：{right_type}")
        self.mode_detail_var.set(f"结果：{winner}")
        self.status_var.set("状态：石头剪刀布模式；按 R 可重新开始")

    @staticmethod
    def _rps_type(code):
        return {
            "FIST": "石头",
            "PEACE": "剪刀",
            "NUMBER_5": "布",
        }.get(code, "未知")

    @staticmethod
    def _rps_winner(left, right):
        if left == right:
            return "平局"
        beats = {"石头": "剪刀", "剪刀": "布", "布": "石头"}
        return "左玩家胜" if beats[left] == right else "右玩家胜"

    def _update_calculator(self, gestures):
        if self.calc_phase == "second_confirm":
            self.mode_result_var.set(
                f"{self.calc_first} {self.calc_operator} {self.calc_second} ?"
            )
            self.mode_detail_var.set(
                f"识别到第二个数：{self.calc_second}。请确认，或重新识别。"
            )
            self.confirm_second_button.pack(side="left", padx=(0, 6), pady=(4, 0))
            self.retry_second_button.pack(side="left", pady=(4, 0))
            return

        if self.calc_first is not None:
            if not self.edit_first_button.winfo_manager():
                self.edit_first_button.pack(anchor="e", pady=(4, 0))
        else:
            self.edit_first_button.pack_forget()
        if self.calc_phase == "result":
            self.mode_result_var.set(self.calc_expression)
            self.mode_detail_var.set(f"计算结果：{self.calc_result}　（按 R 重置）")
            return

        number_codes = {
            f"NUMBER_{n}": n for n in range(11)
        }
        number_gestures = [
            g for g in gestures
            if g["code"] in number_codes or g["code"] in ("FIST", "PEACE")
        ]
        if len(gestures) > 1 or len(number_gestures) != 1:
            target = "第一个数" if self.calc_phase == "first" else "第二个数"
            if self.calc_phase == "second":
                self.mode_result_var.set(
                    f"{self.calc_first} {self.calc_operator} ?"
                )
                instruction = f"请伸出{target}（0～10；剪刀手表示 2，握拳表示 9）"
            elif self.calc_phase == "operator":
                self.mode_result_var.set(f"{self.calc_first} ?")
                instruction = "可换手势修改首数；满意后按 A/S/T/D 选择运算"
            else:
                self.mode_result_var.set("加减乘除")
                instruction = f"请伸出{target}（0～10；剪刀手表示 2，握拳表示 9）"
            if len(gestures) > 1:
                instruction = "请只使用一只手"
            self.mode_detail_var.set(instruction)
            self.mode_candidate = None
            self.mode_candidate_count = 0
            return

        number_gesture = number_gestures[0]
        number = (
            9 if number_gesture["code"] == "FIST"
            else 2 if number_gesture["code"] == "PEACE"
            else number_codes[number_gesture["code"]]
        )
        signature = ("number", number)
        if not self._stable_mode_signature(signature):
            if self.calc_phase == "second":
                expression = f"{self.calc_first} {self.calc_operator} ?"
            elif self.calc_phase == "operator":
                expression = f"{self.calc_first} ?"
            else:
                expression = "加减乘除"
            self.mode_result_var.set(expression)
            self.mode_detail_var.set(f"识别中：数字 {number}")
            return

        if self.calc_phase == "operator":
            if number != self.calc_first:
                self.calc_first = number
            self.mode_result_var.set(f"{self.calc_first} ?")
            self.mode_detail_var.set(
                "可继续换手势修改首数；满意后按 A 加、S 减、T 乘、D 除"
            )
            return

        if self.calc_phase == "first":
            self.calc_first = number
            self.calc_phase = "operator"
            self.mode_candidate = None
            self.mode_candidate_count = 0
            self.mode_result_var.set(f"{number} ?")
            self.mode_detail_var.set("按 A 加、S 减、T 乘、D 除")
        elif self.calc_phase == "second":
            # 第二个数只作为待确认值，不立即参与运算。
            self.calc_second = number
            self.calc_phase = "second_confirm"
            self.mode_result_var.set(
                f"{self.calc_first} {self.calc_operator} {number} ?"
            )
            self.mode_detail_var.set(
                f"识别到第二个数：{number}。请确认，或重新识别。"
            )
            self.confirm_second_button.pack(side="left", padx=(0, 6), pady=(4, 0))
            self.retry_second_button.pack(side="left", pady=(4, 0))

    def _retry_calculator_second(self):
        if self.mode != "calculator" or self.calc_phase != "second_confirm":
            return
        self.calc_second = None
        self.calc_phase = "second"
        self.mode_candidate = None
        self.mode_candidate_count = 0
        self.confirm_second_button.pack_forget()
        self.retry_second_button.pack_forget()
        self.mode_result_var.set(f"{self.calc_first} {self.calc_operator} ?")
        self.mode_detail_var.set("请重新伸出第二个数（0～10）")

    def _confirm_calculator_second(self):
        if self.mode != "calculator" or self.calc_phase != "second_confirm":
            return
        number = self.calc_second
        if number is None:
            return
        if self.calc_operator == "/" and number == 0:
            self.calc_result = "错误：0不能当除数"
        else:
            if self.calc_operator == "+":
                value = self.calc_first + number
            elif self.calc_operator == "-":
                value = self.calc_first - number
            elif self.calc_operator == "*":
                value = self.calc_first * number
            else:
                value = self.calc_first / number
                if value.is_integer():
                    value = int(value)
                else:
                    value = round(value, 4)
            self.calc_result = value
        self.calc_expression = (
            f"{self.calc_first} {self.calc_operator} {number} ="
        )
        self.calc_phase = "result"
        self.confirm_second_button.pack_forget()
        self.retry_second_button.pack_forget()
        self.mode_result_var.set(self.calc_expression)
        self.mode_detail_var.set(f"计算结果：{self.calc_result}　（按 R 重置）")

    def _press_operator(self, key):
        if self.mode != "calculator" or self.calc_phase != "operator":
            return
        operator_map = {"a": "+", "s": "-", "t": "*", "d": "/"}
        self.calc_operator = operator_map[key]
        self.calc_phase = "second"
        self.confirm_second_button.pack_forget()
        self.retry_second_button.pack_forget()
        self.mode_candidate = None
        self.mode_candidate_count = 0
        symbol = self.calc_operator
        self.mode_result_var.set(f"{self.calc_first} {symbol} ?")
        self.mode_detail_var.set("请伸出第二个数（0～10）")

    def export_csv(self):
        if not self.history:
            messagebox.showinfo("提示", "当前还没有识别记录。")
            return
        default_name = "gesture_records_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".csv"
        path = filedialog.asksaveasfilename(
            defaultextension=".csv", initialfile=default_name,
            filetypes=[("CSV 文件", "*.csv")]
        )
        if not path:
            return
        try:
            with open(path, "w", newline="", encoding="utf-8-sig") as file:
                writer = csv.DictWriter(
                    file, fieldnames=["time", "gesture", "code", "hand"]
                )
                writer.writeheader()
                writer.writerows(self.history)
            messagebox.showinfo("导出成功", f"识别记录已保存到：\n{path}")
        except OSError as exc:
            messagebox.showerror("导出失败", str(exc))

    def on_close(self):
        self.stop_camera()
        self.destroy()
