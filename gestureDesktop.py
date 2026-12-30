import subprocess
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Protocol

import cv2
import mediapipe as mp
import numpy as np
import pyautogui
import pygetwindow as gw
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from numpy.typing import NDArray

MODEL_PATH = "hand_landmarker.task"
WIN_TITLE = "Gesture Desktop (m=mode | p=pause | q=quit)"
IGNORED_TITLES = {WIN_TITLE, "Program Manager", "Windows Input Experience"}
NOTES_DIR = Path.home() / "Desktop" / "GestureNotes"

# Inner webcam box mapped to the full monitor so corners stay easy to reach
FRAME_MARGIN = 0.16
CURSOR_SMOOTH = 0.28
PINCH_SMOOTH = 0.14
PINCH_FREEZE_S = 0.08  # brief settle prevents pointer dipping right as pinch closes

# Pinch thresholds measured as fraction of palm length (distance- & aspect-safe)
PINCH_ON = 0.30
PINCH_OFF = 0.42

WIN_ACTION_INTERVAL_S = 0.04  # caps pygetwindow calls (~25 Hz) to stay light on CPU
VOL_STEP_INTERVAL_S = 0.14  # ~7 volume steps/sec while held

# Windows WM_MOUSEWHEEL standard: 1 notch = 120 (positive = up, negative = down)
SCROLL_WHEEL_DELTA = 120
SCROLL_INTERVAL_S = 0.12  # ~8 scroll ticks/sec while held outside deadzone
SCROLL_DEADZONE = 0.04  # fraction of frame height around anchor with no scroll

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.0

mp_hands = vision.HandLandmarksConnections
mp_drawing = vision.drawing_utils
mp_drawing_styles = vision.drawing_styles


class LandmarkLike(Protocol):
    x: float
    y: float
    z: float


class WindowLike(Protocol):
    title: str
    left: int
    top: int
    width: int
    height: int
    isMaximized: bool
    isMinimized: bool

    def minimize(self) -> None: ...
    def maximize(self) -> None: ...
    def restore(self) -> None: ...
    def moveTo(self, newLeft: int, newTop: int) -> None: ...
    def resizeTo(self, newWidth: int, newHeight: int) -> None: ...


@dataclass
class VirtualCard:
    card_id: int
    x: int
    y: int
    w: int
    h: int
    color: tuple[int, int, int]

    def contains(self, px: int, py: int) -> bool:
        return self.x <= px <= self.x + self.w and self.y <= py <= self.y + self.h


class HoldTimer:
    def __init__(self) -> None:
        self.name = ""
        self.started_at = 0.0
        self.cooldown_until = 0.0

    def reset(self) -> None:
        self.name = ""
        self.started_at = 0.0

    def update(
        self, name: str, hold_s: float, cooldown_s: float, now: float
    ) -> tuple[bool, float]:
        if now < self.cooldown_until:
            self.reset()
            return False, 0.0
        if self.name != name:
            self.name = name
            self.started_at = now
            return False, 0.0
        progress = min((now - self.started_at) / max(hold_s, 0.01), 1.0)
        if progress >= 1.0:
            self.cooldown_until = now + cooldown_s
            self.reset()
            return True, 1.0
        return False, progress


def pixel_dist(a: LandmarkLike, b: LandmarkLike, w: int, h: int) -> float:
    dx = (a.x - b.x) * w
    dy = (a.y - b.y) * h
    return float((dx * dx + dy * dy) ** 0.5)


def pinch_ratio(hand: Sequence[LandmarkLike], w: int, h: int) -> float:
    palm = max(pixel_dist(hand[0], hand[9], w, h), 1.0)
    return pixel_dist(hand[4], hand[8], w, h) / palm


def finger_states(hand: Sequence[LandmarkLike]) -> tuple[bool, bool, bool, bool]:
    # (index, middle, ring, pinky) — smaller y means higher on screen
    return (
        hand[8].y < hand[6].y,
        hand[12].y < hand[10].y,
        hand[16].y < hand[14].y,
        hand[20].y < hand[18].y,
    )


def is_thumbs_dir(hand: Sequence[LandmarkLike], w: int, h: int) -> str | None:
    wrist = hand[0]
    palm = max(pixel_dist(wrist, hand[9], w, h), 1.0)

    # Rotation-independent curl check: all 4 fingers tucked toward the wrist
    pairs = ((8, 6), (12, 10), (16, 14), (20, 18))
    all_curled = all(
        pixel_dist(hand[tip], wrist, w, h) < pixel_dist(hand[pip], wrist, w, h) * 1.15
        for tip, pip in pairs
    )
    if not all_curled:
        return None

    thumb_tip = hand[4]
    thumb_ip = hand[3]
    thumb_mcp = hand[2]
    knuckle_ys = [hand[i].y for i in (5, 9, 13, 17)]

    dx = (thumb_tip.x - thumb_mcp.x) * w
    dy = (thumb_tip.y - thumb_mcp.y) * h
    if abs(dy) < abs(dx) * 1.1 or pixel_dist(thumb_tip, hand[5], w, h) < 0.45 * palm:
        return None

    if (
        thumb_tip.y < thumb_ip.y < thumb_mcp.y
        and (min(knuckle_ys) - thumb_tip.y) * h > 0.38 * palm
    ):
        return "THUMB_UP"
    if (
        thumb_tip.y > thumb_ip.y > thumb_mcp.y
        and (thumb_tip.y - max(knuckle_ys)) * h > 0.38 * palm
    ):
        return "THUMB_DOWN"
    return None


def classify_hand(hand: Sequence[LandmarkLike], w: int, h: int, prev_pose: str) -> str:
    ratio = pinch_ratio(hand, w, h)
    fingers = finger_states(hand)
    up_count = sum(fingers)

    # Stay latched in PINCH until fingers open past PINCH_OFF (prevents flicker)
    if prev_pose == "PINCH" and ratio < PINCH_OFF:
        return "PINCH"
    # Allow POINT -> PINCH even if dipping the index finger drops up_count to 0
    if ratio < PINCH_ON and (up_count >= 1 or prev_pose == "POINT"):
        return "PINCH"

    thumb_dir = is_thumbs_dir(hand, w, h)
    if thumb_dir is not None:
        return thumb_dir

    if up_count == 0:
        return "FIST"
    if fingers == (True, False, False, False):
        return "POINT"
    if fingers == (True, True, False, False):
        return "PEACE"
    if fingers == (True, True, True, False):
        return "THREE"
    if fingers == (True, False, False, True):
        return "SCROLL"
    if up_count == 4:
        return "PALM"
    return "IDLE"


def palm_center(hand: Sequence[LandmarkLike]) -> tuple[float, float]:
    ids = (0, 5, 9, 13, 17)
    cx = sum(hand[i].x for i in ids) / len(ids)
    cy = sum(hand[i].y for i in ids) / len(ids)
    return cx, cy


def map_to_screen(
    nx: float, ny: float, screen_w: int, screen_h: int
) -> tuple[float, float]:
    span = 1.0 - 2.0 * FRAME_MARGIN
    tx = max(0.0, min(1.0, (nx - FRAME_MARGIN) / span))
    ty = max(0.0, min(1.0, (ny - FRAME_MARGIN) / span))
    return tx * (screen_w - 1), ty * (screen_h - 1)


def get_target_window(last_win: WindowLike | None) -> WindowLike | None:
    try:
        active = gw.getActiveWindow()
    except Exception:
        active = None
    if active and active.title.strip() and active.title not in IGNORED_TITLES:
        return active
    return last_win


def create_quick_note() -> str:
    NOTES_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    note_path = NOTES_DIR / f"note_{stamp}.txt"
    note_path.write_text(
        f"Gesture note created {datetime.now():%Y-%m-%d %H:%M:%S}\n\n",
        encoding="utf-8",
    )
    subprocess.Popen(["notepad.exe", str(note_path)], shell=False)
    return f"Created {note_path.name}"


def draw_scroll_guide(
    frame: NDArray[np.uint8],
    cx_px: int,
    cy_px: int,
    anchor_y: float,
    offset: float,
) -> None:
    h, w = frame.shape[:2]
    ay_px = int(anchor_y * h)
    dz_px = int(SCROLL_DEADZONE * h)

    if offset > SCROLL_DEADZONE:
        color = (0, 220, 120)
    elif offset < -SCROLL_DEADZONE:
        color = (0, 165, 255)
    else:
        color = (180, 180, 180)

    cv2.line(
        frame,
        (max(0, cx_px - 36), ay_px),
        (min(w - 1, cx_px + 36), ay_px),
        (200, 200, 200),
        1,
    )
    cv2.line(
        frame,
        (max(0, cx_px - 18), max(0, ay_px - dz_px)),
        (min(w - 1, cx_px + 18), max(0, ay_px - dz_px)),
        (110, 110, 110),
        1,
    )
    cv2.line(
        frame,
        (max(0, cx_px - 18), min(h - 1, ay_px + dz_px)),
        (min(w - 1, cx_px + 18), min(h - 1, ay_px + dz_px)),
        (110, 110, 110),
        1,
    )
    cv2.line(frame, (cx_px, ay_px), (cx_px, cy_px), color, 2)
    cv2.circle(frame, (cx_px, cy_px), 6, color, -1)


def draw_hud(
    frame: NDArray[np.uint8],
    mode: str,
    paused: bool,
    status: str,
    target_title: str,
    hold_progress: float,
) -> None:
    h, w = frame.shape[:2]
    if mode == "WINDOW":
        x1, y1 = int(FRAME_MARGIN * w), int(FRAME_MARGIN * h)
        x2, y2 = int((1 - FRAME_MARGIN) * w), int((1 - FRAME_MARGIN) * h)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (70, 70, 70), 1)

    header_color = (0, 165, 255) if paused else (0, 220, 120)
    state_label = "PAUSED" if paused else "ACTIVE"
    cv2.putText(
        frame,
        f"{mode} [{state_label}]",
        (12, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        header_color,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        status,
        (12, 54),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    if mode == "WINDOW" and target_title:
        short = target_title[:38] + ("..." if len(target_title) > 38 else "")
        cv2.putText(
            frame,
            f"Target: {short}",
            (12, h - 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )
    if hold_progress > 0.0:
        bar_w = int((w - 24) * hold_progress)
        cv2.rectangle(frame, (12, h - 12), (w - 12, h - 4), (60, 60, 60), -1)
        cv2.rectangle(frame, (12, h - 12), (12 + bar_w, h - 4), (0, 220, 255), -1)


def main() -> None:
    screen_w, screen_h = pyautogui.size()

    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")

    cv2.namedWindow(WIN_TITLE, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN_TITLE, 480, 360)
    cv2.moveWindow(WIN_TITLE, 20, 20)
    cv2.setWindowProperty(WIN_TITLE, cv2.WND_PROP_TOPMOST, 1)

    mode = "WINDOW"
    paused = False
    smooth_x, smooth_y = float(screen_w / 2), float(screen_h / 2)
    mouse_down = False
    pinch_started_at = 0.0
    prev_poses: list[str] = []

    target_win: WindowLike | None = None
    last_win_op = 0.0
    last_vol_op = 0.0
    last_scroll_op = 0.0

    # Window grab (fist), resize (two-hand pinch), and scroll (rock-on) states
    grab_start_hand: tuple[float, float] | None = None
    grab_start_pos: tuple[int, int] | None = None
    resize_start_span: tuple[float, float] | None = None
    resize_start_size: tuple[int, int] | None = None
    scroll_anchor_y: float | None = None

    # Virtual items for CANVAS mode
    card_colors = [(220, 120, 60), (60, 180, 120), (200, 80, 160), (80, 160, 230)]
    cards: list[VirtualCard] = []
    next_card_id = 1
    drag_card_id: int | None = None
    drag_offset: tuple[int, int] = (0, 0)
    active_card_id: int | None = None
    canvas_resize_start: tuple[int, int, int, int] | None = None  # (dx, dy, w, h)

    hold = HoldTimer()
    start_time = time.monotonic()
    last_ts = -1
    toast = ""
    toast_until = 0.0

    def release_mouse() -> None:
        nonlocal mouse_down
        if mouse_down:
            pyautogui.mouseUp()
            mouse_down = False

    def reset_transient_states() -> None:
        nonlocal grab_start_hand, grab_start_pos, resize_start_span, resize_start_size
        nonlocal scroll_anchor_y, drag_card_id, canvas_resize_start
        release_mouse()
        grab_start_hand = None
        grab_start_pos = None
        resize_start_span = None
        resize_start_size = None
        scroll_anchor_y = None
        drag_card_id = None
        canvas_resize_start = None
        hold.reset()

    def show_toast(msg: str, now: float, duration: float = 1.6) -> None:
        nonlocal toast, toast_until
        toast = msg
        toast_until = now + duration

    try:
        with vision.HandLandmarker.create_from_options(options) as landmarker:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                now = time.monotonic()
                frame = cv2.flip(frame, 1)
                h, w = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

                ts_ms = max(int((now - start_time) * 1000), last_ts + 1)
                last_ts = ts_ms
                result = landmarker.detect_for_video(mp_image, ts_ms)

                # Sort left-to-right so two-hand states stay consistent
                hands = sorted(result.hand_landmarks, key=lambda lm: lm[0].x)

                poses: list[str] = []
                for idx, hand in enumerate(hands):
                    mp_drawing.draw_landmarks(
                        frame,
                        hand,
                        mp_hands.HAND_CONNECTIONS,
                        mp_drawing_styles.get_default_hand_landmarks_style(),
                        mp_drawing_styles.get_default_hand_connections_style(),
                    )
                    last_pose = prev_poses[idx] if idx < len(prev_poses) else ""
                    poses.append(classify_hand(hand, w, h, last_pose))
                prev_poses = poses

                if mode == "CANVAS":
                    for card in cards:
                        thick = 3 if card.card_id == active_card_id else 1
                        cv2.rectangle(
                            frame,
                            (card.x, card.y),
                            (card.x + card.w, card.y + card.h),
                            card.color,
                            -1,
                        )
                        cv2.rectangle(
                            frame,
                            (card.x, card.y),
                            (card.x + card.w, card.y + card.h),
                            (255, 255, 255),
                            thick,
                        )
                        cv2.putText(
                            frame,
                            f"Item #{card.card_id}",
                            (card.x + 8, card.y + 24),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            (255, 255, 255),
                            1,
                            cv2.LINE_AA,
                        )

                target_win = get_target_window(target_win)
                hold_progress = 0.0
                status = "No hand" if not hands else " + ".join(poses)

                if paused or not hands:
                    reset_transient_states()
                elif mode == "WINDOW":
                    drag_card_id = None
                    canvas_resize_start = None

                    if len(hands) == 2:
                        release_mouse()
                        grab_start_hand = None
                        grab_start_pos = None
                        scroll_anchor_y = None

                        if poses == ["PINCH", "PINCH"] and target_win is not None:
                            hold.reset()
                            p1 = (hands[0][8].x, hands[0][8].y)
                            p2 = (hands[1][8].x, hands[1][8].y)
                            cur_dx = abs(p2[0] - p1[0])
                            cur_dy = abs(p2[1] - p1[1])

                            if resize_start_span is None:
                                try:
                                    if target_win.isMaximized:
                                        target_win.restore()
                                    resize_start_span = (cur_dx, cur_dy)
                                    resize_start_size = (
                                        target_win.width,
                                        target_win.height,
                                    )
                                except Exception:
                                    resize_start_span = None
                                    resize_start_size = None
                            elif (
                                resize_start_size is not None
                                and (now - last_win_op) >= WIN_ACTION_INTERVAL_S
                            ):
                                new_w = int(
                                    resize_start_size[0]
                                    + (cur_dx - resize_start_span[0]) * screen_w * 1.4
                                )
                                new_h = int(
                                    resize_start_size[1]
                                    + (cur_dy - resize_start_span[1]) * screen_h * 1.4
                                )
                                new_w = max(320, min(new_w, screen_w))
                                new_h = max(240, min(new_h, screen_h))
                                try:
                                    target_win.resizeTo(new_w, new_h)
                                    last_win_op = now
                                    status = f"Resizing {new_w}x{new_h}"
                                except Exception:
                                    pass
                        elif poses == ["PALM", "PALM"]:
                            resize_start_span = None
                            resize_start_size = None
                            fired, hold_progress = hold.update(
                                "TWO_PALM_NOTE", 0.9, 3.0, now
                            )
                            status = "Hold both palms: New Note"
                            if fired:
                                show_toast(create_quick_note(), now, 2.2)
                        else:
                            resize_start_span = None
                            resize_start_size = None
                            hold.reset()
                    else:
                        # Single hand in WINDOW mode
                        resize_start_span = None
                        resize_start_size = None
                        hand = hands[0]
                        pose = poses[0]

                        if pose in {"POINT", "PINCH"}:
                            grab_start_hand = None
                            grab_start_pos = None
                            scroll_anchor_y = None
                            hold.reset()
                            tx, ty = map_to_screen(
                                hand[8].x, hand[8].y, screen_w, screen_h
                            )

                            if pose == "POINT":
                                release_mouse()
                                smooth_x += (tx - smooth_x) * CURSOR_SMOOTH
                                smooth_y += (ty - smooth_y) * CURSOR_SMOOTH
                                pyautogui.moveTo(int(smooth_x), int(smooth_y))
                                status = "Cursor"
                            else:
                                if not mouse_down:
                                    pyautogui.mouseDown()
                                    mouse_down = True
                                    pinch_started_at = now
                                if (now - pinch_started_at) >= PINCH_FREEZE_S:
                                    smooth_x += (tx - smooth_x) * PINCH_SMOOTH
                                    smooth_y += (ty - smooth_y) * PINCH_SMOOTH
                                    pyautogui.moveTo(int(smooth_x), int(smooth_y))
                                status = "PINCH (click/drag)"
                        elif pose == "SCROLL":
                            release_mouse()
                            grab_start_hand = None
                            grab_start_pos = None
                            hold.reset()
                            cx, cy = palm_center(hand)
                            if scroll_anchor_y is None:
                                scroll_anchor_y = cy
                            offset = scroll_anchor_y - cy  # positive = hand moved UP
                            draw_scroll_guide(
                                frame,
                                int(cx * w),
                                int(cy * h),
                                scroll_anchor_y,
                                offset,
                            )
                            if abs(offset) > SCROLL_DEADZONE:
                                strength = min(
                                    3, 1 + int((abs(offset) - SCROLL_DEADZONE) / 0.08)
                                )
                                direction_sign = 1 if offset > 0 else -1
                                if (now - last_scroll_op) >= SCROLL_INTERVAL_S:
                                    pyautogui.scroll(
                                        SCROLL_WHEEL_DELTA * strength * direction_sign
                                    )
                                    last_scroll_op = now
                                label = "UP" if direction_sign > 0 else "DOWN"
                                status = f"Scroll {label} (x{strength})"
                            else:
                                status = "Scroll READY (move up/down)"
                        elif pose in {"THUMB_UP", "THUMB_DOWN"}:
                            release_mouse()
                            grab_start_hand = None
                            grab_start_pos = None
                            scroll_anchor_y = None
                            hold.reset()
                            if (now - last_vol_op) >= VOL_STEP_INTERVAL_S:
                                key_name = (
                                    "volumeup" if pose == "THUMB_UP" else "volumedown"
                                )
                                pyautogui.press(key_name)
                                last_vol_op = now
                            status = (
                                "Volume UP" if pose == "THUMB_UP" else "Volume DOWN"
                            )
                        elif pose == "FIST" and target_win is not None:
                            release_mouse()
                            scroll_anchor_y = None
                            hold.reset()
                            cx, cy = palm_center(hand)
                            if grab_start_hand is None:
                                try:
                                    if target_win.isMaximized:
                                        target_win.restore()
                                    grab_start_hand = (cx, cy)
                                    grab_start_pos = (target_win.left, target_win.top)
                                except Exception:
                                    grab_start_hand = None
                                    grab_start_pos = None
                            elif (
                                grab_start_pos is not None
                                and (now - last_win_op) >= WIN_ACTION_INTERVAL_S
                            ):
                                scale_x = screen_w / (1.0 - 2.0 * FRAME_MARGIN)
                                scale_y = screen_h / (1.0 - 2.0 * FRAME_MARGIN)
                                nx = int(
                                    grab_start_pos[0]
                                    + (cx - grab_start_hand[0]) * scale_x
                                )
                                ny = int(
                                    grab_start_pos[1]
                                    + (cy - grab_start_hand[1]) * scale_y
                                )
                                nx = max(
                                    -target_win.width + 120, min(nx, screen_w - 120)
                                )
                                ny = max(0, min(ny, screen_h - 80))
                                try:
                                    target_win.moveTo(nx, ny)
                                    last_win_op = now
                                    status = "Moving window"
                                except Exception:
                                    pass
                        elif pose == "PEACE" and target_win is not None:
                            release_mouse()
                            grab_start_hand = None
                            grab_start_pos = None
                            scroll_anchor_y = None
                            fired, hold_progress = hold.update(
                                "MINIMIZE", 0.6, 1.5, now
                            )
                            status = "Hold Peace: Minimize"
                            if fired:
                                try:
                                    target_win.minimize()
                                    show_toast(
                                        f"Minimized: {target_win.title[:22]}", now
                                    )
                                    target_win = None
                                except Exception:
                                    pass
                        elif pose == "THREE" and target_win is not None:
                            release_mouse()
                            grab_start_hand = None
                            grab_start_pos = None
                            scroll_anchor_y = None
                            fired, hold_progress = hold.update(
                                "MAX_RESTORE", 0.6, 1.5, now
                            )
                            status = "Hold 3: Max/Restore"
                            if fired:
                                try:
                                    if target_win.isMaximized:
                                        target_win.restore()
                                        show_toast("Restored window", now)
                                    else:
                                        target_win.maximize()
                                        show_toast("Maximized window", now)
                                except Exception:
                                    pass
                        elif pose == "PALM":
                            release_mouse()
                            grab_start_hand = None
                            grab_start_pos = None
                            scroll_anchor_y = None
                            fired, hold_progress = hold.update(
                                "TASK_VIEW", 0.7, 2.0, now
                            )
                            status = "Hold Palm: Task View"
                            if fired:
                                pyautogui.hotkey("win", "tab")
                                show_toast("Opened Task View", now)
                        else:
                            release_mouse()
                            grab_start_hand = None
                            grab_start_pos = None
                            scroll_anchor_y = None
                            hold.reset()

                else:
                    # CANVAS mode: create, drag, resize, and delete virtual items
                    release_mouse()
                    grab_start_hand = None
                    grab_start_pos = None
                    resize_start_span = None
                    resize_start_size = None
                    scroll_anchor_y = None

                    if len(hands) == 2 and poses == ["PINCH", "PINCH"] and cards:
                        hold.reset()
                        drag_card_id = None
                        target_card = next(
                            (c for c in cards if c.card_id == active_card_id),
                            cards[-1],
                        )
                        active_card_id = target_card.card_id
                        dx = int(abs(hands[1][8].x - hands[0][8].x) * w)
                        dy = int(abs(hands[1][8].y - hands[0][8].y) * h)
                        if canvas_resize_start is None:
                            canvas_resize_start = (dx, dy, target_card.w, target_card.h)
                        else:
                            sdx, sdy, sw, sh = canvas_resize_start
                            target_card.w = max(70, min(sw + (dx - sdx), w - 20))
                            target_card.h = max(50, min(sh + (dy - sdy), h - 20))
                            status = f"Resizing Item #{target_card.card_id}"
                    else:
                        canvas_resize_start = None
                        hand = hands[0]
                        pose = poses[0]
                        ix, iy = int(hand[8].x * w), int(hand[8].y * h)
                        cx_norm, cy_norm = palm_center(hand)
                        cx, cy = int(cx_norm * w), int(cy_norm * h)

                        if pose == "PINCH":
                            hold.reset()
                            if drag_card_id is None:
                                for card in reversed(cards):
                                    if card.contains(ix, iy):
                                        drag_card_id = card.card_id
                                        active_card_id = card.card_id
                                        drag_offset = (ix - card.x, iy - card.y)
                                        break
                            if drag_card_id is not None:
                                card = next(
                                    (c for c in cards if c.card_id == drag_card_id),
                                    None,
                                )
                                if card is not None:
                                    card.x = max(
                                        0, min(ix - drag_offset[0], w - card.w)
                                    )
                                    card.y = max(
                                        0, min(iy - drag_offset[1], h - card.h)
                                    )
                                    status = f"Dragging Item #{card.card_id}"
                        else:
                            drag_card_id = None
                            if pose == "PALM":
                                fired, hold_progress = hold.update(
                                    "SPAWN_CARD", 0.6, 1.2, now
                                )
                                status = "Hold Palm: Spawn Item"
                                if fired:
                                    cw, ch = 120, 80
                                    card = VirtualCard(
                                        card_id=next_card_id,
                                        x=max(10, min(cx - cw // 2, w - cw - 10)),
                                        y=max(10, min(cy - ch // 2, h - ch - 10)),
                                        w=cw,
                                        h=ch,
                                        color=card_colors[
                                            (next_card_id - 1) % len(card_colors)
                                        ],
                                    )
                                    cards.append(card)
                                    active_card_id = card.card_id
                                    next_card_id += 1
                                    show_toast(f"Spawned Item #{card.card_id}", now)
                            elif pose == "FIST":
                                hovered = next(
                                    (c for c in reversed(cards) if c.contains(cx, cy)),
                                    None,
                                )
                                if hovered is not None:
                                    fired, hold_progress = hold.update(
                                        "DEL_CARD", 0.6, 1.0, now
                                    )
                                    status = (
                                        f"Hold Fist: Delete Item #{hovered.card_id}"
                                    )
                                    if fired:
                                        cards = [
                                            c
                                            for c in cards
                                            if c.card_id != hovered.card_id
                                        ]
                                        if active_card_id == hovered.card_id:
                                            active_card_id = None
                                        show_toast(
                                            f"Deleted Item #{hovered.card_id}", now
                                        )
                                else:
                                    hold.reset()
                            else:
                                hold.reset()

                if now < toast_until and toast:
                    status = toast

                draw_hud(
                    frame,
                    mode,
                    paused,
                    status,
                    target_win.title if target_win else "",
                    hold_progress,
                )
                cv2.imshow(WIN_TITLE, frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("m"):
                    reset_transient_states()
                    mode = "CANVAS" if mode == "WINDOW" else "WINDOW"
                    show_toast(f"Switched to {mode} mode", now)
                if key == ord("p"):
                    reset_transient_states()
                    paused = not paused
                    show_toast("Paused" if paused else "Resumed", now)
    finally:
        release_mouse()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
