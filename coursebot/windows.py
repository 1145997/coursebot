from __future__ import annotations

import ctypes
import os
import threading
import time
from ctypes import wintypes
from dataclasses import dataclass
from contextlib import contextmanager
from typing import Callable, Iterable

user32 = ctypes.windll.user32
kernel32 = ctypes.windll.kernel32
shell32 = ctypes.windll.shell32

SW_RESTORE = 9
SW_MINIMIZE = 6
VK_F8 = 0x77
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_WHEEL = 0x0800
MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_ABSOLUTE = 0x8000
MOUSEEVENTF_VIRTUALDESK = 0x4000
KEYEVENTF_KEYUP = 0x0002
CF_UNICODETEXT = 13
GMEM_MOVEABLE = 0x0002

ULONG_PTR = ctypes.c_ulonglong if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_ulong


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [('wVk',wintypes.WORD),('wScan',wintypes.WORD),('dwFlags',wintypes.DWORD),
                ('time',wintypes.DWORD),('dwExtraInfo',ULONG_PTR)]


class _INPUTUNION(ctypes.Union):
    _fields_ = [("mi", MOUSEINPUT),('ki',KEYBDINPUT)]


class INPUT(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [("type", wintypes.DWORD), ("u", _INPUTUNION)]


class GUITHREADINFO(ctypes.Structure):
    _fields_ = [('cbSize', wintypes.DWORD), ('flags', wintypes.DWORD),
                ('hwndActive', wintypes.HWND), ('hwndFocus', wintypes.HWND),
                ('hwndCapture', wintypes.HWND), ('hwndMenuOwner', wintypes.HWND),
                ('hwndMoveSize', wintypes.HWND), ('hwndCaret', wintypes.HWND),
                ('rcCaret', wintypes.RECT)]


GUI_CARETBLINKING = 0x00000001
GA_ROOT = 2

def _load_native_caret_api():
    """独立函数对象保存 ABI，不修改 uiautomation 等使用的共享 windll。"""
    try:
        api = ctypes.WinDLL('user32', use_last_error=True)
        # HWND 必须保留指针宽度；RECT/POINT/GUITHREADINFO 指针类型只约束本实例。
        for name, args, result in (
                ('GetGUIThreadInfo', [wintypes.DWORD, ctypes.POINTER(GUITHREADINFO)], wintypes.BOOL),
                ('GetWindowThreadProcessId', [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)], wintypes.DWORD),
                ('GetForegroundWindow', [], wintypes.HWND),
                ('GetAncestor', [wintypes.HWND, wintypes.UINT], wintypes.HWND),
                ('IsWindow', [wintypes.HWND], wintypes.BOOL),
                ('IsWindowVisible', [wintypes.HWND], wintypes.BOOL),
                ('IsIconic', [wintypes.HWND], wintypes.BOOL),
                ('IsChild', [wintypes.HWND, wintypes.HWND], wintypes.BOOL),
                ('GetClientRect', [wintypes.HWND, ctypes.POINTER(wintypes.RECT)], wintypes.BOOL),
                ('ClientToScreen', [wintypes.HWND, ctypes.POINTER(wintypes.POINT)], wintypes.BOOL),
                ('SetThreadDpiAwarenessContext', [ctypes.c_void_p], ctypes.c_void_p),
                ('GetSystemMetrics', [ctypes.c_int], ctypes.c_int)):
            function = getattr(api, name)
            function.argtypes, function.restype = args, result
        return api
    except (AttributeError, OSError):
        return None


_caret_user32 = _load_native_caret_api()


try:
    user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int]
    user32.SendInput.restype = wintypes.UINT
except Exception:
    pass


class MouseInputError(RuntimeError):
    pass


@dataclass
class WindowInfo:
    hwnd: int
    title: str
    class_name: str
    left: int
    top: int
    width: int
    height: int
    pid: int = 0

    @property
    def right(self) -> int:
        return self.left + self.width

    @property
    def bottom(self) -> int:
        return self.top + self.height

    @property
    def area(self) -> int:
        return self.width * self.height

    def contains(self, x: int, y: int) -> bool:
        return self.left <= x < self.right and self.top <= y < self.bottom

    def label(self) -> str:
        title = self.title.strip() or "(无标题)"
        if len(title) > 52:
            title = title[:49] + "…"
        return f"{title}  [{self.class_name}]  {self.width}×{self.height}"


def enable_dpi_awareness() -> int:
    """开启 Per-Monitor DPI 感知，确保截图像素与鼠标坐标一致。返回 DPI。"""
    try:
        api = user32.SetProcessDpiAwarenessContext
        api.argtypes = [ctypes.c_void_p]
        api.restype = wintypes.BOOL
        if not api(ctypes.c_void_p(-4)):
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            user32.SetProcessDPIAware()
        except Exception:
            pass
    try:
        dpi = int(user32.GetDpiForSystem())
    except Exception:
        try:
            hdc = user32.GetDC(0)
            dpi = int(ctypes.windll.gdi32.GetDeviceCaps(hdc, 88))  # LOGPIXELSX
            user32.ReleaseDC(0, hdc)
        except Exception:
            dpi = 96
    return dpi if dpi > 0 else 96


@contextmanager
def physical_coordinates():
    """混合 DPI/已被第三方设置过进程感知时，坐标读写使用同一物理空间。"""
    previous = None
    try:
        api = user32.SetThreadDpiAwarenessContext
        api.argtypes = [ctypes.c_void_p]
        api.restype = ctypes.c_void_p
        previous = api(ctypes.c_void_p(-4))
    except (AttributeError, OSError):
        pass
    try:
        yield
    finally:
        if previous:
            api(previous)


def window_dpi(hwnd: int) -> int:
    try:
        api = user32.GetDpiForWindow
        api.argtypes = [wintypes.HWND]
        return int(api(hwnd)) or 96
    except (AttributeError, OSError):
        return 96


def virtual_screen() -> tuple[int, int, int, int]:
    with physical_coordinates():
        x = user32.GetSystemMetrics(76)  # SM_XVIRTUALSCREEN
        y = user32.GetSystemMetrics(77)
        w = user32.GetSystemMetrics(78)
        h = user32.GetSystemMetrics(79)
    return int(x), int(y), int(w), int(h)


def get_window_title(hwnd: int) -> str:
    n = user32.GetWindowTextLengthW(hwnd)
    if n <= 0:
        return ""
    buf = ctypes.create_unicode_buffer(n + 1)
    user32.GetWindowTextW(hwnd, buf, n + 1)
    return buf.value


def get_class_name(hwnd: int) -> str:
    buf = ctypes.create_unicode_buffer(256)
    user32.GetClassNameW(hwnd, buf, 256)
    return buf.value


def client_rect_on_screen(hwnd: int) -> tuple[int, int, int, int] | None:
    with physical_coordinates():
        return _client_rect_physical(hwnd)


def _client_rect_physical(hwnd: int) -> tuple[int, int, int, int] | None:
    rect = wintypes.RECT()
    if not user32.GetClientRect(hwnd, ctypes.byref(rect)):
        return None
    w, h = int(rect.right - rect.left), int(rect.bottom - rect.top)
    if w <= 0 or h <= 0:
        return None
    pt = wintypes.POINT(0, 0)
    if not user32.ClientToScreen(hwnd, ctypes.byref(pt)):
        return None
    return int(pt.x), int(pt.y), w, h


def get_window_info(hwnd: int) -> WindowInfo | None:
    if not hwnd or not user32.IsWindow(hwnd) or not user32.IsWindowVisible(hwnd):
        return None
    if user32.IsIconic(hwnd):
        return None
    rect = client_rect_on_screen(hwnd)
    if not rect:
        return None
    pid = wintypes.DWORD(0)
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    return WindowInfo(
        hwnd=int(hwnd),
        title=get_window_title(hwnd),
        class_name=get_class_name(hwnd),
        left=rect[0],
        top=rect[1],
        width=rect[2],
        height=rect[3],
        pid=int(pid.value),
    )


def list_windows(min_width: int = 480, min_height: int = 320) -> list[WindowInfo]:
    result: list[WindowInfo] = []
    own_pid = kernel32.GetCurrentProcessId()
    cb_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def callback(hwnd, _lparam):
        if not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
            return True
        info = get_window_info(hwnd)
        if not info or info.pid == own_pid:
            return True
        if info.width < min_width or info.height < min_height:
            return True
        if not info.title.strip():
            return True
        # 跳过桌面/任务栏等外壳窗口
        if info.class_name in {"Progman", "WorkerW", "Shell_TrayWnd", "Windows.UI.Core.CoreWindow"}:
            return True
        result.append(info)
        return True

    user32.EnumWindows(cb_type(callback), 0)
    result.sort(key=lambda w: (w.area, w.title), reverse=True)
    return result


BROWSER_CLASSES = {
    "Chrome_WidgetWin_1",
    "MozillaWindowClass",
    "OperaWindowClass",
    "ApplicationFrameWindow",
    "CEF-OSC-WIDGET",
    "Qt51514QWindowIcon",
}


def is_browser_window(info: WindowInfo) -> bool:
    return info.class_name in BROWSER_CLASSES


def find_window(title: str = "", class_name: str = "") -> WindowInfo | None:
    windows = list_windows()
    if title:
        for w in windows:
            if w.title == title and (not class_name or w.class_name == class_name):
                return w
        for w in windows:
            if title.lower() in w.title.lower() and (not class_name or w.class_name == class_name):
                return w
    if class_name:
        for w in windows:
            if w.class_name == class_name:
                return w
    # 退而求其次：当前前台窗口
    hwnd = user32.GetForegroundWindow()
    info = get_window_info(hwnd) if hwnd else None
    if info and info.width >= 700 and info.height >= 500:
        return info
    for w in windows:
        if is_browser_window(w):
            return w
    return windows[0] if windows else None


def is_foreground(hwnd: int) -> bool:
    fg = user32.GetForegroundWindow()
    if not fg:
        return False
    if int(fg) == int(hwnd):
        return True
    try:
        return bool(user32.IsChild(hwnd, fg))
    except Exception:
        return False


def native_caret_snapshot(hwnd: int) -> dict | None:
    """只读当前可见 Win32 caret；不证明 DOM/编辑器身份，不发送输入。"""
    return _native_caret_snapshot(hwnd, require_blinking=True)


def raw_native_caret_snapshot(hwnd: int) -> dict | None:
    """仅供诊断：允许 flags=0 的隐藏 caret，不能用作编辑焦点证据。"""
    return _native_caret_snapshot(hwnd, require_blinking=False)


@contextmanager
def _caret_physical_coordinates():
    previous = None
    try:
        previous = _caret_user32.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))
    except (AttributeError, OSError):
        pass
    try:
        yield bool(previous)
    finally:
        if previous and not _caret_user32.SetThreadDpiAwarenessContext(previous):
            raise OSError('caret DPI context restoration failed')


def _caret_client_rect_physical(hwnd: int) -> tuple[int, int, int, int] | None:
    rect = wintypes.RECT()
    if not _caret_user32.GetClientRect(hwnd, ctypes.byref(rect)):
        return None
    w, h = int(rect.right-rect.left), int(rect.bottom-rect.top)
    point = wintypes.POINT()
    if w <= 0 or h <= 0 or not _caret_user32.ClientToScreen(hwnd, ctypes.byref(point)):
        return None
    return int(point.x), int(point.y), w, h


def _native_caret_snapshot(hwnd: int, *, require_blinking: bool) -> dict | None:
    if type(hwnd) is not int or not 0 < hwnd < 1 << (ctypes.sizeof(wintypes.HWND)*8):
        return None

    def identity(handle):
        pid = wintypes.DWORD()
        tid = int(_caret_user32.GetWindowThreadProcessId(handle, ctypes.byref(pid)))
        return (tid, int(pid.value)) if tid and pid.value else None

    def member(handle):
        return bool(handle and _caret_user32.IsWindow(handle) and _caret_user32.IsWindowVisible(handle)
            and not _caret_user32.IsIconic(handle) and (handle == hwnd or _caret_user32.IsChild(hwnd, handle))
            and int(_caret_user32.GetAncestor(handle, GA_ROOT) or 0) == hwnd)

    def gui(thread_id):
        info = GUITHREADINFO(); info.cbSize = ctypes.sizeof(GUITHREADINFO)
        if not _caret_user32.GetGUIThreadInfo(thread_id, ctypes.byref(info)):
            return None
        if (info.cbSize != ctypes.sizeof(GUITHREADINFO) or info.flags & ~GUI_CARETBLINKING
                or (require_blinking and not info.flags & GUI_CARETBLINKING)
                or info.hwndCapture or info.hwndMenuOwner or info.hwndMoveSize):
            return None
        handles = tuple(int(getattr(info, key) or 0) for key in ('hwndActive', 'hwndFocus', 'hwndCaret'))
        rect = tuple(int(getattr(info.rcCaret, key)) for key in ('left', 'top', 'right', 'bottom'))
        if not all(member(handle) for handle in handles):
            return None
        return int(info.flags), handles, rect

    try:
        with _caret_physical_coordinates() as physical:
            if not physical:
                return None
            if not member(hwnd):
                return None
            foreground = int(_caret_user32.GetForegroundWindow() or 0)
            if not member(foreground):
                return None
            target_ids, foreground_ids = identity(hwnd), identity(foreground)
            if not target_ids or not foreground_ids:
                return None
            first = gui(foreground_ids[0])
            if first is None:
                return None
            flags, (active, focus, caret), client = first
            owner_ids = {handle: identity(handle) for handle in (active, focus, caret)}
            if not all(owner_ids.values()):
                return None
            l, t, r, b = client
            if r < l or b <= t:
                return None
            # 0 宽竖 caret 可以规范成 1px；其余尺寸只保留原生数据。
            owner = wintypes.RECT()
            if (not _caret_user32.GetClientRect(caret, ctypes.byref(owner))
                    or not owner.left <= l < max(r, l+1) <= owner.right
                    or not owner.top <= t < b <= owner.bottom):
                return None
            p0, p1 = wintypes.POINT(l, t), wintypes.POINT(r, b)
            if (not _caret_user32.ClientToScreen(caret, ctypes.byref(p0))
                    or not _caret_user32.ClientToScreen(caret, ctypes.byref(p1))):
                return None
            if p1.x-p0.x != r-l or p1.y-p0.y != b-t:
                return None
            rect = (int(p0.x), int(p0.y), int(p1.x) if r > l else int(p0.x)+1, int(p1.y))
            owner_rect = _caret_client_rect_physical(caret)
            target_rect = _caret_client_rect_physical(hwnd)
            if (not owner_rect or not target_rect
                    or owner_rect != (p0.x-l+owner.left, p0.y-t+owner.top,
                                      owner.right-owner.left, owner.bottom-owner.top)):
                return None
            vx, vy, vw, vh = (int(_caret_user32.GetSystemMetrics(index)) for index in (76, 77, 78, 79))
            if (vw <= 0 or vh <= 0 or not vx <= rect[0] < rect[2] <= vx+vw
                    or not vy <= rect[1] < rect[3] <= vy+vh
                    or not target_rect[0] <= rect[0] < rect[2] <= target_rect[0]+target_rect[2]
                    or not target_rect[1] <= rect[1] < rect[3] <= target_rect[1]+target_rect[3]):
                return None
            # 同次机械快照必须稳定；失焦、HWND 重用或窗口移动均返回未知。
            if (int(_caret_user32.GetForegroundWindow() or 0) != foreground
                    or identity(hwnd) != target_ids or identity(foreground) != foreground_ids
                    or gui(foreground_ids[0]) != first
                    or any(not member(handle) or identity(handle) != ids for handle, ids in owner_ids.items())
                    or not member(hwnd) or not member(foreground)
                    or _caret_client_rect_physical(caret) != owner_rect
                    or _caret_client_rect_physical(hwnd) != target_rect
                    or int(_caret_user32.GetForegroundWindow() or 0) != foreground):
                return None
            return dict(hwnd=hwnd, foreground_hwnd=foreground, thread_id=foreground_ids[0],
                process_id=target_ids[1], flags=flags, hwnd_active=active, hwnd_focus=focus,
                hwnd_caret=caret, active_root=hwnd, focus_root=hwnd, caret_root=hwnd,
                client_rect=client, rect=rect)
    except Exception:
        return None


def window_exists(hwnd: int) -> bool:
    return bool(hwnd and user32.IsWindow(hwnd))


def foreground_description() -> str:
    """本地诊断仅区分助手窗口与其它应用，不记录其它应用的标题。"""
    fg = user32.GetForegroundWindow()
    if not fg:
        return "无前台窗口"
    pid = wintypes.DWORD()
    user32.GetWindowThreadProcessId(fg, ctypes.byref(pid))
    if pid.value == os.getpid():
        title = ctypes.create_unicode_buffer(128)
        user32.GetWindowTextW(fg, title, len(title))
        if title.value == "CourseBot · 运行进度":
            return "进度悬浮窗"
        return "助手主界面或其它助手窗口"
    return f"其它应用窗口（句柄 {int(fg)}）"


def focus_window(hwnd: int) -> bool:
    if not hwnd or not user32.IsWindow(hwnd):
        return False
    if user32.IsIconic(hwnd):
        user32.ShowWindow(hwnd, SW_RESTORE)
    if is_foreground(hwnd):
        return True
    fg = user32.GetForegroundWindow()
    current_tid = kernel32.GetCurrentThreadId()
    target_tid = user32.GetWindowThreadProcessId(hwnd, None)
    fg_tid = user32.GetWindowThreadProcessId(fg, None) if fg else 0
    attached: list[int] = []
    try:
        if fg_tid and fg_tid != current_tid:
            if user32.AttachThreadInput(current_tid, fg_tid, True):
                attached.append(fg_tid)
        if target_tid and target_tid != current_tid and target_tid not in attached:
            if user32.AttachThreadInput(current_tid, target_tid, True):
                attached.append(target_tid)
        user32.BringWindowToTop(hwnd)
        user32.SetForegroundWindow(hwnd)
        user32.SetActiveWindow(hwnd)
        time.sleep(0.15)
    except Exception:
        pass
    finally:
        for tid in attached:
            try:
                user32.AttachThreadInput(current_tid, tid, False)
            except Exception:
                pass
    return is_foreground(hwnd)


def minimize_window(hwnd: int) -> None:
    if hwnd and user32.IsWindow(hwnd):
        user32.ShowWindow(hwnd, SW_MINIMIZE)


def maximize_window(hwnd: int) -> None:
    if not hwnd or not user32.IsWindow(hwnd):
        return
    if not user32.IsZoomed(hwnd):
        user32.ShowWindow(hwnd, 3)  # SW_MAXIMIZE
        time.sleep(0.35)


def cursor_position() -> tuple[int, int]:
    pt = wintypes.POINT()
    with physical_coordinates():
        try:
            if user32.GetPhysicalCursorPos(ctypes.byref(pt)):
                return int(pt.x), int(pt.y)
        except AttributeError:
            pass
        if user32.GetCursorPos(ctypes.byref(pt)):
            return int(pt.x), int(pt.y)
    return -1, -1


def _mount_mouse_input(flags: int, dx: int = 0, dy: int = 0, data: int = 0) -> INPUT:
    inp = INPUT()
    inp.type = 0  # INPUT_MOUSE
    inp.mi = MOUSEINPUT(dx, dy, data, flags, 0, 0)
    return inp


def _send_mouse_inputs(inputs: list[INPUT]) -> int:
    if not inputs:
        return 0
    arr = (INPUT * len(inputs))(*inputs)
    return int(user32.SendInput(len(inputs), arr, ctypes.sizeof(INPUT)))


def _key_input(vk=0, scan=0, flags=0):
    result=INPUT();result.type=1
    result.ki=KEYBDINPUT(vk,scan,flags,0,0)
    return result


def replace_focused_text(text: str, hwnd: int, *, focus_check: Callable[[], bool]) -> bool:
    """仅替换已由调用者核验的编辑焦点；不激活窗口，不使用剪贴板或Enter键。"""
    if (not isinstance(text,str) or not text.strip() or len(text)>20000
            or any(ord(c)<32 and c not in '\r\n\t' for c in text)):
        return False
    def valid():
        try:return is_foreground(hwnd) and focus_check() is True
        except Exception:return False
    if not valid():return False
    try:encoded=text.encode('utf-16-le')
    except UnicodeEncodeError:return False
    units=[int.from_bytes(encoded[i:i+2],'little') for i in range(0,len(encoded),2)]
    try:
        selected=_send_mouse_inputs([_key_input(0x11),_key_input(0x41),
            _key_input(0x41,flags=KEYEVENTF_KEYUP),_key_input(0x11,flags=KEYEVENTF_KEYUP)]) == 4
    except Exception:
        selected=False
    if not selected:
        # 即便发送被截断也释放修饰键，后续不重发文本。
        try:_send_mouse_inputs([_key_input(0x41,flags=KEYEVENTF_KEYUP),_key_input(0x11,flags=KEYEVENTF_KEYUP)])
        except Exception:pass
        return False
    offset=0
    while offset < len(units):
        if not valid():return False
        end=min(len(units),offset+32)
        if end<len(units) and 0xD800<=units[end-1]<=0xDBFF:end+=1
        batch=[]
        for unit in units[offset:end]:
            batch.extend([_key_input(scan=unit,flags=0x0004),
                          _key_input(scan=unit,flags=0x0004|KEYEVENTF_KEYUP)])
        if _send_mouse_inputs(batch)!=len(batch):return False
        offset=end
    return valid()


def _send_absolute_move(x: int, y: int) -> bool:
    vx, vy, vw, vh = virtual_screen()
    vw, vh = max(1, vw), max(1, vh)
    nx = int(round((int(x) - vx) * 65535 / max(1, vw - 1)))
    ny = int(round((int(y) - vy) * 65535 / max(1, vh - 1)))
    flags = MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK
    return _send_mouse_inputs([_mount_mouse_input(flags, nx, ny)]) == 1


class Clicker:
    """物理像素坐标点击。进程必须已经开启 DPI 感知。"""

    def __init__(self, dry_run: bool = False, delay: float = 0.04):
        self.dry_run = bool(dry_run)
        self.delay = max(0.01, float(delay))
        self.last_before = (-1, -1)
        self.last_after = (-1, -1)
        self.last_method = "none"
        self.last_error = ""

    def move(self, x: int, y: int) -> bool:
        x, y = int(x), int(y)
        vx, vy, vw, vh = virtual_screen()
        if not (vx <= x < vx+vw and vy <= y < vy+vh):
            self.last_error = f"目标不在虚拟桌面内：target=({x},{y}), desktop=({vx},{vy},{vw},{vh})"
            return False
        attempts = []
        with physical_coordinates():
            attempts.append(("SetCursorPos", lambda: user32.SetCursorPos(x, y)))
            if hasattr(user32, 'SetPhysicalCursorPos'):
                attempts.append(("SetPhysicalCursorPos", lambda: user32.SetPhysicalCursorPos(x, y)))
            attempts.append(("SendInput-Move", lambda: _send_absolute_move(x, y)))
            for name, action in attempts:
                ok = bool(action())
                time.sleep(.04)
                ax, ay = cursor_position()
                if ok and abs(ax-x) <= 3 and abs(ay-y) <= 3:
                    # 远程输入可能立即把指针拉走；稳定两次后才允许按下按钮/滚轮。
                    time.sleep(.04)
                    ax, ay = cursor_position()
                    if abs(ax-x) <= 3 and abs(ay-y) <= 3:
                        self.last_method = name
                        return True
        ax, ay = cursor_position()
        self.last_error = f"物理坐标核验失败，cursor=({ax},{ay}), target=({x},{y}), desktop=({vx},{vy},{vw},{vh})"
        return False

    def _confirm_position(self, x: int, y: int) -> None:
        ax, ay = cursor_position()
        if abs(ax-x) > 3 or abs(ay-y) > 3:
            raise MouseInputError(f"输入前光标位置已变化：cursor=({ax},{ay}), target=({x},{y})")

    def click(self, x: int, y: int) -> None:
        if self.dry_run:
            time.sleep(0.03)
            return
        x, y = int(x), int(y)
        self.last_before = cursor_position()
        self.last_after = self.last_before
        self.last_method = "none"
        self.last_error = ""
        if not self.move(x, y):
            raise MouseInputError(f"鼠标无法移动到目标坐标：{self.last_error}")
        time.sleep(0.03)
        self._confirm_position(x, y)
        down = _mount_mouse_input(MOUSEEVENTF_LEFTDOWN)
        up = _mount_mouse_input(MOUSEEVENTF_LEFTUP)
        sent = _send_mouse_inputs([down, up])
        if sent != 2:
            # 旧 API 兜底，并记录错误供日志诊断
            self.last_error = f"SendInput 点击返回 {sent}/2，已回退 mouse_event"
            user32.mouse_event(MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
            time.sleep(0.03)
            user32.mouse_event(MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)
            self.last_method += "+mouse_event"
        else:
            self.last_method += "+SendInput"
        time.sleep(self.delay)
        self.last_after = cursor_position()

    def scroll(self, x: int, y: int, notches: int) -> None:
        if self.dry_run:
            return
        if not self.move(x, y):
            raise MouseInputError(f"滚轮定位失败：{self.last_error}")
        time.sleep(0.02)
        self._confirm_position(x, y)
        delta = int(120 * notches)
        sent = _send_mouse_inputs([_mount_mouse_input(MOUSEEVENTF_WHEEL, 0, 0, delta)])
        if sent != 1:
            user32.mouse_event(MOUSEEVENTF_WHEEL, 0, 0, delta, 0)
        time.sleep(0.08)

    def type_text(self, text: str) -> None:
        if self.dry_run or not text:
            return
        _set_clipboard_text(text)
        time.sleep(0.1)
        user32.keybd_event(0x11, 0, 0, 0)  # Ctrl down
        user32.keybd_event(0x56, 0, 0, 0)  # V down
        time.sleep(0.05)
        user32.keybd_event(0x56, 0, KEYEVENTF_KEYUP, 0)
        user32.keybd_event(0x11, 0, KEYEVENTF_KEYUP, 0)
        time.sleep(0.25)


def _set_clipboard_text(text: str) -> None:
    if not user32.OpenClipboard(None):
        return
    try:
        user32.EmptyClipboard()
        data = text.encode("utf-16-le") + b"\x00\x00"
        handle = kernel32.GlobalAlloc(GMEM_MOVEABLE, len(data))
        if not handle:
            return
        ptr = kernel32.GlobalLock(handle)
        if not ptr:
            kernel32.GlobalFree(handle)
            return
        ctypes.memmove(ptr, data, len(data))
        kernel32.GlobalUnlock(handle)
        if not user32.SetClipboardData(CF_UNICODETEXT, handle):
            kernel32.GlobalFree(handle)
    finally:
        user32.CloseClipboard()


class HotkeyListener(threading.Thread):
    """在独立线程里注册 F8 全局热键，用于紧急停止。"""

    def __init__(self, callback: Callable[[], None], vk: int = VK_F8):
        super().__init__(daemon=True, name="hotkey-listener")
        self.callback = callback
        self.vk = vk
        self.thread_id = 0
        self.ready = threading.Event()
        self.ok = False
        self._stop = threading.Event()

    def run(self) -> None:
        self.thread_id = kernel32.GetCurrentThreadId()
        self.ok = bool(user32.RegisterHotKey(None, 1, 0, self.vk))
        self.ready.set()
        if not self.ok:
            return
        msg = wintypes.MSG()
        try:
            while not self._stop.is_set():
                ret = user32.GetMessageW(ctypes.byref(msg), None, 0, 0)
                if ret <= 0:
                    break
                if msg.message == 0x0312:  # WM_HOTKEY
                    try:
                        self.callback()
                    except Exception:
                        pass
        finally:
            user32.UnregisterHotKey(None, 1)

    def stop(self) -> None:
        self._stop.set()
        if self.thread_id:
            try:
                user32.PostThreadMessageW(self.thread_id, 0x0012, 0, 0)  # WM_QUIT
            except Exception:
                pass


APP_USER_MODEL_ID = "CourseBot.AutoStudy.1"


def set_app_user_model_id() -> None:
    try:
        shell32.SetCurrentProcessExplicitAppUserModelID(APP_USER_MODEL_ID)
    except Exception:
        pass


def foreground_candidates(windows: Iterable[WindowInfo]) -> list[WindowInfo]:
    fg = user32.GetForegroundWindow()
    return [w for w in windows if int(w.hwnd) == int(fg)]
