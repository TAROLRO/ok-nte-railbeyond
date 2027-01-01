# -*- coding: utf-8 -*-
"""RAIL-01 离线回归：通关结算后「退副本 → 回路线图」与状态识别。

背景（2027-01-01 16:42，r-20270101-162652-40f3）：第 12 站下行线挑战成功、
确认记录后，旧 `_exit_instance` 点击 `clicks.instance_exit=[0.755,0.44]`，
该点落在 ESC 菜单「退出」圆形按钮右侧纯黑区域（实拍像素 RGB=0,0,0），
三次点击全部落空；菜单一直开着，随后找乘务员在遮罩上空扫 90s，
`_state()` 只剩 unknown，整轮 failed。

本文件不依赖 ok-nte 运行时：用桩模块加载插件版 rail_beyond_task.py，
用一个最小「界面状态机」假任务驱动被测量方法。用法：
    C:/OK-NTE/ok-nte-dev/.venv/Scripts/python.exe tools/test_exit_rail01_20270101.py
"""
import importlib.util
import json
import sys
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
W, H = 2560, 1440

# ---------------------------------------------------------------- stub ok-script
ok_mod = types.ModuleType("ok")


class _Log:
    def __getattr__(self, item):
        return lambda *a, **k: None


ok_mod.Logger = type("Logger", (), {"get_logger": staticmethod(lambda name=None: _Log())})
ok_mod.TaskDisabledException = type("TaskDisabledException", (Exception,), {})

util_mod = types.ModuleType("ok.util")
config_mod = types.ModuleType("ok.util.config")


class _Config(dict):
    def __init__(self, name="", default=None, folder=None, validator=None):
        super().__init__(default or {})
        self.default = default or {}
        self.validator = validator


config_mod.Config = _Config
ok_mod.util = util_mod

feature_mod = types.ModuleType("ok.feature")


class _Box:
    def __init__(self, x, y, width=0, height=0, confidence=1.0, name=None,
                 to_x=-1, to_y=-1):
        self.x, self.y = int(x), int(y)
        self.width, self.height = int(width), int(height)
        self.confidence, self.name = confidence, name

    def center(self):
        return round(self.x + self.width / 2.0), round(self.y + self.height / 2.0)


box_mod = types.ModuleType("ok.feature.Box")
box_mod.Box = _Box
feature_mod.Box = box_mod
ok_mod.feature = feature_mod

combat_mod = types.ModuleType("src.combat.BaseCombatTask")


class _TeamSurvival:
    NO_DEATHS = "NO_DEATHS"
    DEAD = "DEAD"
    WIPED = "WIPED"


class _BaseCombatTask:
    def in_combat(self):
        return False

    def combat_once(self, **kwargs):
        return _TeamSurvival.NO_DEATHS


combat_mod.BaseCombatTask = _BaseCombatTask
combat_mod.TeamSurvivalStatus = _TeamSurvival

one_time_mod = types.ModuleType("src.tasks.NTEOneTimeTask")


class _NTEOneTimeTask:
    def run(self):
        return True


one_time_mod.NTEOneTimeTask = _NTEOneTimeTask

sys.modules.setdefault("ok", ok_mod)
sys.modules.setdefault("ok.util", util_mod)
sys.modules.setdefault("ok.util.config", config_mod)
sys.modules.setdefault("ok.feature", feature_mod)
sys.modules.setdefault("ok.feature.Box", box_mod)
sys.modules.setdefault("src", types.ModuleType("src"))
sys.modules.setdefault("src.combat", types.ModuleType("src.combat"))
sys.modules.setdefault("src.combat.BaseCombatTask", combat_mod)
sys.modules.setdefault("src.tasks", types.ModuleType("src.tasks"))
sys.modules.setdefault("src.tasks.NTEOneTimeTask", one_time_mod)

_spec = importlib.util.spec_from_file_location(
    "rail_beyond_task_plugin", ROOT / "rail_beyond_task.py"
)
rb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rb)


class Box:
    __slots__ = ("x", "y", "width", "height", "name")

    def __init__(self, cx, cy, width, height, name):
        self.x = int(cx - width / 2)
        self.y = int(cy - height / 2)
        self.width = int(width)
        self.height = int(height)
        self.name = name


class _Frame:
    shape = (H, W, 3)


# 实拍标定中心（归一化）
EXIT_ICON = (0.6755, 0.4488)      # y1_esc.png 红色退出图标质心
CONFIRM_BTN = (0.6039, 0.6588)    # y2_exit_confirm.png「确认」按钮中心
OLD_WRONG_EXIT = (0.755, 0.44)    # 旧锚点：落在按钮外纯黑像素
TELEPORT_BTN = (0.8588, 0.8916)   # 2027-01 详情面板「传送」按钮 OCR 中心


def _screen_boxes(screen):
    """按界面返回 OCR 文本（坐标 2560×1440 像素，与实拍一致）。"""
    if screen in ("instance", "settlement"):
        boxes = [
            Box(260, 200, 220, 30, "终点站 下行线"),
            Box(220, 330, 120, 28, "怪物波次 1/1"),
            Box(250, 420, 160, 28, "剩余时间 01:07"),
        ]
        if screen == "settlement":
            boxes.insert(0, Box(W / 2, 300, 180, 46, "挑战成功"))
        return boxes
    if screen == "instance_menu":
        return [
            Box(0.3195 * W, 0.597 * H, 120, 30, "继续挑战"),
            Box(0.50 * W, 0.597 * H, 160, 30, "重置本关进度"),
            Box(EXIT_ICON[0] * W, 0.5973 * H, 57, 27, "退出"),
        ]
    if screen == "exit_confirm":
        return [
            Box(W / 2, 0.34 * H, 70, 30, "提示"),
            Box(W / 2, 0.50 * H, 280, 34, "是否退出轨外之境?"),
            Box(0.3957 * W, 0.6588 * H, 60, 28, "取消"),
            Box(CONFIRM_BTN[0] * W, CONFIRM_BTN[1] * H, 60, 28, "确认"),
        ]
    if screen == "route":
        return [
            Box(0.06 * W, 0.06 * H, 150, 30, "轨外之境"),
            Box(0.08 * W, 0.20 * H, 90, 28, "全日路线"),
            Box(0.08 * W, 0.33 * H, 90, 28, "特别路线"),
        ]
    if screen == "guide_rows":
        # 2027-01-01 实拍（探索指南轨外之境页，r-20270101-220644 失败截图 OCR）
        return [
            Box(0.7885 * W, 0.148 * H, 100, 30, "轨外之境"),
            Box(0.1574 * W, 0.2474 * H, 90, 28, "节理环线"),
            Box(0.2734 * W, 0.2464 * H, 90, 28, "当前站序 10/10"),
            Box(0.8953 * W, 0.2498 * H, 130, 26, "印鉴收集30/30"),
            Box(0.8990 * W, 0.3006 * H, 60, 26, "前往"),
            Box(0.1574 * W, 0.3784 * H, 90, 28, "缄默环线"),
            Box(0.2434 * W, 0.3794 * H, 130, 28, "当前站序 11/12"),
            Box(0.8959 * W, 0.3805 * H, 130, 26, "印鉴收集31/36"),
            Box(0.8984 * W, 0.4309 * H, 60, 26, "前往"),
        ]
    if screen == "guide_detail":
        # 2027-01-01 实拍（行「前往」打开的线路详情面板 + 底部「传送」）
        return [
            Box(0.838 * W, 0.092 * H, 110, 30, "轨外之境"),
            Box(0.77 * W, 0.37 * H, 110, 30, "缄默环线"),
            Box(0.765 * W, 0.418 * H, 80, 28, "已通关"),
            Box(0.955 * W, 0.418 * H, 60, 28, "11/12"),
            Box(0.769 * W, 0.466 * H, 100, 26, "印鉴收集"),
            Box(0.77 * W, 0.515 * H, 100, 26, "剩余时间"),
            Box(0.768 * W, 0.571 * H, 100, 26, "可能获得"),
            Box(0.8588 * W, 0.8916 * H, 200, 40, "传送"),
        ]
    return []


class FakeTask(rb.RailBeyondTask):
    """最小界面状态机：screen ∈ {instance, settlement, instance_menu,
    exit_confirm, route}，click / esc 会推进状态。"""

    def __init__(self, profile, screen="instance", drop_exit_label=False,
                 drop_teleport=False):
        self.profile = profile
        self.config = {}
        self.default_config = {}
        self.config_type = {}
        self.config_description = {}
        self._ocr_cache = None
        self._dry = False
        self.frame = _Frame()
        self.screen = screen
        self.drop_exit_label = drop_exit_label
        self.drop_teleport = drop_teleport
        self.logs = []
        self.clicks = []
        self.keys = []
        self.evidence = []
        self._setup_config()

    # --- 运行时接口桩 ---
    def ocr(self, *_a, **_k):
        boxes = list(_screen_boxes(self.screen))
        if self.drop_exit_label:
            boxes = [b for b in boxes if b.name != "退出"]
        if self.drop_teleport:
            boxes = [b for b in boxes if b.name != "传送"]
        return boxes

    def click(self, x, y, after_sleep=0.0, move=False):
        self.clicks.append((round(float(x), 4), round(float(y), 4)))
        if self.screen == "instance_menu":
            if abs(x - EXIT_ICON[0]) < 0.035 and abs(y - EXIT_ICON[1]) < 0.06:
                self.screen = "exit_confirm"
        elif self.screen == "exit_confirm":
            if abs(x - CONFIRM_BTN[0]) < 0.04 and abs(y - CONFIRM_BTN[1]) < 0.03:
                self.screen = "route"
        elif self.screen == "guide_rows":
            # 顶部行的「前往」（已通关环线）点了没反应；底部行打开详情面板
            if abs(x - 0.8984) < 0.02 and abs(y - 0.4309) < 0.03:
                self.screen = "guide_detail"
        elif self.screen == "guide_detail":
            if abs(x - 0.8588) < 0.03 and abs(y - 0.8916) < 0.05:
                self.screen = "route"

    def send_key(self, key, after_sleep=0.0):
        self.keys.append(key)
        if key == "esc":
            if self.screen in ("instance", "settlement"):
                self.screen = "instance_menu"
            elif self.screen == "instance_menu":
                self.screen = "instance"

    def next_frame(self, *_a, **_k):
        pass

    def sleep(self, *_a, **_k):
        pass

    def log_info(self, *_a, **_k):
        pass

    def log_error(self, *_a, **_k):
        pass

    def _log(self, message):
        self.logs.append(str(message))

    def _evidence(self, tag):
        self.evidence.append(tag)

    def _is_in_combat(self):
        return False

    def _wait_for_state(self, states, seconds):
        # 状态机是同步跃迁的，缩短超时以免缺帧场景白等真实时间
        return super()._wait_for_state(states, 0.05)


PASS = 0
FAIL = 0


def check(name, ok, detail=""):
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"PASS {name} {detail}")
    else:
        FAIL += 1
        print(f"FAIL {name} {detail}")


def load_profile():
    return json.loads((ROOT / "rail_beyond_profile.json").read_text(encoding="utf-8"))


def logged(task, needle):
    return any(needle in line for line in task.logs)


def main():
    profile = load_profile()

    # 1. profile 锚点与实拍标定一致
    c = profile["clicks"]
    ex, ey = c["instance_exit"]
    check("profile instance_exit ≈ 实拍退出图标 (0.676,0.448)",
          abs(ex - EXIT_ICON[0]) < 0.005 and abs(ey - EXIT_ICON[1]) < 0.01,
          f"got=({ex},{ey})")
    cx, cy = c["exit_confirm"]
    check("profile exit_confirm ≈ 实拍确认按钮 (0.604,0.659)",
          abs(cx - CONFIRM_BTN[0]) < 0.005 and abs(cy - CONFIRM_BTN[1]) < 0.005,
          f"got=({cx},{cy})")

    # 2. _state() 识别新增界面
    for screen, want in (
        ("instance", "instance"),
        ("settlement", "settlement"),
        ("instance_menu", "instance_menu"),
        ("exit_confirm", "exit_confirm"),
        ("route", "route"),
    ):
        t = FakeTask(profile, screen)
        got = t._state()
        check(f"_state({screen}) == {want}", got == want, f"got={got}")

    # 3. 结算后从竞技场 HUD（旧代码 unknown）开始退出：ESC → 退出 → 确认 → 路线图
    t = FakeTask(profile, "instance")
    ok = t._exit_instance()
    check("exit from cleared arena succeeds", ok is True, f"screen={t.screen}")
    check("exit ends on route", t.screen == "route")
    check("exit pressed esc once", t.keys.count("esc") == 1, f"keys={t.keys}")
    exit_clicks = [p for p in t.clicks if abs(p[0] - EXIT_ICON[0]) < 0.01]
    check("exit click uses calibrated position", bool(exit_clicks),
          f"clicks={t.clicks}")
    check("exit click not the old black-area point",
          all(abs(p[0] - OLD_WRONG_EXIT[0]) > 0.05 for p in t.clicks),
          f"clicks={t.clicks}")
    check("exit used OCR label", logged(t, "ocr_label"))

    # 4. 菜单已打开时绝不补按 ESC（旧代码可能把菜单反而关掉）
    t = FakeTask(profile, "instance_menu")
    ok = t._exit_instance()
    check("menu already open: succeeds without esc", ok is True and t.keys == [],
          f"keys={t.keys}")

    # 5. OCR 漏读「退出」标签 → 回退实拍锚点仍成功
    t = FakeTask(profile, "instance_menu", drop_exit_label=True)
    ok = t._exit_instance()
    check("missing exit label falls back to anchor", ok is True and logged(t, "anchor"),
          f"logs={t.logs[-3:]}")

    # 6. 旧错误锚点 + 无 OCR 标签：应失败且不把菜单 ESC 关掉（复现旧根因边界）
    bad_profile = json.loads(json.dumps(profile))
    bad_profile["clicks"]["instance_exit"] = list(OLD_WRONG_EXIT)
    t = FakeTask(bad_profile, "instance_menu", drop_exit_label=True)
    ok = t._exit_instance()
    check("wrong anchor without label fails (old bug boundary)", ok is False)
    check("wrong anchor path does not toggle menu with esc",
          t.keys.count("esc") == 0 and t.screen == "instance_menu",
          f"keys={t.keys} screen={t.screen}")

    # 7. 菜单/确认弹窗遮罩下，找乘务员立即交回、不空扫 90s
    t = FakeTask(profile, "instance_menu")
    started = time.time()
    ok = t._interact_conductor(90)
    elapsed = time.time() - started
    check("_interact_conductor bails on menu", ok is False and elapsed < 1.0,
          f"elapsed={elapsed:.2f}s")
    check("_interact_conductor logs hand-off",
          logged(t, "检测到副本菜单/退出确认弹窗"))
    t = FakeTask(profile, "instance_menu")
    started = time.time()
    ok = t._walk_to_conductor(30)
    elapsed = time.time() - started
    check("_walk_to_conductor bails on menu", ok is False and elapsed < 1.0,
          f"elapsed={elapsed:.2f}s")

    # 8. _reenter_route 在退出确认弹窗界面直接走退出流程
    t = FakeTask(profile, "exit_confirm")
    check("_reenter_route handles exit_confirm", t._reenter_route() is True
          and t.screen == "route", f"screen={t.screen}")

    # 9. _ensure_route_screen / _leave_after_clear 从副本内回到路线图
    t = FakeTask(profile, "instance")
    check("_ensure_route_screen exits instance", t._ensure_route_screen() is True
          and t.screen == "route", f"screen={t.screen}")
    t = FakeTask(profile, "settlement")
    check("_leave_after_clear exits settlement", t._leave_after_clear(12) is True
          and t.screen == "route", f"screen={t.screen}")

    # ---- RAIL-02：2027-01 环期改版后的入口二段传送 ----

    # 10. profile 锚点与实机 OCR 标定一致
    tp_x, tp_y = profile["clicks"]["rail_detail_teleport"]
    check("profile rail_detail_teleport ≈ 实测传送按钮 (0.859,0.892)",
          abs(tp_x - TELEPORT_BTN[0]) < 0.005 and abs(tp_y - TELEPORT_BTN[1]) < 0.005,
          f"got=({tp_x},{tp_y})")

    # 11. 详情面板出现 → OCR 定位「传送」点击 → 落到路线图
    t = FakeTask(profile, "guide_detail")
    ok = t._rail_teleport_from_detail()
    check("detail panel: clicks teleport via ocr", ok is True, f"logs={t.logs[-2:]}")
    tp_clicks = [p for p in t.clicks if abs(p[0] - TELEPORT_BTN[0]) < 0.01]
    check("teleport click at measured position", bool(tp_clicks),
          f"clicks={t.clicks}")
    check("teleport click ends on route", t.screen == "route")

    # 12. 「传送」OCR 漏读 → 回退标定锚点
    t = FakeTask(profile, "guide_detail", drop_teleport=True)
    ok = t._rail_teleport_from_detail()
    check("teleport ocr miss falls back to anchor", ok is True
          and logged(t, "用锚点"), f"logs={t.logs[-2:]}")
    check("anchor click lands on route", t.screen == "route",
          f"clicks={t.clicks}")

    # 13. 行「前往」首次无响应 → 自动重点一次再点传送（复现实机两段失败链）
    t = FakeTask(profile, "guide_rows")
    ok = t._rail_teleport_from_detail()
    check("rows page: retry goto then teleport", ok is True,
          f"logs={t.logs[-3:]}")
    check("retry path re-clicked row goto",
          logged(t, "重试一次环线行「前往」"), f"logs={t.logs}")
    check("retry path ends on route", t.screen == "route",
          f"clicks={t.clicks}")
    row_clicks = [p for p in t.clicks if abs(p[1] - 0.4309) < 0.03]
    check("row goto clicked at measured position", len(row_clicks) >= 1,
          f"row_clicks={row_clicks}")

    # 14. 既无面板也无环线行（异常态）→ 返回 False 且不乱点
    t = FakeTask(profile, "instance")
    ok = t._rail_teleport_from_detail()
    check("no panel no rows: returns False without clicks",
          ok is False and t.clicks == [] and t.screen == "instance",
          f"clicks={t.clicks} screen={t.screen}")

    # 15. 行「前往」重试两次都无面板 → 旧 UI 兜底点 传送/确认（无匹配不乱点）
    t = FakeTask(profile, "guide_rows", drop_teleport=True)
    # 把行「前往」也丢掉模拟两代 UI 都不响应的极端态
    t.drop_goto = True
    orig_ocr = t.ocr

    def ocr_drop_goto(*_a, **_k):
        return [b for b in orig_ocr() if b.name != "前往"]

    t.ocr = ocr_drop_goto
    ok = t._rail_teleport_from_detail()
    check("extreme stuck state: helper returns False", ok is False)
    check("extreme stuck state: no blind clicks", t.clicks == [],
          f"clicks={t.clicks}")

    print(f"\n{PASS} passed, {FAIL} failed")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
