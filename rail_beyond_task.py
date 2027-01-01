"""轨外之境 · 特别路线 12 站自动挑战任务 (ok-script).

Design
------
The automation logic is stable; all screen-dependent data (OCR keywords,
template feature names, OCR zones and click anchors) lives in the sibling
``rail_beyond_profile.json``. Calibrating a new game patch therefore means
editing that JSON (plus regenerating templates), not rewriting this file.

Station lifecycle (confirmed against the real game, not guessed):

1. route map: read station cards, classify the seal row (gold = cleared,
   grey X = uncleared), pick the smallest uncleared station.
2. station detail: optional buff purchase, then 开始挑战.
3. instance: enemies do NOT exist until the character walks forward, so hold
   the walk key until the combat HUD appears (``_advance_until_combat``).
4. combat: ``combat_once`` is a real-time loop that drives the configured
   character move sets and the sound-triggered dodge - it is not a blocking
   "wait for the result" call.
5. the lower half repeats steps 3-4.
6. after both halves, sweep the camera 360 degrees, find the conductor sprite
   (乘务员精灵), click it and pick the configured chat option (return to route
   by default, so the outer loop keeps owning station selection).

Two execution paths are supported:

* MCP ``run_task``  -> reset_to_start() / verify_start_state() / run()
* ok-nte GUI task   -> run() only, so recovery and evidence setup happen here

Until the profile is marked ``calibrated``, the task runs in observation-only
mode by default: it captures frames, runs OCR, reports what it can see and
never clicks, buys, or starts a battle. This makes interface calibration safe.

Delivery: copy this file and rail_beyond_profile.json into
``<ok-nte>/ok_tasks/`` and the exported PNGs into
``<ok-nte>/ok_tasks/assets/templates/``. The packaged app wipes ``working/``
on update, so the master copy stays in ``C:\\OK-NTE\\.workbuddy\\rail_beyond``
and ``C:\\OK-NTE\\restore_rail_beyond.bat`` reinstalls it in one double-click.
"""

import json
import math
import os
import re
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from ok import Logger, TaskDisabledException
from ok.feature.Box import Box
from ok.util.config import Config

from src.combat.BaseCombatTask import BaseCombatTask, TeamSurvivalStatus
from src.tasks.NTEOneTimeTask import NTEOneTimeTask

logger = Logger.get_logger(__name__)

# 复用官方 TracklessRealmTask 的站内 HUD / 弹窗标定坐标（1920x1080 归一化）。
STATION_TITLE_BOX = (0.030, 0.248, 0.255, 0.300)  # 左上站名 HUD（上行线/下行线）
WAVE_BOX = (0.030, 0.295, 0.255, 0.375)  # 怪物波次 HUD
WAVE_NUMBER_BOX = (0.132, 0.290, 0.205, 0.335)  # 波次数字，不含下方挑战目标
DOOR_SCAN_BOX = (0.06, 0.10, 0.98, 0.92)
LEFT_DOOR_SCAN_BOX = (0.025, 0.20, 0.22, 0.92)
RE_WAVE_TEXT = re.compile(r"(\d{1,2})\s*/\s*(\d{1,2})")
# 行线（路线）：第 1~11 站是 上行线→下行线 两线；第 12 站「缄默环线终点站」
# 2027-01 改版后是 上行线→中行线→下行线 三条路线（详情页提示原文「本站分为
# 上、中、下三条路线，各路线分包计算通关用时」）。行线顺序即挑战顺序。
STATION_LINE_UP = "上行线"
STATION_LINE_MID = "中行线"
STATION_LINE_DOWN = "下行线"
STATION_LINES_TWO = (STATION_LINE_UP, STATION_LINE_DOWN)
STATION_LINES_THREE = (STATION_LINE_UP, STATION_LINE_MID, STATION_LINE_DOWN)
THREE_LINE_STATIONS = (12,)
# 站名 HUD 的「行/线」常被 OCR 吞掉，只认 上/中/下 前缀。
STATION_LINE_PREFIX = {
    STATION_LINE_UP: "上",
    STATION_LINE_MID: "中",
    STATION_LINE_DOWN: "下",
}
RE_STATION_LINE = {
    STATION_LINE_UP: re.compile(r"上\s*[行线]"),
    STATION_LINE_MID: re.compile(r"中\s*[行线]"),
    STATION_LINE_DOWN: re.compile(r"下\s*[行线]"),
}
# 行线在 profile clicks 里的键名后缀
STATION_LINE_CLICK_SUFFIX = {
    STATION_LINE_UP: "up",
    STATION_LINE_MID: "mid",
    STATION_LINE_DOWN: "down",
}


def parse_wave_text(text):
    """从波次计数区 OCR 文本解析 (已完成, 总数)，无效返回 None。

    与官方 TracklessRealmTask.parse_wave_text 一致：斜杠常被误读成数字
    （实测 2/2 -> 212/272），先按 N/M 正则；失败后仅当文本带「波次」标签
    时按「末位是总波数 M，其余是已完成 N」兜底，避免把大世界任务距离
    误当成波次。
    """
    if not text:
        return None
    text = text.replace(" ", "")
    match = RE_WAVE_TEXT.search(text)
    if match:
        try:
            done, total = int(match.group(1)), int(match.group(2))
        except ValueError:
            return None
        return (done, total) if 0 <= done <= total and total > 0 else None
    if "波次" not in text:
        return None
    digits = re.sub(r"\D", "", text.replace("怪物波次", ""))
    if not digits:
        return None
    try:
        total = int(digits[-1])
        done = int(digits[:-1])
    except ValueError:
        return None
    if done > total:
        done = int(digits[0])
    if total <= 0 or done > total:
        return None
    return (done, total)


def station_lines_for(number):
    """某站的行线顺序（按挑战顺序）：第 12 站三线（上→中→下），其余站两线。"""
    try:
        n = int(number)
    except (TypeError, ValueError):
        n = 0
    return STATION_LINES_THREE if n in THREE_LINE_STATIONS else STATION_LINES_TWO


def station_line_strict_match(text, want=STATION_LINE_DOWN):
    """严格校验：want 行线的正则命中，且文本里没有其它行线的前缀。

    转场瞬间 OCR 可能只读到半截/旧帧（比如刚切下行线时还带着上一条线的
    残影），只有整条行线名读全、且不含别条线的 上/中/下 前缀才算数。
    """
    if not text or want not in RE_STATION_LINE:
        return False
    for line, prefix in STATION_LINE_PREFIX.items():
        if line != want and prefix in text:
            return False
    return bool(RE_STATION_LINE[want].search(text))


def parse_station_line_text(text):
    """从站名 HUD OCR 文本识别行线（行字常被 OCR 丢掉，只认上/中/下前缀）。"""
    if not text:
        return None
    if "上" in text:
        return STATION_LINE_UP
    if "中" in text:
        return STATION_LINE_MID
    if "下" in text:
        return STATION_LINE_DOWN
    return None


def _patch_combat_detect_uncertain():
    """让 `combat_detect_uncertain` 按 uncertain_seconds 窗口自过期。

    **这是官方 `_ultimate_guard` 的永久死锁入口**（src/char/BaseChar.py:786）：

        if self.task.combat_detect_uncertain:
            self.logger.info("click_ultimate blocked by combat_detect_uncertain")
            while self.task.combat_detect_uncertain:     # ← 没有超时
                self.click_with_interval()
                self.sleep(0.1)

    而 `combat_detect_uncertain` 读的是 `CombatDetectState.uncertain`，
    实现是 `return self.uncertain_until is not None` —— **不看时钟**，只有
    `_update_combat_detect_state()` 在 `combat_detect.value is True` 时才会
    `reset()`。但这个 while 循环把主线程占住了，没人再去调 combat_detect，
    于是直到天荒地老也不会 reset。

    2026-11-15 00:00:19 实跑复现：日志停在「click_ultimate blocked by
    combat_detect_uncertain」，之后 25 分钟**一条 TaskExecutor 日志都没有**，
    只剩音频线程每 20 秒喊一次 "main thread should pause"（29 次），
    画面里角色站在第 8 站下行线、波次 0/1 不动。

    触发条件并不苛刻：上半场打完时镜头里已经没有怪 → `combat_detect` 漏检 →
    进入 UNCERTAIN（`uncertain_seconds` 默认 0.5s，官方意图就是"暂时不确定"）→
    下半场刚开、怪还没刷出来的空窗期里，planner 正好点了某个角色的大招。

    修法：把属性改成按窗口自过期（与 `CombatDetectPolicy.uncertain_seconds`
    的原意一致），全项目只有 BaseChar 这一个调用点，语义不变、只是不再永久粘住。
    """
    try:
        from src.combat.CombatCheck import CombatCheck
    except Exception as exc:  # pragma: no cover - 官方模块改名/重构时降级
        logger.warning(f"[轨外之境] combat_detect_uncertain 补丁跳过: {exc}")
        return
    if getattr(CombatCheck, "_rb_uncertain_patched", False):
        return

    def _uncertain(self):
        until = getattr(getattr(self, "combat_detect_state", None),
                        "uncertain_until", None)
        if until is None:
            return False
        return time.monotonic() < float(until)

    CombatCheck.combat_detect_uncertain = property(_uncertain)
    CombatCheck._rb_uncertain_patched = True
    logger.info("[轨外之境] 已修补 combat_detect_uncertain：按窗口自过期，避免 planner 死锁")


_patch_combat_detect_uncertain()

PROFILE_FILENAME = "rail_beyond_profile.json"
DIALOG_RETURN = "退出到路线图"
DIALOG_NEXT = "下一关"

BUFF_NONE = "不买"
BUFF_AUTO = "自动（关键词）"
BUFF_MODE_OFF = "不买"
BUFF_MODE_KEYWORD = "关键词自动"
BUFF_MODE_PLAN = "按站指定"
BUFF_TIERS = ("50", "100", "200", "不限")


class OverwriteBlocked(Exception):
    """Raised when a station already has a score and overwriting is disabled."""
DEFAULT_STAMP = {
    "offset_x": -100,
    "offset_y": 10,
    "width": 180,
    "height": 60,
    "warm_saturation": 110,
    "warm_value": 140,
    "warm_pixels_min": 120,
    "hue_low": 5,
    "hue_high": 45,
}

DEFAULT_PROFILE = {
    "calibrated": False,
    "keywords": {},
    "patterns": {},
    "zones": {"full": [0.0, 0.0, 1.0, 1.0]},
    "features": {},
    "clicks": {},
    "timings": {
        "screen_transition": 1.2,
        "click_settle": 0.35,
        "between_halves": 3.0,
        "post_settlement": 1.5,
    },
}


class RailBeyondTask(NTEOneTimeTask, BaseCombatTask):
    TASK_NAME = "轨外之境·特别路线"
    DESCRIPTION = "自动完成特别路线 12 站：跳过已通关站、按配置编队、可选买 buff、上下行线各打一场"

    CONF_BUFF_STATIONS = "购买buff的站"
    CONF_BUFF_PRIORITY = "buff优先级关键词"
    CONF_BUFF_MODE = "buff选择方式"
    CONF_BUFF_PLAN = "各站buff方案"
    CONF_BUFF_TIER = "buff价格档位"
    CONF_MAX_STATION = "最大站号"
    CONF_FORCE_STATION = "强制站号(0=自动)"
    CONF_ALLOW_OVERWRITE = "允许覆盖已有成绩"
    CONF_TIMEOUT = "单场战斗超时(秒)"
    CONF_RETRY = "每站重试次数"
    CONF_TEAM_MODE = "编队方式"
    CONF_PRESET_UP = "上行线预设队伍"
    CONF_PRESET_MID = "中行线预设队伍"
    CONF_PRESET_DOWN = "下行线预设队伍"
    CONF_DIALOG_CHOICE = "乘务员对话选择"
    CONF_DRY_RUN = "仅识别(不点击不战斗)"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = self.TASK_NAME
        self.description = self.DESCRIPTION
        self.profile = self._load_profile()
        self._dry = True
        self._run_directory = None
        self._station_log = []
        self._ocr_cache = None
        # 导航状态（模板缓存 / 小地图标定 / 标记最近一次出现的位置与时间）
        self._nav_tpl_cache = {}
        self._nav_last_seen = 0.0
        self._nav_last_y = 0.0
        self._mm_gain = None
        self._nav_progress_ocr_at = 0.0
        # executor 的 sleep/wait_until 每隔该秒数调用一次 sleep_check()；
        # 默认 -1（关闭）。开启后弹窗守护在刷怪/战斗等长循环内部也生效。
        self.sleep_check_interval = 1
        # 半场切换监视（复用官方 TracklessRealmTask.in_combat / _fight_station_line）
        self._watch_line_switch = False
        self._line_poll_at = 0.0
        self._line_watch_busy = False
        self._lower_handoff = False
        self._seen_lines = []
        self._current_station_line = None
        self._awaiting_lower_combat = False
        self._awaiting_line = None
        self._station_lines = STATION_LINES_TWO
        self._setup_config()

    @contextmanager
    def _station_sleep_checks(self):
        """MCP 脚本代跑时让宿主执行器线程轮询本任务的 sleep_check。

        复用官方同款：宿主（mcp:run_code 的 Task）阻塞在 sleep/wait_until
        期间，把它的 sleep_check 临时换成我们的弹窗守护，长战斗/长寻路里
        出现的 buff 说明弹窗也能被及时点掉。
        """
        executor = getattr(self, "executor", None)
        job = getattr(executor, "current_job", None)
        host = getattr(executor, "current_task", None)
        if (
            job is None
            or getattr(job, "name", None) != "mcp:run_code"
            or host is None
            or host is self
        ):
            yield
            return
        try:
            previous = (host.sleep_check, host.sleep_check_interval)
        except AttributeError:
            yield
            return
        host.sleep_check = self.sleep_check
        host.sleep_check_interval = self.sleep_check_interval
        try:
            yield
        finally:
            host.sleep_check, host.sleep_check_interval = previous

    def sleep_check(self):
        """全局弹窗守护（复用粉爪大劫案的后台轮询机制）。

        「寒光流转」当期 buff 说明弹窗会挡住一切输入；此前只在
        `_fight_station` 循环顶部检查，而刷怪寻路一走就是 25–50s，
        弹窗整个期间都没人管（00:51 实跑）。executor 每秒调用本方法，
        弹窗一出现就被点掉，任何阶段都不会被挡。
        """
        if self._dry:
            return
        try:
            if self._has("tutorial_popup"):
                self._log("检测到机制说明弹窗（后台守护），关闭")
                self._dismiss_tutorial()
        except Exception as exc:
            logger.debug(f"sleep_check popup guard failed: {exc}")

    # ------------------------------------------------------------------ config

    def load_config(self):
        """Keep a unique config file while the class stays named Task.

        The MCP runner requires a class literally named ``Task``, but
        ``Config(ClassName, ...)`` would then write configs/Task.json, which
        collides with every other custom task using the same class name.
        """
        self.config = Config(
            "RailBeyondTask", self.default_config, validator=self.validate
        )
        # 旧配置里可能留有已移除的 by_name；统一回退到 keep，避免 GUI 显示
        # 非法选项并在实战时走到已删除的分支。
        mode = str(self.config.get(self.CONF_TEAM_MODE, "keep") or "keep").strip()
        if mode not in ("keep", "preset"):
            logger.warning(f"[轨外之境] 编队方式 {mode!r} 已移除，回退为 keep")
            self.config[self.CONF_TEAM_MODE] = "keep"

    def _setup_config(self):
        defaults = {}
        defaults.update(
            {
                self.CONF_BUFF_STATIONS: [],
                self.CONF_BUFF_PRIORITY: "攻击,暴击,增伤,伤害",
                self.CONF_BUFF_MODE: BUFF_MODE_KEYWORD,
                self.CONF_BUFF_PLAN: "",
                self.CONF_BUFF_TIER: "100",
                **{
                    self._line_buff_key(number, line, tier): BUFF_AUTO
                    for number in range(1, 13)
                    for line in station_lines_for(number)
                    for tier in BUFF_TIERS
                },
                self.CONF_MAX_STATION: 12,
                self.CONF_FORCE_STATION: 0,
                self.CONF_ALLOW_OVERWRITE: False,
                self.CONF_TIMEOUT: 560,
                self.CONF_RETRY: 2,
                self.CONF_TEAM_MODE: "keep",
                self.CONF_PRESET_UP: "1",
                self.CONF_PRESET_MID: "3",
                self.CONF_PRESET_DOWN: "2",
                self.CONF_DIALOG_CHOICE: DIALOG_RETURN,
                self.CONF_DRY_RUN: True,
            }
        )
        self.default_config.update(defaults)

        # Dropdown / multi-select options MUST be strings: the GUI translates
        # every option via QCoreApplication.translate(context, key), which
        # raises TypeError for int keys and takes the whole window down.
        station_numbers = [str(number) for number in range(1, 13)]
        line_buff_rules = {
            number: [
                self._line_buff_key(int(number), line, tier)
                for line in station_lines_for(int(number))
                for tier in BUFF_TIERS
            ]
            for number in station_numbers
        }
        # LabelAndMultiSelection exposes check_boxes, so ticking a station
        # refreshes sub-config visibility immediately. ModifyListItem (the old
        # options_available widget) has no such signal.
        self.config_type[self.CONF_BUFF_STATIONS] = {
            "type": "multi_selection",
            "options": station_numbers,
            "sub_configs": line_buff_rules,
        }
        for number in range(1, 13):
            for line in station_lines_for(number):
                for tier in BUFF_TIERS:
                    self.config_type[self._line_buff_key(number, line, tier)] = {
                        "type": "drop_down",
                        "options": self._buff_labels(tier),
                    }
        # Superseded by the per-station dropdowns. Keep the keys so existing
        # config files still load, but hide them from the GUI.
        self.config_type[self.CONF_BUFF_MODE] = {
            "type": "drop_down",
            "options": [BUFF_MODE_OFF, BUFF_MODE_KEYWORD, BUFF_MODE_PLAN],
            "hidden": True,
        }
        self.config_type[self.CONF_BUFF_PLAN] = {"hidden": True}
        self.config_type[self.CONF_BUFF_TIER] = {
            "type": "drop_down",
            "options": list(BUFF_TIERS),
            "sub_configs": {
                tier: [
                    self._line_buff_key(number, line, tier)
                    for number in range(1, 13)
                    for line in station_lines_for(number)
                ]
                for tier in BUFF_TIERS
            },
        }
        self.config_type[self.CONF_MAX_STATION] = {"min": 1, "max": 12}
        self.config_type[self.CONF_FORCE_STATION] = {"min": 0, "max": 12}
        self.config_type[self.CONF_TIMEOUT] = {"min": 120, "max": 590}
        self.config_type[self.CONF_RETRY] = {"min": 0, "max": 3}
        self.config_type[self.CONF_TEAM_MODE] = {
            "type": "drop_down",
            "options": ["keep", "preset"],
            "sub_configs": {
                "keep": [],
                "preset": [self.CONF_PRESET_UP, self.CONF_PRESET_MID, self.CONF_PRESET_DOWN],
            },
        }
        for key in (self.CONF_PRESET_UP, self.CONF_PRESET_MID, self.CONF_PRESET_DOWN):
            self.config_type[key] = {"type": "drop_down", "options": ["1", "2", "3", "4", "5", "6"]}
        self.config_type[self.CONF_DIALOG_CHOICE] = {
            "type": "drop_down",
            "options": [DIALOG_RETURN, DIALOG_NEXT],
        }

        self.config_description.update(
            {
                self.CONF_BUFF_STATIONS: "勾选要买 buff 的站号；勾选后会展开该站各条行线（普通站上/下行线，第 12 站上/中/下行线）的 buff 选择框。全部不勾=全程不买",
                self.CONF_BUFF_PRIORITY: "逗号分隔的关键词，按优先级挑 buff；匹配卡片名称或效果文字",
                self.CONF_BUFF_MODE: "不买=全程不进补给站；关键词自动=在上方站号里按关键词挑；按站指定=用下方方案逐站逐线指定",
                self.CONF_BUFF_PLAN: "（已废弃）保留仅为兼容旧配置文件；请改用「购买buff的站」勾选后展开的站内下拉",
                self.CONF_BUFF_TIER: "50=全被动小增益；100/200=更强增益（200 含主动 buff）；不限=全部档位。下方每站 buff 下拉只显示当前档位的选项",
                self.CONF_MAX_STATION: "打到第几站结束；特别路线当前为 12 站",
                self.CONF_FORCE_STATION: "0=自动找首个未通关站；1-12=强制只打该站（用于重打或验证，会覆盖已有成绩）",
                self.CONF_ALLOW_OVERWRITE: "关闭时检测到「是否覆盖挑战成绩」就停下来，不覆盖已有分数（保护已拿到的印章）",
                self.CONF_TIMEOUT: "单场战斗上限，须小于游戏内 600 秒硬时限",
                self.CONF_RETRY: "团灭或识别失败时，同一站最多重试几次",
                self.CONF_TEAM_MODE: "keep=沿用游戏内已配好的队伍(最稳)；preset=一键套用预设队伍1-6",
                self.CONF_PRESET_UP: "preset 模式下，上行线套用第几套预设队伍（游戏内共 1-6 套）",
                self.CONF_PRESET_MID: "preset 模式下，中行线套用第几套预设队伍（仅第 12 站三线生效）",
                self.CONF_PRESET_DOWN: "preset 模式下，下行线套用第几套预设队伍（游戏内共 1-6 套）",
                self.CONF_DIALOG_CHOICE: "打完一站后和乘务员对话时选什么：退出到路线图=回到站点列表由脚本挑下一个未通关站（推荐）；下一关=直接继续",
                self.CONF_DRY_RUN: "开启时只截图/OCR/写报告，不点击、不买 buff、不进战斗；界面标定完成后关闭",
                **{
                    self._line_buff_key(n, line, tier):
                        f"第 {n} 站 {line}（{tier} 档）：不买=跳过；自动（关键词）=按上方优先级挑；其余=精确指定该 buff"
                    for n in range(1, 13)
                    for line in station_lines_for(n)
                    for tier in BUFF_TIERS
                },
            }
        )

    @staticmethod
    def _line_buff_key(number, line, tier=None):
        suffix = "" if tier is None else f"_{tier}"
        return f"第{number}站-{line}buff{suffix}"

    def _buff_catalog(self):
        return list(self.profile.get("buff_catalog") or [])

    def _buff_labels(self, tier=None):
        labels = [BUFF_NONE, BUFF_AUTO]
        for item in self._buff_catalog():
            label = item.get("label")
            if not label or label in labels:
                continue
            prices = item.get("prices") or (
                [item["price"]] if item.get("price") else []
            )
            if tier and tier != "不限" and int(tier) not in prices:
                continue
            labels.append(label)
        return labels

    def _conf(self, key, default=None):
        try:
            return self.config.get(key, default)
        except Exception:
            return default

    def _max_station(self):
        return int(self._conf(self.CONF_MAX_STATION, 12) or 12)

    def _buff_stations(self):
        try:
            return {int(item) for item in (self._conf(self.CONF_BUFF_STATIONS, []) or [])}
        except Exception:
            return set()

    def _buff_priority(self):
        raw = str(self._conf(self.CONF_BUFF_PRIORITY, "") or "")
        return [word.strip() for word in raw.split(",") if word.strip()]

    # --------------------------------------------------------------- artifacts

    def _run_dir(self):
        provided = getattr(self, "artifact_directory", None)
        if provided:
            path = Path(provided)
        else:
            path = (
                Path(os.getcwd())
                / "logs"
                / "rail_beyond"
                / datetime.now().strftime("%Y%m%d_%H%M%S")
            )
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _write_report(self, payload):
        if self._run_directory is None:
            return
        try:
            target = self._run_directory / "state_report.json"
            target.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2, default=str),
                encoding="utf-8",
            )
        except Exception as exc:
            logger.warning(f"report write failed: {exc}")

    def _evidence(self, tag):
        # Evidence marks a state transition: drop cached OCR so the next
        # recognition pass sees the new frame.
        self._ocr_cache = None
        try:
            self.screenshot(f"rb_{tag}")
        except Exception as exc:
            logger.debug(f"evidence screenshot failed: {exc}")

    def _log(self, message):
        self.log_info(f"[轨外之境] {message}")

    # ------------------------------------------------------------------ vision

    # ok-script namespaces template features that come from ok_import plugins
    # as "<plugin-id>/<feature>". The task's profile uses plain names, so the
    # plugin build adapts those names at load time. Keep in sync with the
    # manifest file_name and the ok_import directory name.
    PLUGIN_FEATURE_NAMESPACE = "nte-railbeyond"

    def _plugin_namespaced_profile(self, profile):
        """Prefix feature names so bundled templates resolve inside a plugin."""
        namespace = self.PLUGIN_FEATURE_NAMESPACE

        def namespaced(value):
            if isinstance(value, str) and value and "/" not in value:
                return f"{namespace}/{value}"
            return value

        features = dict(profile.get("features") or {})
        profile["features"] = {
            key: namespaced(value) for key, value in features.items()
        }
        anchors = dict(profile.get("feature_anchors") or {})
        profile["feature_anchors"] = {
            namespaced(key): value for key, value in anchors.items()
        }
        conductor = dict(profile.get("conductor_detect") or {})
        templates = conductor.get("templates")
        if templates:
            conductor["templates"] = [namespaced(item) for item in templates]
            profile["conductor_detect"] = conductor
        return profile

    def _load_profile(self):
        try:
            path = Path(__file__).with_name(PROFILE_FILENAME)
            if path.exists():
                loaded = json.loads(path.read_text(encoding="utf-8"))
                merged = dict(DEFAULT_PROFILE)
                merged.update(loaded)
                return self._plugin_namespaced_profile(merged)
        except Exception as exc:
            logger.warning(f"profile load failed, using defaults: {exc}")
        return dict(DEFAULT_PROFILE)

    def _zone(self, name):
        zone = self.profile.get("zones", {}).get(name)
        return zone or [0.0, 0.0, 1.0, 1.0]

    def _full_texts(self):
        """Run full-frame OCR once per observation and reuse it for every zone.

        OCR boxes carry coordinates in the original frame, so region filtering is
        just a geometric test instead of another expensive inference pass.

        运行时 OCR 引擎会间歇性抛异常（00:48 日志抓到过 "full-frame ocr
        failed: Signal source has been deleted"），旧版把异常吞掉后缓存
        空列表，导致连续 6 次读不到站点（11:56-11:57 实跑）。现在：
        异常时重试 2 次，全部失败才返回空，且空结果不缓存。
        """
        if self._ocr_cache is not None:
            return self._ocr_cache
        for attempt in range(3):
            try:
                boxes = self.ocr(log=False)
            except Exception as exc:
                logger.warning(f"full-frame ocr failed (attempt {attempt + 1}): {exc}")
                boxes = None
            if boxes:
                self._ocr_cache = [
                    (str(getattr(box, "name", "")), box) for box in boxes
                ]
                return self._ocr_cache
            if attempt < 2:
                self.sleep(0.4)
        return []

    def _texts(self, zone="full"):
        all_texts = self._full_texts()
        if zone == "full":
            return list(all_texts)
        z = self._zone(zone)
        frame = self.frame
        if frame is None:
            return []
        height, width = frame.shape[:2]
        x0, y0 = z[0] * width, z[1] * height
        x1, y1 = z[2] * width, z[3] * height
        selected = []
        for text, box in all_texts:
            cx = getattr(box, "x", 0) + getattr(box, "width", 0) / 2
            cy = getattr(box, "y", 0) + getattr(box, "height", 0) / 2
            if x0 <= cx <= x1 and y0 <= cy <= y1:
                selected.append((text, box))
        return selected

    def _joined(self, zone="full"):
        return " ".join(text for text, _ in self._texts(zone) if text)

    def _matched(self, group, zone="full"):
        words = self.profile.get("keywords", {}).get(group, [])
        text = self._joined(zone)
        return [word for word in words if word in text]

    def _has(self, group, zone="full"):
        return bool(self._matched(group, zone))

    def _pattern(self, name):
        try:
            return re.compile(self.profile.get("patterns", {})[name])
        except Exception:
            return None

    def _ocr_region(self, region, name, **kwargs):
        """官方同款：按归一化区域做一次局部 OCR，返回 Box 列表。"""
        try:
            boxes = self.ocr(
                box=self.box_of_screen(*region, name=name), log=False, **kwargs
            )
        except Exception as exc:
            logger.debug(f"ocr region {name} failed: {exc}")
            return []
        return boxes or []

    def _read_station_line(self, strict=False, want=None):
        """读取左上站名 HUD 的行线（上行线/中行线/下行线）。

        strict=True 时只认 want 指定的那条行线（默认下行线，保持官方旧口径）：
        目标行线正则命中且文本里没有其它行线的前缀，避免转场瞬间单帧 OCR 误判。
        """
        boxes = self._ocr_region(STATION_TITLE_BOX, "station_title")
        text = "".join(str(getattr(box, "name", "")) for box in boxes)
        if strict:
            target = want or STATION_LINE_DOWN
            return target if station_line_strict_match(text, target) else None
        return parse_station_line_text(text)

    def _feature(self, name, anchored=True):
        feature = self.profile.get("features", {}).get(name)
        if not feature:
            return None
        try:
            box = self.find_one(feature, threshold=0.85)
        except Exception as exc:
            logger.debug(f"feature {feature} lookup failed: {exc}")
            return None
        if box is None:
            return None
        if not anchored:
            # Camera-dependent targets (the conductor sprite) can appear
            # anywhere, so the calibrated-position check must be skipped.
            return box
        # The UI layout is fixed per resolution, so a match far away from the
        # calibrated position is a look-alike somewhere else on screen.
        expected = self.profile.get("feature_anchors", {}).get(feature)
        frame = self.frame
        if expected and frame is not None:
            height, width = frame.shape[:2]
            cx = (getattr(box, "x", 0) + getattr(box, "width", 0) / 2) / width
            cy = (getattr(box, "y", 0) + getattr(box, "height", 0) / 2) / height
            tolerance = float(self.profile.get("feature_tolerance", 0.04))
            if abs(cx - expected[0]) > tolerance or abs(cy - expected[1]) > tolerance:
                logger.debug(
                    f"feature {name} matched at ({cx:.3f},{cy:.3f}) but expected "
                    f"{expected}, treated as a look-alike"
                )
                return None
        return box

    def _click_xy(self, xy, tag):
        if self._dry:
            self._log(f"[dry] 跳过点击 {tag} @ {xy}")
            return False
        settle = float(self.profile["timings"].get("click_settle", 0.35))
        # BaseNTETask sets DEFAULT_MOVE = False. Under PostMessageInteraction
        # that skips the real WM_MOUSEMOVE, so UE hover-driven widgets (the
        # supply + slot, modal buttons) never receive the click. A/B verified:
        # move=False -> shop stays closed; move=True -> opens immediately.
        # The `name` argument is irrelevant here (logging only).
        self.click(float(xy[0]), float(xy[1]), after_sleep=settle, move=True)
        self._ocr_cache = None
        return True

    def _click_feature(self, name, fallback_xy=None, tag=None):
        tag = tag or name
        box = self._feature(name)
        if box is not None and not self._dry:
            self.click_box(
                box, after_sleep=float(self.profile["timings"].get("click_settle", 0.35)),
                move=True,
            )
            self._ocr_cache = None
            return True
        if fallback_xy:
            return self._click_xy(fallback_xy, tag)
        self._log(f"找不到 {name} 的可点击位置")
        return False

    def _line_click(self, pattern, line, number=None):
        """按行线取点击坐标：优先站专属键（如 supply_entry_mid_12），其次通用键。

        pattern 里用 `{line}` 占位，line 是 上行线/中行线/下行线，对应
        profile.clicks 的 up/mid/down 后缀。没有标定时返回 None。
        """
        suffix = STATION_LINE_CLICK_SUFFIX.get(line)
        if not suffix:
            return None
        clicks = self.profile.get("clicks", {})
        key = pattern.format(line=suffix)
        if number is not None:
            specific = clicks.get(f"{key}_{int(number)}")
            if specific:
                return specific
        return clicks.get(key)

    # ---------------------------------------------------------------- combat
    # 官方 CombatCheck 的战斗判据在轨外之境上会系统性漏掉 boss，但状态机
    # 本身是对的。2026-11-14 19:59:24 帧（第 8 站下行线，画面顶部「Lv.79
    # 拖车轴」红色长血条、左侧「怪物波次 1/1」）实测：
    #     has_health_bar() -> False   红色矩形 409x11，官方窗口 100..200 x 3..9
    #     find_lv()        -> []      Lv 指纹未命中
    #     find_target()    -> []      OpenVINO 轮廓分析失败
    # 三条全灭后 `combat_detect` 返回 False → CombatDetect UNCERTAIN →
    # 0.5s 后 `_recover_or_end_combat` → `target_enemy` 重试 2s 仍全灭 →
    # `reset_to_false()`：框架自己关掉战斗会话，planner 不再 perform()，
    # 只剩独立线程的声音闪避继续工作。用户现象正是「血条出来了却站着挨打」
    # 和「自动战斗打一会儿就停，只剩闪避」。
    #
    # 处理方式：不重写状态机，只把缺失的那条视觉证据接进官方两个挂钩
    # （combat_detect / in_combat）。"战斗结束"不插手——官方
    # `_recover_or_end_combat` 的「target_enemy 连续 2s 找不到敌人」就是
    # 正确的脱战判据，和手动模式的 AutoCombatTask 一致。

    def _enemy_health_bar(self):
        """放宽版敌人血条检测，返回命中的 Box 列表（空 = 没有）。

        与官方 `_find_red_health_bar` 同一套两级过滤（HSV 高饱和高亮 + BGR
        红色区间 + 95% 填充率），只把矩形窗口从 100..200 宽 / 3..9 高放宽到
        80..min(0.5W, 900) / 3..45，并要求细长条（宽高比 >= 5）来排掉红点、
        圆形图标这类 UI。

        阈值来源：官方 `CombatCheck.enemy_health_hsv = (0,190,175)..(179,255,255)`
        与 `enemy_health_color_red = r210-255 / g20-80 / b20-100`。

        84 张历史帧实测：6 张真战斗帧全中（含 409x11 的 boss 长血条、
        113~166x7 的小怪血条），活动列表 / 站点详情 / 结算页等负样本零误报。
        """
        frame = self.frame
        if frame is None:
            return []
        height, width = frame.shape[:2]
        y0, y1 = int(height * 0.02), int(height * 0.85)
        x0, x1 = int(width * 0.05), int(width * 0.95)
        if y1 - y0 < 10 or x1 - x0 < 10:
            return []
        roi = frame[y0:y1, x0:x1]
        try:
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            mask = cv2.inRange(
                hsv, np.array([0, 190, 175]), np.array([179, 255, 255])
            )
            red = cv2.inRange(
                roi, np.array([20, 20, 210]), np.array([100, 80, 255])
            )
            mask = cv2.bitwise_and(mask, red)
        except Exception as exc:
            logger.debug(f"health bar mask failed: {exc}")
            return []

        # 血量很低时红条只剩几十像素：2026-11-14 21:51 实跑第 12 站
        # boss 血条宽度 468 -> 389 -> 349 -> 209 -> 181 -> 107 -> 92 -> 80，
        # 80 就是旧下限——最后一段血完全检测不到，只能靠官方判据兜（而官方
        # 判据在 boss 长血条上本来就漏）。下限放到 40，小条的宽高比要求降到
        # 3.0（11px 高的 40px 条 = 3.6），大条仍要求 5.0 以排掉红点/图标。
        min_w = max(40, int(width * 40 / 2560))
        max_w = min(int(width * 0.5), 900)
        max_h = max(6, int(height * 45 / 1440))
        narrow_ratio = 3.0 if width >= 1600 else 2.6
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        hits = []
        for contour in contours:
            x, y, box_w, box_h = cv2.boundingRect(contour)
            if box_w < min_w or box_h < 3 or box_h > max_h or box_w > max_w:
                continue
            ratio = box_w / float(max(1, box_h))
            if ratio < (narrow_ratio if box_w < int(width * 0.06) else 5.0):
                continue
            patch = mask[y : y + box_h, x : x + box_w]
            if patch.size == 0:
                continue
            if float(np.count_nonzero(patch)) / patch.size < 0.95:
                continue
            hits.append(Box(x0 + x, y0 + y, box_w, box_h, name="enemy_health_bar"))
        return hits

    def _enemy_health_bar_cached(self, interval=0.30):
        """`_enemy_health_bar()` 的 0.3s 缓存版（会被逐帧调用）。"""
        now = time.time()
        if now - getattr(self, "_hp_at", 0.0) >= interval:
            self._hp_at = now
            self._hp_val = bool(self._enemy_health_bar())
        return bool(getattr(self, "_hp_val", False))

    def has_health_bar(self):
        """官方钩子：把放宽版血条并入官方 has_health_bar()。

        官方 `_try_enter_combat` / `_check_active_combat` / `target_enemy`
        都直接调用本方法（不经过我们的 combat_detect），此前 boss 长血条
        (409x11) 会被官方 100..200x3..9 窗口漏掉；覆盖此钩子后官方链路
        自己就能看到血条，不再只靠 in_combat() 里的事后兜底。
        """
        try:
            if super().has_health_bar():
                return True
        except Exception as exc:
            logger.debug(f"official has_health_bar failed: {exc}")
        return self._enemy_health_bar_cached()

    def is_boss(self):
        """官方 Boss 判定（顶部 Lv.xx 模板）+ 长血条兜底。"""
        try:
            if super().is_boss():
                return True
        except Exception as exc:
            logger.debug(f"official is_boss failed: {exc}")
        return False

    def combat_detect(self, frame=None, target=True, lv=True, force=False):
        """官方 combat_detect + 放宽血条 / Boss 兜底。

        官方 `_check_active_combat` 在判据全灭后会走 `_recover_or_end_combat`
        → `target_enemy` → `combat_detect`，失败即 `reset_to_false()` 退出战斗。
        官方 lv / target 两条路在 boss 上都会漏（见上方实测），把 Boss 模板
        与放宽血条接进来，战斗就不会打一半被框架关掉。
        """
        try:
            if self.is_boss():
                return True
        except Exception as exc:
            logger.debug(f"is_boss check failed: {exc}")
        try:
            if super().combat_detect(frame=frame, target=target, lv=lv, force=force):
                return True
        except Exception as exc:
            logger.debug(f"official combat_detect failed: {exc}")
        return self._enemy_health_bar_cached()

    # ── 官方 TracklessRealmTask 同款：屏外红骷髅转向 + 后台输入 ──────────
    def _enemy_skull_templates(self, height):
        cache = getattr(self, "_enemy_skull_cache", None)
        if cache is None:
            cache = {}
            self._enemy_skull_cache = cache
        key = int(height)
        if key in cache:
            return cache[key]
        templates = ()
        try:
            from ok import get_path_relative_to_exe
            from src.Labels import Labels

            path = get_path_relative_to_exe(
                "assets",
                "templates",
                f"{Labels.trackless_enemy_indicator.value}_1920x1080_224_626.png",
            )
            image = cv2.imread(path)
            if image is not None:
                skull = image[6:38, 5:37, 2]
                sizes = [round(px * height / 1080) for px in (28, 31, 34)]
                templates = tuple(
                    cv2.resize(skull, (s, s), interpolation=cv2.INTER_AREA)
                    for s in sizes
                    if s > 0
                )
        except Exception as exc:
            logger.debug(f"enemy skull templates unavailable: {exc}")
            templates = ()
        cache[key] = templates
        return templates

    def _find_enemy_direction(self):
        """按屏外红色骷髅指示器返回短步方向 w/a/s/d；没有则 None。

        复用官方 TracklessRealmTask.enemy_direction（L179-212）：先按红色
        掩码找 9~19px 的小方块（排除屏幕中心），再用三种尺寸的骷髅模板做
        TM_CCOEFF_NORMED 校验（阈值 0.72），按最可信的屏外方位决定方向。
        怪在镜头侧面/背后时，先转镜头再进战，避免原地空挥/挨打。
        """
        frame = self.frame
        if frame is None:
            return None
        height, width = frame.shape[:2]
        templates = self._enemy_skull_templates(height)
        if not templates:
            return None
        try:
            small = cv2.resize(frame, (960, 540), interpolation=cv2.INTER_LINEAR)
            mask = cv2.inRange(small, (55, 45, 150), (225, 215, 255))
            red = cv2.subtract(
                cv2.extractChannel(small, 2), cv2.extractChannel(small, 1)
            )
            mask &= cv2.inRange(red, 32, 180)
            contours, _ = cv2.findContours(
                mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
        except Exception as exc:
            logger.debug(f"enemy direction mask failed: {exc}")
            return None
        radius = round(25 * height / 1080)
        best = 0.72
        direction = None
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if not (9 <= w <= 19 and 9 <= h <= 19 and abs(w - h) <= 5):
                continue
            dx, dy = x + w / 2 - 480, y + h / 2 - 270
            if abs(dx) < 270 and abs(dy) < 135:
                continue
            cx, cy = round((dx + 480) * width / 960), round((dy + 270) * height / 540)
            patch = frame[
                max(0, cy - radius):cy + radius, max(0, cx - radius):cx + radius, 2
            ]
            if min(patch.shape) < templates[-1].shape[0]:
                continue
            try:
                score = max(
                    cv2.matchTemplate(patch, template, cv2.TM_CCOEFF_NORMED).max()
                    for template in templates
                )
            except Exception:
                continue
            if score > best:
                best = score
                if abs(dx) > abs(dy):
                    direction = "a" if dx < 0 else "d"
                else:
                    direction = "w" if dy < 0 else "s"
        return direction

    def _tap_direction_short(self, key, seconds=0.18):
        """短按方向键只发窗口消息（不激活窗口）；失败退回普通 send_key。"""
        interaction = getattr(getattr(self, "executor", None), "interaction", None)
        if interaction is not None and hasattr(interaction, "send_key_down"):
            try:
                key_name = (
                    self.validate_key(key) if hasattr(self, "validate_key") else key
                )
                self.executor.reset_scene()
                if interaction.send_key_down(key_name, activate=False) is not False:
                    try:
                        self.sleep(seconds)
                    finally:
                        interaction.send_key_up(key_name)
                    return True
            except Exception as exc:
                logger.debug(f"background tap failed: {exc}")
        try:
            self.send_key(key, down_time=seconds)
            return True
        except Exception as exc:
            logger.debug(f"fallback tap failed: {exc}")
            return False

    def _middle_click_background(self, down_time=0.02):
        """给游戏窗口 post 中键消息，不移动真实鼠标、不抢焦点。"""
        interaction = getattr(getattr(self, "executor", None), "interaction", None)
        if interaction is None or not hasattr(interaction, "post"):
            return False
        try:
            import win32api
            import win32con

            with interaction._input_lock:
                x = round(interaction.capture.width * 0.5)
                y = round(interaction.capture.height * 0.5)
                pos = win32api.MAKELONG(x, y)
                hwnd = interaction.hwnd
                if not interaction.post(
                    win32con.WM_MBUTTONDOWN, win32con.MK_MBUTTON, pos, hwnd=hwnd
                ):
                    return False
                try:
                    time.sleep(down_time)
                finally:
                    released = interaction.post(
                        win32con.WM_MBUTTONUP, 0, pos, hwnd=hwnd
                    )
                return bool(released)
        except Exception as exc:
            logger.debug(f"background middle click failed: {exc}")
            return False

    def middle_click(self, *args, **kwargs):
        """常规回中（无参/只带 after_sleep）优先后台 post，失败退回官方实现。"""
        if args or kwargs.keys() - {"after_sleep"}:
            return super().middle_click(*args, **kwargs)
        executor = getattr(self, "executor", None)
        if executor is not None:
            try:
                executor.reset_scene()
            except Exception:
                pass
        posted = self._middle_click_background()
        if not posted:
            return super().middle_click(*args, **kwargs)
        after_sleep = kwargs.get("after_sleep", 0)
        if after_sleep and after_sleep > 0:
            self.sleep(after_sleep)
        return posted

    def _turn_to_enemy(self, key):
        if self._tap_direction_short(key, 0.18):
            self.middle_click(after_sleep=0.3)

    def target_enemy(self, wait=True, lv=True, turn=False):
        """锁敌前若画面内既无血条也无 Lv，先按屏外骷髅方向转镜头。

        与官方 TracklessRealmTask.target_enemy 一致：避免怪在镜头外时
        一直等 target_enemy 超时后判脱战。
        """
        try:
            if (
                wait
                and turn
                and self.is_in_team()
                and not self.has_health_bar()
                and not self.find_lv()
            ):
                key = self._find_enemy_direction()
                if key:
                    self._turn_to_enemy(key)
                    turn = False
        except Exception as exc:
            logger.debug(f"turn to enemy before target failed: {exc}")
        return super().target_enemy(wait=wait, lv=lv, turn=turn)

    def in_combat(self):
        """官方 in_combat + 血条兜底（解决「血条出来了却没反应」）。

        `_try_enter_combat` 的入场信号是 `is_boss() or find_lv() or has_health_bar()`
        —— 三条都是官方原版，不经过本类的 `combat_detect`，boss 长血条必漏，
        于是返回 None：角色站在怪堆里却「不在战斗」，只能站着挨打。

        这里在官方判定为「不在战斗」但血条确实在屏幕上时，自己补一次
        `load_chars()` 并把 `_in_combat` 置位；后续每轮仍由官方
        `_check_active_combat` 复核，血条消失就会被 `reset_to_false()` 收回。
        """
        # 半场切换监视（复用官方 TracklessRealmTask.in_combat，扩成多条行线）：
        # 当前半场交战时每 0.3s 用严格 OCR 看一眼站名 HUD；发现「下一条行线」
        # （普通站是下行线；第 12 站三线先中行线再下行线）先等 0.3s 取新帧复核，
        # 确认后按正常路径结束旧战斗，交给外层重置队伍并重新识别。
        # 必须在通用战斗判定之前检查。
        if self._watch_line_switch and not self._lower_handoff:
            want = (
                self._watch_line_switch
                if isinstance(self._watch_line_switch, str)
                else STATION_LINE_DOWN
            )
            now = time.time()
            if (
                not self._line_watch_busy
                and now - self._line_poll_at >= 0.3
            ):
                self._line_poll_at = now
                self._line_watch_busy = True
                try:
                    if self._read_station_line(strict=True, want=want) == want:
                        # 候选出现时先暂停旧出招，再用新画面复核，避免单帧误判。
                        self.sleep(0.3)
                        self.next_frame()
                        self._ocr_cache = None
                        candidate = self._read_station_line(strict=True, want=want) == want
                        self._line_poll_at = time.time()
                        self._lower_handoff = candidate
                        if candidate:
                            self._log(f"检测到{want}，结束上半场旧战斗并准备重新识别队伍")
                except Exception as exc:
                    logger.debug(f"line switch watch failed: {exc}")
                finally:
                    self._line_watch_busy = False
        if self._lower_handoff:
            # 抛出官方 NotInCombatException，让 combat_once 走正常收尾路径，
            # 先保留旧角色供 combat_end 清理。
            handoff = (
                self._watch_line_switch
                if isinstance(self._watch_line_switch, str)
                else STATION_LINE_DOWN
            )
            self.raise_not_in_combat(f"检测到{handoff}，结束旧战斗并重新识别队伍")
        try:
            value = super().in_combat()
        except Exception as exc:
            logger.debug(f"official in_combat failed: {exc}")
            value = False
        if value:
            self._log_combat_source("官方判据")
            return True
        if self._dry or not self._enemy_health_bar_cached():
            self._log_combat_source("无")
            return False
        if not getattr(self, "_in_combat", False):
            # load_chars 会重跑队伍 OCR，别在血条一直可见但识别失败时逐帧重试。
            now = time.time()
            if now - getattr(self, "_load_chars_at", 0.0) < 3.0:
                return False
            self._load_chars_at = now
            if getattr(self, "chars", None):
                # 角色对象已经在手：**绝不重建**。官方 planner 的 cycle 以
                # id(char) 为键（src/combat/planner/runtime.py context_for），
                # 重建 chars 会让旧 cycle 的上下文全部失效，随后
                # `perform -> switch_next_char -> decide_switch` 抛
                # ValueError: character does not belong to the current planner
                # cycle ——2026-11-14 21:52 实跑就是这样整个任务崩掉的。
                # 这里只把战斗标志置位，会话/角色交给官方状态机自己维护。
                self._in_combat = True
            else:
                try:
                    self._in_combat = bool(self.load_chars())
                except Exception as exc:
                    logger.debug(f"load_chars failed: {exc}")
                    self._in_combat = False
            if self._in_combat:
                self._log("血条可见但官方战斗检测未命中，直接进入战斗")
        self._log_combat_source("血条兜底" if self._in_combat else "血条但入场失败")
        return bool(getattr(self, "_in_combat", False))

    def _log_combat_source(self, source):
        """状态变化时才写一行，避免 end_condition 逐帧调用刷屏。

        下一轮实跑可以直接从日志读出「官方三判据 vs 放宽血条」谁在起作用，
        不用再靠离线推断。
        """
        if getattr(self, "_combat_source", None) == source:
            return
        self._combat_source = source
        self._log(f"战斗判定来源: {source}")

    def _is_in_combat(self):
        # NOTE: self._in_combat is a framework-owned boolean state flag, so the
        # helper must not share that name.
        try:
            raw = bool(self.in_combat())
        except Exception:
            return False
        if not raw:
            return False
        # 刚清过一次「僵尸战斗态」：在怀疑窗口内必须真的看见敌人（血条 /
        # 波次推进）才承认战斗。否则 `scene.set_in_combat()` 的缓存会立刻把
        # 状态位又置回 True，行走分支永远进不去，退化成 8 秒一轮的空转。
        if time.time() < getattr(self, "_combat_suspect_until", 0.0):
            return self._combat_evidence_cached()
        return True

    def _combat_evidence_cached(self, interval=0.4):
        """`_combat_evidence()` 的 0.4s 缓存版（会被逐帧调用）。"""
        now = time.time()
        if now - getattr(self, "_evidence_at", 0.0) >= interval:
            self._evidence_at = now
            self._evidence_val = self._combat_evidence()
        return bool(getattr(self, "_evidence_val", False))

    def _combat_evidence(self):
        """战斗是否"看得见"：敌人血条（放宽版，含 boss 长血条），或波次推进。

        `in_combat()` 是框架状态位，`CombatDetect UNCERTAIN` 分支会调用
        `scene.set_in_combat()` 把它**置 True 并缓存**；此后
        `_check_active_combat` 直接返回缓存值，于是"战斗态"可以一直粘住。
        17:16 实跑就是这种僵尸态：画面里没有血条、没有目标框、波次 0/1、
        小地图指示器还指着左侧，planner 对着空气放了 3 分钟技能。

        注意这里必须用放宽版 `_enemy_health_bar()`：官方 `has_health_bar()`
        的血条尺寸窗口放不下 boss 长血条（409x11 vs 200x9），19:59 那轮就是
        因为拿官方判据当"有没有怪"的证据，把一场正在进行的 boss 战判成
        僵尸态、清标志跑掉了。
        """
        if self._enemy_health_bar_cached():
            return True
        wave = self._wave_counter()
        if wave is not None:
            kills = int(wave[0])
            previous = getattr(self, "_last_wave_kills", None)
            self._last_wave_kills = kills
            if previous is not None and kills > previous:
                return True
        return False

    def _reset_combat_session(self):
        """planner cycle 失效后的整轮重建。

        官方 planner 的 `CombatContext` 以 `id(char)` 为键存在
        `runtime._contexts` 里；只要角色对象被换掉（我们自己调
        `load_chars()`、或官方切人时重建），旧 cycle 的上下文就全部失效，
        之后每次 `switch_next_char` 都会抛「character does not belong to the
        current planner cycle」。会话里已经没有可用角色，只能丢掉 session 与
        chars，让下一轮 `combat_once` 重新 begin + load_chars。
        """
        try:
            self.combat_session = None
        except Exception as exc:
            logger.debug(f"reset combat_session failed: {exc}")
        try:
            self.chars = []
        except Exception as exc:
            logger.debug(f"reset chars failed: {exc}")
        # 官方 `combat_detect_state.uncertain_until` 是跨环节粘住的（只有
        # combat_detect 命中 True 才会 reset）。上半场打完时镜头里没怪，
        # 这个"不确定"就会一路带到下半场；下半场怪还没刷的空窗期里若
        # planner 点了大招，就会撞进 `_ultimate_guard` 的无超时 while
        # （见文件开头的 _patch_combat_detect_uncertain）。换环节时先清干净。
        state = getattr(self, "combat_detect_state", None)
        if state is not None:
            try:
                state.reset()
            except Exception as exc:
                logger.debug(f"reset combat_detect_state failed: {exc}")
        self._in_combat = False
        self._clear_combat_flag()
        self._combat_stale = 0
        self._combat_suspect_until = 0.0

    def _clear_combat_flag(self):
        """清掉粘住的战斗态（reset_to_false 同时清 self._in_combat 与 scene）。"""
        for obj in (self, getattr(self, "scene", None)):
            reset = getattr(obj, "reset_to_false", None)
            if callable(reset):
                try:
                    reset()
                    return True
                except Exception as exc:
                    logger.debug(f"reset_to_false failed: {exc}")
        for obj in (self, getattr(self, "scene", None)):
            clear = getattr(obj, "set_not_in_combat", None)
            if callable(clear):
                try:
                    clear()
                    return True
                except Exception as exc:
                    logger.debug(f"set_not_in_combat failed: {exc}")
        return False

    def _state(self):
        self._ocr_cache = None
        # Order matters: the supply station also shows 上行线/下行线, and the
        # character picker overlay sits on top of the team screen that shares
        # its title, so the overlay must win.
        if self._has("overwrite_dialog"):
            return "overwrite_dialog"
        if self._has("tutorial_popup"):
            return "tutorial_popup"
        # 副本 ESC 菜单 / 退出确认弹窗必须在通用判定之前：菜单遮罩下原实现
        # 会落到 unknown，外层既看不出「菜单还开着」（于是找乘务员在遮罩上
        # 空扫 90s），也会因为误判 unknown 再按 ESC 把已打开的菜单关掉。
        if self._has("exit_confirm"):
            return "exit_confirm"
        if self._has("instance_menu"):
            return "instance_menu"
        if self._has("supply"):
            return "supply"
        if self._is_in_combat():
            return "battle"
        if self._has("defeat"):
            return "defeat"
        if self._has("settlement"):
            return "settlement"
        if self._has("character_picker"):
            return "character_picker"
        if self._has("team"):
            return "team"
        if self._has("route"):
            return "route"
        # 已进过副本但既不在战斗也没有结算横幅：竞技场 HUD（怪物波次 /
        # 剩余时间）仍在。2027-01-01 第 12 站通关后旧实现落到 unknown，
        # 日志「当前界面 unknown」看不出人其实还困在副本里。
        if self._has("battle"):
            return "instance"
        return "unknown"

    def _station_number_from_text(self, text):
        """Parse '第八站' or a bare '08' into an int.

        Real captures show Chinese numerals in the station cards and separate
        Arabic numerals one line above, so both forms have to be accepted.
        """
        cn_pattern = self._pattern("station_number_cn")
        digit_pattern = self._pattern("station_number_digits")
        if cn_pattern is not None:
            match = cn_pattern.search(text)
            if match:
                value = self.profile.get("chinese_numbers", {}).get(match.group(1))
                if value:
                    return int(value)
        if digit_pattern is not None:
            match = digit_pattern.match(text.strip())
            if match:
                return int(match.group(1))
        return None

    def _station_markers(self):
        """One entry per visible station card, deduplicated by station number.

        站点列表不用全帧 OCR 缓存过滤：11:56-11:57 实跑里全帧 OCR 间歇性
        返回空/残缺（引擎偶发异常+全帧 det 降采样漏小字），而同一帧的
        分区 det+rec 离线验证完美（08/第八站/... 全部 conf≥0.89）。所以
        这里直接对 station_list 分区跑 OCR（框架会裁剪该区域再识别），
        失败再退回全帧缓存路径。
        """
        found = {}
        pairs = None
        zone = self._zone("station_list")
        if not self._dry:
            try:
                boxes = self.ocr(
                    x=zone[0], y=zone[1], to_x=zone[2], to_y=zone[3],
                    log=False,
                )
                if boxes:
                    pairs = [(str(getattr(b, "name", "")), b) for b in boxes]
            except Exception as exc:
                logger.debug(f"station zone ocr failed: {exc}")
        if pairs is None:
            pairs = self._texts("station_list")
        for text, box in pairs:
            number = self._station_number_from_text(text)
            if number is None or not 1 <= number <= 12:
                continue
            current = found.get(number)
            # Prefer '第X站' over a bare digit: the map also has numbered nodes.
            if current is None or ("第" in text and "第" not in current[1]):
                found[number] = (number, text, box)
        return sorted(found.values(), key=lambda item: item[0])

    def _stamp_templates(self):
        """Load gold/grey seal templates cut from real 2560x1440 screenshots.

        素材来源（2026-11-14）：金印 = 实跑扫描页第 2 站卡片第一枚；
        灰叉 = observations/capture/000_t0005.jpg 第八站第一枚。
        只有 HSV 暖色计数时，面板底部的深色渐变条会把金色印章压暗到
        阈值以下而误判成灰（21/36 徽章证明 1-7 站全通时 5/6 被判灰重打）。
        TM_CCOEFF_NORMED 会做均值/方差归一化，对这种线性变暗远更鲁棒。
        """
        cached = getattr(self, "_stamp_tpl_cache", None)
        if cached is not None:
            return cached
        try:
            import cv2
        except ImportError:
            return None
        cfg = self.profile.get("stamp", {}) or {}
        base = Path(__file__).resolve().parent / "assets" / "templates"
        templates = {}
        for kind, default in (
            ("gold", "rb_stamp_gold_2560x1440_2176_659"),
            ("grey", "rb_stamp_grey_2560x1440_2176_604"),
        ):
            name = str(cfg.get(f"{kind}_template", default))
            path = base / f"{name}.png"
            image = cv2.imread(str(path)) if path.exists() else None
            if image is None:
                logger.debug(f"stamp template missing: {path}")
                continue
            templates[kind] = image
        self._stamp_tpl_cache = templates or None
        return self._stamp_tpl_cache

    def _stamp_is_gold(self, box):
        """Cleared stations show three gold seals; uncleared ones show grey X.

        The UI has no 'cleared' text at all, so the seal row directly below the
        station label is classified by warm-pixel density, with gold/grey
        template matching as the deciding vote when the HSV check is
        inconclusive (dimming overlays, partial rendering).
        """
        frame = self.frame
        if frame is None:
            return None
        try:
            import cv2
            import numpy as np
        except ImportError:
            return None
        settings = dict(DEFAULT_STAMP)
        settings.update(self.profile.get("stamp", {}) or {})
        x = int(getattr(box, "x", 0) + settings["offset_x"])
        y = int(
            getattr(box, "y", 0)
            + getattr(box, "height", 0)
            + settings["offset_y"]
        )
        width, height = int(settings["width"]), int(settings["height"])
        size_h, size_w = frame.shape[:2]
        # 列表滚动到一半时卡片常被屏幕上下边缘裁切：印章行只露出一点甚至
        # 完全出屏。裁切区域的「暖色像素不足」会被误判成灰色未通关
        # （2026-11-13 23:33 实跑把已三星的第 6/8 站判成灰色重打）。
        # 因此裁切一律返回 None（无法判定），由调用方重试或滚动后重判。
        if y < 2 or x < 2 or y + height > size_h - 2 or x + width > size_w - 2:
            return None
        crop = frame[y : y + height, x : x + width]
        if crop.shape[0] < 20 or crop.shape[1] < 20:
            return None
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        warm = (
            (hsv[:, :, 0] >= settings["hue_low"])
            & (hsv[:, :, 0] <= settings["hue_high"])
            & (hsv[:, :, 1] >= settings["warm_saturation"])
            & (hsv[:, :, 2] >= settings["warm_value"])
        )
        if int(np.count_nonzero(warm)) >= int(settings["warm_pixels_min"]):
            return True
        # 暖色不足：可能是真灰叉，也可能是印章被底部渐变条压暗。
        # 用模板匹配裁决；上下各加 20px 余量让模板能纵向滑动对齐。
        templates = self._stamp_templates()
        if not templates:
            return False
        pad = int(settings.get("template_pad", 20))
        top, bottom = max(0, y - pad), min(size_h, y + height + pad)
        match_crop = frame[top:bottom, x : x + width]
        scores = {}
        for kind, tpl in templates.items():
            th, tw = tpl.shape[:2]
            if match_crop.shape[0] < th or match_crop.shape[1] < tw:
                continue
            result = cv2.matchTemplate(match_crop, tpl, cv2.TM_CCOEFF_NORMED)
            _, mx, _, _ = cv2.minMaxLoc(result)
            scores[kind] = float(mx)
        if not scores:
            return None
        threshold = float(settings.get("template_threshold", 0.55))
        best_kind = max(scores, key=scores.get)
        if scores[best_kind] < threshold:
            # 两种模板都匹配不上：印章行可能被遮挡或半渲染，交给上层重判。
            return None
        return best_kind == "gold"

    def _scroll_station_list(self, step=-3):
        """Scroll the station list. step<0 向下（更大站号），step>0 向上。"""
        if self._dry:
            return False
        zone = self._zone("station_list")
        self.scroll_relative((zone[0] + zone[2]) / 2, (zone[1] + zone[3]) / 2, step)
        self.sleep(0.9)
        self._ocr_cache = None
        self.next_frame()
        self._ocr_cache = None
        return True

    def _route_stars_total(self):
        """OCR the star counter badge on the station panel (e.g. 「36/36」).

        实测截图（observations/capture/002_route_ready.png）里面板顶部有一个
        NN/36 徽章：所有站都三星时是 36/36。这是比逐卡片印章更可靠的全局
        通关信号——印章检测曾被列表裁切/动画误导，把已通关站判成灰色。
        """
        pattern = self._pattern("route_stars")
        if pattern is None:
            return None
        # 徽章在面板顶部（右上区域），station_list 分区已覆盖；某些帧
        # OCR 只在整屏结果里给出，所以两个分区都试。
        for zone in ("station_list", "top_right"):
            for text, _box in self._texts(zone):
                match = pattern.search(str(text))
                if not match:
                    continue
                try:
                    current, total = int(match.group(1)), int(match.group(2))
                except (ValueError, IndexError):
                    continue
                if 0 < total <= 40 and 0 <= current <= total:
                    return (current, total)
        # 兜底：整屏 OCR 经常漏掉这个金色小字（00:33–00:35 三轮实跑均未
        # 读到 21/36），对徽章固定位置做小区域识别并放大重试。
        if self._dry:
            return None
        try:
            boxes = self.ocr(
                0.860, 0.172, 0.955, 0.240,
                match=pattern,
                target_height=96,
                name="route_stars_badge",
            )
        except Exception as exc:
            logger.debug(f"stars badge ocr failed: {exc}")
            return None
        for box in boxes or []:
            match = pattern.search(str(getattr(box, "name", "")))
            if not match:
                continue
            try:
                current, total = int(match.group(1)), int(match.group(2))
            except (ValueError, IndexError):
                continue
            if 0 < total <= 40 and 0 <= current <= total:
                return (current, total)
        return None

    def _scan_station_status(self, max_pages=10):
        """Full sweep of the station list: top first, then page downward.

        只有「印章行完整落在屏幕内」的卡片才给出 金/灰 判定；被裁切或
        动画中的卡片记为未知并继续滚动补判，绝不把无法判定当成未通关。
        返回 (first_uncleared, verdicts, unknown)。
        """
        max_station = self._max_station()
        verdicts = {}
        unknown = set()
        # 1) 先滚到列表顶部，保证第 1 站参与判定（此前只看当前可见卡片，
        #    列表停在中部时 1-4 站根本没被分析过）。
        for attempt in range(max_pages):
            numbers = [item[0] for item in self._station_markers()]
            if numbers and min(numbers) <= 1:
                break
            if not self._scroll_station_list(+5):
                break
            self._log(f"站点扫描: 向上滚动第 {attempt + 1} 次，可见站号={numbers}")
        stale_pages = 0
        seen_numbers = set()  # 跨页累计见过的站号（修复：当页判定会立刻进
        # verdicts，若用当页差集判断「无新站号」则第一页就恒为空，导致
        # 00:33/00:35 实跑只扫了 1–6 站就提前结束，7–12 站从未被扫到）。
        page = 0
        empty_retries = 0
        while page < max_pages:
            page += 1
            self._evidence(f"station_scan_page_{page - 1}")
            page_seen = set()
            for number, _, box in self._station_markers():
                if not 1 <= number <= max_station:
                    continue
                page_seen.add(number)
                if number in verdicts:
                    continue
                gold = self._stamp_is_gold(box)
                verdict = (
                    "金色(已通关)" if gold
                    else "灰色(未通关)" if gold is False
                    else "无法判定(裁切/动画中)"
                )
                self._log(f"第 {number} 站印章: {verdict}")
                if gold is True:
                    verdicts[number] = True
                    unknown.discard(number)
                elif gold is False:
                    verdicts[number] = False
                    unknown.discard(number)
                else:
                    unknown.add(number)
            if not page_seen and empty_retries < 2:
                # 撞上列表动画/OCR 空帧：原地重取一帧，不滚动以免跳过卡片。
                empty_retries += 1
                page -= 1
                self.sleep(1.0)
                self.next_frame()
                self._ocr_cache = None
                continue
            empty_retries = 0
            new_numbers = page_seen - seen_numbers
            seen_numbers.update(page_seen)
            if max_station in seen_numbers and max_station not in unknown:
                break
            stale_pages = 0 if new_numbers else stale_pages + 1
            if stale_pages >= 2:
                break
            if not self._scroll_station_list(-3):
                break
        # 补判：未知站 + 整个扫描里从未出现过的站号（滚动步长可能跳过），
        # 逐个滚到可见处单独判定。
        missing = {
            n for n in range(1, max_station + 1)
            if n not in verdicts and n not in unknown
        }
        for number in sorted(unknown | missing):
            if number in verdicts:
                continue
            gold = None
            # 补判不能只判一次：_ensure_station_visible 只要站号出现在 OCR
            # 就返回，此时卡片常刚滚入屏幕边缘、印章行被裁切（00:41 实跑
            # 第 8/9 站就是这样被跳过的）。多滚几次直到判出金/灰。
            for attempt in range(4):
                if not self._ensure_station_visible(number):
                    break
                markers = [item for item in self._station_markers() if item[0] == number]
                if not markers:
                    break
                gold = self._stamp_is_gold(markers[0][2])
                if gold is not None:
                    break
                # 印章行被裁切：小幅多滚一点让卡片离开屏幕边缘再试
                if not self._scroll_station_list(-2 if attempt % 2 == 0 else +2):
                    break
            verdict = (
                "金色(已通关)" if gold
                else "灰色(未通关)" if gold is False
                else "无法判定"
            )
            self._log(f"第 {number} 站印章补判: {verdict}")
            if gold is True:
                verdicts[number] = True
                unknown.discard(number)
            elif gold is False:
                verdicts[number] = False
                unknown.discard(number)
            else:
                # 补判仍无法判定（含 missing 来的站号）必须记入 unknown，
                # 否则首个未通关站会跳过它们（00:41 实跑点了第 10 站）。
                unknown.add(number)
        uncleared = [n for n, gold in verdicts.items() if gold is False]
        # 无法判定的站也按候选参与取最小：它们可能是未通关站；若其实
        # 已通关，覆盖保护（点取消）会兑底，比跳过未打的站更安全。
        first = min(uncleared + sorted(unknown)) if (uncleared or unknown) else None
        cleared = sorted(n for n, gold in verdicts.items() if gold is True)
        self._log(
            f"站点扫描结果: 已通关={cleared} 未通关={sorted(uncleared)} "
            f"未判定={sorted(unknown)} → 首个目标站={first}"
        )
        self._write_report(
            {
                "mode": "station_scan",
                "cleared": cleared,
                "uncleared": sorted(uncleared),
                "unknown": sorted(unknown),
                "first_uncleared": first,
            }
        )
        return first, verdicts, unknown

    def _first_uncleared_station(self):
        """First fully-judgeable visible station whose seal row is grey.

        裁切/动画中（gold is None）的卡片不再当成未通关；完整扫描请用
        `_scan_station_status()`（自检回放仍使用本方法做逐帧校验）。
        """
        max_station = self._max_station()
        uncleared = []
        for number, _, box in self._station_markers():
            if not 1 <= number <= max_station:
                continue
            gold = self._stamp_is_gold(box)
            verdict = "金色(已通关)" if gold else "灰色(未通关)" if gold is False else "无法判定"
            self._log(f"第 {number} 站印章: {verdict}")
            if gold is False:
                uncleared.append(number)
        return min(uncleared) if uncleared else None

    # ------------------------------------------------------------- observation

    def _refresh_features(self):
        """Reload templates so a reinstall takes effect without a GUI restart."""
        try:
            feature_set = getattr(self.executor, "feature_set", None)
            if feature_set is not None:
                feature_set.process_data()
        except Exception as exc:
            logger.debug(f"feature refresh skipped: {exc}")

    def _observe_only(self):
        """Capture + OCR + report. Never changes game state."""
        # Pick up templates exported since the runtime started.
        self._refresh_features()
        self.next_frame()
        self._ocr_cache = None
        frame = self.frame
        size = None
        if frame is not None:
            size = [frame.shape[1], frame.shape[0]]
            if self._run_directory is not None:
                try:
                    import cv2

                    cv2.imwrite(str(self._run_directory / "observation.png"), frame)
                except Exception as exc:
                    logger.debug(f"observation frame save failed: {exc}")
        self._evidence("observe")
        report = {
            "mode": "observe_only",
            "generated_at": time.time(),
            "frame_size": size,
            "calibrated": bool(self.profile.get("calibrated")),
            "state": self._state(),
            "zones": {},
            "station_markers": [],
            "features": {},
        }
        for zone in self.profile.get("zones", {}):
            report["zones"][zone] = [
                {
                    "text": text,
                    "x": getattr(box, "x", None),
                    "y": getattr(box, "y", None),
                    "width": getattr(box, "width", None),
                    "height": getattr(box, "height", None),
                }
                for text, box in self._texts(zone)
            ]
        report["station_markers"] = [
            {
                "station": number,
                "text": text,
                "gold_seals": self._stamp_is_gold(box),
            }
            for number, text, box in self._station_markers()
        ]
        report["first_uncleared_station"] = self._first_uncleared_station()
        for name in self.profile.get("features", {}):
            box = self._feature(name)
            report["features"][name] = str(box) if box is not None else None
        self._write_report(report)
        self._log(
            f"仅识别模式: state={report['state']}, "
            f"站号={report['station_markers']}, 报告={self._run_directory}"
        )
        return report

    # --------------------------------------------------------------- recovery

    def reset_to_start(self):
        """MCP hook. Observation runs change nothing; live runs return to route."""
        if self._dry or not self.profile.get("calibrated"):
            return True
        for _ in range(3):
            state = self._state()
            if state in ("route", "team", "supply", "settlement"):
                return True
            if state == "overwrite_dialog":
                try:
                    self._handle_overwrite_dialog()
                except OverwriteBlocked:
                    return True
                continue
            if state in ("instance", "instance_menu", "exit_confirm"):
                if self._exit_instance():
                    return True
                continue
            self.send_key("esc", after_sleep=0.5)
        return True

    def verify_start_state(self):
        assert self.executor is not None, "executor 未初始化"
        return True

    # ------------------------------------------------------------ game actions

    def _handle_overwrite_dialog(self):
        if not self._has("overwrite_dialog"):
            return False
        self._log("检测到「确认记录 / 是否覆盖挑战成绩」弹窗")
        self._evidence("overwrite_dialog")
        # The dialog animates in; clicking the same frame it is detected lands
        # on nothing, which is what left it open in earlier runs.
        self.sleep(1.8)
        clicks = self.profile.get("clicks", {})
        if not bool(self._conf(self.CONF_ALLOW_OVERWRITE, False)):
            for attempt in range(2):
                self._log(f"按配置不覆盖已有成绩，点「取消」保留原纪录（第 {attempt + 1} 次）")
                self._click_xy(
                    clicks.get("cancel_overwrite", [0.412, 0.795]), "cancel_overwrite"
                )
                self.sleep(1.8)
                self._ocr_cache = None
                if not self._has("overwrite_dialog"):
                    return True
            self._log("「取消」点了两次弹窗仍在")
            return True
        confirm_xy = clicks.get("confirm_overwrite", [0.586, 0.795])
        for attempt in range(3):
            self._click_xy(confirm_xy, "confirm_overwrite")
            self.sleep(1.5)
            self._ocr_cache = None
            try:
                self.next_frame()
            except Exception:
                pass
            if not self._has("overwrite_dialog"):
                return True
            self._log(f"点击确认后记录弹窗仍在（第 {attempt + 1} 次）")
        # 复用官方 handle_confirm_dialog 的兜底：连续点击无效时用 ESC 菜单
        # 重置输入状态，再点「继续挑战」上方的图标回到挑战。
        self._reset_confirm_dialog()
        return True

    def _reset_confirm_dialog(self):
        """确认弹窗连续点击无效时：ESC 打开菜单 → 点「继续挑战」图标。"""
        self._log("确认弹窗连续点击无效，打开 ESC 菜单重置输入状态")
        try:
            self.send_key("esc", after_sleep=1.5)
        except Exception as exc:
            logger.debug(f"esc reset failed: {exc}")
            return False
        self._ocr_cache = None
        try:
            self.next_frame()
        except Exception:
            pass
        boxes = self._ocr_region((0.14, 0.53, 0.36, 0.67), "esc_continue")
        for btn in boxes:
            if "继续挑战" not in str(getattr(btn, "name", "")):
                continue
            self._log("ESC 菜单中点击「继续挑战」")
            try:
                icon = self.box_of_screen(
                    btn.x / self.width,
                    max(0.0, (btn.y - btn.height * 1.5) / self.height),
                    (btn.x + btn.width) / self.width,
                    btn.y / self.height,
                    name="esc_continue_icon",
                )
                if not self._dry:
                    self.click_box(icon, after_sleep=2.0, move=True)
            except Exception as exc:
                logger.debug(f"click esc continue failed: {exc}")
            self._ocr_cache = None
            return True
        return False

    def _ensure_station_visible(self, number, max_scrolls=10):
        """Scroll the station list until the target card is on screen.

        OCR occasionally returns nothing while the list is still animating, so
        an empty read is retried instead of being treated as "list gone".
        """
        empty_reads = 0
        last_numbers = None
        stalled = 0
        for attempt in range(max_scrolls + 1):
            markers = self._station_markers()
            numbers = [item[0] for item in markers]
            if number in numbers:
                return True
            if not markers:
                empty_reads += 1
                if empty_reads > 5:
                    self._log(f"连续 {empty_reads} 次没读到站点，停止滚动")
                    return False
                self.sleep(0.9)
                self._ocr_cache = None
                self.next_frame()
                continue
            empty_reads = 0
            # 列表到底部后目标站号可能被面板底部渐变遮住，OCR 永远读不到
            # （00:41 实跑第 11 站连滚 10 次都读不到）：连续三次画面没变化
            # 就反向滚一次，把卡片从遮罩里拉回可视区。
            stalled = stalled + 1 if numbers == last_numbers else 0
            last_numbers = numbers
            step = 5 if number < min(numbers) else -5
            if stalled >= 3:
                step = -step
                self._log(f"连续 {stalled} 次滚动画面无变化，反向滚动试探")
            self._log(
                f"第 {attempt + 1} 次滚动：可见站号={numbers}，"
                f"向{'上' if step > 0 else '下'}滚 {abs(step)}"
            )
            zone = self._zone("station_list")
            self.scroll_relative(
                (zone[0] + zone[2]) / 2, (zone[1] + zone[3]) / 2, step
            )
            self.sleep(0.9)
            self._ocr_cache = None
            self.next_frame()
        self._log(f"滚动 {max_scrolls} 次仍未找到第 {number} 站")
        return False

    @staticmethod
    def _cn_station_number(text):
        """Parse 「第六站」/「第十站」/「第十二站」 into an int."""
        digits = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6,
                  "七": 7, "八": 8, "九": 9, "十": 10}
        match = re.search(r"第([一二三四五六七八九十]{1,3})站", text or "")
        if not match:
            return None
        raw = match.group(1)
        if raw == "十":
            return 10
        if raw.startswith("十"):
            return 10 + digits.get(raw[1:], 0)
        if "十" in raw:
            left, right = raw.split("十", 1)
            return digits.get(left, 0) * 10 + digits.get(right, 0)
        return digits.get(raw)

    def _select_station(self, number):
        """Open the station detail page by clicking its OCR marker box.

        Verified against four real runs (12:05, 12:14, 12:37, 13:22): the
        marker box centre is the clickable card area, even after the list has
        scrolled. Computed y offsets are NOT reliable here - the list scroll
        position changes between the OCR read and the click.
        """
        if not self._ensure_station_visible(number):
            raise RuntimeError(f"站点列表里找不到第 {number} 站")
        markers = [item for item in self._station_markers() if item[0] == number]
        if not markers:
            raise RuntimeError(f"站点列表里找不到第 {number} 站")
        _, _, box = markers[0]
        if self._dry:
            self._log(f"[dry] 跳过选站 第{number}站")
            return
        self.click_box(box, after_sleep=float(
            self.profile.get("timings", {}).get("click_settle", 0.35)
        ))
        # The detail page animates in. Poll for it instead of assuming a fixed
        # delay, so buff purchasing never starts on a half-rendered screen.
        for _ in range(8):
            self.sleep(0.5)
            self._ocr_cache = None
            if self._state() == "team":
                self._log(f"第 {number} 站详情页已打开")
                self._evidence(f"station_{number}_selected")
                return
        self._ocr_cache = None
        if self._state() == "team":
            self._evidence(f"station_{number}_selected")
            return
        self._log(f"第 {number} 站点击后未确认详情页，继续后续流程")
        self._evidence(f"station_{number}_selected")

    def _open_character_picker(self):
        clicks = self.profile.get("clicks", {})
        self._click_feature("role_button", clicks.get("role_button"), "role_button")
        self.sleep(float(self.profile["timings"].get("screen_transition", 1.2)))
        self._evidence("character_picker_open")

    def _open_line_picker(self, line, number=None):
        """点该行线的角色槽，打开左侧「角色列表 / 预设编队」选人面板。

        2027-01-01 实测（第 12 站三线详情页）：点行内角色头像/空槽才会展开
        左侧选人面板；底部「角色」按钮现在进的是角色养成页，不是选人面板；
        行线右侧的「+」框是异境补给站入口（不是选人）。
        """
        slot = self._line_click("team_{line}_slot", line, number)
        if not slot:
            self._log(f"{line}: 没有标定角色槽位坐标，打不开选人面板")
            return False
        self._click_xy(slot, f"open_line_picker_{line}")
        for _ in range(10):
            self.sleep(0.5)
            self._ocr_cache = None
            if self._has("character_picker"):
                return True
        return False

    def _preset_enabled_near(self, label_box):
        """「已启用」标签是否出现在 队伍N 标签同一行（该预设已真正启用）。"""
        if label_box is None:
            return False
        cy = getattr(label_box, "y", 0) + getattr(label_box, "height", 0) / 2.0
        for text, box in self._texts("full"):
            if "已启用" not in str(text):
                continue
            by = getattr(box, "y", 0) + getattr(box, "height", 0) / 2.0
            if abs(by - cy) <= 60:
                return True
        return False

    def _locate_preset_text(self, target):
        """在当前预设列表里找 队伍N：先往下滚到底找，再往上滚回顶部找。

        2027-01-01 实跑教训：原来 ±5 交替滚动等于原地来回，一屏只露 3~4 套
        时永远看不到底部的队伍5/6（「队伍6 没找到」）。现在单向扫到底。
        """
        box = self._find_text(target)
        if box is not None:
            return box
        for _ in range(4):  # 往下翻到底（-6 ×4 足够从顶滚到底）
            self.scroll_relative(0.16, 0.45, -6)
            self.sleep(0.5)
            self._ocr_cache = None
            box = self._find_text(target)
            if box is not None:
                return box
        for _ in range(8):  # 再往上翻回顶部
            self.scroll_relative(0.16, 0.45, 6)
            self.sleep(0.5)
            self._ocr_cache = None
            box = self._find_text(target)
            if box is not None:
                return box
        return None

    def _pick_preset_in_panel(self, preset_number):
        """选人面板已开：切「预设编队」页签 → 找到并点击「队伍N」。

        游戏内共 6 套预设，列表一屏只露 3~4 套，目标不在屏内就滚动找。
        2027-01-01 实测：有的预设第一下只出现白框（聚焦）不生效，再点一下
        才出现「已启用」；而且点完列表会滑动一格把该卡移出视野。所以点完
        必须验证「已启用」出现在同一行，没有就重新定位再点。
        """
        clicks = self.profile.get("clicks", {})
        self._click_feature("preset_tab", clicks.get("preset_tab"), "preset_tab")
        self.sleep(0.8)
        self._ocr_cache = None
        target = f"队伍{int(preset_number)}"
        for attempt in range(4):
            box = self._locate_preset_text(target)
            if box is None:
                self._log(f"预设 {target}: 上下翻遍列表都没找到")
                return False
            self.click_box(box, after_sleep=0.8, move=True)
            self._ocr_cache = None
            if self._preset_enabled_near(box):
                return True
            self._log(f"预设 {target}: 点击后未见「已启用」，重新定位后再点")
            self.sleep(0.3)
            self._ocr_cache = None
            again = self._find_text(target)
            if again is not None:
                # 目标还在原位：直接再点一次（不滚动）
                self.click_box(again, after_sleep=0.8, move=True)
                self._ocr_cache = None
                if self._preset_enabled_near(again):
                    return True
        return False

    def _setup_teams(self, number=None):
        mode = str(self._conf(self.CONF_TEAM_MODE, "keep") or "keep").strip()
        if mode not in ("keep", "preset"):
            logger.warning(f"[轨外之境] 未知编队方式 {mode!r}，按 keep 处理")
            mode = "keep"
        lines = tuple(station_lines_for(number)) if number else STATION_LINES_TWO
        if mode == "keep":
            self._log(f"编队方式=keep：沿用游戏内已配好的{'/'.join(lines)}各 4 人")
            return
        presets = {
            STATION_LINE_UP: int(self._conf(self.CONF_PRESET_UP, 1) or 1),
            STATION_LINE_DOWN: int(self._conf(self.CONF_PRESET_DOWN, 2) or 2),
        }
        if STATION_LINE_MID in lines:
            presets[STATION_LINE_MID] = int(self._conf(self.CONF_PRESET_MID, 3) or 3)
        self._log(
            "编队方式=preset："
            + "，".join(f"{line}套用队伍{presets[line]}" for line in lines)
        )
        failed = []
        for line in lines:
            if not self._open_line_picker(line, number):
                self._log(f"{line}: 选人面板没有打开，跳过预设")
                failed.append(line)
                continue
            if not self._pick_preset_in_panel(presets[line]):
                self._log(f"{line}: 预设编队里没找到 队伍{presets[line]}")
                failed.append(line)
                continue
            self._log(f"{line}: 已套用预设 队伍{presets[line]}")
        self._evidence("team_configured")
        if failed:
            # 有行线没套上就开打必错（2027-01-01 16:08 实跑：上行线全员被
            # 中行线队伍4 抽空）。宁可中止交给编排重试。
            raise RuntimeError(
                f"第 {number} 站预设编队套用失败: {','.join(failed)}"
            )
        # 2027-01-01 实测：选人面板里按 ESC 会把刚套好的编队**整页放弃**
        # （退出详情页重进后回到旧配置，三行都会被还原）。所以这里绝不能
        # 按 ESC。面板保持打开即可 —— 下一步 _buy_buffs 第一次点行线「+」
        # 槽时会连带关掉面板并打开补给站（已实测）；买完关店又回到详情页。
        self._ocr_cache = None
        self._log("预设套用完毕（不按 ESC：ESC 会丢弃编队草稿）")

    # ------------------------------------------------------------------ buffs

    def _catalog_entry(self, label):
        for item in self._buff_catalog():
            if item.get("label") == label:
                return item
        return None

    def _buff_choices(self, number):
        """Return {line: (keywords, price_override)|None}.

        None means do not buy on that line. The station multi-selection decides
        *where* to buy; each station's two dropdowns decide *what* to buy.
        """
        if number not in self._buff_stations():
            return {}
        fallback = self._buff_priority() or [""]
        choices = {}
        for line in station_lines_for(number):
            tier = str(self._conf(self.CONF_BUFF_TIER, "100") or "100")
            label = str(
                self._conf(self._line_buff_key(number, line, tier), BUFF_AUTO) or BUFF_AUTO
            )
            if label == BUFF_NONE:
                choices[line] = None
                continue
            entry = self._catalog_entry(label)
            if entry is None or not entry.get("words"):
                choices[line] = (list(fallback), None, False)
                continue
            prices = entry.get("prices") or (
                [entry["price"]] if entry.get("price") else []
            )
            price = next(
                (p for p in prices if tier == "不限" or str(p) == tier), None
            )
            choices[line] = (
                list(entry["words"]), price, entry.get("kind") == "active"
            )
        return choices

    def _buff_price(self, text):
        match = re.search(r"(?<!\d)(200|100|50)(?!\d)", text or "")
        return int(match.group(1)) if match else None

    def _pick_buff_cards(self, price_override=None):
        """Candidate cards, preferred price tier first.

        card_prices is the real 3x6 grid measured in-game; rows are not uniform
        (row 1 ends at 100, row 3 ends at two 50s).
        """
        shop = self.profile.get("shop", {})
        columns = shop.get("column_x", [])
        rows = shop.get("row_y", [])
        prices = shop.get("card_prices", [])
        if price_override is not None:
            tier = str(price_override)
        else:
            tier = str(self._conf(self.CONF_BUFF_TIER, "100") or "100")
        candidates = []
        for ri, row_y in enumerate(rows):
            for ci, col_x in enumerate(columns):
                try:
                    price = prices[ri][ci]
                except (IndexError, TypeError):
                    price = None
                if tier != "不限" and price is not None and str(price) != tier:
                    continue
                candidates.append((price, col_x, row_y))
        return candidates

    def _buff_detail_ok(self, detail, words):
        """Score a card detail by keyword priority."""
        if not detail.strip():
            return 0
        if not words:
            return 1
        for index, word in enumerate(words):
            if word and word in detail:
                return len(words) - index
        return 0

    def _buy_buff_for_line(self, line, words, price_override, active, clicks, timings):
        """Select + exchange + equip one buff on the current shop tab.

        The + slot that opened the shop already selects the matching 上行线 /
        下行线 tab, so no tab click is required (and a wrong tab coordinate
        would buy the buff for the wrong half).
        """
        settle = float(timings.get("shop_settle", 0.8))
        best = None
        for price, col_x, row_y in self._pick_buff_cards(price_override):
            self._click_xy((col_x, row_y), "buff_card")
            self.sleep(settle)
            self._ocr_cache = None
            detail = self._joined("shop_detail")
            score = self._buff_detail_ok(detail, words)
            if score and (best is None or score > best[0]):
                best = (score, price, col_x, row_y, detail)
            if score == len(words or [""]):
                break
        if best is None:
            self._log(f"{line}: 没有找到符合条件的 buff")
            return False
        _, price, col_x, row_y, detail = best
        self._log(f"{line}: 选中 buff（{price}）{detail[:44]}")
        self._click_xy((col_x, row_y), "buff_card_final")
        self.sleep(settle)
        exchange = clicks.get("shop_exchange", [0.824, 0.935])
        self._click_xy(exchange, "exchange")
        self.sleep(settle + 0.6)
        self._ocr_cache = None
        # After 兑换 the card is 未使用; it only takes effect after 使用.
        use = clicks.get("shop_use", [0.905, 0.941])
        self._click_xy(use, "use_buff")
        self.sleep(settle)
        self._ocr_cache = None
        self._evidence(f"buff_{line}")
        if active:
            self._active_buff_armed = True
            self._log(f"{line}: 已装备主动 buff，进入战斗 20s 后按 X 激活")
        return True

    def _maybe_activate_active_buff(self, combat_started_at):
        """Press X once, 20s into combat, when an active buff was equipped."""
        if not getattr(self, "_active_buff_armed", False):
            return False
        if getattr(self, "_active_buff_fired", False):
            return False
        if combat_started_at is None or time.time() - combat_started_at < 20:
            return False
        self._active_buff_fired = True
        self._log("进入战斗 20s：按 X 激活主动 buff")
        if not self._dry:
            self.send_key("x", after_sleep=0.6)
            self._evidence("active_buff_x")
        return True

    def _wait_for_supply(self, seconds=6.0):
        """Poll until the shop is visibly open instead of a fixed sleep.

        The + slot only exists on the station-detail screen, and the shop has
        an expand animation. A single OCR read taken at the wrong moment used
        to be reported as "shop did not open" even though the click worked.
        """
        deadline = time.time() + seconds
        while time.time() < deadline:
            self._ocr_cache = None
            if self._has("supply"):
                return True
            self.sleep(0.5)
            self.next_frame()
        return False

    def _open_supply_for_line(self, line, entry, clicks, timings):
        """Click the line's + slot, retrying once if the shop stayed closed."""
        transition = float(timings.get("screen_transition", 1.2))
        for attempt in range(2):
            # The + slot is only present on the detail page. If a previous
            # screen is still animating, wait for it instead of mis-clicking.
            # 预设编队后选人面板保持打开（不按 ESC，否则丢草稿），此时 _state()
            # 是 character_picker 而不是 team，也要放行去点「+」槽。
            for _ in range(8):
                self._ocr_cache = None
                if self._state() in ("team", "character_picker") or self._has("supply"):
                    break
                self.sleep(0.5)
                self.next_frame()
            self._log(f"{line}: 点击 + 槽 {entry}（第 {attempt + 1} 次）")
            self._click_xy(entry, f"supply_entry_{line}")
            if self._wait_for_supply(transition + 4.0):
                return True
            self._log(f"{line}: 补给站仍未打开，ESC 后重试")
            if not self._dry:
                self.send_key("esc", after_sleep=0.8)
            self.sleep(0.6)
            self._ocr_cache = None
        return False

    def _buy_buffs(self, number):
        self._active_buff_armed = False
        self._active_buff_fired = False
        choices = self._buff_choices(number)
        if not choices or self._dry:
            return
        if not any(choice is not None for choice in choices.values()):
            return
        clicks = self.profile.get("clicks", {})
        timings = self.profile["timings"]
        self._log(f"第 {number} 站进入异境补给站（按站内配置）")
        close_xy = clicks.get("shop_close", [0.955, 0.058])
        transition = float(timings.get("screen_transition", 1.2))
        for line in station_lines_for(number):
            choice = choices.get(line)
            if choice is None:
                self._log(f"{line}: 按配置不买")
                continue
            words, price_override, active = choice
            entry = self._line_click("supply_entry_{line}", line, number)
            if not entry:
                self._log(f"{line}: 没有标定 + 槽位坐标，跳过该线")
                continue
            if not self._open_supply_for_line(line, entry, clicks, timings):
                self._log(f"{line}: 补给站打开失败，跳过该线")
                continue
            self._buy_buff_for_line(line, words, price_override, active, clicks, timings)
            self._click_xy(close_xy, "close_supply")
            self.sleep(transition)
            self._ocr_cache = None
        self._log(f"第 {number} 站补给完成")

    def _start_challenge(self):
        anchor = self.profile.get("clicks", {}).get("start_challenge")
        self._click_feature("start_challenge", anchor, "start_challenge")
        self.sleep(float(self.profile["timings"].get("screen_transition", 1.2)))
        self._evidence("challenge_started")

    # ------------------------------------------------------------ room control

    def _input(self, key, default):
        try:
            return float(self.profile.get("inputs", {}).get(key, default))
        except (TypeError, ValueError):
            return float(default)

    def _dismiss_tutorial(self):
        """Close the 万象交辉 style mechanic popup that blocks all input.

        It appears right after 开始挑战 and says 「点击空白区域关闭」; until it is
        dismissed neither movement nor the combat trigger does anything.
        """
        if not self._has("tutorial_popup"):
            return False
        self._log("检测到机制说明弹窗，先关闭")
        self._evidence("tutorial_popup")
        clicks = self.profile.get("clicks", {})
        dont_show = clicks.get("tutorial_dont_show")
        if dont_show:
            self._click_xy(dont_show, "tutorial_dont_show")
        self._click_xy(clicks.get("tutorial_blank", [0.5, 0.8]), "tutorial_blank")
        self.sleep(0.8)
        self._ocr_cache = None
        return True

    def _dismiss_glossary(self):
        """Close the world glossary card (「异象猎人」etc.).

        While this card is up the game swallows F4, which made the activity
        list appear broken. It closes on a click anywhere outside the card.
        """
        if not self._has("glossary_popup"):
            return False
        self._log("检测到词条说明弹窗，先关闭再按 F4")
        clicks = self.profile.get("clicks", {})
        self._click_xy(clicks.get("glossary_blank", [0.5, 0.85]), "glossary_blank")
        self.sleep(0.8)
        self._ocr_cache = None
        return True

    def _walk_burst(self):
        """Hold the forward key briefly so the instance actually spawns mobs."""
        if self._dry:
            return
        key = str(self.profile.get("inputs", {}).get("walk_key", "w"))
        self.send_key_down(key)
        try:
            self.sleep(self._input("walk_burst", 0.8))
        finally:
            self.send_key_up(key)
        self.sleep(0.15)

    # ------------------------------------------------------- waypoint navigation

    def _find_waypoint(self):
        """[已降级为辅助] 用青色 HSV 掩码找路标圆环——不再是导航主判据。

        2026-11-14 15:20 实跑后由 `_nav_marker()` 取代：颜色掩码在波池关
        会被青色水面/青玻璃拱门/列车车体反复吸引，是「被背景吸引、跑到
        边界」的直接根因。保留本方法的作用是：换游戏版本导致模板失配时，
        还能用「色块 + NNm 标签强校验」这条独立通道做交叉验证与人工排障。
        现在只接受**有 NNm 距离标签佐证**的候选（旧版「全屏唯一候选即
        接受」分支已删除）。

        原始说明：两个相似圆环——可用的路标（屏幕中上部、带横向白三角、
        常有 "34m" 标签）与脚下定位器（屏幕底部、向下三角）。只有前者是
        导航目标，跟随后者会撞栅栏。识别不可靠时返回 None 交给上层降级。
        """
        frame = self.frame
        if frame is None:
            return None
        height, width = frame.shape[:2]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(
            hsv, np.array([75, 80, 130]), np.array([105, 255, 255])
        )
        mask[:, : int(width * 0.10)] = 0
        mask[:, int(width * 0.90) :] = 0
        mask[: int(height * 0.15), :] = 0
        # Both the under-foot locator and ground clutter live in the lower
        # part of the screen; real waypoints sit near the horizon.
        mask[int(height * 0.78) :, :] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        white = cv2.inRange(gray, 190, 255)
        # 「NNm」距离标签位置（帧缓存 OCR，不额外触发识别）。真路标圆环旁
        # 必有该标签；路线图页面的巨型乘务员装饰/列车青色玻璃曾通过全部
        # 几何检查，导致寻路追着装饰跑（00:42 实锤，单帧 3 个假候选）。
        distance_labels = []
        for text, box in self._texts("full"):
            if not re.fullmatch(r"([0-9]{1,3})\s*m", str(text).strip(), flags=re.I):
                continue
            distance_labels.append(
                (
                    getattr(box, "x", 0) + getattr(box, "width", 0) / 2,
                    getattr(box, "y", 0) + getattr(box, "height", 0) / 2,
                )
            )
        candidates = []
        for contour in contours:
            area = cv2.contourArea(contour)
            x, y, box_w, box_h = cv2.boundingRect(contour)
            if not (120 <= area <= 2600):
                continue
            if not (12 <= box_w <= 80 and 12 <= box_h <= 80):
                continue
            if not (0.55 <= box_w / max(1, box_h) <= 1.8):
                continue
            cx_i, cy_i = int(x + box_w / 2), int(y + box_h / 2)
            # Donut structure: bright cyan core surrounded by a darker ring.
            core_r = max(3, int(min(box_w, box_h) * 0.16))
            core = mask[
                max(0, cy_i - core_r) : cy_i + core_r,
                max(0, cx_i - core_r) : cx_i + core_r,
            ]
            if core.size == 0 or cv2.countNonZero(core) < core.size * 0.40:
                continue
            ring_r = max(5, int(min(box_w, box_h) * 0.38))
            outer = mask[
                max(0, cy_i - ring_r) : min(height, cy_i + ring_r),
                max(0, cx_i - ring_r) : min(width, cx_i + ring_r),
            ]
            fill = cv2.countNonZero(outer) / outer.size if outer.size else 0
            if fill < 0.10 or fill > 0.72:
                continue
            # The horizontal direction triangle is mandatory: it is what
            # separates a waypoint from scene lights and the foot locator.
            side = max(24, int(box_w * 0.9))
            left = max(0, x - side)
            right = min(width, x + box_w + side)
            band = white[y : min(height, y + box_h + 4), left:right]
            side_white = int(cv2.countNonZero(band))
            if side_white < 18:
                continue
            score = area + side_white * 2
            label_ok = not distance_labels or any(
                abs(lx - cx_i) < 220 and abs(ly - (y + box_h / 2)) < 160
                for lx, ly in distance_labels
            )
            candidates.append((score, x, y, box_w, box_h, label_ok))
        # 2026-11-14 15:20 实跑后收紧：任何没有 NNm 标签佐证的青色候选一律
        # 拒绝。旧的「全屏唯一候选即接受」分支是「被背景吸引、跑到边界」的
        # 直接来源——波池关的青色水面、青玻璃拱门与列车车体都会产生单一大
        # 团块，形状/填充率全部通过旧门槛。现在色块只作辅助，主判据换成
        # `_nav_marker()` 的灰度模板匹配（该标记是 UI billboard，可分性
        # 远好于颜色：真标记 0.81~1.00 vs 最强假阳性 0.597）。
        validated = [c for c in candidates if c[5]] if distance_labels else []
        if not validated:
            return None
        best = max(validated, key=lambda c: c[0])
        _, x, y, box_w, box_h, _ok = best
        if (y + box_h / 2) > height * 0.5:
            # 圆环进入画面下半部 = 刷怪点近在咫尺，记录时间供寻路收尾判断。
            self._ring_close_at = time.time()
        return Box(x, int(height * 0.18), box_w, box_h, name="waypoint")

    # --------------------------------------------------- 主判据: 靶心模板匹配

    def _nav_template(self, scale=1.0, key="nav_bullseye"):
        """按 (模板键, 尺度) 缓存靶心标记模板（灰度）。失败返回 None，调用方降级。

        2026-11-14 21:40 起支持多模板：同一个 UI billboard 在不同关卡里
        渲染出的亮度和尺度不同（终点站实拍：青环+黑环+亮青芯，无 bloom；
        旧关卡模板：整体偏暗、外圈带暗晕）。单一模板在终点站最高只有
        0.735（阈值 0.78），于是整关都检测不到，只能退回噪声很大的边缘
        指示器。多模板 = 每个来源关卡各留一张，取最高分。
        """
        cache = getattr(self, "_nav_tpl_cache", None)
        if cache is None:
            cache = {}
            self._nav_tpl_cache = cache
        cache_key = (key, round(float(scale), 3))
        if cache_key in cache:
            return cache[cache_key]
        name = (self.profile.get("features") or {}).get(key)
        base = None
        if name:
            try:
                feature = self.get_feature_by_name(name)
                base = getattr(feature, "mat", None)
            except Exception as exc:
                logger.debug(f"nav marker template load failed ({key}): {exc}")
        if base is not None and getattr(base, "ndim", 0) == 3:
            base = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY)
        if base is not None and abs(scale - 1.0) > 1e-3:
            height, width = base.shape[:2]
            base = cv2.resize(
                base,
                (max(8, int(width * scale)), max(8, int(height * scale))),
                interpolation=cv2.INTER_AREA,
            )
        cache[cache_key] = base
        return base

    def _nav_marker(self, log=False, allow_gold=False):
        """定位副本内的「靶心 + 方向三角」导航标记。返回 Box 或 None。

        为什么换掉颜色掩码（2026-11-14 15:20 实跑复盘）：
          青色 HSV 掩码在波池关被青色水面、青玻璃拱门、列车车体反复吸引，
          寻路追着背景跑到场景边界。离线用 415 帧标定该标记：它是固定像素
          尺寸的 UI billboard（青色外环 + 黑环 + 青色圆芯），灰度模板
          TM_CCOEFF_NORMED 在真实标记上 0.81~1.00，最强假阳性（左上角
          ESC 按钮，出现于所有详情/商店页）只有 0.597，可分性远好于颜色。
          同一形状的金色变种也会高分命中，因此加色调门：青色优先，金色只
          在没有青色候选时才接受（并记日志），避免走错目标。
        """
        frame = self.frame
        if frame is None:
            return None
        cfg = self.profile.get("waypoint") or {}
        threshold = float(cfg.get("marker_threshold", 0.78))
        scales = cfg.get("marker_scales") or [1.0, 0.9, 1.1]
        base = self._nav_template(1.0)
        if base is None:
            return None
        height, width = frame.shape[:2]
        # 只搜主视口，且**必须排除右侧边缘带**：x≈0.88 是固定的「屏外目标
        # 指示器」HUD，形状与真正的世界标记同款（青环+黑环+青芯+白三角），
        # 灰度相关常年 0.75~0.86，远高于 0.78 阈值。2026-11-14 审计实锤：
        # 040/041 两帧的命中分数（0.830）与坐标（0.814,0.709）完全一致，
        # 而两帧对应不同时刻——只有固定 HUD 才会如此。
        # 它的危害是致命的：交给 walk_to_box 后会一直按 d/a 平移，而平移
        # 不改变镜头角度，指示器永远停在边缘 → 角色一路横移到场景边界。
        # 收紧到 0.80 后该批假命中从 0.75~0.86 掉到 0.35~0.44，真实标记
        # （1.000/0.906/0.809）全部保留。左上 ESC 按钮同理按 y=0.08 排除，
        # 底部 0.92 以下留给脚下定位器。
        right_edge = float(cfg.get("marker_viewport_right", 0.80))
        viewport = Box(
            int(width * 0.05),
            int(height * 0.08),
            int(width * max(0.30, right_edge - 0.05)),
            int(height * 0.84),
            name="nav_viewport",
        )
        hue_low, hue_high = cfg.get("marker_cyan_hue") or [76, 106]
        hue_low = int(hue_low)
        hue_high = int(hue_high)

        best = None
        rejected_gold = 0
        template_keys = cfg.get("marker_templates") or ["nav_bullseye"]
        # 两段式匹配：0.5 倍分辨率粗筛（6 次 matchTemplate 约 130ms），
        # 命中点再回全分辨率复核（约 10ms）。全分辨率直接跑 6 次实测
        # 470ms，而 walk_to_box 是逐帧回调，会把寻路闭环压到 2Hz。
        # 粗筛阈值 0.65 的依据（2026-11-14 21:55 实测）：真标记帧最低
        # 0.72（077_after_fence 0.745、056 0.725），负样本最高 0.60
        # （战斗帧 0.604、活动列表 0.554）。复核仍用正式的 0.78。
        down = int(cfg.get("marker_downsample", 2) or 1)
        if down < 1:
            down = 1
        coarse_threshold = float(cfg.get("marker_coarse_threshold", 0.65))
        x_start = int(width * 0.05)
        y_start = int(height * 0.08)
        roi_w = int(width * max(0.30, right_edge - 0.05))
        roi_h = int(height * 0.84)
        roi = frame[y_start : y_start + roi_h, x_start : x_start + roi_w]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        if down > 1:
            gray = cv2.resize(
                gray,
                None,
                fx=1.0 / down,
                fy=1.0 / down,
                interpolation=cv2.INTER_AREA,
            )
        candidates = []
        for key in template_keys:
            for scale in scales:
                template = self._nav_template(float(scale), key)
                if template is None:
                    continue
                probe = template
                if down > 1:
                    probe = cv2.resize(
                        template,
                        None,
                        fx=1.0 / down,
                        fy=1.0 / down,
                        interpolation=cv2.INTER_AREA,
                    )
                if probe.shape[0] > gray.shape[0] or probe.shape[1] > gray.shape[1]:
                    continue
                try:
                    result = cv2.matchTemplate(gray, probe, cv2.TM_CCOEFF_NORMED)
                    _, coarse_score, _, coarse_loc = cv2.minMaxLoc(result)
                except Exception as exc:
                    logger.debug(f"nav marker coarse match failed: {exc}")
                    continue
                if coarse_score < coarse_threshold:
                    continue
                candidates.append(
                    (float(coarse_score), key, float(scale), coarse_loc)
                )
        candidates.sort(key=lambda item: -item[0])
        for coarse_score, key, scale, coarse_loc in candidates[:3]:
            template = self._nav_template(scale, key)
            if template is None:
                continue
            # 回全分辨率：在粗筛命中点附近 +/-12px 复核，避免 0.5 倍
            # 下采样带来的定位误差被算进相关系数。
            pad = 12 * down
            cx = x_start + coarse_loc[0] * down
            cy = y_start + coarse_loc[1] * down
            fx0 = max(0, cx - pad)
            fy0 = max(0, cy - pad)
            window = frame[
                fy0 : min(height, cy + template.shape[0] + pad),
                fx0 : min(width, cx + template.shape[1] + pad),
            ]
            if window.shape[0] < template.shape[0] or window.shape[1] < template.shape[1]:
                continue
            try:
                window_gray = cv2.cvtColor(window, cv2.COLOR_BGR2GRAY)
                result = cv2.matchTemplate(
                    window_gray, template, cv2.TM_CCOEFF_NORMED
                )
                _, max_value, _, max_loc = cv2.minMaxLoc(result)
            except Exception as exc:
                logger.debug(f"nav marker verify failed: {exc}")
                continue
            if max_value < threshold:
                continue
            box = Box(
                fx0 + max_loc[0],
                fy0 + max_loc[1],
                template.shape[1],
                template.shape[0],
                float(max_value),
                key,
            )
            cyan = self._nav_marker_is_cyan(box, hue_low, hue_high)
            # 金色变种 = 交互目标（乘务员/宝箱一类），不是刷怪点。2026-11-14
            # 平台帧（057_world_hud）实测：金色靶心 0.825 指向浮游小姐，
            # 而真正的赶路标记在同一帧并不存在。旧实现只给青色 +0.05 排序
            # 加分，0.825 的金色会直接压过 0.79 的青色，于是寻路朝乘务员
            # 方向跑偏。这里改成硬分层：默认只收青色，金色一律忽略。
            if not cyan and not allow_gold:
                rejected_gold += 1
                continue
            rank = float(max_value) + (0.05 if cyan else 0.0)
            if best is None or rank > best[0]:
                best = (rank, float(max_value), box, cyan)
                if rank >= threshold + 0.15:
                    break
        if best is None:
            if rejected_gold and log:
                self._log("导航标记: 仅命中金色（交互目标），按刷怪点处理为无目标")
            return None
        _, score, box, cyan = best
        if log:
            self._log(
                f"导航标记: score={score:.2f} "
                f"{'青色' if cyan else '非青色'} @ "
                f"({(box.x + box.width / 2) / width:.3f},"
                f"{(box.y + box.height / 2) / height:.3f})"
            )
        # 记录屏幕纵向位置：越靠下 = 越近，供「跳过扫描直接冲刺」判断。
        self._nav_last_y = (box.y + box.height / 2) / height
        if self._nav_last_y < 0.60:
            # 见过"远处"标记，才有资格把后面的 y>=0.80 判成"走到了"。
            self._nav_far_seen = True
        box.name = "nav_marker"
        return box

    def _nav_marker_cached(self, interval=0.15):
        """带节流的 `_nav_marker()`：walk_to_box 每帧回调，模板匹配不能每帧跑。

        3 个尺度 × matchTemplate 在 2560×1440 上约 150–250ms，逐帧调用会把
        闭环拖慢一半；0.15s 的陈旧框对转向毫无影响（官方 walk_to_box 对目标
        丢失的容忍本来就是 1s）。

        另外加了**目标迟滞**：同屏出现两个候选时，逐帧 argmax 会在两者之间
        来回跳，walk_to_box 拿到交替变化的 x 就会左右横摆。规则是——新候选
        与上一帧框中心相距 ≤80px 视为同一目标，直接沿用旧框；只有连续 3 帧
        完全看不到标记才允许丢锁。
        """
        now = time.time()
        if now - getattr(self, "_nav_at", 0.0) < interval:
            return getattr(self, "_nav_frame_box", None)
        self._nav_at = now
        fresh = self._nav_marker()
        previous = getattr(self, "_nav_frame_box", None)
        if fresh is None:
            miss = int(getattr(self, "_nav_miss", 0)) + 1
            self._nav_miss = miss
            if miss >= 3:
                self._nav_frame_box = None
            return getattr(self, "_nav_frame_box", None)
        self._nav_miss = 0
        if previous is not None:
            dx = (fresh.x + fresh.width / 2) - (previous.x + previous.width / 2)
            dy = (fresh.y + fresh.height / 2) - (previous.y + previous.height / 2)
            if (dx * dx + dy * dy) ** 0.5 <= 80:
                self._nav_frame_box = previous
                return previous
        self._nav_frame_box = fresh
        return fresh

    def _nav_marker_is_cyan(self, box, hue_low, hue_high):
        """中心圆芯的色调是否落在青色区间（区分金色变种）。"""
        frame = self.frame
        if frame is None:
            return False
        cx = int(box.x + box.width / 2)
        cy = int(box.y + box.height / 2)
        radius = max(2, int(min(box.width, box.height) * 0.12))
        patch = frame[
            max(0, cy - radius) : cy + radius, max(0, cx - radius) : cx + radius
        ]
        if patch.size == 0:
            return False
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        hue = float(np.median(hsv[:, :, 0]))
        sat = float(np.median(hsv[:, :, 1]))
        val = float(np.median(hsv[:, :, 2]))
        return sat >= 60 and val >= 120 and hue_low <= hue <= hue_high

    def _read_distance_marker(self):
        """OCR the 'NNm' objective label; return (metres, x_frac, y_frac)."""
        frame = self.frame
        if frame is None:
            return None
        height, width = frame.shape[:2]
        for text, box in self._texts("full"):
            raw = str(text).strip()
            match = re.fullmatch(r"([0-9]{1,3})\s*m", raw, flags=re.I)
            if not match:
                continue
            cx = getattr(box, "x", 0) + getattr(box, "width", 0) / 2
            cy = getattr(box, "y", 0) + getattr(box, "height", 0) / 2
            if cy > height * 0.55 or cx < width * 0.08 or cx > width * 0.92:
                continue
            return int(match.group(1)), cx / width, cy / height
        return None

    def _rotate_camera(self, dx):
        """Right-button drag - the only camera rotation that works here.

        move_mouse_relative()/SendInput relative motion are cancelled by the
        game's cursor-lock (CursorSync); A/B measured a plain drag as effective:
        +480px moved the objective marker x from 0.516 to 0.206.
        """
        if self._dry:
            return
        inter = getattr(self.executor, "interaction", None)
        if inter is None:
            return
        steps = max(1, min(12, int(abs(dx) // 60) + 1))
        step = dx / steps
        try:
            inter.post(0x0204, 0x0002, 0)  # WM_RBUTTONDOWN
            for _ in range(steps):
                self.move_mouse_relative(int(step), 0)
                self.sleep(0.05)
        finally:
            inter.post(0x0205, 0, 0)  # WM_RBUTTONUP

    # ------------------------------------------------------------------
    # 对正闭环: 复用 ok-nte 官方「异象界域 / 自动小旋风」的导航骨架
    #
    # 官方并没有「旋转角度」这一步，两套实现都是视觉闭环:
    #  * 异象界域 AnomalyTask / BaseNTETask.walk_to_treasure
    #    -> MovementMixin.walk_to_box(find_treasure, end_condition=find_interac,
    #       y_offset=0.1, x_threshold=0.15): 每帧读目标 box.center() 的 x 与
    #       屏幕中心 0.5 比较，未居中按 a/d 横移，居中才按 w/s；目标丢失 1s
    #       (TARGET_LOST_TIMEOUT) 就 rotate_and_find() —— a 侧移一步 +
    #       middle_click() 复位镜头，最多 4 次；a/d 在 3s 内换向 4 次判定
    #       镜头歪了，按 s 后退 + middle_click() 复位。
    #  * 自动小旋风 WhirlwindTask: 唯一真正算度数的，check_mini_map_arrow()
    #    用 find_rotated_template 读小地图箭头角度，与 TARGET_NAVIGATION_ANGLE
    #    (-156°) 比；容差 4.5°；_is_navigation_clamped() 在误差变号且都
    #    <=15° 时判定收敛；_confirm_navigation_angle() 到位后二次读帧确认；
    #    _release_navigation_keys() 保证不残留方向键。
    #
    # 两套都用 WASD + middle_click 复位镜头，与「只能鼠标转视角、转动时不按
    # WASD、确认正对后再按 W」冲突，所以这里复用的是闭环骨架：
    #   a/d 横移        -> _rotate_camera() 右键拖动 (纯鼠标)
    #   middle_click()  -> 只在目标丢失后的重扫阶段使用 (同样不按 WASD)
    #   角度偏差/容差   -> 距离标记 x 偏差 + facing_tolerance
    #   clamp / 二次确认 / 释放方向键 -> 原样照搬 WhirlwindTask
    # ------------------------------------------------------------------

    def _release_movement_keys(self):
        """WhirlwindTask._release_navigation_keys: 转向前硬保证松开 WASD。"""
        if self._dry:
            return
        for key in ("w", "a", "s", "d"):
            try:
                self.send_key_up(key)
            except Exception:
                pass

    def _read_wave_sample(self):
        """返回 ((已完成, 总数), 非法读数待重读)。

        复用官方 TracklessRealmTask._read_wave_sample：区分「界面没显示
        波次」和「显示了但读成非法值（如 12/2）」。后者缩小到纯数字区域
        重读；仍读不出时调用方应等一帧重试，而不是当成没怪出去乱走。
        """
        boxes = self._ocr_region(WAVE_BOX, "wave_counter")
        text = "".join(str(getattr(box, "name", "")) for box in boxes)
        wave = parse_wave_text(text)
        if wave is not None or RE_WAVE_TEXT.search(text.replace(" ", "")) is None:
            return wave, False
        digits = self._ocr_region(WAVE_NUMBER_BOX, "wave_number")
        digit_text = "".join(str(getattr(box, "name", "")) for box in digits)
        wave = parse_wave_text(digit_text)
        return wave, wave is None

    def _wave_counter(self):
        """解析怪物波次 HUD 的 (当前, 总数)；读不到返回 None。"""
        return self._read_wave_sample()[0]

    def _next_station_line(self, current=None):
        """当前行线的下一条（按本站行线顺序）；current 未知时退回最后一条（旧口径）。

        普通站两线：上行线→下行线；第 12 站三线：上行线→中行线→下行线。
        已经是最后一条（下行线）时返回 None。
        """
        lines = tuple(getattr(self, "_station_lines", None) or STATION_LINES_TWO)
        if not current:
            return lines[-1]
        try:
            idx = lines.index(current)
        except ValueError:
            return lines[-1]
        return lines[idx + 1] if idx + 1 < len(lines) else None

    def _station_cleared_allowed(self):
        """官方同款清站半场门槛：还有行线没打完 / 等下一行线转场时不许判清站。

        普通站（1~11）是 上行线→下行线 两线；第 12 站改版后是
        上行线→中行线→下行线 三条路线（`_station_lines`）。
        若全程没读到过站名 HUD（`_seen_lines` 为空），退回旧的波次+脱战判据，
        不让 OCR 标定差异把任务卡死在站内。
        """
        if getattr(self, "_awaiting_lower_combat", False):
            return False
        lines = tuple(getattr(self, "_station_lines", None) or STATION_LINES_TWO)
        last = lines[-1]
        current = getattr(self, "_current_station_line", None)
        if current and current != last:
            return False
        seen = getattr(self, "_seen_lines", []) or []
        if seen and last not in seen and any(line in seen for line in lines[:-1]):
            return False
        return True

    def _wave_done(self):
        """怪物波次 HUD 显示 N/N 且本半场确实打完 → 本站刷怪已全部完成。

        **N/N 的语义是「第 N 波（共 N 波）正在进行」**，不是「已打完」：
        2026-11-14 20:53:44 手动第 12 站实拍（`observations/manual_run/`）
        里 boss 玛门满血、战斗刚开始，左上 HUD 已经是「怪物波次 1/1」。

        旧实现只判 `current >= total and not in_combat`，等于「只要战斗标志
        有任何一刻掉下来就宣布本站结束」——而官方战斗检测在 boss 长血条上
        本来就会间歇性漏检（见 `_enemy_health_bar` 段注释），所以这是一个
        潜伏的提前收尾 bug：`_fight_station` 里 `_seek_spawn` 失败一次就会
        走到这里并直接 return。

        现在的判据要求三件事同时成立，缺一不可：
          1. HUD 显示最后一波已开始（N/N）；
          2. 本半场真的打过（`_half_combat_seen`），否则开局就是 N/N；
          3. 血条消失 **且** 脱战状态连续保持 2 秒（滞回），单帧抖动不算。
        """
        wave = self._wave_counter()
        if wave is None:
            return False
        if not self._station_cleared_allowed():
            self._wave_quiet_since = None
            return False
        current, total = wave
        if current < total:
            self._wave_quiet_since = None
            return False
        if not getattr(self, "_half_combat_seen", False):
            return False
        if self._enemy_health_bar_cached() or self._combat_flag_cached(0.25):
            self._wave_quiet_since = None
            return False
        now = time.time()
        since = getattr(self, "_wave_quiet_since", None)
        if since is None:
            self._wave_quiet_since = now
            return False
        return now - since >= 2.0

    def _fight_end_seen(self):
        """本站战斗已结束的强信号（不含乘务员——她在半场间也可能可见）。

        01:00 实跑证据：下行线打完后角色持 W 盲走了 ~50s，直到撞到乘务员
        身上把对话撞开（去下一站/再次游览/结束行程），`_dialog_open()` 才
        检测到。结算/覆盖弹窗/对话打开三者都只在真正的站末出现。
        """
        return (
            self._has("overwrite_dialog")
            or self._has("settlement")
            or self._dialog_open()
        )

    def _combat_flag_cached(self, interval=0.25):
        """`_is_in_combat()` 的节流版，供 `walk_to_box` 的 end_condition 使用。

        官方 `_walk_to_box_loop` 每帧都调 end_condition，而 `_is_in_combat()`
        会跑整套官方判据（is_boss 模板 + find_lv 47ms + has_health_bar 35ms +
        find_target 的 OpenVINO 推理），单次 100~300ms。逐帧调用等于把寻路
        帧率压到个位数——角色走走停停、反应迟滞，一路顶进怪堆才开始挨打。
        """
        now = time.time()
        if now - getattr(self, "_cf_at", 0.0) >= interval:
            self._cf_at = now
            self._cf_val = bool(self._is_in_combat())
        return bool(getattr(self, "_cf_val", False))

    def _fight_end_cached(self, interval=0.5):
        """`_fight_end_seen()` 的节流版（它要跑全帧 OCR，结算界面不会 0.5s 内消失）。"""
        now = time.time()
        if now - getattr(self, "_fe_at", 0.0) >= interval:
            self._fe_at = now
            self._fe_val = bool(self._fight_end_seen())
        return bool(getattr(self, "_fe_val", False))

    def _spawn_reached(self):
        """`walk_to_box` 的 end_condition —— 会被**每帧**调用，必须便宜。

        官方 `_walk_to_box_loop` 的循环体是
        `while not timer.expired(): self.next_frame(); end_condition()`，
        没有任何 sleep。这里先看最便宜的「踩到圆环」，再查节流后的战斗标志；
        原实现是「每帧全套战斗检测 + 每帧全帧 OCR」，单帧 100~300ms，
        寻路帧率被压到 3~10Hz。

        对照：手动玩的时候 `AutoCombatTask` 是独立 10Hz 触发器，走路是你自己
        按的，两套互不阻塞——所以「手动快、脚本慢」。
        """
        if self._spawn_arrived():
            return True
        return self._combat_flag_cached(0.25) or self._fight_end_cached(0.5)

    def _spawn_arrived(self):
        """走到圆环脚下了：不该再往前顶。

        16:37 实跑「走过了」的直接原因：end_condition 只有「进战斗/结算」，
        而真正的刷怪触发点是踩到圆环。walk_to_box 只要 x 居中就一路按 w，
        于是从圆环上直接走过去，直到撞进怪堆、挨了打才被动进战斗。
        判据用两个便宜信号：靶心标记的屏幕 y（越靠下越近，>=0.84 基本在
        脚下）与「NNm」读数（<=3m）。加 2 秒启动门槛，避免 walk_to_box 的
        0.5s 预检在第一帧就把它判成"已到达"而原地空转。
        """
        if time.time() - getattr(self, "_walk_started_at", 0.0) < 2.0:
            return False
        # 必须"先远后近"才算到达。半场开始时角色本来就站在圆环上（19:03
        # 实跑：刚交给 walk_to_box 1 秒就判到达），这时站定等刷怪是白等——
        # 真正的刷怪触发在场地里面。只有在本轮见过"远处"标记（y<0.60）
        # 之后，y>=arrive_y 才代表"走过来并踩上了"。
        #
        # 阈值 0.80→0.84（2026-11-14 22:57）：0.80 时约四分之一的波次会在
        # 还差两三步时就判到点、站定干等 6 秒，白丢 20~25 秒/半场。0.84 让
        # 角色真正踩上圆环再停，代价是提前量变小（略延迟到点判定），符合
        # "宁可晚半秒停、不要提前两米停"的口径。
        if not getattr(self, "_nav_far_seen", False):
            return False
        arrive_y = float(
            self.profile.get("waypoint", {}).get("arrive_y", 0.84)
        )
        if time.time() - getattr(self, "_nav_last_seen", 0.0) < 1.5:
            if float(getattr(self, "_nav_last_y", 0.0)) >= arrive_y:
                return True
        now = time.time()
        if now - getattr(self, "_arrive_ocr_at", 0.0) >= 1.5:
            self._arrive_ocr_at = now
            self._ocr_cache = None
            marker = self._read_distance_marker()
            if marker is not None and marker[0] <= 3:
                return True
        return False

    def _hud_waypoint(self):
        """Detect the fixed cyan + white-triangle off-screen objective marker.

        它是**固定 HUD 边缘指示器**（右侧 x≈0.886 / 左侧 x≈0.142，位置恒定，
        2026-11-14 用 040/041 两帧同分同坐标证明），表示目标在镜头外的哪一
        侧。它 tells us a target exists and roughly which way to face; it is
        NOT something to walk towards —— 拿它当 walk_to_box 的目标会让角色
        一直横移，横移不改镜头角度，指示器永远停在边缘。
        Returns (x_fraction, y_fraction) of the ring centre or None.
        """
        frame = self.frame
        if frame is None:
            return None
        height, width = frame.shape[:2]
        best = None
        for x0f, x1f in ((0.04, 0.22), (0.78, 0.96)):
            x0, x1 = int(width * x0f), int(width * x1f)
            y0, y1 = int(height * 0.18), int(height * 0.78)
            roi = frame[y0:y1, x0:x1]
            if roi.size == 0:
                continue
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            mask = cv2.inRange(
                hsv, np.array([75, 70, 120]), np.array([105, 255, 255])
            )
            contours, _ = cv2.findContours(
                mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            for contour in contours:
                area = cv2.contourArea(contour)
                x, y, box_w, box_h = cv2.boundingRect(contour)
                if not (500 <= area <= 2200):
                    continue
                if not (24 <= box_w <= 60 and 24 <= box_h <= 60):
                    continue
                if not (0.7 <= box_w / max(1, box_h) <= 1.4):
                    continue
                if best is None or area > best[0]:
                    best = (area, x0 + x + box_w / 2, y0 + y + box_h / 2)
        if best is None:
            return None
        return best[1] / width, best[2] / height

    def _hud_waypoint_stable(self, tolerance=0.06):
        """边缘指示器的「两帧一致」判定，用来把噪声挡在转向决策之外。

        2026-11-14 21:30 用手动跑图的 288 帧做精度审计：`_hud_waypoint()`
        单独调用命中 **122 帧（42%）**，坐标从 x=0.026 散到 x=0.973，
        实际内容分别是队伍头像下的青色血弧、buff 卡片的青色圆形图标、
        技能图标、水面/玻璃反光。也就是说它几乎没有判别力，单独信它
        转镜头等于按噪声转——这正是「先空转好几圈才朝圆环走」的来源。

        真指示器是固定在屏幕边缘的世界方向提示，镜头不动时相邻两帧
        的位置几乎不变；噪声（角色动画、特效闪烁）则会跳。所以这里
        隔一帧复采，两次都命中且 x 偏差 < tolerance 才算可信。
        """
        first = self._hud_waypoint()
        if first is None:
            return None
        self.sleep(0.12)
        try:
            self.next_frame()
        except Exception as exc:
            logger.debug(f"next_frame failed: {exc}")
            return None
        self._ocr_cache = None
        second = self._hud_waypoint()
        if second is None:
            return None
        if abs(second[0] - first[0]) > tolerance:
            return None
        return second

    def _face_objective_by_hud(self, steps=10, drag=280):
        """用边缘指示器把镜头转向目标，**一旦目标入镜立刻停**。

        只转镜头、绝不横移。这是 15:20 实跑「跑到边界」的正面修复：
        指示器在右侧说明目标在镜头右方，唯一有效的动作是右键拖动转镜头。
        横移不会改变镜头角度，指示器会永远停在边缘，于是角色一路横着撞到
        场景边界。

        17:15 实跑暴露的两个细节，这里都补上了：
          * 只转 6 步 × 260px ≈ 90°，目标在侧后方时根本转不到 → 抬到
            10 步 × 280px（按 drag_gain=-0.000646 折算约 190°）；
          * 旧版「指示器一消失就返回」，而指示器会因为遮挡/单帧抖动静默，
            于是提前收工 → 现在改成「指示器消失但目标还没入镜就沿上一次
            方向继续转」，直到 `_nav_marker()` 命中或步数用尽。

        2026-11-14 21:30 追加：连续两帧位置不一致的命中一律当噪声，立刻
        停止转向并交回调用方（`rotate_and_find` 至少还有目标检测兜底）。
        """
        if self._dry:
            return False
        direction = 0
        for _ in range(max(1, int(steps))):
            if self._nav_marker() is not None:
                return True
            hud = self._hud_waypoint_stable()
            if hud is not None:
                direction = 1 if hud[0] >= 0.5 else -1
            elif direction == 0:
                # 从来没有稳定指示器：目标不靠边缘提示，交给 rotate_and_find。
                return False
            else:
                # 曾经稳定、现在不稳定：可能是指示器被遮挡，也可能是本来就
                # 是噪声。继续按上一次方向转只会空转，直接收工。
                self._log("边缘指示器读数不稳定，停止转向改由目标检测兜底")
                return False
            self._rotate_camera(int(drag) * direction)
            self.sleep(0.25)
            try:
                self.next_frame()
            except Exception as exc:
                logger.debug(f"next_frame failed: {exc}")
            self._ocr_cache = None
            if self._is_in_combat() or self._fight_end_seen():
                return False
        return self._nav_marker() is not None

    def _stable_waypoint(self, samples=2):
        """Only navigate when the marker holds a consistent x across frames.

        Loading/transition frames can produce a one-off cyan blob; requiring
        two agreeing reads avoids chasing them.
        """
        first = self._find_waypoint()
        if first is None:
            return None
        for _ in range(samples - 1):
            self.next_frame()
            second = self._find_waypoint()
            if second is None or abs(second.x - first.x) > 40:
                return None
        return first

    def _spawn_target(self):
        """find_function for the official walk_to_box(): one trackable Box.

        官方异象界域传的是 find_treasure() 返回的宝箱模板框；这里换成轨外之境
        里实际能识别到的世界空间标记（都会随视角移动）:
          1. 靶心导航标记 _nav_marker()  ← 主判据（灰度模板，抗背景）
          2. 「NNm」距离标签的 OCR 文本框 _read_distance_marker()  ← 兜底
        右侧队伍栏的屏外圆环是固定 HUD，位置不随角色横移变化，拿它当目标会
        让 walk_to_box 一直按 d 撞墙，所以只在 _seek_spawn 里做存在性提示。
        两个 Box 的 y 都压到画面上方 0.18h：配合 y_offset=0.1，官方
        _calc_walk_direction 在 x 居中后恒定给出 w，正是刷怪点需要的行为。
        """
        marker = self._nav_marker_cached()
        if marker is not None:
            self._spawn_last_target = marker
            self._nav_last_seen = time.time()
            return marker
        # 官方 walk_to_box 每帧都会回调 find_function，而距离标签要跑全帧 OCR。
        # 节流到 0.3s 一次，期间复用上一帧信标；walk_to_box 的目标丢失容忍
        # 是 1s，短于它就不会误触发 rotate_and_find 重扫。
        now = time.time()
        if now - getattr(self, "_spawn_ocr_at", 0.0) < 0.3:
            return getattr(self, "_spawn_last_target", None)
        self._spawn_ocr_at = now
        self._ocr_cache = None
        marker = self._read_distance_marker()
        frame = self.frame
        target = None
        if marker is not None and frame is not None:
            height, width = frame.shape[:2]
            cx = int(marker[1] * width)
            target = Box(max(0, cx - 20), int(height * 0.18), 40, 24, name="distance")
            self._nav_last_seen = time.time()
        self._spawn_last_target = target
        return target

    def _prime_spawn_target(self):
        """官方 walk_to_box 只有 0.5s 预检，进预检前强制刷新一次信标。

        _spawn_target() 为了省全帧 OCR 做了 0.3s 节流；若节流窗口恰好落在
        预检里，find_function 会连续返回 None，walk_to_box 直接判 False
        （22:27:45 → 22:27:46 只隔 0.7s 的秒退就是这个）。清零节流并取一帧，
        让预检的第一次回调必然跑一次真实识别，消除这个人为空窗。
        """
        self._spawn_ocr_at = 0.0
        self._spawn_last_target = None
        self._ocr_cache = None
        try:
            self.next_frame()
        except Exception as exc:
            logger.debug(f"next_frame failed: {exc}")
        primed = self._spawn_target()
        logger.debug(f"primed spawn target: {primed is not None}")
        return primed

    def _sweep_for_target(self, direction=1, max_steps=6):
        """旋转镜头扫描圆环/距离标记（用户要的「旋转-识别-靠近」闭环）。

        walk_to_box 跟丢后的第一选择不再是盲走：每步右键拖动约 480px，
        每步之后检查青色圆环与 NNm 距离标记；找到即返回交给官方闭环。
        """
        if self._dry:
            return None
        for step in range(max_steps):
            self.next_frame()
            self._ocr_cache = None
            if self._is_in_combat() or self._fight_end_seen() or self._has("route"):
                return None
            bullseye = self._nav_marker()
            if bullseye is not None:
                self._log(f"扫描: 第 {step + 1} 步找到导航标记")
                self._nav_last_seen = time.time()
                return bullseye
            marker = self._read_distance_marker()
            if marker is not None:
                frame = self.frame
                height, width = frame.shape[:2]
                cx = int(marker[1] * width)
                self._log(f"扫描: 第 {step + 1} 步找到 {marker[0]}m 距离标记")
                self._nav_last_seen = time.time()
                return Box(max(0, cx - 20), int(height * 0.18), 40, 24, name="distance")
            self._rotate_camera(480 * direction)
            self.sleep(0.3)
        return None

    def _walk_to_spawn_official(self, label, limit):
        """直接复用 ok-nte 异象界域的寻路三件套，不再自己实现转向。

        AnomalyTask.walk_until_interac / MovementMixin.rotate_and_find /
        MovementMixin.walk_to_box 的原样组合:
          middle_click() 复位镜头 -> rotate_and_find() 扫一圈找回目标 ->
          walk_to_box(find, end_condition, y_offset=0.1, x_threshold=0.15):
          每帧用目标 x 与 0.5 的偏差闭环 a/d 对齐、居中后 w 前进；目标丢失
          1s 自动再 rotate_and_find；a/d 频繁换向会后退 s + 中键复位。
        end_condition 用「刷出敌人」，对应官方的「出现 F 交互提示即停」。
        """
        if self._dry:
            return False
        self._release_movement_keys()
        if self._has("route"):
            self._log(f"{label}: 路线图可见，跳过寻路")
            return False
        try:
            self.middle_click(after_sleep=0.2)
        except Exception as exc:
            logger.debug(f"middle_click failed: {exc}")
        self.next_frame()
        self._ocr_cache = None
        if self._is_in_combat():
            self._log(f"{label}: 复位镜头后已刷出敌人")
            return True
        # ① 先用边缘指示器做**一次**决定性转向：它直接给出目标在镜头哪一
        #    侧，最多 6 步 ≈ 1560px，转到位就停。旧流程上来就
        #    rotate_and_find(count=4)，每组是「横移 a + 中键复位 ≈ 90°」，
        #    目标明明就在侧后方也要空转 4 圈——16:37 实跑「一直转镜头、
        #    转了好几圈才朝圆环走」就是这条路径。
        self._walk_started_at = time.time()
        self._nav_far_seen = False
        # ① 靶心**已经**在画面里就一步都不用转，直接进闭环跟随。
        #    旧顺序是「先看边缘指示器」，而 `_hud_waypoint()` 在手动跑图的
        #    288 帧里有 122 帧误报（42%，队伍头像血弧/技能图标/buff 卡片/
        #    水面反光），于是一个假读数就能把镜头从已经看得见的目标上转走，
        #    转 6 步 ≈ 150° 再重新搜——这正是「先空转好几圈才朝圆环走」。
        found = self._spawn_target()
        if found is None and not self._is_in_combat():
            if self._hud_waypoint_stable() is not None:
                self._face_objective_by_hud(steps=6)
                self.next_frame()
                self._ocr_cache = None
                if self._is_in_combat():
                    self._log(f"{label}: 转向后已刷出敌人")
                    return True
                found = self._spawn_target()
        if found is None:
            # ② 连指示器都没有（目标在正后方/被挡）才做小圈搜索，2 组封顶。
            try:
                found = self.rotate_and_find(
                    self._spawn_target, self._spawn_reached, count=2
                )
            except Exception as exc:
                logger.debug(f"rotate_and_find failed: {exc}")
                found = None
        if found is not None and not self._is_in_combat():
            self._log(f"{label}: 已识别到目标标记，交给官方 walk_to_box 跟随")
        wp = self.profile.get("waypoint", {})
        try:
            y_offset = float(wp.get("y_offset", 0.1))
            x_threshold = float(wp.get("x_threshold", 0.15))
        except (TypeError, ValueError):
            y_offset, x_threshold = 0.1, 0.15
        try:
            for attempt in range(2):
                self._prime_spawn_target()
                started = time.time()
                try:
                    reached = self.walk_to_box(
                        self._spawn_target,
                        time_out=limit if attempt == 0 else min(limit, 12.0),
                        end_condition=self._spawn_reached,
                        y_offset=y_offset,
                        x_threshold=x_threshold,
                    )
                except Exception as exc:
                    self._log(f"{label}: walk_to_box 异常: {exc}")
                    logger.debug(f"walk_to_box failed: {exc}")
                    reached = False
                elapsed = time.time() - started
                if reached:
                    if self._fight_end_seen():
                        self._log(f"{label}: 寻路中途检测到站末信号，提前收尾")
                        return True
                    if self._is_in_combat():
                        self._log(f"{label}: 官方寻路已刷出敌人")
                        return True
                    # 只是「走到圆环」还没刷怪：站定等触发，不再一路顶过去
                    # （16:37 那次走过圆环、挨打后才被动进战斗）。
                    if self._spawn_arrived():
                        self._log(f"{label}: 已到圆环脚下，站住等待刷怪")
                        for _ in range(12):
                            self.sleep(0.5)
                            if self._is_in_combat():
                                self._log(f"{label}: 站定后刷出敌人")
                                return True
                            if self._fight_end_seen():
                                return True
                        # 站了 6 秒还没刷：清掉"近处"记忆，交给盲走推进触发区，
                        # 否则下一次预检会立刻又判成已到达，原地打转。
                        self._nav_last_seen = 0.0
                        self._nav_last_y = 0.0
                        return False
                    return True
                # end_condition 抖动时 walk_to_box 可能返回 False 但怪已刷出。
                if self._is_in_combat():
                    self._log(f"{label}: 官方寻路结束后检测到已进入战斗")
                    return True
                if self._fight_end_seen():
                    self._log(f"{label}: 寻路结束后检测到站末信号，提前收尾")
                    return True
                if attempt == 0 and elapsed < 2.0:
                    # 只针对「预检秒退」重试：复位镜头 + 小幅重扫后再来一次。
                    # 跟随很久才失败说明目标确实跟丢，直接兜底更快（实跑兜底
                    # 4.7s 就能刷怪），不值得再耗一轮。
                    self._log(f"{label}: 路标预检未命中，复位镜头重扫后重试一次")
                    try:
                        self.middle_click(after_sleep=0.2)
                        self.rotate_and_find(
                            self._spawn_target, self._spawn_reached, count=2
                        )
                    except Exception as exc:
                        logger.debug(f"retry rotate_and_find failed: {exc}")
                    continue
                break
            # 官方寻路跟丢后先做「旋转镜头找圆环」扫描（盲走实测会撞栅栏）：
            # 左右各扫半圈，找到圆环/距离标记就再交给 walk_to_box 一轮。
            for sweep_round in range(2):
                # 标记刚在画面下半部出现 = 刷怪点近在咫尺，直接冲刺比原地
                # 扫描更快。y>0.62 取自实跑帧（近距标记落在 0.80~0.88），
                # 远距标记在 0.18~0.45。
                if (
                    time.time() - getattr(self, "_nav_last_seen", 0.0) < 6.0
                    and getattr(self, "_nav_last_y", 0.0) > 0.62
                ):
                    self._log(
                        f"{label}: 标记刚在近处出现（y={self._nav_last_y:.2f}），"
                        "跳过扫描直接冲刺"
                    )
                    break
                target = self._sweep_for_target(direction=1 if sweep_round == 0 else -1)
                if target is None:
                    break
                self._log(f"{label}: 扫描找回目标标记，继续官方寻路")
                self._prime_spawn_target()
                try:
                    reached = self.walk_to_box(
                        self._spawn_target,
                        time_out=min(limit, 20.0),
                        end_condition=self._spawn_reached,
                        y_offset=y_offset,
                        x_threshold=x_threshold,
                    )
                except Exception as exc:
                    logger.debug(f"walk_to_box (sweep) failed: {exc}")
                    reached = False
                if reached or self._is_in_combat():
                    self._log(f"{label}: 官方寻路已刷出敌人")
                    return True
                if self._fight_end_seen():
                    self._log(f"{label}: 寻路中途检测到站末信号，提前收尾")
                    return True
        finally:
            self._release_movement_keys()
        if self._fight_end_seen():
            self._log(f"{label}: 站末信号已出现，跳过盲走直接收尾")
            return True
        self._log(f"{label}: 没有稳定路标可跟随，退回官方式直走兜底")
        return self._advance_until_combat(label, limit)

    def _seek_spawn(self, label, limit=None):
        """Reach the next spawn point via the official ok-nte navigation loop."""
        limit = float(limit) if limit else self._input("walk_max_seconds", 30)
        if self._dry:
            return self._advance_until_combat(label, limit)
        hud = self._hud_waypoint()
        if hud is not None:
            self._log(f"{label}: 检测到屏外目标指示器 ({hud[0]:.2f},{hud[1]:.2f})")
        return self._walk_to_spawn_official(label, limit)

    def _frame_signature(self):
        """Coarse frame hash used to detect 'walking into a fence'.

        The official dungeon tasks compare target positions; here there is no
        reliable world marker, so a near-identical downsampled frame while a
        movement key is held means the character is not actually moving.
        """
        frame = self.frame
        if frame is None:
            return None
        small = cv2.resize(frame, (64, 36))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        return int(gray.astype(np.int32).sum())

    def _nav_progress(self):
        """返回 (kind, value, higher_is_better)，用于判断「是否真的在靠近」。

        三个信号按可靠性/代价排序，先取到哪个用哪个：
          marker_y  靶心标记屏幕纵向比例（越靠下越近，模板匹配，最可靠）
          metres    「NNm」距离读数（越小越近，全帧 OCR，贵）
          minimap   小地图气泡到箭头的像素距离（越小越近，最便宜）
        OCR 在没有标记时也要用，但 `_texts` 有帧内缓存，单次可控。
        """
        frame = self.frame
        if frame is None:
            return None
        marker = self._nav_marker_cached(0.3)
        if marker is not None:
            height = frame.shape[0]
            return ("marker_y", float(marker.y + marker.height / 2) / height, True)
        now = time.time()
        if now - getattr(self, "_nav_progress_ocr_at", 0.0) >= 1.5:
            self._nav_progress_ocr_at = now
            self._ocr_cache = None
            metres = self._read_distance_marker()
            if metres is not None:
                return ("metres", float(metres[0]), False)
        state = self._minimap_objective()
        if state is not None:
            return ("minimap", float(state[1]), False)
        return None

    def _advance_until_combat(self, label, limit=None, allow_detour=True):
        """Hold W until mobs spawn - the pattern proven by AnomalyTask.

        The official 异象界域 / 异象追猎 tasks do three things we were missing:
          1. middle_click() to lock/reset the camera before any navigation;
          2. send_key_down() held continuously instead of short 0.8s bursts
             (a burst loop has ~50% duty cycle and stalls on fences);
          3. when stuck, sidestep a/d and back off with s, then middle_click()
             to re-centre, rather than spinning the camera 90 degrees.
        Verified against the user's 205s recording: after 挑战成功 the
        character runs straight at the objective for ~10s with no camera spin.
        """
        limit = float(limit) if limit else self._input("walk_max_seconds", 30)
        if self._dry:
            return False
        key = str(self.profile.get("inputs", {}).get("walk_key", "w"))
        started = time.time()
        polls = 0
        stuck = 0
        last_sig = None
        # 「是否在靠近」闭环的状态（见循环内说明）
        progress_at = 0.0
        best_kind = None
        best_value = 0.0
        last_gain = time.time()
        recoveries = 0
        try:
            self.middle_click(after_sleep=0.2)
        except Exception as exc:
            logger.debug(f"middle_click failed: {exc}")
        self.send_key_down(key)
        # 官方 walk_until_combat(run=True)：按一次 Shift 进入冲刺，直线跑
        # 更快到达刷怪点（战斗中 Shift 是闪避，此处必在脱战状态）。
        try:
            self.send_key("lshift")
        except Exception as exc:
            logger.debug(f"shift sprint failed: {exc}")
        try:
            while time.time() - started < limit:
                self.next_frame()
                self._ocr_cache = None
                if self._is_in_combat():
                    self._log(f"{label}: 前进 {time.time() - started:.1f}s 后进入战斗")
                    return True
                polls += 1
                if polls % 6 == 0:
                    if self._dismiss_tutorial():
                        continue
                    if self._fight_end_seen():
                        self._log(f"{label}: 结算/对话/覆盖信号出现，停止前进")
                        return False
                    state = self._state()
                    if state in ("settlement", "route", "overwrite_dialog", "supply", "defeat"):
                        self._log(f"{label}: 界面已变为 {state}，停止前进")
                        return False
                # ----------------------------------------------------------
                # 卡死判据：从「整帧灰度求和」换成「是否真的在靠近目标」。
                # 15:20 实跑证明旧判据基本失效：波池关水面反光/怪物动画让
                # 帧签名恒变，stuck 永远清零，于是按住 W 一路跑到场景边界。
                # 现在用三个真进度信号（越靠下/越小 = 越近）：
                #   1) 靶心标记屏幕 y（模板匹配，最可靠）
                #   2) NNm 距离读数（全帧 OCR，节流 1.5s）
                #   3) 小地图气泡像素距离（世界坐标，最便宜）
                # 三者都拿不到时才退回帧签名。
                now = time.time()
                if now - progress_at >= 0.45:
                    progress_at = now
                    signal = self._nav_progress()
                    if signal is not None:
                        kind, value, higher_is_better = signal
                        eps = {"marker_y": 0.02, "metres": 0.9, "minimap": 2.0}[kind]
                        if kind != best_kind:
                            best_kind, best_value, last_gain = kind, value, now
                        else:
                            gain = (
                                (value - best_value)
                                if higher_is_better
                                else (best_value - value)
                            )
                            if gain >= eps:
                                best_value = value
                                last_gain = now
                    else:
                        # 无进度信号：退回帧签名（阈值与连续次数都放宽，
                        # 避免动画抖动误判为卡死）。
                        sig = self._frame_signature()
                        if sig is not None and last_sig is not None and abs(sig - last_sig) < 25000:
                            stuck += 1
                        else:
                            stuck = 0
                        last_sig = sig
                        if stuck >= 20:
                            last_gain = min(last_gain, now - 2.6)
                if now - last_gain > 2.6 and allow_detour:
                    # 2.6s 内没有任何靠近迹象 = 撞墙 / 跑错方向。
                    last_gain = now
                    recoveries += 1
                    # ① 先修「朝向」，再谈「绕障」。15:20 实跑的错就是角色
                    # 朝反方向一路跑到边界；这时横移只会加深错误。边缘指示器
                    # 明确指出目标在镜头外的哪一侧，正确动作是转镜头。
                    hud = self._hud_waypoint()
                    if hud is not None and not self._dry:
                        side_name = "右" if hud[0] >= 0.5 else "左"
                        self._log(f"{label}: 目标在镜头{side_name}侧，转镜头对准")
                        self.send_key_up(key)
                        aligned = self._face_objective_by_hud()
                        if aligned or self._is_in_combat():
                            self.send_key_down(key)
                            stuck = 0
                            last_sig = None
                            best_kind = None
                            self.sleep(0.12)
                            continue
                        self.send_key_down(key)
                        stuck = 0
                        last_sig = None
                        best_kind = None
                    # ② 小地图粉气泡标记（世界坐标系，增益已在静止状态标定）
                    if not self._dry and self._minimap_turn_towards(7):
                        self._log(f"{label}: 小地图校正朝向后继续前进")
                        self.send_key_down(key)
                        try:
                            self.send_key("lshift")
                        except Exception:
                            pass
                        stuck = 0
                        last_sig = None
                        best_kind = None
                        self.sleep(0.12)
                        continue
                    # ③ 最后才是侧移绕障。Do NOT press s or middle_click
                    # here - that undoes the detour and points the character
                    # back at the fence (observed in the 20:53 run).
                    hud = self._hud_waypoint()
                    side = "d" if (hud is None or hud[0] > 0.5) else "a"
                    self._log(f"{label}: 前方被挡，向{'右' if side == 'd' else '左'}侧移绕开")
                    self.send_key_up(key)
                    self.send_key_down(side)
                    try:
                        self.sleep(1.2)
                    finally:
                        self.send_key_up(side)
                    self.send_key_down(key)
                    stuck = 0
                    last_sig = None
                    best_kind = None
                    if recoveries >= 3:
                        # 三次纠偏仍无进展：放弃盲走，交回 _find_spawn 用
                        # walk_to_box + rotate_and_find 重新捕获标记，
                        # 比继续沿边界盲跑有价值得多。
                        self._log(f"{label}: 连续 {recoveries} 次纠偏无效，停止盲走重捕标记")
                        self._evidence("nav_blind_abort")
                        return False
                self.sleep(0.12)
        finally:
            self.send_key_up(key)
        self._log(f"{label}: 前进 {limit:.0f}s 仍未进入战斗")
        return False

    def _team_status(self):
        try:
            if not self.wait_in_team(time_out=5, raise_if_not_found=False):
                return TeamSurvivalStatus.WIPED
            if any(char is not None and char.is_dead for char in self.chars):
                return TeamSurvivalStatus.DEAD
        except Exception as exc:
            logger.debug(f"team status check failed: {exc}")
        return TeamSurvivalStatus.NO_DEATHS

    def _wait_combat_end(self, label, timeout):
        started = time.time()
        last_log = 0.0
        while self._is_in_combat():
            elapsed = time.time() - started
            if elapsed > timeout:
                self._log(f"{label}: 超过 {timeout}s 战斗仍未结束，按超时处理")
                break
            if elapsed - last_log >= 30:
                self._log(f"{label}: 战斗中 {elapsed:.0f}s")
                last_log = elapsed
            self.sleep(0.5)
        self._log(f"{label}: 脱战，用时 {time.time() - started:.1f}s")
        return self._team_status()

    def _fight_station(self, number):
        """Fight and walk until the run ends.

        Each half of the instance needs the character to walk forward before
        mobs spawn, and the 怪物波次 HUD stays on screen across both halves -
        so it cannot be used as an "in combat" signal. Drive on in_combat():
        fight while it is true, walk forward while it is false, and only trust
        「挑战失败」/ the record dialog as terminal states.
        """
        timeout = int(self._conf(self.CONF_TIMEOUT, 560) or 560)
        deadline = time.time() + timeout * 2
        empty_walks = 0
        enemy_turns = 0
        combat_seen = False
        started = time.time()
        combat_started_at = None
        # 半场级状态：本半场是否真的打过（`_wave_done` 用它排除「开局 1/1」），
        # 以及脱战静默起点（滞回用）。每次进半场都复位。
        self._half_combat_seen = False
        self._wave_quiet_since = None
        # 半场状态（复用官方 TracklessRealmTask）：记录见过的行线，防止上行线
        # 未清完 / 正在切入下一行线时被波次 HUD 误判为清站。
        # 第 12 站改版后是 三条路线（上→中→下），其余站两线（上→下）。
        self._station_lines = tuple(station_lines_for(number))
        self._seen_lines = []
        self._current_station_line = None
        self._awaiting_lower_combat = False
        self._awaiting_line = None
        self._watch_line_switch = False
        self._lower_handoff = False
        self._line_poll_at = 0.0
        # 不挂 combat_end_condition：官方 `_recover_or_end_combat` 自己就是
        # 「target_enemy 连续 2s 找不到敌人 → reset_to_false」，等价于
        # 「血条消失一段时间就脱战」，和手动模式（AutoCombatTask）完全一致。
        # 20:20 那版曾用「波次 X>=Y」判结束，但副本 HUD 一开局就是 `1/1`
        # （19:59 截图），血条一旦漏检就会把刚开始的战斗判成结束。
        while time.time() < deadline:
            self._ocr_cache = None
            # 「寒光流转」当期 buff 弹窗（点击空白区域关闭）会挡住一切输入，
            # 不关掉的话角色站着不动、战斗触发器也不工作。之前只在进图前
            # 处理过一次，进副本后的弹窗没人管（2026-11-14 00:04 实跑）。
            if self._dismiss_tutorial():
                self.next_frame()
                self._ocr_cache = None
                continue
            if self._has("route"):
                # 路线图短暂可见的过渡期（00:42 实锤）：此时寻路会追着
                # 地图上的巨型乘务员装饰乱跑，直接中止交由重试恢复。
                self._log("检测到路线图界面，本站战斗中止（交由重试恢复）")
                return TeamSurvivalStatus.WIPED
            if self._has("defeat"):
                self._log("出现「挑战失败」")
                return TeamSurvivalStatus.WIPED
            # 站名 HUD 行线：等待下一条行线确认期间严格校验，避免转场旧帧误判。
            line = self._read_station_line(
                strict=self._awaiting_lower_combat,
                want=self._awaiting_line if self._awaiting_lower_combat else None,
            )
            if self._awaiting_lower_combat:
                if line != self._awaiting_line:
                    self.sleep(0.5)
                    self.next_frame()
                    self._ocr_cache = None
                    continue
                self._awaiting_lower_combat = False
                self._awaiting_line = None
            if line:
                self._current_station_line = line
                if line not in self._seen_lines:
                    self._seen_lines.append(line)
                    self._log(f"进入半场: {line}")
            in_fight = self._is_in_combat()
            hud = self._has("battle")
            if in_fight or hud:
                combat_seen = True
            if in_fight and self._combat_evidence_cached():
                # 真的打起来了（血条在屏幕上），清掉僵尸态计数。
                self._combat_stale = 0
                # 本半场确实打过 → `_wave_done()` 才允许用 HUD 的 N/N 收尾
                # （副本 HUD 一进图就是 1/1，见 `_wave_done` 注释）。
                self._half_combat_seen = True
            # 「印章」/「对话」also appear on the detail and route screens, so a
            # victory is only trusted after the instance HUD or real combat has
            # been observed at least once. Otherwise the very first loop, still
            # on the detail page, would be reported as a cleared station.
            if combat_seen and (
                self._has("overwrite_dialog")
                or self._has("settlement")
                or self._dialog_open()
            ):
                # 注意：不能用 _has("conductor") 作通关信号——副本里列车
                # UI 本身就带「幽灵号」字样，会误判（12:32 实跑战斗中
                # 被误判成通关，跑去旋转镜头找乘务员 3 分钟）。
                self._log("出现通关界面（已进入过副本）")
                return TeamSurvivalStatus.NO_DEATHS
            if not combat_seen and time.time() - started < 30:
                # Loading into the instance: keep waiting instead of walking.
                self.sleep(0.5)
                self.next_frame()
                continue
            if in_fight:
                empty_walks = 0
                enemy_turns = 0
                if combat_started_at is None:
                    combat_started_at = time.time()
                self._maybe_activate_active_buff(combat_started_at)
                remaining = max(20, int(deadline - time.time()))
                if self._combat_evidence():
                    self._combat_stale = 0
                    # 600s：手动模式的 AutoCombatTask 一场战斗只 `begin` 一次、
                    # 靠官方脱战逻辑自然结束。而 `combat_once` 每次超时都会走
                    # `combat_end()` → `combat_session = None` + `reset_to_false()`
                    # → **清掉 scene 的战斗缓存**，下一场要重新命中一次
                    # `combat_detect`；那一次若刚好怪在视野外，就会 UNCERTAIN
                    # 然后被 `_recover_or_end_combat` 判脱战。所以上限给足，
                    # 让结束由官方判据决定，而不是我们的计时器。
                    # 交战时开启行线切换监视：OCR 站名 HUD，确认切入下一条行线
                    # （普通站=下行线；第 12 站三线=先中行线、再下行线）后由
                    # in_combat 抛出 NotInCombatException，让 combat_once 正常
                    # 收尾并重置队伍。
                    watch_line = self._next_station_line(self._current_station_line)
                    self._watch_line_switch = watch_line or False
                    self._line_poll_at = 0.0
                    self._lower_handoff = False
                    try:
                        with self._station_sleep_checks():
                            try:
                                self.combat_once(
                                    wait_combat_time=5,
                                    max_combat_time=min(600, remaining),
                                    raise_if_not_found=False,
                                    # 官方 `combat_once` 默认 retarget_turn=True，而
                                    # AutoCombatTask（手动模式跑的就是它）用的是配置项
                                    # 「脱战旋转索敌」，默认 **False**。
                                    # True 时 `_recover_or_end_combat -> target_enemy(turn=True)`
                                    # 每轮会 `send_key("a")` 横移 + 中键转镜头，超时也从
                                    # 2s 加到 4.5s——表现就是「怪在眼前挨打，角色却在
                                    # 横移转镜头、不出手」。这里对齐手动模式。
                                    retarget_turn=False,
                                )
                            except (ValueError, RuntimeError) as exc:
                                # 官方 planner 以 id(char) 为键维护 CombatContext。一旦
                                # 角色对象被换掉（load_chars() 重建 / 切人重载），后续
                                # `switch_next_char` 就会抛
                                #   ValueError: character does not belong to the
                                #   current planner cycle
                                # 或 RuntimeError: combat context belongs to an
                                # inactive planner cycle。这类错误重试同一个会话修不好，
                                # 必须整轮重建（2026-11-14 21:52 实跑就是它把任务打崩）。
                                message = str(exc)
                                if "planner cycle" not in message:
                                    raise
                                self._log(
                                    f"官方 planner 会话失效（{message}），重建战斗会话后继续"
                                )
                                self._evidence("planner_cycle_reset")
                                self._reset_combat_session()
                    finally:
                        self._watch_line_switch = False
                        lowered = bool(self._lower_handoff)
                        self._lower_handoff = False
                    if lowered:
                        # 官方 _fight_station_line：结束当前半场后重置战斗状态，
                        # 等严格 OCR 确认进入下一条行线再重新识别队伍开打。
                        self._reset_combat_session()
                        handed = watch_line or STATION_LINE_DOWN
                        if handed not in self._seen_lines:
                            self._seen_lines.append(handed)
                        self._current_station_line = handed
                        self._awaiting_lower_combat = True
                        self._awaiting_line = handed
                        self._half_combat_seen = False
                        self._wave_quiet_since = None
                        self._log(f"进入半场: {handed}（结束上半场战斗并重新识别队伍）")
                        self.sleep(1.0)
                        self.next_frame()
                        self._ocr_cache = None
                        continue
                else:
                    # 僵尸战斗态：in_combat 是框架状态位，UNCERTAIN 分支会
                    # 把它置 True 并写进 scene 缓存，之后一直返回缓存值。
                    # 画面里既没血条、波次也没推进，说明怪在镜头外或压根没
                    # 刷出来——这时调 combat_once 只会让 planner 对着空气放
                    # 技能（17:16 实跑原地站了 3 分钟、波次 0/1）。
                    self._combat_stale = int(getattr(self, "_combat_stale", 0)) + 1
                    if self._combat_stale >= 8:
                        self._log(
                            f"战斗态但无血条/无目标（连续 {self._combat_stale} 次），"
                            "判为僵尸战斗态：清标志并继续寻路"
                        )
                        self._evidence("combat_stale")
                        self._clear_combat_flag()
                        self._combat_stale = 0
                        # 怀疑窗口：接下来 25s 内只认"看得见"的战斗证据，
                        # 防止 scene 缓存立刻把状态位置回 True。
                        self._combat_suspect_until = time.time() + 25
                        self._evidence_at = 0.0
                        self._seek_spawn("刷怪", limit=15)
                    else:
                        self.sleep(1.0)
                self._ocr_cache = None
                continue
            # 曾经的「官方检测未命中 → 拉起战斗会话兜底」已删除：
            # 官方 combat_detect / has_health_bar 在 boss 长血条上的漏检，现在
            # 由本类的 combat_detect() / in_combat() 补强覆盖（见文件上方 combat
            # 段注释）。旧兜底只在「有波次 HUD 但画面上没有血条」时触发——那恰恰
            # 是怪没刷出来的场景，拉起来必然空转：19:03 那轮因此空转 465 次、
            # 吃光 1120s 上限，全程一次真正的战斗都没发生。
            # 官方 TracklessRealmTask：波次未清但尚未入战/画面里没怪时，先看屏外
            # 红色骷髅指示器，短按方向键 + 后台中键回中把镜头转向敌人
            # （最多 12 次，之后才交回 _seek_spawn 盲走/找标记）。
            if not self._dry and enemy_turns < 12:
                enemy_dir = self._find_enemy_direction()
                if enemy_dir is not None:
                    enemy_turns += 1
                    self._log(
                        f"发现屏外敌人指示器，短按 {enemy_dir.upper()} 转向"
                        f"（第 {enemy_turns} 次）"
                    )
                    self._turn_to_enemy(enemy_dir)
                    self.sleep(0.25)
                    self.next_frame()
                    self._ocr_cache = None
                    continue
            # 官方 _read_wave_sample：波次显示但 OCR 读成非法值时先重读，
            # 不要当成「没怪」往外走（会把角色带离刷怪圆环）。
            try:
                _wave_sample, invalid_wave = self._read_wave_sample()
            except Exception as exc:
                logger.debug(f"wave recheck failed: {exc}")
                invalid_wave = False
            if invalid_wave:
                self._log("波次读数非法（如斜杠误读），等待重读后再决定是否寻路")
                self.sleep(0.5)
                self.next_frame()
                self._ocr_cache = None
                continue
            if self._seek_spawn("刷怪", limit=25):
                empty_walks = 0
                continue
            empty_walks += 1
            self._log(f"未刷出敌人（第 {empty_walks} 次），继续前进")
            if self._wave_done():
                self._log("怪物波次已全部完成且脱战，本站战斗结束")
                return TeamSurvivalStatus.NO_DEATHS
            # A rare, small camera nudge after several genuine misses. Repeated
            # 90deg sweeps used to leave the character facing a fence; the
            # official tasks instead re-centre with middle_click().
            if empty_walks in (4, 7) and not self._dry:
                try:
                    self.middle_click(after_sleep=0.3)
                except Exception:
                    pass
                self._log("中键重置视角后继续前进")
            self.sleep(0.5)
            self.next_frame()
            self._ocr_cache = None
            if empty_walks >= 8:
                state = self._state()
                if (
                    state in ("settlement", "route", "overwrite_dialog", "defeat")
                    or self._dialog_open()
                ):
                    self._log("连续多次没有刷出敌人，界面已到结算/路线，按本局结束处理")
                    return TeamSurvivalStatus.NO_DEATHS
                # 2026-11-13 实跑教训：仍在副本内就「按结束处理」会让流程跑去
                # 找乘务员对话（根本不会有对话），用户看到的就是一直按 W。
                self._log(f"连续多次没有刷出敌人且界面仍为 {state}，按失败处理")
                return TeamSurvivalStatus.WIPED
        self._log(f"达到时间上限 {timeout * 2}s，战斗仍未结束，按失败处理")
        # 超时不是通关：此前返回 NO_DEATHS 会让 _finish_room 去找乘务员，
        # 导致「明明站在列车长面前却一直按 W、没有对话」的假象。
        return TeamSurvivalStatus.WIPED

    def _dialog_open(self):
        groups = self.profile.get("keywords", {})
        words = list(groups.get("dialog_next", [])) + list(groups.get("dialog_exit", []))
        text = self._joined("full")
        return any(word and word in text for word in words)

    def _interact_prompt_boxes(self):
        """当前屏幕上的 F 交互提示图标（官方 find_interac 的 Box 列表）。"""
        try:
            prompts = self.find_interac()
        except Exception as exc:
            logger.debug(f"find_interac failed: {exc}")
            return ()
        if not isinstance(prompts, (list, tuple)):
            return ()
        return tuple(p for p in prompts if isinstance(p, Box))

    def _is_prompt_text_box(self, box, prompts):
        """判断 OCR 文本框是不是「F 浮游小姐」这类交互提示文本。

        官方 TracklessRealmTask._is_interact_prompt_box 同款：提示文字在
        交互图标右侧、与图标同一行。若不剔除，名牌锚点会被右下角提示抢走。
        """
        try:
            x, y = box.center()
        except Exception:
            x = getattr(box, "x", 0) + getattr(box, "width", 0) / 2
            y = getattr(box, "y", 0) + getattr(box, "height", 0) / 2
        width = getattr(self, "width", 2560) or 2560
        for icon in prompts:
            ix, iy = icon.center()
            if (
                x > ix
                and getattr(box, "x", 0) <= icon.x + max(icon.width * 6, width * 0.22)
                and abs(y - iy) <= max(icon.height, getattr(box, "height", 0)) * 1.5
            ):
                return True
        return False

    def _conductor_label_box(self):
        """OCR name label, excluding the F-interact prompt text and HUD text.

        官方做法：只在 NPC 搜索区域内找「浮游小姐」，并剔除与 F 提示图标
        对齐的文本；这里同时去掉「幽灵号 / 10320」这类站名 HUD 词，并在多个
        命中里优先取靠近画面中心的那个（名牌通常在乘务员头顶偏中）。
        """
        words = ("浮游小姐", "乘务员", "列车长")
        bad_words = ("幽灵号", "10320")
        prompts = self._interact_prompt_boxes()
        frame = self.frame
        if frame is not None:
            height, width = frame.shape[:2]
        else:
            height, width = 1440, 2560
        candidates = []
        for text, box in self._texts("full"):
            if not any(word in text for word in words):
                continue
            if any(bad in text for bad in bad_words):
                continue
            cx = getattr(box, "x", 0) + getattr(box, "width", 0) / 2
            cy = getattr(box, "y", 0) + getattr(box, "height", 0) / 2
            # 官方 NPC_SEEK_BOX=(0.06,0.10,0.94,0.83)：排除底部 HUD 与顶部区域
            if cx < width * 0.06 or cx > width * 0.94:
                continue
            if cy < height * 0.10 or cy > height * 0.83:
                continue
            if self._is_prompt_text_box(box, prompts):
                continue
            dist = ((cx - width * 0.5) ** 2 + (cy - height * 0.45) ** 2) ** 0.5
            candidates.append((dist, box))
        if not candidates:
            return None
        candidates.sort(key=lambda item: item[0])
        return candidates[0][1]

    def _conductor_sprite_box(self, include_templates=True, anchor=None):
        """Find the cyan owl sprite by colour, with multi-angle templates as backup.

        2026-12-11：尺寸门槛分严格/宽松两档。严格档沿用历史标定
        (95x120)，保证无锚定时的防误报能力（天光柱/HUD 竖条）；宽松档
        (70x85) 只在传入 anchor（名牌框或上一个锁定点）时启用，并要求
        候选中心落在锚定窗口内。12-11 第 11 站真 sprite 实测 82x99，
        两档设计让它能被近景层直接命中，同时不把背景亮物放进来。


        旧实现只认 OCR 名字标签；标签被遮挡、离得远变小时就判「没找到」并
        继续转镜头，即使精灵明明在画面里。精灵是自发光亮青白，实跑截图
        验证过：有精灵时高亮团块面积 8k~28k、竖长形，无精灵时最大噪声仅
        ~1.5k，因此颜色判据能跨角度/跨尺度，比单张模板可靠得多。
        """
        cfg = self.profile.get("conductor_detect", {}) or {}
        frame = self.frame
        if frame is None:
            return None
        height, width = frame.shape[:2]
        blue, green, red = cv2.split(frame)
        b_min = int(cfg.get("blue_min", 175))
        g_min = int(cfg.get("green_min", 175))
        delta = int(cfg.get("blue_red_delta", 45))
        mask = (
            (blue > b_min)
            & (green > g_min)
            & ((blue.astype(np.int16) - red.astype(np.int16)) > delta)
        ).astype(np.uint8) * 255
        top = int(height * float(cfg.get("edge_top", 0.10)))
        bottom = int(height * float(cfg.get("edge_bottom", 0.90)))
        side = int(width * float(cfg.get("edge_side", 0.08)))
        mask[:top, :] = 0
        mask[bottom:, :] = 0
        mask[:, :side] = 0
        mask[:, width - side :] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        min_area = float(cfg.get("min_area", 5000))
        # 严格档：无锚定时沿用历史标定，防天光柱/HUD 竖条误锁。
        strict_height = float(cfg.get("min_height", 120))
        strict_width = float(cfg.get("min_width", 95))
        # 宽松档：只在有锚定（名牌框 / 上一个锁定点）时启用。
        min_height = float(cfg.get("relaxed_min_height", 85))
        min_width = float(cfg.get("relaxed_min_width", 70))
        max_width = float(cfg.get("max_width", 280))
        max_height = float(cfg.get("max_height", 300))
        a_min = float(cfg.get("aspect_min", 0.35))
        a_max = float(cfg.get("aspect_max", 1.2))
        if anchor is None:
            min_height, min_width = strict_height, strict_width
        scale = width / 2560.0
        best = None
        for contour in contours:
            area = cv2.contourArea(contour)
            x, y, box_w, box_h = cv2.boundingRect(contour)
            if area < min_area or box_h < min_height or box_w < min_width:
                continue
            # 2026-11-28 第 5 轮实跑：本层把穿过画面的**明亮天光柱**当成乘务员
            # 锁了 30s+（框 604x628 / 656x561 / 372x345…），把真信标压在
            # 链底。真 sprite 实测 100x170 ~ 156x229（第 2-4 轮 + 第 5 轮
            # 52s），天光最小时也有 329x349。加尺寸上限把这类背景光柱挡掉。
            if box_w > max_width or box_h > max_height:
                continue
            if not (a_min <= box_w / max(1, box_h) <= a_max):
                continue
            relaxed = box_w < strict_width or box_h < strict_height
            if relaxed and anchor is not None:
                # 名牌锚定窗口：中心 ±150px、y 在 [-170, +240]px。
                # anchor 为 (中心x, 底边y)。下界 240 来自远景层名牌锚定
                # （名牌在精灵上方）；上界放到 -170 是为了兼容「锚点来自
                # 上一个锁定精灵框」的情形——此时新候选与锚点几乎同高。
                if abs(x + box_w / 2 - anchor[0]) > 150 * scale:
                    continue
                if not (-170 * scale <= y - anchor[1] <= 240 * scale):
                    continue
            elif relaxed:
                # 无锚定的小候选一律拒绝：这是 11-28 天光柱误锁的防线。
                continue
            if best is None or area > best[0]:
                best = (area, x, y, box_w, box_h)
        if best is not None:
            _, x, y, box_w, box_h = best
            return Box(x, y, box_w, box_h, name="conductor_sprite")
        if not include_templates:
            return None
        # Colour failed (odd lighting/animation): try every calibrated angle.
        for feature in cfg.get("templates", []) or []:
            try:
                found = self.find_one(feature, threshold=0.7)
            except Exception as exc:
                logger.debug(f"conductor template {feature} failed: {exc}")
                continue
            if found is not None:
                return found
        return None

    def _find_interac_safe(self):
        """Official interact-prompt detector, exception-safe.

        粉爪大劫案 (AutoHeistTask) 全程用 find_interac() 判断「可以按 F」，
        比自算精灵框尺寸可靠：提示出现即代表游戏已认可交互距离。
        """
        try:
            return bool(self.find_interac())
        except Exception as exc:
            logger.debug(f"find_interac failed: {exc}")
            return False

    def _interact_prompt_loop(self, seconds=None):
        """粉爪大劫案 wait_and_interact 的做法：先松开移动键，再连按 F。

        此前只按一次 F 然后 walk_burst 继续走——单次 F 常被动画/朝向吃掉，
        而继续走会从乘务员身边走过（用户看到的「一直按 W 没有对话」）。
        现在改为：松开 WASD → 每 ~1s 按 F → 用对话 OCR 或提示消失确认。
        """
        if seconds is None:
            seconds = float(
                self.profile.get("conductor_detect", {}).get("interact_seconds", 8)
            )
        self._release_movement_keys()
        if self._dry:
            return self._dialog_open()
        deadline = time.time() + seconds
        while time.time() < deadline:
            self._ocr_cache = None
            if self._dialog_open():
                return True
            if self._state() == "route" or self._on_route_page():
                # 车站乘务员按 F 直接打开关卡选择页（不弹对话），
                # 路线图出现即交互成功。
                self._log("乘务员交互已打开路线图")
                return True
            self.send_key("f", after_sleep=1.0)
            self.next_frame()
            self._ocr_cache = None
            if self._dialog_open():
                self._log("乘务员对话已打开")
                return True
            if self._state() == "route" or self._on_route_page():
                self._log("乘务员交互已打开路线图")
                return True
            if not self._find_interac_safe():
                # 提示消失可能意味着对话/路线图已打开（下一帧 OCR 再确认一次），
                # 也可能只是角色被挤开；给 1s 观察窗口。
                self.sleep(1.0)
                self.next_frame()
                self._ocr_cache = None
                if self._dialog_open():
                    return True
                if self._state() == "route" or self._on_route_page():
                    self._log("乘务员交互已打开路线图")
                    return True
                if not self._find_interac_safe():
                    continue
            self.sleep(0.3)
        return self._dialog_open() or self._on_route_page()

    def _minimap_objective(self):
        """异常防护包装：识别代码的任何 bug 都不允许击穿任务。"""
        try:
            return self._minimap_objective_impl()
        except Exception as exc:
            logger.debug(f"minimap objective failed: {exc}")
            return None

    def _minimap_objective_impl(self):
        """小地图目标向量：粉气泡标记（交互目标）相对玩家箭头的夹角。

        小地图元素：黄色三角箭头 = 角色位置与朝向，粉色气泡 = 可交互
        目标（乘务员/刷怪点方向）。两者在世界坐标系里的夹角差与镜头无关，
        是「圆环被挡/乘务员无信标」时的方向兜底（2026-11-14 素材验证：
        走向刷怪点时夹角 -4°，正对乘务员时 +25°）。

        返回 (delta_deg, dist_px) 或 None；delta 为需要转向的角度
        （正值=需顺时针转）。注意小地图底图有金色故障条纹、泳池关有
        黄鸭子，所以箭头必须按「靠近 ROI 中心 + 尺寸/形态」过滤。
        """
        frame = self.frame
        if frame is None:
            return None
        height, width = frame.shape[:2]
        roi = frame[0 : int(height * 0.32), 0 : int(width * 0.26)]
        r_h, r_w = roi.shape[:2]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        yellow = cv2.inRange(hsv, np.array([15, 90, 150]), np.array([40, 255, 255]))
        pink = cv2.inRange(hsv, np.array([135, 100, 140]), np.array([180, 255, 255]))
        center = np.array([r_w / 2, r_h / 2])

        def pick(mask, min_area, max_area):
            cnt, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            best = None
            for c in cnt:
                area = cv2.contourArea(c)
                if not (min_area <= area <= max_area):
                    continue
                x, y, bw, bh = cv2.boundingRect(c)
                if not (0.35 <= bw / max(1, bh) <= 2.6):
                    continue
                pos = np.array([x + bw / 2, y + bh / 2])
                dist = float(np.linalg.norm(pos - center))
                if best is None or dist < best[0]:
                    best = (dist, pos, c)
            return best

        arrow = pick(yellow, 100, 2500)
        marker = pick(pink, 150, 8000)
        if arrow is None or marker is None:
            return None
        a_pos = arrow[1]
        m_pos = marker[1]
        vx, vy = float(m_pos[0] - a_pos[0]), float(m_pos[1] - a_pos[1])
        dist = math.hypot(vx, vy)
        if dist < 15:
            return (0.0, dist)
        marker_angle = math.degrees(math.atan2(-vy, vx))
        # 箭头朝向：凸包顶点中「到其余顶点连线的高」最大者 = 三角尖端
        m = np.zeros_like(yellow)
        cv2.drawContours(m, [arrow[2]], -1, 255, -1)
        pts = np.column_stack(np.nonzero(m))[:, ::-1].astype(np.float32)
        centroid = pts.mean(axis=0)
        hull = cv2.convexHull(pts.astype(np.int32)).reshape(-1, 2).astype(np.float32)
        if len(hull) < 3:
            return None
        tip = None
        best_alt = 0.0
        n = len(hull)
        for i in range(n):
            p1, p2, p3 = hull[i], hull[(i - 1) % n], hull[(i + 1) % n]
            v1, v2 = p2 - p1, p3 - p1
            base = float(np.linalg.norm(v2 - v1))
            cross = abs(float(v1[0] * v2[1] - v1[1] * v2[0]))
            if base > 1 and cross / base > best_alt:
                best_alt = cross / base
                tip = p2 if np.linalg.norm(p2 - centroid) > np.linalg.norm(p1 - centroid) else p1
        if tip is None:
            return None
        facing = math.degrees(math.atan2(-(tip[1] - centroid[1]), tip[0] - centroid[0]))
        delta = marker_angle - facing
        while delta > 180:
            delta -= 360
        while delta < -180:
            delta += 360
        return (delta, dist)

    def _minimap_turn_towards(self, max_seconds=10, align_deg=22.0):
        """异常防护包装：迭代转向的任何 bug 都不允许击穿任务。

        2026-12-11：`conductor_detect.use_minimap=False` 时直接跳过。轨外之境
        通关帧实测 5/5 小地图粉色气泡掩膜为空，全天 0 次成功 / 6 次失败，
        每站还白跑一次标定探针（右键拖动 240px + 0.7s 等待）。这里保留开关
        而非删除代码，其他玩法/后续素材可随时打开。
        """
        if self._dry:
            return False
        cfg = self.profile.get("conductor_detect", {}) or {}
        if cfg.get("use_minimap", True) is False:
            return False
        try:
            return self._minimap_turn_towards_impl(max_seconds, align_deg)
        except Exception as exc:
            logger.debug(f"minimap turn failed: {exc}")
            return False

    def _minimap_gain(self):
        """标定「1 像素右键拖动 ≈ 多少度小地图夹角」，带符号与缓存。

        15:20 实跑的震荡（-50→+114→-159→-28→-103→+147，4 秒翻 4 次）不是
        阈值问题，而是控制方式错了：旧逻辑按「夹角绝对值变大就翻转方向」
        自校正，而一步 700px 的拖动本身就是大过冲，必然越转越大→翻转→
        反向再过大→再翻转，永远收敛不了。
        正确做法是先量出增益，再用比例控制：dx = delta / gain。符号由标定
        决定（拖动方向与夹角变化的正负关系无需先验假设）。
        返回 None 表示标定失败（镜头被锁/小地图不可用），调用方直接降级。
        """
        gain = getattr(self, "_mm_gain", None)
        if gain is not None:
            return gain
        if getattr(self, "_mm_gain_failed", False):
            return None
        # 必须在**静止**状态标定：按住 W 时角色的位移会混进差分，测出来的
        # 增益符号可能正好反了——15:20 实跑「4 秒翻 4 次方向」就是这条。
        try:
            self._release_movement_keys()
        except Exception as exc:
            logger.debug(f"release keys failed: {exc}")
        self.sleep(0.25)
        state = self._minimap_objective()
        if state is None:
            self._mm_gain_failed = True
            # 2026-11-28：旧版静默失败，整轮运行日志里再没出现小地图相关
            # 记录，排查时无法判断兜底是否生效。现在每站重置失败标记并留痕。
            self._log("小地图目标检测失败（箭头/粉气泡未识别），本次寻找改用旋转扫描")
            return None
        before = state[0]
        probe_dx = 240
        self._rotate_camera(probe_dx)
        self.sleep(0.35)
        after_state = self._minimap_objective()
        if after_state is None:
            self._mm_gain_failed = True
            logger.debug("minimap gain: target lost after probe rotation")
            return None
        change = after_state[0] - before
        # 夹角接近 ±180 时绕圈会破坏差分，跳过这次标定
        if abs(before) > 150 or abs(change) < 3.0:
            return None
        # 反向探针：把刚才的拖动反向做一次，夹角必须朝反方向变化。
        # 同向变化说明箭头/气泡被重新拾取、或拖动被吞掉，此时任何按增益
        # 算出的步长都不可信，本轮直接禁用小地图校正（回落到边缘指示器）。
        self._rotate_camera(-probe_dx)
        self.sleep(0.35)
        back_state = self._minimap_objective()
        if back_state is None:
            self._mm_gain_failed = True
            logger.debug("minimap gain: target lost after reverse probe")
            return None
        reverse = back_state[0] - after_state[0]
        if reverse * change > 0 and abs(reverse) > 1.5:
            self._mm_gain_failed = True
            self._log(
                f"小地图增益反向验证失败（{change:+.0f}° 后反向拖动仍 {reverse:+.0f}°），"
                "本次运行改用边缘指示器"
            )
            return None
        gain = change / probe_dx
        self._mm_gain = gain
        self._log(
            f"小地图转向增益标定: {gain:+.4f} 度/像素 "
            f"(dx={probe_dx} → delta {before:+.0f}→{after_state[0]:+.0f})"
        )
        return gain

    def _minimap_turn_towards_impl(self, max_seconds=10, align_deg=22.0):
        """按标定增益做比例控制，把角色朝向转到小地图目标方向。

        与旧实现的区别（2026-11-14 15:20 之后的第三版）：
          * 不再「变大就翻转」，改用标定出的 gain 直接算步长；
          * 步长按剩余夹角线性缩放并夹在 ±420px，避免大过冲；
          * 死区 15°（align_deg 可调）：小地图气泡会被重新拾取、角色朝向
            随 WASD 波动，十几度的抖动是噪声，不值得追。
        """
        if self._dry:
            return False
        gain = self._minimap_gain()
        if gain is None:
            return False
        deadline = time.time() + max_seconds
        while time.time() < deadline:
            state = self._minimap_objective()
            if state is None:
                return False
            delta, _dist = state
            if abs(delta) <= align_deg:
                return True
            dx = max(-420.0, min(420.0, delta / gain))
            if abs(dx) < 20:
                # 需要的最小拖动量太小，机械精度做不到，当作已对准。
                return True
            self._rotate_camera(int(dx))
            self.sleep(0.3)
        state = self._minimap_objective()
        return state is not None and abs(state[0]) <= align_deg

    def _conductor_far_sprite(self):
        """远景乘务员：放宽尺寸的亮青团块，两种模式按可靠性自动选择。

        模式 A（名牌锚定）：OCR 读到名牌时只在名牌正下方 ±150px/240px
        窗口内找小精灵。站台远景名牌常显（2026-11-14 素材 1/2 号图），
        窗口化后列车青色玻璃等杂项全部排除。
        模式 B（全帧唯一）：无名牌时（副本内 01:51 场景）要求全帧唯一
        候选——泳池关素材实测有 7 个水面反光假候选，多候选一律拒绝，
        交给旋转扫描/前进兜底，绝不追着反光跑。
        """
        cfg = self.profile.get("conductor_detect", {}) or {}
        frame = self.frame
        if frame is None:
            return None
        height, width = frame.shape[:2]
        blue, green, red = cv2.split(frame)
        b_min = int(cfg.get("blue_min", 175))
        g_min = int(cfg.get("green_min", 175))
        delta = int(cfg.get("blue_red_delta", 45))
        mask = (
            (blue > b_min)
            & (green > g_min)
            & ((blue.astype(np.int16) - red.astype(np.int16)) > delta)
        ).astype(np.uint8) * 255
        label = self._conductor_label_box()
        anchor = None
        if label is not None:
            anchor = (
                getattr(label, "x", 0) + getattr(label, "width", 0) / 2,
                getattr(label, "y", 0) + getattr(label, "height", 0),
            )
        if anchor is None:
            mask[: int(height * 0.12), :] = 0
            mask[int(height * 0.80):, :] = 0
            mask[:, int(width * 0.80):] = 0
            mask[: int(height * 0.30), : int(width * 0.25)] = 0
        else:
            mask[:, int(width * 0.80):] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates = []
        for contour in contours:
            area = cv2.contourArea(contour)
            x, y, box_w, box_h = cv2.boundingRect(contour)
            if not (80 <= area <= 5000):
                continue
            if not (12 <= box_h <= 130 and 8 <= box_w <= 110):
                continue
            if not (0.2 <= box_w / max(1, box_h) <= 1.4):
                continue
            # 2026-11-28 MCP 实测：本层曾把桥洞水面反光当成信标走了 3 秒
            # （候选 38x73、面积 1200，过了全部几何门槛）。反光是低饱和的
            # 青白色（S≈91），精灵是高饱和青（S≥180）——按候选框内掩码像素的
            # 饱和度中位数过滤。
            local = mask[y : y + box_h, x : x + box_w] > 0
            # 青色像素数：给「走近判据」(_far_layer_accepted) 当尺寸度量。
            # 包围盒面积会被前景遮挡撑大/压小（2026-11-28 第 4 轮实测远处
            # 亮窗 147→483→205），像素数稳得多。
            pixels = int(np.count_nonzero(local))
            sat_min = float(cfg.get("far_sat_min", 150))
            if sat_min > 0:
                if not local.any():
                    continue
                patch_hsv = cv2.cvtColor(frame[y : y + box_h, x : x + box_w], cv2.COLOR_BGR2HSV)
                if float(np.median(patch_hsv[:, :, 1][local])) < sat_min:
                    continue
            if anchor is not None:
                if abs(x + box_w / 2 - anchor[0]) > 150:
                    continue
                if not (-20 <= y - anchor[1] <= 240):
                    continue
                candidates.append((area, x, y, box_w, box_h, pixels))
                break
            candidates.append((area, x, y, box_w, box_h, pixels))
        if not candidates:
            return None
        if anchor is not None or len(candidates) == 1:
            _, x, y, box_w, box_h, pixels = candidates[0]
            self._far_last_pixels = pixels
            return Box(x, y, box_w, box_h, name="conductor_far")
        # 多候选（2026-11-14 13:20 复盘）：无名牌时旧版一律拒绝，但泳池关
        # 反光/草地碎花与远处精灵（~300-800px）同量级以下时，真实的唯一
        # 大目标会被误杀。加主导性规则：最大候选面积 ≥250px 且 ≥3 倍次大
        # 才接受——同量级的一堆反光仍然拒绝，绝不追着杂讯跑。
        candidates.sort(key=lambda item: item[0], reverse=True)
        best, second = candidates[0], candidates[1]
        if best[0] >= 250 and best[0] >= 3 * max(1.0, second[0]):
            _, x, y, box_w, box_h, pixels = best
            self._far_last_pixels = pixels
            return Box(x, y, box_w, box_h, name="conductor_far_dominant")
        return None

    def _far_layer_accepted(self, box):
        """远景层「走近判据」：连续跟了 4 秒还不变大的候选，是远处固定亮物。

        2026-11-28 A1 复测：远景层在全帧唯一模式下会抓到**远处高楼的亮窗**
        （第 4 轮 11.02s 帧，全帧唯一候选；x≈0.354、y≈0.404，角色走 10m 它
        在屏幕上几乎不动）。第 1 轮 76.4s 里信标钉在左缘 x≈0.114 长达 60s，
        特征相同。这类候选跨帧位置稳定，`_far_sprite_confirmed()` 会判它为真；
        0.5s/220px 的跳变拒绝也管不到——两项防误锁对它**结构上无效**。

        真精灵与它的区别只有「走近会不会变大」。实测（第 2 轮，34m 起点走
        向她）青色像素数 289 → 326 → 511 → 722 → 743 → 938 → 1202 → 1349 →
        2079，单调增长，2.6s 涨 3.2 倍；亮窗 177 → 426 → 529 → 244，自身在
        3 倍范围内乱跳、只连续存在 1.1s。所以不能看「短时间涨没涨」，要看
        「**连续跟踪 ≥4s** 之后，最后 1s 的像素数中位数是否达到首 1s 的
        1.5 倍」。达不到就丢弃，并把该屏幕位置拉黑 15s（否则 rotate_and_find
        和扫描阶段会立刻把它再捡回来）。命中非远景层的信标时清空拉黑表——
        那说明已经找到真目标，画面状态变了。

        只对远景层生效：绿色图标是固定尺寸的世界标记，贴近时框几乎不涨
        （第 3/4 轮 24×30 → 24×38），不能套这条。
        """
        cfg = self.profile.get("conductor_detect", {}) or {}
        window = float(cfg.get("far_growth_window", 4.0))
        ratio = float(cfg.get("far_growth_ratio", 1.5))
        ban_seconds = float(cfg.get("far_reject_seconds", 15.0))
        now = time.time()
        frame = self.frame
        scale = frame.shape[1] / 2560.0 if frame is not None else 1.0
        cx = box.x + box.width / 2
        cy = box.y + box.height / 2

        rejects = [item for item in (getattr(self, "_far_rejects", None) or [])
                   if now - item[0] < ban_seconds]
        for _, bx, by in rejects:
            if ((cx - bx) ** 2 + (cy - by) ** 2) ** 0.5 < 150 * scale:
                self._far_rejects = rejects
                return False
        self._far_rejects = rejects

        track = getattr(self, "_far_track", None)
        if track is not None:
            gap = now - track["last_at"]
            moved = ((cx - track["cx"]) ** 2 + (cy - track["cy"]) ** 2) ** 0.5
            if gap > 1.0 or moved > 150 * scale:
                track = None
        if track is None:
            track = {"since": now, "last_at": now, "cx": cx, "cy": cy, "path": 0.0,
                     "samples": []}
            self._far_track = track
            moved = 0.0
        track["last_at"] = now
        track["cx"], track["cy"] = cx, cy
        track["path"] += moved
        track["samples"].append((now, int(getattr(self, "_far_last_pixels", 0) or 0)))

        base = [p for t, p in track["samples"] if t - track["since"] < 1.0]
        if now - track["since"] >= window and len(base) >= 3:
            # 视差豁免：近处目标被侧移时在屏幕上每秒滑动上百像素，几百米外的
            # 亮物每秒只挪十来个像素（第 1 轮假锁定实测约 11px/s）。滑得快的
            # 即使尺寸暂时没涨也不判——那是在横着接近，不是远处亮物。
            slide_rate = track["path"] / max(0.1, now - track["since"])
            recent = [p for t, p in track["samples"] if t >= now - 1.0]
            grew = float(np.median(recent)) / max(1.0, float(np.median(base)))
            if slide_rate < float(cfg.get("far_slide_exempt", 60.0)) * scale and grew < ratio:
                self._log(f"寻乘务员: 远景候选连续 {window:.0f}s 只变大 {grew:.2f} 倍、"
                          f"滑动 {slide_rate / scale:.0f}px/s，判为远处亮物丢弃")
                self._far_rejects = (self._far_rejects or [])[-7:] + [(now, cx, cy)]
                self._far_track = None
                return False
        return True

    def _conductor_far_marker(self):
        """远景乘务员：她头顶的绿色「拱门」交互图标（游戏自带的世界空间标记）。

        2026-11-28 MCP 实测：乘务员在 34m 外只有 12x25px、颜色发暗，近景/
        远景精灵层的亮度门槛（B>175 & G>175）都不认，于是定位阶段盲扫
        67s。但她头顶的绿色图标又亮又稳（18x22px 本体），34m 处清晰可见，
        历史素材（站台/列车房间/近距，共 210 帧）离线验证：真图标 15 处
        全中、零误报。判据 = 图标本色（H 79-87、S>=190、V>=140，实测亮部
        H 82±1）+ 中央白点 + 框内暗色描边占比 >=12%（草叶露珠没有）+
        尺寸/长宽比门槛。近距「F 交互提示条」里也有同一图标但那是固定
        HUD：左侧紧挨白色 F 键帽的排除。多候选时要求明显占优，否则拒绝。
        离线对照实现：probe/far_marker_offline.py（两处需同步修改）。
        """
        cfg = self.profile.get("conductor_detect", {}).get("marker", {}) or {}
        frame = self.frame
        if frame is None:
            return None
        height, width = frame.shape[:2]
        scale = width / 2560.0
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        low = cfg.get("hsv_low", [79, 190, 140])
        high = cfg.get("hsv_high", [87, 255, 255])
        mask = cv2.inRange(hsv, np.array(low, dtype=np.uint8), np.array(high, dtype=np.uint8))
        mask[: int(height * 0.12), :] = 0
        mask[int(height * 0.80):, :] = 0
        mask[:, int(width * 0.80):] = 0
        mask[: int(height * 0.30), : int(width * 0.25)] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        white = ((hsv[:, :, 2] >= 200) & (hsv[:, :, 1] <= 80)).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        area_min = float(cfg.get("area_min", 120)) * scale * scale
        area_max = float(cfg.get("area_max", 6000)) * scale * scale
        dark_min = float(cfg.get("dark_min", 0.12))
        candidates = []
        for contour in contours:
            area = cv2.contourArea(contour)
            x, y, box_w, box_h = cv2.boundingRect(contour)
            if not (area_min <= area <= area_max):
                continue
            if not (14 * scale <= box_h <= 70 * scale and 10 * scale <= box_w <= 60 * scale):
                continue
            if not (0.45 <= box_w / max(1, box_h) <= 1.3):
                continue
            core = white[
                y + int(box_h * 0.25) : y + int(box_h * 0.75),
                x + int(box_w * 0.2) : x + int(box_w * 0.8),
            ]
            if cv2.countNonZero(core) < max(2, int(6 * scale * scale)):
                continue
            if float((hsv[y : y + box_h, x : x + box_w, 2] < 70).mean()) < dark_min:
                continue
            keycap = white[max(0, y - 8) : y + box_h + 8, max(0, x - int(95 * scale)) : max(0, x - int(8 * scale))]
            if keycap.size and cv2.countNonZero(keycap) >= int(30 * scale * scale):
                continue  # 「F 提示条」里的同一个图标：固定 HUD，不能当行走目标
            candidates.append((area, x, y, box_w, box_h))
        candidates.sort(reverse=True)
        if not candidates:
            return None
        if len(candidates) > 1 and candidates[0][0] < float(cfg.get("dominance", 1.5)) * max(
            1.0, candidates[1][0]
        ):
            return None
        _, x, y, box_w, box_h = candidates[0]
        return Box(x, y, box_w, box_h, name="conductor_marker")

    def _far_sprite_confirmed(self, box):
        """远景精灵候选的下一帧复核：真实精灵在相邻两帧位置稳定，偶发误报不稳。

        2026-11-28 MCP 实测：远景层一个 15 帧只出现 2 次的假候选（起步帧
        基线），让定位阶段锁上去走 3 秒就丢，前后两轮白费 11 秒。只在
        扫描阶段的全量检测里做，walk_to_box 逐帧回调不走这里。
        """
        frame = self.frame
        if frame is None:
            return False
        scale = frame.shape[1] / 2560.0
        self.next_frame()
        again = self._conductor_far_sprite()
        if again is None:
            return False
        dx = (again.x + again.width / 2) - (box.x + box.width / 2)
        dy = (again.y + again.height / 2) - (box.y + box.height / 2)
        return abs(dx) <= 60 * scale and abs(dy) <= 60 * scale

    def _conductor_beacon(self, allow_label=True, allow_tiled=True, confirm_far=False,
                          anchor_override=None):
        """乘务员信标：OCR 名牌 > 近景精灵 > 绿色图标 > 远景小精灵 > 瓦片 OCR 名牌。

        allow_label / allow_tiled 控制两档 OCR：walk_to_box 每帧回调时都关掉
        （全帧 OCR ≈0.5s、瓦片 OCR ≈1s，逐帧跑会把闭环拖到 1 帧/秒），只用
        三档颜色层（各 ≈0.05s）；扫描阶段（低频）再放开。confirm_far=True 时
        远景精灵候选要过下一帧复核（见 _far_sprite_confirmed）。

        2026-12-11 追加 anchor_override：缓存层周期性拿到名牌后，把名牌中心
        作为位置先验传进来，让近景层宽松档（70x85）在走路阶段也能命中。
        """
        label = None
        if allow_label:
            label = self._conductor_label_box()
            if label is not None:
                return label
        # 名牌锚定：扫描阶段 OCR 可能漏掉小名牌，但上次锁定点（1s 粘性缓存）
        # 仍是可靠的位置先验。传给近景层让 70x85 宽松档生效（12-11 站 11
        # 真 sprite 82x99，严格档 95x120 会漏检）。远景层自带名牌锚定。
        anchor = anchor_override
        if anchor is None and label is not None:
            anchor = (
                label.x + label.width / 2,
                label.y + label.height,
            )
        if anchor is None:
            last = getattr(self, "_conductor_last_beacon", None)
            at = getattr(self, "_conductor_beacon_at", 0.0)
            if last is not None and time.time() - at < 1.0:
                anchor = (last.x + last.width / 2, last.y + last.height)
        near = self._conductor_sprite_box(include_templates=False, anchor=anchor)
        if near is not None:
            return near
        marker = self._conductor_far_marker()
        if marker is not None:
            return marker
        far = self._conductor_far_sprite()
        if far is not None and self._far_layer_accepted(far) and (
            not confirm_far or self._far_sprite_confirmed(far)
        ):
            return far
        # 全帧 det 偶发漏检小名牌（11:47 站点列表同款问题；13:20 实跑
        # 复盘离线同帧全帧 det 反而能读出，但运行时引擎配置/时序不同，
        # 不可依赖）。瓦片 OCR 只在其余层全失败时调用，且仅扫描阶段使用。
        if allow_tiled:
            label = self._conductor_label_tiled()
            if label is not None:
                return label
        return None

    def _conductor_beacon_cached(self):
        """带粘性缓存的信标：专供 walk_to_box 每帧回调。

        裸 _conductor_beacon() 每帧全量重跑 OCR + 颜色检测，OCR 抖动一帧
        就返回 None，walk_to_box 的 1s 目标丢失容忍内会触发
        rotate_and_find（中键 + a 横移），与外层右键旋转互相抵消——
        「角色没有正对着列车员走」的直接来源之一。
        照搬 _spawn_target 的 _spawn_last_target 模式：命中时缓存
        box + 时间戳，1s 内检测失败复用旧 box，闭环不断裂。

        2026-11-28 追加：每帧只跑颜色层。旧实现在 walk_to_box 逐帧回调里
        仍会读 OCR 名牌，而那条路径上没人清 `_ocr_cache`——名牌框一旦
        命中，之后每帧返回的都是过期坐标（实测同一坐标连续 2.4s 不变）。
        轻量层连续半秒没命中时，补一次全帧 OCR 重试名牌层。
        """
        now = time.time()
        last = getattr(self, "_conductor_last_beacon", None)
        at = getattr(self, "_conductor_beacon_at", 0.0)
        # 2026-12-11：名牌 OCR 改为独立周期轮询（每 0.35s），不再依赖 stalled。
        # 旧逻辑只要颜色层偶有命中（哪怕是 23x37 的绿色小图标），名牌就永远
        # 不会被补检——12-11 站 11 连丢两次 Target lost 就是这么来的。
        anchor = None
        if now - getattr(self, "_beacon_label_poll_at", 0.0) >= 0.35:
            self._beacon_label_poll_at = now
            self._ocr_cache = None
            label = self._conductor_label_box()
            if label is not None:
                anchor = (label.x + label.width / 2, label.y + label.height)
                self._beacon_label_retry_at = now
        beacon = self._conductor_beacon(
            allow_label=False, allow_tiled=False, anchor_override=anchor
        )
        if beacon is not None and last is not None and now - at < 0.5:
            # 跳变拒绝只约束「颜色层 ↔ 颜色层」。名牌框与绿色图标框的中心
            # 本来就可能相差 >220px（名牌在头顶、图标在其上方），跨层比较
            # 会把真目标的层切换误判成假候选（12-11 站 11  symptom）。
            same_color_layer = (
                str(getattr(beacon, "name", "")).startswith("conductor_")
                and str(getattr(last, "name", "")).startswith("conductor_")
            )
            if same_color_layer:
                frame = self.frame
                scale = frame.shape[1] / 2560.0 if frame is not None else 1.0
                dx = (beacon.x + beacon.width / 2) - (last.x + last.width / 2)
                dy = (beacon.y + beacon.height / 2) - (last.y + last.height / 2)
                if (dx * dx + dy * dy) ** 0.5 > 220 * scale:
                    return last
        if beacon is None:
            stalled = last is None or now - at >= 0.5
            if stalled and now - getattr(self, "_beacon_label_retry_at", 0.0) >= 0.6:
                self._beacon_label_retry_at = now
                self._ocr_cache = None
                beacon = self._conductor_beacon(allow_label=True, allow_tiled=False)
        if beacon is not None:
            self._conductor_last_beacon = beacon
            self._conductor_beacon_at = now
            if not str(getattr(beacon, "name", "")).startswith("conductor_far"):
                # 已经锁到真目标（名牌/精灵/图标）：远景层的拉黑表与跟踪计作废。
                self._far_rejects = []
                self._far_track = None
            return beacon
        if last is not None and now - at < 1.0:
            return last
        return None

    def _reset_conductor_beacon_cache(self):
        self._conductor_last_beacon = None
        self._conductor_beacon_at = 0.0
        self._beacon_label_retry_at = 0.0
        self._beacon_label_poll_at = 0.0

    def _conductor_label_tiled(self):
        """Tiled zone-OCR fallback for the tiny name label.

        2560x1440 全帧 det 输入缩到限制边长后名牌仅 ~12px 高，会偶发
        检不出；裁成 <=850px 宽的瓦片后 det 以原生分辨率运行，可稳定
        读出（离线验证「浮游小姐2001号」conf=1.0）。框架 zone ocr 返回
        的框已加回裁剪偏移（全帧坐标），可直接当信标用。
        """
        if self._dry:
            return None
        cfg = self.profile.get("conductor_detect", {}) or {}
        words = ("浮游小姐", "乘务员", "列车长", "幽灵号", "10320")
        cols = int(cfg.get("label_tile_cols", 3))
        rows = int(cfg.get("label_tile_rows", 2))
        frame = self.frame
        if frame is None or cols < 1 or rows < 1:
            return None
        height, width = frame.shape[:2]
        # 右侧 8% 是技能 HUD，上下边缘按 far 层同款裁剪。
        span_x0, span_x1 = 0.0, 0.92
        span_y0, span_y1 = 0.08, 0.90
        cw = (span_x1 - span_x0) / cols
        ch = (span_y1 - span_y0) / rows
        for row in range(rows):
            for col in range(cols):
                tx0 = span_x0 + col * cw
                ty0 = span_y0 + row * ch
                # 相邻瓦片重叠 1%，防止名牌文字正好跨在切缝上被切断。
                tx1 = min(span_x1, tx0 + cw + (0.01 if col < cols - 1 else 0.0))
                ty1 = min(span_y1, ty0 + ch + (0.01 if row < rows - 1 else 0.0))
                try:
                    boxes = self.ocr(
                        x=tx0, y=ty0, to_x=tx1, to_y=ty1, log=False
                    )
                except Exception as exc:
                    logger.debug(f"label tile ocr failed: {exc}")
                    continue
                for box in boxes or []:
                    text = str(getattr(box, "name", ""))
                    if any(word in text for word in words):
                        return box
        return None

    def _station_door_detail_templates(self, height):
        """青色拱门紧裁片的 0.85/0.92/1.0 三档缩放缓存（官方同款）。"""
        cache = getattr(self, "_station_door_tpl_cache", None)
        if cache is None:
            cache = {}
            self._station_door_tpl_cache = cache
        key = int(height)
        if key in cache:
            return cache[key]
        templates = ()
        try:
            from ok import get_path_relative_to_exe
            from src.Labels import Labels

            path = get_path_relative_to_exe(
                "assets",
                "templates",
                f"{Labels.trackless_station_door_left.value}_1920x1080_206_499.png",
            )
            image = cv2.imread(path)
            if image is not None:
                h, w = image.shape[:2]
                templates = tuple(
                    cv2.resize(
                        image,
                        (
                            max(1, round(w * scale * height / 1080)),
                            max(1, round(h * scale * height / 1080)),
                        ),
                        interpolation=cv2.INTER_AREA,
                    )
                    for scale in (0.85, 0.92, 1.0)
                )
        except Exception as exc:
            logger.debug(f"station door templates unavailable: {exc}")
            templates = ()
        cache[key] = templates
        return templates

    def _find_station_door(self):
        """识别下一站青色拱门门标；名字牌看不清时也能导航到乘务员附近。

        复用官方 TracklessRealmTask.find_station_door：先找青色门标模板
        （排除 F 交互提示图标重叠处），再找左侧紧裁片与多尺寸细节模板。
        """
        try:
            from src.Labels import Labels
        except Exception as exc:
            logger.debug(f"station door labels unavailable: {exc}")
            return None
        prompts = None

        def is_world_door(candidate):
            nonlocal prompts
            if candidate is None:
                return False
            if prompts is None:
                prompts = self._interact_prompt_boxes()
            try:
                return not any(
                    candidate.x < icon.x + icon.width
                    and icon.x < candidate.x + candidate.width
                    and candidate.y < icon.y + icon.height
                    and icon.y < candidate.y + candidate.height
                    for icon in prompts
                )
            except Exception:
                return True

        try:
            door_box = self.box_of_screen(*DOOR_SCAN_BOX, name="station_door")
            door = self.find_one(
                Labels.trackless_station_door, box=door_box, threshold=0.72
            )
            if is_world_door(door):
                return door
            door = self.find_one(
                Labels.trackless_station_door_left,
                box=self.box_of_screen(*LEFT_DOOR_SCAN_BOX, name="station_door_left"),
                threshold=0.78,
            )
            if is_world_door(door):
                return door
            frame = self.frame
            height = frame.shape[0] if frame is not None else int(getattr(self, "height", 1080))
            for template in self._station_door_detail_templates(height):
                door = self.find_one(
                    Labels.trackless_station_door_left,
                    box=door_box,
                    template=template,
                    threshold=0.76,
                )
                if is_world_door(door):
                    return door
        except Exception as exc:
            logger.debug(f"find station door failed: {exc}")
        return None

    def _walk_to_conductor(self, max_seconds=20):
        """三阶段：定位（纯扫描）→ 接近（walk_to_box + 粘性缓存）→ 交互（按 F）。

        2026-11-28 结构复盘：旧实现把「外层右键拖动旋转」与 walk_to_box
        内部的 rotate_and_find（中键复位 + a 横移）混在同一个循环里，
        两套转向互相抵消——右键转的是镜头，中键 + a 动的是角色，后一次
        操作抵消前一次的对准（README 5.5 已记录过 delta -67→-179 的干扰）。
        官方 AnomalyHunter.walk_to_boss_treasure 是严格两段式：先
        rotate_and_find 把目标扫进屏幕，再 walk_to_box 走近，绝不并行。
        本函数照此重构：
          阶段 1 定位：只做「旋转 + 检测」，命中前不调用 walk_to_box；
          阶段 2 接近：walk_to_box 传带粘性缓存的信标，闭环期间外层
                      不再旋转；缓存让目标不丢，不触发内部 rotate_and_find；
          阶段 3 交互：find_interac 出现即停走连按 F。
        """
        started = time.time()
        cfg = self.profile.get("conductor_detect", {}) or {}
        sweep_dx = int(cfg.get("sweep_dx", 480))
        # 同向逐步旋转的步数上限。实测 480px ≈ 32-37°，16 步 ≥ 500°，必过整圈。
        # 2026-12-11：旧版单步 1.8-3.2s × 16 步 ≈ 32s 超过外层 max_seconds=30，
        # 「整圈扫描仍无信标」分支从未触发。现在单步降到 ~1s（见下方 OCR 节流），
        # 步数仍保持 16 以覆盖整圈。
        sweep_steps = int(cfg.get("sweep_steps", 16))
        scan_ocr_period = float(cfg.get("scan_ocr_period", 0.8))
        self._reset_conductor_beacon_cache()
        # 小地图增益失败标记每站重置：站台/副本的小地图表现不同，上一站
        # 的失败不该禁用本站的兜底（旧版一轮运行永久禁用，日志里再没出现
        # 「小地图对准乘务员方向」就是这个原因）。
        self._mm_gain_failed = False
        scans = 0
        f_spams = 0
        state_checked_at = 0.0
        ocr_checked_at = 0.0
        while time.time() - started < max_seconds:
            self.next_frame()
            # 2026-12-11：扫描阶段全帧 OCR 按时间节流（默认 0.8s），不再
            # 每步强制重跑。名牌层自带缓存，同一步内 `_dialog_open()` 与
            # `_conductor_beacon(allow_label=True)` 共用同一份 OCR 结果。
            # 这样单步从 1.8-3.2s 降到约 0.4-0.8s，16 步整圈可在 10s 内完成。
            now = time.time()
            if now - ocr_checked_at >= scan_ocr_period:
                ocr_checked_at = now
                self._ocr_cache = None
                if self._dialog_open():
                    return True
            # 副本 ESC 菜单 / 退出确认弹窗盖在画面上时，名牌/精灵/交互提示
            # 全都读不到，继续扫只是在遮罩上空转（2027-01-01 第 12 站实跑白等
            # 90s 的现场）。立即交回退出副本流程。
            if self._has("instance_menu") or self._has("exit_confirm"):
                self._log("寻乘务员: 检测到副本菜单/退出确认弹窗，停止搜索交由退出流程")
                return False
            if now - state_checked_at >= 2.0:
                state_checked_at = now
                if self._state() == "route" or self._on_route_page():
                    # 车站乘务员按 F 直接打开关卡选择页：到达即成功。
                    self._log("寻乘务员: 路线图已打开")
                    return True
            if self._on_route_page():
                self._log("寻乘务员: 路线图已打开")
                return True
            if self._find_interac_safe():
                self._log("寻乘务员: 交互提示已出现，停止移动连按 F")
                if self._interact_prompt_loop():
                    return True
                f_spams += 1
                if f_spams >= 3:
                    self._log("连按 F 三轮仍未进对话，交回外层处理")
                    return False
                continue
            # 阶段 1：纯扫描（低频全量检测）。不再调用 walk_to_box，避免
            # 内层 rotate_and_find 与外层旋转互相抵消。
            beacon = self._conductor_beacon(
                allow_label=True, allow_tiled=(scans % 3 == 0), confirm_far=True
            )
            if beacon is None:
                scans += 1
                if scans == 1:
                    self._log("寻乘务员: 无信标，旋转镜头扫描")
                # 官方 find_station_door 兜底：名字牌/精灵都看不到时，尝试
                # 识别下一站青色拱门门标，走过去通常就能看到 F 交互提示。
                if not self._dry and now - getattr(self, "_door_probe_at", 0.0) >= 1.0:
                    self._door_probe_at = now
                    if self._find_station_door() is not None:
                        self._log("寻乘务员: 无名字/精灵信标，但发现青色门标，作为导航点靠近")
                        remaining = max(1.0, min(6.0, max_seconds - (time.time() - started)))
                        try:
                            self.walk_to_box(
                                self._find_station_door,
                                time_out=remaining,
                                end_condition=self._find_interac_safe,
                                y_offset=0.1,
                                x_threshold=0.15,
                            )
                        except Exception as exc:
                            logger.debug(f"walk_to_box (door) failed: {exc}")
                        self._release_movement_keys()
                        self.next_frame()
                        self._ocr_cache = None
                        if self._dialog_open():
                            return True
                        if self._state() == "route" or self._on_route_page():
                            self._log("寻乘务员: 路线图已打开")
                            return True
                        continue
                # 小地图世界方向优先于盲转：对准后直接前进。
                if not self._dry and self._minimap_turn_towards(6):
                    self._log("寻乘务员: 小地图对准乘务员方向，前进")
                    self._walk_burst()
                    self._walk_burst()
                    self.next_frame()
                    self._ocr_cache = None
                    continue
                if scans > sweep_steps:
                    # 整圈都没有：她可能被列车挡住或在标记显示距离外，
                    # 前进一段改变视角再扫。旧实现在 +dx/-dx 之间来回摆，
                    # 实际只在两个朝向之间切换，从没扫过整圈。
                    self._log("寻乘务员: 整圈扫描仍无信标，前进一段再扫")
                    self._walk_burst()
                    scans = 0
                    continue
                self._rotate_camera(sweep_dx)  # 同向逐步转，覆盖整圈
                self.sleep(0.25)
                continue
            self._conductor_last_beacon = beacon
            self._conductor_beacon_at = now
            # 阶段 2：目标已锁定，闭环接近。外层不再旋转。
            scans = 0
            remaining = max(2.0, max_seconds - (time.time() - started))
            try:
                reached = self.walk_to_box(
                    self._conductor_beacon_cached,
                    time_out=remaining,
                    end_condition=self._find_interac_safe,
                    y_offset=0.1,
                    x_threshold=0.15,
                )
            except Exception as exc:
                logger.debug(f"walk_to_box (conductor) failed: {exc}")
                reached = False
            self._release_movement_keys()
            self.next_frame()
            self._ocr_cache = None
            if self._dialog_open():
                return True
            if self._state() == "route" or self._on_route_page():
                self._log("寻乘务员: 路线图已打开")
                return True
            if reached:
                # end_condition（官方 F 提示）已经判定到点。2026-11-28 MCP 实测
                # （run 1421184a，24m 正前方起点）：闭环 6.7s 就打出
                # `_walk_to_box_loop ended True`，但这里随后的单帧复检恰好漏检，
                # 于是按「未到点」继续走——角色从她身边走过，接着被远景层的
                # 远处青色物体拽到左缘，前后 5 次 Target lost，总耗时 76.4s
                # （通过标准 ≤15s）。到点结论不能再让单帧复检否决：直接松开
                # 移动键连按 F。提示若是误报，连按循环最多空转
                # interact_seconds 后自行超时，回到下方重新扫描。
                self._log("寻乘务员: 闭环到点，停止移动连按 F")
                if self._interact_prompt_loop():
                    return True
                f_spams += 1
                if f_spams >= 3:
                    self._log("到点后连按 F 三轮仍未进对话，交回外层处理")
                    return False
                # 提示已不在：清掉旧锁定点再扫描，别对着刚才那个框继续走。
                self._reset_conductor_beacon_cache()
                continue
            if self._find_interac_safe():
                continue
            # 跟丢：清缓存回阶段 1 重新扫描，不在此处追加旋转。
            self._reset_conductor_beacon_cache()
        return self._dialog_open() or self._on_route_page()

    def _interact_conductor(self, max_seconds=90):
        """Locate and talk to the conductor using label + sprite as beacons.

        2026-11-14 13:20 实跑复盘：打完两场后游戏镜头有归位过渡，乘务员
        可能转到视野外或远在 30m 外。旧版内层 20s + 外层固定 6 次旋转
        全是原地扫描，小地图明明一直指着她的方向却走不到交互距离，2 分钟
        后放弃。现在外层每轮：小地图方向前进优先（走过去才可能进距离），
        无气泡才旋转扫描；总预算 90s，超时交 _finish_room 退副本兜底。
        """
        started = time.time()
        dx = int(self._input("camera_step_dx", 420))
        while time.time() - started < max_seconds:
            if self._has("instance_menu") or self._has("exit_confirm"):
                self._log("寻乘务员: 检测到副本菜单/退出确认弹窗，停止搜索交由退出流程")
                return False
            try:
                if self._walk_to_conductor(30):
                    return True
            except Exception as exc:
                logger.debug(f"conductor interaction failed: {exc}")
            remaining = max_seconds - (time.time() - started)
            if self._dry or remaining <= 5:
                break
            # 走/转之前再确认一次，避免精灵刚好出现却被内层超时错过。
            self.next_frame()
            self._ocr_cache = None
            if self._conductor_beacon() is not None:
                self._log("外层重新检测到乘务员，继续走近")
                continue
            # 小地图方向优先于旋转：原地转 6 圈不如沿气泡走近（13:20 教训）
            if self._minimap_turn_towards(6):
                self._log("外层: 按小地图方向前进一段再找乘务员")
                self._walk_burst()
                self._walk_burst()
                continue
            self._log(f"未检测到乘务员，旋转镜头（剩余 {remaining:.0f}s）")
            self._rotate_camera(dx)
            self.sleep(0.5)
        return False

    def _talk_conductor(self, number):
        groups = self.profile.get("keywords", {})
        next_words = list(groups.get("dialog_next", []))
        exit_words = list(groups.get("dialog_exit", []))
        choice = str(self._conf(self.CONF_DIALOG_CHOICE, DIALOG_RETURN) or DIALOG_RETURN)
        if choice == DIALOG_NEXT and number < self._max_station():
            words = next_words + exit_words
        else:
            words = exit_words + next_words
        deadline = time.time() + 20
        while time.time() < deadline:
            self._ocr_cache = None
            texts = list(self._texts("full"))
            # **两遍扫描**：先拿优先级最高的词全帧扫一遍，扫不到再退次选。
            # 旧写法是「遍历文本 → 遍历词」，优先级只在单条文本内部生效，
            # 于是「去下一站」只要在 OCR 结果里排得更靠前就先被点中——
            # 16:45 实跑配置明明是「退出到路线图」，却点了「去下一站」。
            for word in words:
                if not word:
                    continue
                for text, box in texts:
                    if word in text:
                        self._log(f"对话选项命中「{word}」: {text}")
                        if not self._dry:
                            self.click_box(box, after_sleep=1.5)
                        self._evidence(f"conductor_dialog_{word}")
                        return True
            self.sleep(0.6)
        self._log("乘务员对话里没有找到可用的选项")
        return False

    def _reenter_route(self):
        """从站台回到路线图：先耐心等过场对话，再仅按官方提示交互，最后方案 A 兜底。

        「去下一站」则不回路线图：它直接打开下一站的编队页（state=team），
        此时返回 True 交给 `_do_run` 沿用已打开的页面继续。

        2026-11-28 实跑复盘：点完「结束行程」后游戏播一段过场对话
        （浮游小姐说话，画面上没有「去下一站/结束行程」选项）。旧实现
        的 `_dialog_open()` 只认选项词，把它判成「无对话」；15s 等待不够
        覆盖过场动画，随后 fallback 的 `walk_until_interac("w", 8)` 连续
        按 W 把角色带离列车员，`find_interac` 三次 8s 超时（14:01:10/19/29），
        第 10 站因此卡死。新策略：原地等待 + 定期轻按 F 推进对话，全程
        不移动；仍失败则走方案 A——通关已记录，直接退副本回路线图。
        """
        state = self._state()
        if state == "route":
            return True
        if state == "team":
            self._log("去下一站已直接打开编队页，无需回路线图")
            return True
        if state in ("instance_menu", "exit_confirm"):
            self._log(f"当前界面 {state}，直接走退出副本流程回路线图")
            return self._exit_instance()
        if self._dialog_open():
            # 上次交互留下的选项对话（车站乘务员需在对话里确认后才开路线图）。
            if self._open_route_via_conductor_dialog():
                return True
            self._click_text("结束行程")
            self.sleep(2.0)
            self._ocr_cache = None

        # 过场对话约 20s：耐心等 40s，期间原地轻按 F 推进，绝不按 W 走开。
        deadline = time.time() + 40
        next_f = time.time() + 5
        while time.time() < deadline:
            state = self._state()
            if state == "route":
                self._log("已从站台重新进入路线图")
                return True
            if state == "team":
                self._log("去下一站已直接打开编队页，无需回路线图")
                return True
            if state in ("instance_menu", "exit_confirm"):
                self._log(f"站台等待中检测到 {state}，改走退出副本流程")
                if self._exit_instance():
                    return True
                break
            if not self._dry and state in ("unknown", "settlement") and time.time() >= next_f:
                self.send_key("f")
                next_f = time.time() + 5
            self.sleep(1.0)
            self.next_frame()
            self._ocr_cache = None

        # 等待后仍不在路线图：只在官方交互提示出现时按 F（不盲走、不转镜头）。
        try:
            for _ in range(2):
                if self.send_interac():
                    self.sleep(2.0)
                    self._ocr_cache = None
                    if self._state() == "route":
                        self._log("已从站台重新进入路线图")
                        return True
                    if self._dialog_open() and self._open_route_via_conductor_dialog():
                        return True
                self.sleep(1.0)
        except Exception as exc:
            logger.debug(f"route re-entry failed: {exc}")

        # 方案 A 兜底：找列车员/过场对话都失败，通关已记录，直接退副本。
        self._log("站台等待路线图超时，按方案 A 直接退副本回路线图")
        if not self._dry and self._exit_instance():
            self._log("已通过退出副本回到路线图（方案 A 兜底）")
            return True
        return self._state() == "route"

    def _handle_defeat(self):
        """Leave (or restart) the instance after 「挑战失败」."""
        if not self._has("defeat"):
            return False
        self._log("检测到「挑战失败」，按配置退出本局")
        self._evidence("defeat")
        anchor = self.profile.get("clicks", {}).get("defeat_exit", [0.318, 0.742])
        self._click_xy(anchor, "defeat_exit")
        self.sleep(2.0)
        self._ocr_cache = None
        return True

    def _leave_after_clear(self, number=None):
        """通关结算后的退出路径：ESC 菜单「退出→确认」→ 失败走通用恢复。

        2027-01-01 16:42 第 12 站（r-20270101-162652-40f3）：确认记录后
        `_exit_instance` 因「退出」坐标点在按钮外连败三次，随后找乘务员
        90s 无果、状态 unknown，整轮判 failed。结算界面（「挑战成功」横幅
        淡出后只剩竞技场 HUD=instance）唯一稳定出口就是 ESC 菜单
        「退出 → 确认」；这里固化成独立路径，退出失败时走
        `_ensure_rail_location` 的 ESC/探索指南兜底，而不是再去空找乘务员。
        """
        if self._dry:
            return False
        if self._exit_instance():
            return True
        self._log("退出副本未成功，走恢复流程回到路线图")
        try:
            if self._ensure_rail_location():
                return True
        except Exception as exc:
            logger.debug(f"leave after clear recovery failed: {exc}")
        return self._state() == "route" or self._on_route_page()

    def _finish_room(self, number):
        """Both halves cleared: confirm the record, then talk to the conductor."""
        # 2026-12-11：旧版这里无条件等 15s，等的是单张模板 `rb_conductor`。
        # 乘务员不在视野内时三个条件全不成立，纯浪费 15s（12-11 第 12 站
        # 实测 wait_until timeout 15 seconds）。改成 3s 上限，并先做一次
        # 全量检测判定乘务员是否在视野内，供日志与分流参考。
        self._ocr_cache = None
        in_view = self._conductor_beacon(
            allow_label=True, allow_tiled=False, confirm_far=False
        )
        self._log(
            "通关后乘务员视野内检测: %s" % (
                getattr(in_view, "name", None) or "无"
            )
        )
        self.wait_until(
            lambda: self._has("overwrite_dialog") or self._has("conductor")
            or self._state() in ("route", "settlement", "defeat"),
            time_out=float(
                (self.profile.get("conductor_detect", {}) or {}).get(
                    "finish_wait_seconds", 3
                )
            ),
            raise_if_not_found=False,
        )
        recorded = self._handle_overwrite_dialog()
        self._evidence(f"station_{number}_cleared")
        if recorded:
            # 「确认记录 / 是否覆盖挑战成绩」= 站末成绩已经落库，此时乘务员
            # 只剩「去下一站」这一个作用；而本任务的主流程本来就按路线图
            # 选下一站，直接退副本更快也更稳。
            # 2026-11-14 22:25 实跑：记录弹窗处理完再找乘务员，85 秒没找到
            # （人在下行线跑、镜头里没有她的信标），最后还是要退副本。
            self._log("成绩记录已确认，跳过乘务员直接退副本回路线图")
            if not self._dry and self._leave_after_clear(number):
                self._station_log.append({"station": number, "result": "done"})
                return True
        if self._interact_conductor():
            self._ocr_cache = None
            if self._talk_conductor(number):
                self._station_log.append({"station": number, "result": "done"})
                return True
        state = self._state()
        if state == "settlement":
            anchor = self.profile.get("clicks", {}).get("close_dialog")
            self._click_feature("close_button", anchor, "close_settlement")
            self.sleep(float(self.profile["timings"].get("screen_transition", 1.2)))
            self._station_log.append({"station": number, "result": "done"})
            return True
        if state == "route":
            self._station_log.append({"station": number, "result": "done"})
            return True
        self._log(f"未找到乘务员精灵，当前界面 {state}")
        # 2026-11-14 13:20 实跑：乘务员远/不在视野时找 2 分钟也找不到，
        # 返回 False 会让上层重试整站（浪费 10+ 分钟且重选站有风险）。
        # 此时覆盖弹窗已处理、通关已记录，直接退副本回路线图最安全。
        if not self._dry and state not in ("route", "settlement", "team"):
            self._log("乘务员搜索超时，退副本回路线图继续（通关已记录）")
            if self._leave_after_clear(number):
                self._station_log.append({"station": number, "result": "done"})
                return True
        return False

    def _run_station(self, number, team_open=False):
        self._log(f"==== 第 {number} 站 ====")
        try:
            self.info["当前站"] = number
        except Exception:
            pass
        if team_open and self._state() == "team":
            self._log(f"第 {number} 站编队页已打开（来自「去下一站」）")
        else:
            self._ensure_route_screen()
            if self._state() != "route":
                raise RuntimeError("无法回到路线图界面，已放弃本站以避免误点")
            self._select_station(number)
        self._handle_overwrite_dialog()
        if self._state() == "team":
            self._setup_teams(number)
        self._buy_buffs(number)
        self._start_challenge()

        status = self._fight_station(number)
        if status == TeamSurvivalStatus.WIPED:
            if self._has("defeat"):
                self._handle_defeat()
            elif self._state() == "route":
                self._log("战斗中止时已在路线图，无需退出副本")
            else:
                # 超时/找不到敌人时人还在副本里：主动退出，避免下一循环在
                # 错误界面里点击或对着乘务员空走。
                state = self._state()
                if state != "route":
                    self._log(f"本场未通关（界面 {state}），尝试退出副本回路线图")
                    if not self._exit_instance():
                        self._ensure_route_screen()
            return False
        return self._finish_room(number)

    def _find_text(self, word, max_x=None):
        """Return the OCR box of a text fragment, optionally limited to a region."""
        limit = None
        frame = self.frame
        if max_x is not None and frame is not None:
            limit = frame.shape[1] * max_x
        for text, box in self._texts("full"):
            if word in text:
                if limit is not None and (getattr(box, "x", 0) + getattr(box, "width", 0)) > limit:
                    continue
                return box
        return None

    def _click_text(self, word, max_x=None, label=None):
        box = self._find_text(word, max_x)
        if box is None:
            return False
        self._log(f"点击「{word}」")
        if not self._dry:
            self.click_box(box, after_sleep=1.2)
        self._ocr_cache = None
        return True

    GUIDE_HUD_REGION = (1740, 16, 1860, 136)  # x0,y0,x1,y1 @2560x1440

    def _load_guide_hud_template(self):
        """加载 HUD 探索指南模板 + 白色线条掩码（掩码 SQDIFF 用）。

        模板裁自原生 2560x1440 捕获帧（observations/material/，
        tools/make_guide_templates.py 可再生）。HUD 是透明叠加层，
        图标下面的游戏画面随场景变化，普通 CCOEFF 跨帧只有 0.695；
        只比对白色罗盘线条（掩码内，灰度≥200）后：HUD 帧 0.977-1.0、
        手机页（无图标）最高 0.861，阈值 0.92 两侧余量充足。
        """
        pack = getattr(self, "_guide_hud_tpl", None)
        if pack is not None:
            return pack
        base = Path(__file__).resolve().parent
        for d in (base / "assets" / "templates", base / "export" / "ok_tasks" / "assets" / "templates"):
            f = d / "rb_guide_hud_2560x1440_1800_76.png"
            if not f.is_file():
                continue
            tpl = cv2.imdecode(np.fromfile(str(f), dtype=np.uint8), cv2.IMREAD_COLOR)
            if tpl is None:
                break
            gray = cv2.cvtColor(tpl, cv2.COLOR_BGR2GRAY)
            mask = cv2.dilate(cv2.inRange(gray, 200, 255), np.ones((3, 3), np.uint8))
            # matchTemplate 的掩码 SQDIFF 会对 3 通道求和，归一化要乘 3。
            pack = (
                tpl,
                cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR),
                cv2.countNonZero(mask) * 3,
            )
            self._guide_hud_tpl = pack
            break
        return getattr(self, "_guide_hud_tpl", None)

    def _guide_hud_icon(self):
        """主界面右上 HUD 的探索指南图标：固定位置掩码校验优先。

        图标在「F1」文字标签正上方，位置固定 (1800,76)@2560x1440。
        掩码 SQDIFF 只比对白色罗盘线条，场景背景不影响；分数 ≥0.85 且
        位置偏移 ≤25px 才接受。校验不过时退回 OCR「F1」标签锚定
        （点标签上沿之上的图标区域）。人手操作需要按 Tab 呼出鼠标指针
        才能点 HUD；脚本点击是系统级鼠标事件直接落窗口坐标，无需 Tab。
        """
        frame = self.frame
        if frame is None:
            return None
        height, width = frame.shape[:2]
        pack = self._load_guide_hud_template()
        if pack is not None and (width, height) == (2560, 1440):
            tpl, mask3, mask_px = pack
            x0, y0, x1, y1 = self.GUIDE_HUD_REGION
            region = frame[y0:y1, x0:x1]
            try:
                res = cv2.matchTemplate(region, tpl, cv2.TM_SQDIFF, mask=mask3)
                with np.errstate(divide="ignore", invalid="ignore"):
                    score = 1.0 - res / (mask_px * 255.0**2)
                score[~np.isfinite(score)] = 0.0
                _, best, _, loc = cv2.minMaxLoc(score)
                cx = x0 + loc[0] + tpl.shape[1] // 2
                cy = y0 + loc[1] + tpl.shape[0] // 2
                if best >= 0.92 and abs(cx - 1800) <= 25 and abs(cy - 76) <= 25:
                    return Box(cx - 40, cy - 40, 80, 80, name="guide_hud_icon")
                logger.debug(
                    f"guide hud masked check score={best:.3f} at ({cx},{cy})"
                )
            except Exception as exc:
                logger.debug(f"guide hud masked check failed: {exc}")
        # OCR 兜底：以「F1」标签为锚，点标签上沿之上的图标区域。
        for text, box in self._texts("full"):
            if text.strip() != "F1":
                continue
            cx = (box.x + box.width / 2) / width
            cy = (box.y + box.height / 2) / height
            if not (0.4 <= cx <= 0.95 and cy <= 0.15):
                continue
            icon_cx = int(box.x + box.width / 2)
            icon_cy = max(8, int(box.y - height * 0.028))
            return Box(icon_cx - 14, icon_cy - 14, 28, 28, name="guide_hud_icon")
        return None

    def _guide_phone_icon(self):
        """手机页面里的探索指南图标：rb_guide_phone 模板优先，OCR 兜底。"""
        frame = self.frame
        if frame is None:
            return None
        height, width = frame.shape[:2]
        feature = (self.profile.get("features", {}) or {}).get("guide_phone")
        if feature:
            try:
                box = self.find_one(feature, threshold=0.75)
            except Exception as exc:
                logger.debug(f"guide phone feature failed: {exc}")
                box = None
            if box is not None:
                expected = (self.profile.get("feature_anchors", {}) or {}).get(
                    feature, (0.745, 0.415)
                )
                cx = (box.x + box.width / 2) / width
                cy = (box.y + box.height / 2) / height
                if abs(cx - expected[0]) <= 0.06 and abs(cy - expected[1]) <= 0.06:
                    return box
                logger.debug(
                    f"guide phone template matched at ({cx:.3f},{cy:.3f}) - "
                    f"far from anchor {expected}, ignored"
                )
        return self._find_text("探索指南")

    def _guide_panel_open(self):
        """探索指南面板是否已打开：OCR 标题 + 官方 f1_panel 模板双判据。

        f1_panel 模板直接复用 ok-nte 官方资产（面板左上角标记，
        异象界域任务同款），锚点 (44,48)。
        """
        self._ocr_cache = None
        # 手机盖在上面时，左上角那枚 f1_panel 模板会误命中（2026-11-15 01:02
        # 实测：手机开着、面板其实被盖住，这里却返回 True）。那会让入口流程
        # 以为"面板已经开好"，直接去点 domain.entry，而点击全被手机吃掉。
        if self._phone_menu_open():
            return False
        if self._has("guide_page"):
            return True
        frame = self.frame
        if frame is None or self._dry:
            return False
        feature = (self.profile.get("features", {}) or {}).get("f1_panel")
        if not feature:
            return False
        try:
            box = self.find_one(feature, threshold=0.7)
        except Exception as exc:
            logger.debug(f"f1_panel lookup failed: {exc}")
            return False
        if box is None:
            return False
        height, width = frame.shape[:2]
        cx = (box.x + box.width / 2) / width
        cy = (box.y + box.height / 2) / height
        # 面板标记在左上角；位置不符视为巧合。
        return cx <= 0.10 and cy <= 0.10

    def _stamina_icon_visible(self):
        """F1 面板右上角的体力图标（官方 domain 子页加载完成信号）。"""
        frame = self.frame
        if frame is None or self._dry:
            return False
        feature = (self.profile.get("features", {}) or {}).get("stamina_icon")
        if not feature:
            return False
        height, width = frame.shape[:2]
        # 官方 open_f1_domain_page 的搜索框 (0.785,0.022)-(0.814,0.076)。
        box = Box(
            int(width * 0.785),
            int(height * 0.022),
            int(width * 0.029),
            int(height * 0.054),
            name="stamina_search",
        )
        try:
            return self.find_one(feature, box=box, threshold=0.7) is not None
        except Exception as exc:
            logger.debug(f"stamina_icon lookup failed: {exc}")
            return False

    def _phone_menu_open(self):
        """手机主菜单（F5）是否开着：商城/都市大亨/猎人等级 这套关键词。

        这套词在手机面板上一定同时出现；主世界里没有，副本 HUD 里也没有。
        """
        self._ocr_cache = None
        return self._has("phone_menu")

    def _exit_game_dialog_open(self):
        """「是否确认退出游戏？」弹窗。

        它只会由手机面板右下角的**电源图标**点出来（那图标不是关闭手机，
        是退出游戏）。2026-11-15 00:57 实测踩到过：在手机上盲点/盲拖一旦
        落在这个图标上就会弹出它，接着再盲点「退出游戏」就把整个关卡退掉了。
        """
        self._ocr_cache = None
        return self._has("exit_game_dialog")

    def _dismiss_exit_game_dialog(self):
        if not self._exit_game_dialog_open():
            return False
        clicks = self.profile.get("clicks", {})
        x, y = clicks.get("exit_game_close", [0.975, 0.338])
        self._log("检测到「是否确认退出游戏」弹窗 → 点右上 ✕ 关掉（绝不点退出游戏）")
        self._evidence("exit_game_dialog")
        if not self._dry:
            self._click_xy([x, y], "exit_game_close")
            self.sleep(0.8)
            self._ocr_cache = None
        return True

    def _in_team_safe(self):
        """`is_in_team()` 的安全版：异常当 False。

        注意它有假阳性（01:00 在「都市大亨」纯白全屏里也返回了一个
        health_bar_slash Box），所以 `_ensure_world_screen` 里还叠加了
        「手机关键词没命中」这一条才认世界。
        """
        try:
            return bool(self.is_in_team())
        except Exception as exc:
            logger.debug(f"is_in_team failed: {exc}")
            return False

    def _ensure_world_screen(self, attempts=4, quiet=False):
        """把挡在前面的界面逐层收掉，回到主世界。

        为什么入口第一步必须是这个而不是直接按 F1（2026-11-15 实测）：
          * 主世界里 F1 → 探索指南面板，**0.0 秒**就认出来了；
          * 手机上开着的时候连按两次 F1，面板一次都没出现；
          * ESC 能把手机收起来（收起后 `is_in_team()` 立刻变 True）。
        旧实现不看现场就发 F1，失败后又按 F5 把手机叫出来叠在上面，后面的
        滑动/点击全落在手机（甚至落进某个 App）里，越弄越乱 —— 用户看到的
        「不在车站时 F1 和手机都打不开」就是这个级联。
        """
        if self._dry:
            return False
        for i in range(attempts):
            self._dismiss_exit_game_dialog()
            self._ocr_cache = None
            # 「在世界里」的判据故意**不含**探索指南面板：面板本身就是我们要开的
            # 东西，把"面板开着"当成"没回到世界"会把它 ESC 掉。这里只认
            # 「没有手机 / 没有退出弹窗 / 队伍血条在屏」。
            world = (
                not self._phone_menu_open()
                and not self._exit_game_dialog_open()
                and self._in_team_safe()
            )
            if world:
                if not quiet:
                    self._log(f"入口探测: 已在主世界（第 {i} 次检查）")
                return True
            self.send_key("esc", after_sleep=0.9)
            self._ocr_cache = None
            if not quiet:
                self._log(
                    f"入口探测: 收界面 {i + 1}/{attempts} "
                    f"panel={self._guide_panel_open()} "
                    f"phone={self._phone_menu_open()} "
                    f"team={self._in_team_safe()}"
                )
        self._ocr_cache = None
        return not self._phone_menu_open()

    def _click_box_center(self, box, tag):
        """OCR 框中心归一化点击（move=True：UE 悬停组件必须先收到移动事件）。

        与 ``click_box`` 等价，但不依赖 ok-script Box 的
        ``relative_with_variance``，离线桩也能驱动。
        """
        frame = getattr(self, "frame", None)
        h = frame.shape[0] if frame is not None else 1440
        w = frame.shape[1] if frame is not None else 2560
        cx = (box.x + box.width / 2.0) / w
        cy = (box.y + box.height / 2.0) / h
        return self._click_xy([cx, cy], tag)

    RAIL_DETAIL_MARKERS = ("剩余时间", "可能获得", "已通关")

    def _rail_teleport_from_detail(self):
        """环期 2027-01 改版：环线行「前往」改为打开线路详情面板，要再点
        面板底部「传送」大按钮才会传送到路线图；旧版 UI 点行「前往」直接
        传送（2026-12 及以前实测）。这里兼容两代 UI：

        - 6s 内出现详情面板（RAIL_DETAIL_MARKERS 任一在场）→ OCR 定位
          「传送」点击；漏读回退 ``profile.clicks.rail_detail_teleport``。
        - 面板未出现且仍在环线行列表 → 重点一次最下方的「前往」再等 6s
          （2027-01-01 实机出现过行「前往」首次点击无响应）。
        - 仍无面板返回 False，调用方走旧 UI 的 传送/确认 兜底。

        实测（2027-01-01 22:3x 探针）：行「前往」→ 详情面板（缄默环线
        已通关 11/12、剩余时间 6天6时37分、「传送」OCR 中心
        (0.8588, 0.8916)）→ 点「传送」→ 落在路线图（全日路线/特别路线
        站序列表，route 关键词可直接命中）。
        """
        clicks = self.profile.get("clicks", {})
        frame = getattr(self, "frame", None)
        frame_w = frame.shape[1] if frame is not None else 2560
        for attempt in range(2):
            if attempt > 0:
                self._ocr_cache = None
                texts = self._texts("full")
                gotos = [b for t, b in texts if "前往" in t]
                rows = [t for t, _ in texts if "环线" in t]
                if not gotos or not rows:
                    return False
                self._log("详情面板未出现，重试一次环线行「前往」")
                if not self._dry:
                    target = max(gotos, key=lambda b: b.y + b.height / 2)
                    self._click_box_center(target, "rail_row_goto_retry")
            for _ in range(6):
                self.next_frame()
                self._ocr_cache = None
                texts = self._texts("full")
                # 详情面板标记必须落在右侧面板区（x>0.6）：副本 HUD 的挑战
                # 倒计时也叫「剩余时间」，位置在左侧，不能算面板标记。
                detail = any(
                    m in t and (b.x + b.width / 2.0) / frame_w > 0.6
                    for t, b in texts
                    for m in self.RAIL_DETAIL_MARKERS
                )
                if not detail:
                    self.sleep(1.0)
                    continue
                tp = next((b for t, b in texts if "传送" in t), None)
                if self._dry:
                    return True
                if tp is not None:
                    self._log("线路详情面板已打开，点「传送」进路线图")
                    self._click_box_center(tp, "rail_detail_teleport_ocr")
                else:
                    self._log("详情面板已打开（传送 OCR 漏读），用锚点点「传送」")
                    self._click_xy(
                        clicks.get("rail_detail_teleport", [0.859, 0.892]),
                        "rail_detail_teleport",
                    )
                self._ocr_cache = None
                return True
        return False

    def _open_rail_via_guide(self):
        """Reach the rail-beyond map through the Exploration Guide.

        36/36 满星后活动列表不再展示轨外之境入口（2026-11-14 用户实测）。
        2026-11-14 中午起改为复用官方异象界域任务的入口实现
        （BaseNTETask.open_f1_domain_page / AnomalyTask，位置值取自官方
        PositionMap）：

        1. 官方 openF1panel：按 F1 热键（探索指南面板热键），等 f1_panel
           模板/标题 OCR 确认面板打开；失败再点 HUD 图标、手机第二页。
        2. 官方 domain.entry：点左侧列表第 4 个图标 (0.0555, 0.5625)，
           等右上角体力图标出现（官方用 stamina_icon 确认 domain 子页
           加载完成）。
        3. 点「轨外之境」页签：OCR 优先，官方页签间距推算位置兜底
           （pilgrimage 0.664 与 hunter 0.913 的中点 ≈0.7885，y=0.1514）。
        4. 点对应环线的「前往」：OCR 行标签定位优先，官方 goto 位置
           (0.9168, 0.2910) 兜底；传送后复用乘务员流程。
        """
        guide = self.profile.get("guide", {}) or {}
        # `guide.phone_key` 已不再使用：手机第二页路径实测走不通（见下方注释与
        # README 5.22），配置项保留只为兼容旧存档。
        want_line = str(guide.get("line", "需索"))
        clicks = self.profile.get("clicks", {})
        opened = False
        for attempt in range(3):
            self._dismiss_glossary()
            self._dismiss_tutorial()
            self._ocr_cache = None
            if self._guide_panel_open():
                opened = True
                break
            if self._dry:
                break
            # 0) 先确认自己站在主世界里。2026-11-15 实证：F1 在世界里 0.0s 就
            #    能认出面板，但手机上开着的时候连按两次 F1 完全没有反应；
            #    而 ESC 能把手机收起来（收起后 in_team() 立刻变 True）。
            #    旧代码直接发 F1 → 打不开 → 又按 F5 把手机叫出来叠在上面 →
            #    后面的滑动/点击全落在手机（甚至落进某个 App）里，越弄越乱。
            self._ensure_world_screen()
            self._ocr_cache = None
            if self._guide_panel_open():
                self._log("收起挡路的界面后，探索指南面板已经是开着的")
                opened = True
                break
            # 官方 openF1panel：F1 热键优先。面板有开门动画，发键后轮询最多 4s。
            # 注意 F1 **不是开关**：面板开着时再按 F1 面板不会关（00:52 实测
            # 「再按 F1 后面板仍在」），所以这里不再做「按两次对冲」的假设。
            f1_ok = False
            for f1_try in range(2):
                self.send_key("f1", after_sleep=0.8)
                for _ in range(8):
                    self._ocr_cache = None
                    if self._guide_panel_open():
                        f1_ok = True
                        break
                    self.sleep(0.5)
                if f1_ok:
                    break
                self._log(f"F1 第 {f1_try + 1} 次未确认面板打开")
                # 按键没生效时最常见的原因是"有界面挡着"，先收干净再补一枪。
                self._ensure_world_screen(attempts=2, quiet=True)
            if f1_ok:
                self._log("F1 已打开探索指南面板")
                opened = True
                break
            # F1 没生效：点主界面右上 HUD 的探索指南图标。
            hud_icon = self._guide_hud_icon()
            if hud_icon is not None:
                self._log("F1 未生效，点击主界面 HUD 的探索指南图标")
                self.click_box(hud_icon, after_sleep=1.6)
                for _ in range(4):
                    self._ocr_cache = None
                    if self._guide_panel_open():
                        opened = True
                        break
                    self.sleep(0.5)
                if opened:
                    break
            # 曾经的「手机第二页」兜底已删除（2026-11-15 01:00 实证，见 README 5.22）：
            #   * 手机开着的时候按 F1 完全无效；再按 F5 只是让手机继续留在上面；
            #   * 手机分页那三个圆点是**指示器**，点它不翻页（0.833/0.812 实测
            #     网格区域像素差 1.5，等于没动）；
            #   * PostMessage 慢拖、SendInput 真鼠标拖动、滚轮三种都翻不了页
            #     （像素差 1.6~2.4）；手机面板根本不接受合成的拖动事件；
            #   * 最要命：手机底部那个「电源」图标 = **退出游戏**，盲点会弹出
            #     「是否确认退出游戏？」，再盲点就可能真的把关卡进度一起退掉。
            # 所以手机路径不是"难"，是"危险且无效"：收干净界面重试 F1 更靠谱。
            if self._phone_menu_open():
                self._log("手机界面还开着：先收起来再重试（不碰面板里的任何图标）")
                for _ in range(2):
                    self.send_key("esc", after_sleep=1.0)
                    self._ocr_cache = None
                    if not self._phone_menu_open():
                        break
            self._ocr_cache = None
        if not opened:
            self._log("探索指南入口重试耗尽")
            return False
        self._log("已进入探索指南")
        if self._dry:
            return True

        # 官方 domain.entry：左侧列表第 4 个图标，进入异能充能材料等
        # 「经验及甲硬币…轨外之境」页（体力图标出现 = 子页加载完成）。
        entry_xy = clicks.get("f1_domain_entry", [0.0555, 0.5625])
        self._click_xy(entry_xy, "f1_domain_entry")
        stamina_seen = False
        for _ in range(8):
            self.sleep(1.0)
            self._ocr_cache = None
            self.next_frame()
            if self._stamina_icon_visible():
                stamina_seen = True
                break
            if self._has("guide_page") and self._find_text("经验及甲硬币"):
                stamina_seen = True  # 模板没配好时的文本兜底
                break
        self._log(
            "已进入指南子页" if stamina_seen else "体力图标未确认，继续尝试页签"
        )

        # 点「轨外之境」页签：OCR 优先，官方页签间距推算位置兜底。
        tab = None
        for attempt in range(4):
            self._ocr_cache = None
            tab = self._find_text("轨外之境")
            if tab is not None:
                break
            self.next_frame()
            self.sleep(1.0)
        if tab is not None:
            self.click_box(tab, after_sleep=1.5)
        else:
            self._log("OCR 没找到轨外之境页签，用官方页签间距推算位置")
            self._click_xy(clicks.get("f1_rail_tab", [0.7885, 0.1514]), "f1_rail_tab")
        self._ocr_cache = None

        # 两条环线（常规 10 站/30 印章、需索 12 站/36 印章），点配置环线的「前往」。
        goto = None
        for attempt in range(4):
            self._ocr_cache = None
            line_box = None
            goto_boxes = []
            for text, box in self._texts("full"):
                if want_line in text and "环线" in text and line_box is None:
                    line_box = box
                if "前往" in text:
                    goto_boxes.append(box)
            if goto_boxes:
                if line_box is not None:
                    line_y = line_box.y + line_box.height / 2
                    below = [
                        b
                        for b in goto_boxes
                        if (b.y + b.height / 2) > line_y
                    ]
                    if below:
                        goto = min(below, key=lambda b: b.y + b.height / 2 - line_y)
                if goto is None:
                    # 行标签 OCR 漏读：按行序兜底（上=常规，下=需索）。
                    ordered = sorted(goto_boxes, key=lambda b: b.y)
                    goto = ordered[-1] if want_line == "需索" else ordered[0]
                break
            self.next_frame()
            self.sleep(1.0)
        if goto is None:
            # OCR 完全失败：官方 domain.goto 固定位置兜底（第一行），
            # 第二行按行高估算。
            self._log("OCR 没找到「前往」，用官方固定位置兜底")
            if want_line == "需索":
                self._click_xy(
                    clicks.get("f1_goto_second", [0.9168, 0.455]), "f1_goto_second"
                )
            else:
                self._click_xy(
                    clicks.get("f1_goto_first", [0.9168, 0.291]), "f1_goto_first"
                )
        else:
            self._log(f"点击{want_line}环线的「前往」")
            self.click_box(goto, after_sleep=2.0)
        self._ocr_cache = None
        # 2027-01 环期改版：行「前往」不再直接传送，而是打开线路详情面板
        # （右侧「已通关 11/12 / 印鉴收集 / 剩余时间 / 可能获得」卡片 +
        # 底部「传送」大按钮），必须再点一次「传送」才进路线图。兼容旧 UI：
        # 面板没出现时保持旧行为（找 传送/确认 弹窗点掉）。
        if not self._rail_teleport_from_detail():
            self._click_text("传送") or self._click_text("确认")

        # 传送到车站后复用乘务员流程回路线图。
        for _ in range(30):
            self.next_frame()
            self._ocr_cache = None
            if self._state() == "route" or self._on_route_page():
                self._log("已通过探索指南传送到轨外之境路线图")
                return True
            if self._find_interac_safe() and self._conductor_beacon() is not None:
                self._log("已传送到车站，与乘务员交互进入路线图")
                if self._interact_conductor():
                    self.sleep(2.0)
                    self._ocr_cache = None
                    if self._state() == "route" or self._on_route_page():
                        return True
                    if self._reenter_route():
                        return True
            self.sleep(1.0)
        self._log("探索指南传送后 30s 未到达路线图")
        return False

    def _open_rail_via_activity(self):
        """Reach the rail-beyond map from anywhere: F4 -> activity -> 传送.

        The character can be anywhere (e.g. after logging in on the phone), so
        the task must travel there itself instead of assuming the platform.
        """
        activity = self.profile.get("activity", {})
        clicks = self.profile.get("clicks", {})
        self._log("不在轨外之境，走活动列表传送")
        retries = int(activity.get("f4_retries", 3))
        phone_xy = clicks.get("phone_activity", [0.790, 0.445])
        phone_key = str(activity.get("phone_key", "f5"))
        opened = False
        for attempt in range(retries):
            self._dismiss_glossary()
            self._dismiss_tutorial()
            self._ocr_cache = None
            # The in-game phone menu (F5) has an 活动 icon with the same art
            # and label as the mobile UI. This is the cross-platform entry the
            # user asked for; F4 is only a PC keyboard shortcut and the top-HUD
            # strip icon proved unreliable from the platform screen.
            if not self._has("phone_menu"):
                self.send_key(phone_key, after_sleep=1.2)
                self._ocr_cache = None
            if self._has("phone_menu"):
                self._click_xy(phone_xy, "phone_activity")
                self.sleep(1.2)
            else:
                # Fallback: direct HUD shortcut.
                if not self._click_feature(
                    activity.get("icon_feature", "activity_icon"),
                    clicks.get("activity_icon"),
                    "activity_icon",
                ):
                    self.send_key("f4", after_sleep=1.5)
                self.sleep(1.0)
            self._ocr_cache = None
            if self._has("activity"):
                opened = True
                break
            self._log(f"活动入口第 {attempt + 1} 次没打开列表，重试")
            # ESC toggles the phone menu off; only close a stray sub-panel.
            if not self._dry and self._has("phone_menu"):
                self.send_key("esc", after_sleep=0.8)
            self._ocr_cache = None
        if not opened:
            self._log("活动入口重试耗尽，无法打开活动列表")
            return False

        box = None
        for attempt in range(int(activity.get("max_scrolls", 8))):
            box = self._find_text("轨外之境", max_x=0.30)
            if box is None:
                box = self._find_text("外之境", max_x=0.30)
            if box is not None:
                break
            self.scroll_relative(
                float(activity.get("list_x", 0.083)),
                float(activity.get("list_y", 0.55)),
                int(activity.get("scroll", -4)),
            )
            self.sleep(1.2)
            self._ocr_cache = None
            self.next_frame()
            self._log(f"活动列表滚动 {attempt + 1} 次仍未找到轨外之境")
        if box is None:
            return False

        if not self._dry:
            self.click_box(box, after_sleep=1.5)
        self._ocr_cache = None
        self.sleep(1.5)
        if not self._click_text("前往"):
            self._log("轨外之境详情页没有「前往」")
            return False
        self.sleep(2.5)
        self._ocr_cache = None
        if not self._click_text("传送"):
            self._log("地图页没有「传送」")
            return False
        self.sleep(4.0)
        for _ in range(20):
            self.next_frame()
            self._ocr_cache = None
            if self._state() == "route":
                self._log("已传送到轨外之境路线图")
                return True
            self.sleep(1.0)
        return False

    # 「退出」图标相对菜单文字标签的纵向偏移（2560×1440 实拍 y1_esc 标定：
    # 标签「退出」中心 y≈0.597，圆形图标中心 y≈0.449 → Δ=0.148）。
    INSTANCE_EXIT_ICON_DY = 0.148

    def _find_label_box(self, word):
        """在当帧 OCR 里找与 word 完全相等的短标签文本（返回第一个 Box）。"""
        for text, box in self._texts("full"):
            if str(text).strip().replace(" ", "") == word:
                return box
        return None

    def _wait_for_state(self, states, seconds):
        """逐帧轮询直到 _state() 落入 states（或超时），返回最后一次 state。"""
        deadline = time.time() + seconds
        state = None
        while True:
            try:
                self.next_frame()
            except Exception as exc:
                logger.debug(f"wait_for_state next_frame failed: {exc}")
            self._ocr_cache = None
            state = self._state()
            if state in states:
                return state
            if time.time() >= deadline:
                return state
            self.sleep(0.5)

    def _instance_exit_xy(self):
        """ESC 菜单「退出」图标的归一化点击坐标与来源。

        2027-01-01 根因：旧锚点 [0.755, 0.44] 落在「退出」按钮右侧纯黑区域
        （实拍像素 RGB=0,0,0），三次点击全部落空。现在优先 OCR 定位「退出」
        标签再点其正上方圆形图标；OCR 没读出时回退到当天实拍标定的
        (0.676, 0.448)。
        """
        label = self._find_label_box("退出")
        frame = self.frame
        if frame is not None:
            height, width = frame.shape[:2]
        else:
            height, width = 1440, 2560
        if label is not None and width and height:
            cx = (getattr(label, "x", 0) + getattr(label, "width", 0) / 2) / width
            cy = (getattr(label, "y", 0) + getattr(label, "height", 0) / 2) / height
            return (cx, max(0.05, cy - self.INSTANCE_EXIT_ICON_DY)), "ocr_label"
        anchor = self.profile.get("clicks", {}).get("instance_exit", [0.676, 0.448])
        return (float(anchor[0]), float(anchor[1])), "anchor"

    def _exit_confirm_xy(self):
        """退出确认弹窗「确认」按钮的归一化点击坐标（OCR 优先，回退锚点）。"""
        box = self._find_label_box("确认")
        frame = self.frame
        if box is not None and frame is not None:
            height, width = frame.shape[:2]
            if width and height:
                return (
                    (getattr(box, "x", 0) + getattr(box, "width", 0) / 2) / width,
                    (getattr(box, "y", 0) + getattr(box, "height", 0) / 2) / height,
                )
        anchor = self.profile.get("clicks", {}).get("exit_confirm", [0.604, 0.659])
        return float(anchor[0]), float(anchor[1])

    def _click_exit_confirm(self):
        """在「是否退出轨外之境」弹窗里点「确认」，等路线图；返回是否回到路线图。"""
        xy = self._exit_confirm_xy()
        self._log(f"退出确认弹窗已出现，点确认 @ {xy[0]:.3f},{xy[1]:.3f}")
        self._click_xy(xy, "exit_confirm")
        state = self._wait_for_state({"route"}, 15.0)
        if state == "route" or self._on_route_page():
            self._log("已退出副本回到路线图")
            return True
        self._log(f"点确认后尚未回到路线图（当前界面 {state}）")
        return False

    def _exit_instance(self):
        """Leave the instance through the ESC menu: 退出 → 确认 → 路线图.

        2027-01-01 16:42 复盘（r-20270101-162652-40f3）：第 12 站通关确认记录
        后旧实现点 [0.755, 0.44]，该点落在「退出」圆形按钮外的纯黑区域，
        三次都没点到；菜单一直开着，后续找乘务员与状态判定全乱（unknown）。
        现在逐段校验、按当前界面决定动作：
          1. 只在「菜单没开」时按 ESC；已开（instance_menu / exit_confirm）
             绝不补按 ESC，避免把菜单反而关掉；
          2. 点「退出」优先 OCR 定位标签上方图标，回退实拍标定锚点；
          3. 只有确认弹窗出现（exit_confirm）才点「确认」，点完等路线图；
          4. 每轮失败按最新界面重来，三轮仍失败返回 False。
        """
        for attempt in range(3):
            state = self._state()
            if state == "route" or self._on_route_page():
                self._log("已退出副本回到路线图")
                return True
            if state == "exit_confirm":
                if self._dry:
                    return False
                if self._click_exit_confirm():
                    return True
                continue
            if state != "instance_menu":
                if self._dry:
                    return False
                self._log(f"按 ESC 打开副本菜单（当前界面 {state}）")
                self.send_key("esc", after_sleep=1.5)
                state = self._wait_for_state(
                    {"instance_menu", "exit_confirm", "route"}, 4.0
                )
                if state == "route" or self._on_route_page():
                    self._log("已退出副本回到路线图")
                    return True
                if state == "exit_confirm":
                    if self._click_exit_confirm():
                        return True
                    continue
                if state != "instance_menu":
                    self._log(f"没有打开副本菜单（当前界面 {state}）")
                    continue
            if self._dry:
                return False
            xy, source = self._instance_exit_xy()
            self._log(
                f"在副本内，点退出（第 {attempt + 1} 次，{source} "
                f"@ {xy[0]:.3f},{xy[1]:.3f}）"
            )
            self._click_xy(xy, "instance_exit")
            state = self._wait_for_state({"exit_confirm", "route"}, 3.0)
            if state == "route" or self._on_route_page():
                self._log("已退出副本回到路线图")
                return True
            if state == "exit_confirm":
                if self._click_exit_confirm():
                    return True
                continue
            self._log(f"点退出后未出现确认弹窗（当前界面 {state}），下一轮重试")
        return self._state() == "route" or self._on_route_page()

    def _open_route_via_conductor_dialog(self, seconds=12):
        """车站乘务员按 F 后的对话：推进/点选直到关卡选择页出现。

        该对话的选项文案没有素材帧，无法写死关键词，所以分两层：
        1. 对话可再按 F 推进（「对话一下」的最常见形态）→ 循环按 F；
        2. 若按 F 无效，OCR 选项文本里含 路线/关卡/选择/打开 的候选项
           逐个点击自校验——绝不盲点其他选项（再次游览会重开副本）。
        """
        deadline = time.time() + seconds
        tried = set()
        while time.time() < deadline:
            self._ocr_cache = None
            if self._state() == "route" or self._on_route_page():
                self._log("乘务员对话已打开关卡选择页")
                return True
            if not self._dialog_open():
                self.send_key("f", after_sleep=1.2)
                self.next_frame()
                self._ocr_cache = None
                continue
            options = []
            frame = self.frame
            height = frame.shape[0] if frame is not None else 0
            keywords = ("路线", "关卡", "选择", "打开")
            for text, box in self._texts("full"):
                s = str(text).strip()
                if not s or len(s) > 12 or s in tried or "。" in s:
                    continue
                if any(k in s for k in keywords):
                    options.append((0, s, box))
            options.sort(key=lambda o: o[0])
            clicked = False
            for _, s, box in options[:2]:
                tried.add(s)
                self._log(f"乘务员对话: 尝试选项「{s}」")
                self.click_box(box, after_sleep=1.5)
                self._ocr_cache = None
                clicked = True
                if self._state() == "route" or self._on_route_page():
                    self._log("乘务员对话已打开关卡选择页")
                    return True
                break
            if not clicked and height:
                self.send_key("f", after_sleep=1.2)
            self.sleep(0.4)
        done = self._state() == "route" or self._on_route_page()
        if not done:
            self._log(f"乘务员对话未能打开关卡选择页（已尝试选项: {sorted(tried)}）")
        return done

    def _on_route_page(self):
        """路线图判定：route 关键词，或「轨外之境」标题 + 站点卡片同时在场。

        仅靠 route 关键词（特别路线/全日路线）偶尔漏判，导致明明已停在
        关卡选择页却重走传送流程；「轨外之境」文字不能单独当判据——
        活动列表里也有同名入口，所以必须叠加站点卡片在场。
        """
        if self._has("route"):
            return True
        if (
            self._find_text("轨外之境", max_x=0.4) is not None
            and self._station_markers()
        ):
            return True
        return False

    def _ensure_rail_location(self):
        """Make sure we are on the rail-beyond route map before doing anything."""
        # A loading/animation frame reads as 'unknown'; give it a few seconds
        # before deciding we are somewhere else entirely.
        last_state = None
        for _ in range(8):
            state = self._state()
            if state == "route" or self._on_route_page():
                self._log("已在轨外之境路线图，跳过传送流程")
                return True
            if not self._dry and self._find_interac_safe() and (
                self._conductor_beacon() is not None
            ):
                # 已站在车站乘务员交互范围内：跳过剩余探测直接交互，
                # 按 F 即打开关卡选择页。
                self._log("入口探测: 已在乘务员交互范围，直接交互")
                break
            if state != last_state:
                self._log(f"入口探测: 界面状态 {state}")
                last_state = state
            if state != "unknown":
                break
            # `unknown` 在**主世界**也是常态（`_state()` 只认路线图/副本/编队等
            # 几个界面），所以不能一律当成"还在加载"睡满 8 秒。只要确认自己
            # 站在世界里（队伍血条在屏、没有手机/弹窗），立刻往下走 —— 2026-11-15
            # 01:04 那轮入口前的 25 秒空等就是这段循环睡出来的。
            # 现在第一次检查就能跳出，不再白等。
            if self._in_team_safe() and not self._phone_menu_open():
                self._log("入口探测: 主世界（state=unknown 属正常）")
                break
            self.next_frame()
            self._ocr_cache = None
            self.sleep(1.0)
        # Inside an instance the HUD (怪物波次) is visible; leave it first so the
        # rest of the flow always starts from the route map.
        if self._has("overwrite_dialog"):
            self._handle_overwrite_dialog()
            self._ocr_cache = None
            if self._state() == "route":
                return True
        if self._has("instance_menu") or self._has("exit_confirm") or self._has("battle"):
            if self._exit_instance():
                return True
        # Clear blocking cards first: in the open world a glossary card eats
        # F4, and ESC would open the system menu instead of closing the card.
        self._dismiss_glossary()
        self._dismiss_tutorial()
        # 乘务员分支必须先于 ESC：站在她面前/对话未关时按 ESC 只会打开
        # 系统菜单或关掉路线图，把状态越弄越乱（用户实测）。
        conductor_seen = (
            self._has("conductor")
            or self._find_text("浮游小姐") is not None
            or (self._find_interac_safe() and self._conductor_beacon() is not None)
        )
        if conductor_seen:
            self._log("检测到乘务员（名牌/精灵/交互提示），直接交互进入流程")
            if self._dialog_open():
                # 上次运行可能停在对话：先点掉选项（结束行程优先）。
                if not self._click_text("结束行程"):
                    self._click_text("去下一站")
                self.sleep(2.0)
                self._ocr_cache = None
            if self._interact_conductor():
                self.sleep(2.0)
                self._ocr_cache = None
                if self._state() == "route" or self._on_route_page():
                    self._log("已通过站台乘务员进入路线图")
                    return True
                if self._dialog_open() and self._open_route_via_conductor_dialog():
                    return True
                if self._reenter_route():
                    self._log("已通过乘务员交互回到路线图/编队页")
                    return True
        # Sub-screens (station detail, settlement) go back with ESC first; only
        # a real world screen needs the activity-list teleport.
        for _ in range(3):
            if self._state() == "route" or self._on_route_page():
                return True
            if self._dry:
                break
            self.send_key("esc", after_sleep=0.8)
            self.next_frame()
            self._ocr_cache = None
        if self._state() == "route" or self._on_route_page():
            return True
        # 探索指南入口更快（F1 一步直达），且 36/36 满星后活动列表不再
        # 展示轨外之境入口；失败再退回活动列表传送。
        if self._open_rail_via_guide():
            return True
        if self._open_rail_via_activity():
            return True
        return self._state() == "route" or self._on_route_page()

    def _ensure_route_screen(self, attempts=10):
        """ESC / leave sub-screens until the route map is confirmed.

        A bare 'unknown' is usually a transition animation, so it waits for the
        next frame instead of clicking coordinates read from a stale screen.
        Defeat screens do not respond to ESC and take a while to load out, so
        they are clicked through and given extra time.
        """
        for _ in range(attempts):
            state = self._state()
            if state == "route" or self._on_route_page():
                return True
            if state == "overwrite_dialog":
                try:
                    self._handle_overwrite_dialog()
                except OverwriteBlocked:
                    raise
                continue
            if state == "defeat":
                self._handle_defeat()
                self.sleep(5.0)
                continue
            if state == "unknown":
                self.next_frame()
                self.sleep(1.0)
                continue
            if state in ("instance_menu", "exit_confirm", "instance"):
                if self._exit_instance():
                    return True
                continue
            if self._dry:
                return False
            self.send_key("esc", after_sleep=0.8)
            self.next_frame()
        return False

    def _do_run(self):
        retries = int(self._conf(self.CONF_RETRY, 2) or 0)
        max_station = self._max_station()
        forced = int(self._conf(self.CONF_FORCE_STATION, 0) or 0)
        try:
            if not self._ensure_rail_location():
                self._log("无法进入轨外之境，结束以免在错误界面点击")
                return
            if forced:
                self._log(f"强制站号={forced}：本次只打第 {forced} 站")
                success = self._run_station(forced)
                self._write_report(
                    {
                        "mode": "live_forced",
                        "station": forced,
                        "ok": bool(success),
                        "stations": self._station_log,
                    }
                )
                return
            pending = None  # 「去下一站」直接打开编队页时的目标站号
            while True:
                team_open = pending is not None
                if team_open:
                    number = pending
                    pending = None
                else:
                    self.next_frame()
                    self._ocr_cache = None
                    if not self._ensure_route_screen():
                        self._log("无法确认路线图界面，结束以免在错误界面点击")
                        break
                    # 列表动画需要时间；稳定后再读星数与印章。
                    self.sleep(
                        float(self.profile.get("timings", {}).get("scan_settle", 1.5))
                    )
                    self._ocr_cache = None
                    stars = self._route_stars_total()
                    if stars is not None:
                        self._log(f"站点星数徽章: {stars[0]}/{stars[1]}")
                        if stars[0] >= stars[1]:
                            self._log("全部站点已三星通关，无需再打")
                            self._write_report(
                                {
                                    "mode": "all_cleared",
                                    "stars": list(stars),
                                    "stations": self._station_log,
                                }
                            )
                            break
                    number, _verdicts, _unknown = self._scan_station_status()
                    # first 已把「无法判定」的站也按候选计入（覆盖保护兜底），
                    # 因此 number is None 当且仅当 1..上限全部确认已通关。
                    if number is None:
                        self._log("没有识别到可挑战的未通关站，结束")
                        break
                    if number > max_station:
                        self._log(f"已到达配置上限第 {max_station} 站，结束")
                        break
                success = False
                for attempt in range(retries + 1):
                    try:
                        success = self._run_station(number, team_open=team_open)
                    except OverwriteBlocked:
                        raise
                    except Exception as exc:
                        self._log(f"第 {number} 站第 {attempt + 1} 次失败: {exc}")
                        self._evidence(f"station_{number}_attempt_{attempt + 1}_error")
                    if success:
                        break
                    if attempt < retries:
                        self._log(f"第 {number} 站重试 {attempt + 1}/{retries}")
                        # 失败后可能还在副本里（超时/找不到敌人），必须走
                        # 能退出副本的完整恢复，而不是只按 ESC。
                        self._ensure_rail_location()
                if not success:
                    self._log(f"第 {number} 站重试耗尽，停止以免重复覆盖成绩")
                    break
                if not self._reenter_route():
                    self._log("无法从站台回到路线图，结束以免在错误界面点击")
                    break
                # 对话选择=下一关时，「去下一站」会直接打开下一站的编队页，
                # 不经过路线图；沿用已打开的页面继续，省去 ESC + 重新扫描。
                nxt = number + 1
                if self._state() == "team" and nxt <= max_station:
                    self._log(f"检测到第 {nxt} 站编队页已打开，直接继续")
                    pending = nxt
        except OverwriteBlocked as exc:
            self._log(f"停止：{exc}")
            self._write_report(
                {"mode": "overwrite_blocked", "stations": self._station_log}
            )
            return
        self._write_report(
            {
                "mode": "live",
                "finished_at": time.time(),
                "stations": self._station_log,
            }
        )
        self._log(f"任务结束，共完成 {len(self._station_log)} 站")

    # ------------------------------------------------------------------- entry

    def _ensure_capture_ready(self):
        """Ready flag is only set by the launcher task; a manually started game
        leaves it False even though WGC capture works. Verify by grabbing a
        frame instead of trusting the flag."""
        try:
            if self.scene.game_capture_ready() and self.executor.connected():
                return True
        except Exception as exc:
            logger.debug(f"capture readiness probe failed: {exc}")
        try:
            if self.executor.next_frame(time_out=4) is None:
                return False
            self.scene.set_game_capture_ready(True)
            self._log("检测到游戏画面可抓取，自行置位 capture_ready")
            return True
        except Exception as exc:
            logger.debug(f"frame probe failed: {exc}")
            return False

    def _warn_small_window(self):
        """窗口化小窗会让全部战斗检测失效，启动时给出明确警告。

        ok-script 会把捕获帧强制缩放到支持分辨率（resize_to），游戏窗口
        客户区小于 1920x1080 时帧被拉伸放大：血条（细红条 HSV S≥190）、
        Lv 指纹、OpenVINO 目标模型全部因模糊失效——12:47 实锤：窗口
        客户区 1280x720 时官方自动战斗完全无法启动，切回全屏即恢复。
        """
        try:
            import ctypes

            user32 = ctypes.windll.user32
            hwnd = user32.FindWindowW("UnrealWindow", None)
            if not hwnd:
                return
            rect = ctypes.c_long * 4

            class _RECT(ctypes.Structure):
                _fields_ = [
                    ("left", ctypes.c_long),
                    ("top", ctypes.c_long),
                    ("right", ctypes.c_long),
                    ("bottom", ctypes.c_long),
                ]

            rc = _RECT()
            if not user32.GetClientRect(hwnd, ctypes.byref(rc)):
                return
            width, height = rc.right, rc.bottom
        except Exception as exc:
            logger.debug(f"window size check failed: {exc}")
            return
        if width < 1920:
            self._log(
                f"警告：游戏窗口客户区 {width}x{height} 过小！帧会被拉伸到 "
                f"2560x1440，血条/Lv/目标检测全部因模糊失效，官方自动战斗"
                f"无法启动。请把游戏切回全屏或无边框 2560x1440（夜间成功"
                f"配置）后再跑。"
            )
            self.info["窗口尺寸警告"] = f"{width}x{height} 过小，切全屏"

    def run(self):
        self._run_directory = self._run_dir()
        self.profile = self._load_profile()
        self._dry = bool(self._conf(self.CONF_DRY_RUN, True))
        self._warn_small_window()
        calibrated = bool(self.profile.get("calibrated"))

        if self._dry or not calibrated:
            # Observation never needs input activation, so it deliberately
            # skips NTEOneTimeTask.run() (which requires a visible game window).
            reason = "仅识别模式已开启" if self._dry else "界面标定尚未完成"
            self._log(f"{reason}，本次只截图与 OCR，不点击、不战斗")
            self._observe_only()
            return True

        self._log(
            f"实战模式: 编队方式={self._conf(self.CONF_TEAM_MODE, 'keep')}, "
            f"上限={self._max_station()} 站, "
            f"buff站={sorted(self._buff_stations()) or '不买'}/{self._conf(self.CONF_BUFF_TIER)}, "
            f"对话选择={self._conf(self.CONF_DIALOG_CHOICE, DIALOG_RETURN)}"
        )

        if not self._ensure_capture_ready():
            self._log("抓不到游戏画面，请把游戏窗口切到前台后重试")
            self._write_report({"mode": "not_ready", "error": "capture not available"})
            return True
        try:
            super().run()  # activates interaction; requires a visible game window
        except TaskDisabledException:
            self._log("游戏窗口或截图未就绪，请把游戏窗口切到前台后重试")
            self._write_report({"mode": "not_ready", "error": "game capture not ready"})
            return True
        self._refresh_features()
        try:
            self._do_run()
            return True
        except TaskDisabledException:
            self._log("游戏窗口或截图未就绪，任务跳过")
            return True
        except Exception as exc:
            self.log_error("轨外之境任务异常", exc)
            self._evidence("fatal_error")
            self._write_report({"mode": "live_error", "error": repr(exc)})
            raise


def __getattr__(name):
    """Expose the class as ``Task`` for the MCP run_task loader.

    ok/core/mcp_runner.py requires ``getattr(module, 'Task')`` to be a BaseTask
    subclass, while the GUI task manager registers everything found in
    ``vars(module)``. A module-level attribute hook satisfies the former
    without registering a duplicate task card in the latter.
    """
    if name == "Task":
        return RailBeyondTask
    raise AttributeError(name)
