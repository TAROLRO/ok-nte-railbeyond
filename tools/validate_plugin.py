"""Validate the built plugin package without a running ok-nte.

Usage (from the dev venv so ok-script's FeatureSet is importable):
    python tools/validate_plugin.py
"""

import importlib.util
import json
import os
import sys
import tempfile
import time
import types
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PLUGIN_ID = "nte-railbeyond"
ARCHIVE = ROOT / "dist" / f"{PLUGIN_ID}.okscript"


def check_archive():
    with zipfile.ZipFile(ARCHIVE) as archive:
        names = archive.namelist()
        assert all(name.startswith(PLUGIN_ID + "/") for name in names), "bad root folder"
        assert not any(
            ".." in name or name.startswith("/") or ":" in name for name in names
        ), "unsafe path in archive"
        required = {
            f"{PLUGIN_ID}/manifest.json",
            f"{PLUGIN_ID}/rail_beyond_task.py",
            f"{PLUGIN_ID}/rail_beyond_profile.json",
            f"{PLUGIN_ID}/README.md",
            f"{PLUGIN_ID}/CHANGELOG.md",
            f"{PLUGIN_ID}/LICENSE",
        }
        assert required.issubset(names), f"missing: {sorted(required - set(names))}"
        manifest = json.loads(archive.read(f"{PLUGIN_ID}/manifest.json"))
        assert manifest["file_name"] == PLUGIN_ID, "manifest ID mismatch"
        assert manifest["tasks"] == [["rail_beyond_task", "RailBeyondTask"]]
        templates = [name for name in names if "/assets/templates/" in name]
        assert len(templates) == 37, f"expected 37 templates, got {len(templates)}"
        print(f"ARCHIVE_OK: {len(names)} members, {len(templates)} templates")
        return archive


def check_features(archive):
    from ok.feature.FeatureSet import FeatureSet

    with tempfile.TemporaryDirectory() as tmp:
        archive.extractall(os.path.join(tmp, "ok_import"))
        previous_cwd = os.getcwd()
        os.chdir(tmp)
        try:
            feature_set = FeatureSet(
                False,
                coco_json=None,
                default_horizontal_variance=0.1,
                default_vertical_variance=0.1,
            )
            frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
            feature_set.check_size(frame)
            assert feature_set.process_data(), "no plugin template source found"
            for name in (
                "rb_nav_bullseye",
                "rb_nav_bullseye_b",
                "rb_conductor_front",
                "rb_route_title",
                "f1_panel",
                "stamina_icon",
            ):
                key = f"{PLUGIN_ID}/{name}"
                assert feature_set.feature_exists(key), f"missing feature {key}"
                assert feature_set.get_feature_by_name(frame, key) is not None, key
            print("FEATURESET_OK: plugin templates registered with namespace prefix")
        finally:
            os.chdir(previous_cwd)


def _stub(name, **attributes):
    module = types.ModuleType(name)
    for key, value in attributes.items():
        setattr(module, key, value)
    sys.modules[name] = module
    return module


def check_shim():
    class _Logger:
        @staticmethod
        def get_logger(name=None):
            return types.SimpleNamespace(
                debug=lambda *a, **k: None,
                info=lambda *a, **k: None,
                warning=lambda *a, **k: None,
            )

    _stub("ok", Logger=_Logger, TaskDisabledException=type("TDE", (Exception,), {}))
    config = _stub("ok.util.config")
    config.Config = dict
    _stub("ok.util", config=config)
    feature = _stub("ok.feature")
    box = _stub("ok.feature.Box", Box=object)
    feature.Box = box
    class _BaseCombatTask:
        pass

    class _NTEOneTimeTask(_BaseCombatTask):
        pass

    combat = _stub("src.combat")
    _stub(
        "src.combat.BaseCombatTask",
        BaseCombatTask=_BaseCombatTask,
        TeamSurvivalStatus=object,
    )
    tasks = _stub("src.tasks")
    _stub("src.tasks.NTEOneTimeTask", NTEOneTimeTask=_NTEOneTimeTask)
    _stub("src", combat=combat, tasks=tasks)

    spec = importlib.util.spec_from_file_location(
        "rb_plugin_task", ROOT / "rail_beyond_task.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    task = object.__new__(module.RailBeyondTask)
    profile = json.loads((ROOT / "rail_beyond_profile.json").read_text(encoding="utf-8"))
    adapted = task._plugin_namespaced_profile(profile)
    prefix = PLUGIN_ID + "/"
    assert all(value.startswith(prefix) for value in adapted["features"].values())
    assert all(key.startswith(prefix) for key in adapted["feature_anchors"])
    assert all(
        value.startswith(prefix)
        for value in adapted["conductor_detect"]["templates"]
    )
    assert adapted["stamp"]["gold_template"] == "rb_stamp_gold_2560x1440_2176_659"
    assert adapted["stamp"]["grey_template"] == "rb_stamp_grey_2560x1440_2176_604"
    print("SHIM_OK: feature names prefixed; stamp filenames left untouched")

    # Buff tier filtering and the fixed 20s active-buff trigger.
    task.profile = adapted
    task._dry = True
    task.log_info = lambda *a, **k: None
    task.log_warning = lambda *a, **k: None
    task.log_error = lambda *a, **k: None
    labels_50 = task._buff_labels("50")
    labels_200 = task._buff_labels("200")
    assert "轨外谐音-暴击伤害｜暴伤+16%" in labels_50
    assert "轨外谐音-攻击力｜攻击+8%" in labels_50
    assert "同调重启｜主动·重置变轨技能冷却" in labels_200
    assert "同调重启｜主动·重置变轨技能冷却" not in labels_50
    assert "buff类型" not in (ROOT / "rail_beyond_task.py").read_text(encoding="utf-8")

    task._active_buff_armed = True
    task._active_buff_fired = False
    assert task._maybe_activate_active_buff(time.time() - 19) is False
    assert task._maybe_activate_active_buff(time.time() - 21) is True
    assert task._maybe_activate_active_buff(time.time() - 25) is False
    print("BUFF_OK: tier-filtered labels and one-shot 20s X trigger")


def main():
    with zipfile.ZipFile(ARCHIVE) as archive:
        check_features(archive)
    check_archive()
    check_shim()
    print("ALL_CHECKS_PASSED")


if __name__ == "__main__":
    main()
