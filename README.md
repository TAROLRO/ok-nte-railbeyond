# 轨外之境·特别路线（12 站自动挑战）

ok-nte / ok-script 插件：自动完成《异环》「轨外之境」12 站挑战。跳过已通关站、按配置编队、可选购买 buff，上下行线各打一场，通关后找乘务员进入下一站或退回路线图。

任务卡名称：**【轨外之境】特别路线 12 站自动挑战**

## 功能

1. 从路线图 / 乘务员 / 开放世界出发，经 F1 探索指南等多级入口进入轨外之境路线图。
2. 扫描 12 站印章状态，跳过已通关站（金印 / 36/36 徽章兜底）。
3. 按配置编队、按站购买 buff，开始挑战。
4. 复用 ok-nte 官方战斗会话（`combat_once`）完成上下行线两场战斗；含刷怪寻路与超时兜底。
5. 通关后通过名牌 / 精灵 / 绿色图标远景信标 / 小地图粉气泡寻找乘务员，交互进入下一站。
6. 全程写 JSON 报告与证据截图，便于排查。

## 运行环境（硬性要求）

- ok-nte v1.5.9 或兼容版本，简体中文界面。
- **游戏必须全屏或无边框 2560×1440**。窗口化小窗会让官方战斗的血条 / Lv / 目标检测全部失效。
- 模板和 OCR 识别均按 2560×1440 标定，其他分辨率未适配。

## 配置

GUI 任务卡暴露的配置项包括：编队方式（仅 `keep` / `preset`）、上下行线预设队伍、购买 buff 的站与方案、最大站号、强制站号、允许覆盖已有成绩、单场战斗超时、每站重试次数、乘务员对话选择、仅识别模式等。旧版「寻路方式」下拉与未真正实现的 `by_name` 编队已移除。

建议值：`强制站号=0`（自动）、`允许覆盖已有成绩=False`、`乘务员对话选择=退出到路线图`。

## 安装

### 通过 GitHub 插件页安装

1. 在 ok-nte 打开「插件」管理页，选择「从 GitHub 添加」。
2. 输入仓库地址 `https://github.com/TAROLRO/ok-nte-railbeyond`。
3. 选择最新 Release 中的 `nte-railbeyond.okscript` 附件。
4. 重启 ok-nte，任务列表中出现「轨外之境·特别路线」任务卡。

### 本地安装

1. 下载 `dist/nte-railbeyond.okscript`。
2. 在插件管理页选择「从 ZIP 添加」，选中该文件。
3. 重启 ok-nte。

手动解压的目标目录（目录名必须等于 `file_name`）：

```text
data/apps/ok-nte/working/ok_import/nte-railbeyond/
```

目录内包含 `manifest.json`、`rail_beyond_task.py`、`rail_beyond_profile.json` 与 `assets/templates/*.png`。

## 打包

```bash
python build.py
```

产物：`dist/nte-railbeyond.okscript`。打包脚本只收录运行必需文件与文档，不包含测试、日志、截图、开发辅助文件。

## 说明

- 任务逻辑来自长期实跑迭代的 `rail_beyond_task.py`；全部屏幕相关数据（OCR 关键词、正则、分区、模板名、点击锚点、阈值）外置在 `rail_beyond_profile.json`。
- 插件版增加一处兼容适配：ok-script 会把 `ok_import/<插件ID>/assets/templates/` 的模板注册为 `<插件ID>/<模板名>`，因此任务在加载 profile 时自动为 `features`、`feature_anchors`、`conductor_detect.templates` 中的模板名加上 `nte-railbeyond/` 前缀。手动解压时**不要修改目录名**。
- 本插件只使用截图识别与键鼠输入，不读取游戏内存，不修改游戏文件。
- 使用第三方自动化工具可能带来账号风险，请自行评估。本插件不是游戏官方产品。
- 当前仍有少量未实测分支，如远景精灵下一帧复核、缓存跳变拒绝、首通收尾重进路线图等；遇到异常请以报告与日志为准。

## 许可

MIT。详见 `LICENSE`。
