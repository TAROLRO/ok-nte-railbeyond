# 变更记录

## 1.0.0 (2026-11-28)

- 首次发布：将实跑验证过的 `rail_beyond_task.py`（12 站主流程）包装为 ok-nte 插件。
- 内置 `rail_beyond_profile.json` 与 37 张识别模板（剔除两张未被引用的旧印章模板，避免 ok-script 拒绝同名特征），安装后不依赖宿主 `ok_tasks/` 中的旧安装。
- 增加插件命名空间适配：ok-script 将插件模板注册为 `<插件ID>/<模板名>`，任务加载 profile 时自动为模板名加前缀。
- 包含 GitHub Release 安装与本地 ZIP 安装说明。
