# 发布到 GitHub

仓库：`https://github.com/TAROLRO/ok-nte-railbeyond`

## 首次发布

```bash
python build.py
python tools/validate_plugin.py
git init -b main
git config user.name "TAROLRO"
git config user.email "TAROLRO@users.noreply.github.com"
git add .
git commit -m "Initial release of rail-beyond plugin"
gh repo create TAROLRO/ok-nte-railbeyond --public --source=. --remote=origin --push
git tag v1.0.0
git push origin v1.0.0
gh release create v1.0.0 dist/nte-railbeyond.okscript \
  --title "v1.0.0" \
  --notes "ok-nte plugin for 轨外之境·特别路线 12-station challenge."
```

## 后续升级

1. 递增 `manifest.json` 的 `version`（必须严格高于已安装版本）。
2. 更新 `CHANGELOG.md`。
3. 重新 `python build.py` 并运行 `python tools/validate_plugin.py`。
4. 提交后创建新 tag 与 Release，上传新的 `dist/nte-railbeyond.okscript`。

当前 `manifest.json` 版本为 `1.1.1`；发布时把上面命令中的 `v1.0.0` 换成 `v1.1.1`。

ok-nte 的 GitHub 安装只扫描 Release 中上传的 `.zip` / `.okscript` 附件，不使用 GitHub 自动生成的源码包。
