# GitHub 源码发布、SEO 门面配置与爆款推广指南

本仓库只发布代码、笔记本、校对文本和文档，不包含任何个人录音、模型权重或第三方安装程序。

---

## 一、发版前本地核验清单

在仓库根目录执行以下检查：

1. 重新生成并校验 Colab 笔记本（无执行输出、无口令/隧道残留）：
   ```powershell
   python colab/build_colab_notebook.py
   ```
2. 运行全链路离线自动化测试：
   ```powershell
   python -m pytest -v
   ```
3. 检查 Git 暂存区与隐私边界：
   ```powershell
   git status --short
   git diff --cached --check
   git diff --cached --stat
   ```
4. 推送至 GitHub：
   ```powershell
   git push origin main
   ```

---

## 二、GitHub 仓库门面一键配置（直接复制粘贴）

推送代码后，打开仓库主页 → **Settings** 和右侧 **About (齿轮图标)**，按下面直接粘贴即可最大化搜索流量与 Star 转化率：

### 1. 仓库改名（可选但强烈推荐，GitHub 自动 301 跳转旧链接）
- 推荐名：`GPT-SoVITS-Live-VoiceChanger`（或 `AnyVoice-Live`）
- *若改了仓库名，记得在 `README.md` 和 `colab/build_colab_notebook.py` 中将 `cks-gptsovits-voice` 替换为新仓库名，重新运行 `python colab/build_colab_notebook.py` 并提交。*

### 2. About → Description（中英双语高转化简介）
```text
🎙️ 扔进一段 MP3，10 分钟免费 Colab 炼出任意人物「实时 AI 变声器」！不止换音色，连口音/方言味一起克隆｜支持微信/游戏开麦、手机/网吧浏览器直连、零显卡可玩 | Real-time AI Voice & Accent Changer (SenseVoice + GPT-SoVITS v2ProPlus)
```

### 3. About → Topics（20 个高搜标签，全选替换）
```text
voice-changer, voice-cloning, realtime-voice-changer, gpt-sovits, sensevoice, ai-voice, tts, voice-conversion, accent-conversion, google-colab, virtual-microphone, wechat, gaming, discord, speech-synthesis, fastapi, windows, python, rvc-alternative, chinese-tts
```

### 4. 首屏加一个 15 秒有声实录视频（Star 转化率翻 5 倍！）
- 用 OBS 录一段 15~30 秒带声音的 **`.mp4`**（普通话开麦 → 实时变身目标口音/方言，切一眼桌面端或手机网页端界面）。
- 在 GitHub 网页端点击 `README.md` 右上角铅笔编辑图标，**直接把 `.mp4` 拖进编辑框顶部「一句话看懂它能干嘛」上方**，GitHub 会自动永久托管并生成带声音的原生视频播放器！

---

## 三、站外引流与爆款分发模板

> ⚠️ **平台合规提醒**：在 B 站、抖音、小红书宣传时，**切勿使用敏感历史人物作为视频封面或主打噱头**（极易限流或下架）。推荐用**自己或朋友录的 5 分钟方言 / 二次元角色腔 / 夸张播音腔**录制开黑或微信整活演示，效果更炸且 100% 安全！

- **B 站 / 抖音 / 小红书标题**：
  - 《抛弃 RVC！我开源了“连口音都能克隆”的实时 AI 变声器：传个 MP3 十分钟搞定，0 显卡进游戏/微信开麦！》
  - 《全网免费开源！白嫖谷歌显卡 10 分钟练出任意声音的实时变声器，普通话秒变地道方言，手机浏览器直接玩》
- **V2EX（分享创造）/ 掘金 / 知乎标题**：
  - 《为什么我抛弃 RVC？开源了一套 SenseVoice + GPT-SoVITS 准实时变声框架：传个 MP3 十分钟炼丹，音色+口音全克隆，支持微信/游戏双路虚拟麦》
- **开源精选榜单投稿（免费高质量 Star 池）**：
  - HelloGitHub：`https://github.com/521xueweihan/HelloGitHub/issues`
  - 阮一峰《科技爱好者周刊》：`https://github.com/ruanyf/weekly/issues`
  - Reddit：`r/LocalLLaMA` / `r/opensource`（附 15 秒英文字幕对比视频）
