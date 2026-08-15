# Chatterbox TTS 中文 GUI（本分支）

本分支在 [Resemble AI 的 Chatterbox](https://github.com/resemble-ai/chatterbox) 多语言语音合成（TTS）模型基础上，增加了一个面向中文用户的**图形界面（GUI）**，并扩展了**输出到虚拟麦克风（QQ 通话等）**等实用功能。

> 当前分支为 `feature`，版本 `0.1.7`，属于开发中的预发布版本（尚无正式 release / tag）。

## 与上游项目的关系

- 上游：[resemble-ai/chatterbox](https://github.com/resemble-ai/chatterbox)，提供 Chatterbox Multilingual V3 / Turbo / Nano 等模型。
- 本分支：保留上游模型能力，在其上新增了 GUI、设备检测、一键环境安装、麦克风输出等面向实际使用的功能。
- 模型的使用说明、支持的 23+ 种语言、模型动物园（Model Zoo）、引用方式等，请参考上游仓库 README。
- 许可：上游采用 MIT License，本分支同样遵循 MIT License（详见下文「许可证」章节）。

## 主要特性

- **中文图形界面**：基于 Tkinter，全部交互文案已本地化为中文。
- **文本合成**：输入文本一键合成，历史记录实时显示。
- **CFG 权重调节**：滑杆与数值输入框双向同步，可直接输入 `0.0`～`1.0` 的精确值。
- **音频文件保留策略**：可勾选「保留音频文件」；不勾选时作为临时文件，在麦克风播放完成后自动删除。
- **输出到虚拟麦克风**：将合成语音路由到 VoiceMeeter 虚拟输入，供 QQ 通话等应用使用。
- **VoiceMeeter 自动识别与连接**：自动探测安装路径、运行状态，支持 basic / banana / potato 各版本。
- **硬件检测**：自动识别 NVIDIA GPU、CUDA 版本与驱动。
- **一键环境安装**：`setup.bat` 自动检测 GPU/CUDA、测试镜像，并一次性安装 CUDA 版 PyTorch（含匹配的 torchvision）、chatterbox 全部依赖与模型权重。
- **设备切换**：CPU / GPU 切换，含确认与忙状态保护。
- **性能优化**：T3 模型 float16 加载、降低 CFM 采样步数、根据文本长度动态设置 `max_new_tokens`。
- **日志系统**：关键节点日志输出到控制台与文件，便于排查问题。

## 环境要求

- Python 3.10 及以上
- Windows（麦克风输出功能依赖 VoiceMeeter，仅支持 Windows）
- [VoiceMeeter](https://vb-audio.com/Voicemeeter/)（可选，用于 QQ 通话等麦克风输出）

## 安装

推荐使用一键安装脚本（Windows）：

```shell
setup.bat
```

该脚本会完成以下全部工作：

1. 在项目内创建独立虚拟环境 `.venv`；
2. 检测 GPU 与 CUDA 驱动，自动选择匹配的 PyTorch CUDA 版本（无 GPU 则使用 CPU 版）；
3. 测试镜像速度并选择最快镜像；
4. 安装 CUDA 版 PyTorch（torch / torchaudio / torchvision 版本自动匹配）；
5. 安装 chatterbox 全部依赖（含麦克风输出依赖 `[mic]`）；
6. 预下载模型权重到项目目录，使 GUI 首次启动即可合成。

> 所有下载内容（依赖、缓存、模型）都保存在项目目录下，方便迁移与卸载。
>
> 调试模式：`setup.bat /debug`（等价于设置 `KEY2VOICE_DEBUG=1`，输出详细日志）。

如不使用一键脚本，也可手动安装：

```shell
pip install -e .[mic]
```

> GUI 采用懒加载方式，即使依赖尚未安装也能快速启动，并在界面中提示运行 `setup.bat`。

## 快速开始

先完成安装（首次）：

```shell
setup.bat
```

然后启动图形界面：

```shell
run.bat
```

启动后依次操作即可：

1. 在「输入文本」框中输入中文文本；
2. 可选：通过滑杆或数值输入框调节 CFG 权重；
3. 可选：勾选或取消「保留音频文件」；
4. 点击「发送」开始合成，完成后在「历史记录」中查看结果。

## GUI 功能说明

| 控件 / 按钮 | 说明 |
| --- | --- |
| 检测配置 | 检测硬件环境，并在历史记录中输出检测报告 |
| 设备 | 选择 `cpu` 或 `cuda`（切换会重新加载模型） |
| 麦克风输出 | 开启/关闭将合成语音路由到虚拟麦克风 |
| CFG 权重 | 滑杆 + 数值输入框，双向同步，范围 `0.0`～`1.0` |
| 保留音频文件 | 勾选则保存合成音频，取消则作为临时文件播放后删除 |
| 发送 | 开始合成当前输入文本 |

## 音频文件保留策略

- **勾选「保留音频文件」**（默认）：合成结果保存到 `temp_audio/` 目录。
- **取消勾选**：合成结果作为临时文件：
  - 若开启了「麦克风输出」，在**播放完成后**自动删除；
  - 若未开启麦克风输出，合成完成后立即删除；
  - 播放失败时也会立即删除。

## 麦克风输出（QQ 通话）

使用前需安装并运行 [VoiceMeeter](https://vb-audio.com/Voicemeeter/)。

操作步骤：

1. 安装 VoiceMeeter，并确保其正在运行；
2. 在 GUI 中点击「麦克风输出」，程序会自动识别并连接 VoiceMeeter；
3. 在 QQ 中将麦克风设备设置为 `VoiceMeeter Out B1`；
4. 合成语音时，音频会路由到该虚拟麦克风，QQ 即可收听到。

> 若 VoiceMeeter 未安装或未运行，程序会给出中文提示。

## 测试

运行单元测试：

```shell
python -m unittest test_cfg_weight test_dynamic_max_tokens test_qq_call_output
```

测试覆盖内容：

- `test_cfg_weight.py`：CFG 权重滑杆 / 数值输入 / 边界值与文本长度；
- `test_dynamic_max_tokens.py`：根据输入文本长度动态设置 `max_new_tokens`；
- `test_qq_call_output.py`：虚拟麦克风播放、VoiceMeeter 路由、音频文件保留策略。

## 项目结构

```text
chatterbox/
├── gui_app.py                  # 主程序：中文图形界面
├── setup.bat                   # 一键安装脚本（创建 .venv 并调用 setup_env.py）
├── run.bat                     # 启动脚本（使用 .venv 运行 GUI，支持 /debug）
├── setup_env.py                # 一键安装后端（硬件检测、镜像、依赖、模型下载）
├── portable_env.py             # 便携化重定向（缓存/下载目录，debug 接口）
├── app_utils.py                # 依赖检测（懒加载）
├── hw_detect.py                # 硬件检测（GPU / CUDA）
├── env_config.py               # 环境配置（镜像测速、pip 安装命令）
├── logger_config.py            # 日志系统
├── mic_player.py               # 播放音频到虚拟麦克风
├── audio_router.py             # VoiceMeeter 路由与快照
├── temp_audio/                 # 合成音频输出目录
├── src/chatterbox/             # 上游模型代码
├── test_cfg_weight.py          # CFG 权重相关测试
├── test_dynamic_max_tokens.py  # 动态 max_new_tokens 测试
└── test_qq_call_output.py      # 麦克风输出 / 音频保留策略测试
```

## 许可证

本项目是 [resemble-ai/chatterbox](https://github.com/resemble-ai/chatterbox) 的衍生作品，遵循 **MIT License**：

- **上游代码**（`src/chatterbox/` 等）：版权归 Resemble AI 所有（© 2025 Resemble AI），依据 MIT License 授权。
- **本分支新增代码**（中文 GUI、麦克风输出、便携化环境安装等）：同样遵循 MIT License。

完整许可条款见 [LICENSE](LICENSE)。

## 致谢

本项目的模型与部分实现借鉴 / 参考了以下优秀项目：

- [resemble-ai/chatterbox](https://github.com/resemble-ai/chatterbox) — Chatterbox TTS 模型（上游）
- [CosyVoice](https://github.com/FunAudioLLM/CosyVoice)
- [Real-Time-Voice-Cloning](https://github.com/CorentinJ/Real-Time-Voice-Cloning)
- [HiFT-GAN](https://github.com/yl4579/HiFTNet)
- [Llama 3](https://github.com/meta-llama/llama3)
- [S3Tokenizer](https://github.com/xingchensong/S3Tokenizer)

## 水印与负责任使用

本项目合成的音频由上游模型生成，包含 Resemble AI 的 Perth（Perceptual Threshold）不可察觉神经水印，可用于溯源。请勿将本工具用于任何违法、侵权或不道德的用途。

## 引用

若使用了本项目的模型能力，请引用上游 Chatterbox 项目：

```bibtex
@misc{chatterboxtts2025,
  author = {{Resemble AI}},
  title = {{Chatterbox-TTS}},
  year = {2025},
  howpublished = {\url{https://github.com/resemble-ai/chatterbox}},
  note = {GitHub repository}
}
```
