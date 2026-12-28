# Colab 零浪费部署包：FLUX.1（生图）+ Wan 2.2（生视频）

本目录提供一套**先本地离线干跑自检、再按需连接 Colab GPU 运行**的开源生图/生视频部署工具，自动适配 **Colab L4 (24GB)** 与 **A100 (40GB / 80GB)** 双档显存，杜绝无准备开机浪费 Compute Units。

---

## 1. 本地 Antigravity IDE 接入 Colab（第 1、2 步零计费核验）

1. 在你电脑上的 **本地 Antigravity IDE** 中按 `Ctrl+Shift+X`（macOS：`Cmd+Shift+X`），搜索并安装 Google 官方插件 **`Google Colab`**（扩展 ID：`Google.colab`）。
2. 重启 / Reload Antigravity IDE，打开本目录下的 `colab_zero_waste_launcher.ipynb`。
3. 点击右上角 **Select Kernel → Colab** 触发本机 Google 账号授权；**先不要点启动/连接**，仅在底部状态栏或 [colab.research.google.com](https://colab.research.google.com/) 核验剩余 Compute Units 与可用显卡型号。

---

## 2. 预置开源模型与双档显存自动策略

| 键名 | 任务 | 官方开源仓库（Diffusers） | 协议 / 令牌 | L4 (24GB) 预设 | A100 (40G / 80G) 预设 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `flux1-schnell` | 生图 | `black-forest-labs/FLUX.1-schnell` | Apache-2.0（免令牌） | FP8 + CPU Offload，4 步，`1024×576` | 全速 BF16，4 步，`1280×720` / `1344×768` |
| `flux1-dev` | 生图 | `black-forest-labs/FLUX.1-dev` | 非商用（需 `HF_TOKEN`） | FP8 + CPU Offload，28 步 | 全速 BF16，30–35 步 |
| `wan2.2-ti2v-5b` | 文/图生视频 | `Wan-AI/Wan2.2-TI2V-5B-Diffusers` | Apache-2.0（免令牌） | FP8 + CPU Offload，24fps `1280×704` | BF16，24fps 121 帧 (5s) `1280×704` |
| `wan2.2-i2v-a14b` | 高精图生视频 | `Wan-AI/Wan2.2-I2V-A14B-Diffusers` | Apache-2.0（免令牌） | FP8 + Sequential Offload（较慢，L4 推荐 5B） | A100-40G: FP8+Offload / A100-80G: BF16 720p |

---

## 3. 本地离线自检与干跑（0 开机、0 计费）

在没有 GPU 的电脑或沙盒上直接执行：

```bash
# 1. 运行全套离线单元测试（含多线程并发下载 + Range 断点续传 + safetensors 文件头校验 + L4/A100 干跑）
python3 colab_deploy/test_local_offline.py

# 2. 预览并发下载计划与磁盘预算（不联网下载）
python3 colab_deploy/download_models.py --models flux1-schnell wan2.2-ti2v-5b --dry-run

# 3. 模拟 Colab L4 / A100-40G 离线查看自适应显存配置
python3 colab_deploy/self_check.py --simulate-gpu L4 --allow-missing
python3 colab_deploy/self_check.py --simulate-gpu A100-40G --allow-missing

# 4. 离线干跑生图与图生视频参数校验
python3 colab_deploy/run_generate.py --task image --simulate-gpu L4 --prompt "测试奶蛙第6幕" --output ./out.png --dry-run
```

---

## 4. 连上 Colab 后的极速一键流程

直接按顺序执行 `colab_zero_waste_launcher.ipynb` 的 Cell 0 → Cell 6：
- **Cell 0**：只查显卡型号与磁盘空间（若分到的不是 L4/A100 可立刻断开止损）。
- **Cell 1**：挂载 Google Drive，将 `MODELS_DIR` 指向 `/content/drive/MyDrive/ai_models_cache`（断连不重下）。
- **Cell 2–4**：安装依赖 → 8 线程并发断点续传下载 → 离线完整性校验（检测损坏的 `.safetensors` 与残留 `.incomplete`）。
- **Cell 5–6**：一键跑 FLUX.1 原画生成与 Wan 2.2 图生视频。
