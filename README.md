<div align="center">

<img src="https://raw.githubusercontent.com/sankuchuari/vocab-imageprep/main/assets/logo.png" width="200" height="200" alt="vocab-imageprep logo" />

# vocab-imageprep

**基于 Rust 构建的跨平台端到端文档曲面矫正、视觉扫描与 OCR 文字识别引擎库（`rlib`）**

整合 **UVDoc**（基于 ONNX Runtime 的文档几何矫正与曝光增强）与 **PP-OCRv6**（基于 RustO / RTen 的文本检测与识别），
支持通过统一的 `run_pipeline` 与 `OutputMode` 流水线按需导出 **高清扫描件（RGB / L8 PNG）**、**独立视觉元素图层** 与 **结构化 OCR 识别结果（`OcrResponse`）**，全链路纯内存字节流流转，支持桌面端与移动端多线程安全调用。

![Rust](https://img.shields.io/badge/Rust-1.85%2B-dea584?style=for-the-badge\&logo=rust\&logoColor=white)
![Platforms](https://img.shields.io/badge/Platform-macOS%20%C2%B7%20iOS%20%C2%B7%20Windows%20%C2%B7%20Linux%20%C2%B7%20Android-blue?style=for-the-badge\&logo=linux\&logoColor=white)
![Engine](https://img.shields.io/badge/Engine-UVDoc%20%2B%20PP--OCRv6-orange?style=for-the-badge)
![Memory](https://img.shields.io/badge/Memory-In--Process%20Zero--Copy-brightgreen?style=for-the-badge)
![Thread](https://img.shields.io/badge/Safety-Send%20%2B%20Sync%20Safe-8A2BE2?style=for-the-badge)
![License](https://img.shields.io/badge/License-BSD--3--Clause-yellow?style=for-the-badge)
[![Cross-platform CI](https://github.com/sankuchuari/vocab-imageprep/actions/workflows/cross-platform.yml/badge.svg)](https://github.com/sankuchuari/vocab-imageprep/actions/workflows/cross-platform.yml)

**全链路数据流**

![输入源](https://img.shields.io/badge/INPUT-Path%20%2F%20Bytes-2ea44f?style=for-the-badge)
![矫正](https://img.shields.io/badge/DOC-UVDoc%20边缘镜像防截断矫正-007ec6?style=for-the-badge)
![模式分流](https://img.shields.io/badge/MODE-ScanImage%20%7C%20ElementLayers%20%7C%20Ocr-e05d44?style=for-the-badge)
![统一输出](https://img.shields.io/badge/OUTPUT-PipelineOutput-6f42c1?style=for-the-badge)

</div>

---

## 目录

- [系统架构与全链路数据流](#-系统架构与全链路数据流)
- [核心特性](#-核心特性)
- [跨平台持续集成与回归测试](#-跨平台持续集成与回归测试)
- [快速上手](#-快速上手)
- [跨平台动态库环境部署说明](#-跨平台动态库环境部署说明onnx-runtime)
- [跨平台动态库放置与加载说明](#-跨平台动态库放置与加载说明)
- [Android 平台 TMPDIR 与模型缓存目录约束](#-android-平台-tmpdir-与模型缓存目录约束)
- [v4.0 架构演进与技术前瞻](#-v40-架构演进与技术前瞻)
- [生成本地文档站](#-生成本地文档站cargo-doc)
- [许可证](#-许可证)

---

## 🏗️ 系统架构与全链路数据流

```mermaid
flowchart LR
  subgraph Input["📥 输入层 (ImageInput)"]
    A1["ImageInput::Path / Bytes"]
    A2["OutputMode 模式控制"]
  end

  subgraph Queue["⚙️ 并发调度层 (InferenceQueue)"]
    B1["有界同步队列 (cap=32)"]
    B2["CancelToken 协作式取消"]
  end

  subgraph DocEngine["📐 DOC 曲面矫正引擎 (ONNX Runtime)"]
    C1["安全解码 & 抗解压炸弹校验"]
    C2["四边镜像外扩 & UVDoc 推理 (GPU 优先 / CPU 回退)"]
  end

  subgraph Branch["🔀 多模式后处理分流"]
    D1["ScanImage：高清 RGB / L8 PNG 编码"]
    D2["ElementLayers：连通域元素图层提取"]
    D3["Ocr：L8 灰度锐化 BMP → PP-OCRv6 识别"]
  end

  subgraph Output["📤 统一输出层 (PipelineOutput)"]
    E1["PipelineOutput::ScanImage"]
    E2["PipelineOutput::ElementLayers"]
    E3["PipelineOutput::Ocr(OcrResponse)"]
  end

  A1 & A2 --> B1
  B2 -. 随时中断 .-> B1
  B1 --> C1 --> C2
  C2 --> D1 --> E1
  C2 --> D2 --> E2
  C2 -- "零磁盘 I/O 内存直传" --> D3 --> E3
```

---

## 🎯 核心特性

|                                             徽章                                             | 特性                         | 说明                                                                                                                                                                                                                             |
|:--------------------------------------------------------------------------------------------:|------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
|  ![Zero-Dep](https://img.shields.io/badge/Zero--Dep-编译期内嵌-2ea44f?style=for-the-badge)   | **零外置权重依赖**           | 通过 `include_bytes!` 在编译期将 `uvdoc.onnx` 与 `ppocrv6` 模型/字典静态打入产物，运行时免拉取、免分发权重。                                                                                                                     |
|  ![Accelerate](https://img.shields.io/badge/HW--Accel-平滑回退-007ec6?style=for-the-badge)   | **跨平台硬件加速与平滑回退** | 自动挂载 CoreML（macOS / iOS）、DirectML / CUDA（Windows）、CUDA / ROCm（Linux 动态加载）、NNAPI / XNNPACK（Android）；任何驱动或加载异常均平滑回退至 CPU，绝不因加速失败而中断推理。                                            |
| ![Concurrency](https://img.shields.io/badge/Concurrency-有界队列-e05d44?style=for-the-badge) | **高并发与安全防护**         | 全局单例懒加载 + 细粒度互斥锁控制；内置图像解压炸弹（Decompression Bomb）分辨率与内存上限保护；提供有界后台异步推理队列（`InferenceQueue`）与协作式取消（`CancelToken`）。                                                       |
|       ![Export](https://img.shields.io/badge/Export-多模式-6f42c1?style=for-the-badge)       | **多模式标准结果导出**       | 通过统一的 `run_pipeline` 与 `PipelineOutput` 枚举按需导出高清扫描件（`ScanImage`）、独立视觉元素图层（`ElementLayers`）或零反序列化开销的结构化 `OcrResponse`（支持直接序列化为 JSON），适配纯 Rust 调用方与 FFI / 跨语言接口。 |

## 🧪 跨平台持续集成与回归测试

项目通过 GitHub Actions 在 Windows 与 macOS 环境执行自动化检查。每次向 `main` / `master` 分支推送代码或提交 Pull Request 时，工作流会运行：

- `cargo fmt --check`：检查 Rust 代码格式。
- `cargo test --all-targets`：运行所有目标的测试。
- `cargo test --doc`：运行文档中的 Rust 示例。
- 并发缓存回归测试：分别重复运行进程内并发写入与跨进程并发写入测试，以提高对偶发文件替换问题的检出能力。

### 本地运行检查

提交代码前，建议在项目根目录执行：

```bash
cargo fmt
cargo fmt --check
cargo test --all-targets
cargo test --doc
```

也可以单独重复执行模型缓存并发回归测试：

```bash
for i in {1..10}; do
    cargo test test_model_cache_concurrent_atomic_write
    cargo test test_model_cache_cross_process_concurrent_write
done
```

Windows PowerShell 用户可使用仓库根目录中的 `concurrent_regression_test.ps1`；macOS / Linux 用户可使用 `concurrent_regression_test.sh`。

CI 状态以页面顶部的 **Cross-platform CI** 徽章及 [GitHub Actions 工作流记录](https://github.com/sankuchuari/vocab-imageprep/actions/workflows/cross-platform.yml) 为准。

---

## ⚡ 实际推理性能基准

> **测试样本**：高分辨率双栏英语课本实拍图（含 36 个高频词条与多行中文释义），Release 模式（`--release`）端到端全链路实测（包含图像解码、UVDoc 文档曲面矫正、灰度锐化、PP-OCRv6 检测与识别）。

| 测试平台                                           |        推理后端        | 首次冷启动（含模型加载） | 稳态热推理（`warmup` 后） |  单页词条检出率   |
| :------------------------------------------------- | :--------------------: | :----------------------: | :-----------------------: | :---------------: |
| **macOS** (`aarch64-apple-darwin` · Apple Silicon) |     CoreML / RTen      |        `~5.13 s`         | **`~1.80 s`**（OCR 阶段） | `36 / 36`（100%） |
| **Windows** (`x86_64-pc-windows-msvc`)             | DirectML / CUDA / RTen |        `~5.28 s`         | **`~2.28 s`**（OCR 阶段） | `36 / 36`（100%） |

- **架构收益说明**：调用 `warmup()` 后，双引擎模型常驻内存单例，稳态请求自动命中无锁快路径，**彻底消除首次模型加载与动态库初始化开销**，后续单页端到端处理稳定在 **2 秒左右**。

---

## 🚀 快速上手

### 方式一 · 同步调用（`run_pipeline` 多模式统一入口）

> **建议**：在应用启动阶段的后台线程中先调用 `warmup()` 完成模型预热，消除首张图片的冷启动延迟。

```rust
use anyhow::Result;
use std::path::PathBuf;
use vocab_imageprep::{
  run_pipeline, warmup, ImageInput, OutputMode, PipelineOutput,
};

fn main() -> Result<()> {
  // 使用 Cargo 提供的项目根目录，避免 doctest 工作目录不同导致找不到图片。
  let sample_image =
          PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("sample_vocab.jpg");

  anyhow::ensure!(
        sample_image.is_file(),
        "测试图片不存在: {}",
        sample_image.display()
    );

  // 1. 并发预热双引擎。
  warmup()?;

  // 2. 方式 A：传入本地文件路径，获取结构化 OcrResponse。
  match run_pipeline(ImageInput::Path(sample_image.clone()), OutputMode::Ocr)? {
    PipelineOutput::Ocr(resp) => {
      println!("耗时: {} ms\n识别全文:\n{}", resp.elapsed_ms, resp.full_text);
    }
    _ => unreachable!(),
  }

  // 3. 方式 B：传入内存字节流，导出高清彩色扫描件 PNG。
  let img_bytes = std::fs::read(&sample_image)?;
  match run_pipeline(
    ImageInput::Bytes(img_bytes),
    OutputMode::ScanImage { is_color: true },
  )? {
    PipelineOutput::ScanImage { width, height, png_bytes, .. } => {
      println!("扫描件尺寸: {}x{}, PNG 字节数: {}", width, height, png_bytes.len());
    }
    _ => unreachable!(),
  }

  Ok(())
}
```

### 方式二 · 异步有界推理队列（适合移动端 / UI 线程）

通过 `InferenceQueue::global()` 提交任务，避免阻塞 UI 线程，并通过 `CancelToken` 支持随时取消排队或执行中的任务。

```rust
use anyhow::Result;
use std::path::PathBuf;
use std::sync::mpsc;
use std::time::Duration;
use vocab_imageprep::{
  ImageInput, InferenceQueue, OutputMode, PipelineOutput, ProcessStage,
  TaskObserver,
};

struct MyObserver {
  done_tx: mpsc::Sender<Result<PipelineOutput>>,
}

impl TaskObserver for MyObserver {
  fn on_progress(
    &mut self,
    task_id: u64,
    stage: ProcessStage,
    progress: f32,
  ) {
    println!(
      "[Task #{task_id}] 阶段: {stage:?} ({:.0}%)",
      progress * 100.0
    );
  }

  fn on_finished(
    &mut self,
    task_id: u64,
    result: Result<PipelineOutput>,
  ) {
    match &result {
      Ok(PipelineOutput::Ocr(resp)) => {
        println!("[Task #{task_id}] 完成，共 {} 个文本块", resp.blocks.len());
      }
      Ok(other) => println!("[Task #{task_id}] 完成: {other:?}"),
      Err(err) => eprintln!("[Task #{task_id}] 失败: {err:#}"),
    }
    let _ = self.done_tx.send(result);
  }
}

fn main() -> Result<()> {
  let sample_image =
          PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("sample_vocab.jpg");

  anyhow::ensure!(
        sample_image.is_file(),
        "测试图片不存在: {}",
        sample_image.display()
    );

  let img_bytes = std::fs::read(sample_image)?;
  let (done_tx, done_rx) = mpsc::channel();

  let (_task_id, _cancel_token) = InferenceQueue::global().submit(
    ImageInput::Bytes(img_bytes),
    OutputMode::Ocr,
    MyObserver { done_tx },
  )?;

  // 等待后台队列真正执行完毕并收到 on_finished 回调后再退出（Debug 模式下首次冷启动适当放宽超时）
  let outcome = done_rx
          .recv_timeout(Duration::from_secs(360))
          .map_err(|_| anyhow::anyhow!("等待推理完成超时"))??;

  assert!(matches!(outcome, PipelineOutput::Ocr(_)));
  Ok(())
}
```

---

## 🖥️ 跨平台动态库环境部署说明(ONNX Runtime)

本项目在运行时与交叉编译打包阶段依赖多架构 ONNX Runtime 原生动态库（Linux CPU / CUDA / ROCm 及 Android AAR）。仓库提供了零外部依赖（无需 Python/pip）的自动化并行部署脚本，内置国内镜像源加速（清华 TUNA / 阿里云）与官方源自动回退机制。

### 自动初始化（推荐）

首次调用初始化入口时，程序会自动检查 `environment/` 目录下的核心动态库是否齐全；若检测到缺失，将自动拉起对应平台的部署脚本完成并发下载与解压提取。

### 手动部署命令

如需在构建前预先拉取依赖，或强制重新下载覆盖本地缓存，可在项目根目录执行：

- **Windows (PowerShell):**
  ```powershell
  # 常规部署（跳过已存在的完整文件）
  .\setup_ort_environment.ps1

  # 强制清空并重新下载（支持 -UseOfficialOnly 强制直连官方源）
  .\setup_ort_environment.ps1 -ForceRedownload
  ```

* macOS / Linux (Bash):

```bash
chmod +x setup_ort_environment.sh

# 常规部署
./setup_ort_environment.sh

# 强制清空并重新下载（支持 --official-only 强制直连官方源）
./setup_ort_environment.sh --force-redownload

```

### 目录结构与产物校验

部署脚本执行完成后，会在项目根目录下生成以下归档结构并通过体积阈值自检：

```text
environment/
├── linux-x64-cpu/
│   ├── libonnxruntime.so
│   └── libonnxruntime_providers_shared.so
├── linux-x64-cuda/
│   ├── libonnxruntime.so
│   ├── libonnxruntime_providers_cuda.so
│   └── libonnxruntime_providers_shared.so
├── linux-x64-rocm/
│   ├── libonnxruntime.so
│   ├── libonnxruntime_providers_rocm.so
│   └── libonnxruntime_providers_shared.so
└── android-aar/
    └── jni/
        ├── arm64-v8a/libonnxruntime.so
        ├── armeabi-v7a/libonnxruntime.so
        ├── x86/libonnxruntime.so
        └── x86_64/libonnxruntime.so

```

---

## 🖥️ 跨平台动态库放置与加载说明

> **说明**：`OCR` 模块（RTen）为纯 Rust 编译，**无需外部动态库**；`DOC` 模块依赖 **ONNX Runtime**，各平台放置规则如下。

|                                                         目标平台                                                         |            加速后端            | 动态库放置位置与环境变量说明                                                                                                                                                                                                                                                                                                                    |
| :----------------------------------------------------------------------------------------------------------------------: | :----------------------------: | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
|              ![macOS](https://img.shields.io/badge/macOS%2F-iOS-000000?style=for-the-badge) **macOS / iOS**              |       CoreML（自动挂载）       | 随 `ort` 构建配置静态链接或打包进 App `Frameworks/` 目录，无需额外放置 `.dylib`。                                                                                                                                                                                                                                                               |
|            ![Windows](https://img.shields.io/badge/Windows-x64-0078D6?style=for-the-badge) **Windows (x64)**             |  DirectML / CUDA（自动挂载）   | 将 `onnxruntime.dll`（及 CUDA 依赖 DLL，若启用）放置在最终可执行文件（`.exe`）同级目录。                                                                                                                                                                                                                                                        |
| ![Linux](https://img.shields.io/badge/Linux-x64-FCC624?style=for-the-badge\&logo=linux\&logoColor=black) **Linux (x64)** |   动态加载 (`load-dynamic`)    | 仅信任以下**规范化绝对路径**（按优先级查找，禁止从当前工作目录加载）：<br>1. 环境变量 `ORT_DYLIB_PATH` 指定的完整路径； <br>2. 可执行文件同级目录下的 `./libonnxruntime.so`； <br>3. 开发期项目根目录 `environment/linux-x64-{cuda\|rocm\|cpu}/libonnxruntime.so`； 4. 系统标准目录 `/usr/local/lib`、`/usr/lib`、`/usr/lib/x86_64-linux-gnu`。 |
|  ![Android](https://img.shields.io/badge/Android-3DDC84?style=for-the-badge\&logo=android\&logoColor=black) **Android**  | 动态加载 (`libonnxruntime.so`) | 将对应 ABI（`arm64-v8a` / `armeabi-v7a` / `x86_64`）的 `libonnxruntime.so` 放入 `jniLibs/<ABI>/` 目录随 APK/AAR 打包；或通过 `ORT_DYLIB_PATH` 指定完整路径。                                                                                                                                                                                    |

### ⚙️ 可选运行时环境变量

| 环境变量              | 作用                                    | 取值                                                                      |
| --------------------- | --------------------------------------- | ------------------------------------------------------------------------- |
| `UVDOC_INTRA_THREADS` | 覆盖 ONNX 单算子内部线程数              | 合法范围 `1..=64`；默认桌面端为物理核心数一半钳制在 `2..=6`，移动端为 `4` |
| `UVDOC_DISABLE_GPU`   | 强制跳过 GPU EP 挂载，直接使用 CPU 推理 | 设为 `1` / `true` / `yes` / `on` 时生效                                   |

---

## 📱 Android 平台 `TMPDIR` 与模型缓存目录约束

`OCR` 引擎在首次初始化时，需要将编译期内嵌的模型权重与字典文件原子释放到本地文件系统，供底层推理器加载。

> **注意**：在 **Android 沙盒环境**中，默认系统临时目录（`/data/local/tmp`）通常对普通应用**无写入权限**。请务必在首次调用 `warmup()` 或任何识别接口之前，使用以下**任一方式**将缓存重定向至应用私有目录（推荐 `codeCacheDir` 或 `cacheDir`）。

### 方式一 · 调用 Rust 导出接口显式设置（推荐）

在 JNI 初始化阶段调用 `vocab_imageprep::set_model_cache_dir`，传入 `context.getCodeCacheDir().getAbsolutePath()`。

### 方式二 · 在加载 `.so` 前通过 `Os.setenv` 设置 `TMPDIR`

若不修改 Rust 侧胶水接口，可在 `Application.onCreate()` 加载原生库之前设置环境变量：

```kotlin
import android.app.Application
import android.system.Os

class MainApplication : Application() {
    override fun onCreate() {
        super.onCreate()
        // 必须在 System.loadLibrary(...) 及任何推理调用之前执行
        Os.setenv("TMPDIR", codeCacheDir.absolutePath, true)
    }
}
```

> **缓存隔离说明**：库内部会自动在指定目录下创建版本及用户隔离目录（Unix/Android 下按 crate 版本号与进程 POSIX 有效 UID 隔离为 `vocab_imageprep_models_v{版本号}_u{UID}` 形式的独立目录并收紧目录权限为 0700、缓存文件权限为 0600），通过 64 位 FNV-1a 内容指纹校验完整性，并使用独占临时文件（create_new(true)）配合跨平台原子替换（Unix rename / Windows 会话级命名互斥锁 + MoveFileExW 覆盖）保证发版升级与多进程并发初始化安全。

---

## 📚 生成本地文档站（`cargo doc`）

在项目根目录执行以下命令生成完整的 API 文档并自动在浏览器中打开：

```bash
cargo doc --no-deps --document-private-items --open
```

- 生成的静态 HTML 文档站位于 `target/doc/vocab_imageprep/index.html`，可直接部署至 GitHub Pages 或静态文件服务器。
---
## 🔮 v4.0 架构演进与技术前瞻

### 核心定位与严格的项目边界

从 `v4.0` 起，`vocab-imageprep` 将进一步巩固“纯图像前处理与视觉特征提取标准中间层（`rlib`）”的克制定位——仅聚焦于将实拍图像净化并拆解为标准化的基础视觉与版面原料，**坚决不在库内引入重量级办公文档生成或复杂业务渲染依赖**。

| **边界维度**        | **项目内核心职责（只提供标准中间接口）**                                                                            | **明确剥离到外部**                                                                |
| ------------------- | ------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------- |
| 1. 几何与视觉净化   | • 安全解码、防解压炸弹与 UVDoc 曲面矫正 • 输出高保真扫描图像（彩色 RGB / 单通道 L8 灰度）                           | • 不内置多页 PDF 合并、打印排版或 UI 渲染管线                                     |
| 2. 独立视觉元素提取 | • 文本行检测与 OCR 字符识别 • 白底手绘/平面构成图的自适应去底与连通域元素提取（输出独立元素裁剪框 + RGBA 图层数据） | • 不内置 .psd / .docx / .xlsx / .pptx / .apkg 等具体文件格式的二进制或 XML 封装器 |
| 3. 标准数据契约输出 | • 仅输出与业务完全解耦的纯 Rust 结构体、原始像素缓冲与标准 JSON                                                     | • 不耦合背单词复习算法、作业批改规则或文件系统归档命名逻辑                        |

### 三大标准化数据输出接口（`OutputMode` / `PipelineOutput`）

在复用现有 `ImageInput`、硬件加速矩阵与 `InferenceQueue` 有界异步调度底座的前提下，`v4.0` 通过统一的 `OutputMode` 调度三个正交的标准数据出口（`PipelineOutput`），供下游上层应用或格式插件自由组装：

1. **高清视觉扫描接口（`PipelineOutput::ScanImage` · 已落地）**
  - 结合推理前边缘镜像外扩防截断技术，保留 UVDoc 矫正后的全分辨率彩色（RGB）或高精细度黑白（L8）无损 PNG 字节流，满足设计手稿、色彩构成作业与高清电子存档的图像获取需求。
2. **独立元素图层提取接口（`PipelineOutput::ElementLayers` · 开发中）**
  - 针对白底线稿、手绘草图与平面构成素材，提供自适应纸底去背景与连通域边界提取，直接输出每个独立图形的紧凑包围盒坐标与带透明通道（RGBA）的像素切片，方便下游无缝封装为 `.psd` 分层文档或 `.svg` 矢量素材。
3. **结构化版面与语义中间表示（`PipelineOutput::Ocr` / `OcrResponse`）**
  - 在现有 `OcrResponse` 文本框坐标与全文识别结果基础上，持续扩展段落层级与版面拓扑关系输出，作为下游构建 `.docx`、`.xlsx`、`.md` 或 Anki 单词卡的唯一标准事实来源（Single Source of Truth）。
---

## 📄 许可证

本项目基于 BSD-3-Clause 开源，详见 [LICENSE](LICENSE)。

```text
BSD 3-Clause License

Copyright (c) 2026, sankuchuari

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

内嵌的 `ppocrv6_*` 权重遵循 PaddleOCR 的 Apache-2.0 协议；

内嵌的 `uvdoc.onnx` 权重遵循 UVDoc 原项目许可协议（非商业/研究用途，商业使用需另行联系原作者授权）。

<div align="center">

![Built with Rust](https://img.shields.io/badge/Built%20with-dea584?style=for-the-badge\&logo=rust\&logoColor=white)
 
Made with Rust & ONNX Runtime

</div>
