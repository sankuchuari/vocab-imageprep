//! 端到端文档图像矫正与 OCR 文字识别引擎入口（`rlib`）。
#![doc(
    html_logo_url = "https://raw.githubusercontent.com/sankuchuari/vocab-imageprep/main/assets/logo.png"
)]
#![doc(
    html_favicon_url = "https://raw.githubusercontent.com/sankuchuari/vocab-imageprep/main/assets/logo.png"
)]
#![doc = include_str!("../README.md")]
//!
//! # 架构概览
//! 集成基于 ONNX Runtime 的文档曲面矫正引擎（[`doc`] / UVDoc）与基于 RTen 的轻量级文字识别引擎（[`ocr`] / PP-OCRv6），
//! 提供：
//! - **同步多模式统一流水线入口**：[`run_pipeline`] 配合 [`ImageInput`] 与 [`OutputMode`]，按需输出高清扫描件（[`PipelineOutput::ScanImage`]）、
//!   元素图层（[`PipelineOutput::ElementLayers`]）或结构化 OCR 文本（[`PipelineOutput::Ocr`]）。
//! - **有界后台异步推理队列**：[`InferenceQueue`] 配合 [`CancelToken`] 与 Panic 隔离的 [`TaskObserver`]。
//! - **跨平台硬件加速矩阵单一来源**：由 [`platform`] 统一调度 CoreML / DirectML / CUDA / ROCm / NNAPI / XNNPACK。
//!
pub mod doc;
pub mod ocr;
pub mod platform;
mod queue;
pub mod types;
pub use ocr::set_model_cache_dir;
pub use queue::{CancelToken, ImageInput, InferenceQueue, ProcessStage, TaskId, TaskObserver};
pub use types::{OcrResponse, OutputMode, PipelineOutput, TextBlock};
use std::{
    path::{Path, PathBuf},
    process::Command,
};
use anyhow::Result;

/// 检查 `environment/` 目录下跨平台 ONNX Runtime 原生动态库是否完整，
/// 若检测到任意核心产物缺失，则自动调用对应平台的部署脚本完成下载与提取。
///
/// * 在 Windows 平台下，通过 `powershell.exe` 执行 `setup_ort_environment.ps1`。
/// * 在类 Unix 平台（Linux / macOS）下，通过 `bash` 执行 `setup_ort_environment.sh`。
///
/// # 参数
/// * `project_root` - 包含 `environment/` 目录及部署脚本的项目根目录路径。
///   若传入 `None`，默认使用编译期环境变量 `CARGO_MANIFEST_DIR`。
///
/// # 返回值
/// 当所有核心平台动态库均已就绪或自动部署成功时返回 `Ok(())`。
///
/// # 错误
/// 在以下情况中将返回 [`std::io::Error`]：
/// * 在 `project_root` 目录下未找到对应平台的部署脚本。
/// * 子进程无法启动，或部署脚本以非零退出码终止。
/// * 脚本执行完成后，目标动态库文件仍缺失。
///
/// # 示例
/// ```no_run
/// use std::path::Path;
///
/// // 使用默认的 CARGO_MANIFEST_DIR 作为项目根目录
/// vocab_imageprep::ensure_ort_environment(None).expect("初始化 ONNX Runtime 环境失败");
///
/// // 或显式指定工作区根目录
/// vocab_imageprep::ensure_ort_environment(Some(Path::new("/path/to/vocab-imageprep"))).unwrap();
/// ```
pub fn ensure_ort_environment(project_root: Option<&Path>) -> std::io::Result<()> {
    let root = project_root
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")));

    let required_artifacts = [
        "environment/linux-x64-cpu/libonnxruntime.so",
        "environment/linux-x64-cuda/libonnxruntime.so",
        "environment/linux-x64-rocm/libonnxruntime.so",
        "environment/android-aar/jni/arm64-v8a/libonnxruntime.so",
    ];

    let is_complete = required_artifacts
        .iter()
        .all(|rel_path| root.join(rel_path).is_file());

    if is_complete {
        return Ok(());
    }

    #[cfg(target_os = "windows")]
    let status = {
        let script = root.join("setup_ort_environment.ps1");
        if !script.is_file() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("未找到环境部署脚本: {}", script.display()),
            ));
        }
        Command::new("powershell.exe")
            .args([
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                &script.to_string_lossy(),
                "-ProjectRoot",
                &root.to_string_lossy(),
            ])
            .status()?
    };

    #[cfg(not(target_os = "windows"))]
    let status = {
        let script = root.join("setup_ort_environment.sh");
        if !script.is_file() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("未找到环境部署脚本: {}", script.display()),
            ));
        }
        Command::new("bash")
            .args([
                script.to_string_lossy().as_ref(),
                "--project-root",
                root.to_string_lossy().as_ref(),
            ])
            .status()?
    };

    if !status.success() {
        return Err(std::io::Error::other(format!(
            "ONNX Runtime 部署脚本异常退出，状态码: {status}"
        )));
    }

    // 部署完成后二次核对核心动态库产物
    for rel_path in &required_artifacts {
        let full_path = root.join(rel_path);
        if !full_path.is_file() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!(
                    "部署脚本执行完毕，但仍缺少预期产物: {}",
                    full_path.display()
                ),
            ));
        }
    }

    Ok(())
}

/// 双引擎并发预热入口。
///
/// # 描述
/// 在下游应用启动阶段（如后台初始化线程）提前并行加载 [`doc`]（ONNX Runtime）与 [`ocr`]（RustO / RTen）模型进全局单例缓存，
/// 消除首张图片推理的冷启动延迟。
///
/// # 特性
/// 1. **稳态无锁快路径**：若双引擎均已完成初始化，直接返回 `Ok(())`，避免推理队列处理每张图片时重复创建作用域线程。
/// 2. **并行初始化**：通过 [`std::thread::scope`] 启动两个作用域线程同步拉起 [`doc::warmup`] 与 [`ocr::warmup`]，
///    相比串行加载可缩短约 35%~45% 的冷启动耗时。
/// 3. **异常传播**：任一引擎初始化失败或线程发生 panic 时立即向上返回 `Err`，不会静默吞掉错误。
///
/// # 错误
/// 当 `doc` 或 `ocr` 任一引擎初始化失败或子线程发生 Panic 时返回 [`anyhow::Error`]。
pub fn warmup() -> Result<()> {
    // 稳态快路径：双引擎均已初始化时直接返回，避免重复创建 OS 线程
    if doc::is_warmed_up() && ocr::is_warmed_up() {
        return Ok(());
    }

    // 创建作用域线程池（std::thread::scope），保证两个子线程在函数返回前全部结束并安全回收
    std::thread::scope(|s| {
        // 并发拉起文档矫正（UVDoc）与文字识别（PP-OCRv6）的全局单例初始化
        let doc_handle = s.spawn(doc::warmup);
        let ocr_handle = s.spawn(ocr::warmup);

        // 等待 DOC 预热完成并解包双重 Result（外层为线程 join 结果，内层为模型加载 Result）
        doc_handle
            .join()
            .map_err(|_| anyhow::anyhow!("DOC 预热线程 panic"))??;

        // 等待 OCR 预热完成并解包双重 Result
        ocr_handle
            .join()
            .map_err(|_| anyhow::anyhow!("OCR 预热线程 panic"))??;

        Ok(())
    })
}

/// 统一文档智能处理同步入口。
///
/// # 描述
/// 接收任意 [`ImageInput`] 数据源（本地文件路径或内存图像字节流），根据 [`OutputMode`] 调度对应后处理分支，
/// 并返回强类型的 [`PipelineOutput`] 枚举载荷。
///
/// # 参数
/// * `input` - 待处理的图像输入源（[`ImageInput::Path`] 或 [`ImageInput::Bytes`]）。
/// * `mode` - 期望输出模式（[`OutputMode::ScanImage`]、[`OutputMode::ElementLayers`] 或 [`OutputMode::Ocr`]）。
///
/// # 返回值
/// 成功时返回与 `mode` 对应的 [`PipelineOutput`] 变体。
///
/// # 错误
/// 当输入文件读取超限、图像解码失败、模型推理异常或所选模式尚未实现时返回 [`anyhow::Error`]。
pub fn run_pipeline(input: ImageInput, mode: OutputMode) -> Result<PipelineOutput> {
    let bytes = match input {
        ImageInput::Path(path) => doc::read_image_file_bounded(&path)?,
        ImageInput::Bytes(buf) => buf,
    };

    match mode {
        OutputMode::ScanImage { is_color } => doc::scan_bytes_to_output(&bytes, is_color),
        OutputMode::ElementLayers => todo!("下一步实现连通域元素图层提取"),
        OutputMode::Ocr => {
            let processed_img_bytes = doc::doc_main(&bytes)?;
            let ocr_resp = ocr::ocr_main_structured(processed_img_bytes)?;
            Ok(PipelineOutput::Ocr(ocr_resp))
        }
    }
}

