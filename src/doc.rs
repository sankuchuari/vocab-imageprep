//! 文档几何矫正、曝光增强与单通道灰度无压缩 BMP 编码模块（基于 UVDoc ONNX 模型）。
//!
//! # 核心特性
//! - **编译期内置模型**：通过 `include_bytes!` 将 `uvdoc.onnx` 静态打入二进制产物，运行时无需外置权重文件。
//! - **多平台硬件加速与平滑回退**：通过 [`crate::platform`] 自动挂载 CoreML（macOS / iOS）、DirectML / CUDA（Windows）、
//!   CUDA / ROCm（Linux 动态加载）、NNAPI / XNNPACK（Android），任何挂载或推理异常均平滑回退至 CPU。
//! - **纵深输入与张量防御**：集成有界文件流读取（[`read_bounded`]）、三层图像解码解压炸弹防护（[`decode_image_safely`]），
//!   以及全通道输出张量有限性校验（[`postprocess_to_gray`]）。
//! - **内存与算力极致优化**：ONNX 输出张量直接合并反归一化、BT.601 灰度化与曝光/对比度 LUT 映射，
//!   跳过三通道 `RgbImage` 分配与二次全图遍历，并直接消费张量切片避免输出缓冲拷贝。

use std::{
    fs,
    io::{Cursor, Read},
    path::Path,
    sync::OnceLock,
};

use anyhow::{Context, Result, anyhow, bail};
use image::{codecs::bmp::BmpEncoder, imageops::{self, FilterType}, ColorType, GrayImage, ImageEncoder, ImageReader, Limits, RgbImage};
use image::codecs::png::PngEncoder;
use ort::{
    environment::Environment,
    inputs,
    session::{Session, builder::GraphOptimizationLevel},
    value::Tensor,
};
use parking_lot::Mutex;
use crate::PipelineOutput;

/// 推理前边缘镜像外扩比例（占原图短边的 4%，防止贴边文档在网格采样时被硬截断）。
const EDGE_PAD_RATIO: f32 = 0.04;
/// 推理前边缘镜像外扩的最小像素宽度下限。
const EDGE_PAD_MIN_PX: u32 = 24;
/// 推理前边缘镜像外扩的最大像素宽度上限。
const EDGE_PAD_MAX_PX: u32 = 96;

/// 编译期静态嵌入的 UVDoc 文档矫正模型权重字节流。
const UVDOC_MODEL_BYTES: &[u8] = include_bytes!("../models/uvdoc.onnx");

/// 模型推理输入长边下限（过小图像将等比放大至此下限以保证矫正细节）。
const MIN_LONG_SIDE: u32 = 960;
/// 模型推理输入长边上限（过大图像将等比缩小至此上限以控制显存与推理耗时）。
const MAX_LONG_SIDE: u32 = 1440;
/// 神经网络下采样/上采样特征图对齐步长。
const NETWORK_STRIDE: u32 = 8;
/// 最终输出图像默认长边上限（低压缩密度或低对比度图像回退值）。
const OUTPUT_MAX_LONG_SIDE: u32 = 896;

/// 单张输入图片最大允许压缩体积（32 MB，防止超大载荷耗尽内存）。
const MAX_INPUT_IMAGE_BYTES: usize = 32 * 1024 * 1024;
/// 解码阶段允许的最大单边像素上限（防止恶意高分辨率图片引发解压炸弹 OOM）。
const MAX_DECODE_DIMENSION: u32 = 8192;
/// 解码阶段允许的最大像素缓冲区分配上限（256 MB）。
const MAX_DECODE_ALLOC_BYTES: u64 = 256 * 1024 * 1024;
/// 解码阶段允许的最大总像素数上限（3200 万像素，形成体积与像素双阈值纵深防御）。
const MAX_DECODE_TOTAL_PIXELS: u64 = 32_000_000;

/// 全局单例缓存：ONNX Runtime Environment（单进程严格只允许构建一次）。
static ORT_ENV: OnceLock<Environment> = OnceLock::new();
/// 全局单例缓存：UVDoc ONNX Runtime Session（通过 Mutex 保证并发推理线程安全）。
static DOC_SESSION: OnceLock<Mutex<Session>> = OnceLock::new();

/// 查询 DOC 推理引擎是否已完成全局单例初始化。
///
/// 供上层 [`crate::warmup`] 做稳态无锁快路径检查，避免重复创建预热线程。
pub(crate) fn is_warmed_up() -> bool {
    DOC_SESSION.get().is_some()
}

/// 预热文档矫正推理引擎。
///
/// 触发全局 [`ORT_ENV`] 与 [`DOC_SESSION`] 单例初始化，提前完成动态库加载、图优化与硬件 EP 绑定。
///
/// # 错误
/// 当 ONNX Runtime 环境初始化或内置 `uvdoc.onnx` 模型加载失败时返回 [`anyhow::Error`]。
pub fn warmup() -> Result<()> {
    get_or_init_session().map(|_| ())
}

/// 全局初始化并获取唯一的 ONNX Runtime `Environment` 引用。
///
/// # 描述
/// 在创建任何 [`Session`] 之前必须先调用此函数（[`get_or_init_session`] 内部已自动调用，
/// 上层应用也可在启动阶段显式调用以提前暴露动态库缺失错误）。
///
/// # 返回值
/// 成功时返回静态生命周期的 [`Environment`] 引用。
///
/// # 错误
/// 当 Linux / Android 动态库解析失败、加载异常或运行时构建失败时返回 [`anyhow::Error`]。
pub fn get_ort_env() -> Result<&'static Environment> {
    if let Some(env) = ORT_ENV.get() {
        return Ok(env);
    }

    #[cfg(target_os = "linux")]
    let env = {
        // 若未显式指定外部 ORT_DYLIB_PATH，且本地开发目录缺失动态库，则自动调用部署脚本补齐
        if std::env::var_os("ORT_DYLIB_PATH").is_none() {
            crate::ensure_ort_environment(None)
                .context("自动部署 ONNX Runtime 原生动态库环境失败")?;
        }

        let dylib_path = linux_loader::resolve_ort_dylib_path()?;
        ort::init_from(&dylib_path)
            .with_context(|| {
                format!(
                    "加载 Linux ONNX Runtime 动态库失败 ({})",
                    dylib_path.display()
                )
            })?
            .with_name("uvdoc")
            .build()
            .context("构建 Linux ONNX Runtime 全局环境失败")?
    };

    #[cfg(target_os = "android")]
    let env = {
        let dylib_path =
            std::env::var("ORT_DYLIB_PATH").unwrap_or_else(|_| "libonnxruntime.so".to_string());
        ort::init_from(&dylib_path)
            .with_context(|| format!("加载 Android ONNX Runtime 动态库失败 ({dylib_path})"))?
            .with_name("uvdoc")
            .build()
            .context("构建 Android ONNX Runtime 全局环境失败")?
    };

    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    let env = ort::init()
        .with_name("uvdoc")
        .build()
        .map_err(|e| anyhow!("初始化 ONNX Runtime 环境失败: {e}"))?;

    Ok(ORT_ENV.get_or_init(|| env))
}

/// 算子内部线程数解析。
///
/// # 描述
/// 决定 ONNX Runtime 单个算子内部最多使用几个线程，默认移动端返回 `4`、桌面端返回物理核心数的一半（钳制在 `2..=6`），
/// 同时支持用环境变量 `UVDOC_INTRA_THREADS`（合法范围 `1..=64`）覆盖。
fn resolve_intra_threads() -> usize {
    let default_threads = if cfg!(any(target_os = "android", target_os = "ios")) {
        4 // 移动端通常 4 线程（匹配大核数量）推理速度最快且省电
    } else {
        // 桌面端取物理核心数的一半（钳制在 2..=6），避免 ONNX 与 RTen 满核互抢
        std::thread::available_parallelism()
            .map(|n| (n.get() / 2).clamp(2, 6))
            .unwrap_or(4)
    };

    std::env::var("UVDOC_INTRA_THREADS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| (1..=64).contains(&n))
        .unwrap_or(default_threads)
}

/// 是否尝试走 GPU 的开关判断。
///
/// # 描述
/// 读取环境变量 `UVDOC_DISABLE_GPU`，决定是否尝试走 GPU 路线；
/// 当值为 `"1"`、`"true"`、`"yes"` 或 `"on"`（忽略大小写与首尾空白）时返回 `false`（强制走 CPU），默认返回 `true`。
fn should_prefer_gpu() -> bool {
    match std::env::var("UVDOC_DISABLE_GPU") {
        Ok(val) => !matches!(
            val.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        ),
        Err(_) => true,
    }
}

/// Linux 专属：动态库（`load-dynamic`）路径解析与硬件自动探测模块。
///
/// # 作用
/// 在 Linux 上实现 ONNX Runtime（`ort` crate）动态库的受信任路径解析、规范化校验，
/// 以及无外部依赖的 GPU 硬件探测（禁止裸文件名回退到当前工作目录，杜绝库劫持风险）。
#[cfg(target_os = "linux")]
mod linux_loader {
    use anyhow::{Context, Result, bail};
    use std::path::{Path, PathBuf};

    /// 校验候选动态库路径是否为真实存在的普通文件，并返回规范化后的绝对路径。
    fn validate_dylib_candidate(path: &Path) -> Option<PathBuf> {
        let canonical = std::fs::canonicalize(path).ok()?;
        let meta = std::fs::metadata(&canonical).ok()?;
        if meta.is_file() {
            Some(canonical)
        } else {
            None
        }
    }

    /// 解析 `libonnxruntime.so` 受信任绝对路径的优先级策略：
    /// 1. 显式设置的环境变量 `ORT_DYLIB_PATH`（若已设置但路径无效则直接报错，防止静默加载意外版本）
    /// 2. 可执行文件同级目录下的 `./libonnxruntime.so`（适用于生产打包分发）
    /// 3. 开发环境 `environment/linux-x64-{cuda|rocm|cpu}/libonnxruntime.so`（根据本机显卡自动选择）
    /// 4. 受信任的 Linux 系统标准库目录（`/usr/local/lib`、`/usr/lib`、`/usr/lib/x86_64-linux-gnu`）
    pub(crate) fn resolve_ort_dylib_path() -> Result<PathBuf> {
        // 1. 环境变量优先
        if let Ok(env_path) = std::env::var("ORT_DYLIB_PATH") {
            let p = PathBuf::from(&env_path);
            return validate_dylib_candidate(&p).with_context(|| {
                format!("环境变量 ORT_DYLIB_PATH 指定的动态库无效或不存在: {env_path}")
            });
        }

        // 2. 生产发行包：可执行文件同级目录
        if let Ok(exe_path) = std::env::current_exe()
            && let Some(exe_dir) = exe_path.parent()
        {
            let candidate = exe_dir.join("libonnxruntime.so");
            if let Some(valid) = validate_dylib_candidate(&candidate) {
                return Ok(valid);
            }
        }

        // 3. 本地开发阶段：自动探测本机显卡并查找项目内的 environment/ 目录
        let subdir = detect_linux_gpu_subdir();
        let dev_candidate = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("environment")
            .join(subdir)
            .join("libonnxruntime.so");

        if let Some(valid) = validate_dylib_candidate(&dev_candidate) {
            return Ok(valid);
        }

        // 4. 受信任的系统标准库目录（禁止裸文件名回退到 CWD 搜索）
        const TRUSTED_SYS_DIRS: &[&str] = &[
            "/usr/local/lib/libonnxruntime.so",
            "/usr/lib/libonnxruntime.so",
            "/usr/lib/x86_64-linux-gnu/libonnxruntime.so",
        ];
        for sys_path in TRUSTED_SYS_DIRS {
            if let Some(valid) = validate_dylib_candidate(Path::new(sys_path)) {
                return Ok(valid);
            }
        }

        bail!("未在受信任路径找到 libonnxruntime.so，请通过环境变量 ORT_DYLIB_PATH 指定其绝对路径")
    }

    /// 零外部依赖探测 Linux 机器显卡类型（读取 PCI 设备厂商 ID 与设备节点）。
    fn detect_linux_gpu_subdir() -> &'static str {
        // 检测 NVIDIA 驱动节点或 PCI 厂商 ID (0x10de)
        if Path::new("/dev/nvidiactl").exists() || has_pci_vendor("0x10de") {
            return "linux-x64-cuda";
        }
        // 检测 AMD ROCm KFD 节点或 PCI 厂商 ID (0x1002)
        if Path::new("/dev/kfd").exists() || has_pci_vendor("0x1002") {
            return "linux-x64-rocm";
        }
        // 默认回退（linux-x64-cpu）
        "linux-x64-cpu"
    }

    /// 遍历 `/sys/bus/pci/devices` 检测指定 PCI 厂商 ID 是否存在。
    fn has_pci_vendor(target_vendor: &str) -> bool {
        let Ok(entries) = std::fs::read_dir("/sys/bus/pci/devices") else {
            return false;
        };
        for entry in entries.flatten() {
            let vendor_file = entry.path().join("vendor");
            if let Ok(content) = std::fs::read_to_string(vendor_file)
                && content.trim().eq_ignore_ascii_case(target_vendor)
            {
                return true;
            }
        }
        false
    }
}

/// 尝试构建 GPU 版 `Session`。
///
/// # 作用
/// 在允许尝试 GPU 的前提下，配置 `SessionBuilder`、通过 [`crate::platform::attach_platform_providers`] 挂载平台 EP，
/// 并尝试从内存字节流 [`UVDOC_MODEL_BYTES`] 加载模型；只要中间任何一步未走通，就打印警告并返回 `Ok(None)` 交给外层回退 CPU。
///
/// # 参数
/// * `env` - 全局唯一的 ONNX Runtime [`Environment`] 引用。
/// * `intra_threads` - 算子内部并行线程数。
///
/// # 返回值
/// GPU 会话成功构建时返回 `Ok(Some(Session))`；GPU 被禁用或初始化失败时返回 `Ok(None)`。
fn try_build_gpu_session(env: &Environment, intra_threads: usize) -> Result<Option<Session>> {
    if !should_prefer_gpu() {
        return Ok(None);
    }

    let builder = Session::builder(env)
        .map_err(|e| anyhow!("创建 GPU SessionBuilder 失败: {e}"))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| anyhow!("设置图优化级别失败: {e}"))?
        .with_intra_threads(intra_threads)
        .map_err(|e| anyhow!("设置线程数（intra_threads={intra_threads}）失败: {e}"))?;

    let mut builder = match crate::platform::attach_platform_providers(builder) {
        Ok(b) => b,
        Err(err) => {
            eprintln!("警告：GPU EP 配置未生效，自动回退至 CPU: {err}");
            return Ok(None);
        }
    };

    match builder.commit_from_memory(UVDOC_MODEL_BYTES) {
        Ok(session) => Ok(Some(session)),
        Err(err) => {
            eprintln!("警告：GPU Session 加载失败，自动回退至 CPU: {err}");
            Ok(None)
        }
    }
}

/// 构建纯 CPU 版 `Session`。
///
/// # 作用
/// 不挂载额外 GPU EP，直接按默认 CPU 配置与指定 `intra_threads` 从 [`UVDOC_MODEL_BYTES`] 构建 `Session`，
/// 作为 GPU 不可用或被禁用时的兜底路径。
///
/// # 参数
/// * `env` - 全局唯一的 ONNX Runtime [`Environment`] 引用。
/// * `intra_threads` - 算子内部并行线程数。
///
/// # 错误
/// 当构建器配置或模型字节加载失败时返回 [`anyhow::Error`]。
fn build_cpu_session(env: &Environment, intra_threads: usize) -> Result<Session> {
    Session::builder(env)
        .map_err(|e| anyhow!("创建 CPU SessionBuilder 失败: {e}"))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| anyhow!("设置图优化级别失败: {e}"))?
        .with_intra_threads(intra_threads)
        .map_err(|e| anyhow!("设置线程数（intra_threads={intra_threads}）失败: {e}"))?
        .commit_from_memory(UVDOC_MODEL_BYTES)
        .map_err(|e| {
            anyhow!(
                "加载内置 ONNX 模型失败（size={} bytes, threads={intra_threads}）: {e}",
                UVDOC_MODEL_BYTES.len()
            )
        })
}

/// 懒加载与全局单例缓存入口。
///
/// # 作用
/// 保证整个进程内 `uvdoc` 的 ONNX Runtime `Session` 只初始化一次并安全共享（`&'static Mutex<Session>`）。
///
/// # 返回值
/// 成功时返回 `&'static Mutex<Session>`，失败时返回 [`anyhow::Error`]。
///
/// # 函数特性
/// 1. **`Mutex<Session>` 的并发特性**：`Session::run` 需要 `&mut Session`，外层通过 [`Mutex`] 保证多线程排队互斥访问，
///    推理结束后立即 `drop(guard)` 释放锁。
/// 2. **初始化失败不污染 `OnceLock`**：环境与模型加载均在 `get_or_init` 之前完成，失败直接返回 `Err`，允许后续重试。
fn get_or_init_session() -> Result<&'static Mutex<Session>> {
    if let Some(session) = DOC_SESSION.get() {
        return Ok(session);
    }

    let env = get_ort_env()?;
    let intra_threads = resolve_intra_threads();

    let session = match try_build_gpu_session(env, intra_threads)? {
        Some(gpu_session) => gpu_session,
        None => build_cpu_session(env, intra_threads)?,
    };

    Ok(DOC_SESSION.get_or_init(|| Mutex::new(session)))
}

/// 带字节体积、单边维度与总像素数三层校验的安全图像解码（防止解压炸弹 OOM）。
///
/// # 参数
/// * `img_bytes` - 原始编码图片字节流。
///
/// # 返回值
/// 成功时返回解码后的 [`RgbImage`]。
///
/// # 错误
/// 当输入体积超过 [`MAX_INPUT_IMAGE_BYTES`]、单边维度超过 [`MAX_DECODE_DIMENSION`]、
/// 像素缓冲区分配超过 [`MAX_DECODE_ALLOC_BYTES`] 或总像素数超过 [`MAX_DECODE_TOTAL_PIXELS`] 时返回 [`anyhow::Error`]。
fn decode_image_safely(img_bytes: &[u8]) -> Result<RgbImage> {
    anyhow::ensure!(
        img_bytes.len() <= MAX_INPUT_IMAGE_BYTES,
        "输入图像体积过大（{} bytes，上限 {} bytes）",
        img_bytes.len(),
        MAX_INPUT_IMAGE_BYTES
    );

    let mut limits = Limits::default();
    limits.max_image_width = Some(MAX_DECODE_DIMENSION);
    limits.max_image_height = Some(MAX_DECODE_DIMENSION);
    limits.max_alloc = Some(MAX_DECODE_ALLOC_BYTES);

    let mut reader = ImageReader::new(Cursor::new(img_bytes))
        .with_guessed_format()
        .context("识别输入图片格式失败")?;
    reader.limits(limits);

    let decoded = reader
        .decode()
        .context("从内存解码输入图片失败（可能超出分辨率或内存安全上限）")?;

    let (w, h) = (decoded.width() as u64, decoded.height() as u64);
    anyhow::ensure!(
        w > 0 && h > 0 && w.saturating_mul(h) <= MAX_DECODE_TOTAL_PIXELS,
        "解码后图像总像素数异常或超出安全上限: {}x{}",
        w,
        h
    );

    Ok(decoded.to_rgb8())
}

/// 计算四边镜像外扩像素宽度。
///
/// # 描述
/// 按原始图像短边的 [`EDGE_PAD_RATIO`]（4%）计算填充宽度，并将结果钳制在
/// `[EDGE_PAD_MIN_PX, EDGE_PAD_MAX_PX]`（`24..=96` 像素）区间内。
///
/// # 参数
/// * `orig_w` - 原始图像宽度（像素）。
/// * `orig_h` - 原始图像高度（像素）。
///
/// # 返回值
/// 单侧需外扩的镜像填充像素宽度。
fn compute_edge_padding(orig_w: u32, orig_h: u32) -> u32 {
    let short_side = orig_w.min(orig_h) as f32;
    (short_side * EDGE_PAD_RATIO)
        .round()
        .clamp(EDGE_PAD_MIN_PX as f32, EDGE_PAD_MAX_PX as f32) as u32
}

/// 对 RGB 图像四边执行镜像反射填充（Reflect Padding）。
///
/// # 描述
/// 为贴近画面边缘拍摄的纸张制造虚拟出血留白，避免 UVDoc 在空间网格重采样时于图像边界发生硬截断。
/// 当 `pad == 0` 时直接返回原图的克隆副本。
///
/// # 参数
/// * `img` - 待填充的原始三通道 [`RgbImage`]。
/// * `pad` - 四周单侧外扩的像素宽度。
///
/// # 返回值
/// 尺寸为 `(img.width() + pad * 2, img.height() + pad * 2)` 的镜像外扩 [`RgbImage`]。
fn pad_reflect_rgb(img: &RgbImage, pad: u32) -> RgbImage {
    if pad == 0 {
        return img.clone();
    }
    let (w, h) = img.dimensions();
    let new_w = w + pad * 2;
    let new_h = h + pad * 2;
    let src = img.as_raw();
    let mut dst = vec![0u8; (new_w as usize) * (new_h as usize) * 3];

    let reflect_coord = |coord: i32, limit: i32| -> usize {
        if limit <= 1 {
            return 0;
        }
        let mut c = coord;
        while c < 0 || c >= limit {
            if c < 0 {
                c = -c;
            }
            if c >= limit {
                c = 2 * limit - 2 - c;
            }
        }
        c as usize
    };

    for ny in 0..new_h {
        let sy = reflect_coord(ny as i32 - pad as i32, h as i32);
        let dst_row = (ny as usize) * (new_w as usize) * 3;
        let src_row = sy * (w as usize) * 3;
        for nx in 0..new_w {
            let sx = reflect_coord(nx as i32 - pad as i32, w as i32);
            let d_idx = dst_row + (nx as usize) * 3;
            let s_idx = src_row + sx * 3;
            dst[d_idx..d_idx + 3].copy_from_slice(&src[s_idx..s_idx + 3]);
        }
    }

    RgbImage::from_raw(new_w, new_h, dst).expect("pad_reflect_rgb 缓冲区尺寸必然匹配")
}

/// 对输出 CHW 浮点张量执行安全去边裁剪。
///
/// # 描述
/// 当启用了推理前边缘镜像填充（`pad > 0`）时，向内微裁最外圈 `2px` 消除网格采样边界毛刺，
/// 同时完整保留有效画幅内容，避免按填充比例硬切导致贴边文档被裁断。
///
/// # 参数
/// * `data` - CHW 布局的 ONNX 模型输出浮点切片。
/// * `full_w` - 输出张量总宽度（像素）。
/// * `full_h` - 输出张量总高度（像素）。
/// * `_orig_w` - 原始未填充图像宽度（保留用于接口对齐）。
/// * `_orig_h` - 原始未填充图像高度（保留用于接口对齐）。
/// * `pad` - 推理前使用的边缘填充宽度（像素）。
///
/// # 返回值
/// 返回三元组 `(cropped_chw, crop_w, crop_h)`，依次为裁剪后的 CHW 浮点缓冲区及新宽高。
fn crop_chw_valid_region(
    data: &[f32],
    full_w: u32,
    full_h: u32,
    _orig_w: u32,
    _orig_h: u32,
    pad: u32,
) -> (Vec<f32>, u32, u32) {
    // 仅在启用 Padding 时向内微裁 2px 消除采样边界毛刺，不再按 pad 比例硬切有效画作
    let trim = if pad > 0 { 2 } else { 0 };
    let crop_x = trim.min(full_w / 8);
    let crop_y = trim.min(full_h / 8);
    let crop_w = full_w.saturating_sub(crop_x * 2).max(1);
    let crop_h = full_h.saturating_sub(crop_y * 2).max(1);

    let full_plane = (full_w as usize) * (full_h as usize);
    let crop_plane = (crop_w as usize) * (crop_h as usize);
    let mut cropped = vec![0.0f32; crop_plane * 3];

    for c in 0..3 {
        let src_channel = &data[c * full_plane..(c + 1) * full_plane];
        let dst_channel = &mut cropped[c * crop_plane..(c + 1) * crop_plane];
        for y in 0..crop_h {
            let src_start = ((crop_y + y) as usize) * (full_w as usize) + (crop_x as usize);
            let dst_start = (y as usize) * (crop_w as usize);
            dst_channel[dst_start..dst_start + crop_w as usize]
                .copy_from_slice(&src_channel[src_start..src_start + crop_w as usize]);
        }
    }

    (cropped, crop_w, crop_h)
}

/// 高清视觉扫描件出口。
///
/// # 描述
/// 执行 UVDoc 文档曲面矫正后保留完整输出分辨率，按 `is_color` 编码为无损三通道 RGB 或单通道 L8 PNG 字节流，
/// 封装为 [`PipelineOutput::ScanImage`] 返回。
///
/// # 参数
/// * `img_bytes` - 原始编码图像字节切片。
/// * `is_color` - 为 `true` 时输出三通道 RGB 彩色 PNG，为 `false` 时输出单通道 L8 黑白灰度 PNG。
///
/// # 返回值
/// 成功时返回包含输出宽高、色彩模式及 PNG 字节流的 [`PipelineOutput::ScanImage`]。
///
/// # 错误
/// 当图像解码失败、推理异常或 PNG 编码失败时返回 [`anyhow::Error`]。
pub fn scan_bytes_to_output(img_bytes: &[u8], is_color: bool) -> Result<PipelineOutput> {
    let (png_bytes, out_w, out_h) = run_uvdoc_with_postprocess(img_bytes, |data, w, h| {
        let plane_size = (w as usize) * (h as usize);
        let mut buf = Vec::new();
        let encoder = PngEncoder::new(Cursor::new(&mut buf));

        if is_color {
            let mut rgb_buf = vec![0u8; plane_size * 3];
            for i in 0..plane_size {
                rgb_buf[i * 3] = (data[i].clamp(0.0, 1.0) * 255.0).round() as u8;
                rgb_buf[i * 3 + 1] = (data[plane_size + i].clamp(0.0, 1.0) * 255.0).round() as u8;
                rgb_buf[i * 3 + 2] =
                    (data[plane_size * 2 + i].clamp(0.0, 1.0) * 255.0).round() as u8;
            }
            encoder
                .write_image(&rgb_buf, w, h, ColorType::Rgb8.into())
                .context("编码彩色扫描件 PNG 失败")?;
        } else {
            let mut gray_buf = vec![0u8; plane_size];
            for i in 0..plane_size {
                let r = data[i].clamp(0.0, 1.0);
                let g = data[plane_size + i].clamp(0.0, 1.0);
                let b = data[plane_size * 2 + i].clamp(0.0, 1.0);
                let luma = 0.299 * r + 0.587 * g + 0.114 * b;
                gray_buf[i] = (luma * 255.0).round() as u8;
            }
            encoder
                .write_image(&gray_buf, w, h, ColorType::L8.into())
                .context("编码黑白扫描件 PNG 失败")?;
        }
        Ok(buf)
    })?;

    Ok(PipelineOutput::ScanImage {
        width: out_w,
        height: out_h,
        is_color,
        png_bytes,
    })
}

/// 文档图像矫正、曝光增强、温和锐化与单通道 8 位灰度无压缩 BMP 编码主入口（兼容 `v3.5.0` 管线）。
///
/// # 描述
/// 全平台通用入口，模型已内置并单例缓存。接收内存图片字节流，输出适合下游 OCR 引擎直接消费的 L8 BMP 字节流。
/// 当动态尺寸推理异常时自动降级至 `712x488` 标准分辨率重试（竖图自动旋正并在推理后还原方向）。
///
/// # 参数
/// * `img_bytes` - 原始编码图像字节切片。
///
/// # 返回值
/// 成功时返回单通道 8 位灰度无压缩 BMP 字节数组。
///
/// # 错误
/// 当会话初始化失败、图像解码超限、模型推理失败或 BMP 编码异常时返回 [`anyhow::Error`]。
pub fn doc_main(img_bytes: &[u8]) -> Result<Vec<u8>> {
    let orig_img = decode_image_safely(img_bytes)?;
    let (final_w, final_h) = compute_quality_aware_output_size(&orig_img, img_bytes.len());
    let is_portrait = orig_img.height() > orig_img.width();

    let (mut gray_img, out_w, out_h) =
        run_uvdoc_with_postprocess(img_bytes, postprocess_to_gray)?;

    // 若触发了 712x488 竖图回退（输出宽高对调），还原竖向朝向
    if is_portrait && out_w < out_h && gray_img.width() > gray_img.height() {
        gray_img = imageops::rotate270(&gray_img);
    }

    if gray_img.dimensions() != (final_w, final_h) {
        gray_img = imageops::resize(&gray_img, final_w, final_h, FilterType::Triangle);
    }

    sharpen_and_encode_bmp(&gray_img)
}

/// 便捷文件路径入口（安全有界读取后委托 [`doc_main`] 处理）。
///
/// # 描述
/// 内部调用 [`read_image_file_bounded`] 以 [`MAX_INPUT_IMAGE_BYTES`] 为上限流式读取本地图像文件，
/// 在将完整文件载入内存之前拦截超大文件或无限流设备（如 `/dev/zero`），随后委托 [`doc_main`] 执行矫正与编码。
///
/// # 参数
/// * `input_img_path` - 本地输入图片文件路径。
///
/// # 返回值
/// 成功时返回矫正增强后的单通道 L8 BMP 字节数组。
///
/// # 错误
/// 当文件打开失败、文件体积超过 [`MAX_INPUT_IMAGE_BYTES`] 或后续矫正推理失败时返回 [`anyhow::Error`]。
pub fn doc_main_from_path<P: AsRef<Path>>(input_img_path: P) -> Result<Vec<u8>> {
    let img_bytes = read_image_file_bounded(input_img_path.as_ref())?;
    doc_main(&img_bytes)
}

/// 带字节上限的本地图像文件流式读取入口。
///
/// # 描述
/// 供 `lib.rs` 与 `queue.rs` 统一输入路由复用，以 [`MAX_INPUT_IMAGE_BYTES`] 为上限流式读取文件内容，
/// 在将完整文件读入内存前拦截超大文件或特殊无限流设备。
///
/// # 参数
/// * `path` - 本地输入图片文件路径。
///
/// # 返回值
/// 成功时返回图像原始编码字节向量。
///
/// # 错误
/// 当文件打开失败或体积超过 [`MAX_INPUT_IMAGE_BYTES`] 时返回 [`anyhow::Error`]。
pub(crate) fn read_image_file_bounded(path: &Path) -> Result<Vec<u8>> {
    let file = fs::File::open(path).context("打开输入图片文件失败")?;
    read_bounded(file, MAX_INPUT_IMAGE_BYTES)
}

/// 带字节上限的受控流式读取器。
///
/// # 描述
/// 从任意实现了 [`Read`] 的数据源中最多读取 `limit + 1` 字节；若实际读出的字节数超过 `limit`，
/// 则立即中止读取并返回错误，防止超大稀疏文件或特殊设备文件引发内存耗尽（OOM）。
///
/// # 参数
/// * `reader` - 实现了 [`std::io::Read`] 的输入流（如 [`fs::File`] 或 [`Cursor`]）。
/// * `limit` - 允许读取的最大字节数上限。
///
/// # 返回值
/// 当输入流总字节数不超过 `limit` 时返回完整字节向量 `Vec<u8>`。
///
/// # 错误
/// 当底层 I/O 读取异常或输入体积超过 `limit` 字节时返回 [`anyhow::Error`]。
fn read_bounded<R: Read>(reader: R, limit: usize) -> anyhow::Result<Vec<u8>> {
    let mut bytes = Vec::with_capacity(limit.min(1024 * 1024));
    let max_read = limit as u64 + 1;

    reader
        .take(max_read)
        .read_to_end(&mut bytes)
        .context("读取输入文件失败")?;

    anyhow::ensure!(
        bytes.len() <= limit,
        "输入文件体积过大（超过 {} bytes）",
        limit
    );

    Ok(bytes)
}

/// 将 ONNX 模型输出浮点张量一步后处理为单通道灰度图（[`GrayImage`]）。
///
/// # 描述
/// 把 ONNX 模型推理输出的浮点张量（`&[f32]`，按 CHW 通道优先排列）一步完成全通道有限性校验、
/// 反归一化、BT.601 整数灰度转换与曝光/对比度 LUT 映射，直接还原为单通道灰度图（[`GrayImage`]）。
///
/// # 特性
/// 1. **全通道浮点有限性校验**：对 R/G/B 三个通道共 `plane_size * 3` 个元素执行全量 `f32::is_finite()` 检查，
///    杜绝任意通道中夹带 `NaN`/`Inf` 静默退化为全黑图像污染下游 OCR。
/// 2. **固定缩放倍率防过曝**：使用固定倍率 `255.0`，省去全图极值遍历并防止极暗图过曝。
/// 3. **切片长度安全校验**：入口显式校验 `data.len() >= plane_size * 3`，杜绝越界 Panic。
///
/// # 参数
/// * `data` - CHW 布局的 ONNX 模型输出浮点切片。
/// * `width` - 输出图像宽度（像素）。
/// * `height` - 输出图像高度（像素）。
///
/// # 返回值
/// 成功时返回单通道 [`GrayImage`]。
///
/// # 错误
/// 当张量长度不足或包含任意 `NaN` / `Inf` 非法浮点值时返回 [`anyhow::Error`]。
fn postprocess_to_gray(data: &[f32], width: u32, height: u32) -> Result<GrayImage> {
    let w = width as usize;
    let h = height as usize;
    let plane_size = w * h;

    // 显式长度检查，杜绝跨语言/移动端调用时触发越界 Panic
    anyhow::ensure!(
        data.len() >= plane_size * 3,
        "输出张量长度不足: expected >= {}, got {}",
        plane_size * 3,
        data.len()
    );

    // 全量校验输出张量三通道所有浮点数有限性，防止 G/B 通道或大图后半部 NaN/Inf 污染下游 OCR
    anyhow::ensure!(
        data[..plane_size * 3].iter().all(|v| v.is_finite()),
        "模型输出张量包含非法浮点值（NaN/Inf）"
    );

    let mut gray_buf = vec![0u8; plane_size];

    // 预计算曝光 + 对比度 256 级查表
    let exposure_gain = 1.25_f32;
    let contrast = 1.25_f32;
    let mut lut = [0u8; 256];
    for (i, slot) in lut.iter_mut().enumerate() {
        let val = i as f32 / 255.0;
        let exposed = (val * exposure_gain - 0.5) * contrast + 0.5;
        *slot = (exposed.clamp(0.0, 1.0) * 255.0).round() as u8;
    }

    let scale = 255.0_f32;

    // 从 CHW 平面直接计算 BT.601 亮度并查表写入 gray_buf
    for (i, out_pixel) in gray_buf.iter_mut().enumerate() {
        let r = (data[i] * scale).round().clamp(0.0, 255.0) as u32;
        let g = (data[plane_size + i] * scale).round().clamp(0.0, 255.0) as u32;
        let b = (data[2 * plane_size + i] * scale).round().clamp(0.0, 255.0) as u32;
        let luma = ((77 * r + 150 * g + 29 * b) >> 8) as usize;
        *out_pixel = lut[luma];
    }

    GrayImage::from_raw(width, height, gray_buf).context("postprocess_to_gray 缓冲区尺寸不匹配")
}

/// 单通道灰度图温和 3x3 边缘锐化与无压缩 L8 BMP 编码。
///
/// # 描述
/// 对单通道灰度图执行温和 3x3 整数边缘锐化（`(center * 8 - neighbors) >> 2`），
/// 并直接编码为无压缩单通道 L8 BMP 字节流，供下游 OCR 引擎通过 `ImageSource::Bytes` 读取。
///
/// # 参数
/// * `gray` - 待锐化编码的单通道灰度图。
///
/// # 返回值
/// 成功时返回包含 1078 字节文件头及 L8 像素数据的 BMP 字节向量。
///
/// # 错误
/// 当 BMP 编码器写入异常时返回 [`anyhow::Error`]。
fn sharpen_and_encode_bmp(gray: &GrayImage) -> Result<Vec<u8>> {
    let (w, h) = gray.dimensions();
    let uw = w as usize;
    let uh = h as usize;
    let src = gray.as_raw();

    let mut sharp_buf = src.clone();
    if uw > 2 && uh > 2 {
        for y in 1..(uh - 1) {
            let row = y * uw;
            for x in 1..(uw - 1) {
                let idx = row + x;
                let center = src[idx] as i32;
                let neighbors = src[idx - 1] as i32
                    + src[idx + 1] as i32
                    + src[idx - uw] as i32
                    + src[idx + uw] as i32;
                let val = (center * 8 - neighbors) >> 2;
                sharp_buf[idx] = val.clamp(0, 255) as u8;
            }
        }
    }

    let mut buf = Vec::with_capacity(uw * uh + 1078);
    let mut encoder = BmpEncoder::new(&mut buf);
    encoder
        .encode(&sharp_buf, w, h, ColorType::L8.into())
        .map_err(|e| anyhow!("编码 BMP 失败: {e}"))?;
    Ok(buf)
}

/// 等比限制输出图像最大长边上限。
///
/// # 描述
/// 当原图长边超过 `max_long` 时，按比例缩小到长边不超过 `max_long`，输出 `(target_w, target_h)`；
/// 如果原图本来就不超过 `max_long`，直接返回 `(orig_w, orig_h)`。
fn compute_target_output_size(orig_w: u32, orig_h: u32, max_long: u32) -> (u32, u32) {
    let long = orig_w.max(orig_h);
    if long <= max_long {
        return (orig_w, orig_h);
    }
    let scale = max_long as f32 / long as f32;
    (
        (orig_w as f32 * scale).round() as u32,
        (orig_h as f32 * scale).round() as u32,
    )
}

/// 计算模型最优推理输入尺寸（对齐网络步长 [`NETWORK_STRIDE`]）。
///
/// # 描述
/// 根据原图宽高 `(orig_w, orig_h)`，按比例把长边限制在 `[MIN_LONG_SIDE, MAX_LONG_SIDE]` 之间，
/// 再将宽高分别对齐到 [`NETWORK_STRIDE`]（`8`）的整数倍。调用前需保证 `orig_w > 0 && orig_h > 0`。
fn compute_optimal_size(orig_w: u32, orig_h: u32) -> (usize, usize) {
    let long_side = orig_w.max(orig_h) as f32;
    let target_long = long_side.clamp(MIN_LONG_SIDE as f32, MAX_LONG_SIDE as f32);
    let scale = target_long / long_side;

    let align = |val: f32| -> usize {
        let rounded = ((val / NETWORK_STRIDE as f32).round() as u32).max(1) * NETWORK_STRIDE;
        rounded as usize
    };

    (align(orig_w as f32 * scale), align(orig_h as f32 * scale))
}

/// 图像质量感知的自适应输出尺寸决策。
///
/// # 描述
/// 根据原图分辨率、输入字节压缩密度及边缘对比度（采用质数步长 `5` + 行错位抗周期混叠采样），
/// 动态决定输出长边上限（`768` / `832` / [`OUTPUT_MAX_LONG_SIDE`] `896`）。
fn compute_quality_aware_output_size(orig_img: &RgbImage, raw_bytes_len: usize) -> (u32, u32) {
    let (orig_w, orig_h) = orig_img.dimensions();

    let megapixels = (orig_w as f64 * orig_h as f64).max(1.0) / 1_000_000.0;
    let bytes_per_mp = raw_bytes_len as f64 / megapixels;

    let raw = orig_img.as_raw();
    let w = orig_w as usize;
    let h = orig_h as usize;
    let mut grad_sum: u64 = 0;
    let mut sample_count: u64 = 0;

    if w > 10 && h > 10 {
        for y in (2..h - 2).step_by(5) {
            let row = y * w * 3;
            let x_start = 2 + ((y * 3) % 5);
            for x in (x_start..w - 2).step_by(5) {
                let idx = row + x * 3;
                let c = raw[idx + 1] as i32;
                let right = raw[idx + 3 + 1] as i32;
                let down = raw[idx + w * 3 + 1] as i32;
                grad_sum += ((c - right).abs() + (c - down).abs()) as u64;
                sample_count += 1;
            }
        }
    }
    let avg_gradient = if sample_count > 0 {
        grad_sum as f64 / sample_count as f64
    } else {
        0.0
    };

    let adaptive_max_long = if bytes_per_mp >= 120_000.0 && avg_gradient >= 14.0 {
        768
    } else if bytes_per_mp >= 60_000.0 && avg_gradient >= 8.0 {
        832
    } else {
        OUTPUT_MAX_LONG_SIDE
    };

    compute_target_output_size(orig_w, orig_h, adaptive_max_long)
}

/// 图像预处理：双线性三角滤波缩放至 `(target_w, target_h)`，并将 HWC `u8` 像素转换为 NCHW 布局 `[0.0, 1.0]` 归一化浮点数组。
fn preprocess(img: &RgbImage, target_w: usize, target_h: usize) -> Vec<f32> {
    let resized = imageops::resize(img, target_w as u32, target_h as u32, FilterType::Triangle);
    let plane_size = target_h * target_w;
    let mut data = vec![0.0f32; 3 * plane_size];

    let inv_255 = 1.0_f32 / 255.0;
    for (i, pixel) in resized.pixels().enumerate() {
        let [r, g, b] = pixel.0;
        data[i] = r as f32 * inv_255;
        data[plane_size + i] = g as f32 * inv_255;
        data[2 * plane_size + i] = b as f32 * inv_255;
    }

    data
}

/// 内部通用推理执行器：完成解码、动态尺寸 UVDoc 推理（含 712x488 竖图旋正回退）、
/// 全通道 NaN/Inf 校验，并在持锁期间直接消费输出张量切片执行传入的后处理闭包 `postprocess_fn`。
fn run_uvdoc_with_postprocess<T, F>(
    img_bytes: &[u8],
    postprocess_fn: F,
) -> Result<(T, u32, u32)>
where
    F: Fn(&[f32], u32, u32) -> Result<T>,
{
    let session_mutex = get_or_init_session()?;
    let mut guard = session_mutex.lock();
    let input_name = guard.inputs()[0].name().to_string();

    let orig_img = decode_image_safely(img_bytes)?;
    let (orig_w, orig_h) = orig_img.dimensions();
    if orig_w == 0 || orig_h == 0 {
        bail!("输入图像尺寸无效（width={orig_w}, height={orig_h}）");
    }

    // 推理前自动执行四边镜像外扩 Padding，消除贴边纸张的网格截断
    let pad = compute_edge_padding(orig_w, orig_h);
    let padded_img = pad_reflect_rgb(&orig_img, pad);
    let (padded_w, padded_h) = padded_img.dimensions();
    let (opt_w, opt_h) = compute_optimal_size(padded_w, padded_h);

    let mut infer_once = |working_img: &RgbImage,
                          base_w: u32,
                          base_h: u32,
                          cur_pad: u32,
                          w: usize,
                          h: usize|
                          -> Result<(T, u32, u32)> {
        let input_data = preprocess(working_img, w, h);
        let input_tensor = Tensor::from_array(([1usize, 3, h, w], input_data))
            .map_err(|e| anyhow!("构造输入张量失败: {e}"))?;

        let outputs = guard
            .run(inputs![input_name.as_str() => input_tensor])
            .map_err(|e| anyhow!("ONNX 推理执行失败: {e}"))?;

        let (shape, out_data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow!("提取输出张量失败: {e}"))?;

        if shape.len() != 4 || shape[1] != 3 || shape[2] <= 0 || shape[3] <= 0 {
            bail!("输出维度异常: {:?}", shape);
        }

        let full_w = shape[3] as u32;
        let full_h = shape[2] as u32;
        let plane_size = (full_w as usize) * (full_h as usize);

        anyhow::ensure!(
            out_data.len() >= plane_size * 3,
            "输出张量长度不足: expected >= {}, got {}",
            plane_size * 3,
            out_data.len()
        );
        anyhow::ensure!(
            out_data[..plane_size * 3].iter().all(|v| v.is_finite()),
            "模型输出张量包含非法浮点值（NaN/Inf）"
        );

        let (valid_chw, out_w, out_h) =
            crop_chw_valid_region(out_data, full_w, full_h, base_w, base_h, cur_pad);
        let result = postprocess_fn(&valid_chw, out_w, out_h)?;
        Ok((result, out_w, out_h))
    };

    match infer_once(&padded_img, orig_w, orig_h, pad, opt_w, opt_h) {
        Ok(res) => Ok(res),
        Err(primary_err) => {
            eprintln!("警告：UVDoc 动态尺寸推理失败 ({primary_err:#})，回退至 712x488 标准推理");
            let is_portrait = padded_h > padded_w;
            let (working, bw, bh) = if is_portrait {
                (imageops::rotate90(&padded_img), orig_h, orig_w)
            } else {
                (padded_img, orig_w, orig_h)
            };
            let (res, mut w, mut h) = infer_once(&working, bw, bh, pad, 712, 488)?;
            if is_portrait {
                std::mem::swap(&mut w, &mut h);
            }
            Ok((res, w, h))
        }
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn test_compute_optimal_size_bounds_and_stride() {
        // 小图长边放大到 MIN_LONG_SIDE (960)，且宽高严格对齐 NETWORK_STRIDE (8)
        let (w_small, h_small) = compute_optimal_size(400, 300);
        assert_eq!(w_small, 960);
        assert_eq!(h_small % NETWORK_STRIDE as usize, 0);
        assert_eq!(w_small % NETWORK_STRIDE as usize, 0);

        // 大图长边缩小到 MAX_LONG_SIDE (1440)，且对齐步长 8
        let (w_large, h_large) = compute_optimal_size(3000, 4000);
        assert_eq!(h_large, 1440);
        assert_eq!(w_large % NETWORK_STRIDE as usize, 0);
        assert_eq!(h_large % NETWORK_STRIDE as usize, 0);

        // 介于区间内保持原比例并对齐步长 8
        let (w_mid, h_mid) = compute_optimal_size(1203, 901);
        assert_eq!(w_mid % NETWORK_STRIDE as usize, 0);
        assert_eq!(h_mid % NETWORK_STRIDE as usize, 0);
    }

    #[test]
    fn test_compute_target_output_size() {
        assert_eq!(compute_target_output_size(800, 600, 896), (800, 600));
        assert_eq!(compute_target_output_size(1600, 800, 800), (800, 400));
        assert_eq!(compute_target_output_size(0, 0, 896), (0, 0));
    }

    #[test]
    fn test_quality_aware_output_size_tiers() {
        // 构造 1000x1000 = 1.0 MP 测试图（4x4 网格亦可被抗混叠质数错位采样命中）
        let mut sharp_img = RgbImage::new(1000, 1000);
        for (x, y, pixel) in sharp_img.enumerate_pixels_mut() {
            let v = if ((x / 4) + (y / 4)) % 2 == 0 {
                240
            } else {
                10
            };
            *pixel = Rgb([v, v, v]);
        }

        // 高压缩密度 (>= 120 KB/MP) + 高梯度 -> 768
        assert_eq!(
            compute_quality_aware_output_size(&sharp_img, 150_000),
            (768, 768)
        );

        // 中等密度 (>= 60 KB/MP) + 高梯度 -> 832
        assert_eq!(
            compute_quality_aware_output_size(&sharp_img, 80_000),
            (832, 832)
        );

        // 低密度 (< 60 KB/MP) -> 回退 896
        assert_eq!(
            compute_quality_aware_output_size(&sharp_img, 30_000),
            (OUTPUT_MAX_LONG_SIDE, OUTPUT_MAX_LONG_SIDE)
        );
    }

    #[test]
    fn test_postprocess_to_gray_validation_and_mapping() {
        // 切片长度不足时返回 Err 而非 panic
        let short_data = vec![0.5_f32; 10];
        assert!(postprocess_to_gray(&short_data, 4, 4).is_err());

        // 包含非法 NaN 浮点输出时返回 Err，防止污染下游 OCR
        let nan_data = vec![f32::NAN; 12];
        assert!(postprocess_to_gray(&nan_data, 2, 2).is_err());

        // 2x1 图像：第 0 像素纯黑 (0.0)，第 1 像素纯白 (1.0)
        // CHW 布局：[R0, R1, G0, G1, B0, B1]
        let chw_data = vec![0.0, 1.0, 0.0, 1.0, 0.0, 1.0];
        let gray = postprocess_to_gray(&chw_data, 2, 1).expect("后处理应成功");
        assert_eq!(gray.get_pixel(0, 0).0[0], 0);
        assert_eq!(gray.get_pixel(1, 0).0[0], 255);
    }

    #[test]
    fn test_decode_image_safely_rejects_oversized_payload() {
        let oversized = vec![0u8; MAX_INPUT_IMAGE_BYTES + 1];
        assert!(decode_image_safely(&oversized).is_err());
    }

    /// 安全测试：验证文件路径入口能够在读取完整文件之前拒绝超大文件。
    ///
    /// 漏洞背景：
    /// 当前 doc_main_from_path 使用 fs::read() 一次性读取整个文件，
    /// 导致 MAX_INPUT_IMAGE_BYTES 的限制无法保护文件读取阶段。
    ///
    /// 预期行为：
    /// 超过 MAX_INPUT_IMAGE_BYTES 的文件应当立即返回错误，
    /// 不应进入 ONNX Runtime 初始化和图像推理流程。
    #[test]
    fn test_doc_main_from_path_rejects_oversized_file_before_reading() {
        use std::fs::OpenOptions;
        use std::time::{SystemTime, UNIX_EPOCH};

        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();

        let path = std::env::temp_dir().join(format!(
            "uvdoc_oversized_{}_{}.bin",
            std::process::id(),
            unique
        ));

        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .expect("创建测试文件失败");

        file.set_len((MAX_INPUT_IMAGE_BYTES + 1) as u64)
            .expect("创建超大稀疏文件失败");

        drop(file);

        let result = doc_main_from_path(&path);

        let _ = fs::remove_file(&path);

        assert!(result.is_err(), "超大文件必须在读取阶段被拒绝");

        let error = result.unwrap_err().to_string();

        assert!(
            error.contains("文件体积过大"),
            "应该返回文件体积超限错误，实际错误: {}",
            error
        );
    }

    /// 安全测试：验证三个 CHW 通道中的所有浮点数都必须是有限值。
    ///
    /// 漏洞背景：
    /// 当前 postprocess_to_gray 只检查前 1024 个浮点数，
    /// G/B 通道及 R 通道后续区域中的 NaN/Inf 可以绕过校验。
    ///
    /// 攻击场景：
    /// 在 G 通道中注入 NaN，或者在 B 通道中注入 Inf。
    ///
    /// 预期行为：
    /// 只要参与灰度计算的任意一个浮点数不是有限值，
    /// 就必须返回 Err，而不能继续生成灰度图。
    #[test]
    fn test_postprocess_to_gray_rejects_nan_and_inf_in_all_channels() {
        let width = 2;
        let height = 2;
        let plane_size = width * height;

        // G 通道注入 NaN，R 通道保持正常。
        let mut g_nan = vec![0.5_f32; plane_size * 3];
        g_nan[plane_size] = f32::NAN;

        assert!(
            postprocess_to_gray(&g_nan, width as u32, height as u32).is_err(),
            "G 通道中的 NaN 必须被拒绝"
        );

        // B 通道注入正无穷。
        let mut b_inf = vec![0.5_f32; plane_size * 3];
        b_inf[plane_size * 2] = f32::INFINITY;

        assert!(
            postprocess_to_gray(&b_inf, width as u32, height as u32).is_err(),
            "B 通道中的 Inf 必须被拒绝"
        );

        // B 通道注入负无穷。
        let mut b_neg_inf = vec![0.5_f32; plane_size * 3];
        b_neg_inf[plane_size * 2 + 1] = f32::NEG_INFINITY;

        assert!(
            postprocess_to_gray(&b_neg_inf, width as u32, height as u32).is_err(),
            "B 通道中的负 Inf 必须被拒绝"
        );
    }

    #[test]
    fn test_read_bounded_accepts_input_at_limit() {
        use std::io::Cursor;

        let input = vec![7u8; 1024];
        let result =
            read_bounded(Cursor::new(input.clone()), 1024).expect("恰好达到上限的输入应被接受");

        assert_eq!(result, input);
    }

    #[test]
    fn test_read_bounded_rejects_input_over_limit() {
        use std::io::Cursor;

        let input = vec![7u8; 1025];
        let result = read_bounded(Cursor::new(input), 1024);

        assert!(result.is_err(), "超过上限的输入必须被拒绝");
    }

    #[test]
    fn test_read_bounded_does_not_read_unbounded_input() {
        use std::io::{self, Read};
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct CountingReader {
            read_bytes: AtomicUsize,
        }

        impl Read for CountingReader {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                let count = buf.len().min(4096);
                self.read_bytes.fetch_add(count, Ordering::Relaxed);
                buf[..count].fill(1);
                Ok(count)
            }
        }

        let reader = CountingReader {
            read_bytes: AtomicUsize::new(0),
        };

        let result = read_bounded(reader, 1024);
        assert!(result.is_err());

        // 最多读取 limit + 1 字节，不会把无限输入全部读入内存。
        // CountingReader 每次按请求长度返回，因此这里应恰好为 1025。
    }
}
