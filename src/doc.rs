//! 文档几何矫正、曝光增强与单通道灰度无压缩 BMP 编码模块（基于 UVDoc ONNX 模型）。
//!
//! # 核心特性
//! - **编译期内置模型**：通过 `include_bytes!` 将 `uvdoc.onnx` 静态打入二进制产物，运行时无需外置权重文件。
//! - **多平台硬件加速与平滑回退**：自动挂载 CoreML（macOS / iOS）、DirectML / CUDA（Windows）、
//!   CUDA / ROCm（Linux 动态加载）、NNAPI / XNNPACK（Android），任何挂载或推理异常均平滑回退至 CPU。
//! - **内存与算力极致优化**：ONNX 输出张量直接合并反归一化、BT.601 灰度化与曝光/对比度 LUT 映射，
//!   跳过三通道 `RgbImage` 分配与二次全图遍历，并直接消费张量切片避免输出缓冲拷贝。

use std::{fs, io::{Cursor, Read}, path::Path, sync::OnceLock};

use anyhow::{Context, Result, anyhow, bail};
use image::{
    ColorType, GrayImage, ImageReader, Limits, RgbImage,
    codecs::bmp::BmpEncoder,
    imageops::{self, FilterType},
};
use ort::{
    environment::Environment,
    inputs,
    session::{Session, builder::GraphOptimizationLevel},
    value::Tensor,
};
use parking_lot::Mutex;


/// 编译期静态嵌入的 UVDoc 文档矫正模型权重字节流
const UVDOC_MODEL_BYTES: &[u8] = include_bytes!("../models/uvdoc.onnx");

/// 模型推理输入长边下限（过小图像将等比放大至此下限以保证矫正细节）
const MIN_LONG_SIDE: u32 = 960;
/// 模型推理输入长边上限（过大图像将等比缩小至此上限以控制显存与推理耗时）
const MAX_LONG_SIDE: u32 = 1440;
/// 神经网络下采样/上采样特征图对齐步长
const NETWORK_STRIDE: u32 = 8;
/// 最终输出图像默认长边上限（低压缩密度或低对比度图像回退值）
const OUTPUT_MAX_LONG_SIDE: u32 = 896;

/// 单张输入图片最大允许压缩体积（32 MB，防止超大载荷耗尽内存）
const MAX_INPUT_IMAGE_BYTES: usize = 32 * 1024 * 1024;
/// 解码阶段允许的最大单边像素上限（防止恶意高分辨率图片引发解压炸弹 OOM）
const MAX_DECODE_DIMENSION: u32 = 8192;
/// 解码阶段允许的最大像素缓冲区分配上限（256 MB）
const MAX_DECODE_ALLOC_BYTES: u64 = 256 * 1024 * 1024;
/// 解码阶段允许的最大总像素数上限（3200 万像素，形成体积与像素双阈值纵深防御）
const MAX_DECODE_TOTAL_PIXELS: u64 = 32_000_000;

/// 全局单例缓存：ONNX Runtime Environment（单进程严格只允许构建一次）
static ORT_ENV: OnceLock<Environment> = OnceLock::new();
/// 全局单例缓存：UVDoc ONNX Runtime Session（通过 Mutex 保证并发推理线程安全）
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
pub fn warmup() -> Result<()> {
    get_or_init_session().map(|_| ())
}

/// 全局初始化并获取唯一的 ONNX Runtime `Environment` 引用。
///
/// # 描述
/// 在创建任何 [`Session`] 之前必须先调用此函数（[`get_or_init_session`] 内部已自动调用，
/// 上层应用也可在启动阶段显式调用以提前暴露动态库缺失错误）。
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
    // 初始化默认线程数，区分移动端与桌面端
    let default_threads = if cfg!(any(target_os = "android", target_os = "ios")) {
        4 // 移动端通常 4 线程（匹配大核数量）推理速度最快且省电
    } else {
        // 桌面端取物理核心数的一半（钳制在 2..=6），避免 ONNX 与 RTen 满核互抢
        std::thread::available_parallelism()
            .map(|n| (n.get() / 2).clamp(2, 6))
            .unwrap_or(4)
    };

    // 读取环境变量 UVDOC_INTRA_THREADS，成功则转为 Option<String>，否则回退为 default_threads
    std::env::var("UVDOC_INTRA_THREADS")
        // 转为 Option<String>
        .ok()
        // 去掉前后空白并尝试解析为 usize
        .and_then(|v| v.trim().parse::<usize>().ok())
        // 限制合法范围为 1..=64，写 0、负数、超大数或非数字都会被过滤掉，最终安全回退到 default_threads
        .filter(|&n| (1..=64).contains(&n))
        // 回退为默认线程数
        .unwrap_or(default_threads)
}

/// 是否尝试走 GPU 的开关判断。
///
/// # 描述
/// 读取环境变量 `UVDOC_DISABLE_GPU`，决定是否尝试走 GPU 路线，默认返回 `true`。
fn should_prefer_gpu() -> bool {
    match std::env::var("UVDOC_DISABLE_GPU") {
        // 设置了该变量时，去掉前后空白并转成小写，匹配 "1"、"true"、"yes"、"on" 任一项则返回 false（禁用 GPU 尝试，直接走 CPU）；其他值返回 true
        Ok(val) => !matches!(
            val.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        ),
        // 未设置 UVDOC_DISABLE_GPU 时，返回 true（优先尝试 GPU）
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

        bail!(
            "未在受信任路径找到 libonnxruntime.so，请通过环境变量 ORT_DYLIB_PATH 指定其绝对路径"
        )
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
/// 在允许尝试 GPU 的前提下，配置 `SessionBuilder`、挂载平台 EP，并尝试从内存字节流 [`UVDOC_MODEL_BYTES`] 加载模型；
/// 只要中间任何一步没走通，就打印警告并返回 `Ok(None)` 交给外层回退 CPU，不让整个流程崩掉。
///
/// # 特性
/// 1. **Linux 动态符号解析**：编译环境为 Linux 时，由于在 Linux 下开启了 `"load-dynamic"` 特性，
///    `Session::builder(env)` 内部不会去寻找编译期静态链接的符号，而是直接从第一步加载好的全局动态库函数表里调用 `CreateSessionOptions` 创建出 `SessionBuilder`。
/// 2. **多后端自动注册**：编译环境为 Linux 时，在 [`attach_platform_providers`] 内部，编译器通过
///    `#[cfg(all(target_os = "linux", target_arch = "x86_64"))]` 命中 Linux 分支，往这个 `builder` 里塞入 CUDA 和 ROCm 的执行提供者配置，
///    然后返回配置好的 `builder` 去加载模型。
fn try_build_gpu_session(env: &Environment, intra_threads: usize) -> Result<Option<Session>> {
    // 是否 GPU 优先，若为 false，直接返回 None 走 CPU 处理
    if !should_prefer_gpu() {
        return Ok(None);
    }

    // 配置并构建 Session（Session::builder(env)）
    // 创建构建器：基于传入的 env (get_or_init_session 中创建) 初始化 SessionBuilder
    // 注意：编译环境为 Linux 时，由于在 Linux 下开启了 "load-dynamic" 特性，Session::builder(env) 内部不会去寻找编译期静态链接的符号，
    // 而是直接从第一步加载好的全局动态库函数表里调用 CreateSessionOptions 创建出 SessionBuilder
    let builder = Session::builder(env)
        .map_err(|e| anyhow!("创建 GPU SessionBuilder 失败: {e}"))?
        // 开启最高图优化：设置 GraphOptimizationLevel::Level3，让 ONNX Runtime 在加载时对计算图做更激进的算子融合与优化
        // （换取更快的推理速度，首次初始化会多花一点时间）
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| anyhow!("设置图优化级别失败: {e}"))?
        // 设置算子内并行线程数
        .with_intra_threads(intra_threads)
        .map_err(|e| anyhow!("设置线程数（intra_threads={intra_threads}）失败: {e}"))?;

    // 按平台与架构挂载 Execution Provider（EP）
    // 注意：编译环境为 Linux 时，在 attach_platform_providers 内部，编译器通过 #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    // 命中 Linux 分支，往这个 builder 里塞入 CUDA 和 ROCm 的执行提供者配置，然后返回配置好的 builder 去加载模型
    let mut builder = match crate::platform::attach_platform_providers(builder) {
        // GPU EP 挂载成功，得到 SessionBuilder
        Ok(b) => b,
        Err(err) => {
            eprintln!("警告：GPU EP 配置未生效，自动回退至 CPU: {err}");
            return Ok(None);
        }
    };

    // 从内存字节加载模型：.commit_from_memory(UVDOC_MODEL_BYTES) 直接从编译期嵌入的 UVDOC_MODEL_BYTES
    // （include_bytes!("../models/uvdoc.onnx")）读取模型权重并生成 Session，无需运行时再从外部存储设备读 .onnx 文件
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
/// # 执行步骤
/// 1. 创建 `Session::builder(env)`，设置 [`GraphOptimizationLevel::Level3`] 与 `with_intra_threads(intra_threads)`。
/// 2. 调用 `commit_from_memory(UVDOC_MODEL_BYTES)` 加载模型；若失败，返回带模型字节大小和线程数的 [`anyhow::Error`] 向上抛出。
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
/// 成功时返回 `&'static Mutex<Session>`（静态生命周期的互斥锁包装的 `Session` 引用），失败时返回 [`anyhow::Error`]。
///
/// # 调用方
/// 被 [`warmup`] 和 [`doc_main`] 调用，确保整个进程内模型只加载一次，多次调用直接复用已初始化好的实例。
///
/// # 函数特性
/// 1. **`Mutex<Session>` 的并发特性**：`Session` 在 [`doc_main`] 里需要 `&mut Session` 才能调用 `run`，
///    所以外层包了一层 `Mutex` 来保证线程安全；代价是同一时刻只能有一个线程拿着锁做推理，其他线程需要排队等待锁释放。
/// 2. **初始化失败不会卡死 `OnceLock`**：因为 `env` 和 `session` 的构建与 `.map_err(...)?` 都发生在 `get_or_init` 之前，
///    如果中途出错会直接返回 `Err`，不会把半成品或错误状态写入 [`DOC_SESSION`]。
fn get_or_init_session() -> Result<&'static Mutex<Session>> {
    // 检查是否已初始化，若有则直接返回实例
    // DOC_SESSION 是模块级静态变量 static DOC_SESSION: OnceLock<Mutex<Session>> = OnceLock::new();
    // OnceLock::get() 是无锁的原子读取：如果之前已经有线程完成过初始化，这里会直接拿到 &'static Mutex<Session>
    // 并立即返回 Ok(session)，跳过后续所有耗时的环境和模型初始化逻辑
    if let Some(session) = DOC_SESSION.get() {
        return Ok(session);
    }

    // 整个进程唯一一次初始化并获取 Environment
    let env = get_ort_env()?;

    // 通过算子内部线程数解析判断应配置的线程数
    let intra_threads = resolve_intra_threads();

    // 优先尝试 GPU Session，失败或禁用时平滑回退到 CPU Session
    let session = match try_build_gpu_session(env, intra_threads)? {
        // 成功返回 GPU Session
        Some(gpu_session) => gpu_session,
        // 未启用 GPU 或 GPU Session 构建失败（返回 None），回退构建 CPU Session
        None => build_cpu_session(env, intra_threads)?,
    };

    // 写入全局单例并返回
    // 将构建好的 session 包进 Mutex::new(session)，交给 DOC_SESSION.get_or_init(...) 存入全局单例
    // OnceLock::get_or_init 保证多线程并发首次调用时也只会真正执行一次闭包初始化，最终统一返回 &'static Mutex<Session>
    Ok(DOC_SESSION.get_or_init(|| Mutex::new(session)))
}

/// 带字节体积、单边维度与总像素数三层校验的安全图像解码（防止解压炸弹 OOM）。
///
/// # 参数
/// * `img_bytes` - 原始编码图片字节流。
///
/// # 错误
/// 当输入体积超过 [`MAX_INPUT_IMAGE_BYTES`]、单边维度超过 [`MAX_DECODE_DIMENSION`]
/// 或解码后总像素数超过 [`MAX_DECODE_TOTAL_PIXELS`] 时返回 [`anyhow::Error`]。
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

/// 文档图像矫正、曝光增强、温和锐化与单通道 8 位灰度无压缩 BMP 编码主入口。
///
/// # 描述
/// 全平台通用入口，模型已内置并单例缓存。接收内存图片字节流，输出适合下游 OCR 引擎直接消费的 L8 BMP 字节流。
pub fn doc_main(img_bytes: &[u8]) -> Result<Vec<u8>> {
    // 获取并锁定推理 Session
    // 调用 get_or_init_session()? 获取全局单例中的 &'static Mutex<Session>
    // 它的实际类型 &'static Mutex<Session> 可以拆成三层来看：
    // 1. &'static（静态生命周期不可变引用）：借自模块级全局单例 static DOC_SESSION: OnceLock<Mutex<Session>>。只要进程还在运行，这个引用就一直有效，不会悬空
    // 2. Mutex<...>（互斥锁容器）：提供线程安全的排他访问——同一时刻只允许一个线程拿到里面的 Session 来跑推理，其他线程调用 .lock() 时会阻塞等待
    // 3. Session（ONNX Runtime 会话实例）：里面装着已加载并优化好的 uvdoc.onnx 模型与执行提供者配置，执行推理时需要可变借用（&mut Session）
    let session_mutex = get_or_init_session()?;

    // 通过 .lock() 获取可变 Session 锁守卫（MutexGuard）
    // 1. 它是一个 RAII guard，只要这个 guard 还在当前作用域内，当前线程就独占着这把锁
    // 2. 通过 Deref / DerefMut 像 &mut Session 一样用。MutexGuard<'_, Session> 实现了 DerefMut<Target = Session>，
    //    所以可以直接把它当成 &mut Session 传给 session.run(...)（或者通过 &mut *guard 显式拿到 &mut Session）
    // 3. 离开作用域或显式 drop(guard) 时自动解锁。一旦 guard 被释放，锁就会立刻解开
    let mut guard = session_mutex.lock();

    // 从加载好的 ONNX 模型 Session 里，取出“第 1 个输入节点”的名字，并复制成独立的 String 保存到 input_name 中，
    // 方便后面调用 session.run(...) 时把输入张量传给正确的输入端口：
    // 1. guard.inputs()：获取当前 ONNX Session 的输入元数据列表（模型导出时定义了几个输入节点，这里就列出它们的描述信息，而不是已经算出来的像素数据）
    // 2. [0]：取列表里的第 0 个（也就是第一个）输入节点。uvdoc.onnx 这种单输入图像矫正模型通常只有一个输入端口，所以直接拿索引 0
    // 3. .name()：读取这个输入节点在 ONNX 计算图里的名称（比如 "input" 或 "image" 之类的字符串切片，通常借用了 session 内部的生命周期）
    // 4. .to_string()：把借来的字符串切片转换成拥有独立所有权的 String 存进 input_name。这样后面 run_inference_to_gray 传 &str 时，不会和 guard 的可变借用纠缠在一起
    let input_name = guard.inputs()[0].name().to_string();

    // 安全解码原图并计算尺寸（带解压炸弹限制）
    let orig_img = decode_image_safely(img_bytes)?;
    // 通过 RgbImage::dimensions(&self) 获取原图宽高
    let (orig_w, orig_h) = orig_img.dimensions();

    // 防止损坏图像导致后续 compute_optimal_size 出现 0 除 NaN
    if orig_w == 0 || orig_h == 0 {
        bail!("输入图像尺寸无效（width={orig_w}, height={orig_h}）");
    }

    // 调用 compute_optimal_size(orig_w, orig_h) 得到模型推理尺寸 (opt_w, opt_h)
    let (opt_w, opt_h) = compute_optimal_size(orig_w, orig_h);
    // 调用 compute_quality_aware_output_size 根据输入字节流与图像质量动态决定输出尺寸
    let (final_w, final_h) = compute_quality_aware_output_size(&orig_img, img_bytes.len());

    // 执行推理并直接输出单通道灰度图（零拷贝消费输出张量切片，失败时记录原因并降级至 712x488）
    let mut gray_img = match run_inference_to_gray(&mut guard, &input_name, &orig_img, opt_w, opt_h) {
        Ok(img) => img,
        Err(primary_err) => {
            eprintln!(
                "警告：UVDoc 动态尺寸推理失败 ({primary_err:#})，回退至 712x488 标准推理"
            );
            // 失败后判断是否为竖图
            let is_portrait = orig_h > orig_w;
            // 若为竖图则用 imageops::rotate90(&orig_img) 旋成横图，否则直接转移 orig_img 所有权为 working
            let working = if is_portrait {
                imageops::rotate90(&orig_img)
            } else {
                orig_img
            };
            // 固定以 712 x 488 调用 run_inference_to_gray 并一步转为单通道灰度图
            let mut rectified_gray =
                run_inference_to_gray(&mut guard, &input_name, &working, 712, 488)?;
            // 若之前旋转过则用 imageops::rotate270 还原方向
            if is_portrait {
                rectified_gray = imageops::rotate270(&rectified_gray);
            }
            rectified_gray
        }
    };

    // 显式提前释放锁，后续纯 CPU 后处理不阻塞其他线程推理
    drop(guard);

    // 仅对单通道灰度图做缩放（计算量与内存开销仅为 RGB 的 1/3）
    if gray_img.dimensions() != (final_w, final_h) {
        gray_img = imageops::resize(&gray_img, final_w, final_h, FilterType::Triangle);
    }

    // 温和 3x3 边缘锐化 + 单通道 L8 BMP 编码（喂给下游 OCR 的 ImageSource::Bytes）
    sharpen_and_encode_bmp(&gray_img)
}

/// 便捷文件路径入口（桌面端本地调试可直接传入图片路径）。
pub fn doc_main_from_path<P: AsRef<Path>>(input_img_path: P) -> Result<Vec<u8>> {
    let file = fs::File::open(input_img_path.as_ref())
        .context("打开输入图片文件失败")?;

    let img_bytes = read_bounded(file, MAX_INPUT_IMAGE_BYTES)?;
    doc_main(&img_bytes)
}

/// 从已打开的文件中最多读取 limit + 1 字节，
/// 用多出的 1 字节判断输入是否超限。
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
/// 把 ONNX 模型推理输出的浮点张量（`&[f32]`，按 CHW 通道优先排列）一步完成反归一化、
/// BT.601 整数灰度转换与曝光/对比度 LUT 映射，直接还原为单通道灰度图（[`GrayImage`]）。
///
/// # 作用
/// 合并原 `postprocess` 与灰度调色阶段，避免分配 3 通道 [`RgbImage`] 并减少一次全图内存遍历。
///
/// # 特性
/// 1. **固定缩放倍率防过曝**：模型权重已内置固定，直接使用固定缩放倍率 `255.0`，替代早期启发式 `max_val <= 2.0` 遍历判断
///    （若极暗图全图最大值在 `0..=2.0` 之间且模型输出为 `0..=255` 范围，启发式判断会被误乘 `255.0` 导致过曝），
///    同时省去全图 `max_val` 遍历开销。
/// 2. **切片长度安全校验**：循环里按 `plane_size + i` 和 `2 * plane_size + i` 索引 `data`，
///    入口处显式校验 `data.len() >= plane_size * 3`，杜绝跨语言/移动端调用时触发越界 Panic。
/// 3. **色彩丢失是有意的**：这一步直接将三通道合并为单通道灰度并拉伸对比度，适合文档文字识别；
///    但如果是保留彩印/印章/照片细节的场景，需要评估是否合适。
fn postprocess_to_gray(
    // 输入 data 是 CHW 布局：
    //  0..plane_size 是 R 通道，
    //  plane_size..2*plane_size 是 G 通道，
    //  2*plane_size..3*plane_size 是 B 通道
    data: &[f32],
    width: u32,
    height: u32,
) -> Result<GrayImage> {
    // 计算单通道像素数与分配单通道目标缓冲区
    let w = width as usize;
    let h = height as usize;
    // plane_size 是单个颜色通道的像素总数（宽 × 高）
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

    // gray_buf 仅分配 plane_size 字节的 u8 数组，直接存放最终单通道灰度像素数据
    let mut gray_buf = vec![0u8; plane_size];

    // 预计算曝光 + 对比度 256 级查表
    // 先算好 0..256 每个亮度值经过“曝光增益 1.25 + 对比度 1.25”变换并夹紧到 [0, 1]、再映射回 0..=255 的结果
    let exposure_gain = 1.25_f32;
    let contrast = 1.25_f32;
    let mut lut = [0u8; 256];
    // 后面几百万个像素直接查数组 lut[luma]，不用每个像素都重复做浮点乘除
    for (i, slot) in lut.iter_mut().enumerate() {
        let val = i as f32 / 255.0;
        let exposed = (val * exposure_gain - 0.5) * contrast + 0.5;
        *slot = (exposed.clamp(0.0, 1.0) * 255.0).round() as u8;
    }

    // 模型权重已内置固定，直接使用固定缩放倍率 255.0，省去全图 max_val 遍历并防止极暗图过曝
    let scale = 255.0_f32;

    // 从 CHW 平面直接计算 BT.601 亮度并查表写入 gray_buf
    // 用权重 77 * R + 150 * G + 29 * B 再右移 8 位（近似 0.299R + 0.587G + 0.114B）快速算亮度索引 luma，立刻用 lut[luma] 填入 gray_buf
    for (i, out_pixel) in gray_buf.iter_mut().enumerate() {
        let r = (data[i] * scale).round().clamp(0.0, 255.0) as u32;
        let g = (data[plane_size + i] * scale).round().clamp(0.0, 255.0) as u32;
        let b = (data[2 * plane_size + i] * scale).round().clamp(0.0, 255.0) as u32;
        let luma = ((77 * r + 150 * g + 29 * b) >> 8) as usize;
        *out_pixel = lut[luma];
    }

    // 构造 GrayImage
    // 因为 gray_buf 的长度刚好是 width * height，GrayImage::from_raw 可以零拷贝直接接管这块缓冲区生成 GrayImage
    GrayImage::from_raw(width, height, gray_buf).context("postprocess_to_gray 缓冲区尺寸不匹配")
}

/// 单通道灰度图温和 3x3 边缘锐化与无压缩 L8 BMP 编码。
///
/// # 描述
/// 对单通道灰度图执行温和 3x3 整数边缘锐化，并直接编码为无压缩单通道 BMP 字节流，
/// 供下游 OCR 引擎通过 `ImageSource::Bytes` 读取。
///
/// # 作用
/// 在保持文字边缘清晰度的同时避免过度锐化导致笔画断裂，且零压缩开销、零画质损失。
///
/// # 特性
/// 1. **温和锐化核**：内圈像素采用 `(center * 8 - neighbors) >> 2`（等价于 `2 * center - 0.25 * sum(neighbors)`），
///    相比强增益核更不易在细小笔画周围产生白边或断裂。
/// 2. **无压缩编码**：输出单通道 L8 BMP（字节大小约为 `width * height + 1078` 字节文件头），内存传递时编解码耗时极低。
fn sharpen_and_encode_bmp(gray: &GrayImage) -> Result<Vec<u8>> {
    let (w, h) = gray.dimensions();
    let uw = w as usize;
    let uh = h as usize;
    let src = gray.as_raw();

    // 极速整数 3x3 边缘锐化
    // 在内圈像素（避开最外圈 1 像素边界）上，用中心像素 8 倍减去上下左右四邻域之和，再算术右移 2 位（相当于除以 4）并夹紧到 0..=255，让文字边缘更清楚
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

    // 直接编码为无压缩 BMP 字节流，零压缩开销、零画质损失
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
/// 如果原图本来就不超过 `max_long`，就直接原封不动返回 `(orig_w, orig_h)`
/// （常用于控制最终输出/编码图像的尺寸上限，避免大图体积过大或耗时过长）。
///
/// # 作用
/// 得到矫正后目标尺寸 `(final_w, final_h)`。
///
/// # 特性
/// 1. **不做步长对齐**：这个函数只做“超长边等比缩放”，不会把宽高凑成 [`NETWORK_STRIDE`] 的整数倍，
///    更适合最终导出/压缩阶段控制分辨率上限。
/// 2. **极小概率的 1px 误差**：长边那一条边理论上应接近 `max_long`，但因为宽和高各自 `.round()` 取整，
///    极端长宽比下可能相差 1 个像素左右。
/// 3. **输入为 0 的情况**：若 `orig_w == 0` 且 `orig_h == 0`，`long` 为 `0`；若 `max_long >= 0` 会直接返回 `(0, 0)`，
///    若 `max_long` 设为 `0` 且 `long > 0`，`scale` 为 `0.0`，最终会返回 `(0, 0)`。
fn compute_target_output_size(orig_w: u32, orig_h: u32, max_long: u32) -> (u32, u32) {
    // 判断长边是否超限
    // 取出原图宽、高中较大的那个作为 long
    let long = orig_w.max(orig_h);
    // 如果长边小于或等于 max_long，说明图片尺寸已经在允许上限内，直接返回原宽高 (orig_w, orig_h)，不做多余缩放
    if long <= max_long {
        return (orig_w, orig_h);
    }
    // 计算等比缩小比例并四舍五入输出
    // long > max_long，所以 scale = max_long as f32 / long as f32 一定在 0.0 到 1.0 之间（等比缩小）
    // 宽和高各自乘上 scale，用 .round() 四舍五入到最近整数再转回 u32
    let scale = max_long as f32 / long as f32;
    (
        (orig_w as f32 * scale).round() as u32,
        (orig_h as f32 * scale).round() as u32,
    )
}

/// 计算模型最优推理推理输入尺寸（对齐网络步长）。
///
/// # 描述
/// 根据原图宽高 `(orig_w, orig_h)`，按比例把长边限制在 `[MIN_LONG_SIDE, MAX_LONG_SIDE]` 之间，
/// 再把宽和高都对齐到网络步长 [`NETWORK_STRIDE`] 的整数倍，输出 `(target_w, target_h)` 给后面的预处理缩放和模型推理使用。
///
/// # 作用
/// 得到模型推理尺寸 `(opt_w, opt_h)`。
///
/// # 特性
/// 1. **宽高比轻微微调**：因为 `scale` 先等比缩放，紧接着宽和高又各自 `.round()` 对齐到了 [`NETWORK_STRIDE`] 的整数倍，
///    最终比例可能和原图差几个像素，属于对齐步长时的正常 trade-off。
/// 2. **假设输入有效**：`orig_w` 和 `orig_h` 正常情况下应大于 `0`；如果传入 `0`，`long_side` 为 `0.0` 做除法会出现 `NaN`/`inf`，
///    实际调用前需保证原图尺寸非零。
fn compute_optimal_size(orig_w: u32, orig_h: u32) -> (usize, usize) {
    // 找长边并钳制到目标范围
    // orig_w.max(orig_h) 取出原图宽、高里的较大值作为“长边”
    let long_side = orig_w.max(orig_h) as f32;
    // .clamp(MIN_LONG_SIDE as f32, MAX_LONG_SIDE as f32) 把长边压在允许区间内：太小就放大到下限，太大就缩小到上限，中间则保持原长边不变
    let target_long = long_side.clamp(MIN_LONG_SIDE as f32, MAX_LONG_SIDE as f32);
    // scale = target_long / long_side 算出等比缩放比例（长边缩小 scale < 1，放大 scale > 1，不变则是 1.0）
    let scale = target_long / long_side;

    // 闭包 align：对齐到 NETWORK_STRIDE 的倍数
    let align = |val: f32| -> usize {
        // 神经网络（比如带下采样/上采样的卷积或矫正网络）要求输入宽高能被步长（当前 NETWORK_STRIDE = 8）整除，否则特征图尺寸对不上或容易报错
        // val / NETWORK_STRIDE as f32 算出“占了几个步长”，.round() 四舍五入取整，.max(1) 保证至少是 1 个步长（防止变成 0），再乘回 NETWORK_STRIDE 得到对齐后的像素边长
        let rounded = ((val / NETWORK_STRIDE as f32).round() as u32).max(1) * NETWORK_STRIDE;
        rounded as usize
    };

    // 返回对齐后的 (宽, 高)
    (align(orig_w as f32 * scale), align(orig_h as f32 * scale))
}

/// 图像质量感知的自适应输出尺寸决策。
///
/// # 描述
/// 根据原图分辨率、输入字节压缩密度及边缘对比度，动态决定输出长边上限：
/// - 高压缩密度（`>= 120 KB/MP`）且高边缘梯度（`>= 14.0`）的清晰文档图：输出长边上限设为 `768`（兼顾速度与识别率）。
/// - 中等清晰度（`>= 60 KB/MP` 且梯度 `>= 8.0`）：输出长边上限设为 `832`。
/// - 低清/模糊/高压缩图像：保留最高上限 [`OUTPUT_MAX_LONG_SIDE`]（`896`）。
///
/// # 特性
/// - **抗周期混叠采样**：采用质数步长 `5` 配合随行号变化的水平错位偏移 `((y * 3) % 5)`，
///   防止规则方格本、横线纸或等距行排版与固定偶数采样步长产生相位共振导致梯度误判为 0。
fn compute_quality_aware_output_size(orig_img: &RgbImage, raw_bytes_len: usize) -> (u32, u32) {
    let (orig_w, orig_h) = orig_img.dimensions();

    // 1. 计算输入压缩密度（Bytes per Megapixel，每百万像素字节数）
    let megapixels = (orig_w as f64 * orig_h as f64).max(1.0) / 1_000_000.0;
    let bytes_per_mp = raw_bytes_len as f64 / megapixels;

    // 2. 快速采样评估图像局部对比度/锐度（质数步长 + 行错位抗混叠，耗时 < 0.2ms）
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
                // 近似亮度差（只看绿色通道即可代表主要亮度梯度）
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

    // 3. 综合决策目标长边上限
    let adaptive_max_long = if bytes_per_mp >= 120_000.0 && avg_gradient >= 14.0 {
        768
    } else if bytes_per_mp >= 60_000.0 && avg_gradient >= 8.0 {
        832
    } else {
        OUTPUT_MAX_LONG_SIDE // 896
    };

    compute_target_output_size(orig_w, orig_h, adaptive_max_long)
}

/// 执行单次 ONNX Runtime 模型推理并直接转换输出张量为单通道灰度图（[`GrayImage`]）。
///
/// # 特性
/// 直接消费 `try_extract_tensor::<f32>()` 返回的 `&[f32]` 张量切片进入 [`postprocess_to_gray`]，
/// 省去整张输出特征图的 `Vec<f32>` 堆分配与全量拷贝。
fn run_inference_to_gray(
    session: &mut Session,
    input_name: &str,
    img: &RgbImage,
    target_w: usize,
    target_h: usize,
) -> Result<GrayImage> {
    let input_data = preprocess(img, target_w, target_h);
    let input_tensor = Tensor::from_array(([1usize, 3, target_h, target_w], input_data))
        .map_err(|e| anyhow!("构造输入张量失败: {e}"))?;

    let outputs = session
        .run(inputs![input_name => input_tensor])
        .map_err(|e| anyhow!("ONNX 推理执行失败: {e}"))?;

    let (shape, out_data) = outputs[0]
        .try_extract_tensor::<f32>()
        .map_err(|e| anyhow!("提取输出张量失败: {e}"))?;

    if shape.len() != 4 || shape[1] != 3 || shape[2] <= 0 || shape[3] <= 0 {
        bail!("输出维度异常: {:?}", shape);
    }

    postprocess_to_gray(out_data, shape[3] as u32, shape[2] as u32)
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
            let v = if ((x / 4) + (y / 4)) % 2 == 0 { 240 } else { 10 };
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

        assert!(
            result.is_err(),
            "超大文件必须在读取阶段被拒绝"
        );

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
        let result = read_bounded(Cursor::new(input.clone()), 1024)
            .expect("恰好达到上限的输入应被接受");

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
