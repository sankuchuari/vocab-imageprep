//! 文本检测与识别模块（基于 RustO / RTen PP-OCRv6 模型）。
//!
//! # 核心特性
//! - **编译期模型内嵌与按需释放**：将检测模型、识别模型与字符字典静态嵌入二进制，首次运行时原子释放至版本及真实有效 UID 隔离缓存目录，
//!   并通过内容哈希、符号链接拒绝、`0700`/`0600` 权限收敛以及跨平台原子替换防止多进程并发缓存污染。
//! - **管线精简加速**：关闭上游 `DOC` 模块已完成的曲面矫正、方向检测等前置模型，启用快速检测框评分过滤低置信度杂点。
//! - **细粒度锁控制**：推理一结束立即释放全局 `Mutex<RustO>` 守卫，字符串拼接与 JSON 序列化不阻塞并发线程推理。

use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    sync::OnceLock,
};

use anyhow::{Context, Result, anyhow};
use parking_lot::Mutex;
use rusto::{
    DetectTextResult, ImageSource, InitializeConfig, OcrRunOptions, PostDetectionOptions,
    PreDetectionOptions, RustO,
};
use crate::{OcrResponse, TextBlock};

/// OCR 入口单张输入图像允许的最大字节数（32 MB，防止超大载荷耗尽内存）。
const MAX_OCR_INPUT_BYTES: usize = 32 * 1024 * 1024;

/// 编译期静态嵌入的 PP-OCRv6 文本检测模型权重字节流。
const OCR_DET_BYTES: &[u8] = include_bytes!("../models/ppocrv6_small_det.rten");
/// 编译期静态嵌入的 PP-OCRv6 文本识别模型权重字节流。
const OCR_REC_BYTES: &[u8] = include_bytes!("../models/ppocrv6_small_rec.rten");
/// 编译期静态嵌入的 PP-OCRv6 字符字典字节流。
const OCR_DICT_BYTES: &[u8] = include_bytes!("../models/ppocrv6_small_dict.txt");

/// 自定义模型缓存根目录覆盖（需在首次初始化前通过 [`set_model_cache_dir`] 设置）。
static CUSTOM_CACHE_DIR: OnceLock<PathBuf> = OnceLock::new();

/// 全局单例缓存：RustO OCR 实例（单进程严格只初始化一次，内部通过 Mutex 保证并发推理线程安全）。
static OCR_INSTANCE: OnceLock<Mutex<RustO>> = OnceLock::new();

/// 查询 OCR 推理引擎是否已完成全局单例初始化。
///
/// 供上层 [`crate::warmup`] 做稳态无锁快路径检查，避免重复创建预热线程。
pub(crate) fn is_warmed_up() -> bool {
    OCR_INSTANCE.get().is_some()
}

/// 设置内置 OCR 模型文件的释放缓存根目录。
///
/// # 描述
/// 将编译期通过 `include_bytes!` 嵌入二进制的检测模型、识别模型和字典释放到指定目录（未设置时默认回退至 `std::env::temp_dir()`），
/// 供 `RustO::initialize` 加载。需在首次调用 [`warmup`] 或推理接口之前设置。
///
/// # 特性
/// 1. **版本与真实有效 UID 隔离**：缓存目录名拼接 `CARGO_PKG_VERSION`；在 Unix 平台下通过 POSIX `geteuid()` 获取不可伪造的有效 UID
///    拼接目录后缀（[`cache_dir_for_uid`]），并将目录权限收紧为 `0700`、缓存文件权限收紧为 `0600`。
/// 2. **防符号链接劫持与跨平台原子替换**：拒绝任何符号链接目录或目标文件；需要更新时通过 `create_new(true)` 创建带 PID 与原子序号的 `.tmp` 临时文件，
///    写完并 `sync_all()` 后调用 [`replace_file_atomically`] 完成原子替换（Unix 使用 `rename`，Windows 使用命名互斥锁 + `MoveFileExW` 覆盖）。
///
/// # 参数
/// * `dir` - 期望存放模型缓存隔离目录的父级根目录路径。
///
/// # 移动端（Android）部署说明
/// 在 Android 环境中，默认临时目录可能无写入权限。上层应用既可调用此接口传入应用私有目录，
/// 也可无需修改 Rust 接口，只需在首次加载 `.so` 库或调用 [`warmup`] / [`ocr_main`] 之前，
/// 通过 `Os.setenv` 将 `TMPDIR` 指向应用私有缓存目录（如 `codeCacheDir`）即可：
///
/// ## Kotlin 调用示例
/// ```kotlin
/// import android.app.Application
/// import android.system.Os
///
/// class MyApplication : Application() {
///     override fun onCreate() {
///         super.onCreate()
///         // 必须在 System.loadLibrary("...") 之前执行
///         Os.setenv("TMPDIR", codeCacheDir.absolutePath, true)
///     }
/// }
/// ```
///
/// ## Java 调用示例
/// ```java
/// import android.app.Application;
/// import android.system.Os;
///
/// public class MyApplication extends Application {
///     @Override
///     public void onCreate() {
///         super.onCreate();
///         try {
///             // 必须在 System.loadLibrary("...") 之前执行
///             Os.setenv("TMPDIR", getCodeCacheDir().getAbsolutePath(), true);
///         } catch (Exception e) {
///             e.printStackTrace();
///         }
///     }
/// }
/// ```
pub fn set_model_cache_dir<P: Into<PathBuf>>(dir: P) {
    let _ = CUSTOM_CACHE_DIR.set(dir.into());
}

/// OCR 引擎预热接口。
///
/// # 作用
/// 触发内部单例初始化，提前将模型释放至缓存目录并加载进内存，供外部 [`crate::warmup`] 统一调用。
///
/// # 错误
/// 当内置模型释放异常或 `RustO::initialize` 加载失败时返回 [`anyhow::Error`]。
pub fn warmup() -> Result<()> {
    get_or_init_ocr().map(|_| ())
}

/// 懒加载与全局单例缓存入口。
///
/// # 作用
/// 保证整个进程内 [`RustO`] OCR 引擎只初始化一次并安全共享（`&'static Mutex<RustO>`）。
///
/// # 返回值
/// 成功时返回 `&'static Mutex<RustO>`（静态生命周期互斥锁包装的引擎引用），失败时返回 [`anyhow::Error`]。
///
/// # 特性
/// 1. **失败不污染单例状态**：[`ensure_embedded_models`] 与 [`RustO::initialize`] 均在 `get_or_init` 之前执行；
///    若中途因权限或磁盘异常失败会直接返回 `Err`，不会将错误状态写入 [`OnceLock`]，允许后续重试。
/// 2. **并发互斥特性**：`detect_text` 需要可变借用（`&mut RustO`），外层通过 [`Mutex`] 保证多线程调用时安全排队，
///    并在推理完成后第一时间释放锁。
fn get_or_init_ocr() -> Result<&'static Mutex<RustO>> {
    if let Some(mutex) = OCR_INSTANCE.get() {
        return Ok(mutex);
    }

    let (det_path, rec_path, dict_path) = ensure_embedded_models()?;
    let config = InitializeConfig::ppv6(det_path, rec_path, dict_path);
    let ocr = RustO::initialize(config).map_err(|e| anyhow!("OCR 引擎初始化失败: {e:#}"))?;

    Ok(OCR_INSTANCE.get_or_init(|| Mutex::new(ocr)))
}

/// 单个识别文本块的结构化输出模型。
#[derive(Debug, Clone, Serialize)]
pub struct TextBlock {
    /// 识别出的单行文本内容。
    pub text: String,
    /// 文本识别置信度分数（范围 `0.0..=1.0`）。
    pub confidence: f32,
    /// 文本框四点顺时针坐标: `[(x1, y1), (x2, y2), (x3, y3), (x4, y4)]`。
    pub box_points: [(f32, f32); 4],
}

/// OCR 识别接口最终序列化的顶层结构。
#[derive(Debug, Clone, Serialize)]
pub struct OcrResponse {
    /// OCR 检测与识别阶段总耗时（毫秒）。
    pub elapsed_ms: u128,
    /// 按换行符拼接的完整识别文本。
    pub full_text: String,
    /// 检出的结构化文本框列表。
    pub blocks: Vec<TextBlock>,
}

/// OCR 文本检测与识别结构化主入口。
///
/// # 作用
/// 接收上游 `DOC` 模块输出的预处理图像字节流（如单通道 L8 BMP），校验输入体积上限后执行 DBNet 文本检测与 CRNN 文本识别，
/// 直接返回包含耗时、全文及文本框坐标的 [`OcrResponse`] 结构体，供 Rust 调用方免去二次 JSON 反序列化。
///
/// # 特性
/// 1. **独立体积门禁**：入口处首先校验 `processed_img_bytes.len() <= MAX_OCR_INPUT_BYTES`，超限直接拒绝，避免触发引擎初始化。
/// 2. **关闭冗余管线**：由于上游 UVDoc 已完成曲面矫正与方向对齐，显式关闭 `auto_unwarp`、`orientation_detection`
///    等内置前置模型，大幅降低推理耗时。
/// 3. **提前释放互斥锁**：`detect_text` 推理一结束立即调用 `drop(guard)` 解锁，后续结果拼接不阻塞其他线程的推理请求。
///
/// # 参数
/// * `processed_img_bytes` - 经过预处理或原始编码的图像字节数组。
///
/// # 返回值
/// 成功时返回包含识别耗时、全文与文本框坐标列表的 [`OcrResponse`]。
///
/// # 错误
/// 当输入体积超过 [`MAX_OCR_INPUT_BYTES`]、引擎初始化失败或文本检测识别失败时返回 [`anyhow::Error`]。
pub fn ocr_main_structured(processed_img_bytes: Vec<u8>) -> Result<OcrResponse> {
    anyhow::ensure!(
        processed_img_bytes.len() <= MAX_OCR_INPUT_BYTES,
        "OCR 输入图像过大（{} bytes，上限 {} bytes）",
        processed_img_bytes.len(),
        MAX_OCR_INPUT_BYTES
    );

    let start = std::time::Instant::now();

    let ocr_mutex = get_or_init_ocr()?;
    let mut guard = ocr_mutex.lock();

    let options = OcrRunOptions {
        auto_unwarp: Some(false),
        layout_reading: Some(false),
        orientation_detection: Some(false),
        line_classification: Some(false),
        pre_detection: Some(PreDetectionOptions {
            target_max_side: Some(960),
            ..Default::default()
        }),
        post_detection: Some(PostDetectionOptions {
            box_threshold: Some(0.6),
            score_mode: Some("fast".to_string()),
            min_side_len: Some(6.0),
            ..Default::default()
        }),
        ..Default::default()
    };

    let result = guard.detect_text(&ImageSource::Bytes(processed_img_bytes), &options)?;

    // 显式提前释放锁，后续纯 CPU 字符串与结构体组装不阻塞其他线程推理
    drop(guard);

    let (full_text, blocks) = match result {
        DetectTextResult::Structured(items) => {
            let mut blocks = Vec::with_capacity(items.len());
            for item in items {
                blocks.push(TextBlock {
                    text: item.text,
                    confidence: item.score,
                    box_points: item.box_points,
                });
            }

            let full_text = blocks
                .iter()
                .map(|b| b.text.as_str())
                .collect::<Vec<_>>()
                .join("\n");

            (full_text, blocks)
        }
        DetectTextResult::Spatial(spatial_text) => (spatial_text, Vec::new()),
    };

    Ok(OcrResponse {
        elapsed_ms: start.elapsed().as_millis(),
        full_text,
        blocks,
    })
}

/// OCR 文本检测与识别主入口（JSON 序列化输出）。
///
/// # 作用
/// 调用 [`ocr_main_structured`] 完成检测与识别，并将结果序列化为 JSON 字符串。
///
/// # 参数
/// * `processed_img_bytes` - 经过预处理或原始编码的图像字节数组。
///
/// # 返回值
/// 成功时返回序列化的 JSON 字符串。
///
/// # 错误
/// 当输入超限、推理失败或 JSON 序列化失败时返回 [`anyhow::Error`]。
pub fn ocr_main(processed_img_bytes: Vec<u8>) -> Result<String> {
    let response = ocr_main_structured(processed_img_bytes)?;
    serde_json::to_string(&response).context("序列化 OCR JSON 结果失败")
}

/// 计算字节切片的 64 位 FNV-1a 内容指纹（零外部依赖，用于校验缓存模型与字典完整性）。
fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

/// 以独占创建（`create_new(true)`）与私有权限（Unix `0600`）创建模型缓存临时文件。
///
/// # 描述
/// 使用 `create_new(true)` 保证若目标路径已存在（包括悬空或指向外部文件的符号链接）时立即返回 `AlreadyExists` 错误，
/// 绝不打开或跟随已有符号链接。
fn create_model_temp_file(path: &Path) -> std::io::Result<fs::File> {
    let mut options = fs::OpenOptions::new();
    options.write(true).create_new(true);

    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }

    options.open(path)
}

/// 跨平台原子替换目标文件。
///
/// # 平台实现细节
/// - **Unix (`#[cfg(unix)]`)**：直接调用 [`std::fs::rename`]，由内核在 POSIX 文件系统上保证目录项原子替换，不跟随符号链接。
/// - **Windows (`#[cfg(windows)]`)**：通过会话级命名互斥锁 `Local\vocab_imageprep_model_cache_replace_v1` 序列化跨进程替换操作，
///   并调用 Win32 `MoveFileExW`（`MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH`）配合指数退避重试，
///   安全覆盖已存在的目标文件且不产生目标文件短暂消失的空窗期。
///
/// # 参数
/// * `source` - 已写入完整数据并刷盘的临时文件路径。
/// * `destination` - 最终模型缓存目标文件路径。
///
/// # 错误
/// 当系统调用失败、互斥锁等待超时或 Windows 瞬时共享冲突重试耗尽时返回 [`std::io::Error`]。
#[cfg(unix)]
fn replace_file_atomically(
    source: &std::path::Path,
    destination: &std::path::Path,
) -> std::io::Result<()> {
    std::fs::rename(source, destination)
}

#[cfg(windows)]
fn replace_file_atomically(source: &Path, destination: &Path) -> std::io::Result<()> {
    use std::ffi::c_void;
    use std::os::windows::ffi::OsStrExt;
    use std::thread;
    use std::time::Duration;

    const MOVEFILE_REPLACE_EXISTING: u32 = 0x1;
    const MOVEFILE_WRITE_THROUGH: u32 = 0x8;

    const ERROR_ACCESS_DENIED: i32 = 5;
    const ERROR_SHARING_VIOLATION: i32 = 32;
    const ERROR_LOCK_VIOLATION: i32 = 33;

    const WAIT_OBJECT_0: u32 = 0x00000000;
    const WAIT_ABANDONED: u32 = 0x00000080;
    const WAIT_TIMEOUT: u32 = 0x00000102;
    const WAIT_FAILED: u32 = 0xFFFFFFFF;

    const MUTEX_WAIT_TIMEOUT_MS: u32 = 30_000;
    const MAX_ATTEMPTS: usize = 8;

    type Handle = *mut c_void;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn MoveFileExW(
            lpExistingFileName: *const u16,
            lpNewFileName: *const u16,
            dwFlags: u32,
        ) -> i32;

        fn CreateMutexW(
            lpMutexAttributes: *const c_void,
            bInitialOwner: i32,
            lpName: *const u16,
        ) -> Handle;

        fn WaitForSingleObject(hHandle: Handle, dwMilliseconds: u32) -> u32;

        fn ReleaseMutex(hMutex: Handle) -> i32;

        fn CloseHandle(hObject: Handle) -> i32;
    }

    let source_wide: Vec<u16> = source
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();

    let destination_wide: Vec<u16> = destination
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();

    let mutex_name: Vec<u16> = "Local\\vocab_imageprep_model_cache_replace_v1"
        .encode_utf16()
        .chain(std::iter::once(0))
        .collect();

    // SAFETY: mutex_name 为以 NUL 结尾的有效 UTF-16 宽字符串。
    let mutex = unsafe { CreateMutexW(std::ptr::null(), 0, mutex_name.as_ptr()) };

    if mutex.is_null() {
        return Err(std::io::Error::last_os_error());
    }

    // SAFETY: mutex 为 CreateMutexW 返回的有效内核对象句柄。
    let wait_result = unsafe { WaitForSingleObject(mutex, MUTEX_WAIT_TIMEOUT_MS) };

    match wait_result {
        WAIT_OBJECT_0 | WAIT_ABANDONED => {}
        WAIT_TIMEOUT => {
            // SAFETY: 关闭已持有的有效互斥锁句柄。
            unsafe {
                CloseHandle(mutex);
            }

            return Err(std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                "等待模型缓存跨进程互斥锁超时",
            ));
        }
        WAIT_FAILED => {
            let error = std::io::Error::last_os_error();

            // SAFETY: 关闭已持有的有效互斥锁句柄。
            unsafe {
                CloseHandle(mutex);
            }

            return Err(error);
        }
        other => {
            // SAFETY: 关闭已持有的有效互斥锁句柄。
            unsafe {
                CloseHandle(mutex);
            }

            return Err(std::io::Error::other(format!(
                "等待模型缓存互斥锁失败，Windows 状态码: {other:#x}"
            )));
        }
    }

    let operation_result = (|| -> std::io::Result<()> {
        for attempt in 0..MAX_ATTEMPTS {
            // SAFETY: source_wide 与 destination_wide 均为以 NUL 结尾的有效 UTF-16 字符串指针。
            let result = unsafe {
                MoveFileExW(
                    source_wide.as_ptr(),
                    destination_wide.as_ptr(),
                    MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH,
                )
            };

            if result != 0 {
                return Ok(());
            }

            let error = std::io::Error::last_os_error();

            let is_retryable = matches!(
                error.raw_os_error(),
                Some(ERROR_ACCESS_DENIED)
                    | Some(ERROR_SHARING_VIOLATION)
                    | Some(ERROR_LOCK_VIOLATION)
            );

            if !is_retryable || attempt + 1 == MAX_ATTEMPTS {
                return Err(error);
            }

            thread::sleep(Duration::from_millis(10 * (attempt as u64 + 1)));
        }

        Err(std::io::Error::other(
            "原子替换模型缓存文件失败：重试次数已耗尽",
        ))
    })();

    // SAFETY: 当前线程正持有该互斥锁的所有权。
    let release_result = unsafe { ReleaseMutex(mutex) };

    let release_error = if release_result == 0 {
        Some(std::io::Error::last_os_error())
    } else {
        None
    };

    // SAFETY: 释放句柄资源。
    unsafe {
        CloseHandle(mutex);
    }

    match (operation_result, release_error) {
        (Err(error), _) => Err(error),
        (Ok(()), Some(error)) => Err(error),
        (Ok(()), None) => Ok(()),
    }
}

/// 原子写入模型缓存文件。
///
/// # 安全约束
/// 1. **目标校验**：目标文件若为符号链接或非普通文件（如目录），直接拒绝写入。
/// 2. **独占临时文件**：通过 [`create_model_temp_file`]（`create_new(true)` + Unix `0600`）创建唯一临时文件（`.<name>.<pid>.<seq>.tmp`），
///    禁止跟随或覆盖已有文件。
/// 3. **刷盘与原子替换**：数据写入完成并调用 `sync_all()` 落盘后，通过 [`replace_file_atomically`] 原子替换目标文件；
///    任何中途错误均自动清理临时文件，不留脏数据。
///
/// # 参数
/// * `cache_dir` - 模型缓存目录路径。
/// * `name` - 目标缓存文件名（如 `"ppocrv6_small_det.rten"`）。
/// * `data` - 待写入的模型或字典原始字节切片。
///
/// # 返回值
/// 成功时返回最终目标文件的 [`PathBuf`]。
///
/// # 错误
/// 当目标为符号链接/目录、临时文件碰撞耗尽重试次数、写入刷盘失败或原子替换失败时返回 [`anyhow::Error`]。
fn write_model_atomically(cache_dir: &Path, name: &str, data: &[u8]) -> Result<PathBuf> {
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    let target_path = cache_dir.join(name);

    match fs::symlink_metadata(&target_path) {
        Ok(meta) => {
            anyhow::ensure!(
                !meta.file_type().is_symlink(),
                "拒绝写入符号链接目标文件: {}",
                target_path.display()
            );
            anyhow::ensure!(
                meta.is_file(),
                "模型缓存目标不是普通文件: {}",
                target_path.display()
            );
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(err) => {
            return Err(err)
                .with_context(|| format!("读取模型缓存目标元数据失败: {}", target_path.display()));
        }
    }

    let mut last_error = None;

    for _ in 0..32 {
        let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let temp_path = cache_dir.join(format!(".{name}.{}.{}.tmp", std::process::id(), seq));

        let mut file = match create_model_temp_file(&temp_path) {
            Ok(file) => file,
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
                last_error = Some(err);
                continue;
            }
            Err(err) => {
                return Err(err)
                    .with_context(|| format!("创建临时模型文件失败: {}", temp_path.display()));
            }
        };

        let write_result = (|| -> std::io::Result<()> {
            file.write_all(data)?;
            file.sync_all()?;
            Ok(())
        })();

        drop(file);

        if let Err(err) = write_result {
            let _ = fs::remove_file(&temp_path);
            return Err(err)
                .with_context(|| format!("写入临时模型文件失败: {}", temp_path.display()));
        }

        if let Err(err) = replace_file_atomically(&temp_path, &target_path) {
            let _ = fs::remove_file(&temp_path);
            return Err(err)
                .with_context(|| format!("原子替换模型缓存文件失败: {}", target_path.display()));
        }

        return Ok(target_path);
    }

    Err(last_error.unwrap_or_else(|| std::io::Error::other("临时文件重试次数耗尽")))
        .context("无法创建唯一的模型临时文件")
}

/// 计算指定版本号与有效用户 ID（UID）对应的隔离模型缓存目录路径。
///
/// # 安全性说明
/// 本函数仅使用调用方传入的可信内核态 `uid` 数值拼接路径，绝不读取外部可篡改的 `UID` 或 `USER` 环境变量。
///
/// # 参数
/// * `base_dir` - 缓存根目录（如系统临时目录或自定义存储目录）。
/// * `version` - 当前 crate 版本号（通常传入 `env!("CARGO_PKG_VERSION")`）。
/// * `uid` - 当前进程有效用户 ID（通常由 [`current_effective_uid`] 提供）。
#[cfg(unix)]
fn cache_dir_for_uid(base_dir: &Path, version: &str, uid: u32) -> PathBuf {
    base_dir.join(format!("vocab_imageprep_models_v{version}_u{uid}"))
}

/// 获取当前进程在操作系统内核中的有效用户 ID（Effective UID）。
///
/// # 安全性说明
/// 通过 POSIX 标准系统调用 `geteuid()` 直接向内核查询真实有效 UID，
/// 避免信任可被环境变量注入修改的 `UID` 或 `USER` 字符串。
#[cfg(unix)]
fn current_effective_uid() -> u32 {
    unsafe extern "C" {
        fn geteuid() -> u32;
    }
    // SAFETY: geteuid() 是无副作用的只读 POSIX 系统调用，不会失败且不涉及内存解引用。
    unsafe { geteuid() }
}

/// 将内置模型与字典按版本与用户隔离策略释放至指定根目录。
///
/// # 描述
/// 独立于全局单例 [`CUSTOM_CACHE_DIR`] 的可参数化释放入口，既服务于 [`ensure_embedded_models`]，
/// 也支持跨进程/多上下文隔离测试在独立临时目录中并发验证缓存行为。
///
/// # 参数
/// * `base_dir` - 指定的缓存父级根目录。
///
/// # 返回值
/// 成功时依次返回 `(det_path, rec_path, dict_path)` 本地文件路径元组。
///
/// # 错误
/// 当目录创建失败、目标目录或文件为符号链接、权限设置失败或原子写入失败时返回 [`anyhow::Error`]。
fn extract_embedded_models_to(base_dir: &Path) -> Result<(PathBuf, PathBuf, PathBuf)> {
    #[cfg(unix)]
    let cache_dir = cache_dir_for_uid(base_dir, env!("CARGO_PKG_VERSION"), current_effective_uid());

    #[cfg(not(unix))]
    let cache_dir = base_dir.join(format!(
        "vocab_imageprep_models_v{}",
        env!("CARGO_PKG_VERSION")
    ));

    if !cache_dir.exists() {
        fs::create_dir_all(&cache_dir).context("创建临时模型缓存目录失败")?;
    }

    let dir_meta = fs::symlink_metadata(&cache_dir).context("读取模型缓存目录元数据失败")?;
    anyhow::ensure!(
        !dir_meta.file_type().is_symlink() && dir_meta.is_dir(),
        "模型缓存路径异常（拒绝符号链接）: {}",
        cache_dir.display()
    );
    #[cfg(unix)]
    set_private_cache_dir_permissions(&cache_dir)?;

    let write_if_needed = |name: &str, data: &[u8]| -> Result<PathBuf> {
        let path = cache_dir.join(name);
        let expected_hash = fnv1a_64(data);

        let need_write = match fs::symlink_metadata(&path) {
            Ok(meta) => {
                anyhow::ensure!(
                    !meta.file_type().is_symlink(),
                    "模型缓存文件是符号链接: {}",
                    path.display()
                );
                anyhow::ensure!(
                    meta.is_file(),
                    "模型缓存文件不是普通文件: {}",
                    path.display()
                );

                if meta.len() != data.len() as u64 {
                    true
                } else {
                    match fs::read(&path) {
                        Ok(existing) => fnv1a_64(&existing) != expected_hash,
                        Err(_) => true,
                    }
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => true,
            Err(err) => {
                return Err(err)
                    .with_context(|| format!("读取模型缓存文件元数据失败: {}", path.display()));
            }
        };

        if need_write {
            write_model_atomically(&cache_dir, name, data)?;
        }
        Ok(path)
    };

    let det = write_if_needed("ppocrv6_small_det.rten", OCR_DET_BYTES)?;
    let rec = write_if_needed("ppocrv6_small_rec.rten", OCR_REC_BYTES)?;
    let dict = write_if_needed("ppocrv6_small_dict.txt", OCR_DICT_BYTES)?;

    Ok((det, rec, dict))
}

/// 在 Unix 平台下将模型缓存隔离目录权限收紧为 `0700`（仅所有者可读写执行）。
#[cfg(unix)]
fn set_private_cache_dir_permissions(path: &Path) -> Result<()> {
    use std::os::unix::fs::PermissionsExt;

    fs::set_permissions(path, fs::Permissions::from_mode(0o700))
        .with_context(|| format!("设置模型缓存目录权限失败: {}", path.display()))?;

    Ok(())
}

/// 内置 OCR 模型文件按需释放与版本隔离缓存。
///
/// # 作用
/// 根据是否通过 [`set_model_cache_dir`] 配置了 [`CUSTOM_CACHE_DIR`]，选择对应根目录并委托 [`extract_embedded_models_to`]
/// 完成安全释放与校验，返回检测模型、识别模型与字典的本地文件路径供 `RustO::initialize` 加载。
fn ensure_embedded_models() -> Result<(PathBuf, PathBuf, PathBuf)> {
    match CUSTOM_CACHE_DIR.get() {
        Some(dir) => extract_embedded_models_to(dir),
        None => extract_embedded_models_to(&std::env::temp_dir()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ensure_embedded_models_extraction_and_cleanup() {
        let (det_path, rec_path, dict_path) =
            ensure_embedded_models().expect("释放内置 OCR 模型与字典应成功");

        // 1. 验证路径包含当前 crate 版本号隔离目录（兼容 Unix 下拼接用户后缀）
        let expected_prefix = format!("vocab_imageprep_models_v{}", env!("CARGO_PKG_VERSION"));
        assert!(
            det_path
                .parent()
                .and_then(|p| p.file_name())
                .and_then(|n| n.to_str())
                .is_some_and(|name| name.starts_with(&expected_prefix)),
            "缓存目录应以版本号隔离目录名开头: {:?}",
            det_path
        );

        // 2. 验证释放后的文件字节长度与内容均与内置常量一致
        let det_disk = fs::read(&det_path).expect("读取释放的 det 模型失败");
        let rec_disk = fs::read(&rec_path).expect("读取释放的 rec 模型失败");
        let dict_disk = fs::read(&dict_path).expect("读取释放的 dict 字典失败");

        assert_eq!(det_disk.len(), OCR_DET_BYTES.len());
        assert_eq!(rec_disk.len(), OCR_REC_BYTES.len());
        assert_eq!(dict_disk, OCR_DICT_BYTES);

        // 3. 验证缓存目录中没有残留临时文件
        let cache_dir = det_path.parent().unwrap();

        for entry in fs::read_dir(cache_dir).unwrap() {
            let entry = entry.unwrap();
            let name = entry.file_name();
            let name = name.to_string_lossy();

            assert!(!name.ends_with(".tmp"), "不应残留临时文件: {}", name);
        }
    }

    #[test]
    fn test_fnv1a_hash_consistency() {
        assert_eq!(fnv1a_64(b"hello"), fnv1a_64(b"hello"));
        assert_ne!(fnv1a_64(b"hello"), fnv1a_64(b"world"));
    }

    #[test]
    fn test_ocr_response_json_schema() {
        let resp = OcrResponse {
            elapsed_ms: 42,
            full_text: "hello\nworld".to_string(),
            blocks: vec![TextBlock {
                text: "hello".to_string(),
                confidence: 0.98,
                box_points: [(0.0, 0.0), (10.0, 0.0), (10.0, 5.0), (0.0, 5.0)],
            }],
        };

        let json_str = serde_json::to_string(&resp).expect("序列化 OcrResponse 应成功");
        let parsed: serde_json::Value =
            serde_json::from_str(&json_str).expect("反序列化校验 JSON 结构应成功");

        assert_eq!(parsed["elapsed_ms"], 42);
        assert_eq!(parsed["full_text"], "hello\nworld");
        assert_eq!(parsed["blocks"][0]["text"], "hello");
        assert_eq!(parsed["blocks"][0]["box_points"][1][0], 10.0);
    }

    /// 安全测试：验证 OCR 公开入口拒绝超大输入。
    ///
    /// 漏洞背景：
    /// ocr_main_structured 接受外部 Vec<u8>，
    /// 当前没有独立的输入体积限制。
    ///
    /// 预期行为：
    /// 超过 MAX_OCR_INPUT_BYTES 的数据必须立即返回错误，
    /// 不应该触发 OCR 模型初始化或推理。
    #[test]
    fn test_ocr_main_rejects_oversized_input() {
        let oversized = vec![0u8; MAX_OCR_INPUT_BYTES + 1];

        let result = ocr_main_structured(oversized);

        assert!(result.is_err(), "OCR 必须拒绝超过输入大小限制的数据");

        let error = result.unwrap_err().to_string();

        assert!(
            error.contains("OCR 输入图像过大"),
            "应该返回输入体积超限错误，实际错误: {}",
            error
        );
    }

    /// 测试：缓存目标是符号链接时，必须拒绝写入，且不能修改链接指向的文件。
    #[cfg(unix)]
    #[test]
    fn test_model_cache_rejects_symlink_target() {
        use std::os::unix::fs::symlink;

        let dir =
            std::env::temp_dir().join(format!("ocr_symlink_target_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let outside_file = dir.join("outside.txt");
        let target_link = dir.join("model.rten");

        fs::write(&outside_file, b"original").unwrap();
        symlink(&outside_file, &target_link).unwrap();

        let result = write_model_atomically(&dir, "model.rten", b"malicious");

        assert!(result.is_err(), "目标是符号链接时必须拒绝写入");
        assert_eq!(
            fs::read(&outside_file).unwrap(),
            b"original",
            "符号链接指向的文件不能被修改"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    // /// 测试：临时文件路径已被符号链接占用时，create_new 必须失败，
    // /// 并且不能覆盖或修改符号链接指向的文件。
    // #[cfg(unix)]
    // #[test]
    // fn test_model_cache_rejects_symlink_temp_file() {
    //     use std::os::unix::fs::symlink;
    //
    //     let dir = std::env::temp_dir().join(format!(
    //         "ocr_symlink_temp_test_{}",
    //         std::process::id()
    //     ));
    //     let _ = fs::remove_dir_all(&dir);
    //     fs::create_dir_all(&dir).unwrap();
    //
    //     let outside_file = dir.join("outside.txt");
    //     let temp_link = dir.join("model.rten.test.tmp");
    //
    //     fs::write(&outside_file, b"original").unwrap();
    //     symlink(&outside_file, &temp_link).unwrap();
    //
    //     let result = fs::OpenOptions::new()
    //         .write(true)
    //         .create_new(true)
    //         .open(&temp_link);
    //
    //     assert!(
    //         result.is_err(),
    //         "create_new 不应打开已经存在的临时符号链接"
    //     );
    //     assert_eq!(
    //         fs::read(&outside_file).unwrap(),
    //         b"original",
    //         "临时符号链接指向的文件不能被修改"
    //     );
    //
    //     let _ = fs::remove_dir_all(&dir);
    // }

    /// 测试：多个线程同时写入同一个模型缓存文件时，
    /// 最终文件必须完整且内容必须等于某个完整写入版本。
    #[test]
    fn test_model_cache_concurrent_atomic_write() {
        use std::sync::Arc;
        use std::thread;

        let dir =
            std::env::temp_dir().join(format!("ocr_concurrent_write_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let dir = Arc::new(dir);
        let mut handles = Vec::new();

        for i in 0..8u8 {
            let dir = Arc::clone(&dir);
            handles.push(thread::spawn(move || {
                let content = vec![i; 1024 * 64];
                write_model_atomically(&dir, "model.rten", &content).expect("并发原子写入应成功");
                content
            }));
        }

        let expected_contents: Vec<Vec<u8>> = handles
            .into_iter()
            .map(|h| h.join().expect("写入线程不能 panic"))
            .collect();

        let actual = fs::read(dir.join("model.rten")).unwrap();

        assert!(
            expected_contents.contains(&actual),
            "最终文件必须是某个线程写入的完整内容，不能出现交错或部分写入"
        );

        // 临时文件应在成功写入后被 rename 消耗，不应残留。
        let leftovers: Vec<_> = fs::read_dir(&*dir)
            .unwrap()
            .filter_map(|entry| entry.ok())
            .filter(|entry| entry.file_name().to_string_lossy().ends_with(".tmp"))
            .collect();

        assert!(leftovers.is_empty(), "不应残留临时文件");

        let _ = fs::remove_dir_all(&*dir);
    }

    /// 测试：目标路径是目录等非普通文件时，必须拒绝写入。
    #[test]
    fn test_model_cache_rejects_non_regular_file() {
        let dir = std::env::temp_dir().join(format!("ocr_non_regular_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let target_dir = dir.join("model.rten");
        fs::create_dir(&target_dir).unwrap();

        let result = write_model_atomically(&dir, "model.rten", b"model data");

        assert!(result.is_err(), "目标为目录时必须拒绝写入");
        assert!(target_dir.is_dir(), "原目录不能被替换");

        let _ = fs::remove_dir_all(&dir);
    }

    /// 测试：Unix 下新建的模型缓存文件权限应为 0600。
    #[cfg(unix)]
    #[test]
    fn test_model_cache_permissions_are_private() {
        use std::os::unix::fs::PermissionsExt;

        let dir = std::env::temp_dir().join(format!(
            "ocr_private_permissions_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let path =
            write_model_atomically(&dir, "model.rten", b"private model").expect("模型写入应成功");

        let mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;

        assert_eq!(mode, 0o600, "模型缓存文件权限应为 0600，不能被其他用户读取");

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn test_model_cache_temp_file_rejects_symlink() {
        use std::os::unix::fs::symlink;

        let dir =
            std::env::temp_dir().join(format!("ocr_temp_symlink_test_{}", std::process::id()));

        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let outside = dir.join("outside.txt");
        let temp = dir.join(".model.rten.test.tmp");

        fs::write(&outside, b"original").unwrap();
        symlink(&outside, &temp).unwrap();

        let result = create_model_temp_file(&temp);

        assert!(result.is_err(), "临时文件路径已存在时必须拒绝创建");

        assert_eq!(
            fs::read(&outside).unwrap(),
            b"original",
            "不能修改符号链接指向的文件"
        );

        assert!(
            fs::symlink_metadata(&temp)
                .unwrap()
                .file_type()
                .is_symlink(),
            "原有符号链接不应被替换"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    /// 测试：指定独立临时根目录并发提取内置模型与字典，验证跨进程/多工作线程隔离与内容完整性。
    #[test]
    fn test_extract_embedded_models_to_isolated_root_concurrently() {
        use std::sync::Arc;
        use std::thread;

        let temp_test_root = std::env::temp_dir().join(format!(
            "vocab_ocr_isolated_root_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&temp_test_root);
        fs::create_dir_all(&temp_test_root).expect("创建测试独立根目录失败");

        let root = Arc::new(temp_test_root);
        let mut handles = Vec::new();

        // 模拟 4 个并发工作单元同时向同一个隔离根目录释放内置模型
        for _ in 0..4 {
            let root_clone = Arc::clone(&root);
            handles.push(thread::spawn(move || {
                extract_embedded_models_to(&root_clone).expect("向独立临时根目录释放模型应成功")
            }));
        }

        let results: Vec<_> = handles
            .into_iter()
            .map(|h| h.join().expect("并发释放线程不应 panic"))
            .collect();

        // 1. 校验所有调用返回完全一致的路径，且均位于 temp_test_root 下
        let (expected_det, expected_rec, expected_dict) = &results[0];
        assert!(expected_det.starts_with(&*root));
        for (det, rec, dict) in &results[1..] {
            assert_eq!(det, expected_det);
            assert_eq!(rec, expected_rec);
            assert_eq!(dict, expected_dict);
        }

        // 2. 校验释放到磁盘的三份文件内容与内置常量字节一致
        assert_eq!(fs::read(expected_det).unwrap().len(), OCR_DET_BYTES.len());
        assert_eq!(fs::read(expected_rec).unwrap().len(), OCR_REC_BYTES.len());
        assert_eq!(fs::read(expected_dict).unwrap(), OCR_DICT_BYTES);

        // 3. 校验缓存目录无残留 .tmp 临时文件
        let cache_dir = expected_det.parent().unwrap();
        let has_tmp = fs::read_dir(cache_dir)
            .unwrap()
            .flatten()
            .any(|entry| entry.file_name().to_string_lossy().ends_with(".tmp"));
        assert!(!has_tmp, "模型缓存目录不应残留 .tmp 临时文件");

        let _ = fs::remove_dir_all(&*root);
    }

    /// 测试：Unix 下不同 UID 计算出的隔离缓存目录路径严格隔离。
    #[cfg(unix)]
    #[test]
    fn test_cache_dir_for_uid_isolation() {
        let base = Path::new("/tmp");
        let dir_u1000 = cache_dir_for_uid(base, "3.1.0", 1000);
        let dir_u1001 = cache_dir_for_uid(base, "3.1.0", 1001);

        assert_ne!(dir_u1000, dir_u1001);
        assert_eq!(
            dir_u1000,
            PathBuf::from("/tmp/vocab_imageprep_models_v3.1.0_u1000")
        );
        assert_eq!(
            dir_u1001,
            PathBuf::from("/tmp/vocab_imageprep_models_v3.1.0_u1001")
        );
    }

    #[test]
    fn test_model_cache_atomic_replace_existing_file() {
        let dir = std::env::temp_dir().join(format!(
            "ocr_atomic_replace_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));

        fs::create_dir_all(&dir).unwrap();

        let target = dir.join("model.rten");

        // 第一次写入
        let first = write_model_atomically(&dir, "model.rten", b"old model content")
            .expect("首次写入应成功");

        assert_eq!(fs::read(&first).unwrap(), b"old model content");

        // 第二次写入：目标文件已经存在
        let second = write_model_atomically(&dir, "model.rten", b"new model content")
            .expect("替换已存在的文件应成功");

        assert_eq!(second, target);
        assert_eq!(
            fs::read(&target).unwrap(),
            b"new model content",
            "目标文件必须完整替换为新内容"
        );

        // 检查没有残留临时文件
        for entry in fs::read_dir(&dir).unwrap() {
            let entry = entry.unwrap();
            let name = entry.file_name().to_string_lossy().to_string();

            assert!(!name.ends_with(".tmp"), "发现残留临时文件: {name}");
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cross_process_writer_worker() {
        let Some(dir) = std::env::var_os("OCR_TEST_CACHE_DIR") else {
            return;
        };

        let dir = PathBuf::from(dir);

        let id: usize = std::env::var("OCR_TEST_PAYLOAD_ID")
            .expect("缺少 OCR_TEST_PAYLOAD_ID")
            .parse()
            .expect("无效的 payload ID");

        let payload =
            format!("model-data-from-process-{id}-{}", "X".repeat(1024 * 64)).into_bytes();

        write_model_atomically(&dir, "shared_model.rten", &payload).expect("子进程写入模型失败");
    }

    #[test]
    fn test_model_cache_cross_process_concurrent_write() {
        use std::process::{Command, Stdio};

        let dir = std::env::temp_dir().join(format!(
            "ocr_cross_process_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));

        fs::create_dir_all(&dir).unwrap();

        let exe = std::env::current_exe().unwrap();

        let payloads: Vec<Vec<u8>> = (0..4)
            .map(|i| format!("model-data-from-process-{i}-{}", "X".repeat(1024 * 64)).into_bytes())
            .collect();

        let mut children = Vec::new();

        for i in 0..4 {
            let child = Command::new(&exe)
                .arg("--exact")
                .arg("ocr::tests::cross_process_writer_worker")
                .arg("--nocapture")
                .env("OCR_TEST_CACHE_DIR", &dir)
                .env("OCR_TEST_PAYLOAD_ID", i.to_string())
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::inherit())
                .spawn()
                .expect("启动子进程失败");

            children.push(child);
        }

        // 等待所有子进程结束
        for mut child in children {
            let status = child.wait().expect("等待子进程失败");

            assert!(status.success(), "并发写入子进程异常退出: {status}");
        }

        let target = dir.join("shared_model.rten");

        let final_data = fs::read(&target).expect("最终模型缓存文件不存在");

        // 最终文件必须是某一个进程完整写入的内容，
        // 不能是多个进程内容交错或截断后的数据。
        assert!(
            payloads.iter().any(|payload| payload == &final_data),
            "最终缓存文件内容不完整或被并发写入破坏"
        );

        // 检查临时文件清理
        for entry in fs::read_dir(&dir).unwrap() {
            let entry = entry.unwrap();
            let name = entry.file_name().to_string_lossy().to_string();

            assert!(!name.ends_with(".tmp"), "并发写入后残留临时文件: {name}");
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn test_model_cache_directory_uses_effective_uid_and_private_permissions() {
        use std::os::unix::fs::PermissionsExt;

        let root = std::env::temp_dir().join(format!(
            "ocr_uid_security_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));

        fs::create_dir_all(&root).unwrap();

        let uid = current_effective_uid();

        let (det, rec, dict) = extract_embedded_models_to(&root).expect("模型释放应成功");

        let expected_dir = cache_dir_for_uid(&root, env!("CARGO_PKG_VERSION"), uid);

        let actual_dir = det.parent().unwrap();

        // 验证实际释放路径使用有效 UID
        assert_eq!(
            actual_dir,
            expected_dir.as_path(),
            "缓存目录必须使用系统有效 UID"
        );

        // 验证三个模型都在同一隔离目录
        assert_eq!(rec.parent().unwrap(), actual_dir);
        assert_eq!(dict.parent().unwrap(), actual_dir);

        // 验证缓存目录权限为 0700
        let mode = fs::metadata(actual_dir).unwrap().permissions().mode() & 0o777;

        assert_eq!(mode, 0o700, "缓存目录权限必须为 0700，实际为 {:o}", mode);

        let _ = fs::remove_dir_all(&root);
    }
}
