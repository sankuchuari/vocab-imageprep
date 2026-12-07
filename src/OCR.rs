//! 文本检测与识别模块（基于 RustO / RTen PP-OCRv6 模型）。
//!
//! # 核心特性
//! - **编译期模型内嵌与按需释放**：将检测模型、识别模型与字符字典静态嵌入二进制，首次运行时原子释放至版本隔离缓存目录。
//! - **管线精简加速**：关闭上游 `DOC` 模块已完成的曲面矫正、方向检测等前置模型，启用快速检测框评分过滤低置信度杂点。
//! - **细粒度锁控制**：推理一结束立即释放全局 `Mutex<RustO>` 守卫，字符串拼接与 JSON 序列化不阻塞并发线程推理。

use std::{fs, path::PathBuf, sync::OnceLock};

use anyhow::{Context, Result, anyhow};
use parking_lot::Mutex;
use rusto::{
    DetectTextResult, ImageSource, InitializeConfig, OcrRunOptions, PostDetectionOptions,
    PreDetectionOptions, RustO,
};
use serde::Serialize;

/// 编译期直接将 OCR 检测模型、识别模型与字符字典打进 rlib 二进制产物中
const OCR_DET_BYTES: &[u8] = include_bytes!("../models/ppocrv6_small_det.rten");
const OCR_REC_BYTES: &[u8] = include_bytes!("../models/ppocrv6_small_rec.rten");
const OCR_DICT_BYTES: &[u8] = include_bytes!("../models/ppocrv6_small_dict.txt");

/// 自定义模型缓存根目录覆盖（需在首次初始化前通过 [`set_model_cache_dir`] 设置）
static CUSTOM_CACHE_DIR: OnceLock<PathBuf> = OnceLock::new();

/// 全局单例缓存：RustO OCR 实例（单进程严格只初始化一次，内部通过 Mutex 保证并发推理线程安全）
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
/// 供 `RustO::initialize` 加载。
///
/// # 特性
/// 1. **版本目录隔离**：缓存目录名拼接 `CARGO_PKG_VERSION`，每次发版自动启用新目录，彻底避免模型或字典更新后因文件字节长度巧合相同而命中旧缓存。
/// 2. **原子写入替换**：先写入带当前进程 PID 后缀的 `.tmp` 临时文件，写完后再调用 [`fs::rename`] 原子替换目标文件，防止多进程并发初始化时读到写了一半的损坏模型。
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
pub fn warmup() -> Result<()> {
    get_or_init_ocr().map(|_| ())
}

/// 查询 OCR 推理引擎是否已完成初始化预热
pub(crate) fn is_warmed_up() -> bool {
    OCR_INSTANCE.get().is_some()
}

/// 计算字节切片的 64 位 FNV-1a 内容指纹（零外部依赖，用于校验缓存模型完整性）
fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

/// OCR 文本检测与识别结构化主入口（直接返回 [`OcrResponse`] 结构体，免去调用方二次反序列化）。
pub fn ocr_main_structured(processed_img_bytes: Vec<u8>) -> Result<OcrResponse> {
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

/// OCR 文本检测与识别主入口（返回序列化后的 JSON 字符串）。
pub fn ocr_main(processed_img_bytes: Vec<u8>) -> Result<String> {
    let response = ocr_main_structured(processed_img_bytes)?;
    serde_json::to_string(&response).context("序列化 OCR JSON 结果失败")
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
    // 无锁原子读取：若已完成初始化则直接返回缓存引用，跳过后续文件检查与模型加载
    if let Some(mutex) = OCR_INSTANCE.get() {
        return Ok(mutex);
    }

    // 释放内置模型与字典文件到版本隔离的临时缓存目录
    let (det_path, rec_path, dict_path) = ensure_embedded_models()?;
    // 构建 PP-OCRv6 初始化配置并加载 RTen 推理权重
    let config = InitializeConfig::ppv6(det_path, rec_path, dict_path);
    let ocr = RustO::initialize(config).map_err(|e| anyhow!("OCR 引擎初始化失败: {e:#}"))?;

    // 写入全局单例（并发首次调用时仅执行一次闭包初始化）
    Ok(OCR_INSTANCE.get_or_init(|| Mutex::new(ocr)))
}

/// 单个识别文本块的结构化输出模型
#[derive(Serialize)]
pub struct TextBlock {
    pub text: String,
    pub confidence: f32,
    /// 四点顺时针坐标: `[[x1, y1], [x2, y2], [x3, y3], [x4, y4]]`
    pub box_points: [(f32, f32); 4],
}

/// OCR 识别接口最终序列化的 JSON 顶层结构
#[derive(Serialize)]
pub struct OcrResponse {
    pub elapsed_ms: u128,
    pub full_text: String,
    pub blocks: Vec<TextBlock>,
}

// /// OCR 文本检测与识别主入口。
// ///
// /// # 作用
// /// 接收上游 `DOC` 模块输出的预处理图像字节流（如单通道 BMP），执行 DBNet 文本检测与 CRNN 文本识别，
// /// 最终返回包含耗时、全文及文本框坐标的 JSON 字符串。
// ///
// /// # 特性
// /// 1. **关闭冗余管线**：由于上游 UVDoc 已完成曲面矫正与方向对齐，此处显式关闭 `auto_unwarp`、`orientation_detection`
// ///    等内置前置模型，大幅降低推理耗时。
// /// 2. **提前释放互斥锁**：`detect_text` 推理一结束立即调用 `drop(ocr)` 解锁，后续结果拼接与 JSON 序列化不阻塞其他线程的推理请求。
// pub fn ocr_main(processed_img_bytes: Vec<u8>) -> Result<String> {
//     let start = std::time::Instant::now();
//
//     // 1. 获取全局缓存的 RustO 实例并加锁获取可变守卫
//     let ocr_mutex = get_or_init_ocr()?;
//     let mut ocr = ocr_mutex.lock();
//
//     // 2. 定制推理参数：关闭上游已处理的步骤，并过滤低置信度杂点框以减少无效 rec 识别次数
//     let options = OcrRunOptions {
//         // 彻底关闭上游已完成的冗余模型步骤（曲面矫正、版面分析、方向检测、行分类）
//         auto_unwarp: Some(false),
//         layout_reading: Some(false),
//         orientation_detection: Some(false),
//         line_classification: Some(false),
//
//         // 检测前直接限制进入 DBNet 的最大边长，控制检测网络计算量
//         pre_detection: Some(PreDetectionOptions {
//             target_max_side: Some(960),
//             ..Default::default()
//         }),
//
//         // 检测后启用 fast 评分模式 + 过滤杂点小框，直接减少后续识别网络（rec）调用次数
//         post_detection: Some(PostDetectionOptions {
//             box_threshold: Some(0.6),
//             score_mode: Some("fast".to_string()),
//             min_side_len: Some(6.0),
//             ..Default::default()
//         }),
//
//         ..Default::default()
//     };
//
//     // 直接将内存字节流所有权移交 ImageSource::Bytes 执行检测与识别
//     let result = ocr.detect_text(&ImageSource::Bytes(processed_img_bytes), &options)?;
//
//     // 显式提前释放锁，后续纯 CPU 字符串与 JSON 组装不阻塞其他线程推理
//     drop(ocr);
//
//     // 3. 解析识别结果并组装结构化文本块
//     let (full_text, blocks) = match result {
//         DetectTextResult::Structured(items) => {
//             // 预分配容量，避免动态扩容带来的内存重分配
//             let mut blocks = Vec::with_capacity(items.len());
//             for item in items {
//                 blocks.push(TextBlock {
//                     text: item.text, // 直接转移 String 所有权，零拷贝
//                     confidence: item.score,
//                     box_points: item.box_points,
//                 });
//             }
//
//             // 借用 blocks 内部的 &str 一次性拼接出 full_text，避免重复分配中间字符串
//             let full_text = blocks
//                 .iter()
//                 .map(|b| b.text.as_str())
//                 .collect::<Vec<_>>()
//                 .join("\n");
//
//             (full_text, blocks)
//         }
//         DetectTextResult::Spatial(spatial_text) => (spatial_text, Vec::new()),
//     };
//
//     // 4. 封装响应结构并序列化为 JSON 字符串
//     let response = OcrResponse {
//         elapsed_ms: start.elapsed().as_millis(),
//         full_text,
//         blocks,
//     };
//
//     serde_json::to_string(&response).context("序列化 OCR JSON 结果失败")
// }

/// 内置 OCR 模型文件按需释放与版本隔离缓存。
///
/// # 作用
/// 将编译期通过 `include_bytes!` 嵌入二进制的检测模型、识别模型和字典释放到缓存目录（优先使用 [`CUSTOM_CACHE_DIR`]，
/// 否则使用系统临时目录），并返回三者的本地文件路径供 `RustO::initialize` 加载。
///
/// # 特性
/// 1. **版本目录隔离**：缓存目录名拼接 `CARGO_PKG_VERSION`，每次发版自动启用新目录，彻底避免模型或字典更新后因文件字节长度巧合相同而命中旧缓存。
/// 2. **原子写入替换**：先写入带当前进程 PID 后缀的 `.tmp` 临时文件，写完后再调用 [`fs::rename`] 原子替换目标文件，防止多进程并发初始化时读到写了一半的损坏模型。
fn ensure_embedded_models() -> Result<(PathBuf, PathBuf, PathBuf)> {
    let (base_dir, is_custom_dir) = match CUSTOM_CACHE_DIR.get() {
        Some(dir) => (dir.clone(), true),
        None => (std::env::temp_dir(), false),
    };

    // 若使用共享系统临时目录，在 Unix 下拼接 UID 隔离多用户空间，防止目录抢占
    let dir_name = if !is_custom_dir {
        #[cfg(unix)]
        {
            let uid = unsafe { std::env::var("UID").or_else(|_| std::env::var("USER")).unwrap_or_else(|_| "default".into()) };
            format!("vocab_imageprep_models_v{}_uid{}", env!("CARGO_PKG_VERSION"), uid)
        }
        #[cfg(not(unix))]
        {
            format!("vocab_imageprep_models_v{}", env!("CARGO_PKG_VERSION"))
        }
    } else {
        format!("vocab_imageprep_models_v{}", env!("CARGO_PKG_VERSION"))
    };

    let cache_dir = base_dir.join(dir_name);
    if !cache_dir.exists() {
        fs::create_dir_all(&cache_dir).context("创建临时模型缓存目录失败")?;
    }

    // 校验目录本身不是恶意符号链接，并在 Unix 上收紧权限为 0700
    let dir_meta = fs::symlink_metadata(&cache_dir).context("读取模型缓存目录元数据失败")?;
    anyhow::ensure!(
        !dir_meta.file_type().is_symlink() && dir_meta.is_dir(),
        "模型缓存路径异常（拒绝符号链接）: {}",
        cache_dir.display()
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&cache_dir, fs::Permissions::from_mode(0o700));
    }

    // 校验目标文件：拒绝符号链接 + 比对字节长度与 FNV-1a 内容哈希
    let write_if_needed = |name: &str, data: &[u8]| -> Result<PathBuf> {
        let path = cache_dir.join(name);
        let expected_hash = fnv1a_64(data);

        let need_write = match fs::symlink_metadata(&path) {
            Ok(meta) => {
                if meta.file_type().is_symlink() || !meta.is_file() {
                    anyhow::bail!("模型缓存文件存在异常符号链接: {}", path.display());
                }
                if meta.len() != data.len() as u64 {
                    true
                } else {
                    match fs::read(&path) {
                        Ok(existing) => fnv1a_64(&existing) != expected_hash,
                        Err(_) => true,
                    }
                }
            }
            Err(_) => true,
        };

        if need_write {
            let tmp_path = cache_dir.join(format!("{name}.{}.tmp", std::process::id()));
            fs::write(&tmp_path, data).with_context(|| format!("写入临时模型 {name} 失败"))?;
            fs::rename(&tmp_path, &path)
                .with_context(|| format!("原子替换模型文件 {name} 失败"))?;
        }
        Ok(path)
    };

    let det = write_if_needed("ppocrv6_small_det.rten", OCR_DET_BYTES)?;
    let rec = write_if_needed("ppocrv6_small_rec.rten", OCR_REC_BYTES)?;
    let dict = write_if_needed("ppocrv6_small_dict.txt", OCR_DICT_BYTES)?;

    Ok((det, rec, dict))
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ensure_embedded_models_extraction_and_cleanup() {
        let (det_path, rec_path, dict_path) =
            ensure_embedded_models().expect("释放内置 OCR 模型与字典应成功");

        // 1. 验证路径包含当前 crate 版本号隔离目录（兼容 Unix 下拼接 _uid 后缀）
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

        // 3. 验证原子重命名后无残留 .tmp 临时文件
        let tmp_det = det_path
            .parent()
            .unwrap()
            .join(format!("ppocrv6_small_det.rten.{}.tmp", std::process::id()));
        assert!(!tmp_det.exists(), "不应残留未清理的 .tmp 临时文件");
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
}
