use anyhow::{anyhow, Context, Result};
use rusto::{DetectTextResult, ImageSource, InitializeConfig, OcrRunOptions, PostDetectionOptions, PreDetectionOptions, RustO};
use serde::Serialize;
use std::{
    fs,
    path::PathBuf,
    sync::{Mutex, OnceLock},
};

/// 编译期直接将 OCR 模型与字典打进 rlib
const OCR_DET_BYTES: &[u8] = include_bytes!("../models/ppocrv6_small_det.rten");
const OCR_REC_BYTES: &[u8] = include_bytes!("../models/ppocrv6_small_rec.rten");
const OCR_DICT_BYTES: &[u8] = include_bytes!("../models/ppocrv6_small_dict.txt");

/// 全局单例缓存：RustO OCR 实例
static OCR_INSTANCE: OnceLock<Result<Mutex<RustO>, String>> = OnceLock::new();

pub fn warmup() -> Result<()> {
    get_or_init_ocr().map(|_| ())
}

fn get_or_init_ocr() -> Result<&'static Mutex<RustO>> {
    let init_res = OCR_INSTANCE.get_or_init(|| {
        let (det_path, rec_path, dict_path) =
            ensure_embedded_models().map_err(|e| format!("{e:#}"))?;
        let config = InitializeConfig::ppv6(det_path, rec_path, dict_path);
        let ocr = RustO::initialize(config).map_err(|e| format!("{e:#}"))?;
        Ok(Mutex::new(ocr))
    });

    match init_res {
        Ok(mutex) => Ok(mutex),
        Err(err_msg) => Err(anyhow!("OCR 引擎初始化失败: {err_msg}")),
    }
}

#[derive(Serialize)]
pub struct TextBlock {
    pub text: String,
    pub confidence: f32,
    /// 四点顺时针坐标: [[x1, y1], [x2, y2], [x3, y3], [x4, y4]]
    pub box_points: [(f32, f32); 4],
}

#[derive(Serialize)]
pub struct OcrResponse {
    pub elapsed_ms: u128,
    pub full_text: String,
    pub blocks: Vec<TextBlock>,
}

/// 接收预处理后的图像字节流，直接通过 ImageSource::Bytes 执行 OCR（零拷贝、零临时文件落盘）
pub fn ocr_main(processed_img_bytes: Vec<u8>) -> Result<String> {
    let start = std::time::Instant::now();

    // 1. 获取全局缓存的 RustO 实例
    let ocr_mutex = get_or_init_ocr()?;
    let mut ocr = ocr_mutex
        .lock()
        .map_err(|e| anyhow!("获取 OCR 实例锁失败: {e}"))?;

    // 定制推理参数：过滤低置信度杂点框，减少无效的 rec 识别次数
    let options = OcrRunOptions {
        // 1. 彻底关闭上游已完成的冗余模型步骤
        auto_unwarp: Some(false),
        layout_reading: Some(false),
        orientation_detection: Some(false),
        line_classification: Some(false),

        // 2. 检测前直接限制进入 DBNet 的最大边长
        pre_detection: Some(PreDetectionOptions {
            target_max_side: Some(960),
            ..Default::default()
        }),

        // 3. 检测后启用 fast 评分模式 + 过滤杂点小框，直接减少 rec 识别次数
        post_detection: Some(PostDetectionOptions {
            box_threshold: Some(0.6),
            score_mode: Some("fast".to_string()),
            min_side_len: Some(6.0),
            ..Default::default()
        }),

        ..Default::default()
    };

    let result = ocr.detect_text(
        &ImageSource::Bytes(processed_img_bytes),
        &options,
    )?;

    // 显式提前释放锁
    drop(ocr);

    // 3. 解析识别结果
    let (full_text, blocks) = match result {
        DetectTextResult::Structured(items) => {
            // 预分配容量，避免动态扩容带来的内存重分配
            let mut blocks = Vec::with_capacity(items.len());
            for item in items {
                blocks.push(TextBlock {
                    text: item.text, // 直接转移 String 所有权，零拷贝
                    confidence: item.score,
                    box_points: item.box_points,
                });
            }

            // 借用 blocks 内部的 &str 一次性拼接出 full_text
            let full_text = blocks
                .iter()
                .map(|b| b.text.as_str())
                .collect::<Vec<_>>()
                .join("\n");

            (full_text, blocks)
        }
        DetectTextResult::Spatial(spatial_text) => (spatial_text, Vec::new()),
    };

    let response = OcrResponse {
        elapsed_ms: start.elapsed().as_millis(),
        full_text,
        blocks,
    };

    serde_json::to_string(&response).context("序列化 OCR JSON 结果失败")
}

/// 将打进 rlib 的模型释放到系统临时目录（若已存在且大小匹配则跳过写入）
/// 路径带上 crate 版本号 + 内容校验，防止模型升级后命中旧缓存
fn ensure_embedded_models() -> Result<(PathBuf, PathBuf, PathBuf)> {
    // 拼接 CARGO_PKG_VERSION，每次发版自动隔离目录，彻底杜绝同体积旧模型冲突
    let cache_dir = std::env::temp_dir().join(format!(
        "vocab_imageprep_models_v{}",
        env!("CARGO_PKG_VERSION")
    ));
    if !cache_dir.exists() {
        fs::create_dir_all(&cache_dir).context("创建临时模型缓存目录失败")?;
    }

    let write_if_needed = |name: &str, data: &[u8]| -> Result<PathBuf> {
        let path = cache_dir.join(name);
        let need_write = match fs::metadata(&path) {
            Ok(meta) => meta.len() != data.len() as u64,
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
