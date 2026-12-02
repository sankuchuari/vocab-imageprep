use anyhow::{Context, Result};
use rusto::{DetectTextResult, ImageSource, InitializeConfig, OcrRunOptions, RustO};
use serde::Serialize;
use std::{fs, path::PathBuf};

/// 编译期直接将 OCR 模型与字典打进 rlib
const OCR_DET_BYTES: &[u8] = include_bytes!("../models/ppocrv6_small_det.rten");
const OCR_REC_BYTES: &[u8] = include_bytes!("../models/ppocrv6_small_rec.rten");
const OCR_DICT_BYTES: &[u8] = include_bytes!("../models/ppocrv6_small_dict.txt");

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

/// 接收预处理后的图像字节流，执行 OCR 并返回 JSON 字符串
pub fn ocr_main(processed_img_bytes: &[u8]) -> Result<String> {
    let start = std::time::Instant::now();

    // 1. 确保内置模型已释放到临时目录（仅首次释放，后续直接复用）
    let (det_path, rec_path, dict_path) = ensure_embedded_models()?;

    let config = InitializeConfig::ppv6(det_path, rec_path, dict_path);
    let mut ocr = RustO::initialize(config)?;

    // 2. 写入临时文件传给 ImageSource::Path，识别完立刻清理（全平台 100% 兼容）
    let temp_img_path = std::env::temp_dir().join(format!(
        "vocab_ocr_tmp_{}.jpg",
        std::process::id()
    ));
    fs::write(&temp_img_path, processed_img_bytes).context("写入临时图像失败")?;

    let detect_res = ocr.detect_text(
        &ImageSource::Path(temp_img_path.clone()),
        &OcrRunOptions::default(),
    );
    let _ = fs::remove_file(&temp_img_path); // 无论成功失败都清理临时文件
    let result = detect_res?;


    // 3. 解析识别结果
    let mut blocks = Vec::new();
    let mut lines = Vec::new();

    match result {
        DetectTextResult::Structured(items) => {
            for item in items {
                lines.push(item.text.clone());
                blocks.push(TextBlock {
                    text: item.text,
                    confidence: item.score,
                    box_points: item.box_points,
                });
            }
        }
        DetectTextResult::Spatial(spatial_text) => {
            lines.push(spatial_text);
        }
    }

    let response = OcrResponse {
        elapsed_ms: start.elapsed().as_millis(),
        full_text: lines.join("\n"),
        blocks,
    };

    serde_json::to_string(&response).context("序列化 OCR JSON 结果失败")
}

/// 将打进 rlib 的模型释放到系统临时目录（若已存在且大小匹配则跳过写入）
fn ensure_embedded_models() -> Result<(PathBuf, PathBuf, PathBuf)> {
    let cache_dir = std::env::temp_dir().join("vocab_imageprep_models");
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
            fs::write(&path, data).with_context(|| format!("释放内置模型 {name} 失败"))?;
        }
        Ok(path)
    };

    let det = write_if_needed("ppocrv6_small_det.rten", OCR_DET_BYTES)?;
    let rec = write_if_needed("ppocrv6_small_rec.rten", OCR_REC_BYTES)?;
    let dict = write_if_needed("ppocrv6_small_dict.txt", OCR_DICT_BYTES)?;

    Ok((det, rec, dict))
}
