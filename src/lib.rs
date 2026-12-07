#[allow(non_snake_case)]
pub mod DOC;
#[allow(non_snake_case)]
pub mod OCR;

pub use DOC::{doc_main, doc_main_from_path};

use anyhow::Result;
use std::path::Path;

/// 预热接口：可在下游应用启动时（如后台线程）提前调用，将 DOC 与 OCR 模型加载进全局单例缓存
pub fn warmup() -> Result<()> {
    std::thread::scope(|s| {
        let doc_handle = s.spawn(DOC::warmup);
        let ocr_handle = s.spawn(OCR::warmup);

        doc_handle
            .join()
            .map_err(|_| anyhow::anyhow!("DOC 预热线程 panic"))??;
        ocr_handle
            .join()
            .map_err(|_| anyhow::anyhow!("OCR 预热线程 panic"))??;
        Ok(())
    })
}

/// rlib 对外唯一主入口：传入拍摄的图片路径，自动完成文档矫正、锐化压缩与 OCR，返回 JSON 字符串
pub fn process_image_to_json<P: AsRef<Path>>(image_path: P) -> Result<String> {
    // 1. 文档矫正 + 边缘锐化 + 曝光增强 + 8位灰度压缩（返回 300KB 以内图像字节）
    let processed_img_bytes = doc_main_from_path(image_path)?;

    // 2. 直接通过内存字节流送入 OCR 识别
    OCR::ocr_main(processed_img_bytes)
}

/// 内存字节流版本（适合移动端相册/相机直接传字节流）
pub fn process_bytes_to_json(img_bytes: &[u8]) -> Result<String> {
    let processed_img_bytes = DOC::doc_main(img_bytes)?;
    OCR::ocr_main(processed_img_bytes)
}
