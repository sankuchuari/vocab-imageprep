use anyhow::{anyhow, bail, Context, Result};
use image::{
    codecs::jpeg::JpegEncoder,
    imageops::{self, FilterType},
    ColorType, GrayImage, ImageEncoder, RgbImage,
};
use ort::{
    inputs,
    session::{builder::GraphOptimizationLevel, Session},
    value::Tensor,
};
use std::{
    fs,
    path::Path,
    sync::{Mutex, OnceLock},
};

const UVDOC_MODEL_BYTES: &[u8] = include_bytes!("../models/uvdoc.onnx");

const MIN_LONG_SIDE: u32 = 960;
const MAX_LONG_SIDE: u32 = 1440;
const NETWORK_STRIDE: u32 = 8;
const OUTPUT_MAX_LONG_SIDE: u32 = 1800;
const MAX_FILE_BYTES: usize = 300 * 1024;

/// 全局单例缓存：ONNX Session
static DOC_SESSION: OnceLock<Mutex<Session>> = OnceLock::new();

pub fn warmup() -> Result<()> {
    get_or_init_session().map(|_| ())
}

fn get_or_init_session() -> Result<&'static Mutex<Session>> {
    if let Some(session) = DOC_SESSION.get() {
        return Ok(session);
    }

    let env = ort::init()
        .with_name("uvdoc")
        .build()
        .map_err(|e| anyhow!("初始化 ONNX Runtime 环境失败: {e}"))?;

    let session = Session::builder(&env)
        .map_err(|e| anyhow!("创建 SessionBuilder 失败: {e}"))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| anyhow!("设置图优化级别失败: {e}"))?
        .with_intra_threads(8)
        .map_err(|e| anyhow!("设置线程数失败: {e}"))?
        .commit_from_memory(UVDOC_MODEL_BYTES)
        .map_err(|e| anyhow!("加载内置 ONNX 模型失败: {e}"))?;

    Ok(DOC_SESSION.get_or_init(|| Mutex::new(session)))
}

/// 文档图像矫正、锐化、曝光增强与 8 位灰度压缩主入口（全平台通用，模型已内置并单例缓存）
pub fn doc_main(img_bytes: &[u8]) -> Result<Vec<u8>> {
    // 1. 获取全局缓存的 ONNX Session
    let session_mutex = get_or_init_session()?;
    let mut session = session_mutex
        .lock()
        .map_err(|e| anyhow!("获取 ONNX Session 锁失败: {e}"))?;

    let input_name = session.inputs()[0].name().to_string();

    // 2. 从内存字节流解码原图
    let orig_img = image::load_from_memory(img_bytes)
        .context("从内存解码输入图片失败")?
        .to_rgb8();
    let (orig_w, orig_h) = orig_img.dimensions();
    let (opt_w, opt_h) = compute_optimal_size(orig_w, orig_h);
    let (final_w, final_h) = compute_target_output_size(orig_w, orig_h, OUTPUT_MAX_LONG_SIDE);

    // 3. 推理并直接缩放到最终输出尺寸
    let rectified_rgb = match run_inference(&mut session, &input_name, &orig_img, opt_w, opt_h) {
        Ok((out_data, out_w, out_h)) => {
            let rectified = postprocess(&out_data, out_w, out_h);
            if out_w == final_w && out_h == final_h {
                rectified
            } else {
                imageops::resize(&rectified, final_w, final_h, FilterType::Triangle)
            }
        }
        Err(_) => {
            let is_portrait = orig_h > orig_w;
            let working = if is_portrait {
                imageops::rotate90(&orig_img)
            } else {
                orig_img.clone()
            };
            let (out_data, out_w, out_h) =
                run_inference(&mut session, &input_name, &working, 712, 488)?;
            let mut rectified = postprocess(&out_data, out_w, out_h);
            if is_portrait {
                rectified = imageops::rotate270(&rectified);
            }
            imageops::resize(&rectified, final_w, final_h, FilterType::Triangle)
        }
    };

    // 显式提前释放锁，后续纯 CPU 后处理不阻塞其他线程推理
    drop(session);

    // 4. 极速灰度转换 + 整数锐化 + LUT 曝光 + JPEG 压缩
    fast_enhance_and_compress(&rectified_rgb, MAX_FILE_BYTES)
}

/// 便捷文件路径入口（桌面端本地调试可直接传入图片路径）
pub fn doc_main_from_path<P: AsRef<Path>>(input_img_path: P) -> Result<Vec<u8>> {
    let img_bytes = fs::read(input_img_path.as_ref()).context("读取输入图片文件失败")?;
    doc_main(&img_bytes)
}

fn fast_enhance_and_compress(img: &RgbImage, max_bytes: usize) -> Result<Vec<u8>> {
    let (w, h) = img.dimensions();

    // 预计算曝光 + 对比度 256 级查表
    let exposure_gain = 1.25_f32;
    let contrast = 1.25_f32;
    let mut lut = [0u8; 256];
    for i in 0..256 {
        let val = i as f32 / 255.0;
        let exposed = (val * exposure_gain - 0.5) * contrast + 0.5;
        lut[i] = (exposed.clamp(0.0, 1.0) * 255.0).round() as u8;
    }

    // BT.601 整数灰度转换 + LUT 同步映射
    let raw_rgb = img.as_raw();
    let pixel_count = (w * h) as usize;
    let mut gray_buf = vec![0u8; pixel_count];
    for i in 0..pixel_count {
        let r = raw_rgb[i * 3] as u32;
        let g = raw_rgb[i * 3 + 1] as u32;
        let b = raw_rgb[i * 3 + 2] as u32;
        let luma = ((77 * r + 150 * g + 29 * b) >> 8) as usize;
        gray_buf[i] = lut[luma];
    }

    // 极速整数 3x3 边缘锐化
    let mut sharp_buf = gray_buf.clone();
    let uw = w as usize;
    let uh = h as usize;
    if uw > 2 && uh > 2 {
        for y in 1..(uh - 1) {
            let row = y * uw;
            for x in 1..(uw - 1) {
                let idx = row + x;
                let center = gray_buf[idx] as i32;
                let neighbors = gray_buf[idx - 1] as i32
                    + gray_buf[idx + 1] as i32
                    + gray_buf[idx - uw] as i32
                    + gray_buf[idx + uw] as i32;
                let val = (center * 12 - neighbors * 2) >> 2;
                sharp_buf[idx] = val.clamp(0, 255) as u8;
            }
        }
    }

    let mut gray = GrayImage::from_raw(w, h, sharp_buf)
        .ok_or_else(|| anyhow!("构建灰度图像缓冲区失败"))?;

    // 自适应 JPEG 压缩至 300KB 以内
    let mut quality = 85u8;
    loop {
        let (cw, ch) = gray.dimensions();
        let mut buf = Vec::with_capacity(max_bytes);
        let encoder = JpegEncoder::new_with_quality(&mut buf, quality);
        encoder
            .write_image(gray.as_raw(), cw, ch, ColorType::L8.into())
            .map_err(|e| anyhow!("编码 JPEG 失败: {e}"))?;

        if buf.len() <= max_bytes {
            return Ok(buf);
        }

        if quality > 50 {
            quality -= 10;
        } else {
            gray = imageops::resize(
                &gray,
                (cw as f32 * 0.85) as u32,
                (ch as f32 * 0.85) as u32,
                FilterType::Triangle,
            );
        }
    }
}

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

fn run_inference(
    session: &mut Session,
    input_name: &str,
    img: &RgbImage,
    target_w: usize,
    target_h: usize,
) -> Result<(Vec<f32>, u32, u32)> {
    let input_data = preprocess(img, target_w, target_h);
    let input_tensor = Tensor::from_array(([1usize, 3, target_h, target_w], input_data))
        .map_err(|e| anyhow!("构造输入张量失败: {e}"))?;

    let outputs = session
        .run(inputs![input_name => input_tensor])
        .map_err(|e| anyhow!("ONNX 推理执行失败: {e}"))?;

    let (shape, out_data) = outputs[0]
        .try_extract_tensor::<f32>()
        .map_err(|e| anyhow!("提取输出张量失败: {e}"))?;

    if shape.len() != 4 || shape[1] != 3 {
        bail!("输出维度异常: {:?}", shape);
    }

    Ok((out_data.to_vec(), shape[3] as u32, shape[2] as u32))
}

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

fn postprocess(data: &[f32], width: u32, height: u32) -> RgbImage {
    let w = width as usize;
    let h = height as usize;
    let plane_size = w * h;
    let mut raw = vec![0u8; plane_size * 3];

    let max_val = data.iter().copied().fold(0.0f32, f32::max);
    let scale = if max_val <= 2.0 { 255.0 } else { 1.0 };

    for i in 0..plane_size {
        raw[i * 3] = (data[i] * scale).round().clamp(0.0, 255.0) as u8;
        raw[i * 3 + 1] = (data[plane_size + i] * scale).round().clamp(0.0, 255.0) as u8;
        raw[i * 3 + 2] = (data[2 * plane_size + i] * scale).round().clamp(0.0, 255.0) as u8;
    }

    RgbImage::from_raw(width, height, raw).expect("postprocess 图像缓冲区尺寸匹配")
}
