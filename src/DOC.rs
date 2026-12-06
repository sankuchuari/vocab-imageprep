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
use ort::ep::CoreML;
// use ort::ep::CUDA;
// use ort::ep::DirectML;
use std::{
    fs,
    path::Path,
    sync::{Mutex, OnceLock},
};
use ort::ep::ExecutionProviderDispatch;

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

/// 函数说明
/// 描述：算子内部线程数解析
/// 作用：决定 ONNX Runtime 单个算子内部最多使用几个线程，默认返回 8，同时支持用环境变量 UVDOC_INTRA_THREADS 覆盖
fn resolve_intra_threads() -> usize {
    // 读取环境变量 UVDOC_INTRA_THREADS，成功则转为 Option<String>，否则得到 None 并在末尾 .unwrap_or(8) 回退为 8
    std::env::var("UVDOC_INTRA_THREADS")
        // 转为 Option<String>
        .ok()
        //去掉前后空白（.trim()）并尝试解析为 usize
        .and_then(|v| v.trim().parse::<usize>().ok())
        //限制合法范围为 1..=64（.filter(|&n| (1..=64).contains(&n))），写 0、负数、超大数或非数字都会被过滤掉，最终安全回退到 8
        .filter(|&n| (1..=64).contains(&n))
        // 回退为 8
        .unwrap_or(8)
}

/// 函数说明
/// 描述：是否尝试走 GPU 的开关判断
/// 作用：读取环境变量 UVDOC_DISABLE_GPU，决定是否尝试走 GPU 路线，默认返回 true。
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

/// 函数说明
/// 描述：按平台与架构挂载 Execution Provider（EP）
/// 作用：根据目标操作系统与 CPU 架构把对应的 Execution Provider（EP）收集进 Vec 后，尽量单次调用 builder.with_execution_providers(eps) 挂载，避免多次调用互相覆盖；挂载失败返回 Err 交由上层回退 CPU
fn attach_platform_providers(
    mut builder: ort::session::builder::SessionBuilder,
) -> Result<ort::session::builder::SessionBuilder> {
    // macOS ARM（Apple Silicon）
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        // 构造包含 CoreML::default().build() 的 Vec<ExecutionProviderDispatch>
        // :default().build() 造出了一张“EP 配置单 / 调度描述”（ExecutionProviderDispatch），并把它放进 eps: Vec<ExecutionProviderDispatch> 里
        let eps: Vec<ExecutionProviderDispatch> = vec![
            // 第一步- ::default() —— 返回一个“默认配置结构体”
            // CoreML、CUDA、DirectML 各自实现了标准库的 Default trait 调用 ::default() 时，函数会在内部填好一组默认参数，然后直接返回一个配置结构体实例，这一步一般只是在内存里组装配置值，通常不会失败，也不加载显卡驱动
            // 第二步- .build() —— 返回一个“可挂载的执行提供者调度器”
            // 它的职责是把刚才那份配置打包成 ort 统一认识的执行提供者调度对象（也就是ExecutionProviderDispatch）
            // .build() 在这里直接返回的是 ExecutionProviderDispatch 值本身（而不是 Result<ExecutionProviderDispatch>）
            CoreML::default().build()
        ];
        if !eps.is_empty() {
            // 非空时调用 builder.with_execution_providers(eps)
            //  builder.with_execution_providers(eps) 把这份列表（eps: Vec<ExecutionProviderDispatch> ）交给了 SessionBuilder
            let builder = match builder.with_execution_providers(eps) {
                // 成功则更新 builder
                Ok(next_builder) => next_builder,
                // 失败则打印警告并返回 Err(...)
                Err(err) => {
                    eprintln!("警告：挂载 CoreML EP 失败，交由上层回退 CPU:: {err}");
                    return Err(anyhow!("挂载 CoreML EP 失败: {err}"));
                }
            };
            // 成功则返回builder
            return Ok(builder);
        }
        // 未匹配到任何环境时返回默认builder
        Ok(builder)
    }

    // 除 macOS Apple Silicon 外的其他平台/架构
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    {
        // 初始化 let mut eps = Vec::new()
        let mut eps = Vec::new();
        // 在 windows + x86_64 下按顺序推入 DirectML 与 CUDA
        #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
        {
            eps.push(DirectML::default().build());
            eps.push(CUDA::default().build());
        }
        // 在 linux + x86_64 下推入 CUDA
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            eps.push(CUDA::default().build());
        }

        // 若 eps 非空则调用 with_execution_providers(eps)，失败打印警告并返回 Err(...)
        if !eps.is_empty() {
            let builder = match builder.with_execution_providers(eps) {
                Ok(configured) => configured,
                Err(err) => {
                    eprintln!("警告：挂载 GPU EP 失败，交由上层回退 CPU:: {err}");
                    return Err(anyhow!("挂载 GPU EP 失败: {err}"));
                }
            };
            // 成功则返回builder
            return Ok(builder);
        }
        // 未匹配到任何环境时返回默认builder
        Ok(builder)
    }
}

/// 函数说明
/// 描述：尝试构建 GPU 版 Session
/// 作用：在允许尝试 GPU 的前提下，配置 SessionBuilder、挂载平台 EP，并尝试从内存字节流 UVDOC_MODEL_BYTES 加载模型；只要中间任何一步没走通，就打印警告并返回 Ok(None) 交给外层回退 CPU，不让整个流程崩掉
fn try_build_gpu_session(
    env: &ort::environment::Environment,
    intra_threads: usize,
) -> Result<Option<Session>> {
    // 是否GPU优先，若为false，直接返回None走CPU处理
    if !should_prefer_gpu() {
        return Ok(None);
    }

    // 配置并构建 Session（Session::builder(&env)）
    // 创建构建器：基于传入的于 get_or_init_session 中创建的 env 初始化 SessionBuilder
    let builder = Session::builder(env)
        .map_err(|e| anyhow!("创建 GPU SessionBuilder 失败: {e}"))?
        // 开启最高图优化：设置 GraphOptimizationLevel::Level3，让 ONNX Runtime 在加载时对计算图做更激进的算子融合与优化（换取更快的推理速度，首次初始化会多花一点时间）
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| anyhow!("设置图优化级别失败: {e}"))?
        // 设置算子内并行线程数
        .with_intra_threads(intra_threads)
        .map_err(|e| anyhow!("设置线程数（intra_threads={intra_threads}）失败: {e}"))?;

    // 按平台与架构挂载 Execution Provider（EP）
    let mut builder = match attach_platform_providers(builder) {
        // GPU EP挂载成功，得到SessionBuilder
        Ok(b) => b,
        Err(err) => {
            eprintln!("警告：GPU EP 配置未生效，自动回退至 CPU: {err}");
            return Ok(None);
        }
    };

    // 从内存字节加载模型：.commit_from_memory(UVDOC_MODEL_BYTES) 直接从编译期嵌入的 UVDOC_MODEL_BYTES（include_bytes!("../models/uvdoc.onnx")）读取模型权重并生成 Session，无需运行时再从外部存储设备读 .onnx 文件
    match builder.commit_from_memory(UVDOC_MODEL_BYTES) {
        Ok(session) => Ok(Some(session)),
        Err(err) => {
            eprintln!("警告：GPU Session 加载失败，自动回退至 CPU: {err}");
            Ok(None)
        }
    }
}

/// 函数说明
/// 描述：构建纯 CPU 版 Session
/// 作用：不挂载额外 GPU EP，直接按默认 CPU 配置与指定 intra_threads 从 UVDOC_MODEL_BYTES 构建 Session，作为 GPU 不可用或被禁用时的兜底路径
/// 执行步骤：1. 创建 Session::builder(env)，设置 GraphOptimizationLevel::Level3 与 with_intra_threads(intra_threads)。
///         2. 调用 commit_from_memory(UVDOC_MODEL_BYTES) 加载模型；若失败，返回带模型字节大小和线程数的 anyhow::Error 向上抛出
fn build_cpu_session(
    env: &ort::environment::Environment,
    intra_threads: usize,
) -> Result<Session> {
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

/// 函数说明：
/// 描述：懒加载与全局单例缓存入口
/// 作用：保证整个进程内 uvdoc 的 ONNX Runtime Session 只初始化一次并安全共享（&'static Mutex<Session>）
/// 返回值：成功时返回 &'static Mutex<Session>（静态生命周期的互斥锁包装的 Session 引用），失败时返回 anyhow::Error
/// 调用方：被 warmup() 和 doc_main() 调用，确保整个进程内模型只加载一次，多次调用直接复用已初始化好的实例
/// 函数特性：1.Mutex<Session> 的并发特性：Session 在 doc_main 里需要 &mut session 才能调用 run，所以外层包了一层 Mutex 来保证线程安全；代价是同一时刻只能有一个线程拿着锁做推理，其他线程需要排队等待锁释放
///         2.初始化失败不会卡死 OnceLock：因为 env 和 session 的构建与 .map_err(...)? 都发生在 get_or_init 之前，如果中途出错会直接返回 Err，不会把半成品或错误状态写入 DOC_SESSION
fn get_or_init_session() -> Result<&'static Mutex<Session>> {
    // 检查是否已初始化，若有则直接返回实例
    // DOC_SESSION 是模块级静态变量 static DOC_SESSION: OnceLock<Mutex<Session>> = OnceLock::new();
    // OnceLock::get() 是无锁的原子读取：如果之前已经有线程完成过初始化，这里会直接拿到 &'static Mutex<Session> 并立即返回 Ok(session)，跳过后续所有耗时的环境和模型初始化逻辑
    if let Some(session) = DOC_SESSION.get() {
        return Ok(session);
    }

    // 初始化 ONNX Runtime 环境（ort::init()）
    let env = ort::init()
        //创建并构建 ort 运行时环境，命名为 "uvdoc"
        .with_name("uvdoc")
        .build()
        // 使用 .map_err(...) 将底层错误转换为带中文说明的 anyhow 错误并提前返回
        .map_err(|e| anyhow!("初始化 ONNX Runtime 环境失败: {e}"))?;

    // 通过算子内部线程数解析判断应配置的线程数
    let intra_threads = resolve_intra_threads();

    // 优先尝试 GPU Session，失败或禁用时平滑回退到 CPU Session
    let session = match try_build_gpu_session(&env, intra_threads)? {
        // 成功返回Gpu Session
        Some(gpu_session) => gpu_session,
        // 未启用 GPU 或 GPU Session 构建失败（返回 None），回退构建 CPU Session
        None => build_cpu_session(&env, intra_threads)?,
    };

    // 写入全局单例并返回
    // 将构建好的 session 包进 Mutex::new(session)，交给 DOC_SESSION.get_or_init(...) 存入全局单例
    // OnceLock::get_or_init 保证多线程并发首次调用时也只会真正执行一次闭包初始化，最终统一返回 &'static Mutex<Session>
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
