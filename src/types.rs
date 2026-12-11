//! 对外标准输入与统一输出数据契约（`v4.0` 精简类型定义）。
//!
//! 集中管理所有跨模块与跨语言调用的标准数据结构，避免推理实现与数据契约耦合。

use serde::Serialize;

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

/// 统一输出载荷：按调用模式直接匹配对应结果，零冗余字段。
#[derive(Debug, Clone, Serialize)]
pub enum PipelineOutput {
    /// 1. 高清视觉扫描件（保留矫正后的彩色或黑白无损 PNG 字节流）。
    ScanImage {
        /// 图像宽度（像素）。
        width: u32,
        /// 图像高度（像素）。
        height: u32,
        /// 是否为三通道 RGB 彩色图像（`false` 表示单通道 L8 灰度图）。
        is_color: bool,
        /// 编码后的无损 PNG 字节流。
        png_bytes: Vec<u8>,
    },
    /// 2. 独立元素图层集（白底去背景 + 连通域提取，适合下游封装为 PSD）。
    ElementLayers {
        /// 原始矫正后画布总宽度（像素）。
        canvas_width: u32,
        /// 原始矫正后画布总高度（像素）。
        canvas_height: u32,
        /// 每个独立元素的紧凑包围盒与 RGBA 像素切片：
        /// `(left, top, width, height, rgba_bytes)`。
        layers: Vec<(u32, u32, u32, u32, Vec<u8>)>,
    },
    /// 3. 结构化 OCR 文本结果（保持 `v3.5.0` 现有结构）。
    Ocr(OcrResponse),
}

/// 流水线输出模式控制（通过单一参数决定后处理与特征提取分支）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputMode {
    /// 1. 高清视觉扫描件（`is_color = true` 保留原彩色 RGB，`false` 输出高精细度黑白灰度）。
    ScanImage { is_color: bool },
    /// 2. 独立元素图层提取（白底去背景 + 连通域分割，输出各元素紧凑包围盒与 RGBA 像素）。
    ElementLayers,
    /// 3. 端到端 OCR 文本识别（`v3.5.0` 默认管线，输出结构化 `OcrResponse`）。
    Ocr,
}
