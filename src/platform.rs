//! 跨平台 ONNX Runtime 硬件加速 Execution Provider（EP）矩阵单一来源定义。
//!
//! # 描述
//! 集中管理各目标操作系统与 CPU 架构下的默认硬件加速后端调度器（CoreML / DirectML / CUDA / ROCm / NNAPI / XNNPACK），
//! 消除平台条件编译分支在多个推理模块中的重复维护。

use anyhow::{Result, anyhow};
use ort::{ep::ExecutionProviderDispatch, session::builder::SessionBuilder};

#[cfg(all(
    any(target_os = "macos", target_os = "ios"),
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
use ort::ep::CoreML;

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
use ort::ep::{CUDA, DirectML};

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use ort::ep::{CUDA, ROCm};

#[cfg(all(
    target_os = "android",
    any(target_arch = "aarch64", target_arch = "arm", target_arch = "x86_64")
))]
use ort::ep::{NNAPI, XNNPACK};

/// 返回当前目标平台与架构默认尝试挂载的硬件加速执行提供者（EP）列表。
///
/// # 平台映射规则
/// - **macOS / iOS (`aarch64` / `x86_64`)**：挂载 Apple `CoreML` 后端。
/// - **Windows (`x86_64`)**：依次注册 `DirectML`（通用显卡加速）与 `CUDA`（NVIDIA 显卡加速）。
/// - **Linux (`x86_64`)**：动态加载模式下依次注册 `CUDA` 与 `ROCm`，未命中的后端由运行时自动跳过。
/// - **Android (`aarch64` / `arm` / `x86_64`)**：系统 API Level $\ge 29$ 时注册 `NNAPI`，并统一挂载 `XNNPACK` 加速 ARM NEON 算子。
pub(crate) fn default_execution_providers() -> Vec<ExecutionProviderDispatch> {
    let mut eps = Vec::new();

    #[cfg(all(
        any(target_os = "macos", target_os = "ios"),
        any(target_arch = "aarch64", target_arch = "x86_64")
    ))]
    {
        eps.push(CoreML::default().build());
    }

    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    {
        eps.push(DirectML::default().build());
        eps.push(CUDA::default().build());
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        eps.push(CUDA::default().build());
        eps.push(ROCm::default().build());
    }

    #[cfg(all(
        target_os = "android",
        any(target_arch = "aarch64", target_arch = "arm", target_arch = "x86_64")
    ))]
    {
        if android_api_level() >= 29 {
            eps.push(NNAPI::default().build());
        }
        eps.push(XNNPACK::default().build());
    }

    eps
}

/// 将当前目标平台支持的硬件加速 EP 列表单次挂载至 [`SessionBuilder`]。
///
/// # 参数
/// * `builder` - 待配置执行提供者的 ONNX Runtime 会话构建器。
///
/// # 返回值
/// 成功挂载后返回配置完成的 [`SessionBuilder`]；若当前平台无可用硬件 EP，则原样返回。
///
/// # 错误
/// 当底层 ONNX Runtime 拒绝注册全部候选 EP 时返回 [`anyhow::Error`]，供调用方平滑回退至纯 CPU 推理。
pub(crate) fn attach_platform_providers(builder: SessionBuilder) -> Result<SessionBuilder> {
    let eps = default_execution_providers();
    if eps.is_empty() {
        return Ok(builder);
    }

    builder.with_execution_providers(eps).map_err(|err| {
        eprintln!("警告：挂载硬件加速 EP 失败，交由上层回退 CPU: {err}");
        anyhow!("挂载硬件加速 EP 失败: {err}")
    })
}

/// 解析 Android 系统 API Level 原始字节输出。
///
/// # 描述
/// 仅接受去除首尾空白后的合法正整数（`> 0`）；空字符串、非 UTF-8 字节、非法字符、负数或零均视为无效并返回 `None`，
/// 确保在未知或异常系统属性下采取保守回退策略（不启用 NNAPI）。
///
/// # 参数
/// * `raw` - 来自系统属性输出的标准输出字节切片。
#[cfg(any(target_os = "android", test))]
fn parse_android_api_level(raw: &[u8]) -> Option<i32> {
    let value = std::str::from_utf8(raw).ok()?.trim();

    if value.is_empty() {
        return None;
    }

    let level = value.parse::<i32>().ok()?;

    if level <= 0 {
        return None;
    }

    Some(level)
}

/// 结合 `getprop` 子进程退出状态校验并解析 Android 系统 API Level。
///
/// # 描述
/// 仅当子进程退出状态码为成功（`success == true`）时才委托 [`parse_android_api_level`] 解析 `stdout`；
/// 若子进程异常退出，即使标准输出缓冲区残留合法数字也一律拒绝信任并返回 `None`。
///
/// # 参数
/// * `success` - `getprop` 子进程是否以成功状态退出。
/// * `stdout` - 子进程标准输出字节切片。
#[cfg(any(target_os = "android", test))]
fn parse_android_api_level_output(success: bool, stdout: &[u8]) -> Option<i32> {
    if !success {
        return None;
    }

    parse_android_api_level(stdout)
}

/// 读取并缓存当前 Android 设备的系统 API Level（`ro.build.version.sdk`）。
///
/// # 特性
/// - 使用 [`std::sync::OnceLock`] 缓存首次 `getprop` 子进程查询结果，避免后续会话重建重复派生进程。
/// - 若子进程调用失败、返回非零退出码或输出无法解析，返回 `0`，确保未知版本保守回退至纯 XNNPACK/CPU 而不启用 NNAPI。
#[cfg(target_os = "android")]
fn android_api_level() -> i32 {
    static API_LEVEL: std::sync::OnceLock<i32> = std::sync::OnceLock::new();

    *API_LEVEL.get_or_init(|| {
        std::process::Command::new("getprop")
            .arg("ro.build.version.sdk")
            .output()
            .ok()
            .and_then(|output| {
                parse_android_api_level_output(output.status.success(), &output.stdout)
            })
            .unwrap_or(0)
    })
}

/// 安全测试：验证 Android API Level 异常输入不会被错误识别为现代系统。
///
/// 预期行为：
/// 合法且大于等于 29 的 API Level 才允许启用 NNAPI。
/// 非法字符串、空字符串、负数和低版本必须采用保守策略。
#[cfg(test)]
mod tests {
    use super::*;

    /// 测试：有效 API Level 应正确解析。
    #[test]
    fn test_android_api_level_parser_accepts_valid_values() {
        assert_eq!(parse_android_api_level(b"28"), Some(28));
        assert_eq!(parse_android_api_level(b"29"), Some(29));
        assert_eq!(parse_android_api_level(b"35"), Some(35));

        // 应允许系统属性值前后存在空白字符。
        assert_eq!(parse_android_api_level(b"  29\n"), Some(29));
    }

    /// 测试：非法、空值和负数不能被误判为有效 API Level。
    #[test]
    fn test_android_api_level_parser_rejects_invalid_values() {
        assert_eq!(parse_android_api_level(b""), None);
        assert_eq!(parse_android_api_level(b"unknown"), None);
        assert_eq!(parse_android_api_level(b"-1"), None);
        assert_eq!(parse_android_api_level(b"0"), None);
        assert_eq!(parse_android_api_level(b"abc29"), None);
        assert_eq!(parse_android_api_level(b"29abc"), None);
        assert_eq!(parse_android_api_level(b"999999999999"), None);
        assert_eq!(parse_android_api_level(&[0xff, 0xfe]), None);
    }

    /// 测试：API Level 低于 29 时不满足 NNAPI 启用条件。
    #[test]
    fn test_android_api_level_nnapi_threshold() {
        assert!(!matches!(
            parse_android_api_level(b"28"),
            Some(level) if level >= 29
        ));

        assert!(matches!(
            parse_android_api_level(b"29"),
            Some(level) if level >= 29
        ));

        // 未知版本必须保守处理，不能启用 NNAPI。
        assert!(!matches!(
            parse_android_api_level(b"unknown"),
            Some(level) if level >= 29
        ));
    }

    #[test]
    fn test_android_api_level_rejects_failed_command() {
        // 即使命令失败时 stdout 中有合法数字，也不能信任它。
        assert_eq!(parse_android_api_level_output(false, b"35"), None);

        assert_eq!(parse_android_api_level_output(true, b"35"), Some(35));

        assert_eq!(parse_android_api_level_output(true, b"unknown"), None);
    }
}
