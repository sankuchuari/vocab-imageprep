//! 异步 OCR 推理调度与任务队列模块。
//!
//! 提供有界后台单线程推理队列（[`InferenceQueue`]），支持任务的非阻塞提交、
//! 协作式取消（[`CancelToken`]）以及基于观察者模式的细粒度进度与 Panic 隔离回调（[`TaskObserver`]）。

use std::path::PathBuf;
use std::sync::{
    Arc, OnceLock,
    atomic::{AtomicBool, AtomicU64, Ordering},
    mpsc::{self, SyncSender, TrySendError},
};
use std::thread;

use anyhow::{Result, anyhow};

use crate::{doc, ocr};

/// 全局唯一推理任务标识符。
pub type TaskId = u64;

/// 推理流水线细粒度执行阶段。
///
/// 用于驱动前端进度条渲染与实时状态文案展示。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProcessStage {
    /// 任务已进入有界队列，等待后台工作线程调度。
    Queued,
    /// 正在初始化并预热底层推理引擎与模型权重。
    WarmingUp,
    /// 正在执行文档曲面矫正与图像灰度增强（UVDoc）。
    Rectifying,
    /// 正在执行文本行检测与字符识别（PP-OCRv6）。
    Recognizing,
    /// 流水线全部执行完毕，已生成最终识别结果。
    Completed,
    /// 任务在执行前或阶段切换时被外部主动取消。
    Cancelled,
}

/// 跨线程协作式取消令牌。
///
/// 内部通过 [`Arc<AtomicBool>`] 实现无锁状态共享，可在任意线程安全克隆并触发取消。
#[derive(Debug, Clone, Default)]
pub struct CancelToken {
    cancelled: Arc<AtomicBool>,
}

impl CancelToken {
    /// 创建一个处于未取消状态的令牌实例。
    pub fn new() -> Self {
        Self::default()
    }

    /// 标记当前任务为已取消状态。
    ///
    /// 使用 [`Ordering::Release`] 确保取消信号能及时对后台工作线程可见。
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    /// 检查当前任务是否已被取消。
    ///
    /// 使用 [`Ordering::Acquire`] 与 [`CancelToken::cancel`] 配对，保证内存可见性。
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }
}

/// 待推理图像的输入数据源。
pub enum ImageInput {
    /// 本地文件系统中的图像路径。
    Path(PathBuf),
    /// 内存中的原始图像编码字节流（如 JPEG / PNG / BMP）。
    Bytes(Vec<u8>),
}

/// 推理任务生命周期与进度回调接口。
///
/// 实现者需满足 `Send + 'static` 约束，以便安全跨越线程边界传递至后台推理工作线程。
/// 若回调内部发生 Panic，[`InferenceQueue`] 会自动捕获并隔离异常，防止破坏后台工作线程。
pub trait TaskObserver: Send + 'static {
    /// 当任务进入新阶段或进度更新时触发。
    ///
    /// # 参数
    /// * `task_id` - 当前任务 ID。
    /// * `stage` - 当前所处的流水线阶段。
    /// * `progress` - 归一化进度值，范围 `[0.0, 1.0]`。
    fn on_progress(&mut self, task_id: TaskId, stage: ProcessStage, progress: f32);

    /// 当任务终止（成功完成、发生错误或被取消）时触发，每个任务严格仅调用一次。
    ///
    /// # 参数
    /// * `task_id` - 当前任务 ID。
    /// * `result` - 成功时返回序列化后的 JSON 字符串，失败或取消时返回对应错误。
    fn on_finished(&mut self, task_id: TaskId, result: Result<String>);
}

/// 封装在队列中流转的内部任务单元。
struct QueuedJob {
    id: TaskId,
    input: ImageInput,
    cancel_token: CancelToken,
    observer: Box<dyn TaskObserver>,
}

/// 全局有界异步推理队列。
///
/// 采用单工作线程消费者模型串行处理推理任务，避免并发模型推理引发的显存/内存峰值溢出（OOM）。
pub struct InferenceQueue {
    sender: SyncSender<QueuedJob>,
    next_id: AtomicU64,
}

/// 进程级全局推理队列单例。
static GLOBAL_QUEUE: OnceLock<InferenceQueue> = OnceLock::new();

impl InferenceQueue {
    /// 获取全局唯一的推理队列单例。
    ///
    /// 首次调用时惰性初始化后台工作线程，队列有界容量固定为 `32`，
    /// 用于在高频连续拍照场景下提供背压保护，防止内存积压导致 OOM。
    pub fn global() -> &'static Self {
        GLOBAL_QUEUE.get_or_init(|| Self::start_worker(32))
    }

    /// 创建指定容量的有界同步通道并启动后台推理工作线程。
    ///
    /// # 参数
    /// * `capacity` - 有界队列最大缓冲任务数。
    ///
    /// # Panics
    /// 若操作系统拒绝创建后台线程（资源耗尽），将触发 panic。
    fn start_worker(capacity: usize) -> Self {
        let (tx, rx) = mpsc::sync_channel::<QueuedJob>(capacity);

        thread::Builder::new()
            .name("vocab-inference-worker".to_string())
            .spawn(move || {
                while let Ok(mut job) = rx.recv() {
                    Self::execute_job(&mut job);
                }
            })
            .expect("启动推理后台工作线程失败");

        Self {
            sender: tx,
            next_id: AtomicU64::new(1),
        }
    }

    /// 非阻塞提交推理任务至后台有界队列。
    ///
    /// # 描述
    /// 立即返回而不会阻塞调用方线程（如 UI 主线程）。若队列已满（容量上限 `32`）则立即返回背压错误，
    /// 且不会提前触发任何 `on_progress` 回调，保证“凡是收到进度回调的任务必有 `on_finished` 闭环”。
    ///
    /// # 参数
    /// * `input` - 待推理的图像数据源（[`ImageInput::Path`] 或 [`ImageInput::Bytes`]）。
    /// * `mode` - 任务输出模式控制（[`OutputMode`]）。
    /// * `observer` - 实现了 [`TaskObserver`] 的生命周期与进度回调观察者。
    ///
    /// # 返回值
    /// 成功入队时返回二元组 `(task_id, cancel_token)`，可用于追踪进度或随时取消任务。
    ///
    /// # 错误
    /// 当有界队列已满触发背压保护或后台工作线程已退出时返回 [`anyhow::Error`]。
    pub fn submit<O: TaskObserver>(
        &self,
        input: ImageInput,
        mode: OutputMode,
        observer: O,
    ) -> Result<(TaskId, CancelToken)> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let cancel_token = CancelToken::new();

        let job = QueuedJob {
            id,
            input,
            mode,
            cancel_token: cancel_token.clone(),
            observer: Box::new(observer),
        };

        self.sender.try_send(job).map_err(|err| match err {
            TrySendError::Full(_) => anyhow!("推理任务队列已满（容量 32），请稍后再试"),
            TrySendError::Disconnected(_) => anyhow!("后台推理工作线程已意外退出"),
        })?;

        Ok((id, cancel_token))
    }

    /// 安全触发观察者进度回调，捕获外部回调内部发生的 Panic，防止击穿后台工作线程。
    ///
    /// # 参数
    /// * `job` - 当前正在执行的队列任务。
    /// * `stage` - 流水线阶段标识。
    /// * `progress` - 归一化进度值（`0.0..=1.0`）。
    ///
    /// # 返回值
    /// 回调正常返回时返回 `Ok(())`；若观察者内部发生 Panic，返回包含错误描述的 `Err(String)`。
    fn notify_progress_safely(
        job: &mut QueuedJob,
        stage: ProcessStage,
        progress: f32,
    ) -> std::result::Result<(), String> {
        let id = job.id;
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            job.observer.on_progress(id, stage, progress);
        }))
        .map_err(|_| format!("任务 #{id} 的 TaskObserver::on_progress 发生 Panic"))
    }

    /// 安全触发观察者完成/终止回调，隔离 `on_finished` 内部的潜在 Panic。
    ///
    /// # 参数
    /// * `job` - 当前正在执行的队列任务。
    /// * `result` - 传递给观察者的最终执行结果。
    fn notify_finished_safely(job: &mut QueuedJob, result: Result<String>) {
        let id = job.id;
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            job.observer.on_finished(id, result);
        }));
    }

    /// 在后台工作线程中按顺序执行单个推理任务的完整流水线。
    ///
    /// # 执行流程
    /// 取消检查 -> 入队进度派发 -> 引擎预热 -> 文档曲面矫正 -> 二次取消检查 -> OCR 文字识别。
    ///
    /// # 异常隔离契约
    /// 所有对 [`TaskObserver::on_progress`] 与 [`TaskObserver::on_finished`] 的调用均通过 `catch_unwind` 包裹；
    /// 若观察者进度回调发生 Panic，立即中止当前任务并尝试调用 `on_finished` 通知失败，绝不向外展开导致工作线程退出。
    fn execute_job(job: &mut QueuedJob) {
        macro_rules! report_progress {
            ($stage:expr, $progress:expr) => {
                if let Err(msg) = Self::notify_progress_safely(job, $stage, $progress) {
                    Self::notify_finished_safely(job, Err(anyhow!(msg)));
                    return;
                }
            };
        }

        // 阶段 0：出队后执行前检查是否已在排队期间被取消
        if job.cancel_token.is_cancelled() {
            report_progress!(ProcessStage::Cancelled, 0.0);
            Self::notify_finished_safely(job, Err(anyhow!("任务已取消")));
            return;
        }

        // 任务已成功入队并进入调度（进度 5%）
        report_progress!(ProcessStage::Queued, 0.05);

        // 阶段 1：预热推理引擎（进度 15%，按需预热对应引擎）
        report_progress!(ProcessStage::WarmingUp, 0.15);
        let warmup_res = match job.mode {
            OutputMode::Ocr => crate::warmup(),
            OutputMode::ScanImage { .. } | OutputMode::ElementLayers => doc::warmup(),
        };
        if let Err(e) = warmup_res {
            Self::notify_finished_safely(job, Err(e));
            return;
        }

        // 预热完成后检查取消状态
        if job.cancel_token.is_cancelled() {
            report_progress!(ProcessStage::Cancelled, 0.15);
            Self::notify_finished_safely(job, Err(anyhow!("任务已取消")));
            return;
        }

        // 阶段 1.5：安全读取输入字节流
        let raw_bytes = match &job.input {
            ImageInput::Path(p) => doc::read_image_file_bounded(p),
            ImageInput::Bytes(b) => Ok(b.clone()),
        };
        let raw_bytes = match raw_bytes {
            Ok(bytes) => bytes,
            Err(e) => {
                Self::notify_finished_safely(job, Err(e));
                return;
            }
        };

        // 阶段 2：文档曲面矫正与分支分发（UVDoc，进度 35%）
        report_progress!(ProcessStage::Rectifying, 0.35);

        match job.mode {
            OutputMode::ScanImage { is_color } => {
                match doc::scan_bytes_to_output(&raw_bytes, is_color) {
                    Ok(output) => {
                        report_progress!(ProcessStage::Completed, 1.0);
                        Self::notify_finished_safely(job, Ok(output));
                    }
                    Err(e) => Self::notify_finished_safely(job, Err(e)),
                }
            }
            OutputMode::ElementLayers => {
                Self::notify_finished_safely(
                    job,
                    Err(anyhow!("ElementLayers 元素图层提取功能即将推出")),
                );
            }
            OutputMode::Ocr => {
                let bmp_bytes = match doc::doc_main(&raw_bytes) {
                    Ok(bytes) => bytes,
                    Err(e) => {
                        Self::notify_finished_safely(job, Err(e));
                        return;
                    }
                };

                // 阶段 2.5：高耗时 OCR 推理前的二次取消检查（进度 65%）
                if job.cancel_token.is_cancelled() {
                    report_progress!(ProcessStage::Cancelled, 0.65);
                    Self::notify_finished_safely(job, Err(anyhow!("任务已取消")));
                    return;
                }

                // 阶段 3：文字检测与识别（PP-OCRv6，进度 70% -> 100%）
                report_progress!(ProcessStage::Recognizing, 0.70);
                match ocr::ocr_main_structured(bmp_bytes) {
                    Ok(resp) => {
                        report_progress!(ProcessStage::Completed, 1.0);
                        Self::notify_finished_safely(job, Ok(PipelineOutput::Ocr(resp)));
                    }
                    Err(e) => Self::notify_finished_safely(job, Err(e)),
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use parking_lot::Mutex;
    use std::sync::mpsc;
    use std::time::Duration;

    struct TestObserver {
        stages: Arc<Mutex<Vec<ProcessStage>>>,
        finished_tx: mpsc::Sender<Result<String>>,
    }

    impl TaskObserver for TestObserver {
        fn on_progress(&mut self, _task_id: TaskId, stage: ProcessStage, _progress: f32) {
            self.stages.lock().push(stage);
        }

        fn on_finished(&mut self, _task_id: TaskId, result: Result<String>) {
            let _ = self.finished_tx.send(result);
        }
    }

    #[test]
    fn test_cancel_token_semantics() {
        let token = CancelToken::new();
        assert!(!token.is_cancelled());

        let cloned = token.clone();
        cloned.cancel();
        assert!(token.is_cancelled());
    }

    #[test]
    fn test_queue_cancelled_job_notifies_once() {
        let queue = InferenceQueue::start_worker(4);
        let stages = Arc::new(Mutex::new(Vec::new()));
        let (tx, rx) = mpsc::channel();

        let observer = TestObserver {
            stages,
            finished_tx: tx,
        };

        let (_id, token) = queue
            .submit(ImageInput::Bytes(vec![1, 2, 3]), observer)
            .expect("提交任务应成功");
        token.cancel();

        let res = rx
            .recv_timeout(Duration::from_secs(15))
            .expect("应在超时前收到 on_finished 回调");
        assert!(res.is_err());
        assert!(rx.try_recv().is_err(), "on_finished 只能触发一次");

        // 额外验证：先占位阻塞工作线程或使用已取消令牌，出队即秒退
        let (tx2, rx2) = mpsc::channel();
        let observer2 = TestObserver {
            stages: Arc::new(Mutex::new(Vec::new())),
            finished_tx: tx2,
        };
        let (_id2, token2) = queue
            .submit(ImageInput::Bytes(vec![1, 2, 3]), observer2)
            .expect("提交第二个任务应成功");
        token2.cancel();
        let res2 = rx2
            .recv_timeout(Duration::from_secs(5))
            .expect("第二个任务应在超时前收到 on_finished 回调");
        assert!(res2.is_err());
    }

    /// 安全测试：验证 TaskObserver 回调发生 Panic 时不会直接向外传播。
    ///
    /// 漏洞背景：
    /// 当前 execute_job 直接调用外部实现的 on_progress，
    /// 没有使用 Panic 隔离机制。
    ///
    /// 攻击场景：
    /// 外部观察者在进度回调中主动 panic!()。
    ///
    /// 预期行为：
    /// 1. execute_job 不应因为观察者 Panic 而直接展开退出。
    /// 2. 应尽可能调用 on_finished 通知任务失败。
    /// 3. 不应让单个观察者的异常破坏后台任务调度。
    #[test]
    fn test_observer_panic_does_not_escape_job_execution() {
        use std::panic::{AssertUnwindSafe, catch_unwind};
        use std::sync::atomic::{AtomicBool, Ordering};

        struct PanicObserver {
            finished: Arc<AtomicBool>,
        }

        impl TaskObserver for PanicObserver {
            fn on_progress(&mut self, _task_id: TaskId, _stage: ProcessStage, _progress: f32) {
                panic!("模拟恶意或异常 TaskObserver 回调");
            }

            fn on_finished(&mut self, _task_id: TaskId, _result: Result<String>) {
                self.finished.store(true, Ordering::SeqCst);
            }
        }

        let finished = Arc::new(AtomicBool::new(false));

        let mut job = QueuedJob {
            id: 999,
            input: ImageInput::Bytes(vec![1, 2, 3]),
            cancel_token: CancelToken::new(),
            observer: Box::new(PanicObserver {
                finished: finished.clone(),
            }),
        };

        // 捕获任务执行过程中未处理的 Panic。
        let execution = catch_unwind(AssertUnwindSafe(|| {
            InferenceQueue::execute_job(&mut job);
        }));

        assert!(execution.is_ok(), "观察者 Panic 不应直接逃逸任务执行函数");

        assert!(
            finished.load(Ordering::SeqCst),
            "观察者回调异常后仍应尽可能收到 on_finished 通知"
        );
    }
}
