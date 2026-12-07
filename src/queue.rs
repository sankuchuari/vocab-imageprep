use crate::{DOC, OCR};
use anyhow::{anyhow, Result};
use std::path::PathBuf;
use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering},
    mpsc::{self, SyncSender},
    Arc, OnceLock,
};
use std::thread;

pub type TaskId = u64;

/// 推理流水线细粒度阶段（驱动前端进度条与状态提示）
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProcessStage {
    Queued,
    WarmingUp,
    Rectifying,
    Recognizing,
    Completed,
    Cancelled,
}

/// 原子取消令牌
#[derive(Debug, Clone, Default)]
pub struct CancelToken {
    cancelled: Arc<AtomicBool>,
}

impl CancelToken {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }
}

/// 图像输入源
pub enum ImageInput {
    Path(PathBuf),
    Bytes(Vec<u8>),
}

/// 任务进度与结果回调接口
pub trait TaskObserver: Send + 'static {
    fn on_progress(&mut self, task_id: TaskId, stage: ProcessStage, progress: f32);
    fn on_finished(&mut self, task_id: TaskId, result: Result<String>);
}

struct QueuedJob {
    id: TaskId,
    input: ImageInput,
    cancel_token: CancelToken,
    observer: Box<dyn TaskObserver>,
}

/// 全局有界异步推理队列
pub struct InferenceQueue {
    sender: SyncSender<QueuedJob>,
    next_id: AtomicU64,
}

static GLOBAL_QUEUE: OnceLock<InferenceQueue> = OnceLock::new();

impl InferenceQueue {
    /// 获取全局唯一队列（有界容量 32，防止连续拍照导致内存积压 OOM）
    pub fn global() -> &'static Self {
        GLOBAL_QUEUE.get_or_init(|| Self::start_worker(32))
    }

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

    /// 非阻塞提交推理任务，立即返回 `(TaskId, CancelToken)`
    pub fn submit<O: TaskObserver>(
        &self,
        input: ImageInput,
        mut observer: O,
    ) -> Result<(TaskId, CancelToken)> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let cancel_token = CancelToken::new();

        observer.on_progress(id, ProcessStage::Queued, 0.05);

        let job = QueuedJob {
            id,
            input,
            cancel_token: cancel_token.clone(),
            observer: Box::new(observer),
        };

        self.sender
            .try_send(job)
            .map_err(|_| anyhow!("推理任务队列已满，请稍后再试"))?;

        Ok((id, cancel_token))
    }

    fn execute_job(job: &mut QueuedJob) {
        let id = job.id;

        if job.cancel_token.is_cancelled() {
            job.observer.on_progress(id, ProcessStage::Cancelled, 0.0);
            job.observer.on_finished(id, Err(anyhow!("任务已取消")));
            return;
        }

        // 1. 预热引擎
        job.observer.on_progress(id, ProcessStage::WarmingUp, 0.15);
        if let Err(e) = crate::warmup() {
            job.observer.on_finished(id, Err(e));
            return;
        }

        if job.cancel_token.is_cancelled() {
            job.observer.on_progress(id, ProcessStage::Cancelled, 0.15);
            job.observer.on_finished(id, Err(anyhow!("任务已取消")));
            return;
        }

        // 2. 文档曲面矫正与灰度增强（UVDoc）
        job.observer.on_progress(id, ProcessStage::Rectifying, 0.35);
        let bmp_bytes = match &job.input {
            ImageInput::Path(p) => DOC::doc_main_from_path(p),
            ImageInput::Bytes(b) => DOC::doc_main(b),
        };

        let bmp_bytes = match bmp_bytes {
            Ok(bytes) => bytes,
            Err(e) => {
                job.observer.on_finished(id, Err(e));
                return;
            }
        };

        // 耗时 OCR 前二次取消检查
        if job.cancel_token.is_cancelled() {
            job.observer.on_progress(id, ProcessStage::Cancelled, 0.65);
            job.observer.on_finished(id, Err(anyhow!("任务已取消")));
            return;
        }

        // 3. 文字检测与识别（PP-OCRv6）
        job.observer.on_progress(id, ProcessStage::Recognizing, 0.70);
        match OCR::ocr_main(bmp_bytes) {
            Ok(json) => {
                job.observer.on_progress(id, ProcessStage::Completed, 1.0);
                job.observer.on_finished(id, Ok(json));
            }
            Err(e) => {
                job.observer.on_finished(id, Err(e));
            }
        }
    }
}
