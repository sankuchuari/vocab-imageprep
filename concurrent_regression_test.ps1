$ErrorActionPreference = "Stop"

for ($i = 1; $i -le 10; $i++) {
    Write-Host "进程内并发测试：第 $i 轮"
    cargo test test_model_cache_concurrent_atomic_write

    if ($LASTEXITCODE -ne 0) {
        throw "进程内并发测试第 $i 轮失败"
    }

    Write-Host "跨进程并发测试：第 $i 轮"
    cargo test test_model_cache_cross_process_concurrent_write

    if ($LASTEXITCODE -ne 0) {
        throw "跨进程并发测试第 $i 轮失败"
    }
}

Write-Host "全部 10 轮测试通过"