<#
.SYNOPSIS
    自动并行下载、重试、流式解压（原地进度条）、核对完整性并验证 ONNX Runtime 跨平台原生动态库环境。
.DESCRIPTION
    1. 彻底脱离 Python/pip 依赖：直接通过 PyPI JSON API 动态解析 manylinux wheel 直链。
    2. 全流水线并行处理：每个平台独立线程执行「下载 -> 校验 -> 原地解压提取 -> 版本号补齐」，互不阻塞。
    3. 统一轨道实时进度条：下载（0-100%）完成后，在同一行进度条无缝切换为解压提取进度（0-100%）。
    4. 严格路径与完整性校验：自动清理残余缓存，输出全平台动态库完整性核对表。
.EXAMPLE
    .\setup_ort_environment.ps1 -ProjectRoot "C:\Users\Sanku\RustroverProjects\vocab-imageprep"
    .\setup_ort_environment.ps1 -ForceRedownload -MaxConcurrency 4
#>

[CmdletBinding()]
param(
    [switch]$ForceRedownload,
    [string]$ProjectRoot = (Get-Location).Path,
    [int]$MaxRetries = 3,
    [int]$MaxConcurrency = 4
)

$ErrorActionPreference = "Stop"

if ($ProjectRoot -ieq "$env:WINDIR\System32") {
    throw "请勿在 System32 目录下运行！请先 cd 到 vocab-imageprep 项目根目录，或通过 -ProjectRoot 指定路径。"
}

# 统一解析为绝对路径
$ProjectRoot = [System.IO.Path]::GetFullPath($ProjectRoot)
if (-not (Test-Path $ProjectRoot)) {
    New-Item -ItemType Directory -Force -Path $ProjectRoot | Out-Null
}
Set-Location -Path $ProjectRoot

# 加载 .NET 原生压缩与 HTTP 库
Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem
Add-Type -AssemblyName System.Net.Http

# 强制启用 TLS 1.2/1.3（兼容旧版 Windows PowerShell 5.1）
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12 -bor [Net.SecurityProtocolType]::Tls13

function Resolve-ProjectPath {
    param([string]$RelOrAbsPath)
    if ([System.IO.Path]::IsPathRooted($RelOrAbsPath)) {
        return $RelOrAbsPath
    }
    return Join-Path $ProjectRoot $RelOrAbsPath
}

# 直接查询 PyPI JSON API 获取指定平台的 Wheel 直链（脱离 pip）
function Get-PyPiWheelUrl {
    param(
        [string]$PackageName,
        [string]$Version,
        [string]$PlatformTag = "manylinux_2_28_x86_64",
        [string]$PythonTag = "cp310"
    )
    $apiUrl = "https://pypi.org/pypi/$PackageName/$Version/json"
    $meta = Invoke-RestMethod -Uri $apiUrl -TimeoutSec 30
    $matched = $meta.urls | Where-Object {
        $_.packagetype -eq "bdist_wheel" -and
                $_.filename -match $PlatformTag -and
                ($_.filename -match $PythonTag -or $_.filename -match "py3-none")
    } | Select-Object -First 1

    if (-not $matched) {
        throw "在 PyPI 未找到 $PackageName==$Version ($PlatformTag / $PythonTag) 的 Wheel 包。"
    }
    return $matched.url
}

# ================= 配置区 =================
$OrtStandardVer = "1.20.0"
$OrtRocmVer     = "1.21.0"
$RocmRelVer     = "rocm-rel-6.4"

$EnvRoot = Resolve-ProjectPath "environment"

$TargetDirs = @(
    "environment\linux-x64-cpu",
    "environment\linux-x64-cuda",
    "environment\linux-x64-rocm",
    "environment\android-aar"
)

$ExpectedArtifacts = @(
    @{ Path = "environment\linux-x64-cpu\libonnxruntime.so";                     MinMB = 10.0 },
    @{ Path = "environment\linux-x64-cpu\libonnxruntime_providers_shared.so";    MinMB = 0.005 },

    @{ Path = "environment\linux-x64-cuda\libonnxruntime.so";                    MinMB = 10.0 },
    @{ Path = "environment\linux-x64-cuda\libonnxruntime_providers_cuda.so";     MinMB = 500.0 },
    @{ Path = "environment\linux-x64-cuda\libonnxruntime_providers_shared.so";   MinMB = 0.005 },

    @{ Path = "environment\linux-x64-rocm\libonnxruntime.so";                    MinMB = 15.0 },
    @{ Path = "environment\linux-x64-rocm\libonnxruntime_providers_rocm.so";     MinMB = 800.0 },
    @{ Path = "environment\linux-x64-rocm\libonnxruntime_providers_shared.so";   MinMB = 0.005 },

    @{ Path = "environment\android-aar\jni\arm64-v8a\libonnxruntime.so";         MinMB = 10.0 },
    @{ Path = "environment\android-aar\jni\armeabi-v7a\libonnxruntime.so";       MinMB = 8.0 },
    @{ Path = "environment\android-aar\jni\x86\libonnxruntime.so";               MinMB = 10.0 },
    @{ Path = "environment\android-aar\jni\x86_64\libonnxruntime.so";            MinMB = 10.0 }
)
# ==========================================

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  ONNX Runtime 跨平台环境并行部署与完整性验证脚本" -ForegroundColor Cyan
Write-Host "  项目根目录: $ProjectRoot" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

# 1. 清理历史临时目录
Write-Host "`n[清理] 正在清理系统临时目录中的历史下载缓存..." -ForegroundColor DarkGray
Get-ChildItem -Path $env:TEMP -Filter "ort_env_setup_*" -Directory -ErrorAction SilentlyContinue |
        Remove-Item -Recurse -Force -ErrorAction SilentlyContinue

if ($ForceRedownload) {
    Write-Host "[提示] 已启用 -ForceRedownload，正在清理旧的 environment 目录..." -ForegroundColor Yellow
    if (Test-Path $EnvRoot) {
        Remove-Item -Recurse -Force $EnvRoot
    }
}

foreach ($d in $TargetDirs) {
    $fullD = Resolve-ProjectPath $d
    New-Item -ItemType Directory -Force -Path $fullD | Out-Null
}

$tmpDir = Join-Path $env:TEMP ("ort_env_setup_" + [System.Guid]::NewGuid().ToString("N").Substring(0, 8))
New-Item -ItemType Directory -Force -Path $tmpDir | Out-Null

try {
    # ------------------------------------------------------------
    # 阶段 1：构建流水线任务列表并解析 PyPI 直链
    # ------------------------------------------------------------
    Write-Host "`n[解析] 正在检查本地缓存并解析远端下载地址..." -ForegroundColor Cyan
    $pipelineTasks = @()

    # 任务 1: Android AAR
    $androidDir   = Resolve-ProjectPath "environment\android-aar"
    $androidCheck = Join-Path $androidDir "jni\arm64-v8a\libonnxruntime.so"
    if (-not (Test-Path $androidCheck)) {
        $pipelineTasks += @{
            Id          = 1
            Key         = "android"
            Name        = "Android AAR ($OrtStandardVer)"
            Url         = "https://repo1.maven.org/maven2/com/microsoft/onnxruntime/onnxruntime-android/$OrtStandardVer/onnxruntime-android-$OrtStandardVer.aar"
            DestZip     = Join-Path $tmpDir "onnxruntime-android.zip"
            MinMB       = 20.0
            TargetDir   = $androidDir
            CheckFile   = $androidCheck
            Version     = $OrtStandardVer
            IsAar       = $true
        }
    } else {
        Write-Host "  [跳过] Android AAR 已存在" -ForegroundColor DarkGray
    }

    # 任务 2: Linux x64 CPU
    $cpuDir   = Resolve-ProjectPath "environment\linux-x64-cpu"
    $cpuCheck = Join-Path $cpuDir "libonnxruntime.so"
    if (-not (Test-Path $cpuCheck)) {
        Write-Host "  [查询] 正在从 PyPI 解析 onnxruntime==$OrtStandardVer 直链..." -ForegroundColor DarkGray
        $cpuUrl = Get-PyPiWheelUrl -PackageName "onnxruntime" -Version $OrtStandardVer
        $pipelineTasks += @{
            Id          = 2
            Key         = "cpu"
            Name        = "Linux x64 CPU ($OrtStandardVer)"
            Url         = $cpuUrl
            DestZip     = Join-Path $tmpDir "cpu.zip"
            MinMB       = 8.0
            TargetDir   = $cpuDir
            CheckFile   = $cpuCheck
            Version     = $OrtStandardVer
            IsAar       = $false
        }
    } else {
        Write-Host "  [跳过] Linux x64 CPU 动态库已存在" -ForegroundColor DarkGray
    }

    # 任务 3: Linux x64 CUDA
    $cudaDir   = Resolve-ProjectPath "environment\linux-x64-cuda"
    $cudaCheck = Join-Path $cudaDir "libonnxruntime.so"
    if (-not (Test-Path $cudaCheck)) {
        Write-Host "  [查询] 正在从 PyPI 解析 onnxruntime-gpu==$OrtStandardVer 直链..." -ForegroundColor DarkGray
        $cudaUrl = Get-PyPiWheelUrl -PackageName "onnxruntime-gpu" -Version $OrtStandardVer
        $pipelineTasks += @{
            Id          = 3
            Key         = "cuda"
            Name        = "Linux x64 CUDA ($OrtStandardVer)"
            Url         = $cudaUrl
            DestZip     = Join-Path $tmpDir "cuda.zip"
            MinMB       = 150.0
            TargetDir   = $cudaDir
            CheckFile   = $cudaCheck
            Version     = $OrtStandardVer
            IsAar       = $false
        }
    } else {
        Write-Host "  [跳过] Linux x64 CUDA 动态库已存在" -ForegroundColor DarkGray
    }

    # 任务 4: Linux x64 ROCm
    $rocmDir   = Resolve-ProjectPath "environment\linux-x64-rocm"
    $rocmCheck = Join-Path $rocmDir "libonnxruntime.so"
    if (-not (Test-Path $rocmCheck)) {
        $pipelineTasks += @{
            Id          = 4
            Key         = "rocm"
            Name        = "Linux x64 ROCm ($OrtRocmVer)"
            Url         = "https://repo.radeon.com/rocm/manylinux/${RocmRelVer}/onnxruntime_rocm-${OrtRocmVer}-cp310-cp310-linux_x86_64.whl"
            DestZip     = Join-Path $tmpDir "rocm.zip"
            MinMB       = 150.0
            TargetDir   = $rocmDir
            CheckFile   = $rocmCheck
            Version     = $OrtRocmVer
            IsAar       = $false
        }
    } else {
        Write-Host "  [跳过] Linux x64 ROCm 动态库已存在" -ForegroundColor DarkGray
    }

    # ------------------------------------------------------------
    # 阶段 2：并发流水线执行（下载 -> 校验 -> 原地进度条解压提取）
    # ------------------------------------------------------------
    if ($pipelineTasks.Count -gt 0) {
        Write-Host "`n[执行] 启动 $($pipelineTasks.Count) 个并行下载与解压流水线 (最大并发: $MaxConcurrency)..." -ForegroundColor Green

        # 线程安全的共享进度字典
        $progressMap = [System.Collections.Hashtable]::Synchronized(@{})
        foreach ($t in $pipelineTasks) {
            $progressMap[$t.Key] = [System.Collections.Hashtable]::Synchronized(@{
                Percent = 0
                Status  = "等待调度..."
                Done    = $false
                Error   = $null
            })
        }

        # Worker 脚本：在同一个线程与进度轨道内完成「下载 -> 校验 -> 流式解压提取」
        $workerScript = {
            param($Task, $ProgressState, $MaxRetries)

            Add-Type -AssemblyName System.Net.Http
            Add-Type -AssemblyName System.IO.Compression
            Add-Type -AssemblyName System.IO.Compression.FileSystem
            [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12 -bor [Net.SecurityProtocolType]::Tls13

            $handler = New-Object System.Net.Http.HttpClientHandler
            $handler.AllowAutoRedirect = $true
            $client = New-Object System.Net.Http.HttpClient($handler)
            $client.Timeout = [TimeSpan]::FromMinutes(20)
            $client.DefaultRequestHeaders.UserAgent.ParseAdd("Mozilla/5.0 (Windows NT 10.0; Win64; x64) ORT-Setup/2.1")

            $downloadOk = $false
            $actualMB   = 0.0

            try {
                # --- 子阶段 A：带重试的流式下载 ---
                for ($attempt = 1; $attempt -le $MaxRetries; $attempt++) {
                    try {
                        if (Test-Path $Task.DestZip) { Remove-Item -Force $Task.DestZip }
                        $ProgressState.Status = if ($attempt -gt 1) { "[下载] 第 $attempt/$MaxRetries 次重试连接中..." } else { "[下载] 正在连接服务器..." }
                        $ProgressState.Percent = 0

                        $response = $client.GetAsync($Task.Url, [System.Net.Http.HttpCompletionOption]::ResponseHeadersRead).GetAwaiter().GetResult()
                        $null = $response.EnsureSuccessStatusCode()

                        $totalBytes = $response.Content.Headers.ContentLength
                        if ($null -eq $totalBytes) { $totalBytes = -1L }

                        $inStream  = $response.Content.ReadAsStreamAsync().GetAwaiter().GetResult()
                        $outStream = [System.IO.File]::Create($Task.DestZip)

                        try {
                            $buffer = New-Object byte[] 65536
                            $downloaded = 0L
                            $lastTick = [Environment]::TickCount

                            while (($read = $inStream.Read($buffer, 0, $buffer.Length)) -gt 0) {
                                $outStream.Write($buffer, 0, $read)
                                $downloaded += $read

                                $now = [Environment]::TickCount
                                if (($now - $lastTick) -ge 100) {
                                    $lastTick = $now
                                    $dlMB = [math]::Round($downloaded / 1MB, 1)
                                    if ($totalBytes -gt 0) {
                                        $totMB = [math]::Round($totalBytes / 1MB, 1)
                                        $pct = [math]::Min(99, [int](($downloaded * 100) / $totalBytes))
                                        $ProgressState.Percent = $pct
                                        $ProgressState.Status = "[下载] $dlMB MB / $totMB MB ($pct%)"
                                    } else {
                                        $ProgressState.Percent = -1
                                        $ProgressState.Status = "[下载] 已接收 $dlMB MB (未知总大小)"
                                    }
                                }
                            }
                        }
                        finally {
                            $outStream.Dispose()
                            $inStream.Dispose()
                            $response.Dispose()
                        }

                        $actualMB = [math]::Round((Get-Item $Task.DestZip).Length / 1MB, 2)
                        if ($actualMB -lt $Task.MinMB) {
                            throw "体积异常 (${actualMB} MB < 预期 ${Task.MinMB} MB)"
                        }

                        $downloadOk = $true
                        break
                    }
                    catch {
                        $errMsg = $_.Exception.Message
                        if ($attempt -eq $MaxRetries) {
                            throw "下载失败: $errMsg"
                        }
                        $ProgressState.Status = "[下载] 出错 ($errMsg)，3秒后重试..."
                        Start-Sleep -Seconds 3
                    }
                }

                if (-not $downloadOk) { return }

                # --- 子阶段 B：下载完成，原地切换进度条直接解压提取 ---
                $ProgressState.Percent = 0
                $ProgressState.Status  = "[解压] 准备读取归档文件..."

                # 清理目标目录中的残余文件
                if (Test-Path $Task.TargetDir) {
                    Get-ChildItem -Path $Task.TargetDir -Force -ErrorAction SilentlyContinue | Remove-Item -Recurse -Force
                } else {
                    New-Item -ItemType Directory -Force -Path $Task.TargetDir | Out-Null
                }

                $zipArchive = [System.IO.Compression.ZipFile]::OpenRead($Task.DestZip)
                try {
                    # 筛选需要提取的 Zip 条目
                    $targetEntries = @()
                    foreach ($entry in $zipArchive.Entries) {
                        # 跳过目录项
                        if ([string]::IsNullOrEmpty($entry.Name)) { continue }

                        if ($Task.IsAar) {
                            $targetEntries += $entry
                        } else {
                            # Wheel 包仅精准提取 onnxruntime/capi/ 下的动态库，跳过无关的 Python 源码与 pybind 绑定
                            $normPath = $entry.FullName.Replace('\', '/')
                            if ($normPath -match '(^|/)onnxruntime/capi/libonnxruntime[^/]*\.so') {
                                $targetEntries += $entry
                            }
                        }
                    }

                    if ($targetEntries.Count -eq 0) {
                        throw "归档内未找到任何匹配的目标文件"
                    }

                    # 计算总未压缩字节数用于驱动解压进度条
                    $totalUncompressed = 0L
                    foreach ($e in $targetEntries) { $totalUncompressed += $e.Length }
                    if ($totalUncompressed -le 0) { $totalUncompressed = 1L }

                    $extractedBytes = 0L
                    $lastTick = [Environment]::TickCount
                    $extractBuffer = New-Object byte[] 131072

                    foreach ($entry in $targetEntries) {
                        if ($Task.IsAar) {
                            $relOut = $entry.FullName.Replace('/', [System.IO.Path]::DirectorySeparatorChar)
                            $destFile = Join-Path $Task.TargetDir $relOut
                            $parentDir = [System.IO.Path]::GetDirectoryName($destFile)
                            if (-not (Test-Path $parentDir)) {
                                New-Item -ItemType Directory -Force -Path $parentDir | Out-Null
                            }
                        } else {
                            $destFile = Join-Path $Task.TargetDir $entry.Name
                        }

                        $entryStream = $entry.Open()
                        $fileStream  = [System.IO.File]::Create($destFile)
                        try {
                            while (($read = $entryStream.Read($extractBuffer, 0, $extractBuffer.Length)) -gt 0) {
                                $fileStream.Write($extractBuffer, 0, $read)
                                $extractedBytes += $read

                                $now = [Environment]::TickCount
                                if (($now - $lastTick) -ge 80) {
                                    $lastTick = $now
                                    $extMB = [math]::Round($extractedBytes / 1MB, 1)
                                    $totExtMB = [math]::Round($totalUncompressed / 1MB, 1)
                                    $pct = [math]::Min(99, [int](($extractedBytes * 100) / $totalUncompressed))
                                    $ProgressState.Percent = $pct
                                    $ProgressState.Status  = "[解压] $($entry.Name) ($extMB MB / $totExtMB MB, $pct%)"
                                }
                            }
                        }
                        finally {
                            $fileStream.Dispose()
                            $entryStream.Dispose()
                        }
                    }
                }
                finally {
                    $zipArchive.Dispose()
                }

                # 补齐无版本号后缀的主库文件 (如 libonnxruntime.so.1.20.0 -> libonnxruntime.so)
                if (-not $Task.IsAar) {
                    $verSo = Join-Path $Task.TargetDir "libonnxruntime.so.$($Task.Version)"
                    if (Test-Path $verSo) {
                        Copy-Item -Path $verSo -Destination $Task.CheckFile -Force
                    }
                }

                if (-not (Test-Path $Task.CheckFile)) {
                    throw "解压提取完成，但缺少关键文件: $($Task.CheckFile)"
                }

                $ProgressState.Percent = 100
                $ProgressState.Status  = "完成 (下载 ${actualMB} MB -> 已提取就绪)"
                $ProgressState.Done    = $true
            }
            catch {
                $errMsg = $_.Exception.Message
                $ProgressState.Error  = $errMsg
                $ProgressState.Status = "失败: $errMsg"
                $ProgressState.Done   = $true
            }
            finally {
                $client.Dispose()
                $handler.Dispose()
            }
        }

        # 创建 RunspacePool 并启动所有流水线任务
        $pool = [RunspaceFactory]::CreateRunspacePool(1, $MaxConcurrency)
        $pool.Open()
        $jobs = @()

        try {
            foreach ($t in $pipelineTasks) {
                $ps = [PowerShell]::Create()
                $ps.RunspacePool = $pool
                $null = $ps.AddScript($workerScript).AddArgument($t).AddArgument($progressMap[$t.Key]).AddArgument($MaxRetries)
                $jobs += @{
                    Task   = $t
                    PS     = $ps
                    Handle = $ps.BeginInvoke()
                }
            }

            # 主线程轮询渲染每个任务的独立进度条（下载与解压共用同一 Id，实现原地平滑切换）
            while ($true) {
                $allDone = $true
                foreach ($t in $pipelineTasks) {
                    $st = $progressMap[$t.Key]
                    if (-not $st.Done) { $allDone = $false }

                    Write-Progress -Id $t.Id -Activity "[$($t.Name)]" -Status $st.Status -PercentComplete $st.Percent
                }

                if ($allDone) { break }
                Start-Sleep -Milliseconds 120
            }

            # 清理进度条并汇总执行结果
            $failedTasks = @()
            foreach ($j in $jobs) {
                $null = $j.PS.EndInvoke($j.Handle)
                $j.PS.Dispose()
                Write-Progress -Id $j.Task.Id -Activity "[$($j.Task.Name)]" -Completed

                $st = $progressMap[$j.Task.Key]
                if ($st.Error) {
                    $failedTasks += "  - $($j.Task.Name): $($st.Error)"
                } else {
                    Write-Host "  [完成] $($j.Task.Name) -> $($st.Status)" -ForegroundColor DarkGreen
                }
            }

            if ($failedTasks.Count -gt 0) {
                throw "以下并行流水线任务失败：`n$($failedTasks -join "`n")"
            }
        }
        finally {
            $pool.Close()
            $pool.Dispose()
        }
    }
}
finally {
    if (Test-Path $tmpDir) {
        Remove-Item -Recurse -Force $tmpDir -ErrorAction SilentlyContinue
    }
}

# ============================================================
# 阶段 3：自动完整性核对与输出详细确认清单
# ============================================================
Write-Host "`n============================================================" -ForegroundColor Cyan
Write-Host "  正在执行文件完整性与体积阈值校验..." -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

$verifyResults = @()
$hasError = $false

foreach ($item in $ExpectedArtifacts) {
    $relPath  = $item.Path
    $fullPath = Resolve-ProjectPath $relPath
    $minMB    = $item.MinMB

    if (Test-Path $fullPath) {
        $fileInfo = Get-Item $fullPath
        $sizeMB   = [math]::Round($fileInfo.Length / 1MB, 2)
        if ($sizeMB -ge $minMB) {
            $status = "PASS"
        } else {
            $status   = "SIZE_TOO_SMALL (< ${minMB}MB)"
            $hasError = $true
        }
    } else {
        $sizeMB   = 0
        $status   = "MISSING"
        $hasError = $true
    }

    $verifyResults += [PSCustomObject]@{
        Status       = $status
        "Size(MB)"   = $sizeMB
        RelativePath = $relPath
    }
}

$verifyResults | Format-Table -AutoSize

$summaryDirs = @(
    "environment\linux-x64-cpu",
    "environment\linux-x64-cuda",
    "environment\linux-x64-rocm",
    "environment\android-aar\jni"
)

Write-Host ">>> 各目录实际归档文件明细：" -ForegroundColor Cyan
foreach ($d in $summaryDirs) {
    $fullD = Resolve-ProjectPath $d
    if (Test-Path $fullD) {
        $files   = Get-ChildItem -Path $fullD -Recurse -File
        $count   = $files.Count
        $totalMB = [math]::Round((($files | Measure-Object -Property Length -Sum).Sum / 1MB), 2)
        Write-Host ("  - {0,-32} : {1,2} 个文件, 共 {2,8} MB" -f $d, $count, $totalMB)
    }
}

Write-Host "`n============================================================" -ForegroundColor Cyan
if ($hasError) {
    Write-Host "  [校验失败] 存在缺失或体积异常的动态库文件，请检查上方标红项或网络代理！" -ForegroundColor Red
    Write-Host "============================================================" -ForegroundColor Cyan
    exit 1
} else {
    Write-Host "  [校验通过] 所有平台（CPU / CUDA / ROCm / Android）动态库完整无误！" -ForegroundColor Green
    Write-Host "============================================================" -ForegroundColor Cyan
    exit 0
}
