#!/usr/bin/env bash
# ==============================================================================
# 名称: setup_ort_environment.sh
# 描述: 自动并行下载、重试、流式解压（原地进度条）、核对完整性并验证
#       ONNX Runtime 跨平台原生动态库环境（支持国内镜像加速与官方回退）。
# ==============================================================================

set -euo pipefail

FORCE_REDOWNLOAD=0
USE_OFFICIAL_ONLY=0
PROJECT_ROOT="$(pwd)"
MAX_RETRIES=3

while [[ $# -gt 0 ]]; do
    case "$1" in
        -f|--force-redownload)
            FORCE_REDOWNLOAD=1
            shift
            ;;
        --official-only)
            USE_OFFICIAL_ONLY=1
            shift
            ;;
        -p|--project-root)
            PROJECT_ROOT="$2"
            shift 2
            ;;
        -r|--max-retries)
            MAX_RETRIES="$2"
            shift 2
            ;;
        -h|--help)
            echo "用法: $0 [--project-root <路径>] [--force-redownload] [--official-only] [--max-retries <次数>]"
            exit 0
            ;;
        *)
            echo "未知参数: $1" >&2
            exit 1
            ;;
    esac
done

mkdir -p "$PROJECT_ROOT"
PROJECT_ROOT="$(cd "$PROJECT_ROOT" && pwd)"
cd "$PROJECT_ROOT"

for cmd in curl unzip awk grep sed; do
    if ! command -v "$cmd" >/dev/null 2>&1; then
        echo "[错误] 缺少基础系统命令: $cmd，请先安装后重试。" >&2
        exit 1
    fi
done

# ================= 配置区 =================
ORT_STANDARD_VER="1.20.0"
ORT_ROCM_VER="1.21.0"
ROCM_REL_VER="rocm-rel-6.4"

# 国内 PyPI Simple 镜像列表（按优先级排列）
PYPI_MIRRORS=(
    "https://pypi.tuna.tsinghua.edu.cn/simple"
    "https://mirrors.aliyun.com/pypi/simple"
)

ENV_ROOT="$PROJECT_ROOT/environment"
TARGET_DIRS=(
    "environment/linux-x64-cpu"
    "environment/linux-x64-cuda"
    "environment/linux-x64-rocm"
    "environment/android-aar"
)

CYAN='\033[0;36m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
GRAY='\033[0;90m'
NC='\033[0m'
# ==========================================

echo -e "${CYAN}============================================================${NC}"
echo -e "${CYAN}  ONNX Runtime 跨平台环境并行部署与完整性验证脚本 (Unix)${NC}"
echo -e "${CYAN}  项目根目录: $PROJECT_ROOT${NC}"
echo -e "${CYAN}============================================================${NC}"

get_file_size() {
    local file="$1"
    if [[ ! -f "$file" ]]; then
        echo 0
        return
    fi
    if stat -f%z "$file" >/dev/null 2>&1; then
        stat -f%z "$file"
    else
        stat -c%s "$file"
    fi
}

# 解析相对或绝对 href 为完整 URL
resolve_href() {
    local base_url="$1"
    local href="$2"
    # 去掉 fragment (#sha256=...)
    href="${href%%#*}"
    if [[ "$href" =~ ^https?:// ]]; then
        echo "$href"
    elif [[ "$href" == //* ]]; then
        echo "https:${href}"
    elif [[ "$href" == /* ]]; then
        local origin
        origin=$(printf '\%s' "$base_url" | sed -E 's#^(https?://[^/]+).*#\1#')
        echo "${origin}${href}"
    else
        local dir_url="${base_url%/}/"
        echo "${dir_url}${href}"
    fi
}

# 优先从国内 PyPI 镜像解析 Wheel 直链，失败时自动回退 PyPI 官方 JSON API
get_pypi_wheel_url() {
    local pkg="$1"
    local ver="$2"
    local plat_tag="manylinux_2_28_x86_64"
    local py_tag="cp310"

    if [[ "$USE_OFFICIAL_ONLY" -eq 0 ]]; then
        for mirror in "${PYPI_MIRRORS[@]}"; do
            local simple_url="${mirror\%/}/${pkg}/"
            local html
            if html=$(curl -fsSL --connect-timeout 8 --max-time 15 "$simple_url" 2>/dev/null); then
                local href
                href=$(printf '\%s' "$html" \
                    | grep -oE 'href="[^"]+\.whl[^"]*"' \
                    | sed -E 's/^href="([^"]+)"$/\1/' \
                    | grep -E "${pkg//-/_}-${ver}-" \
                    | grep -E "$plat_tag" \
                    | grep -E "(${py_tag}|py3-none)" \
                    | head -n 1 || true)

                if [[ -n "$href" ]]; then
                    resolve_href "$simple_url" "$href"
                    return 0
                fi
            fi
        done
    fi

    # 回退到 PyPI 官方 JSON API
    local api_url="https://pypi.org/pypi/${pkg}/${ver}/json"
    local json
    json=$(curl -fsSL --connect-timeout 15 --max-time 30 "$api_url")

    local url
    url=$(printf '\%s' "$json" \
        | grep -oE 'https://[^"]+\.whl' \
        | grep -E "$plat_tag" \
        | grep -E "(${py_tag}|py3-none)" \
        | head -n 1 || true)

    if [[ -z "$url" ]]; then
        echo "[错误] 未找到 ${pkg}==${ver} (${plat_tag} /${py_tag}) 的 Wheel 直链。" >&2
        exit 1
    fi
    echo "$url"
}

# 探测 Android AAR 可用直链（优先阿里云 Maven，回退 Maven Central）
get_android_aar_url() {
    local ver="$1"
    local rel_path="com/microsoft/onnxruntime/onnxruntime-android/${ver}/onnxruntime-android-${ver}.aar"
    local aliyun_url="https://maven.aliyun.com/repository/public/${rel_path}"
    local central_url="https://repo1.maven.org/maven2/${rel_path}"

    if [[ "$USE_OFFICIAL_ONLY" -eq 0 ]]; then
        if curl -fsSLI --connect-timeout 8 --max-time 12 "$aliyun_url" >/dev/null 2>&1; then
            echo "$aliyun_url"
            return 0
        fi
    fi
    echo "$central_url"
}

TMP_BASE="${TMPDIR:-/tmp}"
TMP_BASE="${TMP_BASE%/}"
echo -e "\n${GRAY}[清理] 正在清理临时目录中的历史下载缓存...${NC}"
find "$TMP_BASE" -maxdepth 1 -type d -name "ort_env_setup_*" -exec rm -rf {} + 2>/dev/null || true

if [[ "$FORCE_REDOWNLOAD" -eq 1 ]]; then
    echo -e "${YELLOW}[提示] 已启用 --force-redownload，正在清理旧的 environment 目录...${NC}"
    rm -rf "$ENV_ROOT"
fi

for d in "${TARGET_DIRS[@]}"; do
    mkdir -p "$PROJECT_ROOT/$d"
done

WORK_TMP="$(mktemp -d "${TMP_BASE}/ort_env_setup_XXXXXX")"
STATUS_DIR="$WORK_TMP/status"
mkdir -p "$STATUS_DIR"

WORKER_PIDS=()
cleanup() {
    printf "\033[?25h" 2>/dev/null || true
    for pid in "${WORKER_PIDS[@]:-}"; do
        kill "$pid" 2>/dev/null || true
    done
    rm -rf "$WORK_TMP" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT TERM

echo -e "\n${CYAN}[解析] 正在检查本地缓存并解析远端下载地址...${NC}"

TASK_KEYS=()
TASK_NAMES=()
TASK_URLS=()
TASK_ZIPS=()
TASK_MIN_MBS=()
TASK_TARGETS=()
TASK_CHECKS=()
TASK_VERS=()
TASK_IS_AAR=()

add_task() {
    TASK_KEYS+=("$1")
    TASK_NAMES+=("$2")
    TASK_URLS+=("$3")
    TASK_ZIPS+=("$4")
    TASK_MIN_MBS+=("$5")
    TASK_TARGETS+=("$6")
    TASK_CHECKS+=("$7")
    TASK_VERS+=("$8")
    TASK_IS_AAR+=("$9")
}

# 1. Android AAR (阿里云 Maven 优先)
ANDROID_DIR="$ENV_ROOT/android-aar"
ANDROID_CHECK="$ANDROID_DIR/jni/arm64-v8a/libonnxruntime.so"
if [[ ! -f "$ANDROID_CHECK" ]]; then
    echo -e "  ${GRAY}[查询] 正在解析 Android AAR ($ORT_STANDARD_VER) 镜像地址...${NC}"
    ANDROID_URL=$(get_android_aar_url "$ORT_STANDARD_VER")
    add_task "android" \
        "Android AAR ($ORT_STANDARD_VER)" \
        "$ANDROID_URL" \
        "$WORK_TMP/android.zip" \
        "20" \
        "$ANDROID_DIR" \
        "$ANDROID_CHECK" \
        "$ORT_STANDARD_VER" \
        "1"
else
    echo -e "  ${GRAY}[跳过] Android AAR 已存在${NC}"
fi

# 2. Linux x64 CPU (清华/阿里 PyPI 镜像优先)
CPU_DIR="$ENV_ROOT/linux-x64-cpu"
CPU_CHECK="$CPU_DIR/libonnxruntime.so"
if [[ ! -f "$CPU_CHECK" ]]; then
    echo -e "  ${GRAY}[查询] 正在解析 onnxruntime==$ORT_STANDARD_VER 镜像直链...${NC}"
    CPU_URL=$(get_pypi_wheel_url "onnxruntime" "$ORT_STANDARD_VER")
    add_task "cpu" \
        "Linux x64 CPU ($ORT_STANDARD_VER)" \
        "$CPU_URL" \
        "$WORK_TMP/cpu.zip" \
        "8" \
        "$CPU_DIR" \
        "$CPU_CHECK" \
        "$ORT_STANDARD_VER" \
        "0"
else
    echo -e "  ${GRAY}[跳过] Linux x64 CPU 动态库已存在${NC}"
fi

# 3. Linux x64 CUDA (清华/阿里 PyPI 镜像优先)
CUDA_DIR="$ENV_ROOT/linux-x64-cuda"
CUDA_CHECK="$CUDA_DIR/libonnxruntime.so"
if [[ ! -f "$CUDA_CHECK" ]]; then
    echo -e "  ${GRAY}[查询] 正在解析 onnxruntime-gpu==$ORT_STANDARD_VER 镜像直链...${NC}"
    CUDA_URL=$(get_pypi_wheel_url "onnxruntime-gpu" "$ORT_STANDARD_VER")
    add_task "cuda" \
        "Linux x64 CUDA ($ORT_STANDARD_VER)" \
        "$CUDA_URL" \
        "$WORK_TMP/cuda.zip" \
        "150" \
        "$CUDA_DIR" \
        "$CUDA_CHECK" \
        "$ORT_STANDARD_VER" \
        "0"
else
    echo -e "  ${GRAY}[跳过] Linux x64 CUDA 动态库已存在${NC}"
fi

# 4. Linux x64 ROCm (AMD 官方源)
ROCM_DIR="$ENV_ROOT/linux-x64-rocm"
ROCM_CHECK="$ROCM_DIR/libonnxruntime.so"
if [[ ! -f "$ROCM_CHECK" ]]; then
    add_task "rocm" \
        "Linux x64 ROCm ($ORT_ROCM_VER)" \
        "https://repo.radeon.com/rocm/manylinux/${ROCM_REL_VER}/onnxruntime_rocm-${ORT_ROCM_VER}-cp310-cp310-linux_x86_64.whl" \
        "$WORK_TMP/rocm.zip" \
        "150" \
        "$ROCM_DIR" \
        "$ROCM_CHECK" \
        "$ORT_ROCM_VER" \
        "0"
else
    echo -e "  ${GRAY}[跳过] Linux x64 ROCm 动态库已存在${NC}"
fi

write_status() {
    local key="$1" state="$2" pct="$3" msg="$4"
    [[ ! -d "$STATUS_DIR" ]] && return 0
    printf '%s|%s|%s\n' "$state" "$pct" "$msg" > "${STATUS_DIR}/${key}.tmp" 2>/dev/null || return 0
    mv -f "${STATUS_DIR}/${key}.tmp" "${STATUS_DIR}/${key}.status" 2>/dev/null || true
}

render_bar() {
    local pct="$1"
    local width=15
    if [[ "$pct" -lt 0 ]]; then
        printf "[   连接中...   ]   --"
        return
    fi
    [[ "$pct" -gt 100 ]] && pct=100
    local filled=$(( pct * width / 100 ))
    local empty=$(( width - filled ))
    local bar=""
    for ((i=0; i<filled; i++)); do bar+="#"; done
    for ((i=0; i<empty; i++)); do bar+="-"; done
    printf "[%s] %3d%%" "$bar" "$pct"
}

run_pipeline_worker() {
    local key="$1" name="$2" url="$3" dest_zip="$4" min_mb="$5"
    local target_dir="$6" check_file="$7" ver="$8" is_aar="$9"

    local curl_pid=""
    trap '[[ -n "$curl_pid" ]] && kill "$curl_pid" 2>/dev/null || true; exit 0' EXIT INT TERM

    local min_bytes=$(( min_mb * 1048576 ))
    local download_ok=0
    local actual_mb="0.0"

    for ((attempt=1; attempt<=MAX_RETRIES; attempt++)); do
        rm -f "$dest_zip"
        if [[ "$attempt" -gt 1 ]]; then
            write_status "$key" "RUN" "0" "[下载] 重试 ${attempt}/${MAX_RETRIES}..."
        else
            write_status "$key" "RUN" "0" "[下载] 获取大小..."
        fi

        local total_bytes
        total_bytes=$(curl -fsSLI --connect-timeout 15 --max-time 30 "$url" 2>/dev/null \
            | awk 'tolower($1)=="content-length:" {val=$2} END{gsub(/\r/,"",val); print val+0}')
        [[ -z "$total_bytes" ]] && total_bytes=0

        curl -fsSL --connect-timeout 20 --max-time 1200 -o "$dest_zip" "$url" >/dev/null 2>&1 &
        curl_pid=$!

        while kill -0 "$curl_pid" 2>/dev/null; do
            local cur_bytes
            cur_bytes=$(get_file_size "$dest_zip")
            local cur_mb
            cur_mb=$(awk -v b="$cur_bytes" 'BEGIN {printf "%.1f", b/1048576}')

            if [[ "$total_bytes" -gt 0 ]]; then
                local tot_mb
                tot_mb=$(awk -v b="$total_bytes" 'BEGIN {printf "%.1f", b/1048576}')
                local pct=$(( cur_bytes * 100 / total_bytes ))
                [[ "$pct" -gt 99 ]] && pct=99
                write_status "$key" "RUN" "$pct" "[下载] ${cur_mb}/${tot_mb}MB"
            else
                write_status "$key" "RUN" "-1" "[下载] ${cur_mb}MB"
            fi
            sleep 0.15
        done

        if wait "$curl_pid"; then
            curl_pid=""
            local final_bytes
            final_bytes=$(get_file_size "$dest_zip")
            if [[ "$final_bytes" -ge "$min_bytes" ]]; then
                actual_mb=$(awk -v b="$final_bytes" 'BEGIN {printf "%.1f", b/1048576}')
                download_ok=1
                break
            else
                local err_mb
                err_mb=$(awk -v b="$final_bytes" 'BEGIN {printf "%.2f", b/1048576}')
                if [[ "$attempt" -eq "$MAX_RETRIES" ]]; then
                    write_status "$key" "ERR" "0" "失败: 体积异常(${err_mb}MB)"
                    return 1
                fi
                write_status "$key" "RUN" "0" "[下载] 体积异常，3秒后重试..."
                sleep 3
            fi
        else
            curl_pid=""
            if [[ "$attempt" -eq "$MAX_RETRIES" ]]; then
                write_status "$key" "ERR" "0" "失败: 网络中断"
                return 1
            fi
            write_status "$key" "RUN" "0" "[下载] 连接中断，3秒后重试..."
            sleep 3
        fi
    done

    [[ "$download_ok" -eq 0 ]] && return 1

    write_status "$key" "RUN" "0" "[解压] 分析归档..."
    rm -rf "$target_dir"
    mkdir -p "$target_dir"

    if [[ "$is_aar" -eq 1 ]]; then
        local entries=()
        while IFS= read -r line; do
            [[ -n "$line" ]] && entries+=("$line")
        done < <(unzip -Z1 "$dest_zip" 2>/dev/null | grep -v '/$' || true)

        local total_cnt=${#entries[@]}
        if [[ "$total_cnt" -eq 0 ]]; then
            write_status "$key" "ERR" "0" "失败: AAR归档为空"
            return 1
        fi

        local idx=0
        for entry in "${entries[@]}"; do
            idx=$(( idx + 1 ))
            local pct=$(( idx * 100 / total_cnt ))
            [[ "$pct" -gt 99 ]] && pct=99
            local base_name="${entry##*/}"
            write_status "$key" "RUN" "$pct" "[解压] (${idx}/${total_cnt}) ${base_name}"
            unzip -oq "$dest_zip" "$entry" -d "$target_dir" >/dev/null 2>&1
        done
    else
        local entries=()
        while IFS= read -r line; do
            [[ -n "$line" ]] && entries+=("$line")
        done < <(unzip -Z1 "$dest_zip" 2>/dev/null | grep -E '(^|/)onnxruntime/capi/libonnxruntime[^/]*\.so' || true)

        local total_cnt=${#entries[@]}
        if [[ "$total_cnt" -eq 0 ]]; then
            write_status "$key" "ERR" "0" "失败: 未找到动态库"
            return 1
        fi

        local idx=0
        for entry in "${entries[@]}"; do
            idx=$(( idx + 1 ))
            local pct=$(( (idx - 1) * 100 / total_cnt ))
            local base_name="${entry##*/}"
            write_status "$key" "RUN" "$pct" "[解压] (${idx}/${total_cnt})${base_name}"
            unzip -ojq "$dest_zip" "$entry" -d "$target_dir" >/dev/null 2>&1
        done

        local ver_so="$target_dir/libonnxruntime.so.${ver}"
        if [[ -f "$ver_so" ]]; then
            cp -f "$ver_so" "$check_file"
        fi
    fi

    if [[ ! -f "$check_file" ]]; then
        write_status "$key" "ERR" "0" "失败: 缺少主库文件"
        return 1
    fi

    write_status "$key" "OK" "100" "完成 (${actual_mb}MB)"
    return 0
}

NUM_TASKS=${#TASK_KEYS[@]}
if [[ "$NUM_TASKS" -gt 0 ]]; then
    echo -e "\n${GREEN}[执行] 启动 ${NUM_TASKS} 个并行下载与解压流水线...${NC}\n"

    for ((i=0; i<NUM_TASKS; i++)); do
        write_status "${TASK_KEYS[$i]}" "RUN" "0" "等待调度..."
        run_pipeline_worker \
            "${TASK_KEYS[$i]}" "${TASK_NAMES[$i]}" "${TASK_URLS[$i]}" \
            "${TASK_ZIPS[$i]}" "${TASK_MIN_MBS[$i]}" "${TASK_TARGETS[$i]}" \
            "${TASK_CHECKS[$i]}" "${TASK_VERS[$i]}" "${TASK_IS_AAR[$i]}" &
        WORKER_PIDS+=($!)
    done

    printf "\033[?25l"
    for ((i=0; i<NUM_TASKS; i++)); do
        echo ""
    done

    while true; do
        term_cols=$(tput cols 2>/dev/null || echo "${COLUMNS:-80}")
        max_chars=$(( term_cols - 6 ))
        [[ "$max_chars" -lt 45 ]] && max_chars=45

        printf "\033[%dA" "$NUM_TASKS"
        all_done=1

        for ((i=0; i<NUM_TASKS; i++)); do
            key="${TASK_KEYS[$i]}"
            name="${TASK_NAMES[$i]}"
            st_file="${STATUS_DIR}/${key}.status"

            state="RUN"; pct="0"; msg="初始化..."
            if [[ -f "$st_file" ]]; then
                IFS='|' read -r state pct msg < "$st_file" || true
            fi

            if [[ "$state" == "RUN" ]]; then
                all_done=0
            fi

            bar=$(render_bar "$pct")
            raw_line=$(printf " %-22s %s %s" "$name" "$bar" "$msg")
            safe_line="${raw_line:0:$max_chars}"
            printf "\r\033[2K%s\n" "$safe_line"
        done

        [[ "$all_done" -eq 1 ]] && break
        sleep 0.12
    done

    printf "\033[?25h"

    HAS_PIPELINE_ERR=0
    for ((i=0; i<NUM_TASKS; i++)); do
        if ! wait "${WORKER_PIDS[$i]}"; then
            HAS_PIPELINE_ERR=1
        fi
    done

    if [[ "$HAS_PIPELINE_ERR" -ne 0 ]]; then
        echo -e "\n${RED}[错误] 部分并行任务执行失败，请检查上方错误信息或网络代理！${NC}" >&2
        exit 1
    fi
fi

echo -e "\n${CYAN}============================================================${NC}"
echo -e "${CYAN}  正在执行文件完整性与体积阈值校验...${NC}"
echo -e "${CYAN}============================================================${NC}"

EXPECTED_PATHS=(
    "environment/linux-x64-cpu/libonnxruntime.so"
    "environment/linux-x64-cpu/libonnxruntime_providers_shared.so"
    "environment/linux-x64-cuda/libonnxruntime.so"
    "environment/linux-x64-cuda/libonnxruntime_providers_cuda.so"
    "environment/linux-x64-cuda/libonnxruntime_providers_shared.so"
    "environment/linux-x64-rocm/libonnxruntime.so"
    "environment/linux-x64-rocm/libonnxruntime_providers_rocm.so"
    "environment/linux-x64-rocm/libonnxruntime_providers_shared.so"
    "environment/android-aar/jni/arm64-v8a/libonnxruntime.so"
    "environment/android-aar/jni/armeabi-v7a/libonnxruntime.so"
    "environment/android-aar/jni/x86/libonnxruntime.so"
    "environment/android-aar/jni/x86_64/libonnxruntime.so"
)

EXPECTED_MIN_MBS=(
    "10.0" "0.005"
    "10.0" "500.0" "0.005"
    "15.0" "800.0" "0.005"
    "10.0" "8.0" "10.0" "10.0"
)

printf "\n%-26s %10s   %s\n" "Status" "Size(MB)" "RelativePath"
printf "%-26s %10s   %s\n" "------" "--------" "------------"

HAS_ERROR=0
for ((i=0; i<${#EXPECTED_PATHS[@]}; i++)); do
    rel_path="${EXPECTED_PATHS[$i]}"
    min_mb="${EXPECTED_MIN_MBS[$i]}"
    full_path="$PROJECT_ROOT/$rel_path"

    if [[ -f "$full_path" ]]; then
        bytes=$(get_file_size "$full_path")
        size_mb=$(awk -v b="$bytes" 'BEGIN {printf "%.2f", b/1048576}')
        is_ok=$(awk -v s="$size_mb" -v m="$min_mb" 'BEGIN {print (s >= m) ? 1 : 0}')
        if [[ "$is_ok" -eq 1 ]]; then
            status="${GREEN}PASS${NC}"
        else
            status="${RED}SIZE_TOO_SMALL (<${min_mb}MB)${NC}"
            HAS_ERROR=1
        fi
    else
        size_mb="0.00"
        status="${RED}MISSING${NC}"
        HAS_ERROR=1
    fi

    printf "%-35b %10s   %s\n" "$status" "$size_mb" "$rel_path"
done

echo -e "\n${CYAN}>>> 各目录实际归档文件明细：${NC}"
SUMMARY_DIRS=(
    "environment/linux-x64-cpu"
    "environment/linux-x64-cuda"
    "environment/linux-x64-rocm"
    "environment/android-aar/jni"
)

for d in "${SUMMARY_DIRS[@]}"; do
    full_d="$PROJECT_ROOT/$d"
    if [[ -d "$full_d" ]]; then
        count=0
        total_bytes=0
        while IFS= read -r -d '' f; do
            count=$(( count + 1 ))
            b=$(get_file_size "$f")
            total_bytes=$(( total_bytes + b ))
        done < <(find "$full_d" -type f -print0)
        total_mb=$(awk -v b="$total_bytes" 'BEGIN {printf "%.2f", b/1048576}')
        printf "  - %-32s : %2d 个文件, 共 %8s MB\n" "$d" "$count" "$total_mb"
    fi
done

echo -e "\n${CYAN}============================================================${NC}"
if [[ "$HAS_ERROR" -ne 0 ]]; then
    echo -e "${RED}  [校验失败] 存在缺失或体积异常的动态库文件，请检查上方标红项或网络代理！${NC}"
    echo -e "${CYAN}============================================================${NC}"
    exit 1
else
    echo -e "${GREEN}  [校验通过] 所有平台（CPU / CUDA / ROCm / Android）动态库完整无误！${NC}"
    echo -e "${CYAN}============================================================${NC}"
    exit 0
fi
