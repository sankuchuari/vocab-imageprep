set -e

for i in {1..10}; do
    echo "进程内并发测试：第 $i 轮"
    cargo test test_model_cache_concurrent_atomic_write

    echo "跨进程并发测试：第 $i 轮"
    cargo test test_model_cache_cross_process_concurrent_write
done

echo "全部 10 轮测试通过"