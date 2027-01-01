# R31 审查 3/5：双实现账本、持久化与崩溃恢复

- 轮次：R31
- 状态：PARTIAL
- 发布门：BLOCKED
- 审查范围：experiments/exp01、exp03、exp04

## 现状核查

1. Python 3.14.9 可运行。rustc 与 cargo 均未找到，R31 没有 .rs、Cargo.toml 或 Rust 工程。Rust 编译和运行必须保持 BLOCKED。
2. ledger_python.py:22-31 按 person_id、source_id、version、event_id 排序，规范化 parent_ids，生成 canonical JSON 的 SHA-256。:33-37 的 withdraw/visible 只是 Python 标记操作。没有父 hash 链、状态转移 replay、独立 replay runner 或 Rust 对同一外部账本的重放。
3. exp03_persistence_r31.py:3-7 只建临时 SQLite 表，写入 canonical payload、commit、查询可见行。没有 WAL、fsync、缓存、快照、崩溃注入或重启 replay。exp03 3/3 通过只证明这个合成 roundtrip。
4. exp04 公共夹具:8-25,30-43 使用合成 SQLite。R31 启动 8 个写入进程并检查行数及 root 范围。结果 all_checks=true 仍同时写明 rust_parity=false、physical_erasure=false，未验证 WAL replay、缓存/快照清理或 durable recovery。
5. exp01 Ledger 的 persistent_write_bytes、fsync_calls、recovery_steps 等是模型计数。硬件、墙钟和持久化没有实测。future_hashes 是合成 future 摘要，不是双实现 replay hash。
6. exp01、exp03、exp04 逐目录测试分别 4、3、5 项，共 12 项通过。通过范围是 Python 和合成夹具，不能升级发布门。

## 结论

Rust/Python 双实现、独立 replay hash、Rust 编译运行、WAL、缓存、快照、物理擦除、断电和重启恢复均为 BLOCKED。PARTIAL/BLOCKED 必须保留。最小补件是可编译 Rust crate，两端从同一外部事件文件独立 replay 并输出链式状态 hash，另加多阶段强制退出和原始/派生/缓存/快照残留扫描。


