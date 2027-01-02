# R73 · 撤回生效后，硬盘上的旧内容和旧决定还在吗？

**PARTIAL / BLOCKED** · [预登记与程序](https://github.com/zjj2043124381-ai/Dynamic-Memory-Personality-Model/commit/60dff4a99227d5f8bedbbb39e7bc02f8c6df0b7f) · [事务实现](store.py) · [计量](meter.py) · [结果](results.json) · [回执](budget.json) · [复算](verify.py)

**简体中文**　提交后新查询已看不到撤回来源，但十个主数据库文件当时仍能检出合成标记。重开后主库未检出，旧备份全部保留。

**繁體中文**　新查詢已拒絕撤回來源，舊備份仍保留合成標記。重試未重複扣款。

**English**　New queries respected withdrawal. The old snapshots retained the canary even after the reopened live database no longer showed it. Retries did not double-charge.

**日本語**　撤回を新しい照会に反映しても、以前のバックアップに目印が残った。再試行による二重課金はなかった。

**Español**　La revocación afectó a las nuevas consultas. Las instantáneas antiguas conservaron el marcador y los reintentos no cobraron dos veces.

## 真实数据库，合成内容

每个种子创建独立临时目录，SQLite 3.54.1，WAL 模式，synchronous FULL。版本下界、个人参考、缓存代次、余额和重试回执在同一个事务提交。十个新种子共提交 280 条指令、90 次查询。每次提交后与独立内存重放对照。另有提交前退出 10 次，提交后退出 10 次，重试 20 次，拒绝 30 次不符合序号或内容的请求。40 条过时修订未被采纳。个人最坏累计支出最高 .008，未重复扣费。预测 Brier .303093 只用于复核两条路径是否一致。

| 合成标记可检出的文件数 | 主库 | WAL | SHM | 保留的旧快照 |
|---|---:|---:|---:|---:|
| 撤回前 | 10 | 0 | 0 | 10 |
| 刚提交撤回 | 10 | 0 | 0 | 10 |
| 关库重开 | 0 | 0 | 0 | 10 |
| 检查点后 | 0 | 0 | 0 | 10 |

找不到这一段字节不能证明物理擦除。旧备份只允许按当前版本下界提交记录，不能覆盖整个现行库。SQLite 允许既有读事务保持旧视图，见[隔离说明](https://sqlite.org/isolation.html)和[写前日志](https://sqlite.org/wal.html)。正式试验只核验序列化命令、进程退出与重启。未模拟断电、整盘回滚、设备清除或模型权重遗忘。

## 计费边界

工作进程总耗时含启动和故障后代为 6.734 秒，十个工作进程自身 CPU 合计 2.641 秒，最高工作集 29,900,800 字节。四类文件同一采样点最大合计 325,296 字节。逻辑长度不会等于设备写入量。CPU 读数的观察公约数为 15.625 毫秒。启动器和两个故障后代的 CPU、工作集与读写量未合并，严格全进程成本仍 **BLOCKED**。十个临时目录均已清理。

即使撤回记录不再参与新查询，它过去引起的付费仍会改变后续余额。[R76](../round76/PROTOCOL.md)用缺席、旧值零、旧值一三个分支检查这条间接路径。

## 复算

```sh
python -B -m unittest discover -s tests -p "test_r73*.py" -q
python -B -m research.round73.verify
```

只需已登记的运行时和仓库文件。核验按已存计量回执重算，未把另一次计量替换为原始时钟。
