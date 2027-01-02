# R102 · 测试前程序与参数锁

**PARTIAL / BLOCKED**。开发仅用校际图分开的拟合与校准部分。R102 [设计登记](https://github.com/zjj2043124381-ai/Dynamic-Memory-Personality-Model/commit/f83f8c60e2634799c06898ba365df50cf3a24bfe)。以下摘要遵循 dmpm.activation_cost.encode，LF 仅按标明的位置添加。

|对象|冻结值|
|---|---|
|拟合 / 校准人数|724 / 339|
|固定目标|attain 严格大于 5.7430939226519335|
|开发包 SHA256|ad4f46df30083ceb696b10929e563299f92a7c750a0209696ad96eeb020ea13d|
|13 份模型合并对象，无换行|ecd164e23f44c78f44728ad6c2bc79984854629f64578122826cd3fcc476bb6a|
|含登记、开发摘要和参数的锁，结尾带 LF|f5fbabe47138bbdec720e69248cb70e486dc560b0fa47d938ce6d1bcde72ab30|

留出只在本锁推送后生成。每个参照独立重训结果与合并训练中相应的参数逐字节一致。双读取验证成绩表，直接枚举其他同学的旧分数并用两种标签损失核验预测与名额。第二实现共享训练参数，不声称双重训练算法独立。程序中人名册摘要仅解平手，未用于预测概率。浮点方向和差值以 1e-14 判平，超限误差 1e-12，逐项独立预测误差上限 1e-11。计费与原始误差分开判定。

独立的复现实验须自行取得原包，单线程 BLAS，Python 3.12.15、NumPy 2.5.4、psutil 7.2.2、rdata 1.1.0，pandas 3.1.1。两个输出目录使用新位置，不能覆盖原有计时。另见 [R83 数据说明](../round83/DATA.md)。

```sh
python -B -m research.round102.run INPUT_FOLDER EMPTY_PRIVATE_WORK EMPTY_REPORT_FOLDER
```
