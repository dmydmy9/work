# 智训引擎市赛 ABC 提交镜像

本版本沿用上一份反馈版的轴承末端续训。训练集包含失效末端、验证轴承可确认且规划选择覆盖校正时，一次续训对比完整和四分之一强度，并按逐轴承、寿命段和宿主 RMSE 筛选。B 检查点采用无损 NPZ 压缩。C 在数据充足的工况使用 384 维随机特征拟合残差，较小工况使用 96 维。检查点保存确定性随机基的生成参数及拟合系数。预测入口兼容旧版显式矩阵检查点。

从当前目录构建并导出 Linux/amd64 镜像。

```shell
docker build --platform linux/amd64 --provenance=false -f Dockerfile.city --build-context contest_sdk=sdk --build-context baselines=baselines --build-context frozen_a=frozen-a -t zhixun-harness:abc-bearing-paired-final .
docker save -o harness-city-abc-bearing-final.tar zhixun-harness:abc-bearing-paired-final
```
