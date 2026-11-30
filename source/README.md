# RC19 C 组续训
以 RC16 为起点，镜像内 A、B 代码与 RC16 逐字节一致。C 在有足够的发动机队列和寿命段覆盖时验证候选，削弱高寿命段的正向和负向修正。
在本目录构建 Linux/amd64 镜像：
`docker build --platform linux/amd64 --provenance=false -f Dockerfile.city --build-context contest_sdk=sdk --build-context baselines=baselines --build-context frozen_a=frozen-a -t zhixun-harness:city-rc19 .`
