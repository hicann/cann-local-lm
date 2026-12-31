# infiniLLM推理器开发指南

本指南适用于 `examples/app/modelstack/` 及其子目录。

infiniLLM推理器的图像前处理和后处理统一使用 OpenCV。新增或修改图像处理代码时，先阅读[图像处理规范](docs/image-processing.md)，按其中的分层约定实现，并完成相关回归测试。
