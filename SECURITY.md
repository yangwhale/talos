# 数据与安全

## 报告安全问题

请不要在公开 issue 里贴细节。用 GitHub 的私密漏洞报告（本仓库 Security 页的「Report a vulnerability」）告诉维护者。

## 不能进仓库的东西

| 不能放 | 改成怎么写 | 谁来拦 |
|---|---|---|
| 密钥、令牌、服务账号文件 | 运行时从环境变量或 Secret 挂载读取 | 评审 |
| 集群名、kube context、kubeconfig 路径、项目、服务账号、队列与优先级标签、归属注解 | 只写在仓库外自己的配置里 | `tests/docs/test_repo_hygiene.py` |
| 真实的存储桶名 | 文档里写 `gs://<桶>/…` 占位 | `tests/docs/test_repo_hygiene.py` |
| 任何公司的内部链接、内部短链、主机名 | 删掉，或写成公开可查的出处 | `tests/docs/test_repo_hygiene.py` |
| 模型权重、训练数据、日志原文、profile 原件 | 占位路径 + sha256；结论与数字抄进文档 | 评审 |
