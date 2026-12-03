# 低空飞行智能数据分析系统

基于 Streamlit 的交互式分析应用，整合四个机器学习实验模块：通航油耗预测、飞行风险分级、轨迹分群、设备故障诊断。

## 页面

| 页面 | 内容 | 核心算法 |
| --- | --- | --- |
| 总览 | 数据规模、系统能力、指标口径 | — |
| 油耗预测 | 回归建模、残差分布、学习曲线、在线预测 | 线性回归、Ridge、随机森林 |
| 风险分级 | 分类建模、PR 曲线、阈值策略、在线评估 | 逻辑回归、LightGBM、随机森林 |
| 轨迹分群 | K=2~6 试算、簇命名、PCA 投影、异常检测 | K-Means、PCA、IsolationForest、DBSCAN |
| 故障诊断 | 多模型对比、逐类召回、在线诊断 | 逻辑回归、随机森林、SVM、朴素贝叶斯 |

## 本地运行

```bash
pip install -r requirements.txt
streamlit run app.py
```

默认打开 http://localhost:8501。

## 部署到 Streamlit Community Cloud

1. 在 GitHub 新建公开仓库（例如 `lowalt-ml-system`），不要勾选初始化 README。
2. 把本目录全部内容上传到仓库根目录，注意保留 `data/` 与 `.streamlit/` 的层级：

   ```
   app.py
   requirements.txt
   .gitignore
   .streamlit/config.toml
   data/01_fuel.csv
   data/02_risk.csv
   data/03_track.csv
   data/04_fault.csv
   ```

   命令行方式：

   ```bash
   git init
   git add .
   git commit -m "init: 低空飞行智能数据分析系统"
   git branch -M main
   git remote add origin https://github.com/<你的用户名>/lowalt-ml-system.git
   git push -u origin main
   ```

3. 打开 https://share.streamlit.io ，用 GitHub 账号授权登录。
4. 点 **Create app**，填写：
   - Repository：`<你的用户名>/lowalt-ml-system`
   - Branch：`main`
   - Main file path：`app.py`
   - App URL：自定义子域，例如 `lowalt-demo`
5. 展开 **Advanced settings**，把 Python version 选为 **3.11**。
6. 点 **Deploy**，等待 1~3 分钟构建完成，得到 `https://lowalt-demo.streamlit.app`。

## 常见问题

- **构建卡在 pyarrow**：把 `requirements.txt` 里的 `pyarrow>=14.0.2,<16` 改为 `pyarrow==15.0.2`，在控制台 Reboot。
- **构建卡在 lightgbm**：确认 Python 版本是 3.11；版本错误时轮子不匹配会源码编译失败。
- **首次访问慢**：免费实例闲置会休眠，唤醒需要几秒到十几秒，属正常现象。
- **内存不足**：免费实例约 1 GB，本系统数据量小，正常使用不会触顶；避免在页面里加载超大文件。
- **访问范围**：默认链接公开可见。需要限制时在 App 的 Settings → Sharing 里改为指定邮箱可见。

## 目录

```
.
├── app.py               五页应用主程序
├── requirements.txt     云端依赖
├── .streamlit/config.toml  主题配置
├── .gitignore
└── data/                四份清洗后的数据集
```
