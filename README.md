# 🚢 Titanic Survival Prediction

[![Kaggle](https://img.shields.io/badge/Kaggle-Competition-blue)](https://www.kaggle.com/c/titanic)
[![Python](https://img.shields.io/badge/Python-3.7+-green)](https://www.python.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Latest-orange)](https://scikit-learn.org/)

> **Kaggle排名**: 3,580 / 14,679 (前24.4%) | **准确率**: 0.77990

一个基于机器学习的泰坦尼克号乘客生存预测项目，通过深度特征工程和模型集成技术实现了较高的预测准确率。

## 📊 项目成果

- **最终得分**: 0.77990 (Kaggle Public Leaderboard)
- **排名**: 3,580 / 14,679 参赛者 (前24.4%)
- **模型性能**: 交叉验证准确率 ~78%
- **技术栈**: Python, Scikit-learn, Pandas, NumPy

## 🎯 项目概述

本项目旨在预测泰坦尼克号乘客的生存情况，这是一个经典的二分类机器学习问题。通过分析乘客的年龄、性别、舱位等级、票价等特征，构建模型来预测乘客是否能够在灾难中幸存。

## 📁 项目结构

```
titanic/
├── train.csv                    # 训练数据集
├── test.csv                     # 测试数据集
├── gender_submission.csv        # 示例提交文件
├── titanic_prediction.py        # 基础版预测脚本
├── titanic_improved.py          # 增强版预测脚本 ⭐
├── submission.csv               # 基础版提交结果
├── submission_enhanced.csv      # 增强版提交结果 ⭐
└── README.md                    # 项目说明文档
```

## 🚀 快速开始

### 环境要求

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

### 运行项目

```bash
# 基础版本
python titanic_prediction.py

# 增强版本 (推荐)
python titanic_improved.py
```

## 🔧 技术特色

### 1. 深度特征工程

#### 智能缺失值处理
- **年龄填充**: 根据称谓(Title)和舱位等级(Pclass)进行分组填充
- **登船港口**: 使用众数填充
- **票价**: 使用中位数填充

#### 新特征创建
- **称谓提取**: 从姓名中提取Mr、Mrs、Miss、Master等称谓
- **家庭大小**: SibSp + Parch + 1
- **甲板信息**: 从舱位号提取甲板字母(A-G)
- **人均票价**: Fare / FamilySize
- **交互特征**: Age × Pclass, Fare / Age等

#### 特征分组
- **年龄分组**: Child, Teen, Young_Adult, Adult, Middle_Age, Senior
- **家庭大小分组**: Alone, Small, Medium, Large
- **票价分组**: 五分位数分组

### 2. 多模型集成

#### 模型选择
- **Random Forest**: 处理非线性关系，特征重要性分析
- **Gradient Boosting**: 梯度提升，逐步优化预测
- **Support Vector Machine**: 高维数据分类，核技巧
- **Logistic Regression**: 线性基准模型

#### 超参数优化
- 使用`GridSearchCV`进行网格搜索
- 5折交叉验证确保模型稳定性
- 自动选择最佳参数组合

#### 集成策略
- **Voting Classifier**: 软投票集成多个最优模型
- **模型选择**: 自动比较单模型vs集成模型性能

### 3. 数据预处理

- **标准化**: 对SVM等模型进行特征标准化
- **标签编码**: 分类变量数值化处理
- **特征选择**: 移除冗余和无关特征

## 📈 模型性能

### 版本对比

| 版本 | 模型 | 特征数 | CV准确率 | Kaggle得分 | 提升 |
|------|------|--------|----------|------------|------|
| 基础版 | RF + LR | 12 | ~80.7% | 0.75119 | - |
| 增强版 | 4模型集成 | 18+ | ~78.0% | 0.77990 | +2.87% |

### 特征重要性 (Top 5)

1. **Sex** - 性别 (最重要的生存因素)
2. **Fare** - 票价 (经济状况指标)
3. **Age** - 年龄 (年龄相关的生存优先级)
4. **Pclass** - 舱位等级 (社会地位)
5. **Title** - 称谓 (社会身份标识)

## 🎨 数据洞察

### 生存率分析
- **总体生存率**: 38.4%
- **女性生存率**: 74.2%
- **男性生存率**: 18.9%
- **儿童生存率**: 59.4%

### 舱位等级影响
- **一等舱**: 62.9%
- **二等舱**: 47.3%
- **三等舱**: 24.2%

## 🔍 改进历程

### 从0.75119到0.77990的关键改进

1. **特征工程升级**
   - 智能年龄填充
   - 细化称谓分类
   - 新增交互特征

2. **模型算法扩展**
   - 添加GradientBoosting和SVM
   - 模型多样性提升

3. **超参数优化** 
   - 网格搜索最佳参数
   - 交叉验证防过拟合

4. **集成学习** 
   - 多模型投票决策
   - 减少单模型偏差

## 🛠️ 使用说明

### 自定义运行

```python
from titanic_improved import main

# 运行完整流程
submission = main()

# 查看预测结果
print(submission.head())
```

### 模型调优

可以在`titanic_improved.py`中修改以下参数：

```python
# 调整模型参数网格
'RandomForest': {
    'n_estimators': [100, 200, 300],  # 增加树的数量
    'max_depth': [5, 10, 15, None],   # 调整树的深度
}

# 修改交叉验证折数
cv=10  # 从5折改为10折
```

## 📚 学习资源

- [Kaggle Titanic Competition](https://www.kaggle.com/c/titanic)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
- [Feature Engineering Guide](https://www.kaggle.com/learn/feature-engineering)
- [Ensemble Methods](https://www.kaggle.com/learn/machine-learning-explainability)

## 🤝 贡献

欢迎提交Issue和Pull Request来改进这个项目！

可能的改进方向：
- [ ] 添加XGBoost/LightGBM模型
- [ ] 实现Stacking集成方法
- [ ] 添加数据可视化分析
- [ ] 尝试深度学习方法
- [ ] 实现自动化特征选择

## 📄 许可证

MIT License - 详见 [LICENSE](LICENSE) 文件

## 👨‍💻 作者

- **GitHub**: []
- **Kaggle**: [Your Kaggle Profile]
- **Email**: [Your Email]

---

⭐ 如果这个项目对你有帮助，请给个Star支持一下！

*最后更新: 2024年*