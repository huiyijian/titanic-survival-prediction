import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def load_data():
    """加载数据"""
    print("正在加载数据...")
    train_df = pd.read_csv('train.csv')
    test_df = pd.read_csv('test.csv')
    
    print(f"训练集形状: {train_df.shape}")
    print(f"测试集形状: {test_df.shape}")
    
    return train_df, test_df

def analyze_data(train_df, test_df):
    """数据分析"""
    print("\n=== 数据结构分析 ===")
    print("\n训练集信息:")
    print(train_df.info())
    
    print("\n训练集前5行:")
    print(train_df.head())
    
    print("\n训练集统计信息:")
    print(train_df.describe())
    
    print("\n缺失值统计:")
    print("训练集缺失值:")
    print(train_df.isnull().sum())
    print("\n测试集缺失值:")
    print(test_df.isnull().sum())
    
    print("\n生存率统计:")
    print(train_df['Survived'].value_counts())
    print(f"生存率: {train_df['Survived'].mean():.3f}")
    
    return True

def preprocess_data(train_df, test_df):
    """数据预处理"""
    print("\n=== 数据预处理 ===")
    
    # 合并数据集进行统一处理
    all_data = pd.concat([train_df.drop('Survived', axis=1), test_df], ignore_index=True)
    
    # 处理缺失值
    print("处理缺失值...")
    
    # Age: 用中位数填充
    all_data['Age'].fillna(all_data['Age'].median(), inplace=True)
    
    # Embarked: 用众数填充
    all_data['Embarked'].fillna(all_data['Embarked'].mode()[0], inplace=True)
    
    # Fare: 用中位数填充
    all_data['Fare'].fillna(all_data['Fare'].median(), inplace=True)
    
    # Cabin: 创建是否有Cabin信息的特征
    all_data['Has_Cabin'] = all_data['Cabin'].notna().astype(int)
    all_data.drop('Cabin', axis=1, inplace=True)
    
    # 特征工程
    print("进行特征工程...")
    
    # 从Name中提取称谓
    all_data['Title'] = all_data['Name'].str.extract(' ([A-Za-z]+)\.', expand=False)
    
    # 简化称谓
    title_mapping = {
        'Mr': 'Mr', 'Miss': 'Miss', 'Mrs': 'Mrs', 'Master': 'Master',
        'Dr': 'Rare', 'Rev': 'Rare', 'Col': 'Rare', 'Major': 'Rare',
        'Mlle': 'Miss', 'Countess': 'Rare', 'Ms': 'Miss', 'Lady': 'Rare',
        'Jonkheer': 'Rare', 'Don': 'Rare', 'Dona': 'Rare', 'Mme': 'Mrs',
        'Capt': 'Rare', 'Sir': 'Rare'
    }
    all_data['Title'] = all_data['Title'].map(title_mapping)
    all_data['Title'].fillna('Rare', inplace=True)
    
    # 创建家庭大小特征
    all_data['FamilySize'] = all_data['SibSp'] + all_data['Parch'] + 1
    
    # 创建是否独自一人的特征
    all_data['IsAlone'] = (all_data['FamilySize'] == 1).astype(int)
    
    # 年龄分组
    all_data['AgeGroup'] = pd.cut(all_data['Age'], bins=[0, 12, 18, 35, 60, 100], 
                                  labels=['Child', 'Teen', 'Adult', 'Middle', 'Senior'])
    
    # 票价分组
    all_data['FareGroup'] = pd.qcut(all_data['Fare'], q=4, labels=['Low', 'Medium', 'High', 'VeryHigh'])
    
    # 编码分类变量
    print("编码分类变量...")
    
    # 对分类变量进行标签编码
    categorical_features = ['Sex', 'Embarked', 'Title', 'AgeGroup', 'FareGroup']
    label_encoders = {}
    
    for feature in categorical_features:
        le = LabelEncoder()
        all_data[feature] = le.fit_transform(all_data[feature])
        label_encoders[feature] = le
    
    # 删除不需要的特征
    features_to_drop = ['Name', 'Ticket', 'PassengerId']
    all_data.drop(features_to_drop, axis=1, inplace=True)
    
    # 分离训练集和测试集
    train_processed = all_data[:len(train_df)].copy()
    test_processed = all_data[len(train_df):].copy()
    
    # 添加目标变量
    train_processed['Survived'] = train_df['Survived']
    
    print("数据预处理完成!")
    print(f"处理后的特征: {list(train_processed.columns)}")
    
    return train_processed, test_processed

def train_models(train_df):
    """训练模型"""
    print("\n=== 模型训练 ===")
    
    # 准备特征和目标变量
    X = train_df.drop('Survived', axis=1)
    y = train_df['Survived']
    
    # 分割训练集和验证集
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # 模型列表
    models = {
        'RandomForest': RandomForestClassifier(n_estimators=100, random_state=42),
        'LogisticRegression': LogisticRegression(random_state=42, max_iter=1000)
    }
    
    best_model = None
    best_score = 0
    model_scores = {}
    
    for name, model in models.items():
        print(f"\n训练 {name}...")
        
        # 训练模型
        model.fit(X_train, y_train)
        
        # 验证集预测
        val_pred = model.predict(X_val)
        val_accuracy = accuracy_score(y_val, val_pred)
        
        # 交叉验证
        cv_scores = cross_val_score(model, X, y, cv=5, scoring='accuracy')
        cv_mean = cv_scores.mean()
        
        print(f"验证集准确率: {val_accuracy:.4f}")
        print(f"交叉验证准确率: {cv_mean:.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        model_scores[name] = cv_mean
        
        if cv_mean > best_score:
            best_score = cv_mean
            best_model = model
    
    print(f"\n最佳模型: {max(model_scores, key=model_scores.get)}")
    print(f"最佳交叉验证得分: {best_score:.4f}")
    
    return best_model, X.columns

def make_predictions(model, test_df, feature_columns):
    """进行预测"""
    print("\n=== 生成预测 ===")
    
    # 确保测试集有相同的特征列
    X_test = test_df[feature_columns]
    
    # 预测
    predictions = model.predict(X_test)
    
    print(f"预测完成! 预测的生存人数: {sum(predictions)}/{len(predictions)}")
    
    return predictions

def create_submission(test_ids, predictions):
    """创建提交文件"""
    print("\n=== 创建提交文件 ===")
    
    submission = pd.DataFrame({
        'PassengerId': test_ids,
        'Survived': predictions
    })
    
    submission.to_csv('submission.csv', index=False)
    print("提交文件已保存为 submission.csv")
    
    # 显示提交文件的前几行
    print("\n提交文件预览:")
    print(submission.head(10))
    
    return submission

def main():
    """主函数"""
    print("=== 泰坦尼克号生存预测项目 ===")
    
    # 1. 加载数据
    train_df, test_df = load_data()
    
    # 保存测试集的PassengerId
    test_ids = test_df['PassengerId'].copy()
    
    # 2. 数据分析
    analyze_data(train_df, test_df)
    
    # 3. 数据预处理
    train_processed, test_processed = preprocess_data(train_df, test_df)
    
    # 4. 训练模型
    best_model, feature_columns = train_models(train_processed)
    
    # 5. 进行预测
    predictions = make_predictions(best_model, test_processed, feature_columns)
    
    # 6. 创建提交文件
    submission = create_submission(test_ids, predictions)
    
    print("\n项目完成!")
    return submission

if __name__ == "__main__":
    main()