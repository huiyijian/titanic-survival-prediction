import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder, StandardScaler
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

def enhanced_feature_engineering(all_data):
    """增强特征工程"""
    print("进行增强特征工程...")
    
    # 1. 从Name中提取称谓
    all_data['Title'] = all_data['Name'].str.extract(' ([A-Za-z]+)\.', expand=False)
    
    # 更细致的称谓分类
    title_mapping = {
        'Mr': 'Mr', 'Miss': 'Miss', 'Mrs': 'Mrs', 'Master': 'Master',
        'Dr': 'Officer', 'Rev': 'Officer', 'Col': 'Officer', 'Major': 'Officer',
        'Mlle': 'Miss', 'Countess': 'Royalty', 'Ms': 'Miss', 'Lady': 'Royalty',
        'Jonkheer': 'Royalty', 'Don': 'Royalty', 'Dona': 'Royalty', 'Mme': 'Mrs',
        'Capt': 'Officer', 'Sir': 'Royalty'
    }
    all_data['Title'] = all_data['Title'].map(title_mapping)
    all_data['Title'].fillna('Other', inplace=True)
    
    # 2. 家庭相关特征
    all_data['FamilySize'] = all_data['SibSp'] + all_data['Parch'] + 1
    all_data['IsAlone'] = (all_data['FamilySize'] == 1).astype(int)
    
    # 家庭大小分类
    all_data['FamilySizeGroup'] = 'Medium'
    all_data.loc[all_data['FamilySize'] == 1, 'FamilySizeGroup'] = 'Alone'
    all_data.loc[all_data['FamilySize'] <= 4, 'FamilySizeGroup'] = 'Small'
    all_data.loc[all_data['FamilySize'] >= 5, 'FamilySizeGroup'] = 'Large'
    
    # 3. 票价相关特征
    all_data['Fare'].fillna(all_data['Fare'].median(), inplace=True)
    all_data['FarePerPerson'] = all_data['Fare'] / all_data['FamilySize']
    
    # 票价分组（更细致）
    all_data['FareBin'] = pd.qcut(all_data['Fare'], q=5, labels=['Very_Low', 'Low', 'Medium', 'High', 'Very_High'])
    
    # 4. 年龄相关特征
    # 更智能的年龄填充：根据称谓和舱位等级
    age_by_title_class = all_data.groupby(['Title', 'Pclass'])['Age'].median()
    
    for index, row in all_data.iterrows():
        if pd.isna(row['Age']):
            title = row['Title']
            pclass = row['Pclass']
            if (title, pclass) in age_by_title_class:
                all_data.loc[index, 'Age'] = age_by_title_class[title, pclass]
            else:
                all_data.loc[index, 'Age'] = all_data['Age'].median()
    
    # 年龄分组
    all_data['AgeGroup'] = 'Adult'
    all_data.loc[all_data['Age'] <= 16, 'AgeGroup'] = 'Child'
    all_data.loc[(all_data['Age'] > 16) & (all_data['Age'] <= 32), 'AgeGroup'] = 'Young_Adult'
    all_data.loc[(all_data['Age'] > 32) & (all_data['Age'] <= 48), 'AgeGroup'] = 'Adult'
    all_data.loc[(all_data['Age'] > 48) & (all_data['Age'] <= 64), 'AgeGroup'] = 'Middle_Age'
    all_data.loc[all_data['Age'] > 64, 'AgeGroup'] = 'Senior'
    
    # 5. 舱位相关特征
    all_data['Has_Cabin'] = all_data['Cabin'].notna().astype(int)
    
    # 从舱位号提取甲板信息
    all_data['Deck'] = all_data['Cabin'].str[0]
    all_data['Deck'].fillna('Unknown', inplace=True)
    
    # 6. 登船港口
    all_data['Embarked'].fillna(all_data['Embarked'].mode()[0], inplace=True)
    
    # 7. 票号相关特征
    all_data['TicketPrefix'] = all_data['Ticket'].str.extract('([A-Za-z]+)', expand=False)
    all_data['TicketPrefix'].fillna('None', inplace=True)
    
    # 是否有票号前缀
    all_data['HasTicketPrefix'] = (all_data['TicketPrefix'] != 'None').astype(int)
    
    # 8. 交互特征
    all_data['Age_Class'] = all_data['Age'] * all_data['Pclass']
    all_data['Fare_Per_Age'] = all_data['Fare'] / (all_data['Age'] + 1)
    
    return all_data

def preprocess_data_enhanced(train_df, test_df):
    """增强数据预处理"""
    print("\n=== 增强数据预处理 ===")
    
    # 合并数据集进行统一处理
    all_data = pd.concat([train_df.drop('Survived', axis=1), test_df], ignore_index=True)
    
    # 增强特征工程
    all_data = enhanced_feature_engineering(all_data)
    
    # 编码分类变量
    print("编码分类变量...")
    categorical_features = ['Sex', 'Embarked', 'Title', 'AgeGroup', 'FareBin', 
                           'FamilySizeGroup', 'Deck', 'TicketPrefix']
    
    label_encoders = {}
    for feature in categorical_features:
        le = LabelEncoder()
        all_data[feature] = le.fit_transform(all_data[feature])
        label_encoders[feature] = le
    
    # 删除不需要的特征
    features_to_drop = ['Name', 'Ticket', 'Cabin', 'PassengerId']
    all_data.drop(features_to_drop, axis=1, inplace=True)
    
    # 分离训练集和测试集
    train_processed = all_data[:len(train_df)].copy()
    test_processed = all_data[len(train_df):].copy()
    
    # 添加目标变量
    train_processed['Survived'] = train_df['Survived']
    
    print("增强数据预处理完成!")
    print(f"处理后的特征: {list(train_processed.columns)}")
    
    return train_processed, test_processed

def train_enhanced_models(train_df):
    """训练增强模型"""
    print("\n=== 增强模型训练 ===")
    
    # 准备特征和目标变量
    X = train_df.drop('Survived', axis=1)
    y = train_df['Survived']
    
    # 特征标准化（对SVM很重要）
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled = pd.DataFrame(X_scaled, columns=X.columns)
    
    # 分割训练集和验证集
    X_train, X_val, y_train, y_val = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)
    
    # 定义模型和参数网格
    models = {
        'RandomForest': {
            'model': RandomForestClassifier(random_state=42),
            'params': {
                'n_estimators': [100, 200],
                'max_depth': [5, 10, None],
                'min_samples_split': [2, 5],
                'min_samples_leaf': [1, 2]
            }
        },
        'GradientBoosting': {
            'model': GradientBoostingClassifier(random_state=42),
            'params': {
                'n_estimators': [100, 200],
                'learning_rate': [0.05, 0.1, 0.15],
                'max_depth': [3, 5, 7]
            }
        },
        'SVM': {
            'model': SVC(random_state=42, probability=True),
            'params': {
                'C': [0.1, 1, 10],
                'gamma': ['scale', 'auto'],
                'kernel': ['rbf', 'linear']
            }
        },
        'LogisticRegression': {
            'model': LogisticRegression(random_state=42, max_iter=1000),
            'params': {
                'C': [0.1, 1, 10],
                'penalty': ['l1', 'l2'],
                'solver': ['liblinear']
            }
        }
    }
    
    best_models = {}
    best_scores = {}
    
    for name, model_info in models.items():
        print(f"\n优化 {name}...")
        
        # 网格搜索
        grid_search = GridSearchCV(
            model_info['model'], 
            model_info['params'], 
            cv=5, 
            scoring='accuracy',
            n_jobs=-1
        )
        
        grid_search.fit(X_train, y_train)
        
        # 最佳模型
        best_model = grid_search.best_estimator_
        best_models[name] = best_model
        
        # 交叉验证得分
        cv_scores = cross_val_score(best_model, X_scaled, y, cv=5, scoring='accuracy')
        cv_mean = cv_scores.mean()
        best_scores[name] = cv_mean
        
        print(f"最佳参数: {grid_search.best_params_}")
        print(f"交叉验证准确率: {cv_mean:.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    # 选择最佳单个模型
    best_single_model_name = max(best_scores, key=best_scores.get)
    best_single_model = best_models[best_single_model_name]
    
    print(f"\n最佳单个模型: {best_single_model_name}")
    print(f"最佳交叉验证得分: {best_scores[best_single_model_name]:.4f}")
    
    # 创建集成模型
    print("\n创建集成模型...")
    voting_clf = VotingClassifier(
        estimators=[
            ('rf', best_models['RandomForest']),
            ('gb', best_models['GradientBoosting']),
            ('svm', best_models['SVM']),
            ('lr', best_models['LogisticRegression'])
        ],
        voting='soft'
    )
    
    # 评估集成模型
    voting_scores = cross_val_score(voting_clf, X_scaled, y, cv=5, scoring='accuracy')
    voting_mean = voting_scores.mean()
    
    print(f"集成模型交叉验证准确率: {voting_mean:.4f} (+/- {voting_scores.std() * 2:.4f})")
    
    # 选择最终模型
    if voting_mean > best_scores[best_single_model_name]:
        print("选择集成模型作为最终模型")
        final_model = voting_clf
        final_score = voting_mean
    else:
        print(f"选择 {best_single_model_name} 作为最终模型")
        final_model = best_single_model
        final_score = best_scores[best_single_model_name]
    
    # 训练最终模型
    final_model.fit(X_scaled, y)
    
    return final_model, scaler, X.columns, final_score

def make_enhanced_predictions(model, scaler, test_df, feature_columns):
    """进行增强预测"""
    print("\n=== 生成增强预测 ===")
    
    # 确保测试集有相同的特征列
    X_test = test_df[feature_columns]
    
    # 标准化
    X_test_scaled = scaler.transform(X_test)
    
    # 预测
    predictions = model.predict(X_test_scaled)
    
    print(f"预测完成! 预测的生存人数: {sum(predictions)}/{len(predictions)}")
    
    return predictions

def create_enhanced_submission(test_ids, predictions):
    """创建增强提交文件"""
    print("\n=== 创建增强提交文件 ===")
    
    submission = pd.DataFrame({
        'PassengerId': test_ids,
        'Survived': predictions
    })
    
    submission.to_csv('submission_enhanced.csv', index=False)
    print("增强提交文件已保存为 submission_enhanced.csv")
    
    # 显示提交文件的前几行
    print("\n提交文件预览:")
    print(submission.head(10))
    
    return submission

def main():
    """主函数"""
    print("=== 泰坦尼克号生存预测项目 - 增强版 ===")
    
    # 1. 加载数据
    train_df, test_df = load_data()
    
    # 保存测试集的PassengerId
    test_ids = test_df['PassengerId'].copy()
    
    # 2. 增强数据预处理
    train_processed, test_processed = preprocess_data_enhanced(train_df, test_df)
    
    # 3. 训练增强模型
    best_model, scaler, feature_columns, final_score = train_enhanced_models(train_processed)
    
    # 4. 进行增强预测
    predictions = make_enhanced_predictions(best_model, scaler, test_processed, feature_columns)
    
    # 5. 创建增强提交文件
    submission = create_enhanced_submission(test_ids, predictions)
    
    print(f"\n项目完成! 最终模型交叉验证得分: {final_score:.4f}")
    return submission

if __name__ == "__main__":
    main()