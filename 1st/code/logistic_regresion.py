import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

def load_data(file_path, has_header=False, is_binary=True):
    try:
        df = pd.read_csv(file_path, header=0 if has_header else None)
        if df.shape[1] < 2:
            raise ValueError(f"数据至少需要2列（特征+标签），但实际只有{df.shape[1]}列")
        X = df.iloc[:, :-1].values
        label_col = df.iloc[:, -1]
        
        if is_binary:
            # 二分类问题：处理'negative'和'positive'标签
            label_mapping = {'negative': 0, 'positive': 1}
            Y = label_col.map(label_mapping).values
            invalid_mask = pd.isna(Y)
            if invalid_mask.any():
                invalid_values = label_col[invalid_mask].unique()
                raise ValueError(f"标签列包含无效值：{invalid_values}，仅支持 'negative' 或 'positive'")
        else:
            # 多分类问题：将标签转换为整数类型
            try:
                Y = label_col.astype(int).values
            except ValueError:
                # 如果无法直接转换，尝试创建映射
                unique_labels = label_col.unique()
                label_mapping = {label: i for i, label in enumerate(unique_labels)}
                Y = label_col.map(label_mapping).values
        
        return X, Y
    except FileNotFoundError:
        raise FileNotFoundError(f"无法找到文件：{file_path}")

def init_parameters(X):
    n_features = X.shape[1]
    w = np.zeros((n_features, 1))
    b = 0.0
    return w, b

def logis(w, X, b):
    z = np.dot(X, w) + b
    return z

def sigmoid(z):
    y = 1 / (1 + np.exp(-z))
    return y

def select(y, *ms):
    if y.ndim != 2 or y.shape[0] != 1:
        raise ValueError("y必须是行向量（形状为(1, n)）")
    if len(ms) > 0:
        if not np.all(np.diff(ms) > 0):
            raise ValueError("区间分割点ms必须按严格升序排列")
        if ms[-1] >= 1:
            raise ValueError("最后一个分割点必须小于1（因最后一个区间上限为1）")
    num_classes = len(ms)
    mapped_y = np.full_like(y, num_classes, dtype=int)
    prev = 0.0
    for i, m in enumerate(ms):
        mask = (y >= prev) & (y < m)
        mapped_y[mask] = i
        prev = m
    mask_last = (y >= prev) & (y <= 1)
    mapped_y[mask_last] = num_classes
    out_of_range = (y < 0) | (y > 1)
    if np.any(out_of_range):
        raise ValueError("y中包含超出[0,1]范围的值，无法映射")
    return mapped_y

def lose(mappedy, Y):
    if mappedy.ndim != 2 or mappedy.shape[0] != 1:
        raise ValueError("mappedy必须是行向量（形状为(1, n)）")
    if Y.ndim == 1:
        Y = Y.reshape(-1, 1)
    if Y.ndim != 2 or Y.shape[1] != 1:
        raise ValueError("Y必须是列向量（形状为(n, 1)）或一维数组")
    if mappedy.shape[1] != Y.shape[0]:
        raise ValueError(f"样本数量不匹配：mappedy有{mappedy.shape[1]}个样本，Y有{Y.shape[0]}个样本")
    L = mappedy - Y.T
    return L

def update(w, b, learningrate, L, X):
    if L.ndim != 2 or L.shape[0] != 1:
        raise ValueError("L必须是行向量（形状为(1, 样本数)）")
    n_samples = L.shape[1]
    if X.ndim != 2 or X.shape[0] != n_samples:
        raise ValueError(f"X的样本数需与L匹配（X有{X.shape[0]}个样本，L有{n_samples}个样本）")
    n_features = X.shape[1]
    if w.shape != (n_features, 1):
        raise ValueError(f"w的形状应为(特征数, 1)，实际为{w.shape}")
    dw = learningrate * (L @ X).T
    db = learningrate * np.mean(L)
    w -= dw
    b -= db
    return w, b

def compute_metrics(y_true, y_pred, is_binary=True):
    """
    计算评估指标：准确率、查准率、查全率、F1分数，支持详细报告
    """
    # 确保形状正确
    if y_true.ndim == 2 and y_true.shape[1] == 1:
        y_true = y_true.flatten()
    if y_pred.ndim == 2:
        y_pred = y_pred.flatten()
    
    # 准确率
    accuracy = np.mean(y_true == y_pred)
    
    if is_binary:
        # 二分类的详细指标计算
        # 获取所有类别（0和1）
        classes = [0, 1]
        class_metrics = []
        total_support = len(y_true)
        
        for cls in classes:
            # 计算每个类别的指标
            tp = np.sum((y_true == cls) & (y_pred == cls))
            fp = np.sum((y_true != cls) & (y_pred == cls))
            fn = np.sum((y_true == cls) & (y_pred != cls))
            support = np.sum(y_true == cls)
            
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
            
            class_metrics.append({
                'class': cls,
                'precision': precision,
                'recall': recall,
                'f1-score': f1,
                'support': support
            })
        
        # 计算宏平均和加权平均
        macro_precision = np.mean([m['precision'] for m in class_metrics])
        macro_recall = np.mean([m['recall'] for m in class_metrics])
        macro_f1 = np.mean([m['f1-score'] for m in class_metrics])
        
        weighted_precision = np.sum([m['precision'] * m['support'] for m in class_metrics]) / total_support
        weighted_recall = np.sum([m['recall'] * m['support'] for m in class_metrics]) / total_support
        weighted_f1 = np.sum([m['f1-score'] * m['support'] for m in class_metrics]) / total_support
        
        metrics = {
            'accuracy': accuracy,
            'class_metrics': class_metrics,
            'macro_avg': {
                'precision': macro_precision,
                'recall': macro_recall,
                'f1-score': macro_f1,
                'support': total_support
            },
            'weighted_avg': {
                'precision': weighted_precision,
                'recall': weighted_recall,
                'f1-score': weighted_f1,
                'support': total_support
            }
        }
        
        return metrics
    else:
        # 多分类问题：计算每个类别的详细指标
        unique_classes = np.unique(np.concatenate([y_true, y_pred]))
        class_metrics = []
        total_support = len(y_true)
        
        for cls in unique_classes:
            tp = np.sum((y_true == cls) & (y_pred == cls))
            fp = np.sum((y_true != cls) & (y_pred == cls))
            fn = np.sum((y_true == cls) & (y_pred != cls))
            support = np.sum(y_true == cls)
            
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
            
            class_metrics.append({
                'class': cls,
                'precision': precision,
                'recall': recall,
                'f1-score': f1,
                'support': support
            })
        
        # 计算宏平均和加权平均
        macro_precision = np.mean([m['precision'] for m in class_metrics])
        macro_recall = np.mean([m['recall'] for m in class_metrics])
        macro_f1 = np.mean([m['f1-score'] for m in class_metrics])
        
        weighted_precision = np.sum([m['precision'] * m['support'] for m in class_metrics]) / total_support
        weighted_recall = np.sum([m['recall'] * m['support'] for m in class_metrics]) / total_support
        weighted_f1 = np.sum([m['f1-score'] * m['support'] for m in class_metrics]) / total_support
        
        metrics = {
            'accuracy': accuracy,
            'class_metrics': class_metrics,
            'macro_avg': {
                'precision': macro_precision,
                'recall': macro_recall,
                'f1-score': macro_f1,
                'support': total_support
            },
            'weighted_avg': {
                'precision': weighted_precision,
                'recall': weighted_recall,
                'f1-score': weighted_f1,
                'support': total_support
            }
        }
        
        return metrics

def print_classification_report(metrics):
    """
    打印详细的分类评估报告，格式类似sklearn的classification_report
    """
    # 确保所有值都是数值类型
    def ensure_numeric(value):
        if isinstance(value, str):
            return 0.0
        return float(value)
    
    # 按照图片格式打印表头
    print("          precision    recall  f1-score   support")
    print("--------------------------------------------------")
    
    # 打印每个类别的指标，按类别排序
    for cm in sorted(metrics['class_metrics'], key=lambda x: x['class']):
        precision = ensure_numeric(cm['precision'])
        recall = ensure_numeric(cm['recall'])
        f1 = ensure_numeric(cm['f1-score'])
        support = int(cm['support'])
        class_num = int(cm['class'])
        # 格式完全匹配图片
        print(f"         {class_num}  {precision:0.2f}      {recall:0.2f}      {f1:0.2f}      {support:d}")
    
    print("--------------------------------------------------")
    
    # 打印准确率
    accuracy = ensure_numeric(metrics['accuracy'])
    total_support = int(metrics['macro_avg']['support'])
    print(f"accuracy                                    {accuracy:0.2f}      {total_support:d}")
    
    # 打印宏平均
    macro = metrics['macro_avg']
    macro_precision = ensure_numeric(macro['precision'])
    macro_recall = ensure_numeric(macro['recall'])
    macro_f1 = ensure_numeric(macro['f1-score'])
    print(f"macro avg   {macro_precision:0.2f}      {macro_recall:0.2f}      {macro_f1:0.2f}      {total_support:d}")
    
    # 打印加权平均
    weighted = metrics['weighted_avg']
    weighted_precision = ensure_numeric(weighted['precision'])
    weighted_recall = ensure_numeric(weighted['recall'])
    weighted_f1 = ensure_numeric(weighted['f1-score'])
    print(f"weighted avg  {weighted_precision:0.2f}      {weighted_recall:0.2f}      {weighted_f1:0.2f}      {total_support:d}")

def predict(w, b, X, is_binary=True, *ms):
    """
    使用训练好的模型进行预测
    """
    z = logis(w, X, b)
    y_pred_prob = sigmoid(z)  # 形状(n, 1)
    
    if is_binary:
        # 二分类：根据分割点进行预测
        y_pred_prob_row = y_pred_prob.T  # 形状(1, n)
        y_pred = select(y_pred_prob_row, *ms)
        return y_pred.T  # 返回列向量
    else:
        # 多分类问题暂时使用简单阈值（实际应该用softmax和多类别逻辑回归）
        # 这里仅作为示例，实际多分类问题需要更复杂的实现
        # 将概率转换为类别
        if len(ms) > 0:
            y_pred_prob_row = y_pred_prob.T
            y_pred = select(y_pred_prob_row, *ms)
            return y_pred.T
        else:
            # 默认使用0.5作为阈值
            return (y_pred_prob >= 0.5).astype(int)

def circuit(file_path, learning_rate=0.01, epochs=1000, has_header=False, train_test_split_ratio=0.7, is_binary=True, *ms):
    """
    逻辑回归完整训练流程，支持训练集测试集分割和评估
    参数:
        file_path (str): 数据文件路径
        learning_rate (float): 学习率，默认0.01
        epochs (int): 迭代次数，默认1000
        has_header (bool): 是否有表头，默认False
        train_test_split_ratio (float): 训练集比例，默认0.7
        is_binary (bool): 是否为二分类问题，默认True
        *ms: 分割点参数，传递给select函数
    返回:
        w (np.ndarray): 训练后的权重
        b (float): 训练后的偏置
        losses (list): 每轮损失值列表
        metrics (dict): 测试集上的评估指标
    """
    # 加载数据
    X, Y = load_data(file_path, has_header, is_binary)
    
    # 分割训练集和测试集
    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, train_size=train_test_split_ratio, random_state=42, stratify=Y if is_binary else None
    )
    
    print(f"数据加载完成：总样本数{X.shape[0]}，训练集{X_train.shape[0]}，测试集{X_test.shape[0]}")
    
    # 初始化参数
    w, b = init_parameters(X_train)
    losses = []
    
    # 训练过程
    for epoch in range(epochs):
        # 计算线性输出和sigmoid
        z = logis(w, X_train, b)
        y_pred = sigmoid(z)  # 形状(n, 1)
        # 转置为行向量传入select
        y_pred_row = y_pred.T  # 形状(1, n)
        # 映射分类
        mapped_y = select(y_pred_row, *ms)
        # 计算损失
        L = lose(mapped_y, Y_train)
        # 记录平均损失
        avg_loss = np.mean(np.abs(L))
        losses.append(avg_loss)
        # 更新参数
        w, b = update(w, b, learning_rate, L, X_train)
        
        # 每100轮打印一次损失
        if epoch % 100 == 0:
            print(f"Epoch {epoch}, Training Loss: {avg_loss:.4f}")
    
    # 在测试集上进行预测
    Y_test_pred = predict(w, b, X_test, is_binary, *ms)
    
    # 计算评估指标
    metrics = compute_metrics(Y_test, Y_test_pred, is_binary)
    
    # 打印详细的分类报告
    print_classification_report(metrics)
    
    # 保存训练结果
    result = {
        'weights': w,
        'bias': b,
        'losses': losses,
        'metrics': metrics,
        'is_binary': is_binary
    }
    
    # 为不同数据集保存不同的结果文件
    dataset_name = file_path.split('/')[-1].split('\\')[-1].split('.')[0]
    np.save(f'训练结果_{dataset_name}.npy', result)
    print(f"训练完成，结果已保存至'训练结果_{dataset_name}.npy'")
    
    return w, b, losses, metrics

# 使用说明和示例调用
if __name__ == "__main__":
    """
    使用说明：
    1. 本脚本实现了完整的逻辑回归算法，支持二分类和多分类问题
    2. 主要通过circuit函数进行训练，该函数会：
       - 从CSV文件加载数据
       - 按7:3比例分割训练集和测试集
       - 初始化模型参数
       - 执行指定轮次的训练
       - 每100轮打印一次损失值
       - 在测试集上计算准确率、查准率和查全率
       - 保存训练结果到对应的数据文件结果中
    """
    
    # 训练第一个数据集：Medicaldataset.csv（二分类问题）
    print("\n========== 训练第一个数据集：Medicaldataset.csv（二分类） ==========")
    try:
        print("开始训练二分类逻辑回归模型...")
        # 训练模型，默认使用7:3的训练集测试集分割
        w1, b1, losses1, metrics1 = circuit(
            "Medicaldataset.csv",  # 数据文件路径
            0.01,                   # 学习率
            1000,                   # 训练轮次
            True,                   # 数据文件有表头
            0.7,                    # 训练集比例
            True,                   # 二分类问题
            0.5                     # 分割点，用于将概率分为0和1
        )
        
        print(f"\n二分类模型训练完成！")
        print(f"最终训练损失值: {losses1[-1]:.6f}")
        print(f"训练后的权重形状: {w1.shape}")
        print(f"训练后的偏置: {b1:.6f}")
        
    except Exception as e:
        print(f"二分类模型训练过程中发生错误: {str(e)}")
    
    # 训练第二个数据集：wine_data.csv（多分类问题）
    print("\n========== 训练第二个数据集：wine_data.csv（多分类） ==========")
    try:
        print("开始训练多分类逻辑回归模型...")
        # 对于多分类问题，我们需要设置合适的分割点
        # Wine数据集有3个类别，我们可以使用两个分割点
        w2, b2, losses2, metrics2 = circuit(
            "wine_data.csv",        # 数据文件路径
            0.01,                   # 学习率
            1000,                   # 训练轮次
            True,                   # 数据文件有表头
            0.7,                    # 训练集比例
            False,                  # 多分类问题
            1/3, 2/3                # 两个分割点，将概率分为3个区间
        )
        
        print(f"\n多分类模型训练完成！")
        print(f"最终训练损失值: {losses2[-1]:.6f}")
        print(f"训练后的权重形状: {w2.shape}")
        print(f"训练后的偏置: {b2:.6f}")
        
    except Exception as e:
        print(f"多分类模型训练过程中发生错误: {str(e)}")
    
    print("\n========== 训练总结 ==========")
    print("1. 已完成两个数据集的训练和评估")
    print("2. 训练集和测试集按7:3比例分割")
    print("3. 评估指标包括准确率、查准率和查全率")
    print("4. 结果已保存到对应的训练结果文件中")
    print("5. 二分类问题使用0.5作为概率分割点")
    print("6. 多分类问题使用1/3和2/3作为概率分割点")
    print("\n您可以通过修改参数来调整训练效果，如学习率、训练轮次等。")


