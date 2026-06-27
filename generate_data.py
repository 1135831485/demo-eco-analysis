"""
生成示例电商销售数据
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random


def generate_sample_data(filepath, n_records=5000):
    """生成模拟电商销售数据"""
    np.random.seed(42)
    random.seed(42)
    
    categories = ['电子产品', '服装', '食品', '家居', '美妆', '运动', '图书', '母婴']
    category_weights = [0.20, 0.18, 0.15, 0.13, 0.12, 0.10, 0.07, 0.05]
    
    # 价格区间映射
    price_ranges = {
        '电子产品': (200, 3000),
        '服装': (50, 800),
        '食品': (10, 200),
        '家居': (30, 1500),
        '美妆': (30, 600),
        '运动': (50, 1200),
        '图书': (20, 100),
        '母婴': (30, 800)
    }
    
    records = []
    start_date = datetime(2024, 1, 1)
    
    for i in range(n_records):
        # 随机日期（2024年全年）
        days_offset = random.randint(0, 365)
        date = start_date + timedelta(days=days_offset)
        
        # 随机品类
        category = random.choices(categories, weights=category_weights, k=1)[0]
        price_low, price_high = price_ranges[category]
        price = round(random.uniform(price_low, price_high), 2)
        
        # 数量（与品类相关）
        if category in ['食品', '美妆']:
            quantity = random.randint(1, 8)
        else:
            quantity = random.randint(1, 3)
        
        # 折扣（30%概率有折扣）
        discount = 0
        if random.random() < 0.3:
            discount = round(random.uniform(0.05, 0.30), 2)
        
        # 计算营收
        revenue = round(price * quantity * (1 - discount), 2)
        
        # 评分（1-5分，大部分在3-5之间）
        rating = round(np.clip(np.random.normal(4.0, 0.7), 1.0, 5.0), 1)
        
        records.append({
            'order_id': f'ORD{i+1:06d}',
            'date': date.strftime('%Y-%m-%d'),
            'category': category,
            'product_name': f'{category}_{random.randint(1, 100)}',
            'price': price,
            'quantity': quantity,
            'discount': discount,
            'revenue': revenue,
            'rating': rating
        })
    
    df = pd.DataFrame(records)
    
    # 故意制造一些脏数据（用于展示清洗能力）
    # 添加一些缺失值
    missing_indices = random.sample(range(n_records), int(n_records * 0.03))
    for idx in missing_indices[:15]:
        df.loc[idx, 'rating'] = np.nan
    for idx in missing_indices[15:25]:
        df.loc[idx, 'discount'] = np.nan
    for idx in missing_indices[25:30]:
        df.loc[idx, 'revenue'] = np.nan
    
    # 添加几个异常值
    outlier_indices = random.sample(range(n_records), 5)
    for idx in outlier_indices:
        df.loc[idx, 'revenue'] = random.choice([50000, -100, 99999])
    
    df.to_csv(filepath, index=False, encoding='utf-8')
    print(f"✅ 已生成 {n_records} 条示例数据 → {filepath}")
    print(f"   含脏数据（缺失值+异常值）用于演示清洗")
    
    return df


if __name__ == '__main__':
    generate_sample_data('data/sales_data.csv')
