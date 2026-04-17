"""
数据处理工具
处理 PDF/Excel/Word 文档，提取数据，预处理特征
"""

import os
import json
from typing import Dict, List, Tuple, Optional, Any
from pathlib import Path

import pandas as pd
import numpy as np

from docx import Document
from PyPDF2 import PdfReader
import openpyxl


class DataProcessor:
    """数据处理工具 - 处理各种文档格式和特征工程"""

    def __init__(self, data_dir: Optional[str] = None):
        self.data_dir = Path(data_dir) if data_dir else Path.cwd()

    def read_word_doc(self, file_path: str) -> str:
        """读取 Word 文档提取文本"""
        doc = Document(file_path)
        return "\n".join([paragraph.text for paragraph in doc.paragraphs])

    def read_pdf(self, file_path: str) -> str:
        """读取 PDF 文档提取文本"""
        text = ""
        with open(file_path, "rb") as f:
            reader = PdfReader(f)
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        return text

    def read_excel(self, file_path: str, sheet_name: Optional[str] = None) -> pd.DataFrame:
        """读取 Excel 文件到 DataFrame"""
        return pd.read_excel(file_path, sheet_name=sheet_name)

    def read_csv_data(self, file_path: str = "数据.csv") -> pd.DataFrame:
        """读取主数据 CSV 文件"""
        full_path = self.data_dir / file_path
        df = pd.read_csv(full_path)
        print(f"Loaded data: {df.shape[0]} rows, {df.shape[1]} columns")
        print(f"Columns: {list(df.columns)}")
        return df

    def extract_summary_stats(self, df: pd.DataFrame) -> Dict[str, Any]:
        """提取数据统计摘要"""
        summary = {
            "shape": df.shape,
            "columns": list(df.columns),
            "missing_values": df.isnull().sum().to_dict(),
            "missing_percent": (df.isnull().sum() / len(df) * 100).to_dict(),
            "numeric_stats": df.describe().to_dict(),
        }
        return summary

    def detect_outliers(self, df: pd.DataFrame, column: str,
                           method: str = "iqr") -> Tuple[np.ndarray, np.ndarray]:
        """检测异常值"""
        data = df[column].dropna()
        if method == "iqr":
            q1 = data.quantile(0.25)
            q3 = data.quantile(0.75)
            iqr = q3 - q1
            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr
            outliers = data[(data < lower_bound) | (data > upper_bound)]
            return outliers.index, outliers.values
        elif method == "zscore":
            z_scores = np.abs((data - data.mean()) / data.std())
            outliers = data[z_scores > 3]
            return outliers.index, outliers.values
        else:
            raise ValueError(f"Unknown method: {method}")

    def scale_features(self, df: pd.DataFrame, method: str = "standard",
                       exclude: Optional[List[str]] = None) -> Tuple[pd.DataFrame, Any]:
        """特征缩放"""
        from sklearn.preprocessing import StandardScaler, RobustScaler, PowerTransformer

        exclude = exclude or []
        numeric_cols = df.select_dtypes(include=[np.number]).columns.difference(exclude)

        if method == "standard":
            scaler = StandardScaler()
        elif method == "robust":
            scaler = RobustScaler()
        elif method == "power":
            scaler = PowerTransformer(method="yeo-johnson")
        else:
            raise ValueError(f"Unknown method: {method}")

        df_scaled = df.copy()
        df_scaled[numeric_cols] = scaler.fit_transform(df_scaled[numeric_cols])
        return df_scaled, scaler

    def select_features(self, X: pd.DataFrame, y: pd.Series,
                       method: str = "random_forest",
                       threshold: float = 0.01) -> List[str]:
        """特征选择基于重要性阈值"""
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.feature_selection import mutual_info_regression

        if method == "random_forest":
            rf = RandomForestRegressor(n_estimators=100, random_state=42)
            rf.fit(X, y)
            importances = rf.feature_importances_
        elif method == "mutual_info":
            importances = mutual_info_regression(X, y, random_state=42)
        else:
            raise ValueError(f"Unknown method: {method}")

        feature_importance = dict(zip(X.columns, importances))
        selected_features = [col for col, imp in feature_importance.items()
                            if imp >= threshold]

        print(f"Selected {len(selected_features)} out of {X.shape[1]} features")
        for col, imp in sorted(feature_importance.items(), key=lambda x: x[1], reverse=True):
            print(f"  {col}: {imp:.4f}")

        return selected_features

    def save_processed_data(self, df: pd.DataFrame, output_path: str) -> None:
        """保存处理后的数据"""
        df.to_csv(output_path, index=False, encoding="utf-8")
        print(f"Saved processed data to {output_path}")

    def extract_experiment_results(self, text: str) -> Dict[str, Any]:
        """从论文/文档提取实验结果"""
        import re

        results = {}

        # 查找 RMSE 值
        rmse_matches = re.findall(r"RMSE\s*[:=]\s*([\d.]+)", text, re.IGNORECASE)
        if rmse_matches:
            results["rmse"] = [float(x) for x in rmse_matches]

        # 查找 R² 值
        r2_matches = re.findall(r"R\s*[^a-zA-Z0-9]*\s*2\s*[:=]\s*([\d.]+)", text, re.IGNORECASE)
        if r2_matches:
            results["r2"] = [float(x) for x in r2_matches]

        # 查找 MAE 值
        mae_matches = re.findall(r"MAE\s*[:=]\s*([\d.]+)", text, re.IGNORECASE)
        if mae_matches:
            results["mae"] = [float(x) for x in mae_matches]

        return results
