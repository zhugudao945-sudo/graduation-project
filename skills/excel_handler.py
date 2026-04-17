"""
Excel 处理技能
读取数据、导出结果、分析表格
"""

from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path

import pandas as pd
import openpyxl


class ExcelHandler:
    """Excel 文件处理处理器"""

    def __init__(self):
        pass

    def read_sheet(self, file_path: str, sheet_name: Optional[str] = None) -> pd.DataFrame:
        """读取 Excel 工作表到 DataFrame"""
        return pd.read_excel(file_path, sheet_name=sheet_name)

    def read_all_sheets(self, file_path: str) -> Dict[str, pd.DataFrame]:
        """读取所有工作表"""
        xl = pd.ExcelFile(file_path)
        sheets = {}
        for sheet_name in xl.sheet_names:
            sheets[sheet_name] = pd.read_excel(xl, sheet_name)
        return sheets

    def write_to_sheet(self, df: pd.DataFrame, output_path: str,
                       sheet_name: str = "Sheet1", index: bool = False) -> None:
        """写入 DataFrame 到 Excel"""
        with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
            df.to_excel(writer, sheet_name=sheet_name, index=index)
        print(f"DataFrame written to {output_path}")

    def append_to_sheet(self, df: pd.DataFrame, output_path: str,
                        sheet_name: str = "Sheet1") -> None:
        """追加数据到已有 Excel 工作表"""
        from openpyxl import load_workbook

        book = load_workbook(output_path)
        if sheet_name in book.sheetnames:
            startrow = book[sheet_name].max_row
            with pd.ExcelWriter(output_path, engine='openpyxl', mode='a', if_sheet_exists='overlay') as writer:
                df.to_excel(writer, sheet_name=sheet_name, startrow=startrow, index=False)
        else:
            with pd.ExcelWriter(output_path, engine='openpyxl', mode='a') as writer:
                df.to_excel(writer, sheet_name=sheet_name, index=False)

    def get_summary_stats(self, file_path: str, sheet_name: Optional[str] = None) -> Dict[str, Any]:
        """获取数据统计摘要"""
        df = self.read_sheet(file_path, sheet_name)
        summary = {
            "shape": df.shape,
            "columns": list(df.columns),
            "missing_values": df.isnull().sum().to_dict(),
            "numeric_stats": df.describe().to_dict(),
        }
        return summary

    def extract_data_by_column(self, file_path: str, column_name: str,
                               sheet_name: Optional[str] = None) -> List[Any]:
        """提取指定列的数据"""
        df = self.read_sheet(file_path, sheet_name)
        if column_name not in df.columns:
            raise ValueError(f"Column {column_name} not found")
        return df[column_name].tolist()

    def export_results(self, results: Dict[str, Any], output_path: str) -> None:
        """导出实验结果到 Excel"""
        if "metrics" in results:
            # 结果表格
            metrics_df = pd.DataFrame.from_dict(results["metrics"], orient="index", columns=["value"])
            self.write_to_sheet(metrics_df, output_path, "metrics")

        if "predictions" in results and "actual" in results:
            pred_df = pd.DataFrame({
                "actual": results["actual"],
                "predicted": results["predictions"],
            })
            self.write_to_sheet(pred_df, output_path, "predictions")

    def compare_results(self, results_dict: Dict[str, Dict[str, float]],
                         output_path: str) -> None:
        """比较多个模型结果导出到 Excel"""
        df = pd.DataFrame.from_dict(results_dict, orient="index")
        self.write_to_sheet(df, output_path, "model_comparison")
