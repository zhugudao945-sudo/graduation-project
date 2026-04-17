"""
PDF 处理技能
提取文本、分析内容
"""

from typing import List, Dict, Any, Optional
from pathlib import Path

from PyPDF2 import PdfReader
from PyPDF2.errors import PdfReadError


class PDFHandler:
    """PDF 文档处理处理器"""

    def __init__(self):
        pass

    def extract_text(self, file_path: str) -> str:
        """提取 PDF 所有文本"""
        try:
            with open(file_path, "rb") as f:
                reader = PdfReader(f)
                text = ""
                for i, page in enumerate(reader.pages):
                    page_text = page.extract_text()
                    if page_text:
                        text += f"\n\n--- Page {i+1} ---\n{page_text}"
                return text
        except PdfReadError as e:
            raise ValueError(f"Failed to read PDF: {e}")
        except FileNotFoundError:
            raise ValueError(f"File not found: {file_path}")

    def get_metadata(self, file_path: str) -> Dict[str, Any]:
        """获取 PDF 元数据"""
        with open(file_path, "rb") as f:
            reader = PdfReader(f)
            info = reader.metadata
            metadata = {}
            if info:
                for key, value in info.items():
                if key and value:
                try:
                    metadata[key] = str(value)
                except:
                    pass
            metadata["num_pages"] = len(reader.pages)
            return metadata

    def extract_pages(self, file_path: str, start_page: int, end_page: int) -> str:
        """提取指定页码范围的文本"""
        with open(file_path, "rb") as f:
            reader = PdfReader(f)
            text = ""
            total_pages = len(reader.pages)
            start_page = max(0, start_page)
            end_page = min(total_pages, end_page)
            for i in range(start_page, end_page):
                page = reader.pages[i]
                page_text = page.extract_text()
                if page_text:
                    text += f"\n\n--- Page {i+1} ---\n{page_text}"
            return text

    def search_text(self, file_path: str, keyword: str) -> List[int]:
        """搜索关键词返回页码"""
        with open(file_path, "rb") as f:
            reader = PdfReader(f)
            matching_pages = []
            for i, page in enumerate(reader.pages):
                text = page.extract_text()
                if text and keyword.lower() in text.lower():
                    matching_pages.append(i + 1)
            return matching_pages

    def save_extracted_text(self, text: str, output_path: str) -> None:
        """保存提取的文本到文件"""
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"Extracted text saved to {output_path})
