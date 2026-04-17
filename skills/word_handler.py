"""
Word 处理技能
提取文本、更新文档、处理毕业论文
"""

from typing import List, Dict, Any, Optional
from pathlib import Path

from docx import Document
from docx.document import Document as DocumentType
from docx.oxml.ns import qn
from docx.shared import Pt


class WordHandler:
    """Word 文档处理处理器"""

    def __init__(self):
        pass

    def open_document(self, file_path: str) -> DocumentType:
        """打开 Word 文档"""
        return Document(file_path)

    def extract_text(self, file_path: str) -> str:
        """提取所有段落文本"""
        doc = self.open_document(file_path)
        return "\n".join([paragraph.text for paragraph in doc.paragraphs])

    def extract_tables(self, file_path: str) -> List[List[List[str]]]:
        """提取所有表格内容"""
        doc = self.open_document(file_path)
        tables_data = []
        for table in doc.tables:
            table_data = []
            for row in table.rows:
                row_data = []
                for cell in row.cells:
                    row_data.append(cell.text)
                table_data.append(row_data)
            tables_data.append(table_data)
        return tables_data

    def search_text(self, file_path: str, keyword: str) -> List[int]:
        """搜索关键词返回段落索引"""
        doc = self.open_document(file_path)
        matching_paragraphs = []
        for i, paragraph in enumerate(doc.paragraphs):
            if keyword.lower() in paragraph.text.lower():
                matching_paragraphs.append(i)
        return matching_paragraphs

    def replace_text(self, file_path: str, old_text: str, new_text: str) -> None:
        """替换文档中的文本"""
        doc = self.open_document(file_path)
        for paragraph in doc.paragraphs:
            if old_text in paragraph.text:
                for run in paragraph.runs:
                    run.text = run.text.replace(old_text, new_text)
        doc.save(file_path)

    def add_paragraph(self, file_path: str, text: str,
                      bold: bool = False, font_size: Optional[int] = None) -> None:
        """添加新段落到文档末尾"""
        doc = self.open_document(file_path)
        p = doc.add_paragraph()
        run = p.add_run(text)
        if bold:
            run.bold = True
        if font_size:
            run.font.size = Pt(font_size)
        doc.save(file_path)

    def add_table(self, file_path: str, data: List[List[Any]]) -> None:
        """添加表格到文档"""
        doc = self.open_document(file_path)
        table = doc.add_table(rows=len(data), cols=len(data[0]) if data else 0)
        for i, row_data in enumerate(data):
            for j, cell_data in enumerate(row_data):
                table.cell(i, j).text = str(cell_data)
        doc.save(file_path)

    def update_results_table(self, file_path: str, row_index: int,
                              column_index: int, new_value: str) -> None:
        """更新表格中特定单元格的值"""
        doc = self.open_document(file_path)
        if doc.tables and len(doc.tables) > 0:
            table = doc.tables[0]
            if row_index < len(table.rows) and column_index < len(table.rows[row_index].cells):
                cell = table.rows[row_index].cells[column_index]
                cell.text = new_value
                doc.save(file_path)

    def save_extracted_text(self, file_path: str, output_path: str) -> None:
        """保存提取的文本到文件"""
        text = self.extract_text(file_path)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"Extracted text saved to {output_path}")

    def get_metadata(self, file_path: str) -> Dict[str, Any]:
        """获取文档核心信息"""
        doc = self.open_document(file_path)
        core_props = doc.core_properties
        return {
            "title": core_props.title,
            "subject": core_props.subject,
            "author": core_props.author,
            "created": core_props.created,
            "last_modified_by": core_props.last_modified_by,
            "modified": core_props.modified,
            "num_paragraphs": len(doc.paragraphs),
            "num_tables": len(doc.tables),
        }
