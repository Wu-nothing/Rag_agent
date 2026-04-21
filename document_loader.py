"""
document_loader.py - 从各种文件格式中提取纯文本（新增 CSV 支持）
"""

import os
from typing import Optional

def extract_text_from_file(file_path: str) -> Optional[str]:
    """
    根据文件扩展名提取纯文本，失败返回 None
    支持：.txt, .md, .pdf, .docx, .xlsx, .pptx, .html, .csv
    """
    ext = os.path.splitext(file_path)[1].lower()
    
    if ext == '.txt':
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()
        except UnicodeDecodeError:
            try:
                with open(file_path, 'r', encoding='gbk') as f:
                    return f.read()
            except:
                return None
    
    elif ext == '.md':
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()
        except:
            return None
    
    elif ext == '.pdf':
        try:
            import pypdf
            reader = pypdf.PdfReader(file_path)
            text = "\n".join([page.extract_text() or "" for page in reader.pages])
            return text if text.strip() else None
        except ImportError:
            print(f"Warning: pypdf not installed, cannot extract {file_path}")
            return None
        except Exception as e:
            print(f"Error extracting PDF {file_path}: {e}")
            return None
    
    elif ext in ['.docx', '.doc']:
        try:
            from docx import Document
            doc = Document(file_path)
            return "\n".join([para.text for para in doc.paragraphs])
        except ImportError:
            print(f"Warning: python-docx not installed, cannot extract {file_path}")
            return None
        except Exception as e:
            print(f"Error extracting Word {file_path}: {e}")
            return None
    
    elif ext in ['.xlsx', '.xls']:
        try:
            import pandas as pd
            excel_file = pd.ExcelFile(file_path)
            text_parts = []
            for sheet_name in excel_file.sheet_names:
                df = pd.read_excel(file_path, sheet_name=sheet_name)
                text_parts.append(f"Sheet: {sheet_name}")
                text_parts.append(df.to_string(index=False))
            return "\n".join(text_parts)
        except ImportError:
            print(f"Warning: pandas not installed, cannot extract {file_path}")
            return None
        except Exception as e:
            print(f"Error extracting Excel {file_path}: {e}")
            return None
    
    elif ext == '.pptx':
        try:
            from pptx import Presentation
            prs = Presentation(file_path)
            text_parts = []
            for slide in prs.slides:
                for shape in slide.shapes:
                    if hasattr(shape, "text"):
                        text_parts.append(shape.text)
            return "\n".join(text_parts)
        except ImportError:
            print(f"Warning: python-pptx not installed, cannot extract {file_path}")
            return None
        except Exception as e:
            print(f"Error extracting PPT {file_path}: {e}")
            return None
    
    elif ext == '.html':
        try:
            from bs4 import BeautifulSoup
            with open(file_path, 'r', encoding='utf-8') as f:
                soup = BeautifulSoup(f.read(), 'html.parser')
                return soup.get_text(separator='\n')
        except ImportError:
            print(f"Warning: beautifulsoup4 not installed, cannot extract {file_path}")
            return None
        except Exception as e:
            print(f"Error extracting HTML {file_path}: {e}")
            return None

    elif ext == '.csv':
        # 新增：支持 CSV 文件，将每行转换为自然语言句子
        try:
            import pandas as pd
            df = pd.read_csv(file_path, encoding='utf-8-sig')
            if df.empty:
                return None
            lines = []
            # 遍历每一行，根据列名生成自然语言描述
            for _, row in df.iterrows():
                parts = []
                # 常见列名映射（可根据实际调整）
                if '品名' in df.columns:
                    parts.append(f"{row.get('品名', '')}")
                if '规格' in df.columns:
                    parts.append(f"{row.get('规格', '')}")
                if '产地' in df.columns:
                    parts.append(f"产自{row.get('产地', '')}")
                if '价格(元/kg)' in df.columns:
                    price = row.get('价格(元/kg)', '')
                    if price:
                        parts.append(f"价格为{price}元每公斤")
                if '走势' in df.columns:
                    parts.append(f"走势{row.get('走势', '')}")
                # 如果有其他字段也可以添加，比如涨跌幅等
                if parts:
                    sentence = "，".join(parts) + "。"
                    lines.append(sentence)
            if lines:
                return "\n".join(lines)
            else:
                # 如果没有识别到预期列名，则直接输出整行文本（CSV 格式）
                return df.to_string(index=False)
        except ImportError:
            print(f"Warning: pandas not installed, cannot extract {file_path}")
            return None
        except Exception as e:
            print(f"Error extracting CSV {file_path}: {e}")
            return None
    
    else:
        print(f"Unsupported file type: {ext} for {file_path}")
        return None


def is_supported_file(filename: str) -> bool:
    """判断文件类型是否支持（已增加 .csv）"""
    ext = os.path.splitext(filename)[1].lower()
    return ext in ['.txt', '.md', '.pdf', '.docx', '.doc', '.xlsx', '.xls', '.pptx', '.html', '.csv']