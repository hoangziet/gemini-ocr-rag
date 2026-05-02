import os 
import fitz

import logging
logger = logging.getLogger(__name__)

from google.cloud import vision
client = vision.ImageAnnotatorClient()


def load_pdf_hybrid(pdf_path):
    doc = fitz.open(pdf_path)
    text = ""
    
    for page_num, page in enumerate(doc):
        page_text = page.get_text().strip()
        
        # If the pages has too little text, it's likely a scanned page or just a signature
        # We should use OCR to extract the text
        if len(page_text) < 300:
            logger.info(f"Page {page_num + 1} of {os.path.basename(pdf_path)} has {len(page_text)} chars. Running OCR...")
            pix = page.get_pixmap()
            img_bytes = pix.tobytes()
            
            image = vision.Image(content=img_bytes)
            response = client.text_detection(image=image)
            ocr_text = response.text_annotations[0].description if response.text_annotations else ""
            
            # Nối cả text lấy từ fitz (nếu có) và text từ OCR
            text += f"\n{page_text}\n{ocr_text}"
        else:
            logger.info(f"Page {page_num + 1} of {os.path.basename(pdf_path)} extracted normally without OCR.")
            text += f"\n{page_text}"
            
    return text

