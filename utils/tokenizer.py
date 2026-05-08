import re 

def tokenize(text):
    # Simple whitespace and punctuation tokenizer
    tokens = re.findall(r'\b\w+\b', text.lower())
    return tokens